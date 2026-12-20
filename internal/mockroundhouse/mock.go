// Package mockroundhouse is a mock Roundhouse control API for Tender's tests.
// It issues join tokens, enrolls nodes, verifies control-call signatures,
// stores heartbeats and events, serves a placement that a test or admin can
// change, and mints inference JWTs for a node.
//
// With a Contract, it checks every request body against api/openapi.yaml and
// answers 400 on a mismatch, so contract drift fails the caller's test.
package mockroundhouse

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/identity"
)

// MaxTokenTTL is the longest inference-token lifetime the contract allows.
const MaxTokenTTL = 60 * time.Second

const maxBodyBytes = 1 << 20

// Options configures a Server.
type Options struct {
	// Contract, when set, validates request bodies against api/openapi.yaml.
	Contract *Contract
	// Now is the clock for signature checks and tokens; defaults to time.Now.
	Now func() time.Time
}

// Server is the mock. Its methods are safe for concurrent use.
type Server struct {
	contract *Contract
	now      func() time.Time
	key      ed25519.PrivateKey
	mux      *http.ServeMux

	mu     sync.Mutex
	tokens map[string]bool // join tokens issued: true until used
	nodes  map[string]*node
	order  []string
	// releases are Tender binaries served from /cache/tender/{version}.
	releases map[string][]byte
}

type node struct {
	publicKey     ed25519.PublicKey
	hostname      string
	tenderVersion string
	heartbeats    []contract.Heartbeat
	events        []contract.Event
	placement     contract.Placement
	update        *wantedUpdate
}

type wantedUpdate struct {
	version, sha256, signature string
}

// New creates a mock with a fresh Roundhouse signing key.
func New(opts Options) (*Server, error) {
	_, key, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return nil, err
	}
	s := &Server{
		contract: opts.Contract,
		now:      opts.Now,
		key:      key,
		tokens:   map[string]bool{},
		nodes:    map[string]*node{},
		releases: map[string][]byte{},
	}
	if s.now == nil {
		s.now = time.Now
	}
	m := http.NewServeMux()
	m.HandleFunc("POST /api/nodes/enroll", s.enroll)
	m.HandleFunc("DELETE /api/nodes/{id}", s.signed(s.deregister))
	m.HandleFunc("POST /api/nodes/{id}/heartbeat", s.signed(s.heartbeat))
	m.HandleFunc("GET /api/nodes/{id}/placement", s.signed(s.getPlacement))
	m.HandleFunc("POST /api/nodes/{id}/events", s.signed(s.postEvents))
	m.HandleFunc("GET /cache/tender/{version}", s.getRelease)
	s.adminRoutes(m)
	s.mux = m
	return s, nil
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) { s.mux.ServeHTTP(w, r) }

// PublicKey is the key that signs inference tokens, as returned at enrollment.
func (s *Server) PublicKey() ed25519.PublicKey { return s.key.Public().(ed25519.PublicKey) }

// IssueJoinToken returns a new one-time join token.
func (s *Server) IssueJoinToken() string {
	t := "join_" + randomHex(16)
	s.mu.Lock()
	s.tokens[t] = true
	s.mu.Unlock()
	return t
}

// ErrUnknownNode is returned for a node ID that has not enrolled.
var ErrUnknownNode = errors.New("unknown node")

// Nodes lists enrolled node IDs in enrollment order.
func (s *Server) Nodes() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.order...)
}

// SetPlacement replaces a node's desired models and bumps its placement
// version, which the next heartbeat reply reports. It returns the new placement.
func (s *Server) SetPlacement(nodeID string, models []contract.PlacedModel) (contract.Placement, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	n, ok := s.nodes[nodeID]
	if !ok {
		return contract.Placement{}, ErrUnknownNode
	}
	if models == nil {
		models = []contract.PlacedModel{}
	}
	n.placement = contract.Placement{Version: n.placement.Version + 1, Models: append([]contract.PlacedModel{}, models...)}
	return n.placement, nil
}

// SetDeleteFiles asks a node to delete the files of the named models: the
// next placement version keeps the models and carries delete_files, as
// Roundhouse sends it until the heartbeat stops listing a name.
func (s *Server) SetDeleteFiles(nodeID string, names []string) (contract.Placement, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	n, ok := s.nodes[nodeID]
	if !ok {
		return contract.Placement{}, ErrUnknownNode
	}
	n.placement.Version++
	n.placement.DeleteFiles = append([]string(nil), names...)
	return n.placement, nil
}

// SetTenderUpdate asks a node to run another Tender version: later heartbeat
// replies carry tender_version_wanted and a tender_update link to binary,
// which the mock serves from its cache. signature is the base64 release-key
// signature, made offline as Roundhouse cannot sign releases. As in
// Roundhouse, the offer stands until the node reports that version in a
// heartbeat or sends a rolled_back or rejected result for it; a retrying
// result keeps it open. An empty version clears the request.
func (s *Server) SetTenderUpdate(nodeID, version string, binary []byte, signature string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	n, ok := s.nodes[nodeID]
	if !ok {
		return ErrUnknownNode
	}
	if version == "" {
		n.update = nil
		return nil
	}
	sum := sha256.Sum256(binary)
	s.releases[version] = binary
	n.update = &wantedUpdate{version: version, sha256: hex.EncodeToString(sum[:]), signature: signature}
	return nil
}

func (s *Server) getRelease(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	b, ok := s.releases[r.PathValue("version")]
	s.mu.Unlock()
	if !ok {
		writeError(w, http.StatusNotFound, "no such release")
		return
	}
	w.Header().Set("Content-Type", "application/octet-stream")
	http.ServeContent(w, r, "tender", time.Time{}, bytes.NewReader(b))
}

// Revoke removes a node's key, as an admin revoke in Roundhouse does: the
// node stays listed, its signed calls get 401, and it needs a new join code
// to come back as a new node.
func (s *Server) Revoke(nodeID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	n, ok := s.nodes[nodeID]
	if !ok {
		return ErrUnknownNode
	}
	n.publicKey = nil
	return nil
}

// Placement returns a node's current desired placement.
func (s *Server) Placement(nodeID string) (contract.Placement, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	n, ok := s.nodes[nodeID]
	if !ok {
		return contract.Placement{}, ErrUnknownNode
	}
	return n.placement, nil
}

// Heartbeats returns every heartbeat a node has sent, oldest first.
func (s *Server) Heartbeats(nodeID string) []contract.Heartbeat {
	s.mu.Lock()
	defer s.mu.Unlock()
	if n, ok := s.nodes[nodeID]; ok {
		return append([]contract.Heartbeat(nil), n.heartbeats...)
	}
	return nil
}

// Events returns every event a node has reported, oldest first.
func (s *Server) Events(nodeID string) []contract.Event {
	s.mu.Lock()
	defer s.mu.Unlock()
	if n, ok := s.nodes[nodeID]; ok {
		return append([]contract.Event(nil), n.events...)
	}
	return nil
}

// MintInferenceToken returns an EdDSA JWT for an inference call to nodeID,
// with the claims in api/openapi.yaml. ttl must be positive and at most
// MaxTokenTTL. Tests of the proxy can build bad tokens with SignJWT.
func (s *Server) MintInferenceToken(nodeID, model string, noStore bool, ttl time.Duration) (string, error) {
	if ttl <= 0 || ttl > MaxTokenTTL {
		return "", fmt.Errorf("ttl %v is outside (0, %v]", ttl, MaxTokenTTL)
	}
	s.mu.Lock()
	_, ok := s.nodes[nodeID]
	s.mu.Unlock()
	if !ok {
		return "", ErrUnknownNode
	}
	now := s.now()
	return s.SignJWT(contract.InferenceClaims{
		Issuer:   "roundhouse",
		Audience: nodeID,
		IssuedAt: now.Unix(),
		Expires:  now.Add(ttl).Unix(),
		ID:       randomHex(16),
		Model:    model,
		NoStore:  noStore,
	}), nil
}

// SignJWT signs any claims with the mock's Roundhouse key, without checks.
func (s *Server) SignJWT(claims contract.InferenceClaims) string {
	enc := base64.RawURLEncoding
	header := enc.EncodeToString([]byte(`{"alg":"EdDSA","typ":"JWT"}`))
	payload, _ := json.Marshal(claims)
	signingInput := header + "." + enc.EncodeToString(payload)
	return signingInput + "." + enc.EncodeToString(ed25519.Sign(s.key, []byte(signingInput)))
}

func (s *Server) enroll(w http.ResponseWriter, r *http.Request) {
	body, ok := s.readBody(w, r, SchemaEnrollRequest)
	if !ok {
		return
	}
	var req contract.EnrollRequest
	if err := json.Unmarshal(body, &req); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	// Status codes follow Roundhouse: 422 for a bad key, 401 for an unknown
	// token, 409 for a used one. Like Roundhouse, it accepts a key that
	// another node already has.
	pub, err := base64.StdEncoding.DecodeString(req.PublicKey)
	if err != nil || len(pub) != ed25519.PublicKeySize {
		writeError(w, http.StatusUnprocessableEntity, "public_key is not a base64 Ed25519 key")
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	unused, issued := s.tokens[req.Token]
	if !issued {
		writeError(w, http.StatusUnauthorized, "unknown join token")
		return
	}
	if !unused {
		writeError(w, http.StatusConflict, "the join token has already been used")
		return
	}
	s.tokens[req.Token] = false
	id := "node_" + randomHex(8)
	s.nodes[id] = &node{
		publicKey:     pub,
		hostname:      req.Hostname,
		tenderVersion: req.TenderVersion,
		placement:     contract.Placement{Models: []contract.PlacedModel{}},
	}
	s.order = append(s.order, id)
	writeJSON(w, http.StatusCreated, contract.EnrollResponse{
		NodeID:              id,
		RoundhousePublicKey: base64.StdEncoding.EncodeToString(s.PublicKey()),
	})
}

type signedHandler func(w http.ResponseWriter, r *http.Request, nodeID string, body []byte)

// signed checks the node signature before calling h.
func (s *Server) signed(h signedHandler) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		id := r.PathValue("id")
		body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBodyBytes))
		if err != nil {
			writeError(w, http.StatusRequestEntityTooLarge, err.Error())
			return
		}
		if r.Header.Get(contract.HeaderNode) != id {
			writeError(w, http.StatusUnauthorized, contract.HeaderNode+" does not match the path")
			return
		}
		s.mu.Lock()
		n, ok := s.nodes[id]
		s.mu.Unlock()
		if !ok || n.publicKey == nil {
			writeError(w, http.StatusUnauthorized, "unknown or revoked node")
			return
		}
		if err := identity.Verify(n.publicKey, r, body, s.now()); err != nil {
			writeError(w, http.StatusUnauthorized, err.Error())
			return
		}
		h(w, r, id, body)
	}
}

// deregister forgets the node and its key, as an admin revoke does.
func (s *Server) deregister(w http.ResponseWriter, r *http.Request, id string, body []byte) {
	s.mu.Lock()
	delete(s.nodes, id)
	s.order = slices.DeleteFunc(s.order, func(n string) bool { return n == id })
	s.mu.Unlock()
	w.WriteHeader(http.StatusNoContent)
}

func (s *Server) heartbeat(w http.ResponseWriter, r *http.Request, id string, body []byte) {
	if !s.validate(w, SchemaHeartbeat, body) {
		return
	}
	var hb contract.Heartbeat
	if err := json.Unmarshal(body, &hb); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	s.mu.Lock()
	n := s.nodes[id]
	n.heartbeats = append(n.heartbeats, hb)
	if n.update != nil && n.update.version == hb.TenderVersion {
		n.update = nil // done
	}
	reply := contract.HeartbeatReply{PlacementVersion: n.placement.Version}
	if u := n.update; u != nil {
		scheme := "http"
		if r.TLS != nil {
			scheme = "https"
		}
		reply.TenderVersionWanted = u.version
		reply.TenderUpdate = &contract.TenderUpdate{
			Source:    scheme + "://" + r.Host + "/cache/tender/" + url.PathEscape(u.version),
			SHA256:    u.sha256,
			Signature: u.signature,
		}
	}
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, reply)
}

func (s *Server) getPlacement(w http.ResponseWriter, r *http.Request, id string, body []byte) {
	s.mu.Lock()
	p := s.nodes[id].placement
	s.mu.Unlock()
	writeJSON(w, http.StatusOK, p)
}

// MaxDetail is the longest event detail Roundhouse accepts, in characters.
const MaxDetail = 2000

func (s *Server) postEvents(w http.ResponseWriter, r *http.Request, id string, body []byte) {
	var batch contract.EventBatch
	if err := json.Unmarshal(body, &batch); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	// Roundhouse refuses the whole batch with 422 when any detail is too long.
	// This comes before the schema check, which would answer 400.
	for _, e := range batch.Events {
		if utf8.RuneCountInString(e.Detail) > MaxDetail {
			writeError(w, http.StatusUnprocessableEntity, fmt.Sprintf("detail is longer than %d characters", MaxDetail))
			return
		}
	}
	if !s.validate(w, SchemaEventBatch, body) {
		return
	}
	s.mu.Lock()
	n := s.nodes[id]
	n.events = append(n.events, batch.Events...)
	for _, e := range batch.Events {
		// A final result closes the offer of that version; any other is ignored.
		final := e.UpdateResult == contract.UpdateRolledBack || e.UpdateResult == contract.UpdateRejected
		if e.Type == contract.EventFailed && final && n.update != nil && n.update.version == e.TenderVersion {
			n.update = nil
		}
	}
	s.mu.Unlock()
	w.WriteHeader(http.StatusAccepted)
}

// readBody reads an unsigned request body and validates it.
func (s *Server) readBody(w http.ResponseWriter, r *http.Request, schema string) ([]byte, bool) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBodyBytes))
	if err != nil {
		writeError(w, http.StatusRequestEntityTooLarge, err.Error())
		return nil, false
	}
	return body, s.validate(w, schema, body)
}

func (s *Server) validate(w http.ResponseWriter, schema string, body []byte) bool {
	if s.contract == nil {
		return true
	}
	if err := s.contract.Validate(schema, body); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return false
	}
	return true
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"message": msg})
}

func randomHex(n int) string {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)
}
