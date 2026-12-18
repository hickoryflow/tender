// Package control is Tender's client for the Roundhouse control API: enroll,
// heartbeat, placement and events. Every call except enroll is signed with the
// node's identity.
package control

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/identity"
)

const maxReplyBytes = 1 << 20

// Client calls one Roundhouse as one node.
type Client struct {
	BaseURL  string // such as https://roundhouse.internal
	HTTP     *http.Client
	Identity *identity.Identity
	NodeID   string           // set by Enroll, or loaded from local state
	Now      func() time.Time // for tests; defaults to time.Now
}

// New returns a client with a 30-second request timeout.
func New(baseURL string, id *identity.Identity, nodeID string) *Client {
	return &Client{
		BaseURL:  strings.TrimRight(baseURL, "/"),
		HTTP:     &http.Client{Timeout: 30 * time.Second},
		Identity: id,
		NodeID:   nodeID,
	}
}

// StatusError is a reply other than the expected success status.
type StatusError struct {
	Status  int
	Message string // the error field of the reply, when present
	// Skew is how far this machine's clock is ahead of the server's, from
	// the reply's Date header, or zero when it had none. A signed call
	// refused with 401 and a Skew over identity.MaxSkew failed on the clock.
	Skew time.Duration
}

func (e *StatusError) Error() string {
	if e.Message == "" {
		return fmt.Sprintf("roundhouse replied %d", e.Status)
	}
	return fmt.Sprintf("roundhouse replied %d: %s", e.Status, e.Message)
}

// Enroll exchanges a one-time join token for a node ID and Roundhouse's
// inference-token key. On success it sets c.NodeID.
func (c *Client) Enroll(ctx context.Context, token, hostname, tenderVersion, proxyURL string) (contract.EnrollResponse, error) {
	var resp contract.EnrollResponse
	req := contract.EnrollRequest{
		Token:         token,
		PublicKey:     c.Identity.PublicKeyBase64(),
		Hostname:      hostname,
		TenderVersion: tenderVersion,
		ProxyURL:      proxyURL,
	}
	if err := c.do(ctx, http.MethodPost, "/api/nodes/enroll", false, req, http.StatusCreated, &resp); err != nil {
		return resp, err
	}
	if resp.NodeID == "" {
		return resp, fmt.Errorf("enroll: reply has no node_id")
	}
	if key, err := base64.StdEncoding.DecodeString(resp.RoundhousePublicKey); err != nil || len(key) != ed25519.PublicKeySize {
		return resp, fmt.Errorf("enroll: roundhouse_public_key is not a base64 Ed25519 key")
	}
	c.NodeID = resp.NodeID
	return resp, nil
}

// Heartbeat reports the node's capability and state.
func (c *Client) Heartbeat(ctx context.Context, hb contract.Heartbeat) (contract.HeartbeatReply, error) {
	// The schema requires arrays, and a nil Go slice encodes as null.
	if hb.Runtimes == nil {
		hb.Runtimes = []contract.RuntimeStatus{}
	}
	if hb.ModelsOnDisk == nil {
		hb.ModelsOnDisk = []string{}
	}
	if hb.ModelsLoaded == nil {
		hb.ModelsLoaded = []contract.LoadedModel{}
	}
	var reply contract.HeartbeatReply
	err := c.do(ctx, http.MethodPost, c.nodePath("heartbeat"), true, hb, http.StatusOK, &reply)
	return reply, err
}

// Placement fetches the desired state.
func (c *Client) Placement(ctx context.Context) (contract.Placement, error) {
	var p contract.Placement
	err := c.do(ctx, http.MethodGet, c.nodePath("placement"), true, nil, http.StatusOK, &p)
	return p, err
}

// PostEvents reports events. It sends nothing for an empty list, which the
// schema does not allow.
func (c *Client) PostEvents(ctx context.Context, events []contract.Event) error {
	if len(events) == 0 {
		return nil
	}
	return c.do(ctx, http.MethodPost, c.nodePath("events"), true, contract.EventBatch{Events: events}, http.StatusAccepted, nil)
}

// Deregister removes this node from Roundhouse. A 401 means the node's key
// is already gone, so Deregister treats it as success.
func (c *Client) Deregister(ctx context.Context) error {
	err := c.do(ctx, http.MethodDelete, "/api/nodes/"+url.PathEscape(c.NodeID), true, nil, http.StatusNoContent, nil)
	var se *StatusError
	if errors.As(err, &se) && se.Status == http.StatusUnauthorized {
		return nil
	}
	return err
}

func (c *Client) nodePath(call string) string {
	return "/api/nodes/" + url.PathEscape(c.NodeID) + "/" + call
}

func (c *Client) do(ctx context.Context, method, path string, signed bool, in any, wantStatus int, out any) error {
	if signed && c.NodeID == "" {
		return fmt.Errorf("%s %s: node is not enrolled", method, path)
	}
	var body []byte
	if in != nil {
		var err error
		if body, err = json.Marshal(in); err != nil {
			return err
		}
	}
	req, err := http.NewRequestWithContext(ctx, method, c.BaseURL+path, bytes.NewReader(body))
	if err != nil {
		return err
	}
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	req.Header.Set("Accept", "application/json")
	now := time.Now
	if c.Now != nil {
		now = c.Now
	}
	if signed {
		c.Identity.Sign(req, c.NodeID, body, now())
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxReplyBytes))
	if err != nil {
		return fmt.Errorf("%s %s: reading reply: %w", method, path, err)
	}
	if resp.StatusCode != wantStatus {
		var e struct {
			Message string `json:"message"`
		}
		_ = json.Unmarshal(data, &e)
		se := &StatusError{Status: resp.StatusCode, Message: e.Message}
		if date, err := http.ParseTime(resp.Header.Get("Date")); err == nil {
			se.Skew = now().Sub(date)
		}
		return se
	}
	if out == nil {
		return nil
	}
	if err := json.Unmarshal(data, out); err != nil {
		return fmt.Errorf("%s %s: decoding reply: %w", method, path, err)
	}
	return nil
}
