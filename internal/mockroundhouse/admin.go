package mockroundhouse

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

// adminRoutes exposes the test controls over HTTP under /admin, for driving
// cmd/mock-roundhouse by hand or from another process. They have no
// authentication, so the command listens on 127.0.0.1 by default.
//
//	POST /admin/join-tokens                      -> {"token": "..."}
//	GET  /admin/nodes                            -> ["node_...", ...]
//	POST /admin/nodes/{id}/revoke                -> 204
//	GET  /admin/nodes/{id}/placement             -> Placement
//	PUT  /admin/nodes/{id}/placement             {"models": [PlacedModel...]} -> Placement with the next version
//	PUT  /admin/nodes/{id}/delete-files          ["model", ...] -> Placement with the next version, same models
//	GET  /admin/nodes/{id}/heartbeats            -> [Heartbeat...]
//	GET  /admin/nodes/{id}/events                -> [Event...]
//	POST /admin/nodes/{id}/inference-tokens      {"model": "...", "no_store": false, "ttl_seconds": 60} -> {"token": "..."}
//	PUT  /admin/nodes/{id}/tender-update?version=V&signature=S   body: the binary -> 204
//	DELETE /admin/nodes/{id}/tender-update       -> 204
func (s *Server) adminRoutes(m *http.ServeMux) {
	m.HandleFunc("POST /admin/join-tokens", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusCreated, map[string]string{"token": s.IssueJoinToken()})
	})
	m.HandleFunc("GET /admin/nodes", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, append([]string{}, s.Nodes()...))
	})
	m.HandleFunc("POST /admin/nodes/{id}/revoke", func(w http.ResponseWriter, r *http.Request) {
		writeResult(w, nil, s.Revoke(r.PathValue("id")))
	})
	m.HandleFunc("GET /admin/nodes/{id}/placement", func(w http.ResponseWriter, r *http.Request) {
		p, err := s.Placement(r.PathValue("id"))
		writeResult(w, p, err)
	})
	m.HandleFunc("PUT /admin/nodes/{id}/placement", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Models []contract.PlacedModel `json:"models"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBodyBytes)).Decode(&in); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		next := contract.Placement{Models: in.Models}
		if next.Models == nil {
			next.Models = []contract.PlacedModel{}
		}
		// Refuse a placement the node would reject as malformed.
		if s.contract != nil {
			data, _ := json.Marshal(next)
			if err := s.contract.Validate(SchemaPlacement, data); err != nil {
				writeError(w, http.StatusBadRequest, err.Error())
				return
			}
		}
		p, err := s.SetPlacement(r.PathValue("id"), in.Models)
		writeResult(w, p, err)
	})
	m.HandleFunc("PUT /admin/nodes/{id}/delete-files", func(w http.ResponseWriter, r *http.Request) {
		var names []string
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBodyBytes)).Decode(&names); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		p, err := s.SetDeleteFiles(r.PathValue("id"), names)
		writeResult(w, p, err)
	})
	m.HandleFunc("GET /admin/nodes/{id}/heartbeats", func(w http.ResponseWriter, r *http.Request) {
		writeResult(w, append([]contract.Heartbeat{}, s.Heartbeats(r.PathValue("id"))...), s.known(r.PathValue("id")))
	})
	m.HandleFunc("GET /admin/nodes/{id}/events", func(w http.ResponseWriter, r *http.Request) {
		writeResult(w, append([]contract.Event{}, s.Events(r.PathValue("id"))...), s.known(r.PathValue("id")))
	})
	m.HandleFunc("PUT /admin/nodes/{id}/tender-update", func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		if q.Get("version") == "" || q.Get("signature") == "" {
			writeError(w, http.StatusBadRequest, "version and signature are required")
			return
		}
		bin, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 512<<20))
		if err != nil {
			writeError(w, http.StatusRequestEntityTooLarge, err.Error())
			return
		}
		writeResult(w, nil, s.SetTenderUpdate(r.PathValue("id"), q.Get("version"), bin, q.Get("signature")))
	})
	m.HandleFunc("DELETE /admin/nodes/{id}/tender-update", func(w http.ResponseWriter, r *http.Request) {
		writeResult(w, nil, s.SetTenderUpdate(r.PathValue("id"), "", nil, ""))
	})
	m.HandleFunc("POST /admin/nodes/{id}/inference-tokens", func(w http.ResponseWriter, r *http.Request) {
		var in struct {
			Model      string `json:"model"`
			NoStore    bool   `json:"no_store"`
			TTLSeconds int    `json:"ttl_seconds"`
		}
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxBodyBytes)).Decode(&in); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		if in.TTLSeconds == 0 {
			in.TTLSeconds = 60
		}
		tok, err := s.MintInferenceToken(r.PathValue("id"), in.Model, in.NoStore, time.Duration(in.TTLSeconds)*time.Second)
		if err != nil && !errors.Is(err, ErrUnknownNode) {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeResult(w, map[string]string{"token": tok}, err)
	})
}

func (s *Server) known(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, ok := s.nodes[id]; !ok {
		return ErrUnknownNode
	}
	return nil
}

func writeResult(w http.ResponseWriter, v any, err error) {
	switch {
	case errors.Is(err, ErrUnknownNode):
		writeError(w, http.StatusNotFound, err.Error())
	case err != nil:
		writeError(w, http.StatusBadRequest, err.Error())
	case v == nil:
		w.WriteHeader(http.StatusNoContent)
	default:
		writeJSON(w, http.StatusOK, v)
	}
}
