package main

import (
	"context"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/hickoryflow/tender/internal/config"
	"github.com/hickoryflow/tender/internal/control"
	"github.com/hickoryflow/tender/internal/identity"
	"github.com/hickoryflow/tender/internal/mockroundhouse"
)

// A node that Roundhouse revoked must join afresh with a new code instead of
// keeping its dead key, while a node it still accepts keeps its identity.
func TestRejoinAfterRevoke(t *testing.T) {
	mock, err := mockroundhouse.New(mockroundhouse.Options{})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(mock)
	defer srv.Close()
	cfg := config.Config{RoundhouseURL: srv.URL, StateFile: filepath.Join(t.TempDir(), "state.json")}
	ctx := context.Background()

	id, _ := identity.Generate()
	resp, err := control.New(srv.URL, id, "").Enroll(ctx, mock.IssueJoinToken(), "h", "0.1.0", "http://127.0.0.1:8740")
	if err != nil {
		t.Fatal(err)
	}
	if err := id.Save(cfg.KeyFile()); err != nil {
		t.Fatal(err)
	}
	if revoked, err := keyRevoked(cfg, resp.NodeID); err != nil || revoked {
		t.Fatalf("accepted node: revoked=%v err=%v, want a reinstall", revoked, err)
	}

	if err := mock.Revoke(resp.NodeID); err != nil {
		t.Fatal(err)
	}
	if revoked, err := keyRevoked(cfg, resp.NodeID); err != nil || !revoked {
		t.Fatalf("revoked node: revoked=%v err=%v, want a fresh join", revoked, err)
	}
	fresh, _ := identity.Generate()
	again, err := control.New(srv.URL, fresh, "").Enroll(ctx, mock.IssueJoinToken(), "h", "0.1.0", "http://127.0.0.1:8740")
	if err != nil || again.NodeID == resp.NodeID {
		t.Fatalf("enrolling with a new code: %+v %v", again, err)
	}

	// Unreachable Roundhouse is an error, not a revoke: the node keeps its key.
	srv.Close()
	if revoked, err := keyRevoked(cfg, again.NodeID); err == nil || revoked {
		t.Fatalf("unreachable: revoked=%v err=%v, want an error", revoked, err)
	}
}
