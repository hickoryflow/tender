package control_test

import (
	"bytes"
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/control"
	"github.com/hickoryflow/tender/internal/identity"
	"github.com/hickoryflow/tender/internal/mockroundhouse"
)

const contractPath = "../../api/openapi.yaml"

// exchange is one request and reply as sent on the wire.
type exchange struct {
	method, path string
	status       int
	req, resp    []byte
}

// recorder keeps the raw bytes of every call, so the test validates what the
// client really sent and received, not what the Go types say.
type recorder struct {
	mu   sync.Mutex
	next http.RoundTripper
	log  []exchange
}

func (rec *recorder) RoundTrip(r *http.Request) (*http.Response, error) {
	var reqBody []byte
	if r.Body != nil {
		reqBody, _ = io.ReadAll(r.Body)
		r.Body = io.NopCloser(bytes.NewReader(reqBody))
	}
	resp, err := rec.next.RoundTrip(r)
	if err != nil {
		return nil, err
	}
	respBody, _ := io.ReadAll(resp.Body)
	resp.Body = io.NopCloser(bytes.NewReader(respBody))
	rec.mu.Lock()
	rec.log = append(rec.log, exchange{r.Method, r.URL.Path, resp.StatusCode, reqBody, respBody})
	rec.mu.Unlock()
	return resp, nil
}

func setup(t *testing.T) (*mockroundhouse.Server, *mockroundhouse.Contract, *control.Client, *recorder) {
	t.Helper()
	c, err := mockroundhouse.LoadContract(contractPath)
	if err != nil {
		t.Fatal(err)
	}
	mock, err := mockroundhouse.New(mockroundhouse.Options{Contract: c})
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(mock)
	t.Cleanup(ts.Close)
	id, err := identity.Generate()
	if err != nil {
		t.Fatal(err)
	}
	client := control.New(ts.URL, id, "")
	rec := &recorder{next: http.DefaultTransport}
	client.HTTP.Transport = rec
	return mock, c, client, rec
}

// Phase 1 is done when Tender enrolls against the mock and its heartbeats
// pass schema validation against api/openapi.yaml.
func TestEnrollHeartbeatPlacementEventsMatchContract(t *testing.T) {
	mock, schema, client, rec := setup(t)
	ctx := context.Background()

	enrolled, err := client.Enroll(ctx, mock.IssueJoinToken(), "gpu-box", "0.1.0", "http://127.0.0.1:8740")
	if err != nil {
		t.Fatalf("enroll: %v", err)
	}
	if client.NodeID == "" || client.NodeID != enrolled.NodeID {
		t.Fatalf("node ID not set: %+v", enrolled)
	}
	key, _ := base64.StdEncoding.DecodeString(enrolled.RoundhousePublicKey)
	if !mock.PublicKey().Equal(ed25519.PublicKey(key)) {
		t.Fatal("enroll returned a different Roundhouse key")
	}

	// A heartbeat with every optional field set, and a minimal one with nil
	// slices, which Go would encode as null without the client's fix-up.
	full := contract.Heartbeat{
		TenderVersion: "0.1.0",
		Hardware: contract.Hardware{
			OS: "linux", WSL: true, Accelerator: "nvidia",
			MemoryTotalMB: 32000, MemoryFreeMB: 9000, DiskFreeMB: 500000,
			GPUMemoryTotalMB: 48000, GPUMemoryFreeMB: 30000, Arch: "amd64", GPUUtilizationPercent: new(int),
		},
		Runtimes:     []contract.RuntimeStatus{{Name: contract.VLLM, Version: "0.9.1", Healthy: true}},
		ModelsOnDisk: []string{"qwen3-coder-30b"},
		ModelsLoaded: []contract.LoadedModel{{
			Model: "qwen3-coder-30b", Runtime: contract.VLLM, Context: 32768,
			TokensPerSecond: 85.5, State: contract.StateReady,
		}},
		QueueDepth:       2,
		PlacementVersion: 0,
		Draining:         true,
	}
	minimal := contract.Heartbeat{
		TenderVersion: "0.1.0",
		Hardware:      contract.Hardware{OS: "darwin", Accelerator: "apple", MemoryTotalMB: 16000},
	}
	for _, hb := range []contract.Heartbeat{full, minimal} {
		reply, err := client.Heartbeat(ctx, hb)
		if err != nil {
			t.Fatalf("heartbeat: %v", err)
		}
		if reply.PlacementVersion != 0 {
			t.Fatalf("placement version %d before any placement", reply.PlacementVersion)
		}
	}
	if got := mock.Heartbeats(client.NodeID); len(got) != 2 || got[0].Hardware.DiskFreeMB != 500000 || !got[0].Draining {
		t.Fatalf("mock stored %+v", got)
	}

	// An admin change shows up as a new version in the next heartbeat reply.
	placed := []contract.PlacedModel{{
		Model: "qwen3-coder-30b", Runtime: contract.LlamaCpp, RuntimeVersion: "b5000",
		RuntimeSource: "https://roundhouse.internal/cache/llamacpp-b5000?sig=x", RuntimeSHA256: "def",
		Source: "https://roundhouse.internal/cache/qwen3-coder-30b?expires=1&sig=x",
		SHA256: "abc", SizeMB: 18000, Context: 32768, MemoryMB: 24000,
	}}
	if _, err := mock.SetPlacement(client.NodeID, placed); err != nil {
		t.Fatal(err)
	}
	reply, err := client.Heartbeat(ctx, minimal)
	if err != nil || reply.PlacementVersion != 1 {
		t.Fatalf("heartbeat after placement: %+v, %v", reply, err)
	}
	p, err := client.Placement(ctx)
	if err != nil || p.Version != 1 || len(p.Models) != 1 || p.Models[0].MemoryMB != 24000 {
		t.Fatalf("placement: %+v, %v", p, err)
	}

	events := []contract.Event{
		{Type: contract.EventDownloadProgress, At: time.Now(), Model: "qwen3-coder-30b", BytesDone: 10, BytesTotal: 100},
		{Type: contract.EventPlacementApplied, At: time.Now(), PlacementVersion: 1, Runtime: contract.LlamaCpp, TokensPerSecond: 40},
	}
	if err := client.PostEvents(ctx, events); err != nil {
		t.Fatalf("events: %v", err)
	}
	if got := mock.Events(client.NodeID); len(got) != 2 || got[0].BytesTotal != 100 {
		t.Fatalf("mock stored %+v", got)
	}

	// Validate every byte on the wire against the OpenAPI file.
	schemas := map[string][2]string{ // path suffix -> request, reply schema
		"/api/nodes/enroll":                          {mockroundhouse.SchemaEnrollRequest, mockroundhouse.SchemaEnrollResponse},
		"/api/nodes/" + client.NodeID + "/heartbeat": {mockroundhouse.SchemaHeartbeat, mockroundhouse.SchemaHeartbeatReply},
		"/api/nodes/" + client.NodeID + "/placement": {"", mockroundhouse.SchemaPlacement},
		"/api/nodes/" + client.NodeID + "/events":    {mockroundhouse.SchemaEventBatch, ""},
	}
	heartbeats := 0
	for _, x := range rec.log {
		s, ok := schemas[x.path]
		if !ok {
			t.Fatalf("unexpected call %s %s", x.method, x.path)
		}
		if s[0] != "" {
			if err := schema.Validate(s[0], x.req); err != nil {
				t.Errorf("%s %s request: %v\n%s", x.method, x.path, err, x.req)
			}
		}
		if s[1] != "" {
			if err := schema.Validate(s[1], x.resp); err != nil {
				t.Errorf("%s %s reply: %v\n%s", x.method, x.path, err, x.resp)
			}
		}
		if s[0] == mockroundhouse.SchemaHeartbeat {
			heartbeats++
		}
	}
	if heartbeats != 3 {
		t.Fatalf("validated %d heartbeats, want 3", heartbeats)
	}
}

func TestEnrollRefusals(t *testing.T) {
	mock, _, client, _ := setup(t)
	ctx := context.Background()
	token := mock.IssueJoinToken()

	var se *control.StatusError
	if _, err := client.Enroll(ctx, "join_bogus", "h", "0.1.0", "http://127.0.0.1:8740"); !errors.As(err, &se) || se.Status != http.StatusUnauthorized {
		t.Fatalf("unknown token: %v", err)
	}
	if _, err := client.Enroll(ctx, token, "h", "0.1.0", "http://127.0.0.1:8740"); err != nil {
		t.Fatal(err)
	}
	// The same key with a fresh token is a duplicate node.
	if _, err := client.Enroll(ctx, mock.IssueJoinToken(), "h", "0.1.0", "http://127.0.0.1:8740"); !errors.As(err, &se) || se.Status != http.StatusConflict {
		t.Fatalf("duplicate key: %v", err)
	}
	// A used token is gone, even for a new key.
	other, _ := identity.Generate()
	c2 := control.New(client.BaseURL, other, "")
	if _, err := c2.Enroll(ctx, token, "h2", "0.1.0", "http://127.0.0.1:8740"); !errors.As(err, &se) || se.Status != http.StatusUnauthorized {
		t.Fatalf("reused token: %v", err)
	}
}

func TestSignedCallRefusals(t *testing.T) {
	mock, _, client, _ := setup(t)
	ctx := context.Background()
	if _, err := client.Enroll(ctx, mock.IssueJoinToken(), "h", "0.1.0", "http://127.0.0.1:8740"); err != nil {
		t.Fatal(err)
	}
	hb := contract.Heartbeat{TenderVersion: "0.1.0", Hardware: contract.Hardware{OS: "linux", Accelerator: "cpu"}}

	var se *control.StatusError
	// Another node's key claiming this node's ID.
	impostorKey, _ := identity.Generate()
	impostor := control.New(client.BaseURL, impostorKey, client.NodeID)
	if _, err := impostor.Heartbeat(ctx, hb); !errors.As(err, &se) || se.Status != http.StatusUnauthorized {
		t.Fatalf("impostor: %v", err)
	}
	// A clock more than 60 seconds off.
	client.Now = func() time.Time { return time.Now().Add(-2 * time.Minute) }
	if _, err := client.Heartbeat(ctx, hb); !errors.As(err, &se) || se.Status != http.StatusUnauthorized {
		t.Fatalf("skewed clock: %v", err)
	}
	client.Now = nil
	// A body that drifts from the schema is refused by the mock.
	hb.Hardware.Accelerator = "amd"
	if _, err := client.Heartbeat(ctx, hb); !errors.As(err, &se) || se.Status != http.StatusBadRequest {
		t.Fatalf("drifted heartbeat: %v", err)
	}
	if len(mock.Heartbeats(client.NodeID)) != 0 {
		t.Fatal("mock stored a refused heartbeat")
	}
	// Deregistering revokes the key; a repeat call's 401 counts as done.
	hb.Hardware.Accelerator = "cpu"
	if err := client.Deregister(ctx); err != nil {
		t.Fatalf("deregister: %v", err)
	}
	if _, err := client.Heartbeat(ctx, hb); !errors.As(err, &se) || se.Status != http.StatusUnauthorized {
		t.Fatalf("heartbeat after deregister: %v", err)
	}
	if err := client.Deregister(ctx); err != nil {
		t.Fatalf("repeat deregister: %v", err)
	}
}
