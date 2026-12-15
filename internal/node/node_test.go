package node_test

import (
	"context"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/control"
	"github.com/hickoryflow/tender/internal/identity"
	"github.com/hickoryflow/tender/internal/mockroundhouse"
	"github.com/hickoryflow/tender/internal/node"
	"github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/runtimetest"
	"github.com/hickoryflow/tender/internal/state"
)

// TestPlacementEndToEnd runs a node against the mock Roundhouse, which checks
// every heartbeat and event against api/openapi.yaml, with a fake runtime
// whose models are real HTTP servers. It covers the Phase 3 done-when: a
// placement change ends with the model serving through the proxy with no
// manual step, a placement that does not fit is rejected, a removed model is
// drained before it is unloaded, and a restart reloads the last placement.
func TestPlacementEndToEnd(t *testing.T) {
	c, err := mockroundhouse.LoadContract("../../api/openapi.yaml")
	if err != nil {
		t.Fatal(err)
	}
	mock, err := mockroundhouse.New(mockroundhouse.Options{Contract: c})
	if err != nil {
		t.Fatal(err)
	}
	var down atomic.Bool
	rh := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if down.Load() {
			http.Error(w, `{"message":"down"}`, http.StatusServiceUnavailable)
			return
		}
		mock.ServeHTTP(w, r)
	}))
	defer rh.Close()

	id, err := identity.Generate()
	if err != nil {
		t.Fatal(err)
	}
	client := control.New(rh.URL, id, "")
	enr, err := client.Enroll(context.Background(), mock.IssueJoinToken(), "test-node", "0.0.0-test", "http://127.0.0.1:8740")
	if err != nil {
		t.Fatal(err)
	}
	nodeID := enr.NodeID
	stateFile := filepath.Join(t.TempDir(), "state.json")
	st := &state.State{NodeID: nodeID, RoundhousePublicKey: enr.RoundhousePublicKey}

	fake := runtimetest.New(contract.LlamaCpp)
	defer fake.Close()
	stop, proxyURL := startNode(t, client, st, stateFile, fake)

	model := func(name string, memMB int64) contract.PlacedModel {
		return contract.PlacedModel{
			Model: name, Runtime: contract.LlamaCpp, RuntimeVersion: "b1",
			Source: "https://cache.example/" + name, SHA256: strings.Repeat("ab", 32),
			SizeMB: 10, Context: 4096, MemoryMB: memMB,
		}
	}
	setPlacement := func(models ...contract.PlacedModel) int64 {
		p, err := mock.SetPlacement(nodeID, models)
		if err != nil {
			t.Fatal(err)
		}
		return p.Version
	}
	hasEvent := func(typ contract.EventType, model string, version int64) bool {
		return slices.ContainsFunc(mock.Events(nodeID), func(e contract.Event) bool {
			return e.Type == typ && e.Model == model && e.PlacementVersion == version
		})
	}

	// 1. A placement change ends with the model serving through the proxy.
	v1 := setPlacement(model("alpha", 1000))
	waitFor(t, "alpha serving through the proxy", func() bool {
		code, _ := infer(t, mock, nodeID, proxyURL, "alpha")
		return code == http.StatusOK
	})
	if code, body := infer(t, mock, nodeID, proxyURL, "alpha"); code != 200 || !strings.Contains(body, "two") {
		t.Fatalf("alpha reply = %d %q, want 200 with the full stream", code, body)
	}
	waitFor(t, "placement_applied for v1", func() bool { return hasEvent(contract.EventPlacementApplied, "", v1) })
	ready := findEvent(mock.Events(nodeID), contract.EventReady, "alpha")
	if ready == nil || ready.TokensPerSecond != 42.5 {
		t.Fatalf("ready event = %+v, want tokens_per_second 42.5 from the test prompt", ready)
	}
	for _, typ := range []contract.EventType{contract.EventRuntimeInstalled, contract.EventDownloadProgress, contract.EventLoaded} {
		if !slices.ContainsFunc(mock.Events(nodeID), func(e contract.Event) bool { return e.Type == typ }) {
			t.Errorf("no %s event", typ)
		}
	}
	waitFor(t, "a heartbeat reporting alpha ready at v1", func() bool {
		hbs := mock.Heartbeats(nodeID)
		hb := hbs[len(hbs)-1]
		return hb.PlacementVersion == v1 && len(hb.ModelsLoaded) == 1 &&
			hb.ModelsLoaded[0].State == contract.StateReady && hb.ModelsLoaded[0].TokensPerSecond == 42.5
	})

	// 2. A placement that does not fit is rejected and changes nothing. The
	// node has 8000 MB free; alpha's 1000 MB would be freed, so 9000 MB fits
	// and 9001 MB does not.
	v2 := setPlacement(model("huge", 9001))
	waitFor(t, "placement_rejected for v2", func() bool { return hasEvent(contract.EventPlacementRejected, "", v2) })
	if slices.Contains(fake.Calls(), "download huge") || slices.Contains(fake.Calls(), "unload alpha") {
		t.Fatalf("rejected placement changed the node: %v", fake.Calls())
	}
	if code, _ := infer(t, mock, nodeID, proxyURL, "alpha"); code != http.StatusOK {
		t.Fatalf("alpha after rejection = %d, want 200", code)
	}

	// 3. A removed model is drained before it is unloaded. Hold a streaming
	// request open on alpha, move the placement to beta, and check that alpha
	// takes no new requests but stays loaded until the held request ends.
	fake.Hold()
	held := make(chan string, 1)
	go func() {
		_, body := infer(t, mock, nodeID, proxyURL, "alpha")
		held <- body
	}()
	waitFor(t, "the held request reaching alpha", func() bool { return fake.InFlight("alpha") == 1 })
	v3 := setPlacement(model("beta", 9000))
	waitFor(t, "draining event for alpha", func() bool { return hasEvent(contract.EventDraining, "alpha", 0) })
	if code, _ := infer(t, mock, nodeID, proxyURL, "alpha"); code != http.StatusServiceUnavailable {
		t.Fatalf("new alpha request while draining = %d, want 503", code)
	}
	time.Sleep(200 * time.Millisecond)
	if !fake.Loaded("alpha") {
		t.Fatal("alpha was unloaded while a request was running")
	}
	fake.Release()
	if body := <-held; !strings.Contains(body, "[DONE]") {
		t.Fatalf("held request was cut off: %q", body)
	}
	waitFor(t, "beta serving through the proxy", func() bool {
		code, _ := infer(t, mock, nodeID, proxyURL, "beta")
		return code == http.StatusOK
	})
	calls := fake.Calls()
	done, unload := slices.Index(calls, "request-done alpha"), slices.Index(calls, "unload alpha")
	if unload < 0 || done > unload {
		t.Fatalf("calls = %v, want the held request done before unload alpha", calls)
	}
	waitFor(t, "placement_applied for v3", func() bool { return hasEvent(contract.EventPlacementApplied, "", v3) })

	// 4. A restart reloads the last placement from the state file, with
	// Roundhouse unreachable, and the proxy still accepts valid tokens.
	stop()
	down.Store(true)
	rebooted := fake.Reboot()
	defer rebooted.Close()
	st2, err := state.Load(stateFile)
	if err != nil {
		t.Fatal(err)
	}
	if st2.Placement == nil || st2.Placement.Version != v3 {
		t.Fatalf("saved placement = %+v, want version %d", st2.Placement, v3)
	}
	stop2, proxyURL2 := startNode(t, client, st2, stateFile, rebooted)
	defer stop2()
	waitFor(t, "beta serving after restart", func() bool {
		code, _ := infer(t, mock, nodeID, proxyURL2, "beta")
		return code == http.StatusOK
	})
	if got := rebooted.Calls(); !slices.Contains(got, "load beta") || slices.Contains(got, "download beta") {
		t.Fatalf("calls after restart = %v, want beta loaded from disk without a download", got)
	}
}

// startNode runs a node in the background and returns a function that stops
// it and waits for Run to return, and the proxy's base URL.
func startNode(t *testing.T, client *control.Client, st *state.State, stateFile string, ad runtime.Adapter) (func(), string) {
	t.Helper()
	key, err := st.RoundhouseKey()
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	n := node.New(node.Config{
		Client:        client,
		RoundhouseKey: key,
		Adapters:      []runtime.Adapter{ad},
		State:         st,
		StateFile:     stateFile,
		TenderVersion: "0.0.0-test",
		ProxyListener: ln,
		Hardware: func() contract.Hardware {
			return contract.Hardware{OS: "linux", Accelerator: "cpu", MemoryTotalMB: 16000, MemoryFreeMB: 8000, DiskFreeMB: 100000}
		},
		Interval:      50 * time.Millisecond,
		HealthTimeout: 5 * time.Second,
		Logger:        slog.New(slog.NewTextHandler(io.Discard, nil)),
	})
	ctx, cancel := context.WithCancel(context.Background())
	exited := make(chan error, 1)
	go func() { exited <- n.Run(ctx) }()
	stopped := false
	return func() {
		if stopped {
			return
		}
		stopped = true
		cancel()
		if err := <-exited; err != nil {
			t.Errorf("Run returned %v, want nil on shutdown", err)
		}
	}, "http://" + ln.Addr().String()
}

// infer sends a streaming chat request for model through the proxy with a
// fresh Roundhouse-signed token.
func infer(t *testing.T, mock *mockroundhouse.Server, nodeID, proxyURL, model string) (int, string) {
	tok, err := mock.MintInferenceToken(nodeID, model, false, time.Minute)
	if err != nil {
		t.Error(err)
		return 0, ""
	}
	req, _ := http.NewRequest(http.MethodPost, proxyURL+"/v1/chat/completions",
		strings.NewReader(`{"model":"`+model+`","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer "+tok)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, ""
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(body)
}

func findEvent(events []contract.Event, typ contract.EventType, model string) *contract.Event {
	for i := range events {
		if events[i].Type == typ && events[i].Model == model {
			return &events[i]
		}
	}
	return nil
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
