package node_test

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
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
	"github.com/hickoryflow/tender/internal/update"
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
	stop, proxyURL, _ := startNode(t, client, st, stateFile, fake, nil)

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
	waitFor(t, "placement_rejected for v2", func() bool { return hasEvent(contract.EventPlacementRejected, "huge", v2) })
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
	// An embedding model comes along. Its 10 MB file needs 11 MB of memory
	// even though its memory figure is 0, so with beta at 8989 MB the two
	// fill the 9000 MB exactly.
	v3 := setPlacement(model("beta", 8989), model("embed", 0))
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
	if findEvent(mock.Events(nodeID), contract.EventReady, "embed") == nil {
		t.Fatalf("embedding model not ready: %+v", findEvent(mock.Events(nodeID), contract.EventFailed, "embed"))
	}
	listed := func(name string) bool {
		hbs := mock.Heartbeats(nodeID)
		return slices.ContainsFunc(hbs[len(hbs)-1].ModelFiles, func(f contract.ModelFile) bool { return f.Model == name })
	}
	waitFor(t, "a heartbeat listing alpha's files", func() bool { return listed("alpha") && listed("beta") })

	// Deleting files: alpha is gone from the placement, so its files go; beta
	// is still placed, so its files stay.
	p4, err := mock.SetDeleteFiles(nodeID, []string{"alpha", "beta"})
	if err != nil {
		t.Fatal(err)
	}
	v4 := p4.Version
	waitFor(t, "files_deleted for alpha", func() bool { return hasEvent(contract.EventFilesDeleted, "alpha", v4) })
	if e := findEvent(mock.Events(nodeID), contract.EventFilesDeleted, "alpha"); e.FreedMB != 10 {
		t.Fatalf("freed_mb = %d, want 10", e.FreedMB)
	}
	if !hasEvent(contract.EventDeleteSkipped, "beta", v4) || slices.Contains(fake.Calls(), "delete beta") {
		t.Fatalf("beta's files were not kept: %v", fake.Calls())
	}
	waitFor(t, "a heartbeat without alpha's files", func() bool { return !listed("alpha") && listed("beta") })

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
	if st2.Placement == nil || st2.Placement.Version != v4 {
		t.Fatalf("saved placement = %+v, want version %d", st2.Placement, v4)
	}
	stop2, proxyURL2, _ := startNode(t, client, st2, stateFile, rebooted, nil)
	defer stop2()
	waitFor(t, "beta serving after restart", func() bool {
		code, _ := infer(t, mock, nodeID, proxyURL2, "beta")
		return code == http.StatusOK
	})
	if got := rebooted.Calls(); !slices.Contains(got, "load beta") || slices.Contains(got, "download beta") {
		t.Fatalf("calls after restart = %v, want beta loaded from disk without a download", got)
	}
}

// TestCrashOutageAndUpdate covers Phase 5: a runtime crash takes the model
// out of service until its runtime is back and healthy, while Roundhouse is
// unreachable and the proxy keeps accepting valid tokens; the events wait and
// arrive once Roundhouse answers; three crashes leave the model failed until
// the next placement; and an update the mock serves is verified, drained for
// and installed, ending Run so the service manager starts the new binary.
func TestCrashOutageAndUpdate(t *testing.T) {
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
	id, _ := identity.Generate()
	client := control.New(rh.URL, id, "")
	enr, err := client.Enroll(context.Background(), mock.IssueJoinToken(), "test-node", "0.0.0-test", "http://127.0.0.1:8740")
	if err != nil {
		t.Fatal(err)
	}
	nodeID := enr.NodeID
	dir := t.TempDir()
	st := &state.State{NodeID: nodeID, RoundhousePublicKey: enr.RoundhousePublicKey}

	b, err := os.ReadFile("../update/testdata/dev-release.key")
	if err != nil {
		t.Fatal(err)
	}
	seed, _ := base64.StdEncoding.DecodeString(strings.TrimSpace(string(b)))
	releaseKey := ed25519.NewKeyFromSeed(seed)
	bin := filepath.Join(dir, "tender")
	os.WriteFile(bin, []byte("old"), 0o755)
	upd := &update.Updater{Key: releaseKey.Public().(ed25519.PublicKey), Binary: bin, Dir: dir, Version: "0.0.0-test",
		Watch: func(string) error { return nil }, Logger: slog.New(slog.NewTextHandler(io.Discard, nil))}

	fake := runtimetest.New(contract.LlamaCpp)
	defer fake.Close()
	stop, proxyURL, n := startNode(t, client, st, filepath.Join(dir, "state.json"), fake, upd)
	defer stop()
	alpha := contract.PlacedModel{
		Model: "alpha", Runtime: contract.LlamaCpp, RuntimeVersion: "b1",
		Source: "https://cache.example/alpha", SHA256: strings.Repeat("ab", 32), SizeMB: 10, Context: 4096, MemoryMB: 1000,
	}
	p1, err := mock.SetPlacement(nodeID, []contract.PlacedModel{alpha})
	if err != nil {
		t.Fatal(err)
	}
	serving := func() bool { code, _ := infer(t, mock, nodeID, proxyURL, "alpha"); return code == http.StatusOK }
	waitFor(t, "alpha serving", serving)
	// Its placement_applied must arrive before the outage, or it lands among
	// the events the outage holds back.
	waitFor(t, "placement_applied for alpha", func() bool {
		return slices.ContainsFunc(mock.Events(nodeID), func(e contract.Event) bool {
			return e.Type == contract.EventPlacementApplied && e.PlacementVersion == p1.Version
		})
	})
	state := func() contract.ModelState { return n.Status().Models[0].State }

	// A crash during an outage: no requests until the runtime is back.
	down.Store(true)
	waitFor(t, "the node to see the outage", func() bool { return !n.Status().Connected })
	before := len(mock.Events(nodeID))
	n.ModelCrashed("alpha", "runtime crashed (1 of 3 allowed); restarting")
	if serving() || state() != contract.StateLoading {
		t.Fatalf("crashed model: serving %v, state %s; want refused and loading", serving(), state())
	}
	n.ModelRestarted("alpha")
	waitFor(t, "alpha serving again during the outage", serving)
	n.ModelFailed("alpha", "runtime crashed 3 times")
	if serving() || state() != contract.StateFailed {
		t.Fatalf("failed model: serving %v, state %s", serving(), state())
	}

	// Roundhouse comes back: the queued events arrive in order and the
	// heartbeat reports the failure.
	down.Store(false)
	waitFor(t, "queued events after the outage", func() bool { return len(mock.Events(nodeID)) >= before+3 })
	var got []string
	for _, e := range mock.Events(nodeID)[before:] {
		got = append(got, string(e.Type)+":"+e.Detail)
	}
	want := []string{"failed:runtime crashed (1 of 3 allowed); restarting", "ready:", "failed:runtime crashed 3 times"}
	if !slices.Equal(got[:3], want) {
		t.Fatalf("events after the outage = %q, want %q", got, want)
	}
	waitFor(t, "a heartbeat with alpha failed and the runtime unhealthy", func() bool {
		hbs := mock.Heartbeats(nodeID)
		hb := hbs[len(hbs)-1]
		return len(hb.ModelsLoaded) == 1 && hb.ModelsLoaded[0].State == contract.StateFailed && len(hb.Runtimes) == 1 && !hb.Runtimes[0].Healthy
	})

	// It stays failed until the placement changes, then it is retried.
	time.Sleep(200 * time.Millisecond)
	if state() != contract.StateFailed {
		t.Fatalf("failed model came back without a placement change: %s", state())
	}
	if _, err := mock.SetPlacement(nodeID, []contract.PlacedModel{alpha}); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "alpha serving after the next placement", serving)

	// An update with a forged signature is refused; a signed one is
	// installed after the drain and ends Run.
	newBin := []byte("new tender")
	_, forger, _ := ed25519.GenerateKey(nil)
	newSum := sha256.Sum256(newBin)
	sign := func(k ed25519.PrivateKey, version string) string {
		return base64.StdEncoding.EncodeToString(ed25519.Sign(k, update.Message(version, hex.EncodeToString(newSum[:]))))
	}
	mock.SetTenderUpdate(nodeID, "0.0.1-test", newBin, sign(forger, "0.0.1-test"))
	waitFor(t, "the forged update reported", func() bool {
		return slices.ContainsFunc(mock.Events(nodeID), func(e contract.Event) bool {
			return e.Type == contract.EventFailed && strings.Contains(e.Detail, "signature") &&
				e.TenderVersion == "0.0.1-test" && e.UpdateResult == contract.UpdateRejected
		})
	})
	if b, _ := os.ReadFile(bin); string(b) != "old" || !serving() {
		t.Fatal("a forged update changed the binary or stopped serving")
	}
	// The node refuses 0.0.1-test from now on, so the signed release goes
	// out as another version.
	mock.SetTenderUpdate(nodeID, "0.0.2-test", newBin, sign(releaseKey, "0.0.2-test"))
	waitFor(t, "the update installed", func() bool { b, _ := os.ReadFile(bin); return string(b) == "new tender" })
	waitFor(t, "Run to end so the service manager starts the new binary", func() bool {
		code, _ := infer(t, mock, nodeID, proxyURL, "alpha")
		return code == 0
	})
	if m, err := update.ReadMarker(dir); err != nil || m.State != update.Pending || m.To != "0.0.2-test" {
		t.Fatalf("update marker = %+v, %v; want pending for 0.0.2-test", m, err)
	}
	if !fake.Loaded("alpha") {
		t.Fatal("the update unloaded alpha; the new Tender should adopt it")
	}
}

// TestLostUpdateResultIsSentAgain: the rolled_back result of an update is
// lost, here refused by Roundhouse and then the node restarts. Roundhouse keeps
// offering the version until it hears a final result, holding back updates on
// every other node, so the node sends the result again while the offer stands.
func TestLostUpdateResultIsSentAgain(t *testing.T) {
	c, err := mockroundhouse.LoadContract("../../api/openapi.yaml")
	if err != nil {
		t.Fatal(err)
	}
	mock, err := mockroundhouse.New(mockroundhouse.Options{Contract: c})
	if err != nil {
		t.Fatal(err)
	}
	var refuse atomic.Bool
	var refused atomic.Int32
	rh := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if refuse.Load() && strings.HasSuffix(r.URL.Path, "/events") {
			refused.Add(1)
			http.Error(w, `{"message":"refused"}`, http.StatusUnprocessableEntity)
			return
		}
		mock.ServeHTTP(w, r)
	}))
	defer rh.Close()
	id, _ := identity.Generate()
	client := control.New(rh.URL, id, "")
	enr, err := client.Enroll(context.Background(), mock.IssueJoinToken(), "test-node", "0.0.0-test", "http://127.0.0.1:8740")
	if err != nil {
		t.Fatal(err)
	}
	nodeID := enr.NodeID
	dir := t.TempDir()
	st := &state.State{NodeID: nodeID, RoundhousePublicKey: enr.RoundhousePublicKey}

	// 0.0.3-test was installed and rolled back, and Roundhouse still offers it.
	data, _ := json.Marshal(update.Marker{State: update.RolledBack, From: "0.0.0-test", To: "0.0.3-test", Reason: "no healthy heartbeat"})
	if err := os.WriteFile(update.MarkerPath(dir), data, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := mock.SetTenderUpdate(nodeID, "0.0.3-test", []byte("bad tender"), "c2ln"); err != nil {
		t.Fatal(err)
	}
	upd := &update.Updater{Binary: filepath.Join(dir, "tender"), Dir: dir, Version: "0.0.0-test",
		Unwatch: func() error { return nil }, Logger: slog.New(slog.NewTextHandler(io.Discard, nil))}
	fake := runtimetest.New(contract.LlamaCpp)
	defer fake.Close()
	rolledBack := func() int {
		n := 0
		for _, e := range mock.Events(nodeID) {
			if e.Type == contract.EventFailed && e.TenderVersion == "0.0.3-test" && e.UpdateResult == contract.UpdateRolledBack {
				n++
			}
		}
		return n
	}

	refuse.Store(true)
	stop, _, _ := startNode(t, client, st, filepath.Join(dir, "state.json"), fake, upd)
	waitFor(t, "Roundhouse to refuse the events", func() bool { return refused.Load() > 0 })
	stop()
	refuse.Store(false)

	stop, _, _ = startNode(t, client, st, filepath.Join(dir, "state.json"), fake, upd)
	defer stop()
	waitFor(t, "the rolled_back result to arrive", func() bool { return rolledBack() > 0 })
	reply, err := client.Heartbeat(context.Background(), contract.Heartbeat{TenderVersion: "0.0.0-test", Hardware: contract.Hardware{OS: "linux", Accelerator: "cpu"},
		Runtimes: []contract.RuntimeStatus{}, ModelsOnDisk: []string{}, ModelsLoaded: []contract.LoadedModel{}})
	if err != nil || reply.TenderVersionWanted != "" {
		t.Fatalf("heartbeat reply after the result = %+v, %v; want the offer closed", reply, err)
	}
	time.Sleep(300 * time.Millisecond) // several heartbeats
	if n := rolledBack(); n != 1 {
		t.Fatalf("rolled_back sent %d times, want once", n)
	}
}

// startNode runs a node in the background and returns a function that stops
// it and waits for Run to return, the proxy's base URL and the node.
func startNode(t *testing.T, client *control.Client, st *state.State, stateFile string, ad runtime.Adapter, upd *update.Updater) (func(), string, *node.Node) {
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
		DrainTimeout:  5 * time.Second,
		Updater:       upd,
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
		if err := <-exited; err != nil && !(upd != nil && errors.Is(err, node.ErrUpdated)) {
			t.Errorf("Run returned %v, want nil on shutdown", err)
		}
	}, "http://" + ln.Addr().String(), n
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
