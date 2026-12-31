package placement

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/llamacpp"
	"github.com/hickoryflow/tender/internal/runtime/runtimetest"
	"github.com/hickoryflow/tender/internal/runtime/vllm"
	"github.com/hickoryflow/tender/internal/state"
)

func TestFitMemory(t *testing.T) {
	fake, flare := runtimetest.New(contract.MLX), runtimetest.New(contract.Flare)
	defer fake.Close()
	defer flare.Close()
	var res Resources
	l := New(Config{
		Adapters:  []runtime.Adapter{fake, flare},
		Resources: func() Resources { r := res; r.DiskFreeMB = 1 << 20; return r },
		State:     &state.State{},
	})
	pm := func(name string, memMB, sizeMB int64) contract.PlacedModel {
		return contract.PlacedModel{Model: name, Runtime: contract.MLX, MemoryMB: memMB, SizeMB: sizeMB}
	}
	add := func(m ...contract.PlacedModel) []contract.PlacedModel { return m }
	loaded := map[string]model{"old": {spec: pm("old", 10000, 0), state: contract.StateReady}}
	for _, c := range []struct {
		name    string
		res     Resources
		reserve int64
		add     []contract.PlacedModel
		remove  []string
		cur     map[string]model
		fits    bool
	}{
		// The incident: a typed 8000 MB for 18434 MB of weights needs 20277 MB.
		{"weights over free", Resources{MemTotalMB: 16384, MemFreeMB: 14000}, 0, add(pm("qwen", 8000, 18434)), nil, nil, false},
		{"weights fit", Resources{MemTotalMB: 16384, MemFreeMB: 14000}, 0, add(pm("qwen", 8000, 12000)), nil, nil, true},
		// A flare core's 40000 MB of files are mostly tables left on disk, so
		// alone on a node only its 8000 MB of memory counts.
		{"flare tables on disk", Resources{MemTotalMB: 16384, MemFreeMB: 14000}, 0, add(contract.PlacedModel{Model: "core", Runtime: contract.Flare, MemoryMB: 8000, SizeMB: 40000}), nil, nil, true},

		// 32 GB with an 8 GB reserve: models may use 24000 MB in all. A game
		// already holds 10000 MB, so 22000 MB is free: 22000 fits (taking the
		// reserve off free memory would allow only 14000), 22001 does not.
		{"reserve off total", Resources{MemTotalMB: 32000, MemFreeMB: 22000}, 8000, add(pm("a", 22000, 0)), nil, nil, true},
		{"free memory still checked", Resources{MemTotalMB: 32000, MemFreeMB: 22000}, 8000, add(pm("a", 22001, 0)), nil, nil, false},
		// 10000 MB loaded plus 14001 MB is over the 24000 MB budget; 14000 is not.
		{"budget counts loaded models", Resources{MemTotalMB: 32000, MemFreeMB: 20000}, 8000, add(pm("a", 14001, 0)), nil, loaded, false},
		{"budget exactly met", Resources{MemTotalMB: 32000, MemFreeMB: 20000}, 8000, add(pm("a", 14000, 0)), nil, loaded, true},
		// Removing the loaded model frees its 10000 MB for both checks.
		{"removed model frees memory", Resources{MemTotalMB: 32000, MemFreeMB: 12000}, 8000, add(pm("a", 22000, 0)), []string{"old"}, loaded, true},

		// A 24 GB NVIDIA card with a game holding 18000 MB of it: plenty of free
		// system memory doesn't help a 10000 MB model.
		{"discrete GPU full", Resources{MemTotalMB: 64000, MemFreeMB: 60000, GPUTotalMB: 24000, GPUFreeMB: 6000}, 0, add(pm("a", 10000, 0)), nil, nil, false},
		{"discrete GPU free", Resources{MemTotalMB: 64000, MemFreeMB: 60000, GPUTotalMB: 24000, GPUFreeMB: 12000}, 0, add(pm("a", 10000, 0)), nil, nil, true},
		// The reserve comes off the card: 24000 - 4000 leaves 20000 MB.
		{"discrete GPU reserve", Resources{MemTotalMB: 64000, MemFreeMB: 60000, GPUTotalMB: 24000, GPUFreeMB: 24000}, 4000, add(pm("a", 20001, 0)), nil, nil, false},

		// A 16 GB Mac: the GPU may use 10922 MB. A 4000 MB reserve leaves
		// 12384 MB, more than the share, so the share still decides; an 8000 MB
		// reserve leaves 8384 MB.
		{"mac share", Resources{MemTotalMB: 16384, MemFreeMB: 14000, GPUShareMB: 10922}, 4000, add(pm("a", 10922, 0)), nil, nil, true},
		{"mac over share", Resources{MemTotalMB: 16384, MemFreeMB: 14000, GPUShareMB: 10922}, 4000, add(pm("a", 10923, 0)), nil, nil, false},
		{"mac big reserve", Resources{MemTotalMB: 16384, MemFreeMB: 14000, GPUShareMB: 10922}, 8000, add(pm("a", 8385, 0)), nil, nil, false},
		// An app holding memory leaves 6000 MB available: 8000 MB doesn't fit
		// though the share allows it.
		{"mac app open", Resources{MemTotalMB: 16384, MemFreeMB: 6000, GPUShareMB: 10922}, 0, add(pm("a", 8000, 0)), nil, nil, false},
	} {
		res = c.res
		reason, about := l.fit(context.Background(), c.add, c.remove, c.cur, c.reserve)
		if (reason == "") != c.fits {
			t.Errorf("%s: fits = %v (%q), want %v", c.name, reason == "", reason, c.fits)
		}
		if !c.fits && about != c.add[0].Model {
			t.Errorf("%s: refusal names model %q, want %q", c.name, about, c.add[0].Model)
		}
	}

	// A refusal of two additions together is about neither.
	res = Resources{MemTotalMB: 16384, MemFreeMB: 14000}
	if reason, about := l.fit(context.Background(), add(pm("a", 8000, 0), pm("b", 8000, 0)), nil, nil, 0); reason == "" || about != "" {
		t.Errorf("two models: reason %q, about %q; want a refusal about no one model", reason, about)
	}
}

// A pooled rank is refused when the pool is inconsistent or would bind
// outside the node's RDMA-backed links; its memory floor and disk count only
// its own part of the weights.
func TestFitPool(t *testing.T) {
	links := []contract.Link{{Interface: "enp1s0f0np0", Address: "192.0.2.1/30", RDMADevices: []string{"rocep1s0f0"}, Up: true}}
	var res Resources
	l := New(Config{
		Adapters:  []runtime.Adapter{llamacpp.New(llamacpp.Config{}), vllm.New(vllm.Config{})},
		Resources: func() Resources { return res },
		Links:     func() []contract.Link { return links },
		State:     &state.State{},
	})
	worker := func(edit func(p *contract.Pool)) contract.PlacedModel {
		m := contract.PlacedModel{Model: "big", Runtime: contract.LlamaCpp, SizeMB: 140000, MemoryMB: 1000, Pool: &contract.Pool{
			Role: contract.PoolWorker, Rank: 1, Ranks: 2, Port: 50052, Interface: "enp1s0f0np0", Address: "192.0.2.1",
			Peers: []contract.PoolPeer{{Rank: 0, Address: "192.0.2.2"}}, Split: "layer", TensorSplit: []float64{1, 1}, WeightsMB: 70000,
		}}
		if edit != nil {
			edit(m.Pool)
		}
		return m
	}
	res = Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20, DiskFreeMB: 1 << 20}
	for _, c := range []struct {
		name string
		m    contract.PlacedModel
		want string // part of the refusal; "" when it fits
	}{
		{"valid worker", worker(nil), ""},
		{"rank not below ranks", worker(func(p *contract.Pool) { p.Rank = 2 }), "not below ranks"},
		{"worker at rank 0", worker(func(p *contract.Pool) { p.Rank, p.Peers[0].Rank = 0, 1 }), "doesn't match rank"},
		{"head at rank 1", worker(func(p *contract.Pool) { p.Role = contract.PoolHead }), "doesn't match rank"},
		{"peer is itself", worker(func(p *contract.Pool) { p.Peers[0].Rank = 1 }), "each other rank once"},
		{"peer named twice", worker(func(p *contract.Pool) {
			p.Ranks, p.TensorSplit, p.Peers = 3, []float64{1, 1, 1}, append(p.Peers, p.Peers[0])
		}), "each other rank once"},
		{"peer missing", worker(func(p *contract.Pool) { p.Ranks, p.TensorSplit = 3, []float64{1, 1, 1} }), "names 1 peers for 3 ranks"},
		{"tensor split", worker(func(p *contract.Pool) { p.Split = "tensor" }), "split by layer"},
		{"tensor_split length", worker(func(p *contract.Pool) { p.TensorSplit = []float64{1} }), "tensor_split has 1"},
		{"address on the LAN", worker(func(p *contract.Pool) { p.Address = "10.0.0.5" }), "RDMA-backed links"},
		{"interface not a link", worker(func(p *contract.Pool) { p.Interface = "eth0" }), "RDMA-backed links"},
	} {
		reason, about := l.fit(context.Background(), []contract.PlacedModel{c.m}, nil, nil, 0)
		if c.want == "" && reason != "" || c.want != "" && (!strings.Contains(reason, c.want) || about != "big") {
			t.Errorf("%s: reason %q about %q, want %q", c.name, reason, about, c.want)
		}
	}

	// A vLLM worker splits tensors too, and downloads the whole 140000 MB
	// model while holding only its 70000 MB share in memory.
	v := worker(func(p *contract.Pool) { p.Split, p.TensorSplit = "tensor", nil })
	v.Runtime, v.RuntimeVersion = contract.VLLM, vllm.PinnedVersion
	for disk, fits := range map[int64]bool{140000: true, 139999: false} {
		res = Resources{MemTotalMB: 1 << 20, MemFreeMB: 77000, DiskFreeMB: disk}
		if reason, _ := l.fit(context.Background(), []contract.PlacedModel{v}, nil, nil, 0); (reason == "") != fits {
			t.Errorf("vllm worker, %d MB disk: reason %q, want fits = %v", disk, reason, fits)
		}
	}

	// The floor is the rank's 70000 MB of weights plus 10%, not the whole
	// 140000 MB model: 77000 MB fits, 76999 doesn't.
	for free, fits := range map[int64]bool{77000: true, 76999: false} {
		res = Resources{MemTotalMB: 1 << 20, MemFreeMB: free, DiskFreeMB: 1 << 20}
		if reason, _ := l.fit(context.Background(), []contract.PlacedModel{worker(nil)}, nil, nil, 0); (reason == "") != fits {
			t.Errorf("%d MB free: reason %q, want fits = %v", free, reason, fits)
		}
	}
	// A llama.cpp worker downloads nothing but caches its 70000 MB of tensors.
	for disk, fits := range map[int64]bool{70000: true, 69999: false} {
		res = Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20, DiskFreeMB: disk}
		if reason, _ := l.fit(context.Background(), []contract.PlacedModel{worker(nil)}, nil, nil, 0); (reason == "") != fits {
			t.Errorf("%d MB disk: reason %q, want fits = %v", disk, reason, fits)
		}
	}
}

// A llama.cpp worker rank runs without downloading, is never offered to the
// proxy or reported ready, shows in pool_ranks, and its tensor cache is
// cleared once the node runs no worker rank.
func TestPoolWorkerLifecycle(t *testing.T) {
	ctx := context.Background()
	fake := runtimetest.New(contract.LlamaCpp)
	defer fake.Close()
	var events []contract.Event
	l := New(Config{
		Adapters:  []runtime.Adapter{fake},
		Resources: func() Resources { return Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20, DiskFreeMB: 1 << 20} },
		Links:     func() []contract.Link { return []contract.Link{{Interface: "lo", Address: "127.0.0.1/8", Up: true}} },
		State:     &state.State{}, StateFile: filepath.Join(t.TempDir(), "state.json"),
		Report: func(e contract.Event) { events = append(events, e) }, Drainer: noDrain{},
	})
	m := contract.PlacedModel{Model: "big", Runtime: contract.LlamaCpp, RuntimeVersion: "b1", SHA256: "ab", SizeMB: 100, MemoryMB: 60, Pool: &contract.Pool{
		Role: contract.PoolWorker, Rank: 1, Ranks: 2, Port: 50052, Address: "127.0.0.1",
		Peers: []contract.PoolPeer{{Rank: 0, Address: "127.0.0.1"}}, Split: "layer", WeightsMB: 50,
	}}
	if err := l.Apply(ctx, contract.Placement{Version: 1, Models: []contract.PlacedModel{m}}); err != nil {
		t.Fatal(err)
	}
	if !fake.Loaded("big") || slices.Contains(fake.Calls(), "download big") {
		t.Fatalf("worker not loaded, or downloaded: %v", fake.Calls())
	}
	for _, e := range events {
		if e.Type == contract.EventReady || e.Type == contract.EventFailed {
			t.Errorf("worker reported %s: %+v", e.Type, e)
		}
	}
	if got := l.Loaded(); len(got) != 0 {
		t.Errorf("models_loaded lists the worker: %+v", got)
	}
	if _, _, _, ok := l.Endpoint("big"); ok {
		t.Error("the proxy can reach the worker")
	}
	ranks := l.PoolRanks(ctx)
	if len(ranks) != 1 || ranks[0].Role != contract.PoolWorker || ranks[0].Rank != 1 || ranks[0].State != "ready" || ranks[0].PeerReachable == nil {
		t.Errorf("pool_ranks = %+v", ranks)
	}

	// While the worker rank stays the cache stays; without it, it goes.
	if slices.Contains(fake.Calls(), "clear-pool-cache") {
		t.Error("cleared the cache while running a worker rank")
	}
	if err := l.Apply(ctx, contract.Placement{Version: 2}); err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(fake.Calls(), "clear-pool-cache") {
		t.Errorf("cache not cleared once no worker rank runs: %v", fake.Calls())
	}
}

// A reasoning parser the placed vLLM version lacks, or a vLLM version Tender
// doesn't install, would stop vllm serve from starting, so the placement is
// rejected before anything changes.
func TestReasoningParserChecked(t *testing.T) {
	l := New(Config{
		Adapters:  []runtime.Adapter{vllm.New(vllm.Config{})},
		Resources: func() Resources { return Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20, DiskFreeMB: 1 << 20} },
		State:     &state.State{},
	})
	for _, c := range []struct {
		version, parser string
		fits            bool
	}{
		{"0.35.0", "", true}, {"0.35.0", "qwen3", true}, {"0.35.0", "deepseek_r1", true},
		{"0.35.0", "qwen", false}, {"0.35.0", "none", false},
		// Qwen4's parser came with vLLM 0.36.0.
		{"0.35.0", "qwen4", false}, {"0.36.0", "qwen4", true}, {"0.36.0", "qwen3", true},
		{"0.34.0", "", false},
	} {
		m := contract.PlacedModel{Model: "q", Runtime: contract.VLLM, RuntimeVersion: c.version, MemoryMB: 1000, ReasoningParser: c.parser}
		reason, about := l.fit(context.Background(), []contract.PlacedModel{m}, nil, nil, 0)
		if (reason == "") != c.fits || (!c.fits && (about != "q" || !strings.Contains(reason, c.parser) || !strings.Contains(reason, c.version))) {
			t.Errorf("vLLM %s, parser %q: reason %q about %q, want fits = %v", c.version, c.parser, reason, about, c.fits)
		}
	}
	a := contract.PlacedModel{Model: "q", Runtime: contract.VLLM, ReasoningParser: "qwen3"}
	b := a
	b.ReasoningParser = ""
	if same(a, b) {
		t.Error("a changed reasoning parser does not reload the model")
	}
	// memory_mb sets vLLM's and flare's memory share, not llama.cpp's.
	for rt, reload := range map[contract.RuntimeName]bool{contract.VLLM: true, contract.Flare: true, contract.LlamaCpp: false} {
		a := contract.PlacedModel{Model: "q", Runtime: rt, MemoryMB: 20000}
		b := a
		b.MemoryMB = 21000
		if same(a, b) != !reload {
			t.Errorf("%s: memory_mb 20000 to 21000 reloads = %v, want %v", rt, !same(a, b), reload)
		}
	}
}

func TestWithLogTail(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.log")
	old := "earlier request: SECRET-prompt\n"
	if err := os.WriteFile(path, []byte(old), 0o600); err != nil {
		t.Fatal(err)
	}
	start := int64(len(old))
	var b strings.Builder
	for i := 1; i <= 10; i++ {
		b.WriteString("line " + string(rune('a'-1+i)) + "\n\n")
	}
	b.WriteString("ValueError: not enough memory to load weights\n")
	f, _ := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0)
	f.WriteString(b.String())
	f.Close()

	got := withLogTail(os.ErrNotExist, path, start).Error()
	want := "file does not exist; runtime log: line d | line e | line f | line g | line h | line i | line j | ValueError: not enough memory to load weights"
	if got != want {
		t.Errorf("got  %q\nwant %q", got, want)
	}
	if strings.Contains(got, "SECRET") {
		t.Error("the detail holds output from before this load")
	}
}

func TestProgressGate(t *testing.T) {
	const total = 20 << 30 // 20 GB: 1% is about 205 MB
	t0 := time.Unix(0, 0)
	var g progressGate
	sent := func(done int64, after time.Duration) bool { return g.pass(done, total, t0.Add(after)) }
	for _, c := range []struct {
		done  int64
		after time.Duration
		want  bool
	}{
		{0, 0, true},                                // the first call
		{total / 200, 5 * time.Second, false},       // 0.5%: same percent
		{total/100 + 1, time.Second, false},         // 1% but under 2 s
		{total/100 + 1, 2 * time.Second, true},      // 1% and 2 s: both
		{total * 50 / 100, 3 * time.Second, false},  // a fast link: 2 s rules
		{total * 51 / 100, 4 * time.Second, true},   //
		{total - 1, 4500 * time.Millisecond, false}, // 99%, under 2 s
		{total, 4600 * time.Millisecond, true},      // 100% always
		{total, 9 * time.Second, false},             // but only once
	} {
		if got := sent(c.done, c.after); got != c.want {
			t.Errorf("done %d at %v: sent = %v, want %v", c.done, c.after, got, c.want)
		}
	}
}

// A paused node loads nothing after a restart, until it resumes.
func TestPauseSurvivesRestart(t *testing.T) {
	ctx := context.Background()
	file := filepath.Join(t.TempDir(), "state.json")
	fake := runtimetest.New(contract.LlamaCpp)
	defer fake.Close()
	newLoop := func(st *state.State, f *runtimetest.Fake) *Loop {
		return New(Config{
			Adapters:  []runtime.Adapter{f},
			Resources: func() Resources { return Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20, DiskFreeMB: 1 << 20} },
			State:     st, StateFile: file, Report: func(contract.Event) {}, Drainer: noDrain{},
		})
	}
	l := newLoop(&state.State{}, fake)
	m := contract.PlacedModel{Model: "a", Runtime: contract.LlamaCpp, RuntimeVersion: "b1", SHA256: "ab", SizeMB: 1, MemoryMB: 10}
	if err := l.Apply(ctx, contract.Placement{Version: 1, Models: []contract.PlacedModel{m}}); err != nil || !fake.Loaded("a") {
		t.Fatalf("apply: %v, loaded %v", err, fake.Loaded("a"))
	}
	if err := l.Pause(ctx); err != nil || fake.Loaded("a") {
		t.Fatalf("pause: %v, loaded %v", err, fake.Loaded("a"))
	}

	rebooted := fake.Reboot()
	defer rebooted.Close()
	st, err := state.Load(file)
	if err != nil {
		t.Fatal(err)
	}
	l = newLoop(st, rebooted)
	if err := l.Restore(ctx); err != nil || rebooted.Loaded("a") {
		t.Fatalf("restore while paused: %v, loaded %v", err, rebooted.Loaded("a"))
	}
	if err := l.Apply(ctx, contract.Placement{Version: 2, Models: []contract.PlacedModel{m}}); err != nil || rebooted.Loaded("a") {
		t.Fatalf("placement while paused: %v, loaded %v", err, rebooted.Loaded("a"))
	}
	if err := l.Reopen(ctx); err != nil || !rebooted.Loaded("a") {
		t.Fatalf("resume: %v, loaded %v", err, rebooted.Loaded("a"))
	}
	if st, _ := state.Load(file); st.Paused {
		t.Fatal("still paused in the state file after resume")
	}
}

type noDrain struct{}

func (noDrain) DrainModel(string)                  {}
func (noDrain) ResumeModel(string)                 {}
func (noDrain) Wait(context.Context, string) error { return nil }

// A vLLM model that fails to start with its speculative_config but starts
// without it runs without it, says why with speculation_disabled, and tries
// speculation again on the next placement version. When it fails without
// speculation too, speculation isn't blamed: the model fails with the first
// error.
func TestSpeculationFallback(t *testing.T) {
	ctx := context.Background()
	fake := runtimetest.New(contract.VLLM)
	defer fake.Close()
	var starts []string // each Load attempt: model, then "+spec" or "plain"
	refuse := map[string]string{"q": "spec", "r": "all"}
	fake.Refuse = func(m contract.PlacedModel) error {
		spec := m.SpeculativeConfig != nil
		starts = append(starts, m.Model+map[bool]string{true: "+spec", false: " plain"}[spec])
		switch {
		case refuse[m.Model] == "all" && spec:
			return fmt.Errorf("fake: %s out of memory", m.Model)
		case refuse[m.Model] == "all":
			return fmt.Errorf("fake: %s still out of memory", m.Model)
		case refuse[m.Model] == "spec" && spec:
			return fmt.Errorf("fake: %s has no draft head", m.Model)
		}
		return nil
	}
	var events []contract.Event
	l := New(Config{
		Adapters:  []runtime.Adapter{fake},
		Resources: func() Resources { return Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20, DiskFreeMB: 1 << 20} },
		State:     &state.State{}, StateFile: filepath.Join(t.TempDir(), "state.json"),
		Report: func(e contract.Event) { events = append(events, e) }, Drainer: noDrain{},
	})
	sc := &contract.SpeculativeConfig{Method: "mtp", NumSpeculativeTokens: 2}
	q := contract.PlacedModel{Model: "q", Runtime: contract.VLLM, RuntimeVersion: "v1", SHA256: "ab", SizeMB: 10, MemoryMB: 60, SpeculativeConfig: sc}
	r := q
	r.Model = "r"
	apply := func(v int64, ms ...contract.PlacedModel) {
		t.Helper()
		starts, events = nil, nil
		if err := l.Apply(ctx, contract.Placement{Version: v, Models: ms}); err != nil {
			t.Fatal(err)
		}
	}
	find := func(typ contract.EventType, model string) *contract.Event {
		for i, e := range events {
			if e.Type == typ && e.Model == model {
				return &events[i]
			}
		}
		return nil
	}

	apply(1, q, r)
	if got := strings.Join(starts, ","); got != "q+spec,q plain,r+spec,r plain" {
		t.Errorf("v1 starts %s", got)
	}
	if e := find(contract.EventSpeculationDisabled, "q"); e == nil || !strings.Contains(e.Detail, "no draft head") || find(contract.EventFailed, "q") != nil {
		t.Errorf("q: speculation_disabled %+v, want it with the reason and no failure; events %+v", e, events)
	}
	if e := find(contract.EventFailed, "r"); e == nil || !strings.Contains(e.Detail, "fake: r out of memory") || find(contract.EventSpeculationDisabled, "r") != nil {
		t.Errorf("r: failed %+v, want the first start's error and no speculation_disabled; events %+v", e, events)
	}
	if got := l.Loaded(); len(got) != 2 || got[0].State != contract.StateReady || got[0].Speculation != "off" || got[1].State != contract.StateFailed {
		t.Errorf("models_loaded = %+v, want q ready with speculation off and r failed", got)
	}

	// The next placement version tries speculation again, here successfully.
	refuse = map[string]string{}
	apply(2, q)
	if got := strings.Join(starts, ","); got != "q+spec" {
		t.Errorf("v2 starts %s, want q started again with speculation", got)
	}
	if got := l.Loaded(); len(got) != 1 || got[0].Speculation != "on" {
		t.Errorf("models_loaded = %+v, want speculation on", got)
	}
	// A model running with its speculation stays as it is.
	apply(3, q)
	if len(starts) != 0 {
		t.Errorf("v3 starts %v, want none", starts)
	}
}

// Prefetch downloads a model without loading it, checks the disk limit
// counting the files already there, and never replaces another version of a
// placed model; a model the placement lists with the same sha256 is left to
// the placement.
func TestPrefetch(t *testing.T) {
	ctx := context.Background()
	fake := runtimetest.New(contract.LlamaCpp)
	defer fake.Close()
	l := New(Config{
		Adapters:    []runtime.Adapter{fake},
		Resources:   func() Resources { return Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20, DiskFreeMB: 1 << 20} },
		DiskLimitMB: 100,
		State:       &state.State{}, StateFile: filepath.Join(t.TempDir(), "state.json"),
		Report: func(contract.Event) {}, Drainer: noDrain{},
	})
	placed := contract.PlacedModel{Model: "p", Runtime: contract.LlamaCpp, RuntimeVersion: "b1", SHA256: "aa", SizeMB: 10, MemoryMB: 10}
	if err := l.Apply(ctx, contract.Placement{Version: 1, Models: []contract.PlacedModel{placed}}); err != nil {
		t.Fatal(err)
	}
	pf := func(model, sha string, mb int64) contract.PrefetchModel {
		return contract.PrefetchModel{Model: model, Runtime: contract.LlamaCpp, Source: "http://cache/" + model, SHA256: sha, SizeMB: mb}
	}
	l.SetPrefetch([]contract.PrefetchModel{
		pf("a", "a1", 60),  // 10 MB used + 60 fits the 100 MB limit
		pf("b", "b1", 40),  // then 70 + 40 doesn't
		pf("p", "bb", 10),  // another version of a placed model
		pf("p2", "aa", 10), // fits, downloaded last
	})
	for l.prefetchOne(ctx) {
	}
	calls := fake.Calls()
	if !slices.Contains(calls, "download a") || !slices.Contains(calls, "download p2") || slices.Contains(calls, "download b") || slices.Contains(calls, "load a") || fake.Loaded("a") {
		t.Errorf("calls %v: want a and p2 downloaded and not loaded, b not downloaded", calls)
	}
	got := map[string]contract.PrefetchStatus{}
	for _, s := range l.PrefetchStatus(ctx) {
		got[s.Model] = s
	}
	if _, ok := got["a"]; ok || got["b"].State != "failed" || !strings.Contains(got["b"].Detail, "of the 100 MB limit") ||
		got["p"].State != "failed" || !strings.Contains(got["p"].Detail, "is placed") {
		t.Errorf("prefetch status %+v", got)
	}

	// A prefetch of the placed version waits for the placement, and one
	// that left the list is no longer reported.
	l.SetPrefetch([]contract.PrefetchModel{pf("p", "aa", 10)})
	for l.prefetchOne(ctx) {
	}
	if s := l.PrefetchStatus(ctx); len(s) != 0 {
		t.Errorf("prefetch status %+v, want none: p is on disk from its placement", s)
	}
}
