package placement

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/runtimetest"
	"github.com/hickoryflow/tender/internal/runtime/vllm"
	"github.com/hickoryflow/tender/internal/state"
)

func TestFitMemory(t *testing.T) {
	fake := runtimetest.New(contract.MLX)
	defer fake.Close()
	var res Resources
	l := New(Config{
		Adapters:  []runtime.Adapter{fake},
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

	// Until pool modes ship, a pooled model is refused however much memory is free.
	res = Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20}
	pooled := pm("p", 10, 0)
	pooled.Pool = &contract.Pool{Role: contract.PoolHead, Ranks: 2, Split: "layer"}
	if reason, about := l.fit(context.Background(), add(pooled), nil, nil, 0); !strings.Contains(reason, "pooled") || about != "p" {
		t.Errorf("pooled model: reason %q about %q, want a refusal about p", reason, about)
	}

	// A refusal of two additions together is about neither.
	res = Resources{MemTotalMB: 16384, MemFreeMB: 14000}
	if reason, about := l.fit(context.Background(), add(pm("a", 8000, 0), pm("b", 8000, 0)), nil, nil, 0); reason == "" || about != "" {
		t.Errorf("two models: reason %q, about %q; want a refusal about no one model", reason, about)
	}
}

// A reasoning parser vLLM lacks would stop vllm serve from starting, so the
// placement is rejected before anything changes.
func TestReasoningParserChecked(t *testing.T) {
	l := New(Config{
		Adapters:  []runtime.Adapter{vllm.New(vllm.Config{})},
		Resources: func() Resources { return Resources{MemTotalMB: 1 << 20, MemFreeMB: 1 << 20, DiskFreeMB: 1 << 20} },
		State:     &state.State{},
	})
	for parser, fits := range map[string]bool{"": true, "qwen3": true, "deepseek_r1": true, "qwen": false, "none": false} {
		m := contract.PlacedModel{Model: "q", Runtime: contract.VLLM, MemoryMB: 1000, ReasoningParser: parser}
		reason, about := l.fit(context.Background(), []contract.PlacedModel{m}, nil, nil, 0)
		if (reason == "") != fits || (!fits && (about != "q" || !strings.Contains(reason, parser))) {
			t.Errorf("parser %q: reason %q about %q, want fits = %v", parser, reason, about, fits)
		}
	}
	a := contract.PlacedModel{Model: "q", Runtime: contract.VLLM, ReasoningParser: "qwen3"}
	b := a
	b.ReasoningParser = ""
	if same(a, b) {
		t.Error("a changed reasoning parser does not reload the model")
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
