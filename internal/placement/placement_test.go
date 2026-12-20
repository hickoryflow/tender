package placement

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/runtimetest"
	"github.com/hickoryflow/tender/internal/state"
)

func TestFitMemory(t *testing.T) {
	fake := runtimetest.New(contract.MLX)
	defer fake.Close()
	var capMB int64
	l := New(Config{
		Adapters:    []runtime.Adapter{fake},
		Resources:   func() (int64, int64) { return 14000, 1 << 20 },
		MemoryCapMB: func() int64 { return capMB },
		State:       &state.State{},
	})
	pm := func(name string, memMB, sizeMB int64) contract.PlacedModel {
		return contract.PlacedModel{Model: name, Runtime: contract.MLX, MemoryMB: memMB, SizeMB: sizeMB}
	}
	var reserve int64
	fits := func(add []contract.PlacedModel, remove []string, cur map[string]model) bool {
		return l.fit(context.Background(), add, remove, cur, reserve) == ""
	}

	// The incident: a typed 8000 MB for 18434 MB of weights needs 20277 MB,
	// more than the 14000 MB free, so it is refused before downloading.
	if fits([]contract.PlacedModel{pm("qwen", 8000, 18434)}, nil, nil) {
		t.Error("18 GB of weights fit in 14 GB free")
	}
	// Weights of 12000 MB need 13200 MB, which fits.
	if !fits([]contract.PlacedModel{pm("small", 8000, 12000)}, nil, nil) {
		t.Error("12 GB of weights did not fit in 14 GB free")
	}

	// A 2000 MB reserve leaves 12000 of the 14000 MB free: 13200 MB no longer
	// fits, 11000 MB does.
	reserve = 2000
	if fits([]contract.PlacedModel{pm("small", 8000, 12000)}, nil, nil) {
		t.Error("13200 MB fit in 14000 MB free with 2000 MB reserved")
	}
	if !fits([]contract.PlacedModel{pm("small", 11000, 0)}, nil, nil) {
		t.Error("11000 MB did not fit in 14000 MB free with 2000 MB reserved")
	}
	reserve = 0

	// Apple silicon, 16 GB: the GPU may use 10922 MB whatever is free. A model
	// that stays loaded holds 4000 MB of it, so 7000 MB more does not fit,
	// but does once that model is removed.
	capMB = 10922
	cur := map[string]model{"old": {spec: pm("old", 4000, 0), state: contract.StateReady}}
	if fits([]contract.PlacedModel{pm("new", 7000, 0)}, nil, cur) {
		t.Error("7000 MB fit beside 4000 MB in a 10922 MB GPU share")
	}
	if !fits([]contract.PlacedModel{pm("new", 7000, 0)}, []string{"old"}, cur) {
		t.Error("7000 MB did not fit in a 10922 MB GPU share with the old model removed")
	}
	if fits([]contract.PlacedModel{pm("big", 11000, 0)}, nil, nil) {
		t.Error("11000 MB fit in a 10922 MB GPU share because 14000 MB is free")
	}
	// The reserve comes off the GPU share: 10922 - 1000 leaves 9922 MB.
	reserve = 1000
	if fits([]contract.PlacedModel{pm("new", 10000, 0)}, nil, nil) {
		t.Error("10000 MB fit in a 10922 MB GPU share with 1000 MB reserved")
	}
	if !fits([]contract.PlacedModel{pm("new", 9922, 0)}, nil, nil) {
		t.Error("9922 MB did not fit in a 10922 MB GPU share with 1000 MB reserved")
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
