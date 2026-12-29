package vllm

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/download"
	"github.com/hickoryflow/tender/internal/runtime/pyrt"
)

// fakePython stands in for the venv's Python: it "unpacks" by creating the
// destination, and answers the driver probe with $TENDER_FAKE_PROBE, but only
// when the compat libraries come first on LD_LIBRARY_PATH.
const fakePython = `#!/bin/sh
if [ $# -eq 6 ]; then mkdir -p "$5" && touch "$5/libcuda.so.1"; exit 0; fi
case "$LD_LIBRARY_PATH" in
*/cuda-compat/13.2/lib|*/cuda-compat/13.2/lib:*) echo "$TENDER_FAKE_PROBE" ;;
*) echo "999 0" ;;
esac
`

// The GPU's answer to the forward-compat libraries decides what Tender
// records: error 804, or a driver still below the runtime's CUDA, is recorded
// as unavailable and refuses vllm placements from then on without trying
// again; success puts the libraries first for vLLM; any other error records
// nothing, so a later install tries again.
func TestForwardCompat(t *testing.T) {
	deb := []byte("a stand-in for cuda-compat-13-2.deb")
	sum := sha256.Sum256(deb)
	var fetches atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fetches.Add(1)
		w.Write(deb)
	}))
	defer srv.Close()
	saved := compatDebs["13.2"][runtime.GOARCH]
	compatDebs["13.2"][runtime.GOARCH] = [2]string{srv.URL + "/cuda-compat.deb", hex.EncodeToString(sum[:])}
	defer func() { compatDebs["13.2"][runtime.GOARCH] = saved }()

	venv := t.TempDir()
	if err := os.MkdirAll(filepath.Join(venv, "venv", "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "venv", "bin", "python"), []byte(fakePython), 0o755); err != nil {
		t.Fatal(err)
	}
	model := contract.PlacedModel{Model: "qwen4", Runtime: contract.VLLM, RuntimeVersion: PinnedVersion}
	const refusal = "driver CUDA 13.0 is older than runtime CUDA 13.2 and forward compatibility is unavailable on this GPU"

	for _, c := range []struct {
		probe          string
		err, recorded  bool
		usable, refuse bool
	}{
		{probe: "0 13020", recorded: true, usable: true},
		{probe: "804 0", err: true, recorded: true, refuse: true},
		{probe: "0 13000", err: true, recorded: true, refuse: true}, // the libraries didn't take effect
		{probe: "100 0", err: true},                                 // no device right now: try again later
	} {
		t.Setenv("TENDER_FAKE_PROBE", c.probe)
		rt := t.TempDir()
		a := New(Config{RuntimeDir: rt, Driver: func() (string, string) { return "580.196.07", "13.0" }})
		if err := a.CheckModel(model); err != nil {
			t.Fatalf("%s: CheckModel before trying compat: %v", c.probe, err)
		}
		err := a.ensureCompat(context.Background(), "13.2", venv)
		if (err != nil) != c.err || (c.refuse && (!errors.Is(err, ErrCompatUnavailable) || !strings.Contains(err.Error(), refusal))) {
			t.Errorf("%s: ensureCompat = %v", c.probe, err)
		}
		rec, ok := ReadCompat(rt, "13.2")
		if ok != c.recorded || rec.Usable != c.usable {
			t.Errorf("%s: recorded %v %+v, want recorded %v usable %v", c.probe, ok, rec, c.recorded, c.usable)
		}
		lib := a.compatLib("13.2")
		if (lib == filepath.Join(rt, "cuda-compat", "13.2", "lib")) != c.usable || (!c.usable && lib != "") {
			t.Errorf("%s: compatLib = %q", c.probe, lib)
		}
		err = a.CheckModel(model)
		if (err != nil) != c.refuse || (c.refuse && !strings.Contains(err.Error(), refusal)) {
			t.Errorf("%s: CheckModel after = %v, want refusal %v", c.probe, err, c.refuse)
		}
		if status, cuda := CompatStatus(rt); (status == "usable") != c.usable || (c.usable && cuda != "13.2") || (c.refuse && status != "unavailable") {
			t.Errorf("%s: CompatStatus = %q %q", c.probe, status, cuda)
		}
		// A recorded answer is final: no second download or probe.
		before := fetches.Load()
		if err2 := a.ensureCompat(context.Background(), "13.2", venv); c.recorded && (fetches.Load() != before || (err2 != nil) != c.refuse) {
			t.Errorf("%s: second ensureCompat = %v after %d more downloads", c.probe, err2, fetches.Load()-before)
		}
	}

	// An install made before Tender had forward compatibility (v0.2.21) gets
	// it when a model loads, since the placement loop doesn't reinstall a
	// version it already has.
	t.Setenv("TENDER_FAKE_PROBE", "0 13020")
	rt := t.TempDir()
	old := filepath.Join(rt, "vllm", PinnedVersion)
	if err := os.MkdirAll(filepath.Join(old, "venv", "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(old, "venv", "bin", "python"), []byte(fakePython), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := pyrt.WriteMarker(old, pyrt.Marker{Version: PinnedVersion, Accelerator: "cuda", Packages: "vllm " + PinnedVersion, CUDA: "13.2"}); err != nil {
		t.Fatal(err)
	}
	a := New(Config{RuntimeDir: rt, ModelDir: t.TempDir(), Driver: func() (string, string) { return "580.196.07", "13.0" }})
	a.Load(context.Background(), model) // fails later: the model has no files
	if rec, ok := ReadCompat(rt, "13.2"); !ok || !rec.Usable {
		t.Errorf("Load on an old install: compat recorded %v %+v", ok, rec)
	}
	if m, err := pyrt.ReadMarker(old); err != nil || m.Compat == "" {
		t.Errorf("Load on an old install: marker %+v %v, want compat noted", m, err)
	}

	// A driver that supports the runtime's CUDA needs no compat at all.
	a = New(Config{RuntimeDir: t.TempDir(), Driver: func() (string, string) { return "595.112.13", "13.2" }})
	if a.needsCompat("13.2") || a.compatLib("13.2") != "" {
		t.Error("a 13.2 driver gets the compat libraries")
	}
}

// Tokenizer and tool call settings reach vllm serve only when the placed
// vLLM has the mode (without remote code) or parser, and the tokenizer path
// stays inside the model's files.
func TestTokenizerSettings(t *testing.T) {
	a := New(Config{Accelerator: "cpu"})
	for _, c := range []struct {
		version, mode, path string
		ok                  bool
	}{
		{PinnedVersion, "hf", "tokenizer-compat", true},
		{PinnedVersion, "ergo", "", true},
		{"0.35.0", "ergo", "", false},
		{PinnedVersion, "qwen4", "", false}, // needs the repo's Python
		{PinnedVersion, "", "../other-model", false},
		{PinnedVersion, "", "tok/../../etc", false},
		{PinnedVersion, "", "/etc", false},
		{PinnedVersion, "", "sub/tokenizer", true},
		{"0.35.0", "tool:granite-20b-fc", "", true},
		{"0.35.0", "tool:qwen4", "", false}, // came with 0.36.0
		{PinnedVersion, "tool:qwen4", "", true},
		{PinnedVersion, "tool:qwen", "", false},
	} {
		m := contract.PlacedModel{Model: "q", Runtime: contract.VLLM, RuntimeVersion: c.version, TokenizerMode: c.mode, Tokenizer: c.path}
		if strings.HasPrefix(c.mode, "tool:") { // a tool call parser case
			m.TokenizerMode, m.ToolCallParser = "", strings.TrimPrefix(c.mode, "tool:")
		}
		if err := a.CheckModel(m); (err == nil) != c.ok {
			t.Errorf("vLLM %s mode %q tokenizer %q: CheckModel = %v, want ok %v", c.version, c.mode, c.path, err, c.ok)
		}
	}
	args := strings.Join(serverArgs("/models/q", "/models/q/tokenizer-compat", contract.PlacedModel{Model: "q", TokenizerMode: "hf", Tokenizer: "tokenizer-compat", ToolCallParser: "qwen4"}, 8000, ""), " ")
	if !strings.Contains(args, "--enable-auto-tool-choice --tool-call-parser qwen4 --tokenizer-mode hf --tokenizer /models/q/tokenizer-compat") {
		t.Errorf("serverArgs = %s", args)
	}
}

// The pinned cuda-compat package unpacks to just its libraries, with their
// symlinks, through the extraction script Tender runs with the venv's Python.
// It needs the network and python3, so it runs only with TENDER_TEST_VLLM=1.
func TestExtractRealCompatDeb(t *testing.T) {
	if os.Getenv("TENDER_TEST_VLLM") == "" {
		t.Skip("set TENDER_TEST_VLLM=1 to download and unpack the pinned cuda-compat package")
	}
	pin := compatDebs["13.2"][runtime.GOARCH]
	cache, _ := os.UserCacheDir()
	deb := filepath.Join(cache, "tender-test", "cuda-compat", filepath.Base(pin[0]))
	if err := download.Fetch(context.Background(), nil, pin[0], deb, pin[1], nil); err != nil {
		t.Fatal(err)
	}
	lib := filepath.Join(t.TempDir(), "lib")
	if out, err := exec.Command("python3", "-I", "-c", extractCompat, deb, lib, "./usr/local/cuda-13.2/compat/").CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	target, err := os.Readlink(filepath.Join(lib, "libcuda.so.1"))
	if err != nil || target != "libcuda.so."+compatDriver {
		t.Fatalf("libcuda.so.1 -> %q, %v", target, err)
	}
	for _, f := range []string{"libcuda.so." + compatDriver, "libnvidia-ptxjitcompiler.so.1"} {
		if fi, err := os.Stat(filepath.Join(lib, f)); err != nil || fi.Size() == 0 {
			t.Errorf("%s: %v", f, err)
		}
	}
	entries, _ := os.ReadDir(filepath.Dir(lib))
	if len(entries) != 1 {
		t.Errorf("unpacking left %d entries beside lib", len(entries)-1)
	}
}
