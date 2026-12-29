package llamacpp

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

// forbidden are the llama-server options that write prompts or KV state to
// disk or log request content. The proxy relies on none of them being set.
var forbidden = []string{
	"--slot-save-path", "--lookup-cache-dynamic", "-lcd", "--log-file",
	"--log-prompts-dir", "-v", "--verbose", "--log-verbose", "--metrics", "--props",
}

func checkServerFlags(t *testing.T, args, env []string) {
	t.Helper()
	for _, f := range forbidden {
		if slices.Contains(args, f) {
			t.Errorf("llama-server started with %s", f)
		}
	}
	for _, want := range [][]string{
		{"--host", "127.0.0.1"},
		{"--cache-ram", "0"},
		{"--log-verbosity", "2"},
		{"--no-slots"},
		{"--offline"},
	} {
		i := slices.Index(args, want[0])
		if i < 0 || (len(want) == 2 && (i+1 >= len(args) || args[i+1] != want[1])) {
			t.Errorf("llama-server args lack %v: %q", want, args)
		}
	}
	for _, kv := range env {
		if strings.HasPrefix(kv, "LLAMA_") || strings.HasPrefix(kv, "HF_") {
			t.Errorf("llama-server environment has %s", kv)
		}
	}
}

// The proxy sends cache_prompt:false for no_store requests but cannot stop
// llama-server's own disk writes and logging, so the adapter must start it
// with them off, even when Tender's environment asks for them.
func TestServerFlagsKeepPromptsOffDiskAndOutOfLogs(t *testing.T) {
	t.Setenv("LLAMA_ARG_LOG_FILE", "/tmp/llama.log")
	t.Setenv("LLAMA_ARG_SLOT_SAVE_PATH", "/tmp/slots")
	t.Setenv("LLAMA_ARG_LOG_VERBOSITY", "5")
	t.Setenv("HF_TOKEN", "x")
	checkServerFlags(t, serverArgs("/models/m.gguf", "m", 41001, 4096, false), serverEnv())

	// --embeddings restricts llama-server to embeddings: an embedding model
	// can't come up without it, and a chat model must not get it.
	if slices.Contains(serverArgs("/models/m.gguf", "m", 41001, 4096, false), "--embeddings") {
		t.Error("chat model started with --embeddings")
	}
	if !slices.Contains(serverArgs("/models/e.gguf", "e", 41001, 4096, true), "--embeddings") {
		t.Error("embedding model started without --embeddings")
	}
}

const (
	tinyModelURL    = "https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories260K.gguf"
	tinyModelSHA256 = "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"
)

// TestRealModelLoadUnloadReload installs the pinned llama.cpp CPU build,
// downloads a 1.2 MB model, and serves it twice in the same test process. It
// needs network access; -short skips it. The runtime install is kept in the
// user cache directory so later runs skip the 24 MB download.
func TestRealModelLoadUnloadReload(t *testing.T) {
	if testing.Short() {
		t.Skip("downloads llama.cpp and a model")
	}
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		t.Skip("llama.cpp builds are pinned for Linux and macOS only")
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	accel := "cpu"
	if runtime.GOOS == "darwin" {
		accel = "metal"
	}
	cfg := Config{
		RuntimeDir:  filepath.Join(cache, "tender-test", "runtimes"),
		ModelDir:    t.TempDir(),
		StateDir:    t.TempDir(),
		Accelerator: accel,
	}
	a := New(cfg)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	if err := a.Install(ctx, PinnedVersion, nil); err != nil {
		t.Fatal(err)
	}
	if inst, ok, err := a.Detect(ctx); err != nil || !ok || inst.Version != PinnedVersion {
		t.Fatalf("Detect: %+v %v %v", inst, ok, err)
	}

	m := contract.PlacedModel{
		Model: "tiny/stories260K", Runtime: contract.LlamaCpp, RuntimeVersion: PinnedVersion,
		Source: tinyModelURL, SHA256: tinyModelSHA256, Context: 256,
	}
	var lastDone int64
	if err := a.Download(ctx, m, func(done, total int64) { lastDone = done }); err != nil {
		t.Fatal(err)
	}
	models, err := a.ListModels(ctx)
	if err != nil || len(models) != 1 || models[0].Model != m.Model || models[0].SHA256 != tinyModelSHA256 || models[0].Bytes != lastDone {
		t.Fatalf("ListModels: %+v %v (downloaded %d bytes)", models, err, lastDone)
	}

	const marker = "ZEBRAPROMPT"
	serve := func(round string) int {
		t.Helper()
		if err := a.Load(ctx, m); err != nil {
			t.Fatalf("%s Load: %v", round, err)
		}
		// Loading again while running is a no-op.
		pid := a.procs[m.Model].proc.PID()
		if err := a.Load(ctx, m); err != nil || a.procs[m.Model].proc.PID() != pid {
			t.Fatalf("%s second Load: %v, pid %d -> %d", round, err, pid, a.procs[m.Model].proc.PID())
		}
		waitHealthy(t, ctx, a, m.Model)
		base, _ := a.Endpoint(m.Model)
		text := complete(t, base, marker+" Once upon a time")
		t.Logf("%s: pid %d at %s completed %q", round, pid, base, text)
		if slots, ok := a.Slots(ctx, m); !ok || slots < 1 {
			t.Errorf("%s: Slots = %d %v, want llama-server's total_slots", round, slots, ok)
		}
		if runtime.GOOS == "linux" {
			// The real process got the flags the unit test checks.
			args := procStrings(t, pid, "cmdline")[1:]
			checkServerFlags(t, args, procStrings(t, pid, "environ"))
		}
		return pid
	}

	pid1 := serve("first load")
	if err := a.Unload(ctx, m.Model); err != nil {
		t.Fatal(err)
	}
	if _, ok := a.Endpoint(m.Model); ok {
		t.Fatal("Endpoint still set after Unload")
	}
	if err := a.Health(ctx, m.Model); err == nil {
		t.Fatal("Health passed after Unload")
	}
	if processAlive(pid1) {
		t.Fatalf("llama-server %d still running after Unload", pid1)
	}
	if err := a.Unload(ctx, m.Model); err != nil {
		t.Fatalf("second Unload: %v", err)
	}

	pid2 := serve("reload")

	// Tender restarts: a new adapter adopts the running server instead of
	// starting another.
	a.Detach()
	b := New(cfg)
	if err := b.Load(ctx, m); err != nil {
		t.Fatal(err)
	}
	if got := b.procs[m.Model].proc.PID(); got != pid2 {
		t.Fatalf("restarted adapter runs pid %d, want adopted pid %d", got, pid2)
	}
	waitHealthy(t, ctx, b, m.Model)
	if err := b.Unload(ctx, m.Model); err != nil {
		t.Fatal(err)
	}
	if processAlive(pid2) {
		t.Fatalf("adopted llama-server %d still running after Unload", pid2)
	}

	log, err := os.ReadFile(filepath.Join(cfg.StateDir, "llamacpp", "tiny--stories260K.log"))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(log, []byte(marker)) || bytes.Contains(log, []byte("Once upon")) {
		t.Fatal("llama-server log holds prompt text")
	}
}

func waitHealthy(t *testing.T, ctx context.Context, a *Adapter, model string) {
	t.Helper()
	var err error
	for range 300 {
		if err = a.Health(ctx, model); err == nil {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatalf("never healthy: %v", err)
}

func complete(t *testing.T, base, prompt string) string {
	t.Helper()
	body, _ := json.Marshal(map[string]any{"prompt": prompt, "max_tokens": 12, "cache_prompt": false})
	resp, err := http.Post(base+"/v1/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out struct {
		Choices []struct{ Text string } `json:"choices"`
		Usage   struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || resp.StatusCode != 200 {
		t.Fatalf("completion: %s %v", resp.Status, err)
	}
	if len(out.Choices) != 1 || strings.TrimSpace(out.Choices[0].Text) == "" || out.Usage.CompletionTokens == 0 {
		t.Fatalf("empty completion: %+v", out)
	}
	return out.Choices[0].Text
}

func procStrings(t *testing.T, pid int, file string) []string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), file))
	if err != nil {
		t.Fatal(err)
	}
	return strings.Split(strings.TrimRight(string(b), "\x00"), "\x00")
}

func processAlive(pid int) bool {
	if runtime.GOOS != "linux" {
		return false
	}
	b, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	// A zombie (state Z) has exited.
	return err == nil && !strings.Contains(string(b), ") Z ")
}
