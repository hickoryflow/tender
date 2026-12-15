package mlx

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/runtime/pyrt/pyrttest"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// TestRealModelOnMac installs the pinned mlx-lm, downloads a 4-bit
// Qwen2.5-0.5B as a model archive and serves it through load, unload, reload
// and a crash. It needs Apple silicon and the network, so it runs only with
// TENDER_TEST_MLX=1. The runtime install is kept in the user cache directory.
func TestRealModelOnMac(t *testing.T) {
	if os.Getenv("TENDER_TEST_MLX") == "" || runtime.GOOS != "darwin" {
		t.Skip("set TENDER_TEST_MLX=1 on an Apple silicon Mac to serve a real model with MLX")
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{
		RuntimeDir: filepath.Join(cache, "tender-test", "runtimes"),
		ModelDir:   t.TempDir(),
		StateDir:   t.TempDir(),
		Supervise:  supervise.Options{BaseBackoff: 100 * time.Millisecond},
	}
	a := New(cfg)
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()

	began := time.Now()
	if err := a.Install(ctx, PinnedVersion, "", ""); err != nil {
		t.Fatal(err)
	}
	inst, ok, err := a.Detect(ctx)
	if err != nil || !ok || inst.Version != PinnedVersion {
		t.Fatalf("Detect: %+v %v %v", inst, ok, err)
	}
	t.Logf("install ready after %v in %s", time.Since(began).Round(time.Second), inst.Dir)

	url, sum := pyrttest.ModelArchive(t, "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
		"config.json", "model.safetensors", "model.safetensors.index.json",
		"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
		"added_tokens.json", "vocab.json", "merges.txt")
	m := contract.PlacedModel{
		Model: "mlx-community/qwen2.5-0.5b", Runtime: contract.MLX, RuntimeVersion: PinnedVersion,
		Source: url, SHA256: sum, Context: 2048, MemoryMB: 1024,
	}
	if err := a.Download(ctx, m, nil); err != nil {
		t.Fatal(err)
	}
	models, err := a.ListModels(ctx)
	if err != nil || len(models) != 1 || models[0].Model != m.Model || models[0].SHA256 != sum {
		t.Fatalf("ListModels: %+v %v", models, err)
	}

	const marker = "ZEBRAPROMPT"
	serve := func(round string) int {
		t.Helper()
		start := time.Now()
		if err := a.Load(ctx, m); err != nil {
			t.Fatalf("%s Load: %v", round, err)
		}
		pid := a.servers.PID(m.Model)
		if err := a.Load(ctx, m); err != nil || a.servers.PID(m.Model) != pid {
			t.Fatalf("%s second Load: %v, pid %d -> %d", round, err, pid, a.servers.PID(m.Model))
		}
		if err := a.Health(ctx, m.Model); err != nil {
			t.Fatalf("%s Health: %v", round, err)
		}
		base, _ := a.Endpoint(m.Model)
		// The request names the model as placed, as the proxy forwards it.
		text := chat(t, base, m.Model, marker+" Say hello.")
		t.Logf("%s: pid %d, first reply after %v: %q", round, pid, time.Since(start).Round(time.Millisecond), text)
		return pid
	}

	pid1 := serve("first load")
	if err := a.Unload(ctx, m.Model); err != nil {
		t.Fatal(err)
	}
	if syscall.Kill(pid1, 0) == nil {
		t.Fatalf("mlx_lm %d still running after Unload", pid1)
	}
	if _, ok := a.Endpoint(m.Model); ok || a.Health(ctx, m.Model) == nil {
		t.Fatal("model still served after Unload")
	}
	if err := a.Unload(ctx, m.Model); err != nil {
		t.Fatalf("second Unload: %v", err)
	}

	pid2 := serve("reload")
	syscall.Kill(pid2, syscall.SIGKILL)
	deadline := time.Now().Add(time.Minute)
	for p := a.servers.PID(m.Model); p == 0 || p == pid2; p = a.servers.PID(m.Model) {
		if time.Now().After(deadline) {
			t.Fatal("no restart after a crash")
		}
		time.Sleep(100 * time.Millisecond)
	}
	pid3 := serve("after crash")

	// Tender restarts: a new adapter adopts the running server.
	a.Detach()
	b := New(cfg)
	if err := b.Load(ctx, m); err != nil {
		t.Fatal(err)
	}
	if got := b.servers.PID(m.Model); got != pid3 {
		t.Fatalf("restarted adapter runs pid %d, want adopted pid %d", got, pid3)
	}
	if err := b.Unload(ctx, m.Model); err != nil {
		t.Fatal(err)
	}
	if syscall.Kill(pid3, 0) == nil {
		t.Fatalf("adopted mlx_lm %d still running after Unload", pid3)
	}

	log, err := os.ReadFile(filepath.Join(cfg.StateDir, "mlx", "mlx-community--qwen2.5-0.5b.log"))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(log, []byte(marker)) {
		t.Fatal("mlx_lm log holds prompt text")
	}
	t.Logf("server log, %d bytes:\n%s", len(log), log)
}

func chat(t *testing.T, base, model, prompt string) string {
	t.Helper()
	body, _ := json.Marshal(map[string]any{
		"model":      model,
		"messages":   []map[string]string{{"role": "user", "content": prompt}},
		"max_tokens": 12,
	})
	resp, err := http.Post(base+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var out struct {
		Model   string `json:"model"`
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || resp.StatusCode != 200 || len(out.Choices) != 1 || strings.TrimSpace(out.Choices[0].Message.Content) == "" {
		t.Fatalf("chat: %s %+v %v", resp.Status, out, err)
	}
	return out.Choices[0].Message.Content
}
