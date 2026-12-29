package vllm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/runtime/pyrt/pyrttest"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// TestRealModelOnCPU installs the pinned vLLM CPU build, downloads
// Qwen2.5-0.5B-Instruct as a model archive and serves it through load,
// unload, reload and a crash of the API server. It needs the network, about
// 4 GB of free memory and several minutes, so it runs only with
// TENDER_TEST_VLLM=1. The runtime install is kept in the user cache directory.
func TestRealModelOnCPU(t *testing.T) {
	if os.Getenv("TENDER_TEST_VLLM") == "" {
		t.Skip("set TENDER_TEST_VLLM=1 to install vLLM and serve a real model on the CPU")
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{
		RuntimeDir:  filepath.Join(cache, "tender-test", "runtimes"),
		ModelDir:    t.TempDir(),
		StateDir:    t.TempDir(),
		Accelerator: "cpu",
		Supervise:   supervise.Options{BaseBackoff: 100 * time.Millisecond},
	}
	a := New(cfg)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Minute)
	defer cancel()

	began := time.Now()
	if err := a.Install(ctx, PinnedVersion, nil); err != nil {
		t.Fatal(err)
	}
	inst, ok, err := a.Detect(ctx)
	if err != nil || !ok || inst.Version != PinnedVersion {
		t.Fatalf("Detect: %+v %v %v", inst, ok, err)
	}
	t.Logf("install ready after %v in %s", time.Since(began).Round(time.Second), inst.Dir)

	url, sum := pyrttest.ModelArchive(t, "Qwen/Qwen2.5-0.5B-Instruct",
		"config.json", "generation_config.json", "model.safetensors",
		"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
	m := contract.PlacedModel{
		Model: "qwen/qwen2.5-0.5b", Runtime: contract.VLLM, RuntimeVersion: PinnedVersion,
		Source: url, SHA256: sum, Context: 2048, MemoryMB: 4096,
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
		text := chat(t, base, m.Model, marker+" Say hello.", http.StatusOK)
		t.Logf("%s: pid %d, %d processes in its group, ready in %v, replied %q",
			round, pid, len(group(pid)), time.Since(start).Round(time.Second), text)
		chat(t, base, "another/model", "hi", http.StatusNotFound)
		slots, ok := a.Slots(ctx, m)
		t.Logf("%s: slots %d %v", round, slots, ok)
		if !ok || slots < 1 || slots > 128 {
			t.Errorf("%s: Slots = %d %v, want vLLM's logged concurrency, at most 128 on CPU", round, slots, ok)
		}
		checkProcess(t, pid)
		return pid
	}

	pid1 := serve("first load")
	if err := a.Unload(ctx, m.Model); err != nil {
		t.Fatal(err)
	}
	if left := group(pid1); len(left) > 0 {
		t.Fatalf("processes %v of the unloaded server still running", left)
	}
	if _, ok := a.Endpoint(m.Model); ok || a.Health(ctx, m.Model) == nil {
		t.Fatal("model still served after Unload")
	}
	if err := a.Unload(ctx, m.Model); err != nil {
		t.Fatalf("second Unload: %v", err)
	}
	tmp, _ := a.tmpDir(m.Model)
	if _, err := os.Stat(tmp); !os.IsNotExist(err) {
		t.Fatalf("Unload left %s behind", tmp)
	}

	// A crash of the API server must not leave its engine core running.
	pid2 := serve("reload")
	members := group(pid2)
	if len(members) < 2 {
		t.Fatalf("want vLLM's engine processes in the group, got %v", members)
	}
	syscall.Kill(pid2, syscall.SIGKILL)
	waitFor(t, "the crashed server's engine processes to be killed", func() bool {
		for _, p := range members {
			if alive(p) {
				return false
			}
		}
		return true
	})
	t.Logf("crash of pid %d: its %d group members were killed", pid2, len(members))
	waitFor(t, "a restart", func() bool { p := a.servers.PID(m.Model); return p != 0 && p != pid2 })
	pid3 := serve("after crash")
	if err := a.Unload(ctx, m.Model); err != nil {
		t.Fatal(err)
	}
	if left := group(pid3); len(left) > 0 {
		t.Fatalf("processes %v still running after Unload", left)
	}

	log, err := os.ReadFile(filepath.Join(cfg.StateDir, "vllm", "qwen--qwen2.5-0.5b.log"))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(log, []byte(marker)) {
		t.Fatal("vLLM log holds prompt text")
	}
}

// checkProcess checks the real server's flags and environment on Linux.
func checkProcess(t *testing.T, pid int) {
	t.Helper()
	args := procStrings(t, pid, "cmdline")
	for _, want := range []string{"--disable-log-requests", "--disable-uvicorn-access-log"} {
		if !slices.Contains(args, want) {
			t.Errorf("vllm serve lacks %s: %q", want, args)
		}
	}
	if i := slices.Index(args, "--host"); i < 0 || args[i+1] != "127.0.0.1" {
		t.Errorf("vllm serve not bound to 127.0.0.1: %q", args)
	}
	for _, f := range []string{"--enable-log-outputs", "--kv-offloading-size", "--kv-transfer-config", "--enable-log-requests"} {
		if slices.Contains(args, f) {
			t.Errorf("vllm serve started with %s", f)
		}
	}
	env := procStrings(t, pid, "environ")
	if !slices.Contains(env, "HF_HUB_OFFLINE=1") {
		t.Error("vllm serve can reach the Hugging Face Hub")
	}
}

func chat(t *testing.T, base, model, prompt string, wantStatus int) string {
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
	if resp.StatusCode != wantStatus {
		t.Fatalf("chat as %s: %s, want %d", model, resp.Status, wantStatus)
	}
	if wantStatus != http.StatusOK {
		return ""
	}
	var out struct {
		Choices []struct {
			Message struct{ Content string } `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) != 1 || strings.TrimSpace(out.Choices[0].Message.Content) == "" {
		t.Fatalf("empty reply: %+v %v", out, err)
	}
	return out.Choices[0].Message.Content
}

// group lists the live processes in the process group pgid.
func group(pgid int) []int {
	var pids []int
	entries, _ := os.ReadDir("/proc")
	for _, e := range entries {
		pid, err := strconv.Atoi(e.Name())
		if err != nil {
			continue
		}
		b, err := os.ReadFile(filepath.Join("/proc", e.Name(), "stat"))
		if err != nil {
			continue
		}
		// Fields after the command name: state ppid pgrp ...
		f := strings.Fields(string(b[bytes.LastIndexByte(b, ')')+1:]))
		if len(f) > 2 && f[0] != "Z" && f[2] == strconv.Itoa(pgid) {
			pids = append(pids, pid)
		}
	}
	return pids
}

func alive(pid int) bool {
	b, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), "stat"))
	return err == nil && !strings.Contains(string(b), ") Z ")
}

func procStrings(t *testing.T, pid int, file string) []string {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("/proc", strconv.Itoa(pid), file))
	if err != nil {
		t.Fatal(err)
	}
	return strings.Split(strings.TrimRight(string(b), "\x00"), "\x00")
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Minute)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(200 * time.Millisecond)
	}
}

// slots: the last concurrency vLLM logged, rounded down, at least 1 and at
// most vLLM's own max_num_seqs default for the hardware.
func TestSlots(t *testing.T) {
	const line = "(EngineCore pid=1) INFO kv_cache_utils.py:1218] GPU KV cache size: 1,234,567 tokens, Maximum concurrency for 32,768 tokens per request: %sx\n"
	for _, c := range []struct {
		conc  string
		accel string
		memMB int64
		name  string
		cc    string
		world int
		want  int
	}{
		{"37.68", "cuda", 124_000, "NVIDIA GB10", "12.1", 1, 37},
		{"0.40", "cuda", 24_000, "NVIDIA GeForce RTX 4090", "8.9", 1, 1},
		{"900.00", "cuda", 124_000, "NVIDIA GB10", "12.1", 1, 256}, // GB10 stays on the small tier
		{"2000.00", "cuda", 81_559, "NVIDIA H100 80GB HBM3", "9.0", 1, 1024},
		{"900.00", "cuda", 81_920, "NVIDIA A100-SXM4-80GB", "8.0", 1, 256},
		{"2000.00", "cuda", 183_000, "NVIDIA B200", "10.0", 1, 1024},
		{"900.00", "cpu", 0, "", "", 2, 256},
	} {
		log := fmt.Sprintf(line, "3.00") + "restarted\n" + fmt.Sprintf(line, c.conc)
		conc, ok := maxConcurrency(log)
		if !ok {
			t.Fatalf("%s: no concurrency read", c.conc)
		}
		if got := min(max(int(conc), 1), maxNumSeqs(c.accel, c.memMB, c.name, c.cc, c.world)); got != c.want {
			t.Errorf("%s on %s: slots %d, want %d", c.conc, c.name, got, c.want)
		}
	}
	if _, ok := maxConcurrency("INFO started\n"); ok {
		t.Error("a log without the line gave a concurrency")
	}
}
