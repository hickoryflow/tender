package llamacpp

import (
	"context"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// tensor_split arrives in rank order, but llama.cpp numbers devices RPC
// first, in --rpc order, then the local GPUs.
func TestHeadArgsPutSharesInDeviceOrder(t *testing.T) {
	for _, c := range []struct {
		name  string
		pool  contract.Pool
		local []string
		want  []string
	}{
		{"two Sparks, head holds more", contract.Pool{Rank: 0, Ranks: 2, Port: 50052, TensorSplit: []float64{5, 3},
			Peers: []contract.PoolPeer{{Rank: 1, Address: "192.0.2.2"}}}, []string{"CUDA0"},
			[]string{"--rpc", "192.0.2.2:50052", "--device", "RPC0,CUDA0", "--tensor-split", "3,5"}},
		{"three ranks, peers out of order, two local GPUs", contract.Pool{Rank: 0, Ranks: 3, Port: 50052, TensorSplit: []float64{4, 2, 1},
			Peers: []contract.PoolPeer{{Rank: 2, Address: "192.0.2.3"}, {Rank: 1, Address: "192.0.2.2"}}}, []string{"CUDA0", "CUDA1"},
			[]string{"--rpc", "192.0.2.2:50052,192.0.2.3:50052", "--device", "RPC0,RPC1,CUDA0,CUDA1", "--tensor-split", "2,1,2,2"}},
		{"no tensor_split means equal shares", contract.Pool{Rank: 0, Ranks: 2, Port: 50052,
			Peers: []contract.PoolPeer{{Rank: 1, Address: "192.0.2.2"}}}, []string{"CUDA0"},
			[]string{"--rpc", "192.0.2.2:50052", "--device", "RPC0,CUDA0", "--tensor-split", "1,1"}},
	} {
		if got := headArgs(&c.pool, c.local); !slices.Equal(got, c.want) {
			t.Errorf("%s: %q, want %q", c.name, got, c.want)
		}
	}
}

// TestRealPoolOverRPC runs a real two-rank pool on 127.0.0.1 with the pinned
// llama.cpp CPU build: a worker ggml-rpc-server and a head llama-server
// holding the tiny model's layers on it. The head waits for the worker
// before it starts; a worker restart doesn't count as the head's crash; and
// after the worker goes away the head waits again rather than failing. It needs network access; -short skips it.
func TestRealPoolOverRPC(t *testing.T) {
	if testing.Short() {
		t.Skip("downloads llama.cpp and a model")
	}
	if runtime.GOOS != "linux" {
		t.Skip("reads /proc")
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var headEvents []supervise.Event
	node := func(onEvent func(string, supervise.Event)) Config {
		return Config{
			RuntimeDir: filepath.Join(cache, "tender-test", "runtimes"), ModelDir: t.TempDir(), StateDir: t.TempDir(),
			Accelerator: "cpu", OnEvent: onEvent,
			Supervise: supervise.Options{BaseBackoff: 100 * time.Millisecond, ReadyEvery: 200 * time.Millisecond},
		}
	}
	head := New(node(func(_ string, e supervise.Event) { mu.Lock(); headEvents = append(headEvents, e); mu.Unlock() }))
	worker := New(node(nil))
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	for _, a := range []*Adapter{head, worker} {
		if err := a.Install(ctx, PinnedVersion, nil); err != nil {
			t.Fatal(err)
		}
	}
	defer head.Unload(context.Background(), "tiny")
	defer worker.Unload(context.Background(), "tiny")

	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	port := l.Addr().(*net.TCPAddr).Port
	l.Close()
	m := contract.PlacedModel{Model: "tiny", Runtime: contract.LlamaCpp, RuntimeVersion: PinnedVersion,
		Source: tinyModelURL, SHA256: tinyModelSHA256, Context: 256}
	hm, wm := m, m
	hm.Pool = &contract.Pool{Role: contract.PoolHead, Rank: 0, Ranks: 2, Port: port, Address: "127.0.0.1",
		Peers: []contract.PoolPeer{{Rank: 1, Address: "127.0.0.1"}}, Split: "layer", TensorSplit: []float64{1, 3}}
	wm.Pool = &contract.Pool{Role: contract.PoolWorker, Rank: 1, Ranks: 2, Port: port, Address: "127.0.0.1",
		Peers: []contract.PoolPeer{{Rank: 0, Address: "127.0.0.1"}}, Split: "layer", TensorSplit: []float64{1, 3}}
	if err := head.Download(ctx, hm, nil); err != nil {
		t.Fatal(err)
	}

	// The head starts first and waits for the worker.
	loaded := make(chan error, 1)
	go func() { loaded <- head.Load(ctx, hm) }()
	waitFor(t, "the head to wait", func() bool { return head.Waiting("tiny") })
	if err := worker.Load(ctx, wm); err != nil {
		t.Fatal(err)
	}
	if err := <-loaded; err != nil {
		t.Fatal(err)
	}
	waitHealthy(t, ctx, head, "tiny")
	text := complete(t, mustEndpoint(t, head), "Once upon a time")
	t.Logf("pooled completion: %q", text)

	// The worker binds the link address only, serves no API, keeps its
	// cache in its own directory and lists no model files.
	wpid := worker.procs["tiny"].proc.PID()
	if args := procStrings(t, wpid, "cmdline"); !slices.Equal(args[1:], []string{"--host", "127.0.0.1", "--port", strconv.Itoa(port), "--cache"}) {
		t.Errorf("worker args %q", args)
	}
	if _, ok := worker.Endpoint("tiny"); ok {
		t.Error("the worker has an endpoint")
	}
	if err := worker.Health(ctx, "tiny"); err != nil {
		t.Errorf("worker health: %v", err)
	}
	if files, _ := worker.ListModels(ctx); len(files) != 0 {
		t.Errorf("worker lists model files %+v", files)
	}
	if _, err := os.Stat(filepath.Join(worker.PoolCacheDir(), "rpc")); err != nil {
		t.Errorf("worker cache: %v", err)
	}
	wlog, _ := os.ReadFile(worker.LogFile("tiny"))
	if !strings.Contains(string(wlog), "Accepted client connection") {
		t.Errorf("the head never connected to the worker; worker log:\n%s", wlog)
	}
	hargs := procStrings(t, head.procs["tiny"].proc.PID(), "cmdline")
	if i := slices.Index(hargs, "--device"); i < 0 || hargs[i+1] != "RPC0" || hargs[i+3] != "3" {
		t.Errorf("head args %q: want --device RPC0 --tensor-split 3 (the CPU build has no local GPU)", hargs)
	}

	// The worker restarts before the head's next request. That request
	// fails and llama-server exits while the worker already answers again;
	// the crash doesn't count, since the worker left during the head's run.
	if err := worker.Unload(ctx, "tiny"); err != nil {
		t.Fatal(err)
	}
	if err := worker.Load(ctx, wm); err != nil {
		t.Fatal(err)
	}
	time.Sleep(500 * time.Millisecond) // the head's watch polls every 250 ms
	if base, ok := head.Endpoint("tiny"); ok {
		quick := http.Client{Timeout: 10 * time.Second}
		quick.Post(base+"/v1/completions", "application/json", strings.NewReader(`{"prompt":"x","max_tokens":2}`))
	}
	waitFor(t, "the head to crash", func() bool {
		mu.Lock()
		defer mu.Unlock()
		return slices.ContainsFunc(headEvents, func(e supervise.Event) bool { return e.Kind == supervise.EventCrashed })
	})
	waitFor(t, "the head to come back", func() bool { return head.Health(ctx, "tiny") == nil })
	t.Logf("after the worker restarted: %q", complete(t, mustEndpoint(t, head), "Once upon a time"))

	// The worker goes away. The head's next request fails and llama-server
	// exits; it waits for the worker instead of using up its restarts.
	if err := worker.Unload(ctx, "tiny"); err != nil {
		t.Fatal(err)
	}
	if base, ok := head.Endpoint("tiny"); ok {
		quick := http.Client{Timeout: 10 * time.Second}
		quick.Post(base+"/v1/completions", "application/json", strings.NewReader(`{"prompt":"x","max_tokens":2}`))
	}
	waitFor(t, "the head to wait again", func() bool { return head.Waiting("tiny") })
	time.Sleep(time.Second)
	mu.Lock()
	for _, e := range headEvents {
		if e.Kind == supervise.EventFailed || e.Kind == supervise.EventCrashed && e.Crashes > 0 {
			t.Errorf("the head counted the worker leaving as a crash: %+v", e)
		}
	}
	mu.Unlock()
	if err := worker.Load(ctx, wm); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the head to come back", func() bool { return head.Health(ctx, "tiny") == nil })
	t.Logf("after the worker came back: %q", complete(t, mustEndpoint(t, head), "Once upon a time"))

	if err := worker.Unload(ctx, "tiny"); err != nil {
		t.Fatal(err)
	}
	if err := worker.ClearPoolCache(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(worker.PoolCacheDir()); !os.IsNotExist(err) {
		t.Errorf("cache still there: %v", err)
	}
}

func mustEndpoint(t *testing.T, a *Adapter) string {
	t.Helper()
	base, ok := a.Endpoint("tiny")
	if !ok {
		t.Fatal("no endpoint")
	}
	return base
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(60 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// A head's crash doesn't count when a worker left after the head joined,
// even though the worker is back by the time the head exits: llama-server
// only notices a gone worker on its next request. The head's own end
// closing first is its own crash, which counts.
func TestHeadSeesWorkerLeave(t *testing.T) {
	if _, err := os.Stat("/proc/net/tcp"); err != nil {
		t.Skip("needs /proc/net/tcp")
	}
	for _, c := range []struct {
		name     string
		end      func(head, worker net.Conn)
		wantLost bool
	}{
		{"worker leaves", func(_, worker net.Conn) { worker.Close() }, true},
		{"head's own end closes", func(head, _ net.Conn) { head.Close() }, false},
	} {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		port := ln.Addr().(*net.TCPAddr).Port
		p := &contract.Pool{Role: contract.PoolHead, Rank: 0, Ranks: 2, Port: port, Address: "127.0.0.1",
			Peers: []contract.PoolPeer{{Rank: 1, Address: "127.0.0.1"}}}
		var log rt.PoolLog
		ctx, cancel := context.WithCancel(context.Background())
		start := time.Now()
		go watchHead(ctx, p, &log)

		head, err := net.Dial("tcp", ln.Addr().String()) // llama-server's connection
		if err != nil {
			t.Fatal(err)
		}
		worker, err := ln.Accept()
		if err != nil {
			t.Fatal(err)
		}
		time.Sleep(time.Second) // the watch polls every 250 ms
		if log.Lost(start) {
			t.Fatalf("%s: lost before anything left", c.name)
		}
		c.end(head, worker)
		time.Sleep(time.Second)
		if log.Lost(start) != c.wantLost {
			t.Errorf("%s: lost = %v, want %v", c.name, log.Lost(start), c.wantLost)
		}
		cancel()
		head.Close()
		ln.Close()
	}
}
