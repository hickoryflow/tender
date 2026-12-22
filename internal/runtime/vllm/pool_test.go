package vllm

import (
	"context"
	"net"
	"net/netip"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
)

// Every rank's launch points at the head's link address and keeps Gloo,
// NCCL and vLLM's queues on this rank's link; only the head hosts the
// rendezvous store, through storeHost rather than torch's wildcard bind.
func TestPoolLaunch(t *testing.T) {
	head := &contract.Pool{Role: contract.PoolHead, Rank: 0, Ranks: 2, Port: 29611, Address: "192.0.2.1",
		Peers: []contract.PoolPeer{{Rank: 1, Address: "192.0.2.2"}}, Split: "tensor", RDMADevices: []string{"rocep1s0f0", "roceP2p1s0f0"}}
	worker := &contract.Pool{Role: contract.PoolWorker, Rank: 1, Ranks: 2, Port: 29611, Address: "192.0.2.2",
		Peers: []contract.PoolPeer{{Rank: 0, Address: "192.0.2.1"}}, Split: "layer"}

	for _, c := range []struct {
		p        *contract.Pool
		args     string
		env, not []string
	}{
		{head, "--tensor-parallel-size 2 --nnodes 2 --node-rank 0 --master-addr 192.0.2.1 --master-port 29611",
			[]string{"VLLM_HOST_IP=192.0.2.1", "GLOO_SOCKET_IFNAME=link0", "NCCL_SOCKET_IFNAME==link0",
				"NCCL_IB_HCA==rocep1s0f0,roceP2p1s0f0", "NCCL_IB_DISABLE=0",
				"TORCHELASTIC_USE_AGENT_STORE=True", "MASTER_ADDR=192.0.2.1", "MASTER_PORT=29611"},
			nil},
		{worker, "--pipeline-parallel-size 2 --nnodes 2 --node-rank 1 --master-addr 192.0.2.1 --master-port 29611 --headless",
			[]string{"VLLM_HOST_IP=192.0.2.2", "GLOO_SOCKET_IFNAME=link0", "NCCL_SOCKET_IFNAME==link0", "NCCL_IB_DISABLE=1"},
			[]string{"TORCHELASTIC_USE_AGENT_STORE=True"}},
	} {
		if got := strings.Join(poolArgs(c.p), " "); got != c.args {
			t.Errorf("rank %d args: %s\nwant %s", c.p.Rank, got, c.args)
		}
		env := poolEnv(c.p, "link0")
		for _, e := range c.env {
			if !slices.Contains(env, e) {
				t.Errorf("rank %d env lacks %s: %q", c.p.Rank, e, env)
			}
		}
		for _, e := range c.not {
			if slices.Contains(env, e) {
				t.Errorf("rank %d env has %s", c.p.Rank, e)
			}
		}
	}
}

// joined reads the kernel's socket table: the head has joined once each
// peer's address holds a connection to its store, and a worker once it
// holds one to the head's.
func TestJoined(t *testing.T) {
	if _, err := os.Stat("/proc/net/tcp"); err != nil {
		t.Skip("needs /proc/net/tcp")
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	port := ln.Addr().(*net.TCPAddr).Port
	head := &contract.Pool{Role: contract.PoolHead, Rank: 0, Ranks: 2, Port: port, Address: "127.0.0.1",
		Peers: []contract.PoolPeer{{Rank: 1, Address: "127.0.0.2"}}}
	worker := &contract.Pool{Role: contract.PoolWorker, Rank: 1, Ranks: 2, Port: port, Address: "127.0.0.2",
		Peers: []contract.PoolPeer{{Rank: 0, Address: "127.0.0.1"}}}

	// A connection from the head's own address is not the peer's.
	self, err := net.Dial("tcp", ln.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer self.Close()
	if joined(head) {
		t.Error("head joined before its peer connected")
	}

	d := net.Dialer{LocalAddr: &net.TCPAddr{IP: net.ParseIP("127.0.0.2")}}
	c, err := d.Dial("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
	if err != nil {
		t.Skipf("no 127.0.0.2 on this host: %v", err)
	}
	if !joined(head) || !joined(worker) {
		t.Errorf("after the peer connected: head joined %v, worker joined %v", joined(head), joined(worker))
	}
	c.Close()
	if joined(head) {
		t.Error("head still joined after its peer left")
	}
}

// A rank's crash counts only when no peer went away after its run joined the
// pool. The drill that found this: the worker's vLLM died (its own crash,
// which counts), restarted and connected to the head's store; the head failed
// its next request and exited, and a new head listened again before the
// worker's vLLM noticed and exited. Neither of those exits may count. A
// worker run that joins only the new head counts its own crash again.
func TestPeerLeft(t *testing.T) {
	if _, err := os.Stat("/proc/net/tcp"); err != nil {
		t.Skip("needs /proc/net/tcp")
	}
	from := func(ip string, port int) net.Conn {
		t.Helper()
		d := net.Dialer{LocalAddr: &net.TCPAddr{IP: net.ParseIP(ip)}}
		c, err := d.Dial("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	poll := func() { time.Sleep(time.Second) } // the watchers poll every 250 ms

	head, port := store(t, 0)
	worker := &poolRank{p: &contract.Pool{Role: contract.PoolWorker, Rank: 1, Ranks: 2, Port: port, Address: "127.0.0.2",
		Peers: []contract.PoolPeer{{Rank: 0, Address: "127.0.0.1"}}}}
	headPool := &contract.Pool{Role: contract.PoolHead, Rank: 0, Ranks: 2, Port: port, Address: "127.0.0.1",
		Peers: []contract.PoolPeer{{Rank: 1, Address: "127.0.0.2"}}}
	ctx, cancel := context.WithCancel(context.Background())
	run1 := time.Now()
	go worker.watch(ctx)
	waitUntil(t, "the worker's canary", func() bool { return head.count() == 1 })
	if joined(worker.p) || joined(headPool) {
		t.Fatal("the worker's canary counts as its vLLM joining the pool")
	}
	from("127.0.0.2", port) // the worker's vLLM joins
	poll()
	if worker.Lost(run1) {
		t.Fatal("worker lost its peer while the head stayed up")
	}
	run2 := time.Now() // the worker restarts after its own crash
	head.close()
	head, _ = store(t, port) // a new head listens again at once
	waitUntil(t, "the worker to see the head go", func() bool { return worker.Lost(run1) })
	v := from("127.0.0.2", port) // run 2 joins the new head
	poll()
	if !worker.Lost(run1) || worker.Lost(run2) {
		t.Errorf("run 1 lost its peer = %v, want true; run 2 = %v, want false", worker.Lost(run1), worker.Lost(run2))
	}
	v.Close()
	cancel()
	canary := netip.AddrPortFrom(netip.MustParseAddr("127.0.0.2"), uint16(port))
	waitUntil(t, "the canary to close", func() bool {
		return !slices.ContainsFunc(rt.Sockets(), func(s rt.Socket) bool { return s.Local == canary && s.State == rt.Established })
	})

	// The head: a peer's vLLM leaves while the head still listens, and a
	// restarted one reconnecting to this head doesn't undo it.
	for _, c := range []struct {
		name     string
		end      func(peer net.Conn)
		wantLost bool
	}{
		{"peer's rank ends", func(peer net.Conn) { peer.Close(); poll(); from("127.0.0.2", port) }, true},
		{"head's own rank ends", func(net.Conn) { head.close() }, false},
	} {
		h := &poolRank{p: headPool}
		ctx, cancel := context.WithCancel(context.Background())
		run := time.Now()
		go h.watch(ctx)
		peer := from("127.0.0.2", port)
		poll()
		c.end(peer)
		poll()
		if h.Lost(run) != c.wantLost {
			t.Errorf("%s: head lost its peer = %v, want %v", c.name, h.Lost(run), c.wantLost)
		}
		cancel()
		peer.Close()
	}
}

// fakeStore stands in for the head's rendezvous store.
type fakeStore struct {
	ln    net.Listener
	mu    sync.Mutex
	conns []net.Conn
}

func store(t *testing.T, port int) (*fakeStore, int) {
	t.Helper()
	ln, err := net.Listen("tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
	if err != nil {
		t.Fatal(err)
	}
	s := &fakeStore{ln: ln}
	t.Cleanup(s.close)
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			s.mu.Lock()
			s.conns = append(s.conns, c)
			s.mu.Unlock()
		}
	}()
	return s, ln.Addr().(*net.TCPAddr).Port
}

func (s *fakeStore) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.conns)
}

// close ends the store and every connection to it, as the head's exit does.
func (s *fakeStore) close() {
	s.ln.Close()
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, c := range s.conns {
		c.Close()
	}
	s.conns = nil
}

func waitUntil(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
