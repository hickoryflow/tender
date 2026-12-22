package vllm

import (
	"net"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/hickoryflow/tender/internal/contract"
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
