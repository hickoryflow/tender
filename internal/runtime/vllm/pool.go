package vllm

// Pool mode (contract 1.12.0): a model split across nodes over a direct link.
// Every rank runs `vllm serve` with vLLM's own multi-node launch (no Ray):
// --nnodes, --node-rank, --master-addr and --master-port, and a worker adds
// --headless, so it serves no API. The ranks find each other through a torch
// TCPStore on the head's address and port, then talk over Gloo, NCCL and ZMQ
// on the link address. docs/architecture/overview.md lists every port.

import (
	"context"
	"fmt"
	"net"
	"net/netip"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
)

// storeHost is the head's launcher, run as `python -c storeHost address port
// serve ...`. Rank 0 would otherwise host the rendezvous store itself, and
// torch 2.14's TCPStore binds every address (:: or 0.0.0.0) on the port,
// with no way for vLLM to pass one. With TORCHELASTIC_USE_AGENT_STORE=True
// and MASTER_ADDR and MASTER_PORT equal to --master-addr and --master-port,
// every rank joins as a client instead (torch.distributed.rendezvous
// _agent_store_serves), and this script hosts the store on a socket bound to
// the link address, then runs vllm in the same process. The store lives and
// dies with the head's vllm, so a restarted head starts a fresh rendezvous.
const storeHost = `import socket, sys
from torch.distributed import TCPStore
addr, port = sys.argv[1], int(sys.argv[2])
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind((addr, port))
s.listen()
store = TCPStore(addr, port, is_master=True, wait_for_workers=False, master_listen_fd=s.detach())
sys.argv = ["vllm"] + sys.argv[3:]
from vllm.entrypoints.cli.main import main
sys.exit(main())
`

// headAddress is the head's link address: this node's, or rank 0's peer.
func headAddress(p *contract.Pool) string {
	if p.Role == contract.PoolHead {
		return p.Address
	}
	for _, peer := range p.Peers {
		if peer.Rank == 0 {
			return peer.Address
		}
	}
	return ""
}

// poolArgs adds the multi-node launch to `vllm serve`: tensor parallel
// across the ranks for split tensor, pipeline parallel for split layer.
func poolArgs(p *contract.Pool) []string {
	size := "--tensor-parallel-size"
	if p.Split == "layer" {
		size = "--pipeline-parallel-size"
	}
	args := []string{
		size, strconv.Itoa(p.Ranks),
		"--nnodes", strconv.Itoa(p.Ranks),
		"--node-rank", strconv.Itoa(p.Rank),
		"--master-addr", headAddress(p),
		"--master-port", strconv.Itoa(p.Port),
	}
	if p.Role == contract.PoolWorker {
		args = append(args, "--headless")
	}
	return args
}

// poolEnv keeps every rank's traffic on the link. VLLM_HOST_IP is the address
// vLLM's ZMQ queues bind to; Gloo and NCCL bind to the interface's address.
// NCCL reads both of its lists as name prefixes unless they start with "=",
// so they name the interface and RDMA devices exactly. Without RDMA devices
// NCCL uses sockets.
func poolEnv(p *contract.Pool, iface string) []string {
	env := []string{
		"VLLM_HOST_IP=" + p.Address,
		"GLOO_SOCKET_IFNAME=" + iface,
		"NCCL_SOCKET_IFNAME==" + iface,
	}
	if len(p.RDMADevices) > 0 {
		env = append(env, "NCCL_IB_HCA=="+strings.Join(p.RDMADevices, ","), "NCCL_IB_DISABLE=0")
	} else {
		env = append(env, "NCCL_IB_DISABLE=1")
	}
	if p.Role == contract.PoolHead {
		env = append(env,
			"TORCHELASTIC_USE_AGENT_STORE=True",
			"MASTER_ADDR="+p.Address,
			"MASTER_PORT="+strconv.Itoa(p.Port),
		)
	}
	return env
}

// poolInterface is the placement's interface, or else the one that holds its
// address, since Gloo and NCCL bind by interface name.
func poolInterface(p *contract.Pool) (string, error) {
	if p.Interface != "" {
		return p.Interface, nil
	}
	ifaces, err := net.Interfaces()
	if err != nil {
		return "", err
	}
	for _, ifc := range ifaces {
		addrs, _ := ifc.Addrs()
		for _, a := range addrs {
			if n, ok := a.(*net.IPNet); ok && n.IP.String() == p.Address {
				return ifc.Name, nil
			}
		}
	}
	return "", fmt.Errorf("vllm: no interface has the pool address %s", p.Address)
}

// peersUp reports whether this rank can start: a head needs every peer up on
// the link (rt.Reachable), and a worker needs the head's store to answer.
func peersUp(p *contract.Pool) bool {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if p.Role == contract.PoolWorker {
		d := net.Dialer{LocalAddr: &net.TCPAddr{IP: net.ParseIP(p.Address)}}
		c, err := d.DialContext(ctx, "tcp", net.JoinHostPort(headAddress(p), strconv.Itoa(p.Port)))
		if err != nil {
			return false
		}
		c.Close()
		return true
	}
	for _, peer := range p.Peers {
		if !rt.Reachable(ctx, p.Address, peer.Address) {
			return false
		}
	}
	return true
}

// poolRank is a rank this node runs, with the log of when it joined its pool
// and when a peer left (watch).
type poolRank struct {
	rt.PoolLog
	p    *contract.Pool
	stop context.CancelFunc
}

// watch records when a peer goes away, until ctx ends, so a rank that exits
// because of it doesn't count the crash, even when the peer is back before
// the rank's own exit is noticed. Rank 0 serves the store, and its peers'
// store connections end when their ranks do, while it still listens. A
// worker can't tell its own store connection from its vLLM's ending, so it
// holds one of its own, a canary that only the head's end or the link
// (TCP keepalive) can break. The canary comes from the pool's port on the
// worker's address, which no vLLM connection can use while it is bound, so
// joined and the head's watch tell it apart (vllmConn).
func (r *poolRank) watch(ctx context.Context) {
	p := r.p
	go r.TrackJoins(ctx, func() bool { return joined(p) })
	store := net.JoinHostPort(headAddress(p), strconv.Itoa(p.Port))
	if p.Role == contract.PoolWorker {
		d := net.Dialer{
			LocalAddr:       &net.TCPAddr{IP: net.ParseIP(p.Address), Port: p.Port},
			KeepAliveConfig: net.KeepAliveConfig{Enable: true, Idle: 5 * time.Second, Interval: 2 * time.Second, Count: 3},
		}
		for ctx.Err() == nil {
			c, err := d.DialContext(ctx, "tcp", store)
			if err != nil {
				rt.Sleep(ctx, time.Second)
				continue
			}
			// Closing first must not leave the fixed port in TIME_WAIT.
			stop := context.AfterFunc(ctx, func() { c.(*net.TCPConn).SetLinger(0); c.Close() })
			c.Read(make([]byte, 1)) // the store never writes to it
			stop()
			c.Close()
			if ctx.Err() == nil {
				r.Left()
			}
		}
		return
	}
	addr, _ := netip.ParseAddrPort(store)
	had := map[string]bool{}
	// Every 250 ms, so a peer leaving is seen before the head's own exit
	// takes its store with it.
	for rt.Sleep(ctx, 250*time.Millisecond) {
		socks := rt.Sockets()
		listening := slices.ContainsFunc(socks, func(s rt.Socket) bool { return s.State == rt.Listen && s.Local == addr })
		for _, peer := range p.Peers {
			now := slices.ContainsFunc(socks, func(s rt.Socket) bool { return vllmConn(p, addr, s, peer.Address) })
			if had[peer.Address] && !now && listening {
				r.Left()
			}
			had[peer.Address] = now
		}
	}
}

// joined reports whether this rank has joined its pool, from the kernel's
// socket table: a worker holds a connection to the head's store for as long
// as it runs, and the head has one from every peer's address.
func joined(p *contract.Pool) bool {
	socks := rt.Sockets()
	head, err := netip.ParseAddr(headAddress(p))
	if err != nil {
		return false
	}
	store := netip.AddrPortFrom(head, uint16(p.Port))
	if p.Role == contract.PoolWorker {
		return slices.ContainsFunc(socks, func(s rt.Socket) bool { return vllmConn(p, store, s, "") })
	}
	for _, peer := range p.Peers {
		if !slices.ContainsFunc(socks, func(s rt.Socket) bool { return vllmConn(p, store, s, peer.Address) }) {
			return false
		}
	}
	return true
}

// vllmConn reports whether s is a vLLM rank's connection to the store:
// established, and not from the pool's port, which a worker's canary holds.
// On the head it must come from peer; on a worker, from this host.
func vllmConn(p *contract.Pool, store netip.AddrPort, s rt.Socket, peer string) bool {
	from, to := s.Local, s.Remote
	if p.Role == contract.PoolHead {
		from, to = s.Remote, s.Local
		if from.Addr().String() != peer {
			return false
		}
	}
	return s.State == rt.Established && to == store && from.Port() != uint16(p.Port)
}
