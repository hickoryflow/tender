package vllm

// Pool mode (contract 1.12.0): a model split across nodes over a direct link.
// Every rank runs `vllm serve` with vLLM's own multi-node launch (no Ray):
// --nnodes, --node-rank, --master-addr and --master-port, and a worker adds
// --headless, so it serves no API. The ranks find each other through a torch
// TCPStore on the head's address and port, then talk over Gloo, NCCL and ZMQ
// on the link address. docs/architecture/overview.md lists every port.

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"net"
	"net/netip"
	"os"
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

// joined reports whether this rank has joined its pool, from the kernel's
// socket table: a worker holds a connection to the head's store for as long
// as it runs, and the head has one from every peer's address.
func joined(p *contract.Pool) bool {
	conns := established()
	head, err := netip.ParseAddr(headAddress(p))
	if err != nil {
		return false
	}
	store := netip.AddrPortFrom(head, uint16(p.Port))
	if p.Role == contract.PoolWorker {
		for _, c := range conns {
			if c[1] == store {
				return true
			}
		}
		return false
	}
	for _, peer := range p.Peers {
		ok := false
		for _, c := range conns {
			ok = ok || (c[0] == store && c[1].Addr().String() == peer.Address)
		}
		if !ok {
			return false
		}
	}
	return true
}

// established lists the local and remote ends of this host's established
// TCP connections, from /proc/net/tcp and tcp6. torch's store clients use
// IPv6 sockets with IPv4-mapped addresses, which are unmapped here.
func established() [][2]netip.AddrPort {
	var out [][2]netip.AddrPort
	for _, name := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		f, err := os.Open(name)
		if err != nil {
			continue
		}
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			fields := strings.Fields(sc.Text())
			if len(fields) < 4 || fields[3] != "01" { // 01 is ESTABLISHED
				continue
			}
			local, ok1 := procAddr(fields[1])
			remote, ok2 := procAddr(fields[2])
			if ok1 && ok2 {
				out = append(out, [2]netip.AddrPort{local, remote})
			}
		}
		f.Close()
	}
	return out
}

// procAddr parses an address from /proc/net/tcp{,6}: the hex of the address's
// in-memory 32-bit words, little-endian on amd64 and arm64, then the port.
func procAddr(s string) (netip.AddrPort, bool) {
	h, p, ok := strings.Cut(s, ":")
	b, err := hex.DecodeString(h)
	port, err2 := strconv.ParseUint(p, 16, 16)
	if !ok || err != nil || err2 != nil || (len(b) != 4 && len(b) != 16) {
		return netip.AddrPort{}, false
	}
	for i := 0; i < len(b); i += 4 {
		binary.BigEndian.PutUint32(b[i:], binary.LittleEndian.Uint32(b[i:]))
	}
	a, _ := netip.AddrFromSlice(b)
	return netip.AddrPortFrom(a.Unmap(), uint16(port)), true
}
