package llamacpp

// Pool mode (contract 1.12.0): a model split by layer across nodes over a
// direct link. The worker runs ggml-rpc-server on its link address; the head
// runs llama-server with each worker as an RPC device. RPC is unauthenticated
// and serves one client at a time, so the worker binds only to the link
// address, and nothing but the head's llama-server connects to it once it
// runs.

import (
	"bufio"
	"context"
	"encoding/binary"
	"fmt"
	"net"
	"net/netip"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// CheckModel refuses a pool llama.cpp can't run: RPC splits whole layers.
func (a *Adapter) CheckModel(m contract.PlacedModel) error {
	if m.Pool != nil && m.Pool.Split != "layer" {
		return fmt.Errorf("model %s is pooled with split %s; llama.cpp pools split by layer only", m.Model, m.Pool.Split)
	}
	return nil
}

// PoolCacheDir is where a worker's ggml-rpc-server caches the tensors the
// head sends it (-c), so a reload skips most of the transfer. It holds no
// models of its own, so model listings skip it.
func (a *Adapter) PoolCacheDir() string { return filepath.Join(a.cfg.ModelDir, ".rpc-cache") }

// ClearPoolCache deletes the worker tensor cache. The placement loop calls it
// when the node runs no llama.cpp worker rank.
func (a *Adapter) ClearPoolCache() error { return os.RemoveAll(a.PoolCacheDir()) }

// Waiting reports whether a pooled head is waiting for its workers to answer
// before it starts llama-server.
func (a *Adapter) Waiting(model string) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.waiting[model]
}

// workerArgs is the ggml-rpc-server command line: bound to the link address
// only, with the tensor cache on.
func workerArgs(p *contract.Pool) []string {
	return []string{"--host", p.Address, "--port", strconv.Itoa(p.Port), "--cache"}
}

// headArgs adds the workers to a head's llama-server command line:
//   - --rpc lists the workers in rank order;
//   - --device names every device to use. llama.cpp puts RPC devices first
//     (RPC0 for the first --rpc server, and so on) and then the local GPUs.
//     Naming them makes llama-server refuse to start when a worker is
//     missing, where by default it would drop the worker and load the whole
//     model locally;
//   - --tensor-split is the placement's shares, which come in rank order,
//     put in that device order. The head's share is spread evenly over its
//     local GPUs, and a head without one (a CPU build) holds none.
//
// It assumes one device per worker: ggml-rpc-server serves every GPU of its
// machine, and a DGX Spark has one.
func headArgs(p *contract.Pool, local []string) []string {
	peers := slices.Clone(p.Peers)
	slices.SortFunc(peers, func(a, b contract.PoolPeer) int { return a.Rank - b.Rank })
	share := func(rank int) float64 {
		if len(p.TensorSplit) == p.Ranks {
			return p.TensorSplit[rank]
		}
		return 1
	}
	var rpc, devices, split []string
	for i, peer := range peers {
		rpc = append(rpc, net.JoinHostPort(peer.Address, strconv.Itoa(p.Port)))
		devices = append(devices, "RPC"+strconv.Itoa(i))
		split = append(split, strconv.FormatFloat(share(peer.Rank), 'g', -1, 64))
	}
	for _, d := range local {
		devices = append(devices, d)
		split = append(split, strconv.FormatFloat(share(p.Rank)/float64(len(local)), 'g', -1, 64))
	}
	return []string{
		"--rpc", strings.Join(rpc, ","),
		"--device", strings.Join(devices, ","),
		"--tensor-split", strings.Join(split, ","),
	}
}

var deviceLine = regexp.MustCompile(`^\s+([A-Za-z0-9_]+): `)

// localDevices lists the GPUs llama-server would use on this machine, such as
// CUDA0, from `llama-server --list-devices`. It connects to no worker. The
// list is kept per install, since the hardware doesn't change while Tender
// runs.
func (a *Adapter) localDevices(ctx context.Context, spec supervise.Spec) ([]string, error) {
	a.mu.Lock()
	d, ok := a.devices[spec.Path]
	a.mu.Unlock()
	if ok {
		return d, nil
	}
	ctx, cancel := context.WithTimeout(ctx, time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, spec.Path, "--list-devices")
	cmd.Env, cmd.Dir = spec.Env, spec.Dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("llamacpp: listing devices: %w", err)
	}
	d = []string{}
	listing := false
	for _, line := range strings.Split(string(out), "\n") {
		if strings.HasPrefix(line, "Available devices:") {
			listing = true
			continue
		}
		if m := deviceLine.FindStringSubmatch(line); listing && m != nil && !strings.HasPrefix(m[1], "RPC") {
			d = append(d, m[1])
		}
	}
	a.mu.Lock()
	a.devices[spec.Path] = d
	a.mu.Unlock()
	return d, nil
}

// peersAnswer reports whether every worker accepts a connection on the
// pool's port, from this node's link address. It closes each connection at
// once. It is only called while the head's llama-server is not running, as
// ggml-rpc-server serves one client at a time.
func peersAnswer(p *contract.Pool) bool {
	d := net.Dialer{Timeout: 2 * time.Second}
	if ip := net.ParseIP(p.Address); ip != nil {
		d.LocalAddr = &net.TCPAddr{IP: ip}
	}
	for _, peer := range p.Peers {
		c, err := d.Dial("tcp", net.JoinHostPort(peer.Address, strconv.Itoa(p.Port)))
		if err != nil {
			return false
		}
		c.Close()
	}
	return true
}

// peersReady is peersAnswer that records the answer for Waiting.
func (a *Adapter) peersReady(model string, p *contract.Pool) bool {
	ok := peersAnswer(p)
	a.mu.Lock()
	a.waiting[model] = !ok
	a.mu.Unlock()
	return ok
}

// waitPeers waits until every worker answers or ctx ends.
func (a *Adapter) waitPeers(ctx context.Context, model string, p *contract.Pool) error {
	defer func() {
		a.mu.Lock()
		delete(a.waiting, model)
		a.mu.Unlock()
	}()
	for !a.peersReady(model, p) {
		select {
		case <-ctx.Done():
			return fmt.Errorf("llamacpp: %s: the pool's workers did not answer on port %d: %w", model, p.Port, ctx.Err())
		case <-time.After(2 * time.Second):
		}
	}
	return nil
}

// loadWorker starts ggml-rpc-server for a worker rank, or adopts the one a
// previous Tender left running, and returns once it listens on the link.
func (a *Adapter) loadWorker(ctx context.Context, m contract.PlacedModel) error {
	args := workerArgs(m.Pool)
	a.mu.Lock()
	s := a.procs[m.Model]
	a.mu.Unlock()
	if s != nil {
		if st := s.proc.State(); (st == supervise.Running || st == supervise.Restarting) && slices.Equal(s.args, args) {
			return waitWorker(ctx, s)
		}
		if err := a.Unload(ctx, m.Model); err != nil {
			return err
		}
	}
	spec, err := a.spec(m.Model, m.RuntimeVersion, args)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(a.PoolCacheDir(), 0o700); err != nil {
		return err
	}
	spec.Path = filepath.Join(filepath.Dir(spec.Path), "ggml-rpc-server")
	spec.Env = append(spec.Env, "LLAMA_CACHE="+a.PoolCacheDir())
	proc, err := a.start(spec, m.Model, nil, nil)
	if err != nil {
		return err
	}
	s = &server{proc: proc, args: args, listen: net.JoinHostPort(m.Pool.Address, strconv.Itoa(m.Pool.Port))}
	a.mu.Lock()
	a.procs[m.Model] = s
	a.mu.Unlock()
	if err := waitWorker(ctx, s); err != nil {
		a.Unload(context.Background(), m.Model)
		return fmt.Errorf("llamacpp: %s: %w (log: %s)", m.Model, err, spec.LogFile)
	}
	return nil
}

// waitWorker waits until the worker's server listens. It reads the kernel's
// socket table instead of connecting, since a connection would take the
// server's one client slot.
func waitWorker(ctx context.Context, s *server) error {
	for {
		if s.proc.State() == supervise.Running && listening(s.listen) {
			return nil
		}
		select {
		case <-s.proc.Done():
			return fmt.Errorf("ggml-rpc-server %s", s.proc.State())
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(50 * time.Millisecond):
		}
	}
}

// listening reports whether a TCP socket listens on addr (IPv4 host:port),
// from /proc/net/tcp. Without /proc, as on macOS, it can't tell and says yes.
func listening(addr string) bool {
	ap, err := netip.ParseAddrPort(addr)
	if err != nil || !ap.Addr().Is4() {
		return false
	}
	f, err := os.Open("/proc/net/tcp")
	if err != nil {
		return true
	}
	defer f.Close()
	// The kernel prints the address as the hex of its in-memory 32-bit word,
	// which is little-endian on amd64 and arm64.
	ip := ap.Addr().As4()
	want := fmt.Sprintf("%08X:%04X", binary.LittleEndian.Uint32(ip[:]), ap.Port())
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		f := strings.Fields(sc.Text())
		if len(f) > 3 && f[1] == want && f[3] == "0A" { // 0A is LISTEN
			return true
		}
	}
	return false
}

// watchHead records in log when a head's llama-server joins its pool and
// each time a worker closes its end of their connection, until ctx ends.
// llama-server opens one connection per worker once it loads and keeps it,
// idle or not, until it exits, and nothing else on the head connects to a
// worker's port while it runs. When a worker goes away, the head's end sits
// in CLOSE_WAIT until llama-server next talks to the worker and exits, so the
// loss is seen before the exit, however soon the worker is back. A
// connection in CLOSE_WAIT also proves the head had joined, even when both
// happened between two checks. ggml-rpc-server never exits when the head
// goes away; it waits for the next client.
func watchHead(ctx context.Context, p *contract.Pool, log *rt.PoolLog) {
	was, had := false, map[netip.AddrPort]bool{}
	for rt.Sleep(ctx, 250*time.Millisecond) {
		now := time.Now()
		socks := rt.Sockets()
		is := true
		var left []netip.AddrPort
		for _, peer := range p.Peers {
			w := workerAddr(p, peer)
			conn := slices.ContainsFunc(socks, func(s rt.Socket) bool {
				return s.Remote == w && (s.State == rt.Established || s.State == rt.CloseWait)
			})
			closed := slices.ContainsFunc(socks, func(s rt.Socket) bool { return s.Remote == w && s.State == rt.CloseWait })
			if closed && !had[w] {
				left = append(left, w)
			}
			had[w], is = closed, is && conn
		}
		if is && !was {
			log.Joined(now)
		}
		was = is
		for range left {
			log.Left()
		}
	}
}

func workerAddr(p *contract.Pool, peer contract.PoolPeer) netip.AddrPort {
	a, _ := netip.ParseAddr(peer.Address)
	return netip.AddrPortFrom(a, uint16(p.Port))
}
