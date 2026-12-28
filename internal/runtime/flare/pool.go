package flare

// Pool mode (contract 1.12.0): a core split across nodes over a direct link,
// with flare's manual multi-host launch, so neither Orbit nor its agents run.
// Every rank runs `flare run CORE --rank R --rendezvous HEAD:PORT
// --prestaged` on its own copy of the core. The head listens on the
// rendezvous address, and each worker's connection there stays open as the
// rank-control channel for as long as both run. Tensors move over RoCE on the
// RDMA devices in the rank's config.

import (
	"context"
	"net/netip"
	"slices"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
)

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

// peersUp reports whether this rank can start: every peer is up on the link
// (rt.Reachable). It never touches flare's rendezvous port, where a stray
// connection would take a place in the head's admission queue.
func peersUp(p *contract.Pool) bool {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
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
// because of it doesn't count the crash. When a peer's flare exits, the
// kernel closes its end of the rank-control connection and this end sits in
// CLOSE_WAIT until this rank's flare exits too, so it is seen every 250 ms
// check. A rank's own exit removes its socket instead.
func (r *poolRank) watch(ctx context.Context) {
	p := r.p
	go r.TrackJoins(ctx, func() bool { return joined(p, rt.Sockets()) })
	for rt.Sleep(ctx, 250*time.Millisecond) {
		if peerLeft(p, rt.Sockets()) {
			r.Left()
		}
	}
}

// rankConns are the rank-control connections to the head's rendezvous
// address, from this host on a worker and from each peer on the head, in
// the given states.
func rankConns(p *contract.Pool, socks []rt.Socket, states ...string) map[string]bool {
	head, err := netip.ParseAddr(headAddress(p))
	if err != nil {
		return nil
	}
	rv := netip.AddrPortFrom(head, uint16(p.Port))
	from := map[string]bool{}
	for _, s := range socks {
		if !slices.Contains(states, s.State) {
			continue
		}
		switch {
		case p.Role == contract.PoolWorker && s.Remote == rv:
			from[s.Local.Addr().String()] = true
		case p.Role == contract.PoolHead && s.Local == rv:
			from[s.Remote.Addr().String()] = true
		}
	}
	return from
}

// joined reports whether this rank has joined its pool: a worker holds a
// connection to the head's rendezvous address, and the head has one from
// every peer. A connection its peer already closed still counts, since a
// small core can load and lose its peer between two checks.
func joined(p *contract.Pool, socks []rt.Socket) bool {
	conns := rankConns(p, socks, rt.Established, rt.CloseWait)
	if p.Role == contract.PoolWorker {
		return len(conns) > 0
	}
	for _, peer := range p.Peers {
		if !conns[peer.Address] {
			return false
		}
	}
	return true
}

// peerLeft reports whether the other end closed a rank-control connection.
func peerLeft(p *contract.Pool, socks []rt.Socket) bool {
	return len(rankConns(p, socks, rt.CloseWait)) > 0
}
