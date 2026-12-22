package runtime

// Helpers for the runtimes' pool modes (contract 1.12.0): the kernel's TCP
// socket table, which tells a rank whether it has joined its pool and
// whether a peer went away, and the log that keeps a crash caused by a peer
// leaving from counting toward the restart limit.

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/hex"
	"net/netip"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Socket is a TCP socket from /proc/net/tcp or tcp6, in the kernel's state
// code. IPv4-mapped IPv6 addresses, as torch's clients use, are unmapped.
type Socket struct {
	Local, Remote netip.AddrPort
	State         string
}

// TCP states as /proc/net/tcp prints them.
const (
	Established = "01"
	CloseWait   = "08" // the remote end closed; this end hasn't yet
	Listen      = "0A"
)

// Sockets lists this host's TCP sockets; without /proc, none.
func Sockets() []Socket {
	var out []Socket
	for _, name := range []string{"/proc/net/tcp", "/proc/net/tcp6"} {
		f, err := os.Open(name)
		if err != nil {
			continue
		}
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			fields := strings.Fields(sc.Text())
			if len(fields) < 4 {
				continue
			}
			local, ok1 := procAddr(fields[1])
			remote, ok2 := procAddr(fields[2])
			if ok1 && ok2 {
				out = append(out, Socket{local, remote, fields[3]})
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

// PoolLog records when a pool rank joined its pool and when a peer left.
// Neither runtime forms a pool twice within one process, so a peer leaving
// after the process joined ends that run, whenever the rank notices; a
// restarted peer is often back by then, so Ready alone can't tell.
type PoolLog struct {
	mu           sync.Mutex
	joins, lefts []time.Time
}

// Lost reports whether a peer left after the process started at since
// first joined its pool (supervise.Options.Lost). A loss before the process
// joined, such as an old head's while a restarted worker was still starting,
// doesn't count.
func (l *PoolLog) Lost(since time.Time) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	i := slices.IndexFunc(l.joins, func(t time.Time) bool { return !t.Before(since) })
	return i >= 0 && slices.ContainsFunc(l.lefts, func(t time.Time) bool { return t.After(l.joins[i]) })
}

// Joined records that the rank joined its pool at t.
func (l *PoolLog) Joined(t time.Time) { l.record(&l.joins, t) }

// Left records that a peer left now.
func (l *PoolLog) Left() { l.record(&l.lefts, time.Now()) }

func (l *PoolLog) record(times *[]time.Time, t time.Time) {
	l.mu.Lock()
	*times = append(*times, t)
	if len(*times) > 32 {
		*times = (*times)[1:]
	}
	l.mu.Unlock()
}

// TrackJoins records each time joined turns true, checking every 250 ms
// until ctx ends.
func (l *PoolLog) TrackJoins(ctx context.Context, joined func() bool) {
	was := false
	for Sleep(ctx, 250*time.Millisecond) {
		now := time.Now() // before the read, so a join never follows a loss it missed
		is := joined()
		if is && !was {
			l.Joined(now)
		}
		was = is
	}
}

// Sleep waits d and reports whether ctx is still live.
func Sleep(ctx context.Context, d time.Duration) bool {
	select {
	case <-ctx.Done():
		return false
	case <-time.After(d):
		return true
	}
}
