// Package update replaces the Tender binary when Roundhouse asks for another
// version, and puts the previous one back when the new one does not prove
// itself (docs/architecture/overview.md, Updates).
//
// The steps, with the node draining in between:
//
//  1. Fetch refuses a version older than the running one, verifies the
//     Ed25519 release signature over the version and SHA-256 with the release
//     key built into the running binary, then downloads the binary from the
//     signed cache link and checks its SHA-256. Roundhouse cannot sign
//     releases.
//  2. Install copies the running binary to <binary>.previous, writes a marker
//     file that says an update is on probation, installs the watchdog from the
//     previous binary as its own service, and moves the new binary into
//     place. The caller then
//     exits so the service manager starts the new binary, which adopts the
//     running runtimes.
//  3. The new binary calls Healthy after its first heartbeat Roundhouse
//     accepts, which ends the probation and removes the watchdog service.
//  4. If the probation is still open after Deadline, Watchdog moves the
//     previous binary back and restarts the service. The previous binary then
//     refuses that version, and Blocked gives the event that reports it.
//
// The watchdog is a service of its own, started by systemd or launchd at boot
// until the probation ends, so it rolls back a new binary that crashes before
// any of its code runs, even across a reboot. It times the probation from its
// own start on the monotonic clock, so a sleep or a wall-clock jump does not
// roll back a good release, and after a reboot the new binary gets a full
// probation again.
package update

import (
	"cmp"
	"context"
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/download"
	"github.com/hickoryflow/tender/internal/state"
)

// Deadline is how long a new binary has to send a heartbeat Roundhouse accepts.
const Deadline = 5 * time.Minute

// WatchdogCommand is the tender subcommand that runs Watchdog.
const WatchdogCommand = "update-watchdog"

// Marker states.
const (
	Pending    = "pending"     // the new binary is on probation
	RolledBack = "rolled_back" // the previous binary was put back
	Rejected   = "rejected"    // the download failed verification; never installed
)

// ErrRejected wraps a Fetch failure that retrying cannot fix: a signature
// mismatch, a version older than the running one, or a build with no release
// key. A checksum mismatch is not one, since a captive portal or a damaged
// download causes it.
var ErrRejected = errors.New("update rejected")

// Marker is the update.json file in the state directory.
type Marker struct {
	State     string        `json:"state"`
	From      string        `json:"from"` // version that started the update
	To        string        `json:"to"`   // version installed
	Binary    string        `json:"binary"`
	Previous  string        `json:"previous"`
	Probation time.Duration `json:"probation"` // how long the watchdog waits from its start
	Reason    string        `json:"reason,omitempty"`
}

// Message is what the release key signs for a version: "tender " + version +
// "\n" + the binary's SHA-256 in lowercase hex + "\n". Signing the version
// keeps a signed binary from being offered as another version, such as an old
// one with a known bug offered as a newer one.
func Message(version, sha256 string) []byte {
	return []byte("tender " + version + "\n" + strings.ToLower(sha256) + "\n")
}

// Verify checks sig, a base64 Ed25519 signature over data, against key.
func Verify(key ed25519.PublicKey, data []byte, sig string) error {
	if len(key) != ed25519.PublicKeySize {
		return errors.New("update: this build has no release key")
	}
	s, err := base64.StdEncoding.DecodeString(strings.TrimSpace(sig))
	if err != nil || !ed25519.Verify(key, data, s) {
		return errors.New("update: the release signature does not match")
	}
	return nil
}

// Updater updates one installed binary. Key, Binary, Dir and Version are required.
type Updater struct {
	Key     ed25519.PublicKey
	Binary  string // the installed tender binary, symlinks resolved
	Dir     string // the state directory, for the marker and downloads
	Version string // the running version
	HTTP    *http.Client
	Logger  *slog.Logger
	// Watch installs and starts the watchdog service, which runs previous
	// with WatchdogCommand. Unwatch removes it. Without Watch nothing can roll
	// the update back, so Install refuses to run.
	Watch   func(previous string) error
	Unwatch func() error
	// Probation is how long the new binary has to prove itself. Default Deadline.
	Probation time.Duration

	mu      sync.Mutex
	healthy bool
}

func (u *Updater) marker() string { return MarkerPath(u.Dir) }

// MarkerPath is the marker file in the state directory dir.
func MarkerPath(dir string) string { return filepath.Join(dir, "update.json") }

func (u *Updater) log() *slog.Logger {
	if u.Logger == nil {
		return slog.Default()
	}
	return u.Logger
}

// Resume runs once at start. Outside a probation it removes a leftover
// watchdog service, and on the previous binary after a rollback it records the
// rollback if the watchdog stopped before it could.
func (u *Updater) Resume() {
	m, err := ReadMarker(u.Dir)
	if err != nil {
		u.unwatch()
		return
	}
	// The binary that started the update is told apart by version, since a
	// release may report a version other than the one Roundhouse named.
	if m.State == Pending && m.From != u.Version {
		return // on probation; the watchdog service is running
	}
	u.unwatch()
	if m.State == Pending {
		// The previous binary is running again while the update is open: the
		// rollback put it back but stopped before it updated the marker.
		m.State, m.Reason = RolledBack, "the previous version is running again"
		if err := writeMarker(u.Dir, m); err != nil {
			u.log().Error("update: saving the update marker", "error", err)
		}
	}
	if m.State == RolledBack {
		u.log().Warn("update: rolled back", "from", m.To, "to", u.Version, "reason", m.Reason)
	}
}

// Blocked reports whether version was rolled back or rejected on this node,
// so it is not tried again until Roundhouse wants another version. When it
// was, it also returns the failed event that reports that final result, which
// the caller sends again while Roundhouse still offers the version, since
// Roundhouse keeps the update open until the event arrives.
func (u *Updater) Blocked(version string) (contract.Event, bool) {
	m, err := ReadMarker(u.Dir)
	if err != nil || m.To != version || (m.State != RolledBack && m.State != Rejected) {
		return contract.Event{}, false
	}
	e := contract.Event{Type: contract.EventFailed, At: time.Now().UTC(), TenderVersion: version, UpdateResult: contract.UpdateRejected,
		Detail: fmt.Sprintf("Tender update to %s was rejected: %s", version, m.Reason)}
	if m.State == RolledBack {
		e.UpdateResult = contract.UpdateRolledBack
		e.Detail = fmt.Sprintf("Tender update to %s was rolled back to %s: %s", version, u.Version, m.Reason)
	}
	return e, true
}

// reject records that version failed verification, so Blocked refuses it
// across restarts, and returns err wrapped in ErrRejected.
func (u *Updater) reject(version string, err error) error {
	if werr := writeMarker(u.Dir, Marker{State: Rejected, From: u.Version, To: version, Reason: err.Error()}); werr != nil {
		u.log().Error("update: saving the update marker", "error", werr)
	}
	return fmt.Errorf("%w: %w", ErrRejected, err)
}

// Fetch checks that version is no older than the running one and that its
// release signature matches, then downloads the binary and checks its
// SHA-256. It returns the path of the verified file.
func (u *Updater) Fetch(ctx context.Context, version string, upd contract.TenderUpdate) (string, error) {
	if len(u.Key) != ed25519.PublicKeySize {
		return "", u.reject(version, errors.New("update: this build has no release key, so it cannot verify updates"))
	}
	name := "tender-" + version
	if version == "" || !filepath.IsLocal(name) || strings.ContainsAny(version, `/\`) {
		return "", fmt.Errorf("update: bad version %q", version)
	}
	// A build without a semantic version, such as "dev", takes any version.
	if _, ok := parseVersion(u.Version); ok {
		if c, ok := compareVersions(version, u.Version); !ok {
			return "", u.reject(version, fmt.Errorf("update: %q is not a semantic version", version))
		} else if c < 0 {
			return "", u.reject(version, fmt.Errorf("update: %s is older than the running %s", version, u.Version))
		}
	}
	if err := Verify(u.Key, Message(version, upd.SHA256), upd.Signature); err != nil {
		return "", u.reject(version, err)
	}
	path := filepath.Join(u.Dir, "updates", name)
	if err := download.Fetch(ctx, u.HTTP, upd.Source, path, upd.SHA256, nil); err != nil {
		return "", err
	}
	return path, nil
}

// compareVersions compares semantic versions a and b as -1, 0 or 1, ignoring
// build metadata such as +dev. ok is false when either is not a semantic
// version, such as "dev" for a build without a version.
func compareVersions(a, b string) (c int, ok bool) {
	pa, oka := parseVersion(a)
	pb, okb := parseVersion(b)
	if !oka || !okb {
		return 0, false
	}
	for i := range 3 {
		if c := cmp.Compare(pa.core[i], pb.core[i]); c != 0 {
			return c, true
		}
	}
	// A pre-release sorts before its release, and identifiers compare one by
	// one: numbers numerically and below text, text in ASCII order.
	switch {
	case pa.pre == nil && pb.pre == nil:
		return 0, true
	case pa.pre == nil:
		return 1, true
	case pb.pre == nil:
		return -1, true
	}
	for i := 0; i < len(pa.pre) && i < len(pb.pre); i++ {
		x, y := pa.pre[i], pb.pre[i]
		nx, errx := strconv.ParseUint(x, 10, 64)
		ny, erry := strconv.ParseUint(y, 10, 64)
		var c int
		switch {
		case errx == nil && erry == nil:
			c = cmp.Compare(nx, ny)
		case errx == nil:
			c = -1
		case erry == nil:
			c = 1
		default:
			c = strings.Compare(x, y)
		}
		if c != 0 {
			return c, true
		}
	}
	return cmp.Compare(len(pa.pre), len(pb.pre)), true
}

type semver struct {
	core [3]uint64
	pre  []string
}

func parseVersion(v string) (semver, bool) {
	var s semver
	v, _, _ = strings.Cut(v, "+")
	v, pre, hasPre := strings.Cut(v, "-")
	parts := strings.Split(v, ".")
	if len(parts) != 3 {
		return s, false
	}
	for i, p := range parts {
		n, err := strconv.ParseUint(p, 10, 64)
		if err != nil {
			return s, false
		}
		s.core[i] = n
	}
	if hasPre {
		s.pre = strings.Split(pre, ".")
		if slices.Contains(s.pre, "") {
			return s, false
		}
	}
	return s, true
}

// Install puts the verified binary at path in place of Binary, keeps the
// running one as Binary+".previous", opens the probation and starts the
// watchdog. The caller then exits so the service manager starts the new binary.
func (u *Updater) Install(path, version string) error {
	previous := u.Binary + ".previous"
	if u.Watch == nil {
		return errors.New("update: no rollback watchdog is configured")
	}
	if err := copyFile(u.Binary, previous); err != nil {
		return fmt.Errorf("update: keeping the previous binary: %w", err)
	}
	// The marker goes first, so a new binary in place always has a way back.
	probation := u.Probation
	if probation <= 0 {
		probation = Deadline
	}
	m := Marker{State: Pending, From: u.Version, To: version, Binary: u.Binary, Previous: previous, Probation: probation}
	if err := writeMarker(u.Dir, m); err != nil {
		return err
	}
	if err := u.Watch(previous); err != nil {
		os.Remove(u.marker())
		u.unwatch()
		return fmt.Errorf("update: installing the rollback watchdog: %w", err)
	}
	if err := copyFile(path, u.Binary); err != nil {
		os.Remove(u.marker())
		u.unwatch()
		return fmt.Errorf("update: installing the new binary: %w", err)
	}
	os.Remove(path)
	u.log().Info("update: installed; restarting", "from", u.Version, "to", version, "rollback_after", probation)
	return nil
}

// Healthy ends the probation once this binary has sent a heartbeat Roundhouse
// accepted. Call it after each one; only the first does any work.
func (u *Updater) Healthy() {
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.healthy {
		return
	}
	u.healthy = true
	m, err := ReadMarker(u.Dir)
	if err != nil || m.State != Pending || m.From == u.Version {
		return
	}
	if err := os.Remove(u.marker()); err != nil {
		u.log().Error("update: ending the probation", "error", err)
		u.healthy = false
		return
	}
	u.unwatch()
	u.log().Info("update: healthy heartbeat; keeping this version", "version", u.Version, "from", m.From)
}

func (u *Updater) unwatch() {
	if u.Unwatch == nil {
		return
	}
	if err := u.Unwatch(); err != nil {
		u.log().Error("update: removing the rollback watchdog", "error", err)
	}
}

// Watchdog waits out the probation in the state directory dir, timed from its
// own start. When the new binary has not called Healthy by then, it moves the
// previous binary back, records the rollback and calls restart, which
// restarts the service.
// Only one watchdog runs at a time; another returns nil at once.
func Watchdog(dir string, restart func() error, logger *slog.Logger) error {
	lock, err := os.OpenFile(filepath.Join(dir, "update.lock"), os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	defer lock.Close()
	if syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) != nil {
		return nil
	}
	start := time.Now() // time.Since reads the monotonic clock, which ignores wall-clock jumps
	for {
		m, err := ReadMarker(dir)
		if err != nil || m.State != Pending {
			logger.Info("update watchdog: probation ended")
			return nil
		}
		if m.Probation <= 0 {
			m.Probation = Deadline
		}
		if time.Since(start) >= m.Probation {
			logger.Warn("update watchdog: no healthy heartbeat; rolling back", "from", m.To, "to", m.From)
			if err := copyFile(m.Previous, m.Binary); err != nil {
				return fmt.Errorf("update watchdog: restoring %s: %w", m.Binary, err)
			}
			m.State, m.Reason = RolledBack, fmt.Sprintf("no healthy heartbeat within %v", m.Probation)
			if err := writeMarker(dir, m); err != nil {
				return err
			}
			return restart()
		}
		time.Sleep(time.Second)
	}
}

// ReadMarker reads the marker in the state directory dir.
func ReadMarker(dir string) (Marker, error) {
	var m Marker
	b, err := os.ReadFile(MarkerPath(dir))
	if err != nil {
		return m, err
	}
	return m, json.Unmarshal(b, &m)
}

func writeMarker(dir string, m Marker) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return state.WriteFile(MarkerPath(dir), append(b, '\n'), 0o600)
}

// copyFile replaces dst with an executable copy of src. A new file is renamed
// over dst, so the running binary is never written in place, which macOS
// punishes by killing the process.
func copyFile(src, dst string) error {
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return state.WriteFile(dst, data, 0o755)
}
