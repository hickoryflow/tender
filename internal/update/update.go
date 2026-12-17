// Package update replaces the Tender binary when Roundhouse asks for another
// version, and puts the previous one back when the new one does not prove
// itself (docs/architecture/overview.md, Updates).
//
// The steps, with the node draining in between:
//
//  1. Fetch downloads the binary from the signed cache link, checks its
//     SHA-256, and verifies its Ed25519 signature with the release key built
//     into the running binary. Roundhouse cannot sign releases.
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
//     reports the rollback and refuses that version until Roundhouse wants
//     another one.
//
// The watchdog is a service of its own, started by systemd or launchd at boot
// until the probation ends, so it rolls back a new binary that crashes before
// any of its code runs, even across a reboot. Its deadline is fixed at
// install, so after a late reboot it rolls back at once.
package update

import (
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

// ErrRejected wraps a Fetch failure that retrying cannot fix: a checksum or
// signature mismatch, or a build with no release key.
var ErrRejected = errors.New("update rejected")

// Marker is the update.json file in the state directory.
type Marker struct {
	State    string    `json:"state"`
	From     string    `json:"from"` // version that started the update
	To       string    `json:"to"`   // version installed
	Binary   string    `json:"binary"`
	Previous string    `json:"previous"`
	Deadline time.Time `json:"deadline"`
	Reason   string    `json:"reason,omitempty"`
	Reported bool      `json:"reported,omitempty"`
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
// watchdog service. On the previous binary after a rollback it returns the
// event that reports it, once.
func (u *Updater) Resume() []contract.Event {
	m, err := ReadMarker(u.Dir)
	if err != nil {
		u.unwatch()
		return nil
	}
	// The binary that started the update is told apart by version, since a
	// release may report a version other than the one Roundhouse named.
	if m.State == Pending && m.From != u.Version {
		return nil // on probation; the watchdog service is running
	}
	u.unwatch()
	if m.State == Pending {
		// The previous binary is running again while the update is open: the
		// rollback put it back but stopped before it updated the marker.
		m.State, m.Reason = RolledBack, "the previous version is running again"
	}
	if m.State != RolledBack || m.Reported {
		return nil
	}
	m.Reported = true
	if err := writeMarker(u.Dir, m); err != nil {
		u.log().Error("update: saving the update marker", "error", err)
	}
	u.log().Warn("update: rolled back", "from", m.To, "to", u.Version, "reason", m.Reason)
	return []contract.Event{{
		Type:          contract.EventFailed,
		At:            time.Now().UTC(),
		Detail:        fmt.Sprintf("Tender update to %s was rolled back to %s: %s", m.To, u.Version, m.Reason),
		TenderVersion: m.To,
		UpdateResult:  contract.UpdateRolledBack,
	}}
}

// Blocked reports whether version was rolled back or rejected on this node,
// so it is not tried again until Roundhouse wants another version.
func (u *Updater) Blocked(version string) bool {
	m, err := ReadMarker(u.Dir)
	return err == nil && (m.State == RolledBack || m.State == Rejected) && m.To == version
}

// reject records that version failed verification, so Blocked refuses it
// across restarts, and returns err wrapped in ErrRejected.
func (u *Updater) reject(version string, err error) error {
	if werr := writeMarker(u.Dir, Marker{State: Rejected, From: u.Version, To: version, Reason: err.Error()}); werr != nil {
		u.log().Error("update: saving the update marker", "error", werr)
	}
	return fmt.Errorf("%w: %w", ErrRejected, err)
}

// Fetch downloads the binary for version and verifies its checksum and
// release signature. It returns the path of the verified file.
func (u *Updater) Fetch(ctx context.Context, version string, upd contract.TenderUpdate) (string, error) {
	if len(u.Key) != ed25519.PublicKeySize {
		return "", u.reject(version, errors.New("update: this build has no release key, so it cannot verify updates"))
	}
	name := "tender-" + version
	if version == "" || !filepath.IsLocal(name) || strings.ContainsAny(version, `/\`) {
		return "", fmt.Errorf("update: bad version %q", version)
	}
	path := filepath.Join(u.Dir, "updates", name)
	if err := download.Fetch(ctx, u.HTTP, upd.Source, path, upd.SHA256, nil); err != nil {
		if errors.Is(err, download.ErrChecksum) {
			return "", u.reject(version, err)
		}
		return "", err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	if err := Verify(u.Key, data, upd.Signature); err != nil {
		os.Remove(path)
		return "", u.reject(version, err)
	}
	return path, nil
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
	m := Marker{State: Pending, From: u.Version, To: version, Binary: u.Binary, Previous: previous, Deadline: time.Now().Add(probation).UTC()}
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

// Watchdog waits out the probation in the state directory dir. When the new
// binary has not called Healthy by the deadline, it moves the previous binary
// back, records the rollback and calls restart, which restarts the service.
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
	for {
		m, err := ReadMarker(dir)
		if err != nil || m.State != Pending {
			logger.Info("update watchdog: probation ended")
			return nil
		}
		if time.Now().After(m.Deadline) {
			logger.Warn("update watchdog: no healthy heartbeat; rolling back", "from", m.To, "to", m.From)
			if err := copyFile(m.Previous, m.Binary); err != nil {
				return fmt.Errorf("update watchdog: restoring %s: %w", m.Binary, err)
			}
			m.State, m.Reason = RolledBack, "no healthy heartbeat before the deadline"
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
