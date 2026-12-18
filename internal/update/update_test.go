package update

import (
	"context"
	"crypto/ed25519"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

func devKey(t *testing.T) ed25519.PrivateKey {
	t.Helper()
	b, err := os.ReadFile("testdata/dev-release.key")
	if err != nil {
		t.Fatal(err)
	}
	seed, err := base64.StdEncoding.DecodeString(strings.TrimSpace(string(b)))
	if err != nil {
		t.Fatal(err)
	}
	return ed25519.NewKeyFromSeed(seed)
}

// An update is installed only with a valid release signature, a checksum
// mismatch can be retried, and a new binary that sends no healthy heartbeat in
// time is replaced by the previous one, which refuses that version again.
func TestUpdateSignatureAndRollback(t *testing.T) {
	key := devKey(t)
	newBin := []byte("#!new tender 2.0")
	portal := true // a captive portal answers instead of the cache at first
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if portal {
			w.Write([]byte("<html>Sign in to the hotel Wi-Fi</html>"))
			return
		}
		w.Write(newBin)
	}))
	defer srv.Close()
	sum := sha256.Sum256(newBin)
	_, otherKey, _ := ed25519.GenerateKey(nil)
	sign := func(k ed25519.PrivateKey, version string) string {
		return base64.StdEncoding.EncodeToString(ed25519.Sign(k, Message(version, hex.EncodeToString(sum[:]))))
	}

	dir := t.TempDir()
	bin := filepath.Join(dir, "tender")
	if err := os.WriteFile(bin, []byte("#!old tender 1.0"), 0o755); err != nil {
		t.Fatal(err)
	}
	spawned, unwatched := 0, 0
	newUpdater := func(version string) *Updater {
		return &Updater{
			Key: key.Public().(ed25519.PublicKey), Binary: bin, Dir: dir, Version: version,
			Probation: 50 * time.Millisecond,
			Watch:     func(string) error { spawned++; return nil },
			Unwatch:   func() error { unwatched++; return nil },
			Logger:    slog.New(slog.NewTextHandler(io.Discard, nil)),
		}
	}
	upd := contract.TenderUpdate{Source: srv.URL, SHA256: hex.EncodeToString(sum[:])}
	ctx := context.Background()
	blocked := func(u *Updater, version string) bool { _, ok := u.Blocked(version); return ok }

	// A checksum mismatch is not final: the version can be tried again.
	old := newUpdater("1.0.0")
	upd.Signature = sign(key, "2.0.0")
	if _, err := old.Fetch(ctx, "2.0.0", upd); err == nil || errors.Is(err, ErrRejected) || blocked(old, "2.0.0") {
		t.Fatalf("Fetch through a captive portal = %v, blocked %v; want a retryable error", err, blocked(old, "2.0.0"))
	}
	portal = false

	// A signature from another key, such as one a compromised Roundhouse
	// made, is refused and leaves nothing behind.
	// A release signature binds the version: 2.0.0's cannot install as 2.0.1.
	if _, err := old.Fetch(ctx, "2.0.1", upd); !errors.Is(err, ErrRejected) {
		t.Fatalf("Fetch of 2.0.0's binary offered as 2.0.1 = %v, want ErrRejected", err)
	}
	// A validly signed older version is refused; +dev build metadata is ignored.
	upd.Signature = sign(key, "0.9.0")
	if _, err := newUpdater("1.0.0+dev").Fetch(ctx, "0.9.0", upd); !errors.Is(err, ErrRejected) {
		t.Fatalf("Fetch of a downgrade = %v, want ErrRejected", err)
	}
	upd.Signature = sign(otherKey, "2.0.0")
	if _, err := old.Fetch(ctx, "2.0.0", upd); !errors.Is(err, ErrRejected) {
		t.Fatalf("Fetch of a binary signed with another key = %v, want ErrRejected", err)
	}
	if !blocked(old, "2.0.0") || blocked(old, "2.1.0") {
		t.Fatal("want 2.0 blocked after its rejection and 2.1 allowed")
	}
	if _, err := os.Stat(filepath.Join(dir, "updates", "tender-2.0.0")); !os.IsNotExist(err) {
		t.Fatal("refused binary left on disk")
	}
	if _, err := (&Updater{Binary: bin, Dir: dir, Version: "1.0.0"}).Fetch(ctx, "2.0.0", upd); err == nil {
		t.Fatal("a build without a release key accepted an update")
	}

	// A good signature installs, keeping the old binary for rollback.
	upd.Signature = sign(key, "2.0.0")
	path, err := old.Fetch(ctx, "2.0.0", upd)
	if err != nil {
		t.Fatal(err)
	}
	if err := old.Install(path, "2.0.0"); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(bin); string(b) != string(newBin) || spawned != 1 {
		t.Fatalf("after Install: binary %q, watchdogs %d", b, spawned)
	}

	// The new binary never sends a healthy heartbeat: the watchdog restores
	// the old binary and restarts the service.
	restarts := 0
	if err := Watchdog(dir, func() error { restarts++; return nil }, slog.New(slog.NewTextHandler(io.Discard, nil))); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(bin); string(b) != "#!old tender 1.0" || restarts != 1 {
		t.Fatalf("after rollback: binary %q, restarts %d", b, restarts)
	}
	back := newUpdater("1.0.0")
	back.Resume()
	if ev, ok := back.Blocked("2.0.0"); !ok || ev.Type != contract.EventFailed || !strings.Contains(ev.Detail, "rolled back") ||
		ev.TenderVersion != "2.0.0" || ev.UpdateResult != contract.UpdateRolledBack {
		t.Fatalf("Blocked after rollback = %+v, %v; want the rolled_back event", ev, ok)
	}
	if blocked(back, "2.1.0") {
		t.Fatal("want 2.1 allowed after the rollback of 2.0")
	}

	// A new binary that sends a healthy heartbeat keeps its place.
	upd.Signature = sign(key, "2.1.0")
	path, err = back.Fetch(ctx, "2.1.0", upd)
	if err != nil {
		t.Fatal(err)
	}
	if err := back.Install(path, "2.1.0"); err != nil {
		t.Fatal(err)
	}
	unwatched = 0
	newUpdater("2.1.0").Healthy()
	if unwatched != 1 {
		t.Fatalf("Healthy removed the watchdog service %d times, want 1", unwatched)
	}
	time.Sleep(100 * time.Millisecond) // past the probation
	if err := Watchdog(dir, func() error { restarts++; return nil }, slog.New(slog.NewTextHandler(io.Discard, nil))); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(bin); string(b) != string(newBin) || restarts != 1 {
		t.Fatalf("healthy update was rolled back: binary %q, restarts %d", b, restarts)
	}
}
