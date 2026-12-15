package state

import (
	"crypto/ed25519"
	"encoding/base64"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

var rhKey = ed25519.NewKeyFromSeed(make([]byte, 32)).Public().(ed25519.PublicKey)

func sample(n int) *State {
	s := &State{NodeID: "node-123", RoundhousePublicKey: base64.StdEncoding.EncodeToString(rhKey), Placement: &contract.Placement{Version: int64(n)}}
	for i := 0; i < 200; i++ {
		m := fmt.Sprintf("model-%d-%d", n, i)
		s.Placement.Models = append(s.Placement.Models, contract.PlacedModel{
			Model: m, Runtime: contract.LlamaCpp, RuntimeVersion: "b4000",
			Source: "https://roundhouse.example/cache/" + m, SHA256: strings.Repeat("ab", 32),
			Context: 8192, MemoryMB: 9000,
		})
		s.Models = append(s.Models, Model{Model: m, Runtime: contract.LlamaCpp, Path: "/models/" + m + ".gguf", SHA256: strings.Repeat("cd", 32), Bytes: 5 << 30})
	}
	return s
}

func TestSaveLoadRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "sub", "state.json")
	want := sample(7)
	if err := Save(path, want); err != nil {
		t.Fatal(err)
	}
	got, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	want.Version = FormatVersion
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("round trip changed state:\n got %+v\nwant %+v", got, want)
	}
	if key, err := got.RoundhouseKey(); err != nil || !key.Equal(rhKey) {
		t.Errorf("RoundhouseKey() = %x, %v; want the enrolled key", key, err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Errorf("state file mode = %v, want 0600", info.Mode().Perm())
	}
	entries, _ := os.ReadDir(filepath.Dir(path))
	if len(entries) != 1 {
		t.Errorf("directory holds %d files after save, want only state.json", len(entries))
	}
}

func TestRoundhouseKeyRejectsBadKeys(t *testing.T) {
	for _, k := range []string{"", "not base64!", base64.StdEncoding.EncodeToString(rhKey[:31])} {
		if _, err := (&State{RoundhousePublicKey: k}).RoundhouseKey(); err == nil {
			t.Errorf("RoundhouseKey accepted %q", k)
		}
	}
}

func TestLoadMissingIsEmpty(t *testing.T) {
	s, err := Load(filepath.Join(t.TempDir(), "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	if s.NodeID != "" || s.Placement != nil || len(s.Models) != 0 {
		t.Fatalf("missing file loaded as %+v, want empty state", s)
	}
}

func TestLoadRejectsBadFiles(t *testing.T) {
	for name, content := range map[string]string{
		"truncated":      `{"version":1,"node_id":"n`,
		"empty":          ``,
		"future version": `{"version":2,"node_id":"n","models":[]}`,
		"no version":     `{"node_id":"n","models":[]}`,
	} {
		path := filepath.Join(t.TempDir(), "state.json")
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(path); err == nil {
			t.Errorf("%s: Load succeeded, want an error", name)
		}
	}
}

// TestKilledWriterNeverCorrupts kills a process in the middle of saving, over
// and over, and checks the file always holds one complete state. Writing the
// file in place instead of renaming fails this test.
func TestKilledWriterNeverCorrupts(t *testing.T) {
	if testing.Short() {
		t.Skip("spawns writer processes")
	}
	path := filepath.Join(t.TempDir(), "state.json")
	if err := Save(path, sample(0)); err != nil {
		t.Fatal(err)
	}
	for round := 0; round < 25; round++ {
		cmd := exec.Command(os.Args[0], "-test.run=^TestHelperWriter$")
		cmd.Env = append(os.Environ(), "TENDER_STATE_WRITER="+path)
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		time.Sleep(time.Duration(20+round*3) * time.Millisecond)
		cmd.Process.Kill()
		cmd.Wait()
		s, err := Load(path)
		if err != nil {
			t.Fatalf("round %d: state unreadable after kill: %v", round, err)
		}
		n := s.Placement.Version
		if !reflect.DeepEqual(s.Placement, sample(int(n)).Placement) || len(s.Models) != 200 {
			t.Fatalf("round %d: state for placement %d is incomplete", round, n)
		}
	}
}

// TestHelperWriter is the process TestKilledWriterNeverCorrupts kills. It
// saves a new state in a loop until it is killed.
func TestHelperWriter(t *testing.T) {
	path := os.Getenv("TENDER_STATE_WRITER")
	if path == "" {
		t.Skip("helper process only")
	}
	for i := 1; ; i++ {
		if err := Save(path, sample(i)); err != nil {
			t.Fatal(err)
		}
	}
}
