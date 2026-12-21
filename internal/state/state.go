// Package state keeps Tender's one local state file: the node ID, the last
// placement and the model inventory. There is no database. Every write goes to
// a temporary file that is synced and then renamed over the old one, so a crash
// or power loss leaves either the old state or the new state, never a mix.
package state

import (
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"

	"github.com/hickoryflow/tender/internal/contract"
)

// FormatVersion is the version of the state file layout this package writes.
const FormatVersion = 1

// State is everything Tender needs to bring a node back after a restart or
// reboot without asking Roundhouse first. The node's private key is not here: internal/identity keeps it in its own
// file next to this one (config.Config.KeyFile).
type State struct {
	Version int    `json:"version"`
	NodeID  string `json:"node_id,omitempty"`
	// RoundhousePublicKey is the base64 Ed25519 key from enrollment that
	// verifies inference tokens, so the proxy keeps working while Roundhouse
	// is unreachable.
	RoundhousePublicKey string `json:"roundhouse_public_key,omitempty"`
	// ProxyURL is where Roundhouse reaches this node's proxy, as sent at
	// enrollment, so tender doctor can check it. Empty for nodes that joined
	// before Tender kept it.
	ProxyURL string `json:"proxy_url,omitempty"`
	// Placement is the last placement Tender applied, or nil before the first one.
	Placement *contract.Placement `json:"placement,omitempty"`
	// Models is the inventory of verified model files on disk.
	Models []Model `json:"models"`
	// Paused is set by `tender pause`: the node loads no models and takes no
	// requests, even after a restart, until `tender resume`.
	Paused bool `json:"paused,omitempty"`
}

// Model is one verified model file on disk.
type Model struct {
	Model   string               `json:"model"`
	Runtime contract.RuntimeName `json:"runtime"`
	Path    string               `json:"path"`
	SHA256  string               `json:"sha256"`
	Bytes   int64                `json:"bytes"`
}

// RoundhouseKey decodes RoundhousePublicKey for the proxy.
func (s *State) RoundhouseKey() (ed25519.PublicKey, error) {
	key, err := base64.StdEncoding.DecodeString(s.RoundhousePublicKey)
	if err != nil || len(key) != ed25519.PublicKeySize {
		return nil, fmt.Errorf("state holds no valid Roundhouse public key; join the node again")
	}
	return key, nil
}

// Load reads the state file at path. A missing file is not an error: it
// returns an empty state, as on a node that has not joined yet.
func Load(path string) (*State, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return &State{Version: FormatVersion}, nil
	}
	if err != nil {
		return nil, err
	}
	var s State
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("state file %s: %w", path, err)
	}
	if s.Version != FormatVersion {
		return nil, fmt.Errorf("state file %s has format version %d, this Tender reads %d", path, s.Version, FormatVersion)
	}
	return &s, nil
}

// Save writes s to path atomically, creating the parent directory if needed.
func Save(path string, s *State) error {
	out := *s
	out.Version = FormatVersion
	if out.Models == nil {
		out.Models = []Model{}
	}
	data, err := json.MarshalIndent(&out, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	return WriteFile(path, append(data, '\n'), 0o600)
}

// WriteFile replaces the file at path with data so that readers, and the file
// system after a crash or power loss, see either the old content or the new
// content in full. It writes a temporary file in the same directory, syncs it,
// renames it over path and syncs the directory so the rename itself is durable.
// On macOS, (*os.File).Sync uses F_FULLFSYNC, which flushes the drive cache.
func WriteFile(path string, data []byte, perm fs.FileMode) (err error) {
	dir, base := filepath.Split(path)
	if dir == "" {
		dir = "."
	}
	f, err := os.CreateTemp(dir, "."+base+".tmp-*")
	if err != nil {
		return err
	}
	tmp := f.Name()
	defer func() {
		if err != nil {
			f.Close()
			os.Remove(tmp)
		}
	}()
	if _, err = f.Write(data); err != nil {
		return err
	}
	if err = f.Chmod(perm); err != nil {
		return err
	}
	if err = f.Sync(); err != nil {
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	if err = os.Rename(tmp, path); err != nil {
		return err
	}
	return syncDir(dir)
}

func syncDir(dir string) error {
	d, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer d.Close()
	return d.Sync()
}
