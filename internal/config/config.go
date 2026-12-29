// Package config reads and writes Tender's config file. The file is JSON, so
// Tender needs no parser beyond the standard library, and `tender join` writes
// it. Fields left out of the file take the per-OS defaults from Default.
package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strconv"

	"github.com/hickoryflow/tender/internal/state"
)

// EnvPath names the environment variable that overrides the config file path.
const EnvPath = "TENDER_CONFIG"

// DefaultListen is the proxy's default listen address: every interface, so
// Roundhouse can reach the node over the local network or Tailscale.
const DefaultListen = ":8740"

// DefaultDiskLimitGB caps the space downloaded models may use.
const DefaultDiskLimitGB = 100

// DefaultDownloadStreams is how many parallel requests download a large file.
const DefaultDownloadStreams = 4

type Config struct {
	// RoundhouseURL is the base URL of Roundhouse. Empty until the node joins.
	RoundhouseURL string `json:"roundhouse_url"`
	// Listen is the proxy's host:port. Use the Tailscale address to accept
	// requests only over Tailscale.
	Listen string `json:"listen"`
	// ModelDir holds downloaded model files.
	ModelDir string `json:"model_dir"`
	// DiskLimitGB caps the total size of files in ModelDir.
	DiskLimitGB int64 `json:"disk_limit_gb"`
	// DownloadStreams is how many parallel Range requests download a large
	// file; 1 downloads with one request (see internal/download).
	DownloadStreams int `json:"download_streams"`
	// RuntimesDir holds one directory per installed runtime version.
	RuntimesDir string `json:"runtimes_dir"`
	// StateFile is the path of the local state file (see internal/state).
	StateFile string `json:"state_file"`
}

// DataDir is where Tender keeps models, runtimes and state on goos when
// it runs as a system service.
func DataDir(goos string) string {
	if goos == "darwin" {
		return "/Library/Application Support/Tender"
	}
	return "/var/lib/tender"
}

// DefaultPath is the config file path: $TENDER_CONFIG when set, otherwise
// /etc/tender/config.json on Linux and WSL, and
// /Library/Application Support/Tender/config.json on macOS.
func DefaultPath() string {
	if p := os.Getenv(EnvPath); p != "" {
		return p
	}
	if runtime.GOOS == "darwin" {
		return filepath.Join(DataDir("darwin"), "config.json")
	}
	return "/etc/tender/config.json"
}

// Default returns the defaults for goos, such as runtime.GOOS.
func Default(goos string) Config {
	dir := DataDir(goos)
	return Config{
		Listen:          DefaultListen,
		ModelDir:        filepath.Join(dir, "models"),
		DiskLimitGB:     DefaultDiskLimitGB,
		DownloadStreams: DefaultDownloadStreams,
		RuntimesDir:     filepath.Join(dir, "runtimes"),
		StateFile:       filepath.Join(dir, "state.json"),
	}
}

// Load reads the config file at path over the defaults for this OS. A missing
// file yields the defaults. Unknown fields are an error, so a misspelled key
// is reported instead of silently ignored.
func Load(path string) (Config, error) {
	c := Default(runtime.GOOS)
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return c, nil
	}
	if err != nil {
		return Config{}, err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return Config{}, fmt.Errorf("config file %s: %w", path, err)
	}
	if err := c.Validate(); err != nil {
		return Config{}, fmt.Errorf("config file %s: %w", path, err)
	}
	return c, nil
}

// Save validates c and writes it to path atomically.
func Save(path string, c Config) error {
	if err := c.Validate(); err != nil {
		return err
	}
	data, err := json.MarshalIndent(c, "", "  ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return state.WriteFile(path, append(data, '\n'), 0o644)
}

// KeyFile is the path of the node's private key, which internal/identity
// loads and saves. It sits next to the state file, outside it, so the state
// file can be read and backed up without exposing the key.
func (c Config) KeyFile() string {
	return filepath.Join(filepath.Dir(c.StateFile), "node.key")
}

// Validate reports the first field that is unusable.
func (c Config) Validate() error {
	if c.RoundhouseURL != "" {
		u, err := url.Parse(c.RoundhouseURL)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" {
			return fmt.Errorf("roundhouse_url %q is not an http or https URL", c.RoundhouseURL)
		}
	}
	host, port, err := net.SplitHostPort(c.Listen)
	if err != nil {
		return fmt.Errorf("listen %q is not host:port: %w", c.Listen, err)
	}
	if n, err := strconv.Atoi(port); err != nil || n < 1 || n > 65535 {
		return fmt.Errorf("listen %q has no valid port", c.Listen)
	}
	if host != "" && net.ParseIP(host) == nil {
		return fmt.Errorf("listen %q must use an IP address, not a host name", c.Listen)
	}
	for _, p := range []struct{ name, path string }{
		{"model_dir", c.ModelDir}, {"runtimes_dir", c.RuntimesDir}, {"state_file", c.StateFile},
	} {
		if !filepath.IsAbs(p.path) {
			return fmt.Errorf("%s %q must be an absolute path", p.name, p.path)
		}
	}
	if c.DiskLimitGB <= 0 {
		return fmt.Errorf("disk_limit_gb must be positive, got %d", c.DiskLimitGB)
	}
	if c.DownloadStreams < 1 || c.DownloadStreams > 16 {
		return fmt.Errorf("download_streams must be from 1 to 16, got %d", c.DownloadStreams)
	}
	return nil
}
