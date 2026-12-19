package llamacpp

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/download"
	"github.com/hickoryflow/tender/internal/nvidia"
	rt "github.com/hickoryflow/tender/internal/runtime"
)

// PinnedVersion is the llama.cpp build this Tender release installs. Builds
// ship as GitHub releases tagged bNNNNN; b12977 is the build behind the
// v1.1.1 release notes. See docs/architecture/spikes/llamacpp.md.
const PinnedVersion = "b12977"

// archive is one release asset and its SHA-256 from the GitHub release.
type archive struct {
	name   string
	sha256 string
}

// variant is the set of archives that make up one installable build.
type variant struct {
	accel    string    // "cpu", "cuda" or "metal"
	archives []archive // extracted in order into the same directory
}

// pins maps version, then GOOS/GOARCH/accelerator, to the archives to install.
var pins = map[string]map[string]variant{
	"b12977": {
		"linux/amd64/cpu": {"cpu", []archive{
			{"llama-b12977-bin-ubuntu-x64.tar.gz", "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b"},
		}},
		"linux/amd64/cuda": {"cuda", []archive{
			{"llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz", "2681e4e0c6ce86cd6ff90130b830a8afbeeb8da66ecb31003c22fd9b3e12b043"},
			{"cudart-llama-b12977-bin-ubuntu-cuda-13.5-x64.tar.gz", "3be25df1d65371c4d7bba014ed12b8c4f2fcc557c3df2202b781503b6b876ba2"},
		}},
		// linux/arm64 CUDA covers the DGX Spark: the build carries sm_121a code
		// for its GB10 GPU.
		"linux/arm64/cpu": {"cpu", []archive{
			{"llama-b12977-bin-ubuntu-arm64.tar.gz", "529eec8ca95e3efda5bfe0adc5d9b14ea034dfeb43d6916028f75e74aa071b8d"},
		}},
		"linux/arm64/cuda": {"cuda", []archive{
			{"llama-b12977-bin-ubuntu-cuda-13.5-arm64.tar.gz", "add44c88a3ba71f6738f7d8532786d1281a93606410e6e1cd53dd219828e0ca1"},
			{"cudart-llama-b12977-bin-ubuntu-cuda-13.5-arm64.tar.gz", "30ce779518936d77631f76c507dfe944074b3b1e3018e900c4252377e1378853"},
		}},
		"darwin/arm64/metal": {"metal", []archive{
			{"llama-b12977-bin-macos-arm64.tar.gz", "3eca6041c3a4e1a42c56136c34b88c55f5dc52028b8947f3e688548de1d7b1c9"},
		}},
	},
}

const releaseURL = "https://github.com/ggml-org/llama.cpp/releases/download/"

// marker is written into an install directory once it is complete.
type marker struct {
	Version     string `json:"version"`
	Accelerator string `json:"accelerator"`
}

const markerFile = "tender-install.json"

// accelerator picks the build for this machine: CUDA when nvidia.Present
// finds a GPU (Linux or WSL), Metal on Apple silicon, CPU otherwise.
func (a *Adapter) accelerator() string {
	if a.cfg.Accelerator != "" {
		return a.cfg.Accelerator
	}
	switch {
	case runtime.GOOS == "darwin":
		return "metal"
	case nvidia.Present():
		return "cuda"
	}
	return "cpu"
}

func (a *Adapter) installRoot() string { return filepath.Join(a.cfg.RuntimeDir, "llamacpp") }

// Install downloads, verifies and unpacks the pinned build into
// RuntimeDir/llamacpp/<version>. With sources, Tender downloads the archives
// from Roundhouse's cache instead of GitHub, but only when their hashes are
// exactly the pinned set for this machine, so Roundhouse cannot choose what
// runs. A lone runtime_source from an older Roundhouse matches only a
// single-archive build.
func (a *Adapter) Install(ctx context.Context, version string, sources []contract.RuntimeArchive) error {
	accel := a.accelerator()
	key := runtime.GOOS + "/" + runtime.GOARCH + "/" + accel
	v, ok := pins[version][key]
	if !ok {
		return fmt.Errorf("llamacpp: no pinned build of %q for %s", version, key)
	}
	urls, err := archiveURLs(version, v.archives, sources)
	if err != nil {
		return fmt.Errorf("llamacpp: %s %s: %w", version, key, err)
	}
	archives := v.archives
	dir := filepath.Join(a.installRoot(), version)
	if m, err := readMarker(dir); err == nil && m.Accelerator == accel {
		return nil
	}

	dlDir := filepath.Join(a.installRoot(), ".downloads")
	tmp := filepath.Join(a.installRoot(), ".tmp-"+version)
	if err := os.RemoveAll(tmp); err != nil {
		return err
	}
	if err := os.MkdirAll(tmp, 0o755); err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	for i, ar := range archives {
		url := urls[i]
		path := filepath.Join(dlDir, ar.name)
		if err := download.Fetch(ctx, a.cfg.HTTPClient, url, path, ar.sha256, nil); err != nil {
			return fmt.Errorf("llamacpp install: %w", err)
		}
		if err := extractTarGz(path, tmp); err != nil {
			return fmt.Errorf("llamacpp install: unpack %s: %w", ar.name, err)
		}
	}

	server := filepath.Join(tmp, "llama-server")
	out, err := exec.CommandContext(ctx, server, "--version").CombinedOutput()
	if build := "build " + strings.TrimPrefix(version, "b"); err != nil || !strings.Contains(string(out), build) {
		return fmt.Errorf("llamacpp install: %s --version did not report %s: %v: %s", server, build, err, out)
	}
	if accel == "cuda" {
		// Without a working driver the CUDA build quietly runs on the CPU, so
		// check that it sees a GPU.
		out, _ := exec.CommandContext(ctx, server, "--list-devices").CombinedOutput()
		if !strings.Contains(string(out), "CUDA") {
			return fmt.Errorf("llamacpp install: the CUDA build finds no NVIDIA GPU; install or update the NVIDIA driver to one that supports CUDA 13.5: %s", strings.TrimSpace(string(out)))
		}
	}
	b, _ := json.Marshal(marker{Version: version, Accelerator: accel})
	if err := os.WriteFile(filepath.Join(tmp, markerFile), b, 0o644); err != nil {
		return err
	}
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	if err := os.Rename(tmp, dir); err != nil {
		return err
	}
	for _, ar := range archives {
		os.Remove(filepath.Join(dlDir, ar.name))
	}
	return nil
}

// archiveURLs returns where to download each pinned archive: GitHub without
// sources, or the source whose hash is that archive's pin. Sources must be
// exactly the pinned set, in any order.
func archiveURLs(version string, pinned []archive, sources []contract.RuntimeArchive) ([]string, error) {
	urls := make([]string, len(pinned))
	if len(sources) == 0 {
		for i, ar := range pinned {
			urls[i] = releaseURL + version + "/" + ar.name
		}
		return urls, nil
	}
	if len(sources) != len(pinned) {
		return nil, fmt.Errorf("the placement offers %d runtime archives; this Tender pins %d", len(sources), len(pinned))
	}
	for _, src := range sources {
		i := slices.IndexFunc(pinned, func(ar archive) bool { return strings.EqualFold(ar.sha256, src.SHA256) })
		if i < 0 || urls[i] != "" {
			return nil, fmt.Errorf("runtime archive %s is not one this Tender pins", src.SHA256)
		}
		urls[i] = src.Source
	}
	return urls, nil
}

// Detect reports the newest complete install.
func (a *Adapter) Detect(ctx context.Context) (rt.Install, bool, error) {
	entries, err := os.ReadDir(a.installRoot())
	if errors.Is(err, os.ErrNotExist) {
		return rt.Install{}, false, nil
	} else if err != nil {
		return rt.Install{}, false, err
	}
	var best rt.Install
	bestBuild := -1
	for _, e := range entries {
		dir := filepath.Join(a.installRoot(), e.Name())
		m, err := readMarker(dir)
		if err != nil {
			continue
		}
		if n, _ := strconv.Atoi(strings.TrimPrefix(m.Version, "b")); n > bestBuild {
			best, bestBuild = rt.Install{Version: m.Version, Dir: dir}, n
		}
	}
	return best, bestBuild >= 0, nil
}

func readMarker(dir string) (marker, error) {
	var m marker
	b, err := os.ReadFile(filepath.Join(dir, markerFile))
	if err != nil {
		return m, err
	}
	return m, json.Unmarshal(b, &m)
}

// extractTarGz unpacks a release archive into dest, dropping the archive's top
// directory (llama-bNNNNN/). It keeps the symlinks between shared libraries and
// refuses entries that would land outside dest.
func extractTarGz(path, dest string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	tr := tar.NewReader(gz)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return nil
		} else if err != nil {
			return err
		}
		_, rel, _ := strings.Cut(strings.TrimPrefix(h.Name, "./"), "/")
		rel = filepath.Clean(rel)
		if rel == "." || rel == "" {
			continue
		}
		if !filepath.IsLocal(rel) {
			return fmt.Errorf("unsafe path %q", h.Name)
		}
		target := filepath.Join(dest, rel)
		switch h.Typeflag {
		case tar.TypeDir:
			if err := os.MkdirAll(target, 0o755); err != nil {
				return err
			}
		case tar.TypeReg:
			if err := os.MkdirAll(filepath.Dir(target), 0o755); err != nil {
				return err
			}
			out, err := os.OpenFile(target, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, os.FileMode(h.Mode)&0o755|0o644)
			if err != nil {
				return err
			}
			_, err = io.Copy(out, tr)
			if cerr := out.Close(); err == nil {
				err = cerr
			}
			if err != nil {
				return err
			}
		case tar.TypeSymlink:
			if !filepath.IsLocal(filepath.Join(filepath.Dir(rel), h.Linkname)) {
				return fmt.Errorf("unsafe symlink %q -> %q", h.Name, h.Linkname)
			}
			os.Remove(target)
			if err := os.Symlink(h.Linkname, target); err != nil {
				return err
			}
		}
	}
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
