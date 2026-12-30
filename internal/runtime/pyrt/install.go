// Package pyrt holds what the vLLM and MLX adapters share. Both runtimes are
// Python packages that Tender installs with a pinned uv into an isolated
// directory, both load Hugging Face style model directories, and both run one
// supervised server process per model on its own 127.0.0.1 port.
package pyrt

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/download"
	"github.com/hickoryflow/tender/internal/nvidia"
	rt "github.com/hickoryflow/tender/internal/runtime"
)

// uv and the Python it installs, as confirmed by the Phase 0 spikes.
const (
	uvVersion     = "0.12.9"
	pythonVersion = "3.12"
)

// uvPins maps GOOS/GOARCH to the uv release asset and its SHA-256.
var uvPins = map[string][2]string{
	"linux/amd64":  {"uv-x86_64-unknown-linux-gnu.tar.gz", "ec7a99cd05e0cd7f80243f135ce1361c76835cb0ee60055d14d20eba8eba1460"},
	"linux/arm64":  {"uv-aarch64-unknown-linux-gnu.tar.gz", "c36fe17937ff6bd16dc42fc13854b5465999fcab2efe0af559381e945e3c6001"},
	"darwin/arm64": {"uv-aarch64-apple-darwin.tar.gz", "301f72afaf54060f92da7016cb0115bd077f43a9c8e39c1d8170a0bac80fd398"},
}

// Marker is written into an install directory once it is complete.
type Marker struct {
	Version     string `json:"version"`
	Accelerator string `json:"accelerator"`
	// Packages are the installed versions the runtime reported, such as
	// "vllm 0.35.0+cpu torch 2.14.0+cpu".
	Packages string `json:"packages"`
	// CUDA is the CUDA toolkit of a CUDA build, such as "13.2", which the
	// driver must support; empty for other builds.
	CUDA string `json:"cuda,omitempty"`
	// Compat says the build runs on an older driver through CUDA forward
	// compatibility, such as "13.2 via forward-compat (driver 595.112.13 user space)".
	Compat string `json:"compat,omitempty"`
}

const markerFile = "tender-install.json"

// InstallVenv installs a Python runtime into dir from scratch: a pinned uv
// binary in dir/bin, a uv-managed Python in dir/python, a venv in dir/venv, and
// then `uv pip install pipArgs...` into that venv. Nothing outside dir is
// touched, and uv's download cache is deleted afterwards. A venv cannot be
// moved, so the install happens in place; WriteMarker marks it complete.
func InstallVenv(ctx context.Context, client *http.Client, dir string, pipArgs ...string) error {
	pin, ok := uvPins[runtime.GOOS+"/"+runtime.GOARCH]
	if !ok {
		return fmt.Errorf("no pinned uv for %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Join(dir, "hf-empty", "hub"), 0o755); err != nil {
		return err
	}
	archive := filepath.Join(dir, "downloads", pin[0])
	url := "https://github.com/astral-sh/uv/releases/download/" + uvVersion + "/" + pin[0]
	if err := download.Fetch(ctx, client, url, archive, pin[1], nil); err != nil {
		return fmt.Errorf("uv: %w", err)
	}
	if err := extractArchive(archive, filepath.Join(dir, "bin"), true); err != nil {
		return fmt.Errorf("uv: unpack: %w", err)
	}

	env := append(cleanEnv(),
		"UV_CACHE_DIR="+filepath.Join(dir, "uv-cache"),
		"UV_PYTHON_INSTALL_DIR="+filepath.Join(dir, "python"),
		"UV_NO_CONFIG=1",
	)
	uv := filepath.Join(dir, "bin", "uv")
	venv := filepath.Join(dir, "venv")
	for _, args := range [][]string{
		{"python", "install", pythonVersion},
		{"venv", "--python", pythonVersion, "--managed-python", venv},
		append([]string{"pip", "install", "--python", filepath.Join(venv, "bin", "python")}, pipArgs...),
	} {
		cmd := exec.CommandContext(ctx, uv, args...)
		cmd.Env, cmd.Dir = env, dir
		if out, err := cmd.CombinedOutput(); err != nil {
			return fmt.Errorf("uv %s: %v: %s", args[0], err, tail(out))
		}
	}
	os.RemoveAll(filepath.Join(dir, "uv-cache"))
	os.RemoveAll(filepath.Join(dir, "downloads"))
	return nil
}

// PipInstall runs `uv pip install pipArgs...` into an existing install's
// venv, such as to add packages an older install lacks, with InstallVenv's
// pinned uv, and deletes uv's download cache afterwards.
func PipInstall(ctx context.Context, dir string, pipArgs ...string) error {
	cmd := exec.CommandContext(ctx, filepath.Join(dir, "bin", "uv"),
		append([]string{"pip", "install", "--python", filepath.Join(dir, "venv", "bin", "python")}, pipArgs...)...)
	cmd.Env = append(cleanEnv(),
		"UV_CACHE_DIR="+filepath.Join(dir, "uv-cache"),
		"UV_PYTHON_INSTALL_DIR="+filepath.Join(dir, "python"),
		"UV_NO_CONFIG=1",
	)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	os.RemoveAll(filepath.Join(dir, "uv-cache"))
	if err != nil {
		return fmt.Errorf("uv pip: %v: %s", err, tail(out))
	}
	return nil
}

// Python runs code with the install's Python in isolated mode and returns its
// trimmed standard output.
func Python(ctx context.Context, dir, code string) (string, error) {
	cmd := exec.CommandContext(ctx, filepath.Join(dir, "venv", "bin", "python"), "-I", "-c", code)
	cmd.Env, cmd.Dir = cleanEnv(), dir
	out, err := cmd.Output()
	if err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return "", fmt.Errorf("%v: %s", err, tail(ee.Stderr))
		}
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

func WriteMarker(dir string, m Marker) error {
	b, err := json.Marshal(m)
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(dir, markerFile), b, 0o644)
}

func ReadMarker(dir string) (Marker, error) {
	var m Marker
	b, err := os.ReadFile(filepath.Join(dir, markerFile))
	if err != nil {
		return m, err
	}
	return m, json.Unmarshal(b, &m)
}

// Detect reports the newest complete install under root, which holds one
// directory per version.
func Detect(root string) (rt.Install, bool, error) {
	entries, err := os.ReadDir(root)
	if errors.Is(err, os.ErrNotExist) {
		return rt.Install{}, false, nil
	} else if err != nil {
		return rt.Install{}, false, err
	}
	var best rt.Install
	found := false
	for _, e := range entries {
		dir := filepath.Join(root, e.Name())
		m, err := ReadMarker(dir)
		if err != nil {
			continue
		}
		if !found || newer(m.Version, best.Version) {
			best, found = rt.Install{Version: m.Version, Dir: dir}, true
		}
	}
	return best, found, nil
}

// InstallDir returns the install of version under root, or the newest one
// when version is empty, with its marker.
func InstallDir(root, version string) (string, Marker, error) {
	dir := filepath.Join(root, version)
	if version == "" {
		inst, ok, err := Detect(root)
		if err != nil {
			return "", Marker{}, err
		}
		if !ok {
			return "", Marker{}, fmt.Errorf("not installed")
		}
		dir = inst.Dir
	}
	m, err := ReadMarker(dir)
	if err != nil {
		return "", Marker{}, fmt.Errorf("version %q is not installed", version)
	}
	return dir, m, nil
}

// newer compares dotted numeric versions such as 0.35.0 and 0.9.1.
func newer(a, b string) bool {
	as, bs := strings.Split(a, "."), strings.Split(b, ".")
	for i := range max(len(as), len(bs)) {
		var x, y int
		if i < len(as) {
			x, _ = strconv.Atoi(as[i])
		}
		if i < len(bs) {
			y, _ = strconv.Atoi(bs[i])
		}
		if x != y {
			return x > y
		}
	}
	return false
}

// Env is the environment for a runtime process: Tender's own, without the
// variables that change how Python, uv, Hugging Face or the runtimes behave
// (such as VLLM_DEBUG_LOG_API_SERVER_RESPONSE, which logs responses), plus
// extra.
func Env(extra ...string) []string {
	return append(cleanEnv(), extra...)
}

func cleanEnv() []string {
	var env []string
	for _, kv := range os.Environ() {
		name, _, _ := strings.Cut(kv, "=")
		drop := name == "VIRTUAL_ENV" || name == "TMPDIR"
		for _, p := range []string{"PYTHON", "UV_", "PIP_", "HF_", "HUGGINGFACE_", "TRANSFORMERS_", "VLLM_", "MLX_", "CONDA_"} {
			drop = drop || strings.HasPrefix(name, p)
		}
		if !drop {
			env = append(env, kv)
		}
	}
	return nvidia.Env(env)
}

// tail returns the end of a command's output for an error message.
func tail(out []byte) string {
	s := strings.TrimSpace(string(out))
	if len(s) > 2000 {
		s = "..." + s[len(s)-2000:]
	}
	return s
}
