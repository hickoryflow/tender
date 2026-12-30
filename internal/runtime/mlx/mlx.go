// Package mlx drives mlx-lm's server on Apple silicon: one supervised
// `mlx_lm server` process per placed model, each on its own 127.0.0.1 port,
// installed with a pinned uv into its own directory.
// docs/architecture/spikes/mlx.md has the findings behind the flags used here.
//
// # The request's model
//
// mlx_lm loads whatever model a request's "model" field names, replacing the
// one it serves. The adapter starts each server with --model set to the
// placed model's name and its working directory set to a directory where that
// name is a symlink to the model's files. The proxy only forwards a request to
// the server of the model its body names, so every request a server gets names
// its own --model, which mlx_lm treats as the model already loaded. A request
// can still name other files through "adapters" or "draft_model";
// RewriteRequest removes those.
package mlx

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/pyrt"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// PinnedVersion is the mlx-lm release this Tender release installs.
const PinnedVersion = "0.32.2"

// Config says where the adapter keeps its files.
type Config struct {
	RuntimeDir string // installs go in RuntimeDir/mlx/<version>
	ModelDir   string // model directories, one per model
	StateDir   string // pid and log files and working directories of the servers
	HTTPClient *http.Client
	// Supervise tunes restarts. OnEvent there is replaced by the one below.
	Supervise supervise.Options
	// OnEvent, when set, receives each server process's lifecycle events.
	OnEvent func(model string, e supervise.Event)
}

// Adapter implements runtime.Adapter for MLX.
type Adapter struct {
	cfg     Config
	models  pyrt.Models
	servers *pyrt.Servers
}

var _ rt.Adapter = (*Adapter)(nil)

func New(cfg Config) *Adapter {
	if cfg.HTTPClient == nil {
		cfg.HTTPClient = http.DefaultClient
	}
	return &Adapter{
		cfg:    cfg,
		models: pyrt.Models{Dir: cfg.ModelDir, Client: cfg.HTTPClient},
		servers: &pyrt.Servers{
			Runtime: "mlx", StateDir: filepath.Join(cfg.StateDir, "mlx"),
			Supervise: cfg.Supervise, OnEvent: cfg.OnEvent,
		},
	}
}

func (a *Adapter) Name() contract.RuntimeName { return contract.MLX }

func (a *Adapter) installRoot() string { return filepath.Join(a.cfg.RuntimeDir, "mlx") }

// preflight checks for a native arm64 process on macOS 14 or later, the
// oldest mlx wheel tag. Metal ships with macOS, so there is no driver to check.
func preflight(ctx context.Context) error {
	if runtime.GOOS != "darwin" || runtime.GOARCH != "arm64" {
		return fmt.Errorf("mlx: needs macOS on Apple silicon, not %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	if out, _ := exec.CommandContext(ctx, "sysctl", "-n", "sysctl.proc_translated").Output(); strings.TrimSpace(string(out)) == "1" {
		return fmt.Errorf("mlx: Tender runs under Rosetta; run the native arm64 build")
	}
	out, err := exec.CommandContext(ctx, "sw_vers", "-productVersion").Output()
	if err != nil {
		return fmt.Errorf("mlx: cannot read the macOS version: %v", err)
	}
	major, _, _ := strings.Cut(strings.TrimSpace(string(out)), ".")
	if n, _ := strconv.Atoi(major); n < 14 {
		return fmt.Errorf("mlx: needs macOS 14 or later, not %s", strings.TrimSpace(string(out)))
	}
	return nil
}

// Install installs mlx-lm into RuntimeDir/mlx/<version> and checks that MLX
// finds a Metal GPU. sources are not supported yet: mlx-lm is a set of Python
// wheels.
func (a *Adapter) Install(ctx context.Context, version string, sources []contract.RuntimeArchive) error {
	if err := preflight(ctx); err != nil {
		return err
	}
	if version != PinnedVersion {
		return fmt.Errorf("mlx: no pinned build of %q (this Tender pins %s)", version, PinnedVersion)
	}
	if len(sources) > 0 {
		return fmt.Errorf("mlx: installing from runtime_source is not supported; mlx-lm installs from PyPI")
	}
	dir := filepath.Join(a.installRoot(), version)
	if _, err := pyrt.ReadMarker(dir); err == nil {
		return nil
	}
	if err := pyrt.InstallVenv(ctx, a.cfg.HTTPClient, dir, "mlx-lm=="+version); err != nil {
		return fmt.Errorf("mlx install: %w", err)
	}
	if ok, err := pyrt.Python(ctx, dir, "import mlx.core as mx; print(mx.metal.is_available())"); err != nil || ok != "True" {
		return fmt.Errorf("mlx install: MLX finds no Metal GPU (%q, %v)", ok, err)
	}
	pkgs, err := pyrt.Python(ctx, dir, `import importlib.metadata as m; print("mlx-lm", m.version("mlx-lm"), "mlx", m.version("mlx"))`)
	if err != nil {
		return fmt.Errorf("mlx install: %w", err)
	}
	return pyrt.WriteMarker(dir, pyrt.Marker{Version: version, Accelerator: "metal", Packages: pkgs})
}

func (a *Adapter) Detect(ctx context.Context) (rt.Install, bool, error) {
	return pyrt.Detect(a.installRoot())
}

func (a *Adapter) ListModels(ctx context.Context) ([]rt.ModelFile, error) {
	return a.models.List()
}

// DeleteModel deletes the model's files from ModelDir (rt.DeleteModelFiles).
func (a *Adapter) DeleteModel(model string) (int64, bool, error) {
	return rt.DeleteModelFiles(a.models.Dir, model)
}

// DeletePartial deletes the model's partial downloads (rt.DeletePartialFiles).
func (a *Adapter) DeletePartial(model string) error {
	return rt.DeletePartialFiles(a.models.Dir, model)
}

func (a *Adapter) Download(ctx context.Context, m contract.PlacedModel, progress rt.Progress) error {
	return a.models.Download(ctx, m, progress)
}

// serverArgs is the mlx_lm server command line. --log-level CRITICAL is
// required: at INFO, a request with invalid JSON is logged with its body.
func serverArgs(model string, port int) []string {
	return []string{
		"-I", "-m", "mlx_lm", "server",
		"--model", model,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--log-level", "CRITICAL",
	}
}

// Load starts mlx_lm server for m and returns once it listens. It listens
// before the weights are loaded; requests that arrive meanwhile wait for them.
func (a *Adapter) Load(ctx context.Context, m contract.PlacedModel) error {
	modelDir, err := a.models.Ready(m.Model)
	if err != nil {
		return fmt.Errorf("mlx: %w", err)
	}
	dir, _, err := pyrt.InstallDir(a.installRoot(), m.RuntimeVersion)
	if err != nil {
		return fmt.Errorf("mlx: %w", err)
	}
	work, err := a.workDir(m.Model, modelDir)
	if err != nil {
		return err
	}
	env := pyrt.Env(
		"HF_HUB_OFFLINE=1",
		"HF_HOME="+filepath.Join(dir, "hf-empty"),
		"HF_HUB_DISABLE_TELEMETRY=1",
	)
	return a.servers.Load(ctx, m.Model, func(port int) (supervise.Spec, error) {
		return supervise.Spec{
			Path: filepath.Join(dir, "venv", "bin", "python"),
			Args: serverArgs(m.Model, port),
			Env:  env,
			Dir:  work,
		}, nil
	})
}

// workDir makes the server's working directory, in which the relative path
// model (such as mlx-community/Qwen3-0.6B-4bit) is a symlink to modelDir.
func (a *Adapter) workDir(model, modelDir string) (string, error) {
	base, err := a.servers.Files(model)
	if err != nil {
		return "", err
	}
	work := base + ".work"
	link := filepath.Join(work, filepath.FromSlash(model))
	if target, err := os.Readlink(link); err == nil && target == modelDir {
		return work, nil
	}
	if err := os.RemoveAll(work); err != nil {
		return "", err
	}
	if err := os.MkdirAll(filepath.Dir(link), 0o700); err != nil {
		return "", err
	}
	return work, os.Symlink(modelDir, link)
}

func (a *Adapter) Unload(ctx context.Context, model string) error {
	return a.servers.Unload(ctx, model)
}

// Detach stops supervising every server and leaves them running, for the
// next Tender to adopt.
func (a *Adapter) Detach() { a.servers.Detach() }

// LogFile is where the model's mlx_lm server writes its output.
func (a *Adapter) LogFile(model string) string { return a.servers.LogFile(model) }

// Health returns nil when GET /health answers 200. mlx_lm answers 503 once
// its generation thread has died, such as after a failed model load.
func (a *Adapter) Health(ctx context.Context, model string) error {
	return a.servers.Health(ctx, model)
}

// Endpoint returns the server's base URL. Requests must name the model as
// placed.
func (a *Adapter) Endpoint(model string) (string, bool) { return a.servers.Endpoint(model) }

// RewriteRequest removes the fields that make mlx_lm load other files than
// the placed model, LoRA adapters and a draft model, from a request body for
// a model this adapter serves. It fits proxy.Config.Rewrite.
func (a *Adapter) RewriteRequest(model string, body map[string]json.RawMessage) {
	if _, ok := a.Endpoint(model); ok {
		delete(body, "adapters")
		delete(body, "draft_model")
	}
}

// Slots is 1: mlx_lm's server generates for one request at a time
// (contract 1.19.0).
func (a *Adapter) Slots(ctx context.Context, m contract.PlacedModel) (int, bool) { return 1, true }
