// Package onnx serves face detection and embeddings (contract 1.27.0) on ONNX
// Runtime: one supervised faces.py process per placed model, each on its own
// 127.0.0.1 port, installed with a pinned uv into its own directory.
//
// faces.py is Tender's own code, embedded in the binary. It runs InsightFace
// buffalo_l's SCRFD detector (det_10g.onnx) and ArcFace embedder
// (w600k_r50.onnx) on the CPU, with the same pre- and post-processing as
// InsightFace, but with Pillow in place of OpenCV. A model's files are only
// read as ONNX graphs, so no code from a model repository runs.
package onnx

import (
	"bytes"
	"context"
	_ "embed"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strconv"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/pyrt"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// PinnedVersion is the ONNX Runtime release this Tender release installs,
// and pipArgs the packages faces.py needs with it.
const PinnedVersion = "1.32.0"

var pipArgs = []string{"onnxruntime==" + PinnedVersion, "numpy==2.6.0", "pillow==13.0.0"}

// The two files of a faces model that faces.py loads.
const (
	detectorFile = "det_10g.onnx"
	embedderFile = "w600k_r50.onnx"
)

//go:embed faces.py
var facesPy []byte

// Config says where the adapter keeps its files.
type Config struct {
	RuntimeDir string // installs go in RuntimeDir/onnx/<version>
	ModelDir   string // model directories, one per model
	StateDir   string // pid and log files of the servers
	HTTPClient *http.Client
	// Supervise tunes restarts. OnEvent there is replaced by the one below.
	Supervise supervise.Options
	// OnEvent, when set, receives each server process's lifecycle events.
	OnEvent func(model string, e supervise.Event)
}

// Adapter implements runtime.Adapter for ONNX Runtime.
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
		models: pyrt.Models{Dir: cfg.ModelDir, Client: cfg.HTTPClient, Check: checkModelDir},
		servers: &pyrt.Servers{
			Runtime: "onnx", StateDir: filepath.Join(cfg.StateDir, "onnx"),
			Supervise: cfg.Supervise, OnEvent: cfg.OnEvent,
		},
	}
}

// Supported reports whether this machine can run ONNX Runtime's CPU build:
// Linux on amd64 or arm64, or macOS on Apple silicon.
func Supported() bool {
	switch runtime.GOOS + "/" + runtime.GOARCH {
	case "linux/amd64", "linux/arm64", "darwin/arm64":
		return true
	}
	return false
}

func checkModelDir(dir string) error {
	for _, f := range []string{detectorFile, embedderFile} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			return fmt.Errorf("model directory %s has no %s", filepath.Base(dir), f)
		}
	}
	return nil
}

func (a *Adapter) Name() contract.RuntimeName { return contract.ONNX }

func (a *Adapter) installRoot() string { return filepath.Join(a.cfg.RuntimeDir, "onnx") }

// CheckModel refuses a placement this adapter can't serve, before anything
// downloads.
func (a *Adapter) CheckModel(m contract.PlacedModel) error {
	if m.RuntimeVersion != PinnedVersion {
		return fmt.Errorf("model %s needs onnx %q; this Tender pins %s", m.Model, m.RuntimeVersion, PinnedVersion)
	}
	return nil
}

// Install installs ONNX Runtime, NumPy and Pillow from PyPI into
// RuntimeDir/onnx/<version>.
func (a *Adapter) Install(ctx context.Context, version string, sources []contract.RuntimeArchive) error {
	if !Supported() {
		return fmt.Errorf("onnx: not supported on %s/%s", runtime.GOOS, runtime.GOARCH)
	}
	if version != PinnedVersion {
		return fmt.Errorf("onnx: no pinned build of %q (this Tender pins %s)", version, PinnedVersion)
	}
	if len(sources) > 0 {
		return fmt.Errorf("onnx: installing from runtime_sources is not supported; ONNX Runtime installs from PyPI")
	}
	dir := filepath.Join(a.installRoot(), version)
	if _, err := pyrt.ReadMarker(dir); err == nil {
		return nil
	}
	if err := pyrt.InstallVenv(ctx, a.cfg.HTTPClient, dir, pipArgs...); err != nil {
		return fmt.Errorf("onnx install: %w", err)
	}
	pkgs, err := pyrt.Python(ctx, dir, `import importlib.metadata as m; print(" ".join(p + " " + m.version(p) for p in ("onnxruntime", "numpy", "pillow")))`)
	if err != nil {
		return fmt.Errorf("onnx install: %w", err)
	}
	return pyrt.WriteMarker(dir, pyrt.Marker{Version: version, Accelerator: "cpu", Packages: pkgs})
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

// Load writes faces.py into the install and starts it for m. It returns once
// the server listens, which it does only after both models have loaded and
// run once.
func (a *Adapter) Load(ctx context.Context, m contract.PlacedModel) error {
	modelDir, err := a.models.Ready(m.Model)
	if err != nil {
		return fmt.Errorf("onnx: %w", err)
	}
	dir, _, err := pyrt.InstallDir(a.installRoot(), m.RuntimeVersion)
	if err != nil {
		return fmt.Errorf("onnx: %w", err)
	}
	script := filepath.Join(dir, "faces.py")
	if err := writeIfChanged(script, facesPy); err != nil {
		return fmt.Errorf("onnx: %w", err)
	}
	return a.servers.Load(ctx, m.Model, func(port int) (supervise.Spec, error) {
		return supervise.Spec{
			Path: filepath.Join(dir, "venv", "bin", "python"),
			Args: []string{"-I", script, "--model-dir", modelDir, "--port", strconv.Itoa(port)},
			Env:  pyrt.Env(),
			Dir:  dir,
		}, nil
	})
}

// writeIfChanged replaces path with b through a rename, so a server starting
// at the same time never reads half a file, and leaves it alone when it
// already holds b.
func writeIfChanged(path string, b []byte) error {
	if old, err := os.ReadFile(path); err == nil && bytes.Equal(old, b) {
		return nil
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func (a *Adapter) Unload(ctx context.Context, model string) error {
	return a.servers.Unload(ctx, model)
}

// Detach stops supervising every server and leaves them running, for the
// next Tender to adopt.
func (a *Adapter) Detach() { a.servers.Detach() }

// LogFile is where the model's server writes its output.
func (a *Adapter) LogFile(model string) string { return a.servers.LogFile(model) }

func (a *Adapter) Health(ctx context.Context, model string) error {
	return a.servers.Health(ctx, model)
}

func (a *Adapter) Endpoint(model string) (string, bool) { return a.servers.Endpoint(model) }

// Slots is 1: faces.py runs one image at a time on every CPU core
// (contract 1.19.0).
func (a *Adapter) Slots(ctx context.Context, m contract.PlacedModel) (int, bool) { return 1, true }
