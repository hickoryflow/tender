// Package flare drives NVIDIA Hyperflare (contract 1.14.0): one supervised
// `flare run` process per placed model, serving a prepared core on its own
// 127.0.0.1 port. Flare runs only on the Blackwell GPUs its cores target, and
// verifies each core's signature against a publisher key an admin accepted in
// Roundhouse. Tender unpacks the pinned release archive itself, so flare never
// updates itself: only installs made by flare's install.sh do.
package flare

import (
	"archive/tar"
	"compress/gzip"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/download"
	"github.com/hickoryflow/tender/internal/nvidia"
	rt "github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/pyrt"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// PinnedVersion is the Hyperflare release this Tender release installs.
const PinnedVersion = "0.8.0"

// pins are the release archives, by GOARCH, with their SHA-256 from the
// release's SHA256SUMS. The amd64 build has no RoCE, so it can't pool.
var pins = map[string]map[string]archive{
	"0.8.0": {
		"arm64": {"flare-linux-arm64.tgz", "9d862689009e7e6e60942f734ea4f3d4123cadeedc5d33c2795777a3c617d50e"},
		"amd64": {"flare-linux-amd64.tgz", "58faeb0de9ca79742f5b4bddaa3dbe79d0823846c19bebf9bda9de080a8c573f"},
	},
}

type archive struct{ name, sha256 string }

const releaseURL = "https://github.com/NVIDIA/hyperflare-inference/releases/download/v"

// Capabilities are the GPUs flare 0.8.0 runs on: SM103 (GB300), SM120 (RTX
// PRO 6000 and RTX 50) and SM121 (GB10). Other Blackwell GPUs don't run it.
var Capabilities = []string{"10.3", "12.0", "12.1"}

// Config says where the adapter keeps its files.
type Config struct {
	RuntimeDir string // installs go in RuntimeDir/flare/<version>
	ModelDir   string // cores, one directory per model
	StateDir   string // pid and log files, flare's own config, trust and caches
	HTTPClient *http.Client
	// ComputeCapability reports the GPU's; default nvidia.ComputeCapability.
	ComputeCapability func() string
	Supervise         supervise.Options
	OnEvent           func(model string, e supervise.Event)
}

// Adapter implements runtime.Adapter for flare.
type Adapter struct {
	cfg     Config
	models  pyrt.Models
	servers *pyrt.Servers

	mu    sync.Mutex
	pools map[string]*poolRank // pool ranks by model (pool.go)
}

var _ rt.Adapter = (*Adapter)(nil)

func New(cfg Config) *Adapter {
	if cfg.HTTPClient == nil {
		cfg.HTTPClient = http.DefaultClient
	}
	if cfg.ComputeCapability == nil {
		cfg.ComputeCapability = nvidia.ComputeCapability
	}
	return &Adapter{
		cfg:    cfg,
		models: pyrt.Models{Dir: cfg.ModelDir, Client: cfg.HTTPClient, Check: checkCore},
		servers: &pyrt.Servers{
			Runtime: "flare", StateDir: filepath.Join(cfg.StateDir, "flare"),
			Supervise: cfg.Supervise, OnEvent: cfg.OnEvent,
		},
		pools: map[string]*poolRank{},
	}
}

func (a *Adapter) Name() contract.RuntimeName { return contract.Flare }

func (a *Adapter) installRoot() string { return filepath.Join(a.cfg.RuntimeDir, "flare") }

// checkCore checks that a directory holds a prepared core: a primary
// .safetensors file and the publisher profile flare verifies it with.
func checkCore(dir string) error {
	if _, err := os.Stat(filepath.Join(dir, "publisher.json")); err != nil {
		return fmt.Errorf("core directory %s has no publisher.json", filepath.Base(dir))
	}
	if w, _ := filepath.Glob(filepath.Join(dir, "*.safetensors")); len(w) == 0 {
		return fmt.Errorf("core directory %s has no primary .safetensors file", filepath.Base(dir))
	}
	return nil
}

var (
	publisherName = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$`)
	fingerprint   = regexp.MustCompile(`^[0-9a-f]{64}$`)
	coreFile      = regexp.MustCompile(`^[A-Za-z0-9._-]+\.safetensors$`)
	deploymentID  = regexp.MustCompile(`^[A-Za-z0-9._-]{1,128}$`)
)

// CheckModel refuses a placement flare can't run here, so the placement loop
// rejects it before anything changes: no flare settings, values that would
// reach flare's command line unchecked, a GPU flare doesn't support, or a
// pool flare can't form, such as one without RDMA devices.
func (a *Adapter) CheckModel(m contract.PlacedModel) error {
	f := m.Flare
	switch {
	case f == nil:
		return fmt.Errorf("model %s runs on flare but has no flare settings", m.Model)
	case !publisherName.MatchString(f.Publisher), !fingerprint.MatchString(f.KeyFingerprint),
		!coreFile.MatchString(f.CoreFile), !deploymentID.MatchString(f.Deployment):
		return fmt.Errorf("model %s has malformed flare settings", m.Model)
	}
	if runtime.GOOS != "linux" {
		return fmt.Errorf("model %s needs flare, which runs on Linux only", m.Model)
	}
	if cc := a.cfg.ComputeCapability(); !slices.Contains(Capabilities, cc) {
		if cc == "" {
			cc = "none"
		}
		return fmt.Errorf("model %s needs flare, which runs on GPUs of compute capability %s; this node's is %s", m.Model, strings.Join(Capabilities, ", "), cc)
	}
	if p := m.Pool; p != nil {
		switch {
		case runtime.GOARCH != "arm64":
			return fmt.Errorf("model %s: flare pools need the arm64 build, which has RoCE", m.Model)
		case p.Split != "tensor" || len(p.TensorSplit) > 0:
			return fmt.Errorf("model %s: flare pools split tensors evenly, so split must be tensor without tensor_split", m.Model)
		case len(p.RDMADevices) == 0:
			return fmt.Errorf("model %s: flare pools need the direct link's RDMA devices (pool.rdma_devices); flare has no sockets transport", m.Model)
		}
	}
	return nil
}

// Install unpacks the pinned flare binary into RuntimeDir/flare/<version>.
// With sources, the archive comes from Roundhouse's cache, but only when its
// hash is the pin for this machine, so Roundhouse can't choose what runs.
func (a *Adapter) Install(ctx context.Context, version string, sources []contract.RuntimeArchive) error {
	if runtime.GOOS != "linux" {
		return fmt.Errorf("flare: needs Linux, not %s", runtime.GOOS)
	}
	ar, ok := pins[version][runtime.GOARCH]
	if !ok {
		return fmt.Errorf("flare: no pinned build of %q for linux/%s (this Tender pins %s)", version, runtime.GOARCH, PinnedVersion)
	}
	url := releaseURL + version + "/" + ar.name
	switch {
	case len(sources) > 1:
		return fmt.Errorf("flare: the placement offers %d runtime archives; this Tender pins one", len(sources))
	case len(sources) == 1 && !strings.EqualFold(sources[0].SHA256, ar.sha256):
		return fmt.Errorf("flare: runtime archive %s is not the one this Tender pins", sources[0].SHA256)
	case len(sources) == 1:
		url = sources[0].Source
	}
	dir := filepath.Join(a.installRoot(), version)
	if m, err := pyrt.ReadMarker(dir); err == nil && m.Version == version {
		return nil
	}
	if nvidia.SMI() == "" {
		return fmt.Errorf("flare: no NVIDIA driver found (nvidia-smi is missing); install the NVIDIA driver first")
	}
	path := filepath.Join(a.installRoot(), ".downloads", ar.name)
	if err := download.Fetch(ctx, a.cfg.HTTPClient, url, path, ar.sha256, nil); err != nil {
		return fmt.Errorf("flare install: %w", err)
	}
	tmp := filepath.Join(a.installRoot(), ".tmp-"+version)
	if err := os.RemoveAll(tmp); err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	if err := extractBinary(path, filepath.Join(tmp, "flare")); err != nil {
		return fmt.Errorf("flare install: unpack %s: %w", ar.name, err)
	}
	out, err := exec.CommandContext(ctx, filepath.Join(tmp, "flare"), "--version").CombinedOutput()
	if err != nil || strings.TrimSpace(string(out)) != "flare "+version {
		return fmt.Errorf("flare install: flare --version did not report %s: %v: %s", version, err, out)
	}
	if err := pyrt.WriteMarker(tmp, pyrt.Marker{Version: version, Accelerator: "cuda", Packages: "flare " + version}); err != nil {
		return err
	}
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	if err := os.Rename(tmp, dir); err != nil {
		return err
	}
	os.Remove(path)
	return nil
}

// extractBinary writes the archive's flare/flare to dest and nothing else.
func extractBinary(path, dest string) error {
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
			return errors.New("no flare/flare in the archive")
		} else if err != nil {
			return err
		}
		if strings.TrimPrefix(h.Name, "./") != "flare/flare" || h.Typeflag != tar.TypeReg {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
			return err
		}
		out, err := os.OpenFile(dest, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o755)
		if err != nil {
			return err
		}
		_, err = io.Copy(out, tr)
		if cerr := out.Close(); err == nil {
			err = cerr
		}
		return err
	}
}

func (a *Adapter) Detect(ctx context.Context) (rt.Install, bool, error) {
	return pyrt.Detect(a.installRoot())
}

func (a *Adapter) ListModels(ctx context.Context) ([]rt.ModelFile, error) {
	return a.models.List()
}

// DeleteModel deletes the core's files from ModelDir (rt.DeleteModelFiles).
func (a *Adapter) DeleteModel(model string) (int64, bool, error) {
	return rt.DeleteModelFiles(a.models.Dir, model)
}

// DeletePartial deletes the model's partial downloads (rt.DeletePartialFiles).
func (a *Adapter) DeletePartial(model string) error {
	return rt.DeletePartialFiles(a.models.Dir, model)
}

// Download fetches and unpacks the core's tar, verified against its SHA-256.
func (a *Adapter) Download(ctx context.Context, m contract.PlacedModel, progress rt.Progress) error {
	return a.models.Download(ctx, m, progress)
}

// home is flare's own home: its config, trust store and caches stay out of
// the service user's, and no install.json exists, so it never updates itself.
func (a *Adapter) home() string { return filepath.Join(a.cfg.StateDir, "flare", "home") }

// serverArgs is the `flare run` command line for one rank. Every rank keeps
// Engram and PLE tables on disk with a 1 GiB cache, as Roundhouse counts them,
// and stays offline: Tender has already downloaded the core.
// The head (or a single node) serves the API on 127.0.0.1 and doesn't
// advertise it; a pool rank starts prestaged, so the head never streams the
// core to its peers.
func serverArgs(core, config, home, model string, port int, m contract.PlacedModel) []string {
	f := m.Flare
	args := []string{
		"run", core,
		"--config", config,
		"--trust-store", filepath.Join(home, "trust.toml"),
		"--core-cache", filepath.Join(home, "cores"),
		"--dangerously-accept-publisher", f.Publisher,
		"--dangerously-approve-key", f.KeyFingerprint,
		"--deployment", f.Deployment,
		"--embedding-table-storage", "disk",
		"--embedding-table-cache-size", "1G",
		"--offline",
	}
	if m.MemoryMB > 0 {
		args = append(args, "--memory-limit", strconv.FormatInt(m.MemoryMB, 10)+"M")
	}
	p := m.Pool
	if p == nil || p.Role == contract.PoolHead {
		args = append(args, "--host", "127.0.0.1", "--port", strconv.Itoa(port), "--served-model-name", model, "--no-advertise")
	}
	if p != nil {
		args = append(args,
			"--rank", strconv.Itoa(p.Rank),
			"--rendezvous", headAddress(p)+":"+strconv.Itoa(p.Port),
			"--tensor-parallel", strconv.Itoa(p.Ranks),
			"--prestaged",
		)
	}
	return args
}

// configFile is flare's config.toml for one model: updates off, and for a
// pool the RDMA devices its collectives may use.
func configFile(p *contract.Pool) string {
	var b strings.Builder
	b.WriteString("[updates]\nauto = false\n")
	if p != nil && len(p.RDMADevices) > 0 {
		quoted := make([]string, len(p.RDMADevices))
		for i, d := range p.RDMADevices {
			quoted[i] = strconv.Quote(d)
		}
		b.WriteString("\n[roce]\ndevices = [" + strings.Join(quoted, ", ") + "]\n")
	}
	return b.String()
}

// Load starts `flare run` for m and returns once it listens, which flare
// does after loading the core. A pool rank returns once it has joined the
// other ranks, waiting for them as long as ctx allows.
func (a *Adapter) Load(ctx context.Context, m contract.PlacedModel) error {
	if err := a.CheckModel(m); err != nil {
		return fmt.Errorf("flare: %w", err)
	}
	dir, err := a.models.Ready(m.Model)
	if err != nil {
		return fmt.Errorf("flare: %w", err)
	}
	core := filepath.Join(dir, m.Flare.CoreFile)
	if _, err := os.Stat(core); err != nil {
		return fmt.Errorf("flare: core %s has no %s", m.Model, m.Flare.CoreFile)
	}
	inst, _, err := pyrt.InstallDir(a.installRoot(), m.RuntimeVersion)
	if err != nil {
		return fmt.Errorf("flare: %w", err)
	}
	base, err := a.servers.Files(m.Model)
	if err != nil {
		return err
	}
	home := a.home()
	if err := os.MkdirAll(home, 0o700); err != nil {
		return err
	}
	config := base + ".toml"
	if err := os.WriteFile(config, []byte(configFile(m.Pool)), 0o600); err != nil {
		return err
	}
	env := nvidia.Env(pyrt.Env("HOME="+home, "XDG_CONFIG_HOME="+filepath.Join(home, ".config"), "XDG_CACHE_HOME="+filepath.Join(home, ".cache"), "HF_HUB_OFFLINE=1"))
	build := func(port int) (supervise.Spec, error) {
		return supervise.Spec{
			Path: filepath.Join(inst, "flare"),
			Args: serverArgs(core, config, home, m.Model, port, m),
			Env:  env,
			Dir:  home,
		}, nil
	}
	p := m.Pool
	a.mu.Lock()
	r := a.pools[m.Model]
	if r != nil && (p == nil || !reflect.DeepEqual(*r.p, *p)) {
		r.stop()
		delete(a.pools, m.Model)
		r = nil
	}
	a.mu.Unlock()
	if p == nil {
		return a.servers.Load(ctx, m.Model, build)
	}
	if r == nil {
		wctx, stop := context.WithCancel(context.Background())
		r = &poolRank{p: p, stop: stop}
		a.mu.Lock()
		a.pools[m.Model] = r
		a.mu.Unlock()
		go r.watch(wctx)
	}
	err = a.servers.LoadPool(ctx, m.Model, build, pyrt.Rank{
		Ready:  func() bool { return peersUp(p) },
		Lost:   r.Lost,
		Joined: func() bool { return joined(p, rt.Sockets()) },
	})
	if err != nil && ctx.Err() != nil {
		return fmt.Errorf("flare: %s: the pool's other ranks did not join on port %d: %w", m.Model, p.Port, err)
	}
	return err
}

// Waiting reports whether a pool rank is waiting for the other ranks to join.
func (a *Adapter) Waiting(model string) bool {
	a.mu.Lock()
	r := a.pools[model]
	a.mu.Unlock()
	return r != nil && !joined(r.p, rt.Sockets())
}

// Unload stops the model's flare, which drains its GPU work on SIGTERM.
func (a *Adapter) Unload(ctx context.Context, model string) error {
	if err := a.servers.Unload(ctx, model); err != nil {
		return err
	}
	a.mu.Lock()
	if r := a.pools[model]; r != nil {
		r.stop()
		delete(a.pools, model)
	}
	a.mu.Unlock()
	return nil
}

// Detach stops supervising every server and leaves them running, for the
// next Tender to adopt.
func (a *Adapter) Detach() { a.servers.Detach() }

// LogFile is where the model's flare writes its output.
func (a *Adapter) LogFile(model string) string { return a.servers.LogFile(model) }

// Health returns nil when GET /health answers 200, which flare does once it
// is loaded and awake. A pool worker serves no API, so it is healthy while it
// runs and holds its place in the pool.
func (a *Adapter) Health(ctx context.Context, model string) error {
	a.mu.Lock()
	r := a.pools[model]
	a.mu.Unlock()
	if r != nil && r.p.Role == contract.PoolWorker {
		if _, ok := a.servers.Endpoint(model); !ok || !joined(r.p, rt.Sockets()) {
			return fmt.Errorf("flare: %s pool worker is not running in its pool", model)
		}
		return nil
	}
	return a.servers.Health(ctx, model)
}

// Endpoint returns the server's base URL. Requests name the model as placed,
// which is flare's --served-model-name.
func (a *Adapter) Endpoint(model string) (string, bool) { return a.servers.Endpoint(model) }
