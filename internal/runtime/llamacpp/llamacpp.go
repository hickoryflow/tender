// Package llamacpp drives llama.cpp's llama-server: one supervised process per
// placed model, each on its own 127.0.0.1 port. docs/architecture/spikes/llamacpp.md has the
// findings behind the flags used here.
package llamacpp

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/download"
	"github.com/hickoryflow/tender/internal/nvidia"
	rt "github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// Config says where the adapter keeps its files.
type Config struct {
	RuntimeDir string // installs go in RuntimeDir/llamacpp/<version>
	ModelDir   string // GGUF files, or directories of split GGUF files, one per model
	StateDir   string // pid and log files of the server processes
	HTTPClient *http.Client
	// Accelerator forces "cpu", "cuda" or "metal"; empty picks one for the machine.
	Accelerator string
	// Supervise tunes restarts. OnEvent there is replaced by the one below.
	Supervise supervise.Options
	// OnEvent, when set, receives each server process's lifecycle events.
	OnEvent func(model string, e supervise.Event)
}

// Adapter implements runtime.Adapter for llama.cpp.
type Adapter struct {
	cfg     Config
	mu      sync.Mutex
	procs   map[string]*server
	waiting map[string]bool     // pooled heads waiting for their workers
	devices map[string][]string // local GPUs per llama-server binary
}

type server struct {
	proc      *supervise.Process
	port      int
	args      []string
	embedding bool
	listen    string // a pool worker's link address and port; "" for llama-server
	stopWatch func() // ends a pool head's watch (pool.go), if any
}

var _ rt.Adapter = (*Adapter)(nil)

func New(cfg Config) *Adapter {
	if cfg.HTTPClient == nil {
		cfg.HTTPClient = http.DefaultClient
	}
	return &Adapter{cfg: cfg, procs: map[string]*server{}, waiting: map[string]bool{}, devices: map[string][]string{}}
}

func (a *Adapter) Name() contract.RuntimeName { return contract.LlamaCpp }

// DeleteModel deletes the model's files from ModelDir (rt.DeleteModelFiles).
func (a *Adapter) DeleteModel(model string) (int64, bool, error) {
	return rt.DeleteModelFiles(a.cfg.ModelDir, model)
}

// DeletePartial deletes the model's partial downloads (rt.DeletePartialFiles).
func (a *Adapter) DeletePartial(model string) error {
	return rt.DeletePartialFiles(a.cfg.ModelDir, model)
}

// modelFile maps a model name, which may contain slashes, to its file.
func (a *Adapter) modelFile(model string) (string, error) {
	name := strings.ReplaceAll(model, "/", "--")
	if model == "" || !filepath.IsLocal(name) || strings.ContainsAny(name, `\`) {
		return "", fmt.Errorf("llamacpp: bad model name %q", model)
	}
	return filepath.Join(a.cfg.ModelDir, name+".gguf"), nil
}

// splitDir is the directory a split model unpacks into: the model's file
// path without .gguf. Its .sha256 file next to it marks it complete.
func splitDir(path string) string { return strings.TrimSuffix(path, ".gguf") }

// ListModels lists the verified GGUF files in ModelDir and the complete split
// models. The checksum comes from the .sha256 file Download writes next to
// each model: the file's for a single GGUF, the tar's for a split one.
func (a *Adapter) ListModels(ctx context.Context) ([]rt.ModelFile, error) {
	paths, err := filepath.Glob(filepath.Join(a.cfg.ModelDir, "*.gguf"))
	if err != nil {
		return nil, err
	}
	var out []rt.ModelFile
	for _, p := range paths {
		fi, err := os.Stat(p)
		if err != nil || !fi.Mode().IsRegular() {
			continue
		}
		sum, _ := os.ReadFile(p + ".sha256")
		out = append(out, rt.ModelFile{
			Model:  strings.ReplaceAll(strings.TrimSuffix(filepath.Base(p), ".gguf"), "--", "/"),
			Path:   p,
			SHA256: strings.TrimSpace(string(sum)),
			Bytes:  fi.Size(),
		})
	}
	// Split models. vLLM and MLX keep their model directories here too, with
	// the same .sha256 marker, but those hold no -00001- GGUF file.
	sums, err := filepath.Glob(filepath.Join(a.cfg.ModelDir, "*.sha256"))
	if err != nil {
		return nil, err
	}
	for _, p := range sums {
		dir := strings.TrimSuffix(p, ".sha256")
		if _, ok := firstSplit(dir); !ok {
			continue
		}
		var size int64
		files, _ := filepath.Glob(filepath.Join(dir, "*.gguf"))
		for _, f := range files {
			if fi, err := os.Stat(f); err == nil {
				size += fi.Size()
			}
		}
		sum, _ := os.ReadFile(p)
		out = append(out, rt.ModelFile{
			Model:  strings.ReplaceAll(filepath.Base(dir), "--", "/"),
			Path:   dir,
			SHA256: strings.TrimSpace(string(sum)),
			Bytes:  size,
		})
	}
	return out, nil
}

// Download fetches a single GGUF file, or with source_format tar fetches the
// tar of a split GGUF and unpacks it in place. Either replaces the model's
// other shape, so a model is on disk in one shape at a time.
func (a *Adapter) Download(ctx context.Context, m contract.PlacedModel, progress rt.Progress) error {
	path, err := a.modelFile(m.Model)
	if err != nil {
		return err
	}
	sum := strings.ToLower(m.SHA256)
	dir := splitDir(path)
	switch m.SourceFormat {
	case "":
		// Fetch renames the checked file into place, so another version
		// stays until then (contract 1.23.0's prefetch relies on it).
		if err := download.Fetch(ctx, a.cfg.HTTPClient, m.Source, path, m.SHA256, progress); err != nil {
			return err
		}
		if _, ok := firstSplit(dir); ok {
			os.Remove(dir + ".sha256")
			if err := os.RemoveAll(dir); err != nil {
				return err
			}
		}
		return os.WriteFile(path+".sha256", []byte(sum+"\n"), 0o644)
	case "tar":
	default:
		return fmt.Errorf("llamacpp: %s has source_format %q, which this Tender does not know", m.Model, m.SourceFormat)
	}

	if b, err := os.ReadFile(dir + ".sha256"); err == nil && strings.TrimSpace(string(b)) == sum {
		if _, ok := firstSplit(dir); ok {
			return nil
		}
	}
	// The splits unpack into a temporary directory, and another version is
	// replaced only once they are complete. An unpack that stopped part way
	// leaves that directory and a cut tar, which Fetch downloads again.
	archive := filepath.Join(a.cfg.ModelDir, ".downloads", filepath.Base(dir)+".gguf.tar")
	if err := download.Fetch(ctx, a.cfg.HTTPClient, m.Source, archive, m.SHA256, progress); err != nil {
		return err
	}
	tmp := filepath.Join(a.cfg.ModelDir, ".tmp-"+filepath.Base(dir))
	if err := os.RemoveAll(tmp); err != nil {
		return err
	}
	if err := unpackSplits(archive, tmp); err != nil {
		return fmt.Errorf("llamacpp: unpacking %s: %w", m.Model, err)
	}
	for _, p := range []string{dir + ".sha256", path, path + ".sha256"} {
		if err := os.Remove(p); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	if err := os.Rename(tmp, dir); err != nil {
		return err
	}
	os.Remove(archive)
	return os.WriteFile(dir+".sha256", []byte(sum+"\n"), 0o644)
}

// modelPath is the GGUF file llama-server loads for m: the model's file, or
// a split model's -00001- file. It fails when the model is not downloaded.
func (a *Adapter) modelPath(m contract.PlacedModel) (string, error) {
	path, err := a.modelFile(m.Model)
	if err != nil {
		return "", err
	}
	if m.SourceFormat == "tar" {
		dir := splitDir(path)
		if first, ok := firstSplit(dir); ok && fileExists(dir+".sha256") {
			return first, nil
		}
	} else if fileExists(path) {
		return path, nil
	}
	return "", fmt.Errorf("llamacpp: model %s is not downloaded", m.Model)
}

// serverArgs is the llama-server command line for one model. It keeps prompts
// off disk and out of logs:
//   - --log-verbosity 2 logs warnings and errors only, so no per-request lines;
//   - --cache-ram 0 turns off the prompt cache that holds idle slots' prompts;
//   - --no-slots turns off /slots, which shows prompts of running requests;
//   - --slot-save-path, --lookup-cache-dynamic, --log-file and
//     --log-prompts-dir are never passed, so nothing is written to disk;
//   - --offline stops llama-server from reaching the network;
//   - an embedding model gets --embeddings, which serves /v1/embeddings, and
//     2048-token batches, since it must take each input in one physical batch.
//     Chat models get neither: --embeddings restricts the server to
//     embeddings (it computes embedding outputs and allows one output token
//     per sequence per batch, which speculative decoding needs more of). Chat models keep the 512 default, because a
//     2048 batch quadruples the compute buffer (315 to 1261 MiB measured on a
//     0.5B model), which a placement's memory_mb does not allow for.
func serverArgs(modelPath, model string, port, ctxSize int, embedding bool) []string {
	args := []string{
		"--model", modelPath,
		"--alias", model,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--offline",
		"--no-ui",
		"--no-slots",
		"--cache-ram", "0",
		"--log-verbosity", "2",
		"--log-colors", "off",
	}
	if ctxSize > 0 {
		args = append(args, "--ctx-size", strconv.Itoa(ctxSize))
	}
	if embedding {
		args = append(args, "--embeddings", "--batch-size", "2048", "--ubatch-size", "2048")
	}
	return args
}

// serverEnv is Tender's environment without LLAMA_* and HF_* variables, since
// llama-server reads every option from LLAMA_ARG_* variables too, such as
// LLAMA_ARG_LOG_FILE and LLAMA_ARG_SLOT_SAVE_PATH.
func serverEnv() []string {
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "LLAMA_") && !strings.HasPrefix(kv, "HF_") {
			env = append(env, kv)
		}
	}
	return env
}

// spec builds the process spec for model on the given runtime version, or on
// the newest installed one when version is empty.
func (a *Adapter) spec(model, version string, args []string) (supervise.Spec, error) {
	inst, ok, err := a.Detect(context.Background())
	if version != "" {
		inst.Dir = filepath.Join(a.installRoot(), version)
		_, err = readMarker(inst.Dir)
		ok = err == nil
		err = nil
	}
	if err != nil {
		return supervise.Spec{}, err
	}
	if !ok {
		return supervise.Spec{}, fmt.Errorf("llamacpp: runtime %q is not installed", version)
	}
	dir := filepath.Join(a.cfg.StateDir, "llamacpp")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return supervise.Spec{}, err
	}
	base := filepath.Join(dir, strings.ReplaceAll(model, "/", "--"))
	return supervise.Spec{
		Path:    filepath.Join(inst.Dir, "llama-server"),
		Args:    args,
		Env:     nvidia.Env(serverEnv()),
		Dir:     inst.Dir,
		LogFile: base + ".log",
		PIDFile: base + ".pid",
	}, nil
}

// Load starts llama-server for m, or adopts the one a previous Tender left
// running, and returns once it accepts connections. The model may still be
// loading then; Health reports when it is ready.
//
// A pool worker runs ggml-rpc-server instead (see pool.go). A pool head first
// waits until its workers answer, for as long as ctx allows, and adds them as
// devices.
func (a *Adapter) Load(ctx context.Context, m contract.PlacedModel) error {
	if m.Pool != nil && m.Pool.Role == contract.PoolWorker {
		return a.loadWorker(ctx, m)
	}
	path, err := a.modelPath(m)
	if err != nil {
		return err
	}
	embedding := isEmbeddingModel(path)
	args := func(port int) []string { return serverArgs(path, m.Model, port, m.Context, embedding) }
	if m.Pool != nil {
		spec, err := a.spec(m.Model, m.RuntimeVersion, nil)
		if err != nil {
			return err
		}
		local, err := a.localDevices(ctx, spec)
		if err != nil {
			return err
		}
		args = func(port int) []string {
			return append(serverArgs(path, m.Model, port, m.Context, embedding), headArgs(m.Pool, local)...)
		}
	}

	a.mu.Lock()
	s := a.procs[m.Model]
	a.mu.Unlock()
	if s != nil {
		st := s.proc.State()
		if (st == supervise.Running || st == supervise.Restarting) && slices.Equal(s.args, args(s.port)) {
			return waitListening(ctx, s)
		}
		if err := a.Unload(ctx, m.Model); err != nil {
			return err
		}
	}

	// Reuse the port in the pid file so a process left running by the
	// previous Tender has the same arguments and is adopted.
	port := 0
	if s, err := a.spec(m.Model, m.RuntimeVersion, nil); err == nil {
		if _, args, err := supervise.ReadPIDFile(s.PIDFile); err == nil {
			if i := slices.Index(args, "--port"); i >= 0 && i+1 < len(args) {
				port, _ = strconv.Atoi(args[i+1])
			}
		}
	}
	if port == 0 {
		if port, err = freePort(); err != nil {
			return err
		}
	}
	spec, err := a.spec(m.Model, m.RuntimeVersion, args(port))
	if err != nil {
		return err
	}
	var ready func() bool
	var lost func(time.Time) bool
	stopWatch := func() {}
	if p := m.Pool; p != nil {
		if err := a.waitPeers(ctx, m.Model, p); err != nil {
			return err
		}
		ready = func() bool { return a.peersReady(m.Model, p) }
		log := &rt.PoolLog{}
		wctx, stop := context.WithCancel(context.Background())
		go watchHead(wctx, p, log)
		lost, stopWatch = log.Lost, stop
	}
	proc, err := a.start(spec, m.Model, ready, lost)
	if err != nil {
		stopWatch()
		return err
	}
	s = &server{proc: proc, port: port, args: spec.Args, embedding: embedding, stopWatch: stopWatch}
	a.mu.Lock()
	a.procs[m.Model] = s
	a.mu.Unlock()
	if err := waitListening(ctx, s); err != nil {
		a.Unload(context.Background(), m.Model)
		return fmt.Errorf("llamacpp: %s: %w (log: %s)", m.Model, err, spec.LogFile)
	}
	return nil
}

// start supervises spec for model. ready, when set, holds back restarts
// until it returns true, and lost keeps a crash after a peer left from
// counting (supervise.Options.Ready and Lost).
func (a *Adapter) start(spec supervise.Spec, model string, ready func() bool, lost func(time.Time) bool) (*supervise.Process, error) {
	opts := a.cfg.Supervise
	opts.Ready, opts.Lost = ready, lost
	opts.OnEvent = func(e supervise.Event) {
		if a.cfg.OnEvent != nil {
			a.cfg.OnEvent(model, e)
		}
	}
	return supervise.Start(spec, opts)
}

func waitListening(ctx context.Context, s *server) error {
	addr := net.JoinHostPort("127.0.0.1", strconv.Itoa(s.port))
	for {
		if s.proc.State() == supervise.Running {
			if c, err := net.DialTimeout("tcp", addr, time.Second); err == nil {
				c.Close()
				return nil
			}
		}
		select {
		case <-s.proc.Done():
			return fmt.Errorf("llama-server %s", s.proc.State())
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(50 * time.Millisecond):
		}
	}
}

// Unload stops the model's llama-server, including one a previous Tender left
// running that this one has not adopted yet.
func (a *Adapter) Unload(ctx context.Context, model string) error {
	a.mu.Lock()
	s := a.procs[model]
	delete(a.procs, model)
	a.mu.Unlock()
	if s != nil {
		s.proc.Stop()
		if s.stopWatch != nil {
			s.stopWatch()
		}
		return nil
	}
	spec, err := a.spec(model, "", nil)
	if err != nil {
		return nil // not installed, so nothing can be running
	}
	path, args, err := supervise.ReadPIDFile(spec.PIDFile)
	if err != nil {
		return nil
	}
	spec.Path, spec.Args = path, args
	proc, err := supervise.Start(spec, a.cfg.Supervise)
	if err != nil {
		return err
	}
	proc.Stop()
	return nil
}

// Detach stops supervising every server and leaves them running, for the next
// Tender to adopt. Tender calls it when it exits for an update or restart.
func (a *Adapter) Detach() {
	a.mu.Lock()
	defer a.mu.Unlock()
	for model, s := range a.procs {
		s.proc.Detach()
		if s.stopWatch != nil {
			s.stopWatch()
		}
		delete(a.procs, model)
	}
}

// Health returns nil once llama-server reports the model loaded. It answers
// 503 while the model is still loading. A pool worker is healthy while its
// ggml-rpc-server runs and listens; nothing connects to check, since that
// would take the head's place.
func (a *Adapter) Health(ctx context.Context, model string) error {
	a.mu.Lock()
	s := a.procs[model]
	a.mu.Unlock()
	if s != nil && s.listen != "" {
		if s.proc.State() != supervise.Running || !listening(s.listen) {
			return fmt.Errorf("llamacpp: %s pool worker is not listening on %s", model, s.listen)
		}
		return nil
	}
	base, ok := a.Endpoint(model)
	if !ok {
		return fmt.Errorf("llamacpp: %s is not loaded", model)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/health", nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("llamacpp: %s health: %w", model, err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("llamacpp: %s health: %s", model, resp.Status)
	}
	return nil
}

// LogFile is where llama-server for model writes its output.
func (a *Adapter) LogFile(model string) string {
	return filepath.Join(a.cfg.StateDir, "llamacpp", strings.ReplaceAll(model, "/", "--")+".log")
}

// Embedding reports whether the loaded model is an embedding model, which
// serves /v1/embeddings and cannot generate text.
func (a *Adapter) Embedding(model string) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.procs[model]
	return s != nil && s.embedding
}

func (a *Adapter) Endpoint(model string) (string, bool) {
	a.mu.Lock()
	s := a.procs[model]
	a.mu.Unlock()
	if s == nil || s.listen != "" {
		return "", false
	}
	if st := s.proc.State(); st != supervise.Running && st != supervise.Restarting {
		return "", false
	}
	return fmt.Sprintf("http://127.0.0.1:%d", s.port), true
}

func freePort() (int, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return 0, err
	}
	defer l.Close()
	return l.Addr().(*net.TCPAddr).Port, nil
}

// Slots is how many requests llama-server runs at once: total_slots from GET
// /props (contract 1.19.0). Tender passes no --parallel, so it is
// llama-server's own default.
func (a *Adapter) Slots(ctx context.Context, m contract.PlacedModel) (int, bool) {
	base, ok := a.Endpoint(m.Model)
	if !ok {
		return 0, false
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/props", nil)
	if err != nil {
		return 0, false
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return 0, false
	}
	defer resp.Body.Close()
	var props struct {
		TotalSlots int `json:"total_slots"`
	}
	if resp.StatusCode != http.StatusOK || json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&props) != nil || props.TotalSlots < 1 {
		return 0, false
	}
	return props.TotalSlots, true
}
