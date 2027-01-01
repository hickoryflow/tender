// Package vllm drives vLLM's OpenAI server: one supervised `vllm serve`
// process per placed model, each on its own 127.0.0.1 port, installed with a
// pinned uv into its own directory. docs/architecture/spikes/vllm.md has the
// findings behind the flags used here.
package vllm

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"maps"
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
	"github.com/hickoryflow/tender/internal/nvidia"
	rt "github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/runtime/pyrt"
	"github.com/hickoryflow/tender/internal/runtime/supervise"
)

// PinnedVersion is the newest vLLM release this Tender release installs.
// 0.36.0 adds Qwen4 MoE (qwen4_moe) models.
const PinnedVersion = "0.36.0"

// builds are the vLLM releases this Tender installs, by version: Roundhouse
// names one in runtime_version, so a node keeps running the older one until
// Roundhouse moves its models to the newer. cpuTag is the Python tag of the
// CPU wheel on vLLM's GitHub release. cuda is the CUDA toolkit of its CUDA
// wheels, the only ones vLLM publishes for that version (PyPI and
// wheels.vllm.ai have no other), and the driver must support at least that:
// an older driver runs the compiled kernels but can't compile the wheels'
// PTX, so a model that needs a PTX-only kernel crashes mid-load.
var builds = map[string]struct {
	cpuTag, cuda   string
	parsers        []string
	tokenizerModes []string // TokenizerMode in vllm/config/model.py
	toolParsers    []string // _TOOL_PARSERS_TO_REGISTER in vllm/tool_parsers/__init__.py
}{
	"0.35.0": {"cp38", "13.2", reasoningParsers035, tokenizerModes035, toolParsers035},
	PinnedVersion: {"cp311", "13.2", append(slices.Clone(reasoningParsers035), "ergo", "qwen4"),
		append(slices.Clone(tokenizerModes035), "ergo"), append(slices.Clone(toolParsers035), "ergo", "qwen4")},
}

// toolParsers035 are the tool call parsers vLLM 0.35.0 registers.
var toolParsers035 = strings.Fields(`apertus beam cohere_command3 cohere_command4
	deepseek_v3 deepseek_v31 deepseek_v32 deepseek_v4 deepseek_v41 dots ernie45
	functiongemma gemma4 gigachat3 glm45 glm47 granite granite-20b-fc granite4
	granite_toolcall_parser hermes hf hunyuan_a13b hy_v3 hy_v4 inkling internlm
	k2_horizon kimi_k2 kimi_k3 lfm2 ling3 llama3_json llama4_json llama4_pythonic
	longcat mimo minicpm5 minimax_m2 minimax_m3 mistral muse muse_glimmer
	musespark olmo3 openai phi4_mini_json plamo3 poolside_v1 pythonic
	qwen3_coder qwen3_json qwen3_xml ripple seed_oss step3 step3p5 step5 xlam
	zaya zaya_xml`)

// tokenizerModes035 are the tokenizer modes vLLM 0.35.0 has without remote
// code. Modes such as qwen4 load the model repository's Python, which Tender
// never runs (no --trust-remote-code).
var tokenizerModes035 = strings.Fields(`auto hf glm5_next alpamayo2_super hy_v4
	mistral deepseek_v32 deepseek_v4 inkling kimi_k3 cohere`)

// tokenizerPath is a placement's tokenizer: a directory inside the model's
// files whose segments don't start with a dot, so it can't leave them.
var tokenizerPath = regexp.MustCompile(`^[A-Za-z0-9_][A-Za-z0-9._-]*(/[A-Za-z0-9_][A-Za-z0-9._-]*)*$`)

// Config says where the adapter keeps its files.
type Config struct {
	RuntimeDir string // installs go in RuntimeDir/vllm/<version>
	ModelDir   string // model directories, one per model
	StateDir   string // pid and log files of the server processes
	HTTPClient *http.Client
	// Accelerator forces "cuda" or "cpu"; empty picks CUDA. The CPU build is
	// for tests and machines without a GPU.
	Accelerator string
	// CPUKVCacheGB is the KV cache size of the CPU build [1].
	CPUKVCacheGB int
	// Driver returns the NVIDIA driver's version and the newest CUDA version
	// it supports [nvidia.Driver].
	Driver func() (version, cuda string)
	// Supervise tunes restarts. OnEvent there is replaced by the one below.
	Supervise supervise.Options
	// OnEvent, when set, receives each server process's lifecycle events.
	OnEvent func(model string, e supervise.Event)
}

// Adapter implements runtime.Adapter for vLLM.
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
	if cfg.CPUKVCacheGB <= 0 {
		cfg.CPUKVCacheGB = 1
	}
	if cfg.Driver == nil {
		cfg.Driver = nvidia.Driver
	}
	return &Adapter{
		cfg:    cfg,
		models: pyrt.Models{Dir: cfg.ModelDir, Client: cfg.HTTPClient},
		servers: &pyrt.Servers{
			Runtime: "vllm", StateDir: filepath.Join(cfg.StateDir, "vllm"),
			Supervise: cfg.Supervise, OnEvent: cfg.OnEvent,
		},
		pools: map[string]*poolRank{},
	}
}

func (a *Adapter) Name() contract.RuntimeName { return contract.VLLM }

func (a *Adapter) installRoot() string { return filepath.Join(a.cfg.RuntimeDir, "vllm") }

func (a *Adapter) accelerator() string {
	if a.cfg.Accelerator != "" {
		return a.cfg.Accelerator
	}
	return "cuda"
}

// gpuMemoryMB checks the NVIDIA driver and returns the first GPU's total
// memory. vLLM ships its own CUDA runtime; only the driver is the owner's. A
// GPU that shares system memory, such as the DGX Spark's GB10, has none of its
// own ("[N/A]"), so its memory is the system's MemTotal.
func gpuMemoryMB(ctx context.Context) (int64, error) {
	path := nvidia.SMI()
	if path == "" {
		return 0, fmt.Errorf("vllm: no NVIDIA driver found (nvidia-smi is missing); install the NVIDIA driver first")
	}
	out, err := exec.CommandContext(ctx, path, "--query-gpu=memory.total", "--format=csv,noheader,nounits").CombinedOutput()
	if err != nil {
		return 0, fmt.Errorf("vllm: nvidia-smi cannot talk to the NVIDIA driver; check the driver install: %v: %s", err, strings.TrimSpace(string(out)))
	}
	first, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
	first = strings.TrimSpace(first)
	if first == "[N/A]" || first == "[Not Supported]" {
		return systemMemoryMB()
	}
	mb, err := strconv.ParseInt(first, 10, 64)
	if err != nil || mb <= 0 {
		return 0, fmt.Errorf("vllm: nvidia-smi reported no GPU memory: %q", out)
	}
	return mb, nil
}

// Install installs vLLM into RuntimeDir/vllm/<version>. The CUDA build needs
// the NVIDIA driver, which Install checks before downloading anything.
// sources are not supported yet: vLLM is a set of Python wheels.
func (a *Adapter) Install(ctx context.Context, version string, sources []contract.RuntimeArchive) error {
	if runtime.GOOS != "linux" {
		return fmt.Errorf("vllm: needs Linux or WSL, not %s", runtime.GOOS)
	}
	b, ok := builds[version]
	if !ok {
		return fmt.Errorf("vllm: no pinned build of %q (this Tender pins %s)", version, strings.Join(slices.Sorted(maps.Keys(builds)), " and "))
	}
	if len(sources) > 0 {
		return fmt.Errorf("vllm: installing from runtime_source is not supported; vLLM installs from PyPI")
	}
	accel := a.accelerator()
	dir := filepath.Join(a.installRoot(), version)
	marker, err := pyrt.ReadMarker(dir)
	if err == nil && marker.Accelerator == accel {
		return a.installCompat(ctx, dir, marker)
	}
	var pip []string
	switch accel {
	case "cuda":
		if _, err := gpuMemoryMB(ctx); err != nil {
			return err
		}
		// torch built for the wheel's CUDA, such as cu132, not whatever uv
		// would pick for the driver: vLLM's kernels need the same toolkit.
		pip = []string{"vllm==" + version, "--torch-backend", "cu" + strings.ReplaceAll(b.cuda, ".", "")}
	case "cpu":
		arch := map[string]string{"amd64": "x86_64", "arm64": "aarch64"}[runtime.GOARCH]
		pip = []string{
			"https://github.com/vllm-project/vllm/releases/download/v" + version + "/vllm-" + version + "+cpu-" + b.cpuTag + "-abi3-manylinux_2_39_" + arch + ".whl",
			"--extra-index-url", "https://download.pytorch.org/whl/cpu", "--index-strategy", "unsafe-best-match",
		}
	default:
		return fmt.Errorf("vllm: unknown accelerator %q", accel)
	}
	if err := pyrt.InstallVenv(ctx, a.cfg.HTTPClient, dir, pip...); err != nil {
		return fmt.Errorf("vllm install: %w", err)
	}
	pkgs, err := pyrt.Python(ctx, dir, `import importlib.metadata as m; print("vllm", m.version("vllm"), "torch", m.version("torch"))`)
	if err != nil {
		return fmt.Errorf("vllm install: %w", err)
	}
	m := pyrt.Marker{Version: version, Accelerator: accel, Packages: pkgs}
	if accel == "cuda" {
		m.CUDA = b.cuda
		if a.needsCompat(b.cuda) {
			if err := a.ensureCompat(ctx, b.cuda, dir); err != nil {
				return fmt.Errorf("vllm install: %w", err)
			}
			m.Compat = compatNote(b.cuda)
		}
		// The driver can be too old for the CUDA build in the wheel.
		cmd := exec.CommandContext(ctx, filepath.Join(dir, "venv", "bin", "python"), "-I", "-c", "import torch; print(torch.cuda.is_available())")
		cmd.Env, cmd.Dir = withLib(pyrt.Env(), a.compatLib(b.cuda)), dir
		out, err := cmd.Output()
		if err != nil || strings.TrimSpace(string(out)) != "True" {
			return fmt.Errorf("vllm install: the CUDA build of torch finds no usable GPU; update the NVIDIA driver to one that supports %s (%v)", pkgs, err)
		}
	}
	return pyrt.WriteMarker(dir, m)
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

// serverArgs is the `vllm serve` command line. It keeps prompts out of logs
// and off disk: --disable-log-requests and --disable-uvicorn-access-log turn
// request logging off (vLLM 0.35.0 and 0.36.0 define only --enable-log-requests, and
// its parser adds the --disable- form of every --enable- flag), and
// --enable-log-outputs, --kv-offloading-size and --kv-transfer-config, which
// log outputs or move KV data out of memory, are never passed.
func serverArgs(modelDir, tokenizer string, m contract.PlacedModel, port int, gpuUtil string) []string {
	model, ctxSize, reasoningParser := m.Model, m.Context, m.ReasoningParser
	args := []string{
		"serve", modelDir,
		"--served-model-name", model,
		"--host", "127.0.0.1",
		"--port", strconv.Itoa(port),
		"--disable-log-requests",
		"--disable-uvicorn-access-log",
	}
	if ctxSize > 0 {
		args = append(args, "--max-model-len", strconv.Itoa(ctxSize))
	}
	if gpuUtil != "" {
		args = append(args, "--gpu-memory-utilization", gpuUtil)
	}
	if reasoningParser != "" {
		args = append(args, "--reasoning-parser", reasoningParser)
	}
	if m.ToolCallParser != "" {
		// Without both flags a chat with tools gets the raw tool-call markup
		// as content.
		args = append(args, "--enable-auto-tool-choice", "--tool-call-parser", m.ToolCallParser)
	}
	if m.TokenizerMode != "" {
		args = append(args, "--tokenizer-mode", m.TokenizerMode)
	}
	if tokenizer != "" {
		args = append(args, "--tokenizer", tokenizer)
	}
	if sc := m.SpeculativeConfig; sc != nil {
		b, _ := json.Marshal(sc)
		args = append(args, "--speculative-config", string(b))
	}
	if m.KVCacheDType != "" {
		args = append(args, "--kv-cache-dtype", m.KVCacheDType)
	}
	return args
}

// audioPackages are vLLM's audio extras (extras_require["audio"] in its
// setup.py). Transcription needs them and a plain vllm install lacks them.
var audioPackages = []string{"av", "scipy", "soundfile", "soxr", "mistral_common[audio]"}

// ensureAudio adds the audio extras to an install that lacks them, at the
// first load of a speech-to-text model, the way installCompat fixes older
// installs.
func ensureAudio(ctx context.Context, dir string) error {
	if _, err := pyrt.Python(ctx, dir, "import av, scipy, soundfile, soxr"); err == nil {
		return nil
	}
	if err := pyrt.PipInstall(ctx, dir, audioPackages...); err != nil {
		return fmt.Errorf("install the audio extras: %w", err)
	}
	return nil
}

// formatArgs are the flags a model needs from its own files, so Roundhouse
// sends no flag for them:
//   - A Mistral-format directory (params.json, tekken.json and
//     consolidated*.safetensors, without tokenizer_config.json), such as
//     Voxtral, loads in Mistral format. Its config.json, if any, names the
//     Transformers class, not vLLM's.
//   - Qwen3-ASR as a speech model gets its realtime class, which vLLM never
//     picks from config.json, so one model also serves /v1/realtime; the
//     class still serves /v1/audio/transcriptions.
//   - Voxtral Realtime on CUDA pins piecewise CUDA graphs, as its model card
//     does: it refuses full graphs for mixed batches, which some of vLLM's
//     optimizations switch the default to. env gets the card's
//     VLLM_DISABLE_COMPILE_CACHE=1 with it.
//   - NemotronH with NVFP4 weights, such as Nemotron 3 Super, on a GB10 (a
//     DGX Spark) follows NVIDIA's Spark recipe: Marlin for the NVFP4 experts
//     and NVFP4 linear layers, and a float16 Mamba state cache in place of
//     the config's float32. The recipe's VLLM_NVFP4_GEMM_BACKEND and
//     VLLM_USE_FLASHINFER_MOE_FP4 are gone from vLLM 0.36.0; --kernel-config's
//     linear_backend_per_quant and --moe-backend replace them, and the
//     override leaves the FP8 layers on their default kernel.
//   - GPT-OSS on a compute capability 12.x GPU, such as a GB10, uses Triton
//     attention. vLLM otherwise picks FlashInfer for its attention sinks, and
//     FlashInfer 0.7.6 then JIT-builds a prefill kernel with ninja and nvcc,
//     and nodes have no CUDA toolkit. Triton serves sinks without a build.
//
// cc is the GPU's compute capability, "" without CUDA.
func formatArgs(m contract.PlacedModel, modelDir, cc string) (args, env []string) {
	has := func(pattern string) bool {
		f, _ := filepath.Glob(filepath.Join(modelDir, pattern))
		return len(f) > 0
	}
	mistral := has("params.json") && has("tekken.json") && has("consolidated*.safetensors") && !has("tokenizer_config.json")
	if mistral {
		if m.TokenizerMode == "" {
			args = append(args, "--tokenizer-mode", "mistral")
		}
		args = append(args, "--config-format", "mistral", "--load-format", "mistral")
	}
	archs := architectures(modelDir)
	switch {
	case m.Task == contract.TaskTranscription && slices.Equal(archs, []string{"Qwen3ASRForConditionalGeneration"}):
		args = append(args, "--hf-overrides", `{"architectures":["Qwen3ASRRealtimeGeneration"]}`)
	case cc != "" && mistral && voxtralRealtime(archs):
		args = append(args, "--compilation-config", `{"cudagraph_mode":"PIECEWISE"}`)
		env = append(env, "VLLM_DISABLE_COMPILE_CACHE=1")
	case strings.HasPrefix(cc, "12.") && slices.Equal(archs, []string{"GptOssForCausalLM"}):
		args = append(args, "--attention-backend", "TRITON_ATTN")
	case cc == "12.1" && slices.Equal(archs, []string{"NemotronHForCausalLM"}) && nvfp4(modelDir):
		args = append(args,
			"--moe-backend", "marlin",
			"--kernel-config", `{"linear_backend_per_quant":{"nvfp4_w4a4":"marlin"}}`,
			"--mamba-ssm-cache-dtype", "float16")
	}
	return args, env
}

// nvfp4 reports whether config.json's ModelOpt quantization is NVFP4, or
// MIXED_PRECISION with NVFP4 layers.
func nvfp4(modelDir string) bool {
	var cfg struct {
		Q struct {
			Method string `json:"quant_method"`
			Algo   string `json:"quant_algo"`
			Layers map[string]struct {
				Algo string `json:"quant_algo"`
			} `json:"quantized_layers"`
		} `json:"quantization_config"`
	}
	b, err := os.ReadFile(filepath.Join(modelDir, "config.json"))
	if err != nil || json.Unmarshal(b, &cfg) != nil || cfg.Q.Method != "modelopt" {
		return false
	}
	if cfg.Q.Algo == "NVFP4" {
		return true
	}
	for _, l := range cfg.Q.Layers {
		if cfg.Q.Algo == "MIXED_PRECISION" && l.Algo == "NVFP4" {
			return true
		}
	}
	return false
}

// architectures is config.json's architectures in modelDir, or nil.
func architectures(modelDir string) []string {
	var cfg struct {
		Architectures []string `json:"architectures"`
	}
	if b, err := os.ReadFile(filepath.Join(modelDir, "config.json")); err == nil {
		json.Unmarshal(b, &cfg)
	}
	return cfg.Architectures
}

// voxtralRealtime reports whether archs name Voxtral Realtime, whose
// Transformers name is VoxtralRealtimeForConditionalGeneration.
func voxtralRealtime(archs []string) bool {
	return slices.ContainsFunc(archs, func(a string) bool { return strings.HasPrefix(a, "VoxtralRealtime") })
}

// LiveOnly reports whether a speech model transcribes only through
// /v1/realtime. Voxtral Realtime needs new audio at every decode step, so an
// upload to /v1/audio/transcriptions gets the audio once and then generates
// from zeros until max tokens; the placement loop checks it with a realtime
// session instead.
func (a *Adapter) LiveOnly(model string) bool {
	dir, err := a.models.Ready(model)
	return err == nil && voxtralRealtime(architectures(dir))
}

// reasoningParsers035 are the reasoning parser names vLLM 0.35.0 registers,
// from _REASONING_PARSERS_TO_REGISTER in vllm/reasoning/__init__.py. builds
// holds each version's list.
var reasoningParsers035 = strings.Fields(`beam cohere_command3 cohere_command4
	deepseek_r1 deepseek_v3 deepseek_v4 deepseek_v41 ernie45 gemma4 glm45 glm47
	granite granite_thinking_parser hf holo2 hunyuan_a13b hy_v3 hy_v4 inkling
	k2_horizon kimi_k2 kimi_k3 ling3 mimo minicpmv minimax_m2
	minimax_m2_append_think minimax_m3 mistral muse muse_glimmer musespark
	nemotron_v3 olmo3 openai_gptoss plamo3 poolside_v1 qwen3 ripple seed_oss
	step3 step3p5 step5 zaya`)

// CheckModel refuses a model vLLM would fail to start: one on a vLLM version
// this Tender doesn't install, on a driver older than that version's CUDA,
// or whose reasoning parser that version does not register. The placement loop rejects the placement.
func (a *Adapter) CheckModel(m contract.PlacedModel) error {
	b, ok := builds[m.RuntimeVersion]
	if !ok {
		return fmt.Errorf("model %s needs vLLM %s, which this Tender does not install (it pins %s); update Tender", m.Model, m.RuntimeVersion, strings.Join(slices.Sorted(maps.Keys(builds)), " and "))
	}
	if a.accelerator() == "cuda" {
		if err := a.checkDriver(m.RuntimeVersion); err != nil {
			return fmt.Errorf("model %s: %w", m.Model, err)
		}
	}
	if m.ReasoningParser != "" && !slices.Contains(b.parsers, m.ReasoningParser) {
		return fmt.Errorf("model %s asks for reasoning parser %q, which vLLM %s does not have", m.Model, m.ReasoningParser, m.RuntimeVersion)
	}
	if m.ToolCallParser != "" && !slices.Contains(b.toolParsers, m.ToolCallParser) {
		return fmt.Errorf("model %s asks for tool call parser %q, which vLLM %s does not have", m.Model, m.ToolCallParser, m.RuntimeVersion)
	}
	if m.TokenizerMode != "" && !slices.Contains(b.tokenizerModes, m.TokenizerMode) {
		return fmt.Errorf("model %s asks for tokenizer mode %q, which vLLM %s does not have without remote code", m.Model, m.TokenizerMode, m.RuntimeVersion)
	}
	if sc := m.SpeculativeConfig; sc != nil && (sc.Method != "mtp" || sc.NumSpeculativeTokens < 1 || sc.NumSpeculativeTokens > 8) {
		return fmt.Errorf("model %s asks for speculative decoding %s with %d tokens, which Tender does not pass to vLLM", m.Model, sc.Method, sc.NumSpeculativeTokens)
	}
	if m.KVCacheDType != "" && m.KVCacheDType != "auto" && m.KVCacheDType != "fp8" {
		return fmt.Errorf("model %s asks for KV cache dtype %q", m.Model, m.KVCacheDType)
	}
	if m.Tokenizer != "" && !tokenizerPath.MatchString(m.Tokenizer) {
		return fmt.Errorf("model %s asks for tokenizer %q, which is not a directory inside the model", m.Model, m.Tokenizer)
	}
	return nil
}

// checkDriver refuses a driver that supports an older CUDA than version's
// wheels only once this GPU has refused forward compatibility (compat.go);
// until Tender has tried it, Install does. A driver nvidia-smi doesn't
// describe is left to Install's checks.
func (a *Adapter) checkDriver(version string) error {
	need := builds[version].cuda
	if !a.needsCompat(need) {
		return nil
	}
	if c, ok := ReadCompat(a.cfg.RuntimeDir, need); ok && !c.Usable {
		_, have := a.cfg.Driver()
		return fmt.Errorf("driver CUDA %s is older than runtime CUDA %s and %w (%s). Update the NVIDIA driver, or use a GGUF version of this model",
			have, need, ErrCompatUnavailable, c.Reason)
	}
	return nil
}

// installCompat sets up forward compatibility for an existing CUDA install
// whose driver is too old for its CUDA, and records it in the install's
// tender-install.json. An install made before Tender had forward
// compatibility (v0.2.21) lacks it, and the placement loop calls Install only
// for a missing version, so Load calls this too. Once ensureCompat has
// recorded an answer, it returns at once.
func (a *Adapter) installCompat(ctx context.Context, dir string, marker pyrt.Marker) error {
	cuda := builds[marker.Version].cuda
	if marker.Accelerator != "cuda" || cuda == "" || !a.needsCompat(cuda) {
		return nil
	}
	if err := a.ensureCompat(ctx, cuda, dir); err != nil {
		return fmt.Errorf("vllm: %w", err)
	}
	if marker.Compat == "" {
		marker.Compat = compatNote(cuda)
		return pyrt.WriteMarker(dir, marker)
	}
	return nil
}

// needsCompat reports whether the driver supports an older CUDA than cuda.
func (a *Adapter) needsCompat(cuda string) bool {
	_, have := a.cfg.Driver()
	return have != "" && OlderCUDA(have, cuda)
}

// compatNote is how tender-install.json records forward compatibility.
func compatNote(cuda string) string {
	return cuda + " via forward-compat (driver " + compatDriver + " user space)"
}

// RequiredCUDA is the CUDA version the driver must support for vLLM version,
// or "" for a version this Tender doesn't install.
func RequiredCUDA(version string) string { return builds[version].cuda }

// OlderCUDA reports whether CUDA version a, such as "13.0", is older than b,
// such as "13.2". Minor versions compare as numbers, so 13.10 is newer.
func OlderCUDA(a, b string) bool {
	am, an, _ := strings.Cut(a, ".")
	bm, bn, _ := strings.Cut(b, ".")
	num := func(s string) int { n, _ := strconv.Atoi(s); return n }
	if num(am) != num(bm) {
		return num(am) < num(bm)
	}
	return num(an) < num(bn)
}

// Load starts `vllm serve` for m and returns once it listens, which vLLM
// does only after the weights are loaded and warmed up.
//
// A pool rank (pool.go) returns once it has joined the other ranks, and
// waits for them for as long as ctx allows. The head then loads the model
// while the placement loop waits for Health.
func (a *Adapter) Load(ctx context.Context, m contract.PlacedModel) error {
	dir, marker, err := pyrt.InstallDir(a.installRoot(), m.RuntimeVersion)
	if err != nil {
		return fmt.Errorf("vllm: %w", err)
	}
	if err := a.installCompat(ctx, dir, marker); err != nil {
		return err
	}
	if m.Task == contract.TaskTranscription {
		if err := ensureAudio(ctx, dir); err != nil {
			return fmt.Errorf("vllm: %w", err)
		}
	}
	modelDir, err := a.models.Ready(m.Model)
	if err != nil {
		return fmt.Errorf("vllm: %w", err)
	}
	// The tokenizer folder is inside the model's files, or since contract
	// 1.18.0 its own download beside them.
	tokenizer := ""
	switch {
	case m.TokenizerSource != "":
		if tokenizer, err = a.models.Tokenizer(ctx, m); err != nil {
			return fmt.Errorf("vllm: %w", err)
		}
	case m.Tokenizer != "":
		tokenizer = filepath.Join(modelDir, m.Tokenizer)
		if fi, err := os.Stat(tokenizer); err != nil || !fi.IsDir() {
			return fmt.Errorf("vllm: %s has no tokenizer directory %s in its files", m.Model, m.Tokenizer)
		}
	}
	// The GPU share is the placement's memory over the GPU's total. A pool
	// rank's memory is its own share of the model.
	gpuUtil := ""
	if marker.Accelerator == "cuda" {
		total, err := gpuMemoryMB(ctx)
		if err != nil {
			return err
		}
		if m.MemoryMB <= 0 || m.MemoryMB > total {
			return fmt.Errorf("vllm: %s asks for %d MB of a %d MB GPU", m.Model, m.MemoryMB, total)
		}
		gpuUtil = strconv.FormatFloat(float64(m.MemoryMB)/float64(total), 'f', 3, 64)
	}
	tmp, err := a.tmpDir(m.Model)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(tmp, 0o700); err != nil {
		return err
	}
	env := pyrt.Env(
		"HF_HUB_OFFLINE=1",
		"HF_HOME="+filepath.Join(dir, "hf-empty"),
		"VLLM_CACHE_ROOT="+filepath.Join(dir, "cache"),
		"TMPDIR="+tmp,
		"VLLM_NO_USAGE_STATS=1",
		"DO_NOT_TRACK=1",
	)
	if marker.Accelerator == "cpu" {
		env = append(env, "VLLM_CPU_KVCACHE_SPACE="+strconv.Itoa(a.cfg.CPUKVCacheGB))
	}
	if marker.Accelerator == "cuda" {
		env = withLib(env, a.compatLib(builds[m.RuntimeVersion].cuda))
	}
	// Tools vLLM and its libraries run by name, such as ninja, come from the
	// venv, which the service's PATH lacks.
	env = prependPath(env, "PATH", filepath.Join(dir, "venv", "bin"))
	cc := ""
	if marker.Accelerator == "cuda" {
		cc = nvidia.ComputeCapability()
	}
	extraArgs, extraEnv := formatArgs(m, modelDir, cc)
	env = append(env, extraEnv...)
	p := m.Pool
	build := func(port int) (supervise.Spec, error) {
		spec := supervise.Spec{
			Path: filepath.Join(dir, "venv", "bin", "vllm"),
			Args: append(serverArgs(modelDir, tokenizer, m, port, gpuUtil), extraArgs...),
			Env:  env,
			Dir:  tmp,
		}
		if p != nil {
			spec.Args = append(spec.Args, poolArgs(p)...)
		}
		if p != nil && p.Role == contract.PoolHead {
			spec.Path = filepath.Join(dir, "venv", "bin", "python")
			spec.Args = append([]string{"-c", storeHost, p.Address, strconv.Itoa(p.Port)}, spec.Args...)
		}
		return spec, nil
	}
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
	iface, err := poolInterface(p)
	if err != nil {
		return err
	}
	env = append(env, poolEnv(p, iface)...)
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
		Joined: func() bool { return joined(p) },
	})
	if err != nil && ctx.Err() != nil {
		return fmt.Errorf("vllm: %s: the pool's other ranks did not join on port %d: %w", m.Model, p.Port, err)
	}
	return err
}

// Waiting reports whether a pool rank is waiting for the other ranks to join.
func (a *Adapter) Waiting(model string) bool {
	a.mu.Lock()
	r := a.pools[model]
	a.mu.Unlock()
	return r != nil && !joined(r.p)
}

// tmpDir is the model's TMPDIR, where each vLLM launch leaves a small
// rendezvous file that Unload deletes.
// tmpDir is the model's TMPDIR: a short path named by a hash of the model,
// since vLLM puts its ZMQ IPC sockets there and a socket path must fit in
// 107 bytes (sockaddr_un), which <state>/vllm/<model>.tmp/<uuid> overran
// for long model names.
func (a *Adapter) tmpDir(model string) (string, error) {
	if _, err := a.servers.Files(model); err != nil {
		return "", err
	}
	sum := sha256.Sum256([]byte(model))
	return filepath.Join(a.cfg.StateDir, "vllm", "t", hex.EncodeToString(sum[:6])), nil
}

// Unload stops the model's server with its engine core and workers.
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
	if tmp, err := a.tmpDir(model); err == nil {
		os.RemoveAll(tmp)
	}
	if base, err := a.servers.Files(model); err == nil {
		os.RemoveAll(base + ".tmp") // the TMPDIR before v0.2.40
	}
	return nil
}

// Detach stops supervising every server and leaves them running, for the
// next Tender to adopt.
func (a *Adapter) Detach() { a.servers.Detach() }

// LogFile is where the model's vLLM server writes its output.
func (a *Adapter) LogFile(model string) string { return a.servers.LogFile(model) }

// Health returns nil when GET /health answers 200; it answers 503 once the
// engine has died. A pool worker serves no API, so it is healthy while it
// runs and holds its place in the pool.
func (a *Adapter) Health(ctx context.Context, model string) error {
	a.mu.Lock()
	r := a.pools[model]
	a.mu.Unlock()
	if r != nil && r.p.Role == contract.PoolWorker {
		if _, ok := a.servers.Endpoint(model); !ok || !joined(r.p) {
			return fmt.Errorf("vllm: %s pool worker is not running in its pool", model)
		}
		return nil
	}
	return a.servers.Health(ctx, model)
}

// Endpoint returns the server's base URL. Requests must name the model as
// placed, which is the server's --served-model-name.
func (a *Adapter) Endpoint(model string) (string, bool) { return a.servers.Endpoint(model) }

// systemMemoryMB is MemTotal from /proc/meminfo, the memory a unified-memory
// GPU shares with the CPU.
func systemMemoryMB() (int64, error) {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0, err
	}
	for _, line := range strings.Split(string(b), "\n") {
		if rest, ok := strings.CutPrefix(line, "MemTotal:"); ok {
			kb, err := strconv.ParseInt(strings.TrimSuffix(strings.TrimSpace(rest), " kB"), 10, 64)
			if err != nil {
				return 0, err
			}
			return kb >> 10, nil
		}
	}
	return 0, fmt.Errorf("vllm: no MemTotal in /proc/meminfo")
}

// Slots is how many requests of the full context length vLLM's KV cache holds
// at once (contract 1.19.0), from the last "Maximum concurrency for N tokens
// per request: X.XXx" line in the model's log, rounded down, at least 1 and
// at most vLLM's max_num_seqs.
func (a *Adapter) Slots(ctx context.Context, m contract.PlacedModel) (int, bool) {
	b, err := os.ReadFile(a.LogFile(m.Model))
	if err != nil {
		return 0, false
	}
	conc, ok := maxConcurrency(string(b))
	if !ok {
		return 0, false
	}
	world := 1
	if m.Pool != nil {
		world = max(m.Pool.Ranks, 1)
	}
	var memMB int64
	name := ""
	if a.accelerator() == "cuda" {
		memMB, _ = gpuMemoryMB(ctx)
		if smi := nvidia.SMI(); smi != "" {
			if out, err := exec.CommandContext(ctx, smi, "--query-gpu=name", "--format=csv,noheader").Output(); err == nil {
				name, _, _ = strings.Cut(strings.TrimSpace(string(out)), "\n")
			}
		}
	}
	return min(max(int(conc), 1), maxNumSeqs(a.accelerator(), memMB, name, nvidia.ComputeCapability(), world)), true
}

// maxConcurrency reads the last KV cache concurrency vLLM logged.
func maxConcurrency(log string) (float64, bool) {
	const marker = " tokens per request: "
	i := strings.LastIndex(log, "Maximum concurrency for ")
	if i < 0 {
		return 0, false
	}
	line, _, _ := strings.Cut(log[i:], "\n")
	_, rest, ok := strings.Cut(line, marker)
	if !ok {
		return 0, false
	}
	v, err := strconv.ParseFloat(strings.TrimSuffix(strings.TrimSpace(rest), "x"), 64)
	return v, err == nil && v >= 0
}

// maxNumSeqs is vLLM's default max_num_seqs for its OpenAI server, which
// Tender never sets, as EngineArgs.get_batch_defaults in vLLM 0.35.0 and
// 0.36.0 picks it: 128 per rank on CPU; on CUDA 1024 with 160 GiB of GPU
// memory or more, or 70 GiB or more on a GPU that is neither an A100 nor a
// GB10 (compute capability 12.1); 256 otherwise.
func maxNumSeqs(accel string, gpuMB int64, gpuName, cc string, world int) int {
	if accel != "cuda" {
		return 128 * world
	}
	switch {
	case gpuMB >= 160<<10:
		return 1024
	case gpuMB >= 70<<10 && !strings.Contains(strings.ToLower(gpuName), "a100") && cc != "12.1":
		return 1024
	}
	return 256
}

// engineStart marks the start of one vLLM run in its log, which keeps the
// output of earlier runs.
const engineStart = "Initializing a V1 LLM engine"

// RuntimeInfo reads how vLLM started m from its log (contract 1.21.0): the
// FP4 path ("native", "marlin", or "" for a model that isn't FP4 or when the
// log doesn't say) and, on CUDA, whether FlashInfer's kernels are enabled.
func (a *Adapter) RuntimeInfo(model string) (fp4Path string, flashinfer *bool) {
	b, err := os.ReadFile(a.LogFile(model))
	if err != nil {
		return "", nil
	}
	return startupInfo(string(b), a.accelerator() == "cuda")
}

func startupInfo(log string, cuda bool) (fp4Path string, flashinfer *bool) {
	if i := strings.LastIndex(log, engineStart); i >= 0 {
		log = log[i:]
	} else {
		return "", nil
	}
	engine, _, _ := strings.Cut(log, "\n")
	switch {
	case strings.Contains(log, "leveraging the Marlin kernel"):
		fp4Path = "marlin"
	case strings.Contains(strings.ToLower(engine), "fp4"):
		fp4Path = "native"
	}
	if cuda {
		on := !strings.Contains(log, "FlashInfer kernels are disabled")
		flashinfer = &on
	}
	return fp4Path, flashinfer
}

// AcceptanceRate is the draft acceptance rate vLLM last logged for model's
// current run, as a fraction (contract 1.21.0). It reads only the log's end.
func (a *Adapter) AcceptanceRate(model string) (float64, bool) {
	f, err := os.Open(a.LogFile(model))
	if err != nil {
		return 0, false
	}
	defer f.Close()
	fi, err := f.Stat()
	if err != nil {
		return 0, false
	}
	const tail = 256 << 10
	start := max(fi.Size()-tail, 0)
	b, err := io.ReadAll(io.NewSectionReader(f, start, tail))
	if err != nil {
		return 0, false
	}
	return acceptanceRate(string(b))
}

func acceptanceRate(log string) (float64, bool) {
	if i := strings.LastIndex(log, engineStart); i >= 0 {
		log = log[i:]
	}
	const marker = "Avg Draft acceptance rate: "
	i := strings.LastIndex(log, marker)
	if i < 0 {
		return 0, false
	}
	v, _, _ := strings.Cut(log[i+len(marker):], "%")
	pct, err := strconv.ParseFloat(strings.TrimSpace(v), 64)
	if err != nil || !(pct >= 0 && pct <= 100) { // also nan, when nothing was drafted
		return 0, false
	}
	return pct / 100, true
}
