// Package contract holds the Go types for api/openapi.yaml, the interface
// between Tender and Roundhouse. Change the OpenAPI file and these types together.
package contract

import "time"

// ContractVersion is the version of api/openapi.yaml these types match.
const ContractVersion = "1.27.0"

// TaskTranscription is PlacedModel.Task for a speech-to-text model (contract
// 1.26.0).
const TaskTranscription = "transcription"

// TaskFaces is PlacedModel.Task for a face detector and embedder on onnx
// (contract 1.27.0).
const TaskFaces = "faces"

// Control-call signature headers. See the description in api/openapi.yaml.
const (
	HeaderNode      = "X-Tender-Node"
	HeaderTimestamp = "X-Tender-Timestamp"
	HeaderSignature = "X-Tender-Signature"
)

type RuntimeName string

const (
	LlamaCpp RuntimeName = "llamacpp"
	VLLM     RuntimeName = "vllm"
	MLX      RuntimeName = "mlx"
	Flare    RuntimeName = "flare"
	ONNX     RuntimeName = "onnx"
)

type EnrollRequest struct {
	Token         string `json:"token"`
	PublicKey     string `json:"public_key"`
	Hostname      string `json:"hostname"`
	TenderVersion string `json:"tender_version"`
	ProxyURL      string `json:"proxy_url,omitempty"`
}

type EnrollResponse struct {
	NodeID              string `json:"node_id"`
	RoundhousePublicKey string `json:"roundhouse_public_key"`
}

type Heartbeat struct {
	TenderVersion    string          `json:"tender_version"`
	ContractVersion  string          `json:"contract_version,omitempty"`
	Hardware         Hardware        `json:"hardware"`
	Runtimes         []RuntimeStatus `json:"runtimes"`
	ModelsOnDisk     []string        `json:"models_on_disk"`
	ModelFiles       []ModelFile     `json:"model_files,omitempty"`
	ModelsLoaded     []LoadedModel   `json:"models_loaded"`
	QueueDepth       int             `json:"queue_depth"`
	PlacementVersion int64           `json:"placement_version"`
	Draining         bool            `json:"draining,omitempty"`
	Links            []Link          `json:"links,omitempty"`
	PoolRanks        []PoolRank      `json:"pool_ranks,omitempty"`
	// Prefetch reports the reply's prefetch models not yet on disk
	// (contract 1.23.0).
	Prefetch []PrefetchStatus `json:"prefetch,omitempty"`
}

// PrefetchModel is one model a heartbeat reply asks the node to download
// without loading (contract 1.23.0).
type PrefetchModel struct {
	Model        string      `json:"model"`
	Runtime      RuntimeName `json:"runtime"`
	Source       string      `json:"source"`
	SHA256       string      `json:"sha256"`
	SizeMB       int64       `json:"size_mb"`
	SourceFormat string      `json:"source_format,omitempty"`
}

// PrefetchStatus is a prefetch model's progress in the heartbeat.
type PrefetchStatus struct {
	Model      string `json:"model"`
	SHA256     string `json:"sha256"`
	State      string `json:"state"` // waiting, downloading or failed
	BytesDone  int64  `json:"bytes_done,omitempty"`
	BytesTotal int64  `json:"bytes_total,omitempty"`
	Detail     string `json:"detail,omitempty"`
}

// Link is a network interface backed by an RDMA device, such as a DGX
// Spark's ConnectX-7 port, that a pool can run over.
type Link struct {
	Interface   string   `json:"interface"`
	Address     string   `json:"address,omitempty"` // IPv4 with prefix length
	RDMADevices []string `json:"rdma_devices,omitempty"`
	SpeedMbps   int64    `json:"speed_mbps,omitempty"`
	Up          bool     `json:"up"`
}

type PoolRole string

const (
	PoolHead   PoolRole = "head"
	PoolWorker PoolRole = "worker"
)

// PoolRank is this node's rank of a pooled model, for the heartbeat.
type PoolRank struct {
	Model         string      `json:"model"`
	Runtime       RuntimeName `json:"runtime"`
	Role          PoolRole    `json:"role"`
	Rank          int         `json:"rank"`
	State         string      `json:"state"` // waiting, loading, ready or failed
	PeerReachable *bool       `json:"peer_reachable,omitempty"`
}

type Hardware struct {
	OS            string `json:"os"`
	WSL           bool   `json:"wsl,omitempty"`
	Accelerator   string `json:"accelerator"`
	MemoryTotalMB int64  `json:"memory_total_mb"`
	MemoryFreeMB  int64  `json:"memory_free_mb"`
	DiskFreeMB    int64  `json:"disk_free_mb,omitempty"`
	DiskTotalMB   int64  `json:"disk_total_mb,omitempty"` // contract 1.17.0
	DiskLimitMB   int64  `json:"disk_limit_mb,omitempty"` // contract 1.23.0
	// CPUPercent is a pointer so that an idle machine still reports 0
	// (contract 1.17.0).
	CPUPercent *int `json:"cpu_percent,omitempty"`
	// GPU memory is set only for dedicated NVIDIA GPU memory.
	GPUMemoryTotalMB int64  `json:"gpu_memory_total_mb,omitempty"`
	GPUMemoryFreeMB  int64  `json:"gpu_memory_free_mb,omitempty"`
	Arch             string `json:"arch,omitempty"`
	// GPUUtilizationPercent is a pointer so that an idle GPU still reports 0.
	GPUUtilizationPercent *int   `json:"gpu_utilization_percent,omitempty"`
	GPUName               string `json:"gpu_name,omitempty"`
	// Memory bandwidth in GB/s, from Tender's spec table, when it knows the chip.
	MemoryBandwidthGBPerS float64 `json:"memory_bandwidth_gb_per_s,omitempty"`
	MemoryBandwidthSource string  `json:"memory_bandwidth_source,omitempty"`
	GPUComputeCapability  string  `json:"gpu_compute_capability,omitempty"`
	// Contract 1.20.0: degrees Celsius, pointers so that 0 is a value.
	GPUTemperatureC *int `json:"gpu_temperature_c,omitempty"`
	CPUTemperatureC *int `json:"cpu_temperature_c,omitempty"`
	// Contract 1.25.0: watts over every GPU, a pointer so that 0 is a value.
	GPUPowerW        *float64 `json:"gpu_power_w,omitempty"`
	GPUDriverVersion string   `json:"gpu_driver_version,omitempty"` // contract 1.15.0
	GPUCUDAVersion   string   `json:"gpu_cuda_version,omitempty"`   // contract 1.15.0
	// Contract 1.16.0: "usable" or "unavailable" once Tender has tried CUDA
	// forward compatibility, and the CUDA version it gives when usable.
	GPUCUDACompat        string `json:"gpu_cuda_compat,omitempty"`
	GPUCUDACompatVersion string `json:"gpu_cuda_compat_version,omitempty"`
}

type RuntimeStatus struct {
	Name    RuntimeName `json:"name"`
	Version string      `json:"version"`
	Healthy bool        `json:"healthy"`
}

type ModelState string

const (
	StateLoading  ModelState = "loading"
	StateReady    ModelState = "ready"
	StateDraining ModelState = "draining"
	StateFailed   ModelState = "failed"
)

type LoadedModel struct {
	Model           string      `json:"model"`
	Runtime         RuntimeName `json:"runtime"`
	Context         int         `json:"context"`
	TokensPerSecond float64     `json:"tokens_per_second"`
	State           ModelState  `json:"state,omitempty"`
	// Contract 1.17.0: completion tokens served since the model loaded.
	GeneratedTokensTotal int64 `json:"generated_tokens_total"`
	// Contract 1.19.0: requests the runtime runs at once (0: unknown), and
	// the proxy's requests for this model not yet finished.
	Slots    int `json:"slots,omitempty"`
	InFlight int `json:"in_flight"`
	// Contract 1.21.0, vllm only: read from the model's vLLM log.
	SpeculativeAcceptanceRate *float64 `json:"speculative_acceptance_rate,omitempty"`
	FP4Path                   string   `json:"fp4_path,omitempty"` // native or marlin
	FlashInfer                *bool    `json:"flashinfer,omitempty"`
	// Contract 1.22.0: "on" or "off" once a model placed with
	// speculative_config has started.
	Speculation string `json:"speculation,omitempty"`
}

type HeartbeatReply struct {
	PlacementVersion    int64         `json:"placement_version"`
	TenderVersionWanted string        `json:"tender_version_wanted,omitempty"`
	TenderUpdate        *TenderUpdate `json:"tender_update,omitempty"`
	// Prefetch: models to download without loading (contract 1.23.0).
	Prefetch []PrefetchModel `json:"prefetch,omitempty"`
}

type TenderUpdate struct {
	Source    string `json:"source"`
	SHA256    string `json:"sha256"`
	Signature string `json:"signature"`
}

type Placement struct {
	Version   int64         `json:"version"`
	Models    []PlacedModel `json:"models"`
	ReserveMB int64         `json:"reserve_mb,omitempty"`
	// DeleteFiles names models whose files the node deletes once the
	// placement is applied, unless they are placed or loaded.
	DeleteFiles []string `json:"delete_files,omitempty"`
}

// ModelFile is one model on the node's disk, in the heartbeat.
type ModelFile struct {
	Model   string      `json:"model"`
	Runtime RuntimeName `json:"runtime"`
	SHA256  string      `json:"sha256"`
	SizeMB  int64       `json:"size_mb"`
}

type PlacedModel struct {
	Model          string           `json:"model"`
	Runtime        RuntimeName      `json:"runtime"`
	RuntimeVersion string           `json:"runtime_version"`
	RuntimeSource  string           `json:"runtime_source,omitempty"`
	RuntimeSHA256  string           `json:"runtime_sha256,omitempty"`
	RuntimeSources []RuntimeArchive `json:"runtime_sources,omitempty"`
	Source         string           `json:"source"`
	SHA256         string           `json:"sha256"`
	SourceFormat   string           `json:"source_format,omitempty"`
	SizeMB         int64            `json:"size_mb,omitempty"`
	Context        int              `json:"context"`
	MemoryMB       int64            `json:"memory_mb"`
	// ReasoningParser is vLLM's --reasoning-parser, for vllm models only.
	ReasoningParser string `json:"reasoning_parser,omitempty"`
	// TokenizerMode and Tokenizer are vLLM's --tokenizer-mode and, as a
	// directory inside the model's files, --tokenizer (contract 1.16.0).
	TokenizerMode string `json:"tokenizer_mode,omitempty"`
	Tokenizer     string `json:"tokenizer,omitempty"`
	// TokenizerSource and TokenizerSHA256 (contract 1.18.0) give the
	// tokenizer folder as its own tar, when the model's files lack it.
	TokenizerSource string `json:"tokenizer_source,omitempty"`
	TokenizerSHA256 string `json:"tokenizer_sha256,omitempty"`
	// ToolCallParser is vLLM's --tool-call-parser, with
	// --enable-auto-tool-choice (contract 1.16.0).
	ToolCallParser string `json:"tool_call_parser,omitempty"`
	// SpeculativeConfig is vLLM's --speculative-config and KVCacheDType its
	// --kv-cache-dtype (contract 1.21.0).
	SpeculativeConfig *SpeculativeConfig `json:"speculative_config,omitempty"`
	KVCacheDType      string             `json:"kv_cache_dtype,omitempty"`
	// Task is TaskTranscription for a speech-to-text model (contract
	// 1.26.0), TaskFaces for a face model (1.27.0), else "".
	Task string `json:"task,omitempty"`
	// Pool is set when this node runs one rank of a model pooled across nodes.
	Pool *Pool `json:"pool,omitempty"`
	// Flare is set on flare models only.
	Flare *FlareCore `json:"flare,omitempty"`
}

// FlareCore says how to run a prepared Hyperflare core.
type FlareCore struct {
	Publisher      string `json:"publisher"`
	KeyFingerprint string `json:"key_fingerprint"`
	CoreFile       string `json:"core_file"`
	Deployment     string `json:"deployment"`
}

// Pool is this node's part of a pooled model: its rank and how to reach the
// other ranks over the direct link.
type Pool struct {
	Role        PoolRole   `json:"role"`
	Rank        int        `json:"rank"`
	Ranks       int        `json:"ranks"`
	Port        int        `json:"port"`
	Interface   string     `json:"interface,omitempty"`
	Address     string     `json:"address"`
	RDMADevices []string   `json:"rdma_devices,omitempty"`
	Peers       []PoolPeer `json:"peers"`
	Split       string     `json:"split"` // tensor or layer
	TensorSplit []float64  `json:"tensor_split,omitempty"`
	WeightsMB   int64      `json:"weights_mb"`
}

type PoolPeer struct {
	Rank    int    `json:"rank"`
	Address string `json:"address"`
}

// RuntimeArchive is one upstream runtime archive in Roundhouse's cache.
type RuntimeArchive struct {
	Source string `json:"source"`
	SHA256 string `json:"sha256"`
}

type EventType string

const (
	EventDownloadProgress  EventType = "download_progress"
	EventRuntimeInstalled  EventType = "runtime_installed"
	EventLoaded            EventType = "loaded"
	EventReady             EventType = "ready"
	EventDraining          EventType = "draining"
	EventUnloaded          EventType = "unloaded"
	EventFailed            EventType = "failed"
	EventPlacementRejected EventType = "placement_rejected"
	EventPlacementApplied  EventType = "placement_applied"
	EventFilesDeleted      EventType = "files_deleted"
	EventDeleteSkipped     EventType = "delete_skipped"
	// EventSpeculationDisabled: vLLM failed to start with speculative_config,
	// so the model runs without it (contract 1.21.0).
	EventSpeculationDisabled EventType = "speculation_disabled"
)

// SpeculativeConfig is a placement's speculative decoding (contract 1.21.0).
type SpeculativeConfig struct {
	Method               string `json:"method"` // mtp
	NumSpeculativeTokens int    `json:"num_speculative_tokens"`
}

type Event struct {
	Type             EventType   `json:"type"`
	At               time.Time   `json:"at"`
	Model            string      `json:"model,omitempty"`
	Runtime          RuntimeName `json:"runtime,omitempty"`
	PlacementVersion int64       `json:"placement_version,omitempty"`
	BytesDone        int64       `json:"bytes_done,omitempty"`
	BytesTotal       int64       `json:"bytes_total,omitempty"`
	TokensPerSecond  float64     `json:"tokens_per_second,omitempty"`
	FreedMB          int64       `json:"freed_mb,omitempty"`
	Detail           string      `json:"detail,omitempty"`
	TenderVersion    string      `json:"tender_version,omitempty"`
	UpdateResult     string      `json:"update_result,omitempty"`
}

// UpdateResult values on a failed Tender update event.
const (
	UpdateRolledBack = "rolled_back"
	UpdateRejected   = "rejected"
	UpdateRetrying   = "retrying"
)

type EventBatch struct {
	Events []Event `json:"events"`
}

// InferenceClaims are the claims of the Roundhouse-signed JWT on inference calls.
type InferenceClaims struct {
	Issuer   string `json:"iss"`
	Audience string `json:"aud"`
	Expires  int64  `json:"exp"`
	IssuedAt int64  `json:"iat"`
	ID       string `json:"jti"`
	Model    string `json:"model"`
	NoStore  bool   `json:"no_store,omitempty"`
}
