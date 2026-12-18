// Package runtime defines the adapter every model runtime sits behind, so the
// placement loop never knows which runtime it drives. Each runtime lives in its
// own subpackage (llamacpp, vllm, mlx) and runs one server process per placed
// model, bound to localhost on a port the adapter chooses.
package runtime

import (
	"context"

	"github.com/hickoryflow/tender/internal/contract"
)

// Install describes a runtime found on the node.
type Install struct {
	Version string
	Dir     string
}

// ModelFile is a model present on disk.
type ModelFile struct {
	Model  string
	Path   string
	SHA256 string
	Bytes  int64
}

// Progress receives download progress in bytes.
type Progress func(done, total int64)

// Adapter has the eight operations from docs/architecture/overview.md. Every method must
// be safe to call again after a crash or restart: Load on a model that is
// already loaded and healthy returns nil, and Unload on a model that is not
// loaded returns nil.
type Adapter interface {
	Name() contract.RuntimeName

	// Install installs the pinned runtime version into its own directory.
	// When sources (signed cache links to the upstream archives) are given,
	// it downloads them instead, and only when their hashes are exactly the
	// set this build pins. It reports a clear error when GPU drivers the
	// runtime needs are missing.
	Install(ctx context.Context, version string, sources []contract.RuntimeArchive) error
	// Detect reports the installed runtime, or ok=false when none is installed.
	Detect(ctx context.Context) (inst Install, ok bool, err error)
	// ListModels lists the models on disk that this runtime can load.
	ListModels(ctx context.Context) ([]ModelFile, error)
	// Download fetches m.Source into the model directory, resuming a partial
	// file and verifying m.SHA256 before returning.
	Download(ctx context.Context, m contract.PlacedModel, progress Progress) error
	// Load starts the model's server process with request logging off and
	// returns once it is listening. It does not wait for Health.
	Load(ctx context.Context, m contract.PlacedModel) error
	// Unload stops the model's server process. Draining is the caller's job.
	Unload(ctx context.Context, model string) error
	// Health returns nil when the model answers on its local endpoint.
	Health(ctx context.Context, model string) error
	// Endpoint returns the model's local OpenAI-compatible base URL, such as
	// http://127.0.0.1:41001, or ok=false when it is not loaded.
	Endpoint(model string) (baseURL string, ok bool)
}
