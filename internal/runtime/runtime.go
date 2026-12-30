// Package runtime defines the adapter every model runtime sits behind, so the
// placement loop never knows which runtime it drives. Each runtime lives in its
// own subpackage (llamacpp, vllm, mlx) and runs one server process per placed
// model, bound to localhost on a port the adapter chooses. The one exception
// is a pooled model's traffic between nodes, which binds only to the
// placement's address on the direct link.
package runtime

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"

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

// DeleteModelFiles deletes every file model may have in the model directory
// dir, in any runtime's layout: a GGUF file, a model or split directory, their
// .sha256 markers, and partial downloads and unpacks. It returns the bytes it
// freed and whether anything was there; a model with nothing on disk is not an
// error, so a repeated call does nothing. A name that could reach outside dir
// is refused.
func DeleteModelFiles(dir, model string) (freed int64, found bool, err error) {
	for _, seg := range strings.Split(model, "/") {
		if seg == "" || strings.HasPrefix(seg, ".") || strings.ContainsAny(seg, `\:`) {
			return 0, false, fmt.Errorf("bad model name %q", model)
		}
	}
	base := strings.ReplaceAll(model, "/", "--")
	dl := filepath.Join(dir, ".downloads")
	tok := filepath.Join(dir, ".tokenizers") // pyrt.TokenizersDir, contract 1.18.0
	paths := []string{
		filepath.Join(dir, base+".gguf"), filepath.Join(dir, base+".gguf.sha256"), filepath.Join(dir, base+".gguf.part"),
		filepath.Join(dir, base+".gguf.part.pieces"),
		filepath.Join(dir, base), filepath.Join(dir, base+".sha256"), filepath.Join(dir, ".tmp-"+base),
		filepath.Join(dl, base+".gguf.tar"), filepath.Join(dl, base+".gguf.tar.part"), filepath.Join(dl, base+".gguf.tar.part.pieces"),
		filepath.Join(dl, base+".tar"), filepath.Join(dl, base+".tar.part"), filepath.Join(dl, base+".tar.part.pieces"),
		filepath.Join(tok, base), filepath.Join(tok, base+".sha256"), filepath.Join(tok, ".tmp-"+base),
		filepath.Join(dl, base+".tokenizer.tar"), filepath.Join(dl, base+".tokenizer.tar.part"), filepath.Join(dl, base+".tokenizer.tar.part.pieces"),
	}
	for _, p := range paths {
		if parent := filepath.Dir(p); parent != filepath.Clean(dir) && parent != filepath.Clean(dl) && parent != filepath.Clean(tok) {
			return 0, false, fmt.Errorf("bad model name %q", model)
		}
	}
	for _, p := range paths {
		if _, err := os.Lstat(p); err != nil {
			continue
		}
		found = true
		// WalkDir does not follow symlinks, so only files under dir count.
		filepath.WalkDir(p, func(_ string, d fs.DirEntry, err error) error {
			if err == nil && d.Type().IsRegular() {
				if fi, err := d.Info(); err == nil {
					freed += fi.Size()
				}
			}
			return nil
		})
		if err := os.RemoveAll(p); err != nil {
			return freed, found, err
		}
	}
	return freed, found, nil
}

// DeletePartialFiles deletes model's partial downloads and unpacks in the
// model directory dir, in any runtime's layout, and leaves its complete
// files, of whichever version, alone (contract 1.23.0's prefetch).
func DeletePartialFiles(dir, model string) error {
	for _, seg := range strings.Split(model, "/") {
		if seg == "" || strings.HasPrefix(seg, ".") || strings.ContainsAny(seg, `\:`) {
			return fmt.Errorf("bad model name %q", model)
		}
	}
	base := strings.ReplaceAll(model, "/", "--")
	dl := filepath.Join(dir, ".downloads")
	var paths []string
	for _, p := range []string{filepath.Join(dir, base+".gguf"), filepath.Join(dl, base+".gguf.tar"), filepath.Join(dl, base+".tar")} {
		paths = append(paths, p+".part", p+".part.pieces")
	}
	// A complete archive in .downloads waits only to be unpacked.
	paths = append(paths, filepath.Join(dl, base+".gguf.tar"), filepath.Join(dl, base+".tar"), filepath.Join(dir, ".tmp-"+base))
	for _, p := range paths {
		if parent := filepath.Dir(p); parent != filepath.Clean(dir) && parent != filepath.Clean(dl) {
			return fmt.Errorf("bad model name %q", model)
		}
		if err := os.RemoveAll(p); err != nil {
			return err
		}
	}
	return nil
}

// Reachable reports whether peer answers from the local link address. It
// opens a TCP connection to port 9 (discard), which nothing on a pool member
// serves: a refusal comes from the peer, so it proves the peer is up and
// reachable over the link, while a timeout or unreachable route means it
// isn't. It never touches a runtime's port, since ggml-rpc-server serves one
// client at a time.
func Reachable(ctx context.Context, local, peer string) bool {
	d := net.Dialer{Timeout: 2 * time.Second}
	if ip := net.ParseIP(local); ip != nil {
		d.LocalAddr = &net.TCPAddr{IP: ip}
	}
	c, err := d.DialContext(ctx, "tcp", net.JoinHostPort(peer, "9"))
	if err == nil {
		c.Close()
		return true
	}
	return errors.Is(err, syscall.ECONNREFUSED)
}
