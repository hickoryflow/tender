// Package runtimetest provides a fake runtime.Adapter for tests. Each loaded
// model is a real HTTP server on 127.0.0.1 that answers OpenAI-style chat
// completions, so a test can send requests through the proxy to it.
package runtimetest

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/runtime"
)

// Fake is an in-memory runtime. Its zero value is not usable; call New.
type Fake struct {
	name contract.RuntimeName

	mu        sync.Mutex
	installed string // installed runtime version, "" when none
	disk      map[string]runtime.ModelFile
	servers   map[string]*httptest.Server
	calls     []string // "install vX", "download m", "load m", "unload m"
	gate      chan struct{}
	inflight  map[string]int

	// RefuseSpeculation makes Load fail for a model placed with a
	// speculative_config, like vLLM without a usable draft.
	RefuseSpeculation bool
}

// New returns a fake runtime named name with nothing installed or on disk.
func New(name contract.RuntimeName) *Fake {
	return &Fake{
		name:     name,
		disk:     map[string]runtime.ModelFile{},
		servers:  map[string]*httptest.Server{},
		inflight: map[string]int{},
	}
}

// Reboot returns a new fake with the same installed runtime and files on disk
// but no models loaded, as after a machine restart.
func (f *Fake) Reboot() *Fake {
	f.mu.Lock()
	defer f.mu.Unlock()
	g := New(f.name)
	g.installed = f.installed
	for k, v := range f.disk {
		g.disk[k] = v
	}
	return g
}

// Close stops every model server.
func (f *Fake) Close() {
	f.mu.Lock()
	defer f.mu.Unlock()
	for m, s := range f.servers {
		s.Close()
		delete(f.servers, m)
	}
}

// Hold makes chat requests block once their headers are sent, until Release.
func (f *Fake) Hold() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.gate = make(chan struct{})
}

// Release lets held requests finish.
func (f *Fake) Release() {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.gate != nil {
		close(f.gate)
		f.gate = nil
	}
}

// Calls returns the operations that changed something, in order, such as
// "download m", "load m", "unload m", "request-done m".
func (f *Fake) Calls() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.calls...)
}

// InFlight is the number of chat requests model is serving right now.
func (f *Fake) InFlight(model string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.inflight[model]
}

// Loaded reports whether model's server is running.
func (f *Fake) Loaded(model string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.servers[model] != nil
}

func (f *Fake) Name() contract.RuntimeName { return f.name }

// DeleteModel removes the model from the fake disk.
func (f *Fake) DeleteModel(model string) (int64, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	mf, ok := f.disk[model]
	delete(f.disk, model)
	if ok {
		f.calls = append(f.calls, "delete "+model)
	}
	return mf.Bytes, ok, nil
}

func (f *Fake) Install(ctx context.Context, version string, sources []contract.RuntimeArchive) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.installed = version
	f.calls = append(f.calls, "install "+version)
	return nil
}

func (f *Fake) Detect(ctx context.Context) (runtime.Install, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.installed == "" {
		return runtime.Install{}, false, nil
	}
	return runtime.Install{Version: f.installed, Dir: "/fake/" + f.installed}, true, nil
}

func (f *Fake) ListModels(ctx context.Context) ([]runtime.ModelFile, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]runtime.ModelFile, 0, len(f.disk))
	for _, m := range f.disk {
		out = append(out, m)
	}
	return out, nil
}

func (f *Fake) Download(ctx context.Context, m contract.PlacedModel, progress runtime.Progress) error {
	total := m.SizeMB << 20
	if progress != nil {
		progress(total/2, total)
		progress(total, total)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	f.disk[m.Model] = runtime.ModelFile{Model: m.Model, Path: "/fake/models/" + m.Model, SHA256: m.SHA256, Bytes: total}
	f.calls = append(f.calls, "download "+m.Model)
	return nil
}

func (f *Fake) Load(ctx context.Context, m contract.PlacedModel) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.servers[m.Model] != nil {
		return nil
	}
	if f.RefuseSpeculation && m.SpeculativeConfig != nil {
		f.calls = append(f.calls, "refuse "+m.Model)
		return fmt.Errorf("fake: %s has no draft head", m.Model)
	}
	// A llama.cpp pool worker gets its tensors from the head, not the disk.
	if _, ok := f.disk[m.Model]; !ok && (m.Pool == nil || m.Pool.Role != contract.PoolWorker) {
		return fmt.Errorf("fake: %s is not on disk", m.Model)
	}
	f.servers[m.Model] = httptest.NewServer(f.handler(m.Model))
	f.calls = append(f.calls, "load "+m.Model)
	return nil
}

func (f *Fake) Unload(ctx context.Context, model string) error {
	f.mu.Lock()
	s := f.servers[model]
	delete(f.servers, model)
	if s != nil {
		f.calls = append(f.calls, "unload "+model)
	}
	f.mu.Unlock()
	if s != nil {
		s.Close()
	}
	return nil
}

func (f *Fake) Health(ctx context.Context, model string) error {
	if !f.Loaded(model) {
		return fmt.Errorf("fake: %s is not loaded", model)
	}
	return nil
}

func (f *Fake) Endpoint(model string) (string, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if s := f.servers[model]; s != nil {
		return s.URL, true
	}
	return "", false
}

// ClearPoolCache records that the loop cleared the pool tensor cache.
func (f *Fake) ClearPoolCache() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, "clear-pool-cache")
	return nil
}

// Embedding reports models named embed* as embedding models.
func (f *Fake) Embedding(model string) bool { return strings.HasPrefix(model, "embed") }

// handler answers /v1/chat/completions for model: a stream of three chunks
// when "stream" is true, otherwise one JSON reply with usage and llama.cpp's
// timings. An embedding model answers /v1/embeddings only, and chat with a
// 500, as llama-server does.
func (f *Fake) handler(model string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if f.Embedding(model) {
			if r.URL.Path != "/v1/embeddings" {
				http.Error(w, "the current context does not support logits computation", http.StatusInternalServerError)
				return
			}
			fmt.Fprintf(w, `{"model":%q,"data":[{"embedding":[0.1,0.2]}]}`, model)
			return
		}
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		var req struct {
			Stream bool `json:"stream"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		f.mu.Lock()
		f.inflight[model]++
		gate := f.gate
		f.mu.Unlock()
		defer func() {
			f.mu.Lock()
			f.inflight[model]--
			f.calls = append(f.calls, "request-done "+model)
			f.mu.Unlock()
		}()
		if !req.Stream {
			if gate != nil {
				<-gate
			}
			w.Header().Set("Content-Type", "application/json")
			fmt.Fprintf(w, `{"model":%q,"choices":[{"message":{"role":"assistant","content":"1 2 3"}}],"usage":{"completion_tokens":32},"timings":{"predicted_per_second":42.5}}`, model)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprintf(w, "data: {\"model\":%q,\"choices\":[{\"delta\":{\"content\":\"one\"}}]}\n\n", model)
		w.(http.Flusher).Flush()
		if gate != nil {
			<-gate
		}
		fmt.Fprintf(w, "data: {\"model\":%q,\"choices\":[{\"delta\":{\"content\":\"two\"}}]}\n\n", model)
		fmt.Fprint(w, "data: [DONE]\n\n")
	})
}
