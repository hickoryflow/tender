// Package placement is the reconcile loop from docs/architecture.md. It makes
// the models on the node match the placement Roundhouse wants, one safe step at
// a time, reports an event for each step, and saves the applied placement to
// the state file so a restart brings the same models back.
//
// For each new placement it works out which models to add and remove, checks
// that the additions fit in memory and on disk (and otherwise rejects the
// placement and changes nothing), drains and unloads each removed model, then
// installs the runtime, downloads, loads, health-checks and measures each added
// model before reporting it ready.
package placement

import (
	"bufio"
	"bytes"
	"context"
	crand "crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"io"
	"log/slog"
	"mime/multipart"
	"net"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/state"
)

// Drainer stops new requests for a model and waits for running ones to end.
// The proxy implements it.
type Drainer interface {
	DrainModel(model string)
	ResumeModel(model string)
	Wait(ctx context.Context, model string) error
}

// Config configures a Loop. Every field but the durations, HTTP and Logger is
// required.
type Config struct {
	Adapters []runtime.Adapter
	Drainer  Drainer
	// Report receives each event. It must not block.
	Report func(contract.Event)
	// Resources reports the machine's memory and disk for the fit check.
	Resources func() Resources
	// DiskLimitMB caps the total size of model files; 0 means no cap.
	DiskLimitMB int64
	// Links lists the node's RDMA-backed links, which a pooled model's
	// address and interface must be on. Nil means none.
	Links func() []contract.Link
	// State is the loaded state file; the loop updates its Placement and
	// Models and saves it to StateFile after each applied placement.
	State     *state.State
	StateFile string
	// DrainTimeout is how long running requests may take to finish before a
	// removed model is unloaded anyway. Default 2 minutes.
	DrainTimeout time.Duration
	// HealthTimeout is how long a loaded model may take to become healthy.
	// Default 10 minutes, for large models.
	HealthTimeout time.Duration
	// HTTP sends the test prompt. Default: a client with a 2-minute timeout.
	HTTP   *http.Client
	Logger *slog.Logger
}

// Resources is what the fit check knows about the machine, in MB.
type Resources struct {
	MemTotalMB, MemFreeMB int64 // system memory; also the GPU's on Apple silicon and the DGX Spark
	GPUTotalMB, GPUFreeMB int64 // memory on discrete NVIDIA GPUs; 0 without one
	GPUShareMB            int64 // Apple silicon: how much unified memory the GPU may use; 0 elsewhere
	DiskFreeMB            int64
}

// Loop reconciles the node. Apply, Restore and UnloadAll run one at a time;
// the status methods are safe to call at any time.
type Loop struct {
	cfg      Config
	adapters map[contract.RuntimeName]runtime.Adapter
	busy     sync.Mutex // held by Apply, Restore and UnloadAll

	mu      sync.Mutex
	models  map[string]*model
	applied int64 // version of the last placement applied
	handled int64 // version of the last placement applied or rejected
	closed  bool  // set by UnloadAll; later placements are ignored

	pf prefetcher // contract 1.23.0, prefetch.go
}

type model struct {
	spec       contract.PlacedModel
	state      contract.ModelState
	tps        float64
	restarting bool  // a ready model whose runtime crashed and is coming back
	generated  int64 // completion tokens served since this load began
	slots      int   // requests the runtime runs at once; 0 when unknown
	fp4Path    string
	flashinfer *bool
	// speculating: the runtime started with the spec's speculative_config.
	// specOff: it failed to start with it and runs without it.
	speculating, specOff bool
}

// New returns a loop whose applied version is the one in the state file.
func New(cfg Config) *Loop {
	if cfg.DrainTimeout <= 0 {
		cfg.DrainTimeout = 2 * time.Minute
	}
	if cfg.HealthTimeout <= 0 {
		cfg.HealthTimeout = 10 * time.Minute
	}
	if cfg.HTTP == nil {
		cfg.HTTP = &http.Client{Timeout: 2 * time.Minute}
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.Default()
	}
	l := &Loop{cfg: cfg, adapters: map[contract.RuntimeName]runtime.Adapter{}, models: map[string]*model{}}
	l.pf.init()
	for _, a := range cfg.Adapters {
		l.adapters[a.Name()] = a
	}
	if p := cfg.State.Placement; p != nil {
		l.applied, l.handled = p.Version, p.Version
	}
	return l
}

// Applied is the version of the placement the node has applied, for the heartbeat.
func (l *Loop) Applied() int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.applied
}

// Handled is the version of the last placement applied or rejected. A
// heartbeat reply with another version means there is a placement to fetch.
func (l *Loop) Handled() int64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.handled
}

// Loaded lists the placed models and their state, for the heartbeat.
func (l *Loop) Loaded() []contract.LoadedModel {
	l.mu.Lock()
	out := []contract.LoadedModel{}
	var speculating []int
	for name, m := range l.models {
		if isWorker(m.spec) {
			continue // a worker serves no requests, so nothing may route to it
		}
		if m.speculating && m.state == contract.StateReady {
			speculating = append(speculating, len(out))
		}
		out = append(out, contract.LoadedModel{
			Model: name, Runtime: m.spec.Runtime, Context: m.spec.Context,
			TokensPerSecond: m.tps, State: m.state, GeneratedTokensTotal: m.generated, Slots: m.slots,
			FP4Path: m.fp4Path, FlashInfer: m.flashinfer,
		})
		switch {
		case m.specOff:
			out[len(out)-1].Speculation = "off"
		case m.speculating:
			out[len(out)-1].Speculation = "on"
		}
	}
	l.mu.Unlock()
	// The acceptance rate changes while the model serves, so it is read
	// from the runtime's log each time, outside the lock.
	for _, i := range speculating {
		if ar, ok := l.adapters[out[i].Runtime].(interface {
			AcceptanceRate(model string) (float64, bool)
		}); ok {
			if r, ok := ar.AcceptanceRate(out[i].Model); ok {
				out[i].SpeculativeAcceptanceRate = &r
			}
		}
	}
	slices.SortFunc(out, func(a, b contract.LoadedModel) int { return strings.Compare(a.Model, b.Model) })
	return out
}

// LiveOnly reports whether a placed speech model transcribes only through
// /v1/realtime, as its adapter says, for the proxy and the readiness check.
func (l *Loop) LiveOnly(name string) bool {
	l.mu.Lock()
	m := l.models[name]
	var ad runtime.Adapter
	if m != nil && m.spec.Task == contract.TaskTranscription {
		ad = l.adapters[m.spec.Runtime]
	}
	l.mu.Unlock()
	lo, ok := ad.(interface{ LiveOnly(model string) bool })
	return ok && lo.LiveOnly(name)
}

// AddGenerated counts completion tokens the proxy passed for a model. The
// count lives with the model's entry, so it starts from 0 when the model is
// loaded again, and survives a crash and restart of its runtime.
func (l *Loop) AddGenerated(name string, tokens int) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if m := l.models[name]; m != nil {
		m.generated += int64(tokens)
	}
}

// PoolRanks lists this node's ranks of pooled models, for the heartbeat. A
// head is waiting while its runtime waits for the other ranks to answer.
// PeerReachable says whether each peer's link address answered just now (see
// runtime.Reachable).
func (l *Loop) PoolRanks(ctx context.Context) []contract.PoolRank {
	type rank struct {
		r    contract.PoolRank
		pool *contract.Pool
	}
	var ranks []rank
	l.mu.Lock()
	for name, m := range l.models {
		p := m.spec.Pool
		if p == nil {
			continue
		}
		r := contract.PoolRank{Model: name, Runtime: m.spec.Runtime, Role: p.Role, Rank: p.Rank}
		switch m.state {
		case contract.StateFailed:
			r.State = "failed"
		case contract.StateLoading:
			r.State = "loading"
			if w, ok := l.adapters[m.spec.Runtime].(interface{ Waiting(string) bool }); ok && w.Waiting(name) {
				r.State = "waiting"
			}
		default: // ready, or draining before it unloads
			r.State = "ready"
		}
		ranks = append(ranks, rank{r, p})
	}
	l.mu.Unlock()
	var wg sync.WaitGroup
	for i := range ranks {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ok := true
			for _, peer := range ranks[i].pool.Peers {
				ok = ok && runtime.Reachable(ctx, ranks[i].pool.Address, peer.Address)
			}
			ranks[i].r.PeerReachable = &ok
		}()
	}
	wg.Wait()
	out := []contract.PoolRank{}
	for _, r := range ranks {
		out = append(out, r.r)
	}
	slices.SortFunc(out, func(a, b contract.PoolRank) int { return strings.Compare(a.Model, b.Model) })
	return out
}

// isWorker reports whether m is a pool rank other than the head, which
// serves no requests and runs no test prompt.
func isWorker(m contract.PlacedModel) bool {
	return m.Pool != nil && m.Pool.Role == contract.PoolWorker
}

// noDownload reports whether m's rank skips the download: a llama.cpp worker
// gets its tensors from the head over the link.
func noDownload(m contract.PlacedModel) bool {
	return isWorker(m) && m.Runtime == contract.LlamaCpp
}

// Endpoint is the proxy's lookup: the local base URL of a model that is ready
// or draining. A draining model stays routable so the proxy can answer 503
// for it while its running requests finish.
func (l *Loop) Endpoint(name string) (string, contract.RuntimeName, string, bool) {
	l.mu.Lock()
	m := l.models[name]
	ok := m != nil && (m.state == contract.StateReady || m.state == contract.StateDraining) && !isWorker(m.spec)
	var ad runtime.Adapter
	task := ""
	if ok {
		ad, task = l.adapters[m.spec.Runtime], m.spec.Task
	}
	l.mu.Unlock()
	if ad == nil {
		return "", "", "", false
	}
	base, ok := ad.Endpoint(name)
	return base, ad.Name(), task, ok
}

// ModelCrashed records that a model's runtime process exited and is being
// restarted. A ready model goes back to loading, so the proxy and Roundhouse
// stop routing to it until ModelRestarted finds it healthy again.
func (l *Loop) ModelCrashed(name, detail string) {
	l.mu.Lock()
	m := l.models[name]
	if m == nil || m.state == contract.StateFailed || m.state == contract.StateDraining {
		l.mu.Unlock()
		return
	}
	if m.state == contract.StateReady {
		m.state, m.restarting = contract.StateLoading, true
	}
	rt := m.spec.Runtime
	l.mu.Unlock()
	l.cfg.Logger.Warn("placement: runtime crashed; restarting", "model", name, "detail", detail)
	l.report(contract.Event{Type: contract.EventFailed, Model: name, Runtime: rt, Detail: detail})
}

// ModelRestarted records that a crashed model's runtime process is running
// again. In the background it waits for the model to pass its health check,
// then reports it ready. A model that never becomes healthy is marked failed.
// It does nothing for a model that was still loading when it crashed, since
// the placement loop is already waiting for that one.
func (l *Loop) ModelRestarted(name string) {
	l.mu.Lock()
	m := l.models[name]
	if m == nil || !m.restarting {
		l.mu.Unlock()
		return
	}
	ad := l.adapters[m.spec.Runtime]
	l.mu.Unlock()
	go func() {
		err := l.waitHealthy(context.Background(), ad, name)
		l.mu.Lock()
		cur := l.models[name] == m && m.restarting && m.state == contract.StateLoading
		if cur && err == nil {
			m.state, m.restarting = contract.StateReady, false
		}
		spec, tps := m.spec, m.tps
		l.mu.Unlock()
		switch {
		case !cur:
		case err == nil:
			l.cfg.Logger.Info("placement: ready again after a runtime crash", "model", name)
			if !isWorker(spec) { // only a pool's head reports ready
				l.report(contract.Event{Type: contract.EventReady, Model: name, Runtime: spec.Runtime, TokensPerSecond: tps})
			}
		default:
			l.ModelFailed(name, "not healthy after a runtime restart: "+err.Error())
			_ = ad.Unload(context.Background(), name)
		}
	}()
}

// ModelFailed marks a model failed after its runtime gave up restarting it.
// It stays failed until the placement changes.
func (l *Loop) ModelFailed(name, detail string) {
	l.mu.Lock()
	m := l.models[name]
	if m == nil || m.state == contract.StateFailed {
		l.mu.Unlock()
		return
	}
	m.state, m.tps, m.restarting = contract.StateFailed, 0, false
	rt := m.spec.Runtime
	l.mu.Unlock()
	l.cfg.Logger.Error("placement: model failed", "model", name, "detail", detail)
	l.report(contract.Event{Type: contract.EventFailed, Model: name, Runtime: rt, Detail: detail})
}

// Apply makes the node match p. A placement that does not fit is reported as
// rejected and changes nothing. A model that fails to come up is reported and
// marked failed; the rest of the placement still applies. Apply returns an
// error only when ctx ends or the state file cannot be saved.
func (l *Loop) Apply(ctx context.Context, p contract.Placement) error {
	return l.apply(ctx, p, true)
}

// Restore brings back the placement saved in the state file, as after a
// restart or reboot. It skips the fit check: the models fitted when they were
// applied, and runtimes a previous Tender left running already use memory.
func (l *Loop) Restore(ctx context.Context) error {
	if l.cfg.State.Paused {
		l.mu.Lock()
		l.closed = true
		l.mu.Unlock()
		return nil
	}
	if l.cfg.State.Placement == nil {
		return nil
	}
	return l.apply(ctx, *l.cfg.State.Placement, false)
}

// UnloadAll drains and unloads every model and ignores later placements, for
// `tender drain` and `tender leave`. The saved placement stays in the state
// file, so Reopen can bring it back.
func (l *Loop) UnloadAll(ctx context.Context) error {
	l.busy.Lock()
	defer l.busy.Unlock()
	l.mu.Lock()
	l.closed = true
	names := make([]string, 0, len(l.models))
	for name := range l.models {
		names = append(names, name)
	}
	l.mu.Unlock()
	slices.Sort(names)
	for _, name := range names {
		if err := l.remove(ctx, name); err != nil {
			return err
		}
	}
	return nil
}

// Pause is UnloadAll for `tender pause`, saved in the state file first so the
// node stays paused across restarts until Reopen.
func (l *Loop) Pause(ctx context.Context) error {
	if err := l.setPaused(true); err != nil {
		return err
	}
	return l.UnloadAll(ctx)
}

// Reopen undoes UnloadAll and Pause: it takes placements again and brings
// back the saved one. A placement ignored while closed was never handled, so
// the next heartbeat fetches it.
func (l *Loop) Reopen(ctx context.Context) error {
	if err := l.setPaused(false); err != nil {
		return err
	}
	l.mu.Lock()
	l.closed = false
	l.mu.Unlock()
	return l.Restore(ctx)
}

func (l *Loop) setPaused(paused bool) error {
	l.busy.Lock()
	defer l.busy.Unlock()
	if l.cfg.State.Paused == paused {
		return nil
	}
	l.cfg.State.Paused = paused
	if err := state.Save(l.cfg.StateFile, l.cfg.State); err != nil {
		return fmt.Errorf("placement: saving state: %w", err)
	}
	return nil
}

func (l *Loop) apply(ctx context.Context, p contract.Placement, check bool) error {
	l.busy.Lock()
	defer l.busy.Unlock()
	l.mu.Lock()
	if l.closed {
		l.mu.Unlock()
		return nil
	}
	cur := map[string]model{}
	for name, m := range l.models {
		cur[name] = *m
	}
	l.mu.Unlock()

	// A failed model is removed and added again, so a new placement retries
	// it. So is one running without the speculation it was placed with.
	want := map[string]contract.PlacedModel{}
	var add []contract.PlacedModel
	for _, m := range p.Models {
		if _, dup := want[m.Model]; dup {
			continue
		}
		want[m.Model] = m
		if c, ok := cur[m.Model]; !ok || c.state == contract.StateFailed || c.specOff || !same(c.spec, m) {
			add = append(add, m)
		}
	}
	var remove []string
	for name, c := range cur {
		if w, ok := want[name]; !ok || c.state == contract.StateFailed || c.specOff || !same(c.spec, w) {
			remove = append(remove, name)
		}
	}
	slices.Sort(remove)

	if check {
		if reason, about := l.fit(ctx, add, remove, cur, p.ReserveMB); reason != "" {
			l.cfg.Logger.Warn("placement: rejected", "version", p.Version, "reason", reason, "model", about)
			l.report(contract.Event{Type: contract.EventPlacementRejected, PlacementVersion: p.Version, Model: about, Detail: reason})
			l.mu.Lock()
			l.handled = p.Version
			l.mu.Unlock()
			return nil
		}
	}
	l.cfg.Logger.Info("placement: applying", "version", p.Version, "add", len(add), "remove", len(remove))
	for _, name := range remove {
		if err := l.remove(ctx, name); err != nil {
			return err
		}
	}
	for _, m := range add {
		if err := l.add(ctx, m); err != nil {
			return err
		}
	}
	l.exclusive(func() { l.deleteFiles(p) })
	l.clearPoolCaches(p)

	saved := contract.Placement{Version: p.Version, Models: slices.Clone(p.Models)}
	l.cfg.State.Placement = &saved
	l.cfg.State.Models = l.inventory(ctx)
	if err := state.Save(l.cfg.StateFile, l.cfg.State); err != nil {
		return fmt.Errorf("placement: saving state: %w", err)
	}
	l.mu.Lock()
	l.applied, l.handled = p.Version, p.Version
	l.mu.Unlock()
	l.report(contract.Event{Type: contract.EventPlacementApplied, PlacementVersion: p.Version})
	l.cfg.Logger.Info("placement: applied", "version", p.Version)
	return nil
}

// progressGate spaces out download_progress events: one per 1% of the file
// (per 256 MB when the size is unknown) and at least 2 seconds apart, so a
// slow download still moves and a fast one sends at most 100. The first call
// and the end of the file always pass.
type progressGate struct {
	step int64
	at   time.Time
	sent bool
}

func (g *progressGate) pass(done, total int64, now time.Time) bool {
	step := done >> 28
	if total > 0 {
		step = done * 100 / total
	}
	end := total > 0 && done >= total
	if g.sent && !(end && g.step != step) && (step == g.step || now.Sub(g.at) < 2*time.Second) {
		return false
	}
	g.step, g.at, g.sent = step, now, true
	return true
}

// same reports whether a running model can stay as it is under the new spec.
// Source is a short-lived link that changes on every fetch, so it is ignored.
func same(a, b contract.PlacedModel) bool {
	return a.Runtime == b.Runtime && a.RuntimeVersion == b.RuntimeVersion &&
		strings.EqualFold(a.SHA256, b.SHA256) && a.Context == b.Context &&
		a.ReasoningParser == b.ReasoningParser && reflect.DeepEqual(a.Pool, b.Pool) &&
		a.TokenizerMode == b.TokenizerMode && a.Tokenizer == b.Tokenizer && strings.EqualFold(a.TokenizerSHA256, b.TokenizerSHA256) &&
		a.ToolCallParser == b.ToolCallParser && reflect.DeepEqual(a.SpeculativeConfig, b.SpeculativeConfig) && a.KVCacheDType == b.KVCacheDType &&
		reflect.DeepEqual(a.Flare, b.Flare) &&
		// vLLM's --gpu-memory-utilization and flare's --memory-limit come
		// from memory_mb; llama.cpp and MLX don't use it, so they keep running.
		(a.MemoryMB == b.MemoryMB || a.Runtime != contract.VLLM && a.Runtime != contract.Flare)
}

// memNeedMB is the memory a model needs: its MemoryMB, but never less than its
// weights plus 10%, since a model whose files can't fit in memory can't load
// whatever memory figure it was given. A pool rank holds only its part of the
// weights, and MemoryMB is its share.
//
// A flare core's files include Engram and PLE tables that stay on disk, so
// alone on a node it needs just its MemoryMB; a pooled rank's WeightsMB are
// its resident weights either way.
func memNeedMB(m contract.PlacedModel) int64 {
	w := m.SizeMB
	switch {
	case m.Pool != nil:
		w = m.Pool.WeightsMB
	case m.Runtime == contract.Flare:
		w = 0
	}
	return max(m.MemoryMB, w+w/10)
}

// checkPool returns why this node can't run its rank of a pooled model, or
// "". The address and interface must be on one of the node's RDMA-backed
// links, so a pool never binds to the LAN.
func checkPool(m contract.PlacedModel, links []contract.Link) string {
	p := m.Pool
	bad := func(why string, args ...any) string {
		return fmt.Sprintf("model %s: pool %s", m.Model, fmt.Sprintf(why, args...))
	}
	switch {
	case p.Rank < 0 || p.Rank >= p.Ranks:
		return bad("rank %d is not below ranks %d", p.Rank, p.Ranks)
	case (p.Rank == 0) != (p.Role == contract.PoolHead) || (p.Role != contract.PoolHead && p.Role != contract.PoolWorker):
		return bad("role %q doesn't match rank %d; the head is rank 0 and only rank 0", p.Role, p.Rank)
	case p.TensorSplit != nil && len(p.TensorSplit) != p.Ranks:
		return bad("tensor_split has %d entries for %d ranks", len(p.TensorSplit), p.Ranks)
	}
	seen := map[int]bool{p.Rank: true}
	for _, peer := range p.Peers {
		if peer.Rank < 0 || peer.Rank >= p.Ranks || seen[peer.Rank] {
			return bad("peers must name each other rank once, but name rank %d again or out of range", peer.Rank)
		}
		seen[peer.Rank] = true
	}
	if len(p.Peers) != p.Ranks-1 {
		return bad("names %d peers for %d ranks", len(p.Peers), p.Ranks)
	}
	addrOK, ifaceOK := false, p.Interface == ""
	for _, ln := range links {
		if a, _, ok := strings.Cut(ln.Address, "/"); ok && a == p.Address {
			addrOK = true
		}
		ifaceOK = ifaceOK || ln.Interface == p.Interface
	}
	if !addrOK || !ifaceOK {
		return bad("address %s or interface %q is not on one of this node's RDMA-backed links", p.Address, p.Interface)
	}
	return ""
}

// fit returns why the additions do not fit, and the model it is about when it
// is about one, or "" when they fit. Memory is checked twice:
//
//   - Models together may use at most a budget: the machine's model memory
//     (discrete GPU memory on an NVIDIA card, otherwise system memory, and on
//     Apple silicon no more than the GPU's share) less reserveMB, which the
//     admin keeps for other work.
//   - The additions must fit in what is free now (on the GPU with a discrete
//     card), plus what removed models free, so a load never runs into
//     memory other programs hold.
//
// Removed models' files stay on disk.
func (l *Loop) fit(ctx context.Context, add []contract.PlacedModel, remove []string, cur map[string]model, reserveMB int64) (reason, about string) {
	if len(add) == 0 {
		return "", ""
	}
	var links []contract.Link
	if l.cfg.Links != nil {
		links = l.cfg.Links()
	}
	for _, m := range add {
		if m.Flare != nil && m.Runtime != contract.Flare {
			return fmt.Sprintf("model %s has flare settings but runs on %s", m.Model, m.Runtime), m.Model
		}
		if task := map[contract.RuntimeName]string{contract.VLLM: contract.TaskTranscription, contract.ONNX: contract.TaskFaces}[m.Runtime]; m.Task != "" && (m.Task != task || m.Pool != nil) {
			return fmt.Sprintf("model %s has task %q, which Tender serves only as transcription on vllm or faces on onnx, without a pool", m.Model, m.Task), m.Model
		}
		if m.Runtime == contract.ONNX && m.Task != contract.TaskFaces {
			return fmt.Sprintf("model %s runs on onnx, which serves only task faces", m.Model), m.Model
		}
		if m.Pool != nil && m.Runtime == contract.MLX {
			return fmt.Sprintf("model %s is pooled across nodes on %s, which pools only llamacpp, vllm and flare", m.Model, m.Runtime), m.Model
		}
		if m.Pool != nil {
			if reason := checkPool(m, links); reason != "" {
				return reason, m.Model
			}
		}
		if l.adapters[m.Runtime] == nil {
			return fmt.Sprintf("model %s needs runtime %s, which this node does not support", m.Model, m.Runtime), m.Model
		}
		if c, ok := l.adapters[m.Runtime].(interface {
			CheckModel(contract.PlacedModel) error
		}); ok {
			if err := c.CheckModel(m); err != nil {
				return err.Error(), m.Model
			}
		}
	}
	if len(add) == 1 {
		about = add[0].Model
	}
	res := l.cfg.Resources()
	var needMem, kept, freed int64
	for _, m := range add {
		needMem += memNeedMB(m)
	}
	for name, c := range cur {
		switch {
		case c.state == contract.StateFailed:
		case slices.Contains(remove, name):
			freed += memNeedMB(c.spec)
		default:
			kept += memNeedMB(c.spec)
		}
	}
	total, free, what := res.MemTotalMB, res.MemFreeMB, "system memory"
	if res.GPUTotalMB > 0 {
		total, free, what = res.GPUTotalMB, res.GPUFreeMB, "GPU memory"
	}
	budget := total - reserveMB
	if res.GPUShareMB > 0 {
		// The reserve comes off all memory; the GPU's share caps what is left.
		budget = min(res.GPUShareMB, budget)
	}
	if kept+needMem > budget {
		return fmt.Sprintf("needs %d MB of memory; models may use %d MB (%d MB of %s less %d MB reserved, at most %d MB for the GPU), and models that stay loaded need %d MB of it", needMem, max(budget, 0), total, what, reserveMB, max(res.GPUShareMB, budget), kept), about
	}
	if needMem > free+freed {
		return fmt.Sprintf("needs %d MB of memory; %d MB of %s is free now and %d MB would be freed", needMem, free, what, freed), about
	}
	var needDisk, usedDisk int64
	files := map[string]runtime.ModelFile{}
	for _, ad := range l.adapters {
		list, _ := ad.ListModels(ctx)
		for _, f := range list {
			files[f.Model] = f
			usedDisk += f.Bytes >> 20
		}
	}
	for _, m := range add {
		switch f, ok := files[m.Model]; {
		case noDownload(m):
			needDisk += m.Pool.WeightsMB // the worker's tensor cache
		case !ok || !strings.EqualFold(f.SHA256, m.SHA256):
			needDisk += m.SizeMB
		}
	}
	if needDisk > res.DiskFreeMB {
		return fmt.Sprintf("needs %d MB of disk for downloads and pool tensor caches; %d MB is free", needDisk, res.DiskFreeMB), about
	}
	if l.cfg.DiskLimitMB > 0 && usedDisk+needDisk > l.cfg.DiskLimitMB {
		return fmt.Sprintf("needs %d MB of disk for downloads and pool tensor caches; models already use %d MB of the %d MB limit", needDisk, usedDisk, l.cfg.DiskLimitMB), about
	}
	return "", ""
}

// remove drains a model, waits up to DrainTimeout for its running requests,
// then unloads it. It returns an error only when ctx ends.
func (l *Loop) remove(ctx context.Context, name string) error {
	l.mu.Lock()
	m := l.models[name]
	spec, wasFailed := m.spec, m.state == contract.StateFailed
	m.state = contract.StateDraining
	l.mu.Unlock()

	if !wasFailed {
		l.report(contract.Event{Type: contract.EventDraining, Model: name, Runtime: spec.Runtime})
		l.cfg.Drainer.DrainModel(name)
		wctx, cancel := context.WithTimeout(ctx, l.cfg.DrainTimeout)
		err := l.cfg.Drainer.Wait(wctx, name)
		cancel()
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err != nil {
			l.cfg.Logger.Warn("placement: drain time limit reached, unloading with requests running", "model", name, "limit", l.cfg.DrainTimeout)
		}
	}
	defer l.cfg.Drainer.ResumeModel(name)
	if ad := l.adapters[spec.Runtime]; ad != nil {
		if err := ad.Unload(ctx, name); err != nil {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			l.mu.Lock()
			m.state = contract.StateFailed
			l.mu.Unlock()
			l.report(contract.Event{Type: contract.EventFailed, Model: name, Runtime: spec.Runtime, Detail: "unload: " + err.Error()})
			return nil
		}
	}
	l.mu.Lock()
	delete(l.models, name)
	l.mu.Unlock()
	l.report(contract.Event{Type: contract.EventUnloaded, Model: name, Runtime: spec.Runtime})
	l.cfg.Logger.Info("placement: unloaded", "model", name)
	return nil
}

// add brings one model up. A failure is reported and leaves the model marked
// failed; add returns an error only when ctx ends.
func (l *Loop) add(ctx context.Context, m contract.PlacedModel) error {
	l.mu.Lock()
	l.models[m.Model] = &model{spec: m, state: contract.StateLoading}
	l.mu.Unlock()
	err := l.bringUp(ctx, m)
	retried := false
	if err != nil && ctx.Err() == nil && m.SpeculativeConfig != nil {
		// Speculation is an optimization, so a model that fails to start
		// with it tries once without it. Only when that start succeeds is
		// speculation to blame: then it stays off until the next placement
		// version, which reloads the model to try it again (apply). When it
		// fails too, the model fails with the first error, as without the
		// retry.
		retried = true
		if ad := l.adapters[m.Runtime]; ad != nil {
			_ = ad.Unload(context.Background(), m.Model)
		}
		l.cfg.Logger.Warn("placement: start with speculation failed, trying without", "model", m.Model, "error", err)
		l.mu.Lock()
		l.models[m.Model].state = contract.StateLoading
		l.mu.Unlock()
		plain := m
		plain.SpeculativeConfig = nil
		perr := l.bringUp(ctx, plain)
		if perr == nil {
			l.mu.Lock()
			l.models[m.Model].specOff = true
			l.mu.Unlock()
			sc := m.SpeculativeConfig
			detail := fmt.Sprintf("vLLM failed to start with speculative_config %s %d, and started without it, so speculation is off until the next placement version: %v",
				sc.Method, sc.NumSpeculativeTokens, err)
			if r := []rune(detail); len(r) > 1500 {
				detail = string(r[:1500]) + "…"
			}
			l.cfg.Logger.Warn("placement: speculation disabled", "model", m.Model, "error", err)
			l.report(contract.Event{Type: contract.EventSpeculationDisabled, Model: m.Model, Runtime: m.Runtime, Detail: detail})
			return nil
		}
		l.cfg.Logger.Warn("placement: start without speculation failed too", "model", m.Model, "error", perr)
	}
	if err == nil {
		return nil
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	l.mu.Lock()
	mm := l.models[m.Model]
	// The runtime gave up while loading and reported it, unless the retry
	// without speculation ran: then the model's error is the first start's.
	already := mm.state == contract.StateFailed && !retried
	mm.state = contract.StateFailed
	l.mu.Unlock()
	if !already {
		l.cfg.Logger.Error("placement: model failed", "model", m.Model, "error", err)
		l.report(contract.Event{Type: contract.EventFailed, Model: m.Model, Runtime: m.Runtime, Detail: err.Error()})
	}
	if ad := l.adapters[m.Runtime]; ad != nil {
		_ = ad.Unload(context.Background(), m.Model)
	}
	return nil
}

func (l *Loop) bringUp(ctx context.Context, m contract.PlacedModel) error {
	ad := l.adapters[m.Runtime]
	if ad == nil {
		return fmt.Errorf("runtime %s is not supported on this node", m.Runtime)
	}
	inst, ok, err := ad.Detect(ctx)
	if err != nil {
		return fmt.Errorf("detecting %s: %w", m.Runtime, err)
	}
	if !ok || inst.Version != m.RuntimeVersion {
		sources := m.RuntimeSources
		if len(sources) == 0 && m.RuntimeSource != "" {
			// A Roundhouse on a contract before 1.7.0 sends one package.
			sources = []contract.RuntimeArchive{{Source: m.RuntimeSource, SHA256: m.RuntimeSHA256}}
		}
		if err := ad.Install(ctx, m.RuntimeVersion, sources); err != nil {
			return fmt.Errorf("installing %s %s: %w", m.Runtime, m.RuntimeVersion, err)
		}
		l.report(contract.Event{Type: contract.EventRuntimeInstalled, Runtime: m.Runtime, Detail: m.RuntimeVersion})
	}

	// A placement download goes before any prefetch, and a prefetch of the
	// same model resumes as this download.
	l.exclusive(func() {
		if !noDownload(m) && !l.onDisk(ctx, ad, m) {
			var gate progressGate
			err = ad.Download(ctx, m, func(done, total int64) {
				if gate.pass(done, total, time.Now()) {
					l.report(contract.Event{Type: contract.EventDownloadProgress, Model: m.Model, Runtime: m.Runtime, BytesDone: done, BytesTotal: total})
				}
			})
		}
	})
	if err != nil {
		return fmt.Errorf("downloading: %w", err)
	}

	logPath, logStart := runtimeLog(ad, m.Model)
	lctx, cancel := ctx, context.CancelFunc(func() {})
	if m.Pool != nil {
		// A pool head waits for the other ranks first, up to the health timeout.
		lctx, cancel = context.WithTimeout(ctx, l.cfg.HealthTimeout)
	}
	err = ad.Load(lctx, m)
	cancel()
	if err != nil {
		return fmt.Errorf("loading: %w", err)
	}
	l.report(contract.Event{Type: contract.EventLoaded, Model: m.Model, Runtime: m.Runtime})
	if err := l.waitHealthy(ctx, ad, m.Model); err != nil {
		return withLogTail(err, logPath, logStart)
	}
	if isWorker(m) {
		// A worker serves the head, not requests: it never runs the test
		// prompt or reports ready.
		l.mu.Lock()
		l.models[m.Model].state = contract.StateReady
		l.mu.Unlock()
		l.cfg.Logger.Info("placement: pool worker running", "model", m.Model, "rank", m.Pool.Rank)
		return nil
	}
	tps, err := l.testPrompt(ctx, ad, m)
	if err != nil {
		return withLogTail(err, logPath, logStart)
	}
	slots := 0
	if s, ok := ad.(interface {
		Slots(ctx context.Context, m contract.PlacedModel) (int, bool)
	}); ok {
		if n, ok := s.Slots(ctx, m); ok {
			slots = n
		}
	}
	fp4Path, flashinfer := "", (*bool)(nil)
	if ri, ok := ad.(interface {
		RuntimeInfo(model string) (string, *bool)
	}); ok {
		fp4Path, flashinfer = ri.RuntimeInfo(m.Model)
	}
	l.mu.Lock()
	mm := l.models[m.Model]
	mm.state, mm.tps, mm.slots = contract.StateReady, tps, slots
	mm.fp4Path, mm.flashinfer, mm.speculating = fp4Path, flashinfer, m.SpeculativeConfig != nil
	l.mu.Unlock()
	l.report(contract.Event{Type: contract.EventReady, Model: m.Model, Runtime: m.Runtime, TokensPerSecond: tps})
	l.cfg.Logger.Info("placement: ready", "model", m.Model, "tokens_per_second", tps)
	return nil
}

func (l *Loop) onDisk(ctx context.Context, ad runtime.Adapter, m contract.PlacedModel) bool {
	list, err := ad.ListModels(ctx)
	if err != nil {
		return false
	}
	return slices.ContainsFunc(list, func(f runtime.ModelFile) bool {
		return f.Model == m.Model && strings.EqualFold(f.SHA256, m.SHA256)
	})
}

// waitHealthy polls the model's health check until it passes, the model is
// marked failed (its runtime gave up restarting) or HealthTimeout passes.
func (l *Loop) waitHealthy(ctx context.Context, ad runtime.Adapter, name string) error {
	deadline := time.Now().Add(l.cfg.HealthTimeout)
	for {
		l.mu.Lock()
		m := l.models[name]
		failed := m == nil || m.state == contract.StateFailed
		l.mu.Unlock()
		if failed {
			return fmt.Errorf("runtime failed while loading")
		}
		err := ad.Health(ctx, name)
		if err == nil {
			return nil
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("not healthy after %v: %w", l.cfg.HealthTimeout, err)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(250 * time.Millisecond):
		}
	}
}

// testPrompt sends one short chat completion straight to the runtime and
// returns tokens per second. It prefers the generation rate llama.cpp reports
// in timings, which leaves out prompt processing, and otherwise divides the
// completion tokens by the wall time. Nothing from the reply is logged.
// An embedding model cannot generate text, so it gets one tiny embeddings
// request instead, a speech-to-text model one second of silence, and a face
// model one blank image; all report 0 tokens per second.
func (l *Loop) testPrompt(ctx context.Context, ad runtime.Adapter, m contract.PlacedModel) (float64, error) {
	name := m.Model
	base, ok := ad.Endpoint(name)
	if !ok {
		return 0, fmt.Errorf("test prompt: model has no endpoint")
	}
	if m.Task == contract.TaskFaces {
		return 0, l.testFaces(ctx, base, name)
	}
	if m.Task == contract.TaskTranscription {
		if l.LiveOnly(name) {
			return 0, testRealtime(ctx, base, name)
		}
		return 0, l.testTranscription(ctx, base, name)
	}
	if e, ok := ad.(interface{ Embedding(model string) bool }); ok && e.Embedding(name) {
		return 0, l.testEmbedding(ctx, base, name)
	}
	body, _ := json.Marshal(map[string]any{
		"model":      name,
		"messages":   []map[string]string{{"role": "user", "content": "Count from 1 to 20."}},
		"max_tokens": 32,
		"stream":     false,
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		return 0, err
	}
	req.Header.Set("Content-Type", "application/json")
	start := time.Now()
	resp, err := l.cfg.HTTP.Do(req)
	if err != nil {
		return 0, fmt.Errorf("test prompt: %w", err)
	}
	defer resp.Body.Close()
	var out struct {
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
		Timings struct {
			PredictedPerSecond float64 `json:"predicted_per_second"`
		} `json:"timings"`
	}
	err = json.NewDecoder(resp.Body).Decode(&out)
	elapsed := time.Since(start)
	if resp.StatusCode == http.StatusNotFound && ad.Name() == contract.MLX {
		// mlx_lm.server loads the model on the first request and answers 404
		// when it can't.
		return 0, fmt.Errorf("test prompt: mlx_lm could not load the model (404 on /v1/chat/completions)")
	}
	if resp.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("test prompt: runtime replied %s", resp.Status)
	}
	if err != nil {
		return 0, fmt.Errorf("test prompt: reply is not JSON")
	}
	if out.Timings.PredictedPerSecond > 0 {
		return out.Timings.PredictedPerSecond, nil
	}
	if out.Usage.CompletionTokens > 0 && elapsed > 0 {
		return float64(out.Usage.CompletionTokens) / elapsed.Seconds(), nil
	}
	return 0, fmt.Errorf("test prompt: runtime generated no tokens")
}

// testEmbedding sends one tiny embeddings request straight to the runtime and
// checks that it returns a vector.
func (l *Loop) testEmbedding(ctx context.Context, base, name string) error {
	body, _ := json.Marshal(map[string]any{"model": name, "input": "hello"})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/embeddings", bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := l.cfg.HTTP.Do(req)
	if err != nil {
		return fmt.Errorf("test embedding: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("test embedding: runtime replied %s", resp.Status)
	}
	var out struct {
		Data []struct {
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Data) == 0 || len(out.Data[0].Embedding) == 0 {
		return fmt.Errorf("test embedding: reply holds no embedding")
	}
	return nil
}

// testRealtime runs one /v1/realtime session straight to the runtime, the
// way a live client does: session.update, commit, one second of 16 kHz
// silence, then the final commit. It passes once transcription.done arrives
// and fails on an error event, a closed connection or after two minutes.
func testRealtime(ctx context.Context, base, name string) error {
	u, err := url.Parse(base)
	if err != nil {
		return err
	}
	var d net.Dialer
	conn, err := d.DialContext(ctx, "tcp", u.Host)
	if err != nil {
		return fmt.Errorf("test realtime: %w", err)
	}
	defer conn.Close()
	deadline := time.Now().Add(2 * time.Minute)
	if dl, ok := ctx.Deadline(); ok && dl.Before(deadline) {
		deadline = dl
	}
	conn.SetDeadline(deadline)
	stop := context.AfterFunc(ctx, func() { conn.Close() })
	defer stop()

	key := make([]byte, 16)
	crand.Read(key)
	fmt.Fprintf(conn, "GET /v1/realtime HTTP/1.1\r\nHost: %s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n",
		u.Host, base64.StdEncoding.EncodeToString(key))
	br := bufio.NewReader(conn)
	resp, err := http.ReadResponse(br, nil)
	if err != nil {
		return fmt.Errorf("test realtime: %w", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusSwitchingProtocols {
		return fmt.Errorf("test realtime: runtime replied %s to the upgrade", resp.Status)
	}
	send := func(v any) error {
		b, _ := json.Marshal(v)
		return writeFrame(conn, b)
	}
	pcm := make([]byte, 16000*2)
	for _, ev := range []any{
		map[string]any{"type": "session.update", "model": name},
		map[string]any{"type": "input_audio_buffer.commit"},
		map[string]any{"type": "input_audio_buffer.append", "audio": base64.StdEncoding.EncodeToString(pcm)},
		map[string]any{"type": "input_audio_buffer.commit", "final": true},
	} {
		if err := send(ev); err != nil {
			return fmt.Errorf("test realtime: %w", err)
		}
	}
	for {
		op, msg, err := readFrame(br)
		if err != nil {
			return fmt.Errorf("test realtime: no transcription.done: %w", err)
		}
		if op == 8 {
			return fmt.Errorf("test realtime: runtime closed the session before transcription.done")
		}
		if op != 1 {
			continue
		}
		var ev struct {
			Type  string          `json:"type"`
			Error json.RawMessage `json:"error"`
		}
		json.Unmarshal(msg, &ev)
		switch ev.Type {
		case "transcription.done":
			return nil
		case "error":
			return fmt.Errorf("test realtime: runtime error %s", ev.Error)
		}
	}
}

// writeFrame writes one masked WebSocket text frame, as a client must.
func writeFrame(w io.Writer, payload []byte) error {
	hdr := []byte{0x81}
	switch n := len(payload); {
	case n < 126:
		hdr = append(hdr, 0x80|byte(n))
	case n <= 0xffff:
		hdr = append(hdr, 0x80|126, byte(n>>8), byte(n))
	default:
		hdr = binary.BigEndian.AppendUint64(append(hdr, 0x80|127), uint64(n))
	}
	mask := make([]byte, 4)
	crand.Read(mask)
	masked := make([]byte, len(payload))
	for i, c := range payload {
		masked[i] = c ^ mask[i%4]
	}
	_, err := w.Write(append(append(hdr, mask...), masked...))
	return err
}

// readFrame reads one WebSocket message from the server, joining
// continuation frames, and returns its opcode and payload. Messages over
// 1 MB are refused.
func readFrame(r *bufio.Reader) (byte, []byte, error) {
	var op byte
	var msg []byte
	for {
		var h [2]byte
		if _, err := io.ReadFull(r, h[:]); err != nil {
			return 0, nil, err
		}
		n := uint64(h[1] & 0x7f)
		switch n {
		case 126:
			var b [2]byte
			if _, err := io.ReadFull(r, b[:]); err != nil {
				return 0, nil, err
			}
			n = uint64(binary.BigEndian.Uint16(b[:]))
		case 127:
			var b [8]byte
			if _, err := io.ReadFull(r, b[:]); err != nil {
				return 0, nil, err
			}
			n = binary.BigEndian.Uint64(b[:])
		}
		var mask [4]byte
		if h[1]&0x80 != 0 {
			if _, err := io.ReadFull(r, mask[:]); err != nil {
				return 0, nil, err
			}
		}
		if n > 1<<20 || uint64(len(msg))+n > 1<<20 {
			return 0, nil, fmt.Errorf("websocket message over 1 MB")
		}
		p := make([]byte, n)
		if _, err := io.ReadFull(r, p); err != nil {
			return 0, nil, err
		}
		if h[1]&0x80 != 0 {
			for i := range p {
				p[i] ^= mask[i%4]
			}
		}
		if o := h[0] & 0x0f; o != 0 {
			op = o
		}
		msg = append(msg, p...)
		if h[0]&0x80 != 0 {
			return op, msg, nil
		}
	}
}

// testTranscription sends one second of 16 kHz silence as a WAV file straight
// to the runtime's /v1/audio/transcriptions and checks that the reply has a
// text field. Silence may transcribe to "", which counts.
func (l *Loop) testTranscription(ctx context.Context, base, name string) error {
	const rate, size = 16000, 16000 * 2 // one second of mono 16-bit samples
	wav := make([]byte, 44+size)
	le := binary.LittleEndian
	copy(wav[0:], "RIFF")
	le.PutUint32(wav[4:], 36+size)
	copy(wav[8:], "WAVEfmt ")
	le.PutUint32(wav[16:], 16)
	le.PutUint16(wav[20:], 1) // PCM
	le.PutUint16(wav[22:], 1) // mono
	le.PutUint32(wav[24:], rate)
	le.PutUint32(wav[28:], rate*2)
	le.PutUint16(wav[32:], 2)
	le.PutUint16(wav[34:], 16)
	copy(wav[36:], "data")
	le.PutUint32(wav[40:], size)
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	mw.WriteField("model", name)
	fw, _ := mw.CreateFormFile("file", "silence.wav")
	fw.Write(wav)
	mw.Close()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/audio/transcriptions", &body)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	resp, err := l.cfg.HTTP.Do(req)
	if err != nil {
		return fmt.Errorf("test transcription: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("test transcription: runtime replied %s", resp.Status)
	}
	var out struct {
		Text *string `json:"text"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.Text == nil {
		return fmt.Errorf("test transcription: reply holds no text")
	}
	return nil
}

// testFaces sends one blank 64x64 PNG straight to a face model's runtime,
// which must answer with no faces.
func (l *Loop) testFaces(ctx context.Context, base, name string) error {
	var img bytes.Buffer
	png.Encode(&img, image.NewGray(image.Rect(0, 0, 64, 64)))
	var body bytes.Buffer
	mw := multipart.NewWriter(&body)
	mw.WriteField("model", name)
	fw, _ := mw.CreateFormFile("image", "blank.png")
	fw.Write(img.Bytes())
	mw.Close()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/faces", &body)
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	resp, err := l.cfg.HTTP.Do(req)
	if err != nil {
		return fmt.Errorf("test faces: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("test faces: runtime replied %s", resp.Status)
	}
	var out struct {
		Faces *[]json.RawMessage `json:"faces"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.Faces == nil || len(*out.Faces) != 0 {
		return fmt.Errorf("test faces: reply to a blank image is not an empty faces list")
	}
	return nil
}

// inventory lists the model files on disk across runtimes, for the state file.
func (l *Loop) inventory(ctx context.Context) []state.Model {
	out := []state.Model{}
	for _, ad := range l.adapters {
		list, err := ad.ListModels(ctx)
		if err != nil {
			continue
		}
		for _, f := range list {
			out = append(out, state.Model{Model: f.Model, Runtime: ad.Name(), Path: f.Path, SHA256: f.SHA256, Bytes: f.Bytes})
		}
	}
	slices.SortFunc(out, func(a, b state.Model) int { return strings.Compare(a.Model, b.Model) })
	return out
}

func (l *Loop) report(e contract.Event) {
	e.At = time.Now().UTC()
	l.cfg.Report(e)
}

// runtimeLog returns the adapter's log file for model and its current size,
// so a failure reports only what this load wrote. path is "" when the adapter
// has no log file.
func runtimeLog(ad runtime.Adapter, model string) (path string, start int64) {
	lf, ok := ad.(interface{ LogFile(model string) string })
	if !ok {
		return "", 0
	}
	path = lf.LogFile(model)
	if fi, err := os.Stat(path); err == nil {
		start = fi.Size()
	}
	return path, start
}

// withLogTail adds the last lines the runtime wrote since start to err, so a
// failure says why. Only output from this load is read: the runtime has had
// no traffic but Tender's fixed test request, so no prompt or reply content.
func withLogTail(err error, path string, start int64) error {
	if path == "" {
		return err
	}
	f, ferr := os.Open(path)
	if ferr != nil {
		return err
	}
	defer f.Close()
	if fi, serr := f.Stat(); serr == nil && fi.Size() < start {
		start = 0 // the log was replaced
	}
	if fi, serr := f.Stat(); serr == nil && fi.Size()-start > 64<<10 {
		start = fi.Size() - 64<<10
	}
	b, rerr := io.ReadAll(io.NewSectionReader(f, start, 64<<10))
	if rerr != nil {
		return err
	}
	var lines []string
	for _, line := range strings.Split(string(b), "\n") {
		if line = strings.TrimSpace(line); line != "" {
			lines = append(lines, line)
		}
	}
	lines = lines[max(len(lines)-8, 0):]
	if len(lines) == 0 {
		return err
	}
	for i, line := range lines {
		if r := []rune(line); len(r) > 200 {
			lines[i] = string(r[:200]) + "…"
		}
	}
	return fmt.Errorf("%w; runtime log: %s", err, strings.Join(lines, " | "))
}

// clearPoolCaches deletes each runtime's pool tensor cache when p places no
// worker rank on that runtime, so the cache never outlives the pool.
func (l *Loop) clearPoolCaches(p contract.Placement) {
	for _, ad := range l.cfg.Adapters {
		c, ok := ad.(interface{ ClearPoolCache() error })
		if !ok || slices.ContainsFunc(p.Models, func(m contract.PlacedModel) bool { return m.Runtime == ad.Name() && isWorker(m) }) {
			continue
		}
		if err := c.ClearPoolCache(); err != nil {
			l.cfg.Logger.Warn("placement: clearing the pool tensor cache", "runtime", ad.Name(), "error", err)
		}
	}
}

// deleteFiles deletes the files of each model p.DeleteFiles names, after the
// placement's removals have unloaded them. A model that is placed, or still
// loaded or draining, keeps its files and gets a delete_skipped event. A name
// with nothing on disk is ignored, so Roundhouse can repeat a name until the
// heartbeat stops listing it.
func (l *Loop) deleteFiles(p contract.Placement) {
	placed := map[string]bool{}
	for _, m := range p.Models {
		placed[m.Model] = true
	}
	for _, name := range p.DeleteFiles {
		l.mu.Lock()
		m := l.models[name]
		l.mu.Unlock()
		why := ""
		switch {
		case placed[name]:
			why = "the placement still lists it"
		case m != nil && m.state == contract.StateDraining:
			why = "it is draining"
		case m != nil:
			why = "it is loaded"
		}
		if why != "" {
			l.report(contract.Event{Type: contract.EventDeleteSkipped, PlacementVersion: p.Version, Model: name, Detail: "kept its files: " + why})
			continue
		}
		var freed int64
		var found bool
		var err error
		for _, ad := range l.cfg.Adapters {
			d, ok := ad.(interface {
				DeleteModel(model string) (int64, bool, error)
			})
			if !ok {
				continue
			}
			n, f, derr := d.DeleteModel(name)
			freed, found = freed+n, found || f
			if derr != nil {
				err = derr
				break
			}
		}
		switch {
		case err != nil:
			l.cfg.Logger.Warn("placement: deleting model files", "model", name, "error", err)
			l.report(contract.Event{Type: contract.EventDeleteSkipped, PlacementVersion: p.Version, Model: name, Detail: "deleting its files: " + err.Error()})
		case found:
			mb := (freed + 1<<20 - 1) >> 20
			l.cfg.Logger.Info("placement: deleted model files", "model", name, "freed_mb", mb)
			l.report(contract.Event{Type: contract.EventFilesDeleted, PlacementVersion: p.Version, Model: name, FreedMB: mb})
		}
	}
}
