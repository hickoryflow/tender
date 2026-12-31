// Package node runs a joined Tender node: the heartbeat loop, the inference
// proxy, the placement loop and a local control socket for the tender command.
//
// The node keeps serving its last placement while Roundhouse is unreachable:
// the placement loop restores it from the state file at start, the proxy checks
// tokens with the stored Roundhouse key, and events wait in a queue until
// Roundhouse answers again.
package node

import (
	"context"
	"crypto/ed25519"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/control"
	"github.com/hickoryflow/tender/internal/placement"
	"github.com/hickoryflow/tender/internal/proxy"
	"github.com/hickoryflow/tender/internal/runtime"
	"github.com/hickoryflow/tender/internal/state"
	"github.com/hickoryflow/tender/internal/update"
)

// DefaultInterval is the heartbeat period from docs/decisions.md.
const DefaultInterval = 10 * time.Second

// maxQueuedEvents bounds the events kept while Roundhouse is unreachable.
const maxQueuedEvents = 1000

// updateRetry is how long the node waits before it tries a failed update
// again, or sends the final result of a refused one again.
const updateRetry = 10 * time.Minute

// maxDetail is the longest event detail Roundhouse accepts, in characters.
const maxDetail = 2000

// ErrUpdated is what Run returns after it installed a new Tender binary. The
// caller exits non-zero so the service manager starts the new binary.
var ErrUpdated = errors.New("node: updated; restart to run the new binary")

// Config configures a Node.
type Config struct {
	Client        *control.Client // with NodeID set
	RoundhouseKey ed25519.PublicKey
	Adapters      []runtime.Adapter
	// Rewrite is passed to proxy.Config.Rewrite, such as
	// mlx.Adapter.RewriteRequest.
	Rewrite       func(model string, body map[string]json.RawMessage)
	State         *state.State
	StateFile     string
	TenderVersion string

	// Listen is the proxy's address, used when ProxyListener is nil.
	Listen        string
	ProxyListener net.Listener
	// StatusSocket serves GET /status to any local user, for `tender status`.
	// ControlSocket serves every control route and is root-only. Empty for none.
	StatusSocket  string
	ControlSocket string

	// Hardware reports the machine; it also feeds the placement fit check.
	Hardware    func() contract.Hardware
	DiskLimitMB int64

	// Updater, when set, applies the Tender updates heartbeat replies ask for.
	Updater *update.Updater

	Interval      time.Duration // default DefaultInterval
	DrainTimeout  time.Duration // see placement.Config
	HealthTimeout time.Duration
	Logger        *slog.Logger
}

// Node is one running node.
type Node struct {
	cfg    Config
	log    *slog.Logger
	proxy  *proxy.Proxy
	loop   *placement.Loop
	cpu    cpuSampler
	wanted chan int64
	kick   chan struct{}
	done   chan struct{} // closed after an update is installed, to end Run

	upMu     sync.Mutex
	updating bool
	upLastAt map[string]time.Time // when each version last failed or had its final result sent

	evMu    sync.Mutex
	events  []contract.Event
	sending int // events at the front of events that eventSender is posting

	stMu      sync.Mutex
	lastOK    time.Time
	lastError string
}

// Status is what the control socket's GET /status returns.
type Status struct {
	NodeID           string                 `json:"node_id"`
	Connected        bool                   `json:"connected"`
	LastHeartbeat    time.Time              `json:"last_heartbeat,omitzero"`
	LastError        string                 `json:"last_error,omitempty"`
	PlacementVersion int64                  `json:"placement_version"`
	Models           []contract.LoadedModel `json:"models"`
	PoolRanks        []contract.PoolRank    `json:"pool_ranks,omitempty"`
	QueueDepth       int                    `json:"queue_depth"`
	Draining         bool                   `json:"draining"`
}

// New builds a node from cfg.
func New(cfg Config) *Node {
	if cfg.Interval <= 0 {
		cfg.Interval = DefaultInterval
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.Default()
	}
	n := &Node{
		cfg:      cfg,
		log:      cfg.Logger,
		wanted:   make(chan int64, 1),
		kick:     make(chan struct{}, 1),
		done:     make(chan struct{}),
		upLastAt: map[string]time.Time{},
	}
	n.loop = placement.New(placement.Config{
		Adapters: cfg.Adapters,
		Drainer:  proxyDrainer{n},
		Report:   n.report,
		Resources: func() placement.Resources {
			hw := cfg.Hardware()
			r := placement.Resources{
				MemTotalMB: hw.MemoryTotalMB, MemFreeMB: hw.MemoryFreeMB,
				GPUTotalMB: hw.GPUMemoryTotalMB, GPUFreeMB: hw.GPUMemoryFreeMB,
				DiskFreeMB: hw.DiskFreeMB,
			}
			// On Apple silicon only the GPU's share of unified memory
			// holds models.
			if hw.Accelerator == "apple" {
				r.GPUShareMB = AppleGPUShareMB(hw.MemoryTotalMB)
			}
			return r
		},
		DiskLimitMB:   cfg.DiskLimitMB,
		Links:         func() []contract.Link { return ReadLinks("/sys") },
		State:         cfg.State,
		StateFile:     cfg.StateFile,
		DrainTimeout:  cfg.DrainTimeout,
		HealthTimeout: cfg.HealthTimeout,
		Logger:        cfg.Logger,
	})
	n.proxy = proxy.New(proxy.Config{
		NodeID:        cfg.Client.NodeID,
		RoundhouseKey: cfg.RoundhouseKey,
		Lookup:        n.loop.Endpoint,
		Rewrite:       cfg.Rewrite,
		Generated:     n.loop.AddGenerated,
		LiveOnly:      n.loop.LiveOnly,
		Logger:        cfg.Logger,
	})
	if cfg.State.Paused {
		n.proxy.Drain() // `tender pause` holds across restarts
	}
	return n
}

// proxyDrainer lets the placement loop be built before the proxy it drains.
type proxyDrainer struct{ n *Node }

func (d proxyDrainer) DrainModel(m string)                      { d.n.proxy.DrainModel(m) }
func (d proxyDrainer) ResumeModel(m string)                     { d.n.proxy.ResumeModel(m) }
func (d proxyDrainer) Wait(ctx context.Context, m string) error { return d.n.proxy.Wait(ctx, m) }

// ModelCrashed reports that a model's runtime process exited and is being
// restarted; the model takes no requests until ModelRestarted finds it
// healthy. ModelFailed marks a model failed, such as after its runtime process
// crashed too often, until the placement changes. None of them block.
func (n *Node) ModelCrashed(model, detail string) { n.loop.ModelCrashed(model, detail) }
func (n *Node) ModelRestarted(model string)       { n.loop.ModelRestarted(model) }
func (n *Node) ModelFailed(model, detail string)  { n.loop.ModelFailed(model, detail) }

// Run serves until ctx ends, then stops the proxy and returns nil, or
// ErrUpdated after it installed a new Tender binary. Runtime processes keep
// running; the caller detaches them for the next Tender.
func (n *Node) Run(ctx context.Context) error {
	if n.cfg.Updater != nil {
		n.cfg.Updater.Resume()
	}
	ln := n.cfg.ProxyListener
	if ln == nil {
		var err error
		if ln, err = net.Listen("tcp", n.cfg.Listen); err != nil {
			return err
		}
	}
	srv := &http.Server{Handler: n.proxy, ReadHeaderTimeout: 10 * time.Second}
	go srv.Serve(ln)
	n.log.Info("node: proxy listening", "addr", ln.Addr().String(), "node_id", n.cfg.Client.NodeID)

	var sockets []*http.Server
	for _, sock := range []struct {
		path string
		mode os.FileMode
		h    http.Handler
	}{{n.cfg.StatusSocket, 0o666, n.statusHandler()}, {n.cfg.ControlSocket, 0o600, n.controlHandler()}} {
		if sock.path == "" {
			continue
		}
		os.Remove(sock.path)
		l, err := net.Listen("unix", sock.path)
		if err != nil {
			srv.Close()
			return err
		}
		os.Chmod(sock.path, sock.mode)
		hs := &http.Server{Handler: sock.h, ReadHeaderTimeout: 10 * time.Second}
		go hs.Serve(l)
		sockets = append(sockets, hs)
		defer os.Remove(sock.path)
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var wg sync.WaitGroup
	wg.Add(3)
	go func() { defer wg.Done(); n.loop.RunPrefetch(ctx) }()
	go func() { defer wg.Done(); n.placementWorker(ctx) }()
	go func() { defer wg.Done(); n.eventSender(ctx) }()

	t := time.NewTicker(n.cfg.Interval)
	defer t.Stop()
	updated := false
	for {
		n.heartbeat(ctx, &wg)
		select {
		case <-t.C:
			continue
		case <-ctx.Done():
		case <-n.done:
			updated = true
		}
		break
	}
	cancel()

	n.log.Info("node: stopping")
	sctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	if err := srv.Shutdown(sctx); err != nil {
		srv.Close()
	}
	for _, hs := range sockets {
		hs.Close()
	}
	wg.Wait()
	if updated {
		n.flushEvents()
		return ErrUpdated
	}
	return nil
}

// placementWorker restores the saved placement, then applies each new
// placement the heartbeat announces, one at a time.
func (n *Node) placementWorker(ctx context.Context) {
	if err := n.loop.Restore(ctx); err != nil && ctx.Err() == nil {
		n.log.Error("node: restoring placement", "error", err)
	}
	for {
		select {
		case <-ctx.Done():
			return
		case v := <-n.wanted:
			if v == n.loop.Handled() {
				continue
			}
			fctx, cancel := context.WithTimeout(ctx, 30*time.Second)
			p, err := n.cfg.Client.Placement(fctx)
			cancel()
			if err != nil {
				n.log.Warn("node: fetching placement", "error", err)
				continue // the next heartbeat asks again
			}
			if err := n.loop.Apply(ctx, p); err != nil && ctx.Err() == nil {
				n.log.Error("node: applying placement", "version", p.Version, "error", err)
			}
		}
	}
}

func (n *Node) heartbeat(ctx context.Context, wg *sync.WaitGroup) {
	hb := contract.Heartbeat{
		TenderVersion:    n.cfg.TenderVersion,
		ContractVersion:  contract.ContractVersion,
		Hardware:         n.cfg.Hardware(),
		ModelsLoaded:     n.loop.Loaded(),
		QueueDepth:       n.proxy.QueueDepth(),
		PlacementVersion: n.loop.Applied(),
		Draining:         n.proxy.Draining(),
		Links:            ReadLinks("/sys"),
		PoolRanks:        n.loop.PoolRanks(ctx),
	}
	hb.Hardware.CPUPercent = n.cpu.percent(ctx)
	hb.Hardware.DiskLimitMB = n.cfg.DiskLimitMB
	hb.Prefetch = n.loop.PrefetchStatus(ctx)
	for i := range hb.ModelsLoaded {
		hb.ModelsLoaded[i].InFlight = n.proxy.ModelQueueDepth(hb.ModelsLoaded[i].Model)
	}
	failed := map[contract.RuntimeName]bool{}
	for _, m := range hb.ModelsLoaded {
		if m.State == contract.StateFailed {
			failed[m.Runtime] = true
		}
	}
	for _, ad := range n.cfg.Adapters {
		if inst, ok, err := ad.Detect(ctx); err == nil && ok {
			hb.Runtimes = append(hb.Runtimes, contract.RuntimeStatus{Name: ad.Name(), Version: inst.Version, Healthy: !failed[ad.Name()]})
		}
		if files, err := ad.ListModels(ctx); err == nil {
			for _, f := range files {
				hb.ModelsOnDisk = append(hb.ModelsOnDisk, f.Model)
				hb.ModelFiles = append(hb.ModelFiles, contract.ModelFile{
					Model: f.Model, Runtime: ad.Name(), SHA256: strings.ToLower(f.SHA256), SizeMB: (f.Bytes + 1<<20 - 1) >> 20,
				})
			}
		}
	}
	slices.Sort(hb.ModelsOnDisk)
	slices.SortFunc(hb.ModelFiles, func(a, b contract.ModelFile) int { return strings.Compare(a.Model, b.Model) })

	hctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	reply, err := n.cfg.Client.Heartbeat(hctx, hb)
	cancel()
	n.stMu.Lock()
	wasOK := n.lastError == ""
	if err != nil {
		n.lastError = err.Error()
	} else {
		n.lastError, n.lastOK = "", time.Now()
	}
	n.stMu.Unlock()
	if err != nil {
		var se *control.StatusError
		switch {
		case !wasOK || ctx.Err() != nil:
		case errors.As(err, &se) && se.Status == http.StatusUnauthorized:
			n.log.Warn("node: Roundhouse refuses this node's key, as after a revoke or with a wrong clock; serving the last placement", "error", err)
		default:
			n.log.Warn("node: Roundhouse unreachable; serving the last placement", "error", err)
		}
		return
	}
	if !wasOK {
		n.log.Info("node: Roundhouse reachable again")
	}
	n.kickEvents()
	n.loop.SetPrefetch(reply.Prefetch)
	if n.cfg.Updater != nil {
		n.cfg.Updater.Healthy()
		n.maybeUpdate(ctx, wg, reply)
	}
	if reply.PlacementVersion != n.loop.Handled() {
		select {
		case <-n.wanted: // replace an older version not yet picked up
		default:
		}
		n.wanted <- reply.PlacementVersion
	}
}

// maybeUpdate starts an update in the background when the reply wants
// another Tender version that this node has not refused and has not just
// failed to fetch. While the reply still offers a version this node rolled
// back or rejected, Roundhouse has not heard the final result, which may have
// been lost with the in-memory event queue, so it sends that again.
func (n *Node) maybeUpdate(ctx context.Context, wg *sync.WaitGroup, reply contract.HeartbeatReply) {
	v, upd := reply.TenderVersionWanted, reply.TenderUpdate
	if v == "" || v == n.cfg.TenderVersion || upd == nil {
		return
	}
	n.upMu.Lock()
	defer n.upMu.Unlock()
	if n.updating || time.Since(n.upLastAt[v]) < updateRetry {
		return
	}
	if e, ok := n.cfg.Updater.Blocked(v); ok {
		n.upLastAt[v] = time.Now()
		n.log.Warn("node: Roundhouse still offers a refused update; reporting why", "version", v, "result", e.UpdateResult)
		n.report(e)
		return
	}
	n.updating = true
	wg.Add(1)
	go func() {
		defer wg.Done()
		err := n.update(ctx, v, *upd)
		n.upMu.Lock()
		n.updating = false
		if err != nil {
			n.upLastAt[v] = time.Now()
		}
		n.upMu.Unlock()
		if err != nil && ctx.Err() == nil {
			n.log.Error("node: update failed; keeping this version", "version", v, "error", err)
			e, final := n.cfg.Updater.Blocked(v)
			if !final {
				e = contract.Event{Type: contract.EventFailed, At: time.Now().UTC(), Detail: fmt.Sprintf("Tender update to %s: %v", v, err),
					TenderVersion: v, UpdateResult: contract.UpdateRetrying}
			}
			n.report(e)
		}
	}()
}

// update downloads and verifies the binary, drains the proxy, installs the
// binary and ends Run. On failure the node takes requests again.
func (n *Node) update(ctx context.Context, version string, upd contract.TenderUpdate) error {
	n.log.Info("node: update wanted", "from", n.cfg.TenderVersion, "to", version)
	path, err := n.cfg.Updater.Fetch(ctx, version, upd)
	if err != nil {
		return err
	}
	wasDraining := n.proxy.Draining()
	n.proxy.Drain()
	timeout := n.cfg.DrainTimeout
	if timeout <= 0 {
		timeout = 2 * time.Minute
	}
	wctx, cancel := context.WithTimeout(ctx, timeout)
	if n.proxy.Wait(wctx, "") != nil && ctx.Err() == nil {
		n.log.Warn("node: drain time limit reached, updating with requests running", "limit", timeout)
	}
	cancel()
	if ctx.Err() == nil {
		err = n.cfg.Updater.Install(path, version)
	} else {
		err = ctx.Err()
	}
	if err != nil {
		if !wasDraining {
			n.proxy.Resume()
		}
		return err
	}
	close(n.done)
	return nil
}

// flushEvents tries once to send every queued event, before Tender exits for
// an update.
func (n *Node) flushEvents() {
	n.evMu.Lock()
	batch := slices.Clone(n.events)
	n.events, n.sending = nil, 0
	n.evMu.Unlock()
	for len(batch) > 0 {
		k := min(len(batch), 100)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		err := n.cfg.Client.PostEvents(ctx, batch[:k])
		cancel()
		if err != nil {
			return
		}
		batch = batch[k:]
	}
}

// report queues an event for Roundhouse. It never blocks. It cuts a detail
// longer than Roundhouse accepts, which would get the whole batch refused.
// A model's download progress replaces its progress that is still waiting,
// so a backlog of progress never holds up a ready or failed event. When the
// queue is full, as in a long Roundhouse outage, it drops download progress
// first, then the oldest event. Events being sent are left alone.
func (n *Node) report(e contract.Event) {
	if utf8.RuneCountInString(e.Detail) > maxDetail {
		e.Detail = string([]rune(e.Detail)[:maxDetail-1]) + "…"
	}
	n.evMu.Lock()
	waiting := n.events[n.sending:]
	if e.Type == contract.EventDownloadProgress {
		if i := slices.IndexFunc(waiting, func(q contract.Event) bool {
			return q.Type == contract.EventDownloadProgress && q.Model == e.Model
		}); i >= 0 {
			n.events = slices.Delete(n.events, n.sending+i, n.sending+i+1)
		}
	}
	n.events = append(n.events, e)
	if len(n.events) > maxQueuedEvents {
		i := n.sending + max(0, slices.IndexFunc(n.events[n.sending:], func(e contract.Event) bool { return e.Type == contract.EventDownloadProgress }))
		n.events = slices.Delete(n.events, i, i+1)
	}
	n.evMu.Unlock()
	n.kickEvents()
}

func (n *Node) kickEvents() {
	select {
	case n.kick <- struct{}{}:
	default:
	}
}

// eventSender posts queued events whenever there are new ones and after each
// successful heartbeat, so events wait out a Roundhouse outage.
func (n *Node) eventSender(ctx context.Context) {
	for {
		select {
		case <-ctx.Done():
			return
		case <-n.kick:
		}
		n.evMu.Lock()
		batch := slices.Clone(n.events[:min(len(n.events), 100)])
		n.sending = len(batch)
		n.evMu.Unlock()
		if len(batch) == 0 {
			continue
		}
		pctx, cancel := context.WithTimeout(ctx, 10*time.Second)
		err := n.cfg.Client.PostEvents(pctx, batch)
		cancel()
		var se *control.StatusError
		if err != nil && !(errors.As(err, &se) && se.Status < 500) {
			n.evMu.Lock()
			n.sending = 0
			n.evMu.Unlock()
			continue // retried after the next heartbeat
		}
		if err != nil {
			n.log.Error("node: Roundhouse refused events; dropping them", "count", len(batch), "error", err)
		}
		n.evMu.Lock()
		n.events = n.events[n.sending:]
		n.sending = 0
		more := len(n.events) > 0
		n.evMu.Unlock()
		if more {
			n.kickEvents()
		}
	}
}

// Status reports the node for `tender status`.
func (n *Node) Status() Status {
	n.stMu.Lock()
	s := Status{LastHeartbeat: n.lastOK, LastError: n.lastError, Connected: n.lastError == "" && !n.lastOK.IsZero()}
	n.stMu.Unlock()
	s.NodeID = n.cfg.Client.NodeID
	s.PlacementVersion = n.loop.Applied()
	s.Models = n.loop.Loaded()
	s.PoolRanks = n.loop.PoolRanks(context.Background())
	s.QueueDepth = n.proxy.QueueDepth()
	s.Draining = n.proxy.Draining()
	return s
}

func (n *Node) statusHandler() http.Handler {
	m := http.NewServeMux()
	m.HandleFunc("GET /status", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(n.Status())
	})
	return m
}

// controlHandler serves the root-only control socket:
//
//	GET  /status   -> Status
//	POST /drain    pause: stop taking new requests and unload every model to free
//	               memory, until /undrain, even across restarts
//	POST /undrain  resume: load the saved placement again and take requests
//	POST /unload   drain and unload every model and ignore later placements (tender leave)
func (n *Node) controlHandler() http.Handler {
	m := http.NewServeMux()
	m.Handle("GET /status", n.statusHandler())
	m.HandleFunc("POST /drain", func(w http.ResponseWriter, r *http.Request) {
		n.proxy.Drain()
		n.log.Info("node: pausing: draining and unloading every model")
		if err := n.loop.Pause(r.Context()); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	m.HandleFunc("POST /undrain", func(w http.ResponseWriter, r *http.Request) {
		n.log.Info("node: loading the placement again")
		if err := n.loop.Reopen(r.Context()); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		n.proxy.Resume()
		n.log.Info("node: taking requests again")
		w.WriteHeader(http.StatusNoContent)
	})
	m.HandleFunc("POST /unload", func(w http.ResponseWriter, r *http.Request) {
		n.proxy.Drain()
		n.log.Info("node: unloading every model")
		if err := n.loop.UnloadAll(r.Context()); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	})
	return m
}
