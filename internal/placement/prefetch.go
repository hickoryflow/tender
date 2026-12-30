package placement

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/runtime"
)

// PrefetchRetry is how long a failed prefetch download waits before it is
// tried again (contract 1.23.0).
const PrefetchRetry = 10 * time.Minute

// prefetcher downloads the models of the heartbeat reply's prefetch, one at a
// time, without loading them (contract 1.23.0). Placement downloads come
// first: exclusive cancels a running prefetch, which resumes from its partial
// file once the placement step is done.
type prefetcher struct {
	dl sync.Mutex // held by every download and file deletion, placement or prefetch

	mu      sync.Mutex
	want    []contract.PrefetchModel
	status  map[string]*prefetchState // by model name
	cleanup map[string]contract.RuntimeName
	placing int                // placement steps waiting for or holding dl
	current string             // the model downloading now
	cancel  context.CancelFunc // cancels the current download
	kick    chan struct{}
}

type prefetchState struct {
	sha256       string
	state        string // waiting, downloading or failed
	done, total  int64
	detail       string
	failedAt     time.Time // a download or checksum failure, retried after PrefetchRetry
	started      bool      // a download began, so a partial may be on disk
	runtime      contract.RuntimeName
	sourceFormat string
}

func (p *prefetcher) init() {
	p.status = map[string]*prefetchState{}
	p.cleanup = map[string]contract.RuntimeName{}
	p.kick = make(chan struct{}, 1)
}

func (p *prefetcher) wake() {
	select {
	case p.kick <- struct{}{}:
	default:
	}
}

// SetPrefetch takes the prefetch list of a heartbeat reply. A model that
// left it, or whose sha256 changed, stops downloading, and its partial
// download is deleted unless the placement now lists it.
func (l *Loop) SetPrefetch(list []contract.PrefetchModel) {
	p := &l.pf
	p.mu.Lock()
	defer p.mu.Unlock()
	keep := map[string]string{}
	for _, m := range list {
		if _, dup := keep[m.Model]; !dup {
			keep[m.Model] = strings.ToLower(m.SHA256)
		}
	}
	for name, st := range p.status {
		if sum, ok := keep[name]; ok && sum == st.sha256 {
			continue
		}
		if p.current == name && p.cancel != nil {
			p.cancel()
		}
		if st.started {
			p.cleanup[name] = st.runtime
		}
		delete(p.status, name)
	}
	p.want = nil
	for _, m := range list {
		if slices.ContainsFunc(p.want, func(w contract.PrefetchModel) bool { return w.Model == m.Model }) {
			continue // the first entry for a name counts
		}
		p.want = append(p.want, m)
		if p.status[m.Model] == nil {
			p.status[m.Model] = &prefetchState{sha256: keep[m.Model], state: "waiting", runtime: m.Runtime, sourceFormat: m.SourceFormat}
		}
		delete(p.cleanup, m.Model)
	}
	p.wake()
}

// PrefetchStatus lists the prefetched models not yet complete on disk, for
// the heartbeat.
func (l *Loop) PrefetchStatus(ctx context.Context) []contract.PrefetchStatus {
	onDisk := l.filesOnDisk(ctx)
	p := &l.pf
	p.mu.Lock()
	defer p.mu.Unlock()
	var out []contract.PrefetchStatus
	for _, m := range p.want {
		st := p.status[m.Model]
		if st == nil || strings.EqualFold(onDisk[m.Model].SHA256, st.sha256) {
			continue
		}
		out = append(out, contract.PrefetchStatus{Model: m.Model, SHA256: st.sha256, State: st.state, BytesDone: st.done, BytesTotal: st.total, Detail: st.detail})
	}
	return out
}

func (l *Loop) filesOnDisk(ctx context.Context) map[string]runtime.ModelFile {
	files := map[string]runtime.ModelFile{}
	for _, ad := range l.cfg.Adapters {
		list, _ := ad.ListModels(ctx)
		for _, f := range list {
			files[f.Model] = f
		}
	}
	return files
}

// exclusive runs fn, a placement step that downloads or deletes model files,
// once no prefetch download runs: it cancels the current one, which resumes
// afterwards.
func (l *Loop) exclusive(fn func()) {
	p := &l.pf
	p.mu.Lock()
	p.placing++
	if p.cancel != nil {
		p.cancel()
	}
	p.mu.Unlock()
	p.dl.Lock()
	defer func() {
		p.dl.Unlock()
		p.mu.Lock()
		p.placing--
		p.mu.Unlock()
		p.wake()
	}()
	fn()
}

// RunPrefetch downloads prefetched models until ctx ends.
func (l *Loop) RunPrefetch(ctx context.Context) {
	t := time.NewTicker(time.Minute) // for retries after PrefetchRetry
	defer t.Stop()
	for {
		for l.prefetchOne(ctx) {
		}
		select {
		case <-ctx.Done():
			return
		case <-l.pf.kick:
		case <-t.C:
		}
	}
}

// prefetchOne deletes partial downloads that are no longer wanted and
// downloads the first wanted model that needs it. It reports whether it
// downloaded or deleted anything, so the caller looks again.
func (l *Loop) prefetchOne(ctx context.Context) bool {
	p := &l.pf
	p.dl.Lock()
	defer p.dl.Unlock()
	if ctx.Err() != nil {
		return false
	}

	l.mu.Lock()
	placed := map[string]contract.PlacedModel{}
	for name, m := range l.models {
		placed[name] = m.spec
	}
	l.mu.Unlock()

	p.mu.Lock()
	if p.placing > 0 {
		p.mu.Unlock()
		return false // a placement step comes first, and wakes us after
	}
	cleanup := p.cleanup
	p.cleanup = map[string]contract.RuntimeName{}
	want := slices.Clone(p.want)
	p.mu.Unlock()
	for name, rtName := range cleanup {
		if _, ok := placed[name]; ok {
			continue // the placement downloads it now, from the same partial
		}
		if d, ok := l.adapters[rtName].(interface{ DeletePartial(model string) error }); ok {
			if err := d.DeletePartial(name); err != nil {
				l.cfg.Logger.Warn("prefetch: deleting a partial download", "model", name, "error", err)
			}
		}
	}

	onDisk := l.filesOnDisk(ctx)
	var usedMB int64
	for _, f := range onDisk {
		usedMB += f.Bytes >> 20
	}
	set := func(name, state, detail string) {
		p.mu.Lock()
		if st := p.status[name]; st != nil {
			st.state, st.detail = state, detail
			if state != "downloading" {
				st.done, st.total = 0, 0
			}
		}
		p.mu.Unlock()
	}
	for _, m := range want {
		sum := strings.ToLower(m.SHA256)
		f, have := onDisk[m.Model]
		if have && strings.EqualFold(f.SHA256, sum) {
			continue // complete
		}
		p.mu.Lock()
		st := p.status[m.Model]
		recent := st != nil && !st.failedAt.IsZero() && time.Since(st.failedAt) < PrefetchRetry
		p.mu.Unlock()
		if st == nil || recent {
			continue
		}
		if pm, ok := placed[m.Model]; ok {
			if strings.EqualFold(pm.SHA256, sum) && pm.Runtime == m.Runtime {
				set(m.Model, "waiting", "") // the placement downloads it
			} else {
				set(m.Model, "failed", fmt.Sprintf("another version of %s is placed, loaded or draining on this node, so its files can't be replaced", m.Model))
			}
			continue
		}
		ad := l.adapters[m.Runtime]
		if ad == nil {
			set(m.Model, "failed", fmt.Sprintf("this node does not support runtime %s", m.Runtime))
			continue
		}
		res := l.cfg.Resources()
		if m.SizeMB > res.DiskFreeMB {
			set(m.Model, "failed", fmt.Sprintf("needs %d MB of disk; %d MB is free", m.SizeMB, res.DiskFreeMB))
			continue
		}
		if l.cfg.DiskLimitMB > 0 && usedMB+m.SizeMB > l.cfg.DiskLimitMB {
			set(m.Model, "failed", fmt.Sprintf("needs %d MB of disk; models already use %d MB of the %d MB limit", m.SizeMB, usedMB, l.cfg.DiskLimitMB))
			continue
		}

		dctx, cancel := context.WithCancel(ctx)
		p.mu.Lock()
		p.current, p.cancel = m.Model, cancel
		st.state, st.detail, st.started, st.done, st.total = "downloading", "", true, 0, 0
		p.mu.Unlock()
		l.cfg.Logger.Info("prefetch: downloading", "model", m.Model, "size_mb", m.SizeMB)
		spec := contract.PlacedModel{Model: m.Model, Runtime: m.Runtime, Source: m.Source, SHA256: sum, SizeMB: m.SizeMB, SourceFormat: m.SourceFormat}
		err := ad.Download(dctx, spec, func(done, total int64) {
			p.mu.Lock()
			st.done, st.total = done, total
			p.mu.Unlock()
		})
		stopped := dctx.Err() != nil
		cancel()
		p.mu.Lock()
		p.current, p.cancel = "", nil
		p.mu.Unlock()
		switch {
		case err == nil:
			l.cfg.Logger.Info("prefetch: complete", "model", m.Model)
			p.mu.Lock()
			st.started, st.failedAt = false, time.Time{}
			p.mu.Unlock()
			set(m.Model, "waiting", "")
		case stopped || errors.Is(err, context.Canceled):
			set(m.Model, "waiting", "") // preempted or no longer wanted; it resumes or is cleaned up
		default:
			l.cfg.Logger.Warn("prefetch: download failed", "model", m.Model, "error", err)
			if d, ok := ad.(interface{ DeletePartial(model string) error }); ok {
				_ = d.DeletePartial(m.Model)
			}
			detail := fmt.Sprintf("download failed, retrying in %d minutes: %v", int(PrefetchRetry/time.Minute), err)
			if r := []rune(detail); len(r) > 2000 {
				detail = string(r[:1999]) + "…"
			}
			p.mu.Lock()
			st.failedAt, st.started = time.Now(), false
			p.mu.Unlock()
			set(m.Model, "failed", detail)
		}
		return true
	}
	return false
}
