// Package supervise runs one runtime server process, such as llama-server for
// one model, and keeps it running: it restarts the process with backoff when it
// crashes, marks it failed after repeated crashes, and records it in a pid file
// so a restarted Tender adopts the still-running process instead of starting
// another. Every runtime adapter (llama.cpp, vLLM, MLX) supervises its
// processes with it.
package supervise

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"slices"
	"strings"
	"sync"
	"syscall"
	"time"
)

// Spec describes the process to run.
type Spec struct {
	Path string
	Args []string
	// Env is the full environment; nil inherits Tender's.
	Env []string
	Dir string
	// LogFile receives the process's stdout and stderr. The process writes to
	// the file directly, never to a pipe, so it keeps running when Tender exits.
	LogFile string
	// PIDFile records the running process so a later Start can adopt it.
	PIDFile string
}

// State is where a supervised process is in its life.
type State string

const (
	Running    State = "running"
	Restarting State = "restarting"
	Failed     State = "failed"
	Stopped    State = "stopped"
	Detached   State = "detached"
)

// EventKind names a lifecycle event.
type EventKind string

const (
	EventStarted EventKind = "started"
	EventAdopted EventKind = "adopted"
	EventCrashed EventKind = "crashed"
	EventFailed  EventKind = "failed"
	EventStopped EventKind = "stopped"
)

// Event reports a lifecycle change. Crashes counts crashes since the process
// last ran for Options.StableAfter.
type Event struct {
	Kind    EventKind
	PID     int
	Crashes int
	Err     error
	// Fatal marks a failure Explain said no restart can fix, so the
	// process failed without using up its restarts.
	Fatal bool
}

// Options tune supervision. Zero values take the defaults in brackets.
type Options struct {
	MaxCrashes  int           // crashes before the process is marked failed [3]
	BaseBackoff time.Duration // wait before the first restart, doubled after each crash [1s]
	MaxBackoff  time.Duration // longest wait between restarts [30s]
	StableAfter time.Duration // a run this long resets the crash count [10m]
	StopTimeout time.Duration // wait after SIGTERM before SIGKILL [10s]
	// Ready, when set, says whether the process can start now, such as
	// whether every peer it needs answers. After a crash the process restarts
	// only once Ready returns true, checked every ReadyEvery [2s], and a crash
	// while Ready is false doesn't count toward MaxCrashes, since the process
	// crashed because something it needs went away. Ready must return within a
	// few seconds.
	Ready      func() bool
	ReadyEvery time.Duration
	// Lost, when set, says whether something the process needs went away
	// since the given time, when the process started. A crash after that
	// doesn't count toward MaxCrashes either, even when the peer is already
	// back by the time the process exits, as a pool rank's often is.
	Lost func(since time.Time) bool
	// OnEvent, when set, receives every lifecycle event. It is called from
	// the supervising goroutine and must not block.
	OnEvent func(Event)
	// Explain, when set, reads what the process wrote to LogFile during the
	// run that just ended, at most its last 64 KiB, and returns the line that
	// says why it exited, or "", which then follows the exit error. fatal
	// says no restart can fix it, such as an unsupported model or a CUDA
	// build the driver can't run, so the process fails at once.
	Explain func(out string) (why string, fatal bool)
}

// Process is one supervised process.
type Process struct {
	spec Spec
	opts Options

	mu      sync.Mutex
	state   State
	pid     int
	crashes int

	logStart int64 // the log's size when the current run started

	quit     chan struct{} // closed by Stop
	release  chan struct{} // closed by Detach
	done     chan struct{} // closed when supervision ends
	stopOnce sync.Once
}

// pidFile is the JSON in Spec.PIDFile. Start is the process start time as ps
// reports it, which tells the recorded process apart from a later one that
// reuses its pid.
type pidFile struct {
	PID   int      `json:"pid"`
	Start string   `json:"start"`
	Path  string   `json:"path"`
	Args  []string `json:"args"`
}

// Start adopts the process recorded in spec.PIDFile when it is still running
// with the same path and arguments, and otherwise starts a new one. A recorded
// process that is still running with different arguments is stopped first. It
// returns an error only when a new process cannot be started at all.
func Start(spec Spec, opts Options) (*Process, error) {
	if opts.MaxCrashes <= 0 {
		opts.MaxCrashes = 3
	}
	if opts.BaseBackoff <= 0 {
		opts.BaseBackoff = time.Second
	}
	if opts.MaxBackoff <= 0 {
		opts.MaxBackoff = 30 * time.Second
	}
	if opts.StableAfter <= 0 {
		opts.StableAfter = 10 * time.Minute
	}
	if opts.StopTimeout <= 0 {
		opts.StopTimeout = 10 * time.Second
	}
	if opts.ReadyEvery <= 0 {
		opts.ReadyEvery = 2 * time.Second
	}
	p := &Process{
		spec:    spec,
		opts:    opts,
		quit:    make(chan struct{}),
		release: make(chan struct{}),
		done:    make(chan struct{}),
	}

	pid, exited, adopted := p.adopt()
	if !adopted {
		var err error
		if pid, exited, err = p.launch(); err != nil {
			return nil, err
		}
	}
	p.state, p.pid = Running, pid
	if adopted {
		p.emit(Event{Kind: EventAdopted, PID: pid})
	} else {
		p.emit(Event{Kind: EventStarted, PID: pid})
	}
	go p.supervise(exited)
	return p, nil
}

// ReadPIDFile returns the path and arguments recorded in a pid file, so an
// adapter can rebuild the same Spec (for example, reuse the same port) and
// have Start adopt the running process.
func ReadPIDFile(path string) (procPath string, args []string, err error) {
	pf, err := readPIDFile(path)
	if err != nil {
		return "", nil, err
	}
	return pf.Path, pf.Args, nil
}

// State reports the current state.
func (p *Process) State() State {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.state
}

// PID reports the pid of the current or last process.
func (p *Process) PID() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.pid
}

// Done is closed when supervision ends: after Stop, Detach, or the crash that
// marks the process failed.
func (p *Process) Done() <-chan struct{} { return p.done }

// Stop stops the process with SIGTERM, then SIGKILL after StopTimeout, waits
// for it to exit and removes the pid file. Stopping a failed, stopped or
// detached process does nothing.
func (p *Process) Stop() {
	p.stopOnce.Do(func() { close(p.quit) })
	<-p.done
}

// Detach ends supervision and leaves the process running with its pid file in
// place, for a later Start to adopt. Tender calls it when it exits for an
// update or restart.
func (p *Process) Detach() {
	p.stopOnce.Do(func() { close(p.release) })
	<-p.done
}

func (p *Process) supervise(exited <-chan error) {
	defer close(p.done)
	// live is false while exited reports a launch that failed, whose pid is
	// the old process's and must not be signalled again.
	live := true
	for {
		startedAt := time.Now()
		select {
		case err := <-exited:
			// Children of the dead process, such as vLLM's engine core,
			// keep its process group and would hold their memory forever.
			if live {
				killGroup(p.PID())
			}
			ready := (p.opts.Ready == nil || p.opts.Ready()) && (p.opts.Lost == nil || !p.opts.Lost(startedAt))
			p.mu.Lock()
			if time.Since(startedAt) >= p.opts.StableAfter {
				p.crashes = 0
			}
			if ready {
				p.crashes++
			}
			crashes, pid := p.crashes, p.pid
			p.mu.Unlock()
			err, fatal := p.explain(err)
			if fatal {
				p.finish(Failed, Event{Kind: EventFailed, PID: pid, Crashes: crashes, Err: err, Fatal: true})
				return
			}
			p.emit(Event{Kind: EventCrashed, PID: pid, Crashes: crashes, Err: err})
			if crashes >= p.opts.MaxCrashes {
				p.finish(Failed, Event{Kind: EventFailed, PID: pid, Crashes: crashes, Err: err})
				return
			}
			p.setState(Restarting)
			backoff := min(p.opts.BaseBackoff<<max(crashes-1, 0), p.opts.MaxBackoff)
			for wait := backoff; ; wait = p.opts.ReadyEvery {
				select {
				case <-time.After(wait):
				case <-p.quit:
					p.finish(Stopped, Event{Kind: EventStopped, PID: pid})
					return
				case <-p.release:
					p.setState(Detached)
					return
				}
				if p.opts.Ready == nil || p.opts.Ready() {
					break
				}
			}
			newPID, ch, err := p.launch()
			if err != nil {
				// A process that cannot start counts as a crash.
				failed := make(chan error, 1)
				failed <- err
				exited, live = failed, false
				continue
			}
			exited, live = ch, true
			p.mu.Lock()
			p.state, p.pid = Running, newPID
			p.mu.Unlock()
			p.emit(Event{Kind: EventStarted, PID: newPID})

		case <-p.quit:
			pid := p.PID()
			if live {
				stopGroup(pid, exited, p.opts.StopTimeout)
			}
			p.finish(Stopped, Event{Kind: EventStopped, PID: pid})
			return

		case <-p.release:
			p.setState(Detached)
			return
		}
	}
}

// explain adds Options.Explain's line to the exit error of the run that just
// ended, and reports whether it is fatal.
func (p *Process) explain(err error) (error, bool) {
	if p.opts.Explain == nil {
		return err, false
	}
	f, ferr := os.Open(p.spec.LogFile)
	if ferr != nil {
		return err, false
	}
	defer f.Close()
	start := p.logStart
	if fi, serr := f.Stat(); serr == nil {
		if fi.Size() < start {
			start = 0 // the log was replaced
		}
		start = max(start, fi.Size()-64<<10)
	}
	out, _ := io.ReadAll(io.NewSectionReader(f, start, 64<<10))
	why, fatal := p.opts.Explain(string(out))
	if why == "" {
		return err, false
	}
	if err == nil {
		return errors.New(why), fatal
	}
	return fmt.Errorf("%w: %s", err, why), fatal
}

func (p *Process) finish(s State, e Event) {
	os.Remove(p.spec.PIDFile)
	p.setState(s)
	p.emit(e)
}

func (p *Process) setState(s State) {
	p.mu.Lock()
	p.state = s
	p.mu.Unlock()
}

func (p *Process) emit(e Event) {
	if p.opts.OnEvent != nil {
		p.opts.OnEvent(e)
	}
}

// launch starts a new process as its own process group leader, so signals
// sent to Tender's group do not reach it, and records it in the pid file.
func (p *Process) launch() (int, <-chan error, error) {
	logf, err := os.OpenFile(p.spec.LogFile, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return 0, nil, err
	}
	defer logf.Close()
	if fi, err := logf.Stat(); err == nil {
		p.logStart = fi.Size()
	}
	cmd := exec.Command(p.spec.Path, p.spec.Args...)
	cmd.Env = p.spec.Env
	cmd.Dir = p.spec.Dir
	cmd.Stdout = logf
	cmd.Stderr = logf
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		return 0, nil, fmt.Errorf("start %s: %w", p.spec.Path, err)
	}
	pid := cmd.Process.Pid
	exited := make(chan error, 1)
	go func() { exited <- cmd.Wait() }()

	// An empty start time (the process already exited) only means a later
	// Start will not adopt it.
	start, _ := startTime(pid)
	if err := writePIDFile(p.spec.PIDFile, pidFile{PID: pid, Start: start, Path: p.spec.Path, Args: p.spec.Args}); err != nil {
		signal(pid, syscall.SIGKILL)
		<-exited
		return 0, nil, err
	}
	return pid, exited, nil
}

// adopt checks the pid file for a process this Spec already started. It
// returns ok=false when there is none to adopt; a recorded process with other
// arguments is stopped so the caller can start the new one.
func (p *Process) adopt() (pid int, exited <-chan error, ok bool) {
	pf, err := readPIDFile(p.spec.PIDFile)
	if err != nil || pf.PID <= 0 || pf.Start == "" {
		return 0, nil, false
	}
	if !recordedAlive(pf) {
		os.Remove(p.spec.PIDFile)
		return 0, nil, false
	}
	ch := watch(pf.PID, pf.Start, p.release)
	if pf.Path == p.spec.Path && slices.Equal(pf.Args, p.spec.Args) {
		// The adopted run's start is unknown, so Explain reads from here.
		if fi, err := os.Stat(p.spec.LogFile); err == nil {
			p.logStart = fi.Size()
		}
		return pf.PID, ch, true
	}
	stopGroup(pf.PID, ch, p.opts.StopTimeout)
	os.Remove(p.spec.PIDFile)
	return 0, nil, false
}

// StopRecorded stops the process recorded in pidFile, with its whole process
// group, if it is still running, and removes the file. An adapter uses it to
// unload a model whose server a previous Tender left running.
func StopRecorded(pidFile string, timeout time.Duration) {
	if timeout <= 0 {
		timeout = 10 * time.Second
	}
	pf, err := readPIDFile(pidFile)
	if err != nil {
		return
	}
	if pf.PID > 0 && recordedAlive(pf) {
		stopGroup(pf.PID, watch(pf.PID, pf.Start, nil), timeout)
	}
	os.Remove(pidFile)
}

// recordedAlive reports whether the process in pf is still running. When its
// leader is gone, as after a crash while Tender was down, it kills what is
// left of its process group: the pid cannot be reused while that group has
// members, so any member is an orphan of the recorded process. When the pid
// runs again with another start time, it and its group belong to another
// program and are left alone.
func recordedAlive(pf pidFile) bool {
	if pf.PID <= 0 || pf.Start == "" {
		return false
	}
	start, err := startTime(pf.PID)
	if err == nil {
		return start == pf.Start
	}
	killGroup(pf.PID)
	return false
}

// stopGroup stops the process group that pid leads: SIGTERM to the group,
// then, once the leader has exited (exited) or timeout has passed, waits out
// the rest of timeout for the other members and SIGKILLs any that are left.
func stopGroup(pid int, exited <-chan error, timeout time.Duration) {
	deadline := time.Now().Add(timeout)
	signal(pid, syscall.SIGTERM)
	select {
	case <-exited:
	case <-time.After(timeout):
		signal(pid, syscall.SIGKILL)
		<-exited
	}
	for time.Now().Before(deadline) && syscall.Kill(-pid, 0) == nil {
		time.Sleep(50 * time.Millisecond)
	}
	killGroup(pid)
}

// killGroup SIGKILLs what is left of the process group pid led. It never
// falls back to pid alone, which may belong to another process by now.
func killGroup(pid int) {
	if pid > 0 {
		syscall.Kill(-pid, syscall.SIGKILL)
	}
}

// watch reports when an adopted process, which is not Tender's child and so
// cannot be waited for, has exited. It stops watching when release closes.
func watch(pid int, start string, release <-chan struct{}) <-chan error {
	exited := make(chan error, 1)
	go func() {
		t := time.NewTicker(200 * time.Millisecond)
		defer t.Stop()
		for {
			select {
			case <-release:
				return
			case <-t.C:
				if s, err := startTime(pid); err != nil || s != start {
					exited <- fmt.Errorf("adopted process %d exited", pid)
					return
				}
			}
		}
	}()
	return exited
}

// signal sends sig to the process group the process leads, falling back to
// the process alone if it is not a group leader.
func signal(pid int, sig syscall.Signal) {
	if pid <= 0 {
		return
	}
	if err := syscall.Kill(-pid, sig); err != nil {
		syscall.Kill(pid, sig)
	}
}

// startTime returns the process start time from ps, which reads the same on
// Linux and macOS. It fails when the process does not exist or is a zombie
// waiting to be reaped.
func startTime(pid int) (string, error) {
	cmd := exec.Command("ps", "-o", "stat=", "-o", "lstart=", "-p", fmt.Sprint(pid))
	cmd.Env = []string{"LC_ALL=C", "TZ=UTC", "PATH=/bin:/usr/bin"}
	out, err := cmd.Output()
	if err != nil {
		return "", fmt.Errorf("process %d not found", pid)
	}
	stat, start, _ := strings.Cut(strings.TrimSpace(string(out)), " ")
	if strings.HasPrefix(stat, "Z") {
		return "", fmt.Errorf("process %d exited", pid)
	}
	return strings.TrimSpace(start), nil
}

func readPIDFile(path string) (pidFile, error) {
	var pf pidFile
	b, err := os.ReadFile(path)
	if err != nil {
		return pf, err
	}
	if err := json.Unmarshal(b, &pf); err != nil {
		return pf, fmt.Errorf("pid file %s: %w", path, err)
	}
	return pf, nil
}

func writePIDFile(path string, pf pidFile) error {
	b, err := json.Marshal(pf)
	if err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
