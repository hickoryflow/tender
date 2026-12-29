package supervise

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

type recorder struct {
	mu     sync.Mutex
	events []Event
}

func (r *recorder) add(e Event) {
	r.mu.Lock()
	r.events = append(r.events, e)
	r.mu.Unlock()
}

func (r *recorder) kinds() []EventKind {
	r.mu.Lock()
	defer r.mu.Unlock()
	var ks []EventKind
	for _, e := range r.events {
		ks = append(ks, e.Kind)
	}
	return ks
}

func spec(t *testing.T, dir string, script string) Spec {
	t.Helper()
	return Spec{
		Path:    "/bin/sh",
		Args:    []string{"-c", script},
		LogFile: filepath.Join(dir, "proc.log"),
		PIDFile: filepath.Join(dir, "proc.pid"),
	}
}

func alive(pid int) bool {
	_, err := startTime(pid)
	return err == nil
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestCrashingProcessRestartsWithBackoffThenFails(t *testing.T) {
	dir := t.TempDir()
	var rec recorder
	var starts []time.Time
	var mu sync.Mutex
	opts := Options{BaseBackoff: 100 * time.Millisecond, OnEvent: func(e Event) {
		rec.add(e)
		if e.Kind == EventStarted {
			mu.Lock()
			starts = append(starts, time.Now())
			mu.Unlock()
		}
	}}
	p, err := Start(spec(t, dir, "echo crashing; exit 3"), opts)
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-p.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("process was never marked failed")
	}
	if p.State() != Failed {
		t.Fatalf("state %s, want failed", p.State())
	}
	want := []EventKind{EventStarted, EventCrashed, EventStarted, EventCrashed, EventStarted, EventCrashed, EventFailed}
	if got := rec.kinds(); !equalKinds(got, want) {
		t.Fatalf("events %v, want %v", got, want)
	}
	// Backoff doubles: about 100ms before the second start, 200ms before the third.
	if d1, d2 := starts[1].Sub(starts[0]), starts[2].Sub(starts[1]); d1 < 100*time.Millisecond || d2 < 200*time.Millisecond {
		t.Fatalf("restart gaps %v and %v, want at least 100ms and 200ms", d1, d2)
	}
	if _, err := os.Stat(filepath.Join(dir, "proc.pid")); !os.IsNotExist(err) {
		t.Fatal("pid file left behind for a failed process")
	}
	if b, _ := os.ReadFile(filepath.Join(dir, "proc.log")); string(b) != "crashing\ncrashing\ncrashing\n" {
		t.Fatalf("log file holds %q", b)
	}
	p.Stop() // stopping a failed process returns at once
}

func TestStopTerminatesProcess(t *testing.T) {
	dir := t.TempDir()
	var rec recorder
	p, err := Start(spec(t, dir, "exec sleep 60"), Options{OnEvent: rec.add})
	if err != nil {
		t.Fatal(err)
	}
	pid := p.PID()
	p.Stop()
	if alive(pid) {
		t.Fatalf("process %d still running after Stop", pid)
	}
	if p.State() != Stopped {
		t.Fatalf("state %s, want stopped", p.State())
	}
	if got := rec.kinds(); !equalKinds(got, []EventKind{EventStarted, EventStopped}) {
		t.Fatalf("events %v", got)
	}
	if _, err := os.Stat(filepath.Join(dir, "proc.pid")); !os.IsNotExist(err) {
		t.Fatal("pid file left behind after Stop")
	}
}

func TestStopKillsProcessThatIgnoresTerm(t *testing.T) {
	dir := t.TempDir()
	p, err := Start(spec(t, dir, "trap '' TERM; echo ready; while :; do sleep 0.05; done"), Options{StopTimeout: 300 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the trap to be set", func() bool {
		b, _ := os.ReadFile(filepath.Join(dir, "proc.log"))
		return string(b) == "ready\n"
	})
	pid := p.PID()
	began := time.Now()
	p.Stop()
	if alive(pid) || time.Since(began) < 300*time.Millisecond {
		t.Fatalf("alive %v after %v; want killed after the 300ms stop timeout", alive(pid), time.Since(began))
	}
}

// vLLM forks an engine core that outlives a crashed API server and keeps
// gigabytes of memory, so a crash or a stop must end the whole process group.
func TestCrashAndStopEndTheWholeProcessGroup(t *testing.T) {
	dir := t.TempDir()
	childFile := filepath.Join(dir, "child")
	// The child ignores SIGTERM, so only the group SIGKILL ends it.
	script := "(trap '' TERM; exec sleep 60) & echo $! > " + childFile + ".tmp; mv " + childFile + ".tmp " + childFile + "; wait"
	p, err := Start(spec(t, dir, script), Options{BaseBackoff: 50 * time.Millisecond, StopTimeout: 300 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	child := func() int {
		var pid int
		waitFor(t, "the child to start", func() bool {
			b, err := os.ReadFile(childFile)
			if err != nil {
				return false
			}
			pid, err = strconv.Atoi(strings.TrimSpace(string(b)))
			return err == nil && alive(pid)
		})
		os.Remove(childFile)
		return pid
	}

	first, leader := child(), p.PID()
	syscall.Kill(leader, syscall.SIGKILL)
	waitFor(t, "the orphaned child to be killed", func() bool { return !alive(first) })
	waitFor(t, "a restart", func() bool { return p.State() == Running && p.PID() != leader })

	second := child()
	p.Stop()
	if alive(second) {
		t.Fatalf("child %d of a stopped process still running", second)
	}
}

// A runtime that crashes while Tender is down leaves its children behind in
// its process group. The next Start kills them, but leaves alone a process
// that reused the recorded pid, and its group.
func TestStartCleansUpOrphansOfADeadLeader(t *testing.T) {
	dir := t.TempDir()
	childFile := filepath.Join(dir, "child")
	script := "(trap '' TERM; exec sleep 60) & echo $! > " + childFile + "; wait"
	s := spec(t, dir, script)
	p, err := Start(s, Options{StopTimeout: 300 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	var child int
	waitFor(t, "the child to start", func() bool {
		b, _ := os.ReadFile(childFile)
		child, err = strconv.Atoi(strings.TrimSpace(string(b)))
		return err == nil && alive(child)
	})
	leader := p.PID()
	p.Detach() // Tender exits
	syscall.Kill(leader, syscall.SIGKILL)
	waitFor(t, "the leader to die", func() bool { return !alive(leader) })
	if !alive(child) {
		t.Fatal("the child died with its leader; the test cannot show the cleanup")
	}

	p2, err := Start(s, Options{StopTimeout: 300 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	defer p2.Stop()
	waitFor(t, "the orphaned child to be killed", func() bool { return !alive(child) })
	if p2.PID() == leader {
		t.Fatal("Start adopted a dead leader")
	}

	// An unrelated group leader now holds the pid in the pid file.
	other := exec.Command("sleep", "60")
	other.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := other.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { other.Process.Kill(); other.Wait() }()
	s2 := spec(t, t.TempDir(), "exec sleep 60")
	if err := writePIDFile(s2.PIDFile, pidFile{PID: other.Process.Pid, Start: "Mon Jan  1 00:00:00 2001", Path: s2.Path, Args: s2.Args}); err != nil {
		t.Fatal(err)
	}
	p3, err := Start(s2, Options{})
	if err != nil {
		t.Fatal(err)
	}
	p3.Stop()
	if !alive(other.Process.Pid) {
		t.Fatal("Start killed a process that reused the recorded pid")
	}
}

func TestRestartedSupervisorAdoptsRunningProcess(t *testing.T) {
	dir := t.TempDir()
	s := spec(t, dir, "exec sleep 60")
	first, err := Start(s, Options{})
	if err != nil {
		t.Fatal(err)
	}
	pid := first.PID()
	// Tender exits for an update: the process keeps running.
	first.Detach()
	if !alive(pid) {
		t.Fatal("Detach stopped the process")
	}

	var rec recorder
	second, err := Start(s, Options{BaseBackoff: 50 * time.Millisecond, OnEvent: rec.add})
	if err != nil {
		t.Fatal(err)
	}
	if second.PID() != pid || rec.kinds()[0] != EventAdopted {
		t.Fatalf("got pid %d and events %v, want pid %d adopted", second.PID(), rec.kinds(), pid)
	}

	// The adopted process crashes: the new supervisor notices and restarts it.
	syscall.Kill(pid, syscall.SIGKILL)
	waitFor(t, "a restart", func() bool { return second.State() == Running && second.PID() != pid })
	if got := rec.kinds(); !equalKinds(got, []EventKind{EventAdopted, EventCrashed, EventStarted}) {
		t.Fatalf("events %v", got)
	}
	newPID := second.PID()
	second.Stop()
	if alive(newPID) {
		t.Fatal("restarted process still running after Stop")
	}
}

func TestAdoptedProcessStops(t *testing.T) {
	dir := t.TempDir()
	s := spec(t, dir, "exec sleep 60")
	first, err := Start(s, Options{})
	if err != nil {
		t.Fatal(err)
	}
	pid := first.PID()
	first.Detach()
	second, err := Start(s, Options{})
	if err != nil {
		t.Fatal(err)
	}
	second.Stop()
	if alive(pid) {
		t.Fatal("adopted process still running after Stop")
	}
}

func TestChangedArgumentsReplaceRecordedProcess(t *testing.T) {
	dir := t.TempDir()
	first, err := Start(spec(t, dir, "exec sleep 60"), Options{})
	if err != nil {
		t.Fatal(err)
	}
	oldPID := first.PID()
	first.Detach()

	second, err := Start(spec(t, dir, "exec sleep 61"), Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer second.Stop()
	if second.PID() == oldPID || alive(oldPID) {
		t.Fatalf("old process %d alive %v, new pid %d; want the old one stopped and replaced", oldPID, alive(oldPID), second.PID())
	}
}

func TestStalePIDFileIsNotAdoptedOrKilled(t *testing.T) {
	dir := t.TempDir()
	s := spec(t, dir, "exec sleep 60")
	// The recorded pid now belongs to another process: this test.
	if err := writePIDFile(s.PIDFile, pidFile{PID: os.Getpid(), Start: "Thu Jan  1 00:00:00 1970", Path: s.Path, Args: s.Args}); err != nil {
		t.Fatal(err)
	}
	var rec recorder
	p, err := Start(s, Options{OnEvent: rec.add})
	if err != nil {
		t.Fatal(err)
	}
	defer p.Stop()
	if p.PID() == os.Getpid() || rec.kinds()[0] != EventStarted {
		t.Fatalf("pid %d, events %v; want a new process", p.PID(), rec.kinds())
	}
}

func equalKinds(a, b []EventKind) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// A process that needs a peer crashes when the peer goes away. While Ready
// says no, it isn't restarted and the crash doesn't count; once Ready says
// yes it restarts, and crashes count again.
func TestRestartWaitsForReady(t *testing.T) {
	dir := t.TempDir()
	var rec recorder
	var mu sync.Mutex
	ready := false
	setReady := func(v bool) { mu.Lock(); ready = v; mu.Unlock() }
	opts := Options{
		MaxCrashes: 2, BaseBackoff: 10 * time.Millisecond, ReadyEvery: 10 * time.Millisecond,
		Ready:   func() bool { mu.Lock(); defer mu.Unlock(); return ready },
		OnEvent: rec.add,
	}
	p, err := Start(spec(t, dir, "exit 3"), opts)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Stop()
	waitFor(t, "the first crash", func() bool { return len(rec.kinds()) >= 2 })
	time.Sleep(300 * time.Millisecond) // 30 Ready checks
	if got := rec.kinds(); !equalKinds(got, []EventKind{EventStarted, EventCrashed}) || p.State() != Restarting {
		t.Fatalf("while not ready: events %v, state %s; want one start and one crash, restarting", got, p.State())
	}
	rec.mu.Lock()
	uncounted := rec.events[1].Crashes
	rec.mu.Unlock()
	if uncounted != 0 {
		t.Fatalf("a crash while not ready counted: %d", uncounted)
	}

	setReady(true)
	select {
	case <-p.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("never marked failed")
	}
	// Two counted crashes after the uncounted one reach MaxCrashes 2.
	want := []EventKind{EventStarted, EventCrashed, EventStarted, EventCrashed, EventStarted, EventCrashed, EventFailed}
	if got := rec.kinds(); !equalKinds(got, want) {
		t.Fatalf("events %v, want %v", got, want)
	}
}

// A crash doesn't count when Lost says a peer went away during that run,
// even though Ready already says yes again; once nothing is lost, crashes
// count and the process fails.
func TestCrashAfterPeerLeftDoesNotCount(t *testing.T) {
	var rec recorder
	var mu sync.Mutex
	left := time.Now().Add(time.Hour) // a peer leaves during every run
	opts := Options{
		MaxCrashes: 2, BaseBackoff: 10 * time.Millisecond,
		Ready:   func() bool { return true },
		Lost:    func(since time.Time) bool { mu.Lock(); defer mu.Unlock(); return left.After(since) },
		OnEvent: rec.add,
	}
	p, err := Start(spec(t, t.TempDir(), "sleep 0.05; exit 3"), opts)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Stop()
	waitFor(t, "three crashes", func() bool { return len(rec.kinds()) >= 6 })
	if p.State() == Failed {
		t.Fatal("failed after crashes caused by a peer leaving")
	}
	mu.Lock()
	left = time.Time{}
	mu.Unlock()
	select {
	case <-p.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("never marked failed once crashes counted")
	}
	rec.mu.Lock()
	defer rec.mu.Unlock()
	if last := rec.events[len(rec.events)-1]; last.Kind != EventFailed || last.Crashes != 2 {
		t.Errorf("last event %+v, want failed after 2 counted crashes", last)
	}
}

// Explain reads only what the run that just ended wrote: an unfixable error
// an earlier run left in the log doesn't fail a new run, and one from the
// current run fails the process at once, before its restarts run out.
func TestExplainFailsFastOnlyOnThisRunsOutput(t *testing.T) {
	dir := t.TempDir()
	s := spec(t, dir, `if [ -e `+dir+`/ran ]; then echo "boom: unfixable"; else touch `+dir+`/ran; echo transient; fi; exit 1`)
	if err := os.WriteFile(s.LogFile, []byte("old run: unfixable\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	var rec recorder
	p, err := Start(s, Options{BaseBackoff: 10 * time.Millisecond, MaxCrashes: 3, OnEvent: rec.add,
		Explain: func(out string) (string, bool) {
			line := strings.TrimSpace(out)
			return line, strings.Contains(out, "unfixable")
		}})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-p.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("process did not fail")
	}
	want := []EventKind{EventStarted, EventCrashed, EventStarted, EventFailed}
	if got := rec.kinds(); !equalKinds(got, want) {
		t.Fatalf("events %v, want %v", got, want)
	}
	rec.mu.Lock()
	defer rec.mu.Unlock()
	crash, failed := rec.events[1], rec.events[3]
	if crash.Fatal || !strings.HasSuffix(crash.Err.Error(), ": transient") {
		t.Errorf("first crash: fatal %v, err %v; want the run's own line, not fatal", crash.Fatal, crash.Err)
	}
	if !failed.Fatal || failed.Crashes != 2 || !strings.HasSuffix(failed.Err.Error(), ": boom: unfixable") {
		t.Errorf("failure: fatal %v after %d crashes, err %v; want fatal after 2 with this run's line", failed.Fatal, failed.Crashes, failed.Err)
	}
}
