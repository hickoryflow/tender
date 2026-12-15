package supervise

import (
	"os"
	"path/filepath"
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
