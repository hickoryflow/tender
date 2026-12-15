package service

import (
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

// TestInstallRestartUninstall installs a real service with the system service
// manager, so it runs only as root with TENDER_SERVICE_TEST=1:
//
//	go test -c -o /tmp/service.test ./internal/service
//	sudo TENDER_SERVICE_TEST=1 /tmp/service.test -test.v -test.run Install
//
// The service runs this test binary as TestHelperService, which starts a child
// process standing in for a model runtime.
func TestInstallRestartUninstall(t *testing.T) {
	if os.Getenv("TENDER_SERVICE_TEST") != "1" {
		t.Skip("set TENDER_SERVICE_TEST=1 and run as root to install a real service")
	}
	m, err := New()
	if err != nil {
		t.Fatal(err)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir, err := os.MkdirTemp("", "tender-svctest-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	const name = "tender-svctest"
	s := Spec{
		Name: name, Program: exe, Args: []string{"-test.run=^TestHelperService$"},
		Env: map[string]string{"TENDER_SERVICE_HELPER": dir},
	}
	defer m.Uninstall(name)

	if err := m.Install(s); err != nil {
		t.Fatal(err)
	}
	st := mustStatus(t, m, name)
	t.Logf("after install: %+v", st)
	if !st.Installed || !st.Enabled || st.Running {
		t.Fatalf("after install: %+v, want installed, enabled and not running", st)
	}

	if err := m.Start(name); err != nil {
		t.Fatal(err)
	}
	first := waitRunning(t, m, name, 0)
	t.Logf("started: pid %d", first)
	child := waitChild(t, dir)
	defer syscall.Kill(child, syscall.SIGKILL)

	if err := syscall.Kill(first, syscall.SIGKILL); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	second := waitRunning(t, m, name, first)
	t.Logf("killed pid %d with SIGKILL; restarted as pid %d after %v", first, second, time.Since(start).Round(time.Millisecond))
	if syscall.Kill(child, 0) != nil {
		t.Errorf("runtime stand-in pid %d died with Tender; it must survive a restart", child)
	} else {
		t.Logf("runtime stand-in pid %d survived the restart", child)
	}

	if err := m.Stop(name); err != nil {
		t.Fatal(err)
	}
	time.Sleep(7 * time.Second) // longer than the restart delay
	if st := mustStatus(t, m, name); st.Running || !st.Installed {
		t.Fatalf("after stop and 7s: %+v, want installed and not running", st)
	}
	t.Log("stopped: stays down")

	if err := m.Uninstall(name); err != nil {
		t.Fatal(err)
	}
	if st := mustStatus(t, m, name); st != (Status{}) {
		t.Fatalf("after uninstall: %+v, want nothing", st)
	}
	for _, p := range []string{unitPath(name), plistPath(name)} {
		if _, err := os.Stat(p); err == nil {
			t.Errorf("%s still exists after uninstall", p)
		}
	}
	if err := m.Uninstall(name); err != nil {
		t.Errorf("second uninstall: %v", err)
	}
	t.Log("uninstalled")
}

// TestHelperService is the program the service manager runs. It starts one
// long-lived child, as Tender starts a runtime, then waits for SIGTERM.
func TestHelperService(t *testing.T) {
	dir := os.Getenv("TENDER_SERVICE_HELPER")
	if dir == "" {
		t.Skip("service helper only")
	}
	pidFile := filepath.Join(dir, "child.pid")
	if _, err := os.Stat(pidFile); err != nil {
		cmd := exec.Command("sleep", "600")
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		os.WriteFile(pidFile, []byte(strconv.Itoa(cmd.Process.Pid)), 0o644)
	}
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGTERM)
	<-sig
	os.Exit(0) // a clean exit, as Tender makes on SIGTERM
}

func mustStatus(t *testing.T, m Manager, name string) Status {
	t.Helper()
	st, err := m.Status(name)
	if err != nil {
		t.Fatal(err)
	}
	return st
}

// waitRunning waits up to 30s for the service to run with a PID other than not.
func waitRunning(t *testing.T, m Manager, name string, not int) int {
	t.Helper()
	for deadline := time.Now().Add(30 * time.Second); time.Now().Before(deadline); time.Sleep(200 * time.Millisecond) {
		if st := mustStatus(t, m, name); st.Running && st.PID != not {
			return st.PID
		}
	}
	t.Fatalf("service not running with a new pid after 30s: %+v", mustStatus(t, m, name))
	return 0
}

func waitChild(t *testing.T, dir string) int {
	t.Helper()
	for i := 0; i < 50; i++ {
		if b, err := os.ReadFile(filepath.Join(dir, "child.pid")); err == nil {
			if pid, err := strconv.Atoi(strings.TrimSpace(string(b))); err == nil {
				return pid
			}
		}
		time.Sleep(100 * time.Millisecond)
	}
	t.Fatal("service did not start its child")
	return 0
}
