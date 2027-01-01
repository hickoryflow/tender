package service

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/state"
)

const unitDir = "/etc/systemd/system"

type systemd struct{}

func unitPath(name string) string { return filepath.Join(unitDir, name+".service") }

// renderUnit returns the unit file for s.
//
//   - Restart=on-failure restarts Tender after a crash or a kill, but not after
//     a clean exit or `systemctl stop`.
//   - StartLimitIntervalSec=0 keeps systemd retrying forever; by default it
//     gives up after five starts in ten seconds.
//   - KillMode=process signals only Tender on stop and restart, so the runtime
//     processes it started keep serving and the next Tender adopts them.
//   - LimitMEMLOCK=infinity lets a vLLM pool rank's NCCL pin the memory it
//     registers with the RDMA device.
//   - OOMPolicy=continue: when the kernel kills a runtime for memory, Tender
//     keeps running and counts it as that model's crash. systemd's default,
//     stop, restarted Tender instead, which reloaded the model with a fresh
//     crash count, in a loop. EnsureOOMPolicy adds it to older units.
func renderUnit(s Spec) string {
	var b strings.Builder
	b.WriteString("[Unit]\n")
	b.WriteString("Description=Tender, the Roundhouse node client\n")
	b.WriteString("Wants=network-online.target\n")
	b.WriteString("After=network-online.target\n")
	b.WriteString("StartLimitIntervalSec=0\n\n")
	b.WriteString("[Service]\n")
	b.WriteString("Type=simple\n")
	b.WriteString("ExecStart=" + systemdQuote(s.Program))
	for _, a := range s.Args {
		b.WriteString(" " + systemdQuote(a))
	}
	b.WriteString("\n")
	keys := make([]string, 0, len(s.Env))
	for k := range s.Env {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		b.WriteString("Environment=" + systemdQuote(k+"="+s.Env[k]) + "\n")
	}
	b.WriteString("Restart=on-failure\n")
	b.WriteString("RestartSec=5\n")
	b.WriteString("KillMode=process\n")
	b.WriteString("LimitMEMLOCK=infinity\n")
	b.WriteString("OOMPolicy=continue\n")
	b.WriteString("TimeoutStopSec=60\n\n")
	b.WriteString("[Install]\n")
	b.WriteString("WantedBy=multi-user.target\n")
	return b.String()
}

// systemdQuote quotes one word for ExecStart= or Environment=, escaping the
// characters systemd would otherwise expand: % specifiers and $ variables.
func systemdQuote(s string) string {
	s = strings.ReplaceAll(s, "%", "%%")
	s = strings.ReplaceAll(s, "$", "$$")
	if s != "" && !strings.ContainsAny(s, " \t\"'\\") {
		return s
	}
	s = strings.ReplaceAll(s, `\`, `\\`)
	s = strings.ReplaceAll(s, `"`, `\"`)
	return `"` + s + `"`
}

func systemctl(args ...string) (string, error) {
	out, err := exec.Command("systemctl", args...).CombinedOutput()
	if err != nil {
		return string(out), fmt.Errorf("systemctl %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(string(out)))
	}
	return string(out), nil
}

// oomDropIn is the drop-in EnsureOOMPolicy writes.
const oomDropIn = "[Service]\nOOMPolicy=continue\n"

// EnsureOOMPolicy gives the systemd service this process runs in, when it is
// one `tender install` wrote, OOMPolicy=continue through a drop-in, since a
// self-update never rewrites the unit. systemd reads it at the daemon-reload,
// also for the running service. Elsewhere, or without root, it does nothing.
func EnsureOOMPolicy() error {
	b, err := os.ReadFile("/proc/self/cgroup")
	if err != nil || os.Geteuid() != 0 {
		return nil
	}
	name := ""
	for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		if p, ok := strings.CutPrefix(line, "0::"); ok {
			name, _ = strings.CutSuffix(filepath.Base(p), ".service")
			if name == filepath.Base(p) {
				name = ""
			}
		}
	}
	if name == "" {
		return nil
	}
	if _, err := os.Stat(unitPath(name)); err != nil {
		return nil
	}
	path := filepath.Join(unitPath(name)+".d", "oom-policy.conf")
	if cur, err := os.ReadFile(path); err == nil && string(cur) == oomDropIn {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	if err := state.WriteFile(path, []byte(oomDropIn), 0o644); err != nil {
		return err
	}
	_, err = systemctl("daemon-reload")
	return err
}

func (systemd) Install(s Spec) error {
	if err := s.validate(); err != nil {
		return err
	}
	if err := needRoot(); err != nil {
		return err
	}
	if err := state.WriteFile(unitPath(s.Name), []byte(renderUnit(s)), 0o644); err != nil {
		return err
	}
	if _, err := systemctl("daemon-reload"); err != nil {
		return err
	}
	_, err := systemctl("enable", s.Name+".service")
	return err
}

func (m systemd) Uninstall(name string) error {
	if err := needRoot(); err != nil {
		return err
	}
	st, err := m.Status(name)
	if err != nil || !st.Installed {
		return err
	}
	if _, err := systemctl("disable", "--now", name+".service"); err != nil {
		return err
	}
	if err := os.Remove(unitPath(name)); err != nil && !os.IsNotExist(err) {
		return err
	}
	if _, err := systemctl("daemon-reload"); err != nil {
		return err
	}
	systemctl("reset-failed", name+".service") // fails when nothing is recorded
	return nil
}

func (systemd) Start(name string) error {
	if err := needRoot(); err != nil {
		return err
	}
	_, err := systemctl("start", name+".service")
	return err
}

// Restart signals only Tender (KillMode=process), so runtimes keep running.
func (systemd) Restart(name string) error {
	if err := needRoot(); err != nil {
		return err
	}
	_, err := systemctl("restart", name+".service")
	return err
}

func (systemd) Stop(name string) error {
	if err := needRoot(); err != nil {
		return err
	}
	_, err := systemctl("stop", name+".service")
	return err
}

func (systemd) Status(name string) (Status, error) {
	out, err := systemctl("show", name+".service", "--property=LoadState,ActiveState,MainPID,UnitFileState")
	if err != nil {
		return Status{}, err
	}
	props := map[string]string{}
	for _, line := range strings.Split(out, "\n") {
		if k, v, ok := strings.Cut(line, "="); ok {
			props[k] = v
		}
	}
	pid, _ := strconv.Atoi(props["MainPID"])
	st := Status{
		Installed: props["LoadState"] == "loaded",
		Enabled:   props["UnitFileState"] == "enabled",
		Running:   props["ActiveState"] == "active" && pid > 0,
	}
	if st.Running {
		st.PID = pid
	}
	return st, nil
}
