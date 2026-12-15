package service

import (
	"encoding/xml"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/state"
)

const (
	daemonDir = "/Library/LaunchDaemons"
	logDir    = "/Library/Logs/Tender"
)

type launchd struct{}

func label(name string) string     { return "com.hickoryflow." + name }
func plistPath(name string) string { return filepath.Join(daemonDir, label(name)+".plist") }
func target(name string) string    { return "system/" + label(name) }

// LogPath is where launchd writes the service's output on macOS. On Linux the
// output goes to the journal: journalctl -u <name>.
func LogPath(name string) string { return filepath.Join(logDir, name+".log") }

// renderPlist returns the launchd daemon plist for s.
//
//   - RunAtLoad starts Tender when launchd loads the plist, which it does for
//     every file in /Library/LaunchDaemons at boot.
//   - KeepAlive/SuccessfulExit=false restarts Tender after a crash or a kill,
//     but not after a clean exit.
//   - AbandonProcessGroup keeps launchd from killing the runtime processes
//     Tender started when Tender exits, so the next Tender adopts them.
func renderPlist(s Spec) string {
	esc := func(v string) string {
		var b strings.Builder
		xml.EscapeText(&b, []byte(v))
		return b.String()
	}
	str := func(v string) string { return "<string>" + esc(v) + "</string>" }
	var b strings.Builder
	b.WriteString(`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
`)
	b.WriteString("\t<key>Label</key>\n\t" + str(label(s.Name)) + "\n")
	b.WriteString("\t<key>ProgramArguments</key>\n\t<array>\n")
	for _, a := range append([]string{s.Program}, s.Args...) {
		b.WriteString("\t\t" + str(a) + "\n")
	}
	b.WriteString("\t</array>\n")
	if len(s.Env) > 0 {
		keys := make([]string, 0, len(s.Env))
		for k := range s.Env {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		b.WriteString("\t<key>EnvironmentVariables</key>\n\t<dict>\n")
		for _, k := range keys {
			b.WriteString("\t\t<key>" + esc(k) + "</key>\n\t\t" + str(s.Env[k]) + "\n")
		}
		b.WriteString("\t</dict>\n")
	}
	b.WriteString(`	<key>RunAtLoad</key>
	<true/>
	<key>KeepAlive</key>
	<dict>
		<key>SuccessfulExit</key>
		<false/>
	</dict>
	<key>ThrottleInterval</key>
	<integer>5</integer>
	<key>AbandonProcessGroup</key>
	<true/>
	<key>ExitTimeOut</key>
	<integer>60</integer>
`)
	b.WriteString("\t<key>StandardOutPath</key>\n\t" + str(LogPath(s.Name)) + "\n")
	b.WriteString("\t<key>StandardErrorPath</key>\n\t" + str(LogPath(s.Name)) + "\n")
	b.WriteString("</dict>\n</plist>\n")
	return b.String()
}

func launchctl(args ...string) (string, error) {
	out, err := exec.Command("launchctl", args...).CombinedOutput()
	if err != nil {
		return string(out), fmt.Errorf("launchctl %s: %w: %s", strings.Join(args, " "), err, strings.TrimSpace(string(out)))
	}
	return string(out), nil
}

func loaded(name string) bool {
	_, err := launchctl("print", target(name))
	return err == nil
}

func (launchd) Install(s Spec) error {
	if err := s.validate(); err != nil {
		return err
	}
	if err := needRoot(); err != nil {
		return err
	}
	if err := os.MkdirAll(logDir, 0o755); err != nil {
		return err
	}
	// launchd refuses a daemon plist that is not owned by root or that others
	// can write. Root creates it here, so it is owned by root:wheel.
	if err := state.WriteFile(plistPath(s.Name), []byte(renderPlist(s)), 0o644); err != nil {
		return err
	}
	// A loaded job keeps its old definition until it is booted out, and an
	// earlier `launchctl disable` would stop it loading at boot.
	if loaded(s.Name) {
		if _, err := launchctl("bootout", target(s.Name)); err != nil {
			return err
		}
	}
	_, err := launchctl("enable", target(s.Name))
	return err
}

func (launchd) Uninstall(name string) error {
	if err := needRoot(); err != nil {
		return err
	}
	if loaded(name) {
		if _, err := launchctl("bootout", target(name)); err != nil {
			return err
		}
	}
	if err := os.Remove(plistPath(name)); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

// Start loads the job, which starts it through RunAtLoad, or starts it again
// if it is loaded and not running.
func (launchd) Start(name string) error {
	if err := needRoot(); err != nil {
		return err
	}
	if loaded(name) {
		_, err := launchctl("kickstart", target(name))
		return err
	}
	_, err := launchctl("bootstrap", "system", plistPath(name))
	return err
}

// Restart kills the running job and starts it again. Runtimes keep running
// through AbandonProcessGroup and their own process groups.
func (m launchd) Restart(name string) error {
	if err := needRoot(); err != nil {
		return err
	}
	if !loaded(name) {
		return m.Start(name)
	}
	_, err := launchctl("kickstart", "-k", target(name))
	return err
}

// Stop unloads the job: with KeepAlive set, launchd would restart a process
// that was only signalled. The plist stays, so the job loads again at boot.
func (launchd) Stop(name string) error {
	if err := needRoot(); err != nil {
		return err
	}
	if !loaded(name) {
		return nil
	}
	_, err := launchctl("bootout", target(name))
	return err
}

func (launchd) Status(name string) (Status, error) {
	var st Status
	if _, err := os.Stat(plistPath(name)); err == nil {
		st.Installed = true
		st.Enabled = true
		if out, err := launchctl("print-disabled", "system"); err == nil &&
			strings.Contains(out, `"`+label(name)+`" => disabled`) {
			st.Enabled = false
		}
	}
	out, err := launchctl("print", target(name))
	if err != nil {
		return st, nil // not loaded
	}
	st.Running, st.PID = parsePrint(out)
	return st, nil
}

// parsePrint reads whether a job runs, and its pid, from `launchctl print`.
func parsePrint(out string) (running bool, pid int) {
	// Read only the job's own keys, indented by one tab: nested blocks such as
	// "resource coalition" have a state of their own.
	for _, line := range strings.Split(out, "\n") {
		if !strings.HasPrefix(line, "\t") || strings.HasPrefix(line, "\t\t") {
			continue
		}
		k, v, ok := strings.Cut(strings.TrimSpace(line), " = ")
		switch {
		case !ok:
		case k == "state":
			running = v == "running"
		case k == "pid":
			pid, _ = strconv.Atoi(v)
		}
	}
	if !running {
		pid = 0
	}
	return running, pid
}
