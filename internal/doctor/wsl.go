package doctor

import (
	"bufio"
	"context"
	"net"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// windows is what WSL can read of the Windows side: the user's .wslconfig
// and whether a scheduled task starts WSL when Windows starts.
type windows struct {
	wslconfig string            // Linux path of %UserProfile%\.wslconfig; empty when the profile was not found
	settings  map[string]string // "section.key", both lowercase
	tasks     string            // schtasks output, lowercase
	tasksErr  error
}

func readWindows() *windows {
	w := &windows{settings: map[string]string{}}
	w.wslconfig = wslconfigPath()
	if f, err := os.Open(w.wslconfig); err == nil {
		section := ""
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			switch {
			case line == "" || line[0] == '#' || line[0] == ';':
			case line[0] == '[':
				section = strings.ToLower(strings.Trim(line, "[] "))
			default:
				k, v, _ := strings.Cut(line, "=")
				v, _, _ = strings.Cut(v, "#")
				w.settings[section+"."+strings.ToLower(strings.TrimSpace(k))] = strings.Trim(strings.TrimSpace(v), `"`)
			}
		}
		f.Close()
	}
	out, err := windowsCommand("schtasks.exe", "/query", "/fo", "csv", "/v", "/nh")
	w.tasks, w.tasksErr = strings.ToLower(out), err
	return w
}

// wslconfigPath finds %UserProfile%\.wslconfig through Windows interop, or
// else the only one under /mnt/c/Users.
func wslconfigPath() string {
	if profile, err := windowsCommand("cmd.exe", "/c", "echo %USERPROFILE%"); err == nil {
		profile = strings.TrimSpace(profile)
		if out, err := exec.Command("wslpath", "-u", profile).Output(); err == nil && !strings.Contains(profile, "%") {
			return filepath.Join(strings.TrimSpace(string(out)), ".wslconfig")
		}
	}
	if found, _ := filepath.Glob("/mnt/c/Users/*/.wslconfig"); len(found) == 1 {
		return found[0]
	}
	return ""
}

// windowsCommand runs a Windows program from /mnt/c, since Windows refuses a
// Linux working directory.
func windowsCommand(name string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.Dir = "/mnt/c"
	out, err := cmd.Output()
	return string(out), err
}

func (w *windows) where() string {
	if w.wslconfig == "" {
		return `%UserProfile%\.wslconfig in Windows`
	}
	return w.wslconfig + ` (%UserProfile%\.wslconfig in Windows)`
}

// idle checks that WSL keeps this distribution running when no window is
// open. systemd services do not keep it alive; instanceIdleTimeout=-1 does,
// and the VM stays up while any distribution runs.
func (w *windows) idle() Check {
	const name = "WSL idle"
	fix := `Add "instanceIdleTimeout=-1" under "[general]" and "vmIdleTimeout=-1" under "[wsl2]" in ` + w.where() + `, then run "wsl --shutdown" in Windows.`
	if w.wslconfig == "" {
		return warn(name, "Couldn't find your Windows .wslconfig, so WSL may stop this node when no window is open", fix)
	}
	v, set := w.settings["general.instanceidletimeout"]
	if n, err := strconv.Atoi(v); set && err == nil && n < 0 {
		return pass(name, "WSL keeps running when no window is open (instanceIdleTimeout="+v+")")
	}
	if !set {
		v = "15000, the default"
	}
	return warn(name, "WSL stops this distribution soon after the last window closes (instanceIdleTimeout="+v+"), which takes the node offline", fix)
}

// startupRe matches a task that runs wsl.exe with arguments, such as
// "wsl.exe -d Ubuntu --exec true".
var startupRe = regexp.MustCompile(`\bwsl(\.exe)?"?\s+-`)

func (w *windows) startup() Check {
	const name = "WSL startup"
	fix := `In PowerShell, run: schtasks /create /tn "Start WSL for Tender" /sc onlogon /tr "wsl.exe -d <distro> --exec /bin/true"`
	switch {
	case w.tasksErr != nil:
		return warn(name, "Couldn't list Windows scheduled tasks, so it is unknown whether WSL starts with Windows", fix)
	case !startupRe.MatchString(w.tasks):
		return warn(name, "No Windows scheduled task starts WSL, so after a restart the node stays offline until someone opens WSL", fix)
	}
	return pass(name, "A Windows scheduled task starts WSL")
}

// network warns when other machines likely cannot reach the proxy: WSL's
// default NAT networking hides it behind Windows, unless Roundhouse reaches
// it over Tailscale running inside WSL.
func (w *windows) network(proxyURL string) Check {
	const name = "WSL network"
	mode := strings.ToLower(w.settings["wsl2.networkingmode"])
	if mode == "mirrored" {
		return pass(name, "WSL shares Windows' network (networkingMode=mirrored)")
	}
	if u, err := url.Parse(proxyURL); err == nil && proxyURL != "" {
		if isTailscale(u.Hostname()) {
			return pass(name, "Roundhouse reaches this node over Tailscale")
		}
	} else if tailscaleAddr() {
		return pass(name, "This node has a Tailscale address")
	}
	if mode == "" {
		mode = "nat, the default"
	}
	return warn(name, "WSL hides this node behind Windows (networkingMode="+mode+"), so Roundhouse likely can't reach its proxy",
		`Add "[wsl2]" and "networkingMode=mirrored" to `+w.where()+` and run "wsl --shutdown", or join over Tailscale inside WSL.`)
}

func tailscaleAddr() bool {
	addrs, _ := net.InterfaceAddrs()
	for _, a := range addrs {
		if n, ok := a.(*net.IPNet); ok && isTailscale(n.IP.String()) {
			return true
		}
	}
	return false
}
