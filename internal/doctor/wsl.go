package doctor

import (
	"net"
	"net/url"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/wslsetup"
)

// windows is what WSL can read of the Windows side: the user's .wslconfig
// and whether a scheduled task starts this distribution. It reads them as
// wslsetup, which tender join uses to set them, writes them.
type windows struct {
	wslconfig string            // Linux path of %UserProfile%\.wslconfig; empty when the profile was not found
	settings  map[string]string // "section.key", both lowercase
	tasks     string            // schtasks output
	tasksErr  error
}

func readWindows() *windows {
	w := &windows{wslconfig: wslsetup.WSLConfigPath()}
	w.settings = wslsetup.ReadConfig(w.wslconfig)
	w.tasks, w.tasksErr = wslsetup.ListTasks()
	return w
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

func (w *windows) startup() Check {
	const name = "WSL startup"
	distro := wslsetup.Distro()
	if distro == "" {
		distro = "<distro>"
	}
	fix := `In Windows Task Scheduler, add a task that runs "wsl.exe -d ` + distro + ` --exec /bin/true" when you sign in.`
	switch {
	case w.tasksErr != nil:
		return warn(name, "Couldn't list Windows scheduled tasks, so it is unknown whether WSL starts with Windows", fix)
	case !wslsetup.StartsWSL(w.tasks, distro):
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
