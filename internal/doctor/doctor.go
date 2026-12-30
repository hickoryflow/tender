// Package doctor checks whether this machine can run a Tender node and, once
// it has joined, whether the node works. Each check says in plain words what
// it found and, when something is wrong, the one thing to do about it. Tender
// never installs drivers, so the checks only explain; tender join sets up WSL
// and Windows through internal/wslsetup, and these checks read the same settings.
package doctor

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	goruntime "runtime"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/hickoryflow/tender/internal/config"
	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/control"
	"github.com/hickoryflow/tender/internal/identity"
	"github.com/hickoryflow/tender/internal/node"
	"github.com/hickoryflow/tender/internal/nvidia"
	"github.com/hickoryflow/tender/internal/runtime/pyrt"
	"github.com/hickoryflow/tender/internal/runtime/vllm"
	"github.com/hickoryflow/tender/internal/service"
	"github.com/hickoryflow/tender/internal/state"
)

type Level int

const (
	Pass Level = iota
	Warn       // works, but not as well as it could, or could not be checked
	Fail       // the node cannot work until this is fixed
)

// Check is the result of one check.
type Check struct {
	Name  string
	Level Level
	Found string // what is true, in plain words
	Fix   string // one sentence; empty on Pass
}

// Input is what the checks look at.
type Input struct {
	Config     config.Config
	ConfigPath string
	// ProxyURL is where Roundhouse reaches the proxy. A joined node's state
	// file holds the one it enrolled with, which wins over this.
	ProxyURL string
	// Joining is set by tender join before it enrolls: the Roundhouse and
	// service checks are skipped and the proxy port must be free.
	Joining bool
}

// Minimums below which a check fails or warns.
const (
	minRoomGB   = 5       // too little for even a small model
	warnMemMB   = 7 << 10 // an 8 GB machine reports a little less
	callTimeout = 10 * time.Second
)

// Run runs every check that applies to this machine, in the order a person
// would fix them.
func Run(in Input) []Check {
	wsl := goruntime.GOOS == "linux" && service.IsWSL()
	hw := node.ReadHardware(existingDir(in.Config.ModelDir))
	cs := []Check{system(), serviceManager(), gpu(wsl)}
	if hw.Accelerator == "nvidia" {
		cs = append(cs, cuda(in.Config.RuntimesDir))
	}
	cs = append(cs, memory(hw.MemoryTotalMB, hw.MemoryFreeMB), disk(in, hw.DiskFreeMB))
	if t := temperatures(hw); t != "" {
		cs = append(cs, pass("Temperature", t))
	}
	if w := hw.GPUPowerW; w != nil {
		cs = append(cs, pass("GPU power", fmt.Sprintf("%.1f W", *w)))
	}
	var win *windows
	if wsl {
		win = readWindows()
		cs = append(cs, win.idle(), win.startup())
	}
	joined := in.Config.RoundhouseURL != "" && !in.Joining
	var st *state.State
	var stErr error
	if joined {
		if st, stErr = state.Load(in.Config.StateFile); stErr == nil && st.ProxyURL != "" {
			in.ProxyURL = st.ProxyURL
		}
	}
	cs = append(cs, proxy(in, joined))
	if wsl {
		cs = append(cs, win.network(in.ProxyURL))
	}
	switch {
	case joined:
		cs = append(cs, roundhouse(in.Config, st, stErr), serviceRunning(), proxyAnswers(in.ProxyURL))
	case !in.Joining:
		cs = append(cs, pass("Roundhouse", "Not joined yet; Roundhouse and the service are checked after tender join"))
	}
	return cs
}

// Print writes the checks one per line, with the fix under any that did not
// pass, and returns how many failed.
func Print(w io.Writer, cs []Check) (failed int) {
	for _, c := range cs {
		tag := map[Level]string{Pass: "ok", Warn: "warn", Fail: "FAIL"}[c.Level]
		fmt.Fprintf(w, "%-5s %-16s %s\n", tag, c.Name, c.Found)
		if c.Fix != "" {
			fmt.Fprintf(w, "%-5s %-16s Fix: %s\n", "", "", c.Fix)
		}
		if c.Level == Fail {
			failed++
		}
	}
	return failed
}

// temperatures describes the sensors the heartbeat reports, or "" when none.
func temperatures(hw contract.Hardware) string {
	var parts []string
	if t := hw.CPUTemperatureC; t != nil {
		parts = append(parts, fmt.Sprintf("CPU %d °C", *t))
	}
	if t := hw.GPUTemperatureC; t != nil {
		parts = append(parts, fmt.Sprintf("GPU %d °C", *t))
	}
	return strings.Join(parts, ", ")
}

func pass(name, found string) Check { return Check{Name: name, Found: found} }
func warn(name, found, fix string) Check {
	return Check{Name: name, Level: Warn, Found: found, Fix: fix}
}
func fail(name, found, fix string) Check {
	return Check{Name: name, Level: Fail, Found: found, Fix: fix}
}

func system() Check {
	const name = "System"
	goos, arch := goruntime.GOOS, goruntime.GOARCH
	switch {
	case goos == "darwin" && arch == "arm64":
		return pass(name, "macOS on Apple silicon")
	case goos == "darwin":
		return fail(name, "macOS on an Intel Mac, which Tender does not support", "Use a Mac with Apple silicon, or a Linux machine.")
	case goos != "linux" || (arch != "amd64" && arch != "arm64"):
		return fail(name, fmt.Sprintf("%s on %s, which Tender does not support", goos, arch), "Use Linux on x86_64 or arm64, WSL 2 on Windows, or a Mac with Apple silicon.")
	}
	label := map[string]string{"amd64": "x86_64", "arm64": "arm64"}[arch]
	if _, err := service.New(); errors.Is(err, service.ErrWSL1) {
		return fail(name, "Linux on WSL 1, which Tender does not support", `In Windows, run "wsl --set-version <distro> 2" to convert this distribution to WSL 2.`)
	}
	if service.IsWSL() {
		return pass(name, "Linux "+label+" on WSL 2")
	}
	return pass(name, "Linux "+label)
}

func serviceManager() Check {
	const name = "Service manager"
	_, err := service.New()
	switch {
	case err == nil && goruntime.GOOS == "darwin":
		return pass(name, "launchd")
	case err == nil:
		return pass(name, "systemd is running")
	case errors.Is(err, service.ErrWSLNoSystemd):
		return fail(name, "systemd is not turned on in this WSL distribution, so Tender cannot run as a service", `Add "[boot]" and "systemd=true" to /etc/wsl.conf, run "wsl --shutdown" in Windows, then open the distribution again.`)
	case errors.Is(err, service.ErrNoSystemd):
		return fail(name, "systemd is not running, so Tender cannot run as a service", "Use a Linux distribution that starts with systemd, such as Ubuntu or Debian.")
	case errors.Is(err, service.ErrWSL1):
		return fail(name, "WSL 1 cannot run services", "Convert this distribution to WSL 2 (see System).")
	}
	return fail(name, err.Error(), "Use Linux or a Mac with Apple silicon.")
}

// gpu explains the NVIDIA driver on Linux and WSL. Tender uses the GPU through
// the driver the machine already has and never installs one.
func gpu(wsl bool) Check {
	const name = "GPU"
	if goruntime.GOOS == "darwin" {
		return pass(name, "Apple silicon; models use its shared memory")
	}
	smi := nvidia.SMI()
	if wsl {
		if !fileExists("/dev/dxg") {
			return pass(name, "Windows shares no GPU with WSL; models run on the CPU")
		}
		if smi == "" {
			return warn(name, "Windows shares a GPU with WSL, but no NVIDIA driver shows up in /usr/lib/wsl/lib, so models run on the CPU",
				`If this PC has an NVIDIA GPU, install the NVIDIA driver in Windows (not inside WSL), then run "wsl --shutdown".`)
		}
	} else {
		if !nvidiaPCI() {
			return pass(name, "No NVIDIA GPU; models run on the CPU")
		}
		if !fileExists("/proc/driver/nvidia") {
			return warn(name, "An NVIDIA GPU is installed, but its driver is not loaded, so models run on the CPU",
				"Install your distribution's NVIDIA driver (on Ubuntu: sudo ubuntu-drivers install), then reboot.")
		}
		if smi == "" {
			return fail(name, "The NVIDIA driver is loaded, but nvidia-smi is missing, so Tender cannot see the GPU",
				"Install the NVIDIA utilities that match the driver, such as the nvidia-utils package.")
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smi, "--query-gpu=name,driver_version", "--format=csv,noheader").CombinedOutput()
	if err != nil {
		first, _, _ := strings.Cut(strings.TrimSpace(string(out)), "\n")
		fix := "This usually means the driver was updated without a restart: restart the machine, and if that does not help, reinstall the NVIDIA driver."
		if wsl {
			fix = `Update the NVIDIA driver in Windows, then run "wsl --shutdown".`
		}
		return fail(name, "The NVIDIA driver does not work: nvidia-smi says "+strings.TrimSpace(first), fix)
	}
	gpus := strings.Split(strings.TrimSpace(string(out)), "\n")
	for i, g := range gpus {
		n, v, _ := strings.Cut(g, ",")
		gpus[i] = strings.TrimSpace(n) + " (driver " + strings.TrimSpace(v) + ")"
	}
	return pass(name, strings.Join(gpus, ", "))
}

// cuda compares the CUDA version the NVIDIA driver supports with what each
// installed vLLM CUDA build was made for, and with what the newest pinned
// vLLM needs. A driver older than a build runs its compiled kernels but
// can't compile its PTX, so Tender gives vLLM forward-compat libraries;
// the check says whether they are in use, refused by the GPU or not tried.
func cuda(runtimesDir string) Check {
	const name = "CUDA"
	driver, have := nvidia.Driver()
	if have == "" {
		return warn(name, "nvidia-smi doesn't say which CUDA version the driver supports, so vLLM's needs could not be checked",
			"Update the NVIDIA driver to a current one.")
	}
	found := fmt.Sprintf("Driver %s supports CUDA %s", driver, have)
	need := vllm.RequiredCUDA(vllm.PinnedVersion)
	var installed, short []string
	dirs, _ := filepath.Glob(filepath.Join(runtimesDir, "vllm", "*"))
	for _, dir := range dirs {
		m, err := pyrt.ReadMarker(dir)
		if err != nil || m.Accelerator != "cuda" {
			continue
		}
		toolkit := m.CUDA
		if toolkit == "" { // installed before Tender recorded it: read torch's +cuNNN
			if i := strings.Index(m.Packages, "+cu"); i >= 0 && len(m.Packages) >= i+6 {
				digits := m.Packages[i+3 : i+6]
				toolkit = digits[:2] + "." + digits[2:]
			}
		}
		if toolkit == "" {
			continue
		}
		installed = append(installed, fmt.Sprintf("vLLM %s (CUDA %s)", m.Version, toolkit))
		if vllm.OlderCUDA(have, toolkit) {
			short = append(short, "vLLM "+m.Version)
		}
		if vllm.OlderCUDA(need, toolkit) {
			need = toolkit
		}
	}
	if len(installed) > 0 {
		found += "; installed: " + strings.Join(installed, ", ")
	}
	if len(short) == 0 && !vllm.OlderCUDA(have, need) {
		return pass(name, found)
	}
	fix := fmt.Sprintf("Update the NVIDIA driver to one that supports CUDA %s or later, or use GGUF versions of models, which run on llama.cpp.", need)
	switch c, ok := vllm.ReadCompat(runtimesDir, need); {
	case ok && c.Usable:
		return pass(name, fmt.Sprintf("%s; vLLM runs with CUDA %s forward compatibility (driver %s user space, used only by vLLM)", found, c.CUDA, c.Driver))
	case ok:
		return warn(name, fmt.Sprintf("%s; vLLM needs CUDA %s, and this GPU refuses forward compatibility (%s), so Tender refuses vLLM models here", found, need, c.Reason), fix)
	}
	return pass(name, fmt.Sprintf("%s; vLLM needs CUDA %s, so Tender sets up forward compatibility for it the next time it installs vLLM or loads a vLLM model", found, need))
}

// nvidiaPCI reports whether a display or 3D controller from NVIDIA (vendor
// 0x10de, class 0x03xxxx) is on the PCI bus.
func nvidiaPCI() bool {
	vendors, _ := filepath.Glob("/sys/bus/pci/devices/*/vendor")
	for _, v := range vendors {
		vendor, _ := os.ReadFile(v)
		class, _ := os.ReadFile(filepath.Join(filepath.Dir(v), "class"))
		if strings.TrimSpace(string(vendor)) == "0x10de" && strings.HasPrefix(string(class), "0x03") {
			return true
		}
	}
	return false
}

func memory(totalMB, freeMB int64) Check {
	const name = "Memory"
	found := fmt.Sprintf("%.1f GB, %.1f GB available now", gb(totalMB), gb(freeMB))
	if totalMB < warnMemMB {
		return warn(name, found+"; only small models fit", "Use a machine with at least 8 GB of memory for anything but the smallest models.")
	}
	return pass(name, found)
}

// disk compares the room models can have, the free space plus what models
// already use, with the config's disk limit.
func disk(in Input, freeMB int64) Check {
	const name = "Disk"
	var usedMB int64
	filepath.WalkDir(in.Config.ModelDir, func(_ string, d fs.DirEntry, err error) error {
		if err == nil && d.Type().IsRegular() {
			if fi, err := d.Info(); err == nil {
				usedMB += fi.Size() >> 20
			}
		}
		return nil
	})
	roomGB := gb(freeMB + usedMB)
	limit := in.Config.DiskLimitGB
	found := fmt.Sprintf("%.0f GB free for models in %s; the limit is %d GB", gb(freeMB), in.Config.ModelDir, limit)
	switch {
	case roomGB < minRoomGB:
		return fail(name, found+", too little for even a small model", fmt.Sprintf("Free up space on that disk, or set model_dir in %s to a bigger disk.", in.ConfigPath))
	case roomGB < float64(limit):
		return warn(name, found+", so models can't use all of it", fmt.Sprintf("Free up space on that disk, or lower disk_limit_gb in %s to %.0f.", in.ConfigPath, roomGB))
	}
	return pass(name, found)
}

// proxy checks the proxy's listen address and the URL Roundhouse reaches it at.
func proxy(in Input, joined bool) Check {
	const name = "Proxy"
	listen := in.Config.Listen
	host, port, _ := net.SplitHostPort(listen)
	if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
		return fail(name, "The proxy listens on "+listen+", which only this machine can reach",
			fmt.Sprintf("Set listen in %s to \":%s\", or to this machine's LAN or Tailscale address.", in.ConfigPath, port))
	}
	found := "The proxy listens on " + listen
	if in.ProxyURL != "" {
		u, err := url.Parse(in.ProxyURL)
		if err != nil || u.Hostname() == "" {
			return fail(name, "The proxy URL "+in.ProxyURL+" is not a URL", "Join again with --proxy-url set to an address Roundhouse can reach, such as http://node.tailnet:8740.")
		}
		// A Roundhouse on this same machine, as in tests, can use loopback.
		if rh, _ := url.Parse(in.Config.RoundhouseURL); isLoopback(u.Hostname()) && (rh == nil || !isLoopback(rh.Hostname())) {
			return fail(name, "Roundhouse would reach the proxy at "+in.ProxyURL+", a loopback address Roundhouse cannot use to reach this machine",
				"Join with --proxy-url set to an address Roundhouse can reach, such as this machine's Tailscale name.")
		}
		if u.Port() != port {
			return fail(name, fmt.Sprintf("Roundhouse reaches the proxy at %s, but it listens on port %s", in.ProxyURL, port),
				fmt.Sprintf("Set listen in %s to match the port in %s.", in.ConfigPath, in.ProxyURL))
		}
		if ip := net.ParseIP(host); ip != nil && !ip.IsUnspecified() && u.Hostname() != host {
			if ips, _ := net.LookupHost(u.Hostname()); !slices.Contains(ips, host) {
				return warn(name, fmt.Sprintf("The proxy listens only on %s, but Roundhouse reaches it at %s", host, in.ProxyURL),
					fmt.Sprintf("Set listen in %s to \":%s\", or to the address in the proxy URL.", in.ConfigPath, port))
			}
		}
		found += "; Roundhouse reaches it at " + in.ProxyURL
	}
	if !joined {
		ln, err := net.Listen("tcp", listen)
		if err != nil {
			return fail(name, "Port "+port+" is already in use, so the proxy cannot listen on "+listen,
				fmt.Sprintf("Stop the program using port %s, or set listen in %s to another port.", port, in.ConfigPath))
		}
		ln.Close()
	}
	return pass(name, found)
}

// proxyAnswers dials the proxy URL from this machine. It shows the proxy
// listens where Roundhouse looks for it, though a firewall in between can
// still block Roundhouse.
func proxyAnswers(proxyURL string) Check {
	const name = "Proxy reachable"
	u, err := url.Parse(proxyURL)
	if proxyURL == "" || err != nil {
		return warn(name, "This node's proxy URL is unknown, so it could not be checked", "Join again to record it.")
	}
	port := u.Port()
	if port == "" {
		port = map[string]string{"http": "80", "https": "443"}[u.Scheme]
	}
	c, err := net.DialTimeout("tcp", net.JoinHostPort(u.Hostname(), port), 5*time.Second)
	if err != nil {
		return fail(name, "Nothing answers at "+proxyURL+", where Roundhouse sends requests",
			"Make sure the service is running and that listen in the config covers that address.")
	}
	c.Close()
	return pass(name, "The proxy answers at "+proxyURL+" (a firewall can still block Roundhouse)")
}

// roundhouse makes a signed, read-only placement call: it shows Roundhouse
// is reachable and still accepts this node's key. Without root it can only
// check that Roundhouse answers.
func roundhouse(cfg config.Config, st *state.State, stErr error) Check {
	const name = "Roundhouse"
	rh := cfg.RoundhouseURL
	ctx, cancel := context.WithTimeout(context.Background(), callTimeout)
	defer cancel()
	var id *identity.Identity
	var idErr error
	if stErr == nil {
		id, idErr = identity.Load(cfg.KeyFile())
	}
	if stErr != nil || idErr != nil {
		if errors.Is(stErr, fs.ErrPermission) || errors.Is(idErr, fs.ErrPermission) {
			if err := get(ctx, rh); err != nil {
				return unreachable(rh, err)
			}
			return warn(name, "Roundhouse at "+rh+" answers; checking that it accepts this node needs root", "Run sudo tender doctor.")
		}
		return fail(name, "This node's key or state file can't be read: "+errors.Join(stErr, idErr).Error(),
			"Run sudo tender leave --local-only, then join again with a new code.")
	}
	_, err := control.New(rh, id, st.NodeID).Placement(ctx)
	var se *control.StatusError
	switch {
	case errors.As(err, &se) && se.Status == 401 && (se.Skew > identity.MaxSkew || se.Skew < -identity.MaxSkew):
		return fail(name, fmt.Sprintf("This computer's clock is %d seconds off from Roundhouse's, so Roundhouse refuses its calls", int(se.Skew.Abs().Seconds())),
			"Fix the time, for example by turning on automatic time sync, then run sudo tender doctor again.")
	case errors.As(err, &se) && se.Status == 401:
		return fail(name, "Roundhouse at "+rh+" no longer accepts this node; it may have been removed there",
			"Get a new join code from Roundhouse and paste the install line again; it joins this machine as a new node.")
	case errors.As(err, &se):
		return fail(name, fmt.Sprintf("Roundhouse at %s answered with an error: %v", rh, err), "Try again later, and if it lasts, tell your Roundhouse admin.")
	case err != nil:
		return unreachable(rh, err)
	}
	return pass(name, "Connected to "+rh+" as "+st.NodeID)
}

func unreachable(rh string, err error) Check {
	return fail("Roundhouse", "Can't reach Roundhouse at "+rh+": "+err.Error(),
		"Check this machine's network connection, and that it can reach that address (for example over Tailscale).")
}

func get(ctx context.Context, rawURL string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	resp.Body.Close()
	return nil
}

func serviceRunning() Check {
	const name = "Service"
	mgr, err := service.New()
	if err != nil {
		return fail(name, "Can't check the service: "+err.Error(), "Fix the service manager first.")
	}
	st, err := mgr.Status(service.DefaultName)
	start, enable := "sudo systemctl start tender", "sudo systemctl enable tender"
	if goruntime.GOOS == "darwin" {
		start = "sudo launchctl bootstrap system /Library/LaunchDaemons/com.hickoryflow.tender.plist"
		enable = "sudo launchctl enable system/com.hickoryflow.tender"
	}
	switch {
	case err != nil:
		return fail(name, "Can't check the service: "+err.Error(), "Run sudo tender doctor.")
	case !st.Installed:
		return fail(name, "The tender service is not installed", "Run sudo tender leave --local-only, then join again with a new code.")
	case !st.Running:
		return fail(name, "The tender service is not running", "Start it with "+start+", then see tender logs if it stops again.")
	case !st.Enabled:
		return warn(name, "The tender service is running but will not start after a restart", "Run "+enable+".")
	}
	return pass(name, fmt.Sprintf("The tender service is running (pid %d)", st.PID))
}

// existingDir returns dir or its nearest parent that this user can stat, so
// free space can be read before model_dir exists.
func existingDir(dir string) string {
	for {
		var st syscall.Statfs_t
		if syscall.Statfs(dir, &st) == nil || dir == filepath.Dir(dir) {
			return dir
		}
		dir = filepath.Dir(dir)
	}
}

func isLoopback(host string) bool {
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// isTailscale reports whether host is a Tailscale address or MagicDNS name.
func isTailscale(host string) bool {
	if strings.HasSuffix(strings.TrimSuffix(host, "."), ".ts.net") {
		return true
	}
	_, cgnat, _ := net.ParseCIDR("100.64.0.0/10")
	_, ula, _ := net.ParseCIDR("fd7a:115c:a1e0::/48")
	ip := net.ParseIP(host)
	return ip != nil && (cgnat.Contains(ip) || ula.Contains(ip))
}

func gb(mb int64) float64 { return float64(mb) / 1024 }

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
