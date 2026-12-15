// Package service installs Tender as a system service: a systemd unit on Linux
// and WSL, a launchd daemon on macOS. Either way Tender starts at boot and is
// restarted when it fails, and stopping or restarting Tender leaves its model
// runtime processes running so a new Tender can adopt them (docs/architecture/overview.md, Updates).
package service

import (
	"errors"
	"fmt"
	"os"
	"runtime"
	"strings"
)

// DefaultName is the service name: the systemd unit tender.service and the
// launchd label com.hickoryflow.tender.
const DefaultName = "tender"

// Spec describes the service to install.
type Spec struct {
	Name    string            // such as DefaultName
	Program string            // absolute path of the tender binary
	Args    []string          // such as ["run"]
	Env     map[string]string // such as TENDER_CONFIG
}

// Status is what the service manager reports about a service.
type Status struct {
	Installed bool // the unit or plist file is in place
	Enabled   bool // it starts at boot
	Running   bool
	PID       int // 0 when not running
}

// Manager drives the OS service manager. Every method except Status needs root.
type Manager interface {
	// Install writes the unit or plist and enables start at boot, replacing an
	// earlier install of the same name. It does not start the service.
	Install(Spec) error
	// Uninstall stops the service and removes it. Removing a service that is
	// not installed returns nil.
	Uninstall(name string) error
	Start(name string) error
	// Stop stops the service until the next Start or boot.
	Stop(name string) error
	// Restart stops the running service process and starts it again.
	Restart(name string) error
	Status(name string) (Status, error)
}

var (
	ErrNoSystemd    = errors.New("systemd is not running, and Tender needs it to run as a service on Linux")
	ErrWSLNoSystemd = errors.New("systemd is not enabled in this WSL distribution: add \"[boot]\" and \"systemd=true\" to /etc/wsl.conf, then run \"wsl --shutdown\" in Windows and reopen the distribution")
	ErrWSL1         = errors.New("WSL 1 is not supported: convert the distribution with \"wsl --set-version <distro> 2\"")
	ErrNotRoot      = errors.New("installing and controlling the Tender service needs root; run with sudo")
)

// New returns the manager for this machine, or an error that says what to fix
// when the machine cannot run Tender as a service.
func New() (Manager, error) {
	switch runtime.GOOS {
	case "darwin":
		return launchd{}, nil
	case "linux":
		release, _ := os.ReadFile("/proc/sys/kernel/osrelease")
		if wsl, v1 := wslRelease(string(release)); wsl && v1 {
			return nil, ErrWSL1
		}
		if !systemdBooted() {
			if IsWSL() {
				return nil, ErrWSLNoSystemd
			}
			return nil, ErrNoSystemd
		}
		return systemd{}, nil
	}
	return nil, fmt.Errorf("Tender cannot run as a service on %s", runtime.GOOS)
}

// IsWSL reports whether this Linux kernel is WSL's.
func IsWSL() bool {
	release, err := os.ReadFile("/proc/sys/kernel/osrelease")
	if err != nil {
		return false
	}
	wsl, _ := wslRelease(string(release))
	return wsl
}

// wslRelease reads a kernel release string. WSL 2 kernels end in
// "-microsoft-standard-WSL2"; WSL 1 reports a fake kernel such as
// "4.4.0-19041-Microsoft".
func wslRelease(release string) (wsl, v1 bool) {
	release = strings.TrimSpace(release)
	if !strings.Contains(strings.ToLower(release), "microsoft") {
		return false, false
	}
	return true, strings.HasSuffix(release, "-Microsoft")
}

// systemdBooted is sd_booted(3): systemd is PID 1 when this directory exists.
func systemdBooted() bool {
	fi, err := os.Stat("/run/systemd/system")
	return err == nil && fi.IsDir()
}

func needRoot() error {
	if os.Geteuid() != 0 {
		return ErrNotRoot
	}
	return nil
}

func (s Spec) validate() error {
	if s.Name == "" || strings.ContainsAny(s.Name, "/ \t\n") {
		return fmt.Errorf("service name %q is not valid", s.Name)
	}
	if !strings.HasPrefix(s.Program, "/") {
		return fmt.Errorf("service program %q must be an absolute path", s.Program)
	}
	return nil
}
