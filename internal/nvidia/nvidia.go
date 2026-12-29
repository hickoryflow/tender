// Package nvidia is the one place Tender decides whether this machine has a
// usable NVIDIA GPU, so the heartbeat, the runtime adapters and doctor agree.
// On Linux the driver shows up as /proc/driver/nvidia. Under WSL there is no
// such directory: Windows shares the GPU through /dev/dxg and puts nvidia-smi
// and the CUDA driver libraries in /usr/lib/wsl/lib, which a systemd service's
// PATH does not include.
package nvidia

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// Paths, variables so a test can point them at stubs.
var (
	procDriver = "/proc/driver/nvidia"
	dxg        = "/dev/dxg"
	WSLLib     = "/usr/lib/wsl/lib"
)

// SMI returns the path of nvidia-smi: from PATH first, then WSL's driver
// directory. It returns "" when there is none.
func SMI() string {
	if p, err := exec.LookPath("nvidia-smi"); err == nil {
		return p
	}
	if p := filepath.Join(WSLLib, "nvidia-smi"); exists(p) {
		return p
	}
	return ""
}

// Present reports whether the NVIDIA driver is loaded (/proc/driver/nvidia) or
// Windows shares a GPU with WSL (/dev/dxg), and nvidia-smi lists a GPU.
func Present() bool {
	if !exists(procDriver) && !exists(dxg) {
		return false
	}
	smi := SMI()
	if smi == "" {
		return false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smi, "--query-gpu=name", "--format=csv,noheader").Output()
	return err == nil && strings.TrimSpace(string(out)) != ""
}

// ComputeCapability is the first GPU's compute capability, such as "12.1" on
// GB10, or "" when nvidia-smi is missing or reports none.
func ComputeCapability() string {
	smi := SMI()
	if smi == "" {
		return ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smi, "--query-gpu=compute_cap", "--format=csv,noheader").Output()
	if err != nil {
		return ""
	}
	first, _, _ := strings.Cut(string(out), "\n")
	first = strings.TrimSpace(first)
	if !computeCap.MatchString(first) {
		return ""
	}
	return first
}

var computeCap = regexp.MustCompile(`^[0-9]{1,2}\.[0-9]{1,2}$`)

// Driver returns the NVIDIA driver's version, such as "580.196.07", and the
// newest CUDA version it supports, such as "13.0", from nvidia-smi's header.
// Either is "" when nvidia-smi is missing or doesn't say. A CUDA build newer
// than the driver's runs only kernels compiled ahead of time; its PTX, which
// the driver compiles at load, fails with "unsupported toolchain".
func Driver() (version, cuda string) {
	smi := SMI()
	if smi == "" {
		return "", ""
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smi).Output()
	if err != nil {
		return "", ""
	}
	if m := driverVersion.FindSubmatch(out); m != nil {
		version = string(m[1])
	}
	if m := cudaVersion.FindSubmatch(out); m != nil {
		cuda = string(m[1])
	}
	return version, cuda
}

var (
	driverVersion = regexp.MustCompile(`Driver Version:\s*([0-9]{1,4}(?:\.[0-9]{1,4}){1,3})\b`)
	cudaVersion   = regexp.MustCompile(`CUDA (?:Driver )?Version:\s*([0-9]{1,2}\.[0-9]{1,2})\b`)
)

// Env adds WSL's driver directory to PATH and LD_LIBRARY_PATH in env when the
// directory exists, so runtimes started by the service find nvidia-smi and
// libcuda.so even when the loader cache lacks them. Elsewhere it returns env
// unchanged.
func Env(env []string) []string {
	if !exists(WSLLib) {
		return env
	}
	for _, name := range []string{"PATH", "LD_LIBRARY_PATH"} {
		found := false
		for i, kv := range env {
			if v, ok := strings.CutPrefix(kv, name+"="); ok {
				found = true
				if v == "" {
					env[i] = name + "=" + WSLLib
				} else if !strings.Contains(":"+v+":", ":"+WSLLib+":") {
					env[i] = kv + ":" + WSLLib
				}
			}
		}
		if !found {
			env = append(env, name+"="+WSLLib)
		}
	}
	return env
}

func exists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
