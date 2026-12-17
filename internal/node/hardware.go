package node

import (
	"bufio"
	"os"
	"os/exec"
	goruntime "runtime"
	"strconv"
	"strings"
	"syscall"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/service"
)

// ReadHardware reports this machine for the heartbeat: OS, accelerator,
// system memory, NVIDIA GPU memory when the GPUs have their own, and free
// space on the file system that holds modelDir. Memory is system RAM, which on
// Apple silicon and the DGX Spark is also the GPU's unified memory.
func ReadHardware(modelDir string) contract.Hardware {
	hw := contract.Hardware{OS: goruntime.GOOS, Arch: goruntime.GOARCH, Accelerator: "cpu"}
	switch {
	case goruntime.GOOS == "darwin" && goruntime.GOARCH == "arm64":
		hw.Accelerator = "apple"
	case fileExists("/proc/driver/nvidia/version"):
		hw.Accelerator = "nvidia"
	case goruntime.GOOS == "linux":
		// WSL has no /proc/driver/nvidia; nvidia-smi still sees the GPU.
		if total, _ := NvidiaMemory(); total > 0 {
			hw.Accelerator = "nvidia"
		}
	}
	if goruntime.GOOS == "linux" {
		hw.WSL = service.IsWSL()
		hw.MemoryTotalMB, hw.MemoryFreeMB = linuxMemory()
	} else {
		hw.MemoryTotalMB, hw.MemoryFreeMB = darwinMemory()
	}
	if hw.Accelerator == "nvidia" {
		hw.GPUMemoryTotalMB, hw.GPUMemoryFreeMB = NvidiaMemory()
		hw.GPUUtilizationPercent = nvidiaUtilization()
	}
	var st syscall.Statfs_t
	if syscall.Statfs(modelDir, &st) == nil {
		hw.DiskFreeMB = int64(st.Bavail) * int64(st.Bsize) >> 20
	}
	return hw
}

// NvidiaMemory sums total and free memory over the GPUs nvidia-smi lists, in
// MB. It returns zeros when nvidia-smi is missing or fails. GPUs that share
// system memory, such as the DGX Spark's, report no memory of their own
// ("[N/A]") and count as zero, since their memory is already system RAM.
func NvidiaMemory() (total, free int64) {
	out, err := exec.Command("nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return 0, 0
	}
	for _, line := range strings.Split(string(out), "\n") {
		t, f, ok := strings.Cut(line, ",")
		if !ok {
			continue
		}
		tm, err1 := strconv.ParseInt(strings.TrimSpace(t), 10, 64)
		fm, err2 := strconv.ParseInt(strings.TrimSpace(f), 10, 64)
		if err1 == nil && err2 == nil {
			total += tm
			free += fm
		}
	}
	return total, free
}

// nvidiaUtilization averages utilization.gpu over the GPUs nvidia-smi lists,
// or returns nil when nvidia-smi is missing or reports none.
func nvidiaUtilization() *int {
	out, err := exec.Command("nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil
	}
	sum, n := 0, 0
	for _, line := range strings.Split(string(out), "\n") {
		if v, err := strconv.Atoi(strings.TrimSpace(line)); err == nil && v >= 0 && v <= 100 {
			sum, n = sum+v, n+1
		}
	}
	if n == 0 {
		return nil
	}
	avg := sum / n
	return &avg
}

// linuxMemory reads MemTotal and MemAvailable from /proc/meminfo.
func linuxMemory() (total, free int64) {
	f, err := os.Open("/proc/meminfo")
	if err != nil {
		return 0, 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		fields := strings.Fields(sc.Text())
		if len(fields) < 2 {
			continue
		}
		kb, _ := strconv.ParseInt(fields[1], 10, 64)
		switch fields[0] {
		case "MemTotal:":
			total = kb >> 10
		case "MemAvailable:":
			free = kb >> 10
		}
	}
	return total, free
}

// darwinMemory reads hw.memsize and counts free, inactive and speculative
// pages from vm_stat as available, as Activity Monitor does.
func darwinMemory() (total, free int64) {
	if out, err := exec.Command("sysctl", "-n", "hw.memsize").Output(); err == nil {
		b, _ := strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
		total = b >> 20
	}
	out, err := exec.Command("vm_stat").Output()
	if err != nil {
		return total, 0
	}
	page := int64(4096)
	var pages int64
	for _, line := range strings.Split(string(out), "\n") {
		if i := strings.Index(line, "page size of "); i >= 0 {
			if n, err := strconv.ParseInt(strings.Fields(line[i+len("page size of "):])[0], 10, 64); err == nil {
				page = n
			}
			continue
		}
		name, val, ok := strings.Cut(line, ":")
		if !ok {
			continue
		}
		switch name {
		case "Pages free", "Pages inactive", "Pages speculative":
			n, _ := strconv.ParseInt(strings.TrimSuffix(strings.TrimSpace(val), "."), 10, 64)
			pages += n
		}
	}
	return total, pages * page >> 20
}

func fileExists(path string) bool {
	_, err := os.Stat(path)
	return err == nil
}
