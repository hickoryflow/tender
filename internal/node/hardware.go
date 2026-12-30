package node

import (
	"bufio"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	goruntime "runtime"
	"strconv"
	"strings"
	"syscall"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/nvidia"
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
	case nvidia.Present():
		hw.Accelerator = "nvidia"
	}
	if goruntime.GOOS == "linux" {
		hw.WSL = service.IsWSL()
		hw.MemoryTotalMB, hw.MemoryFreeMB = linuxMemory()
		if !hw.WSL {
			hw.CPUTemperatureC = cpuTemperature("/sys")
		}
	} else {
		hw.MemoryTotalMB, hw.MemoryFreeMB = darwinMemory()
	}
	if hw.Accelerator == "nvidia" {
		hw.GPUMemoryTotalMB, hw.GPUMemoryFreeMB = NvidiaMemory()
		hw.GPUUtilizationPercent, hw.GPUTemperatureC, hw.GPUPowerW = nvidiaLoad()
		hw.GPUName = nvidiaName()
		hw.GPUComputeCapability = nvidia.ComputeCapability()
		hw.GPUDriverVersion, hw.GPUCUDAVersion = nvidia.Driver()
	}
	chip := hw.GPUName
	if hw.Accelerator == "apple" {
		if out, err := exec.Command("sysctl", "-n", "machdep.cpu.brand_string").Output(); err == nil {
			chip = strings.TrimSpace(string(out))
		}
	}
	if bw := MemoryBandwidth(chip); bw > 0 {
		hw.MemoryBandwidthGBPerS, hw.MemoryBandwidthSource = bw, "spec_table"
	}
	var st syscall.Statfs_t
	if syscall.Statfs(modelDir, &st) == nil {
		hw.DiskFreeMB = int64(st.Bavail) * int64(st.Bsize) >> 20
		hw.DiskTotalMB = int64(st.Blocks) * int64(st.Bsize) >> 20
	}
	return hw
}

// NvidiaMemory sums total and free memory over the GPUs nvidia-smi lists, in
// MB. It returns zeros when nvidia-smi is missing or fails. GPUs that share
// system memory, such as the DGX Spark's, report no memory of their own
// ("[N/A]") and count as zero, since their memory is already system RAM.
func NvidiaMemory() (total, free int64) {
	smi := nvidia.SMI()
	if smi == "" {
		return 0, 0
	}
	out, err := exec.Command(smi, "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits").Output()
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

// bandwidthGBPerS is published memory bandwidth in GB/s, by the name nvidia-smi
// or Apple's machdep.cpu.brand_string gives, without "NVIDIA " and "GeForce ".
// Names match exactly, so an RTX 4080 SUPER never takes the RTX 4080's figure.
// Chips whose binned versions differ, such as the M3 Max and M4 Max, are left
// out: the name alone doesn't say which one it is.
var bandwidthGBPerS = map[string]float64{
	"GB10":              273, // DGX Spark
	"RTX 5090":          1792,
	"RTX 5080":          960,
	"RTX 5070 Ti":       896,
	"RTX 5070":          672,
	"RTX 4090":          1008,
	"RTX 4080 SUPER":    736,
	"RTX 4080":          716.8,
	"RTX 4070 Ti SUPER": 672,
	"RTX 4070 Ti":       504,
	"RTX 4070":          504,
	"RTX 3090 Ti":       1008,
	"RTX 3090":          936,
	"Apple M1":          68.25,
	"Apple M1 Pro":      200,
	"Apple M1 Max":      400,
	"Apple M1 Ultra":    800,
	"Apple M2":          100,
	"Apple M2 Pro":      200,
	"Apple M2 Max":      400,
	"Apple M2 Ultra":    800,
	"Apple M3":          100,
	"Apple M3 Pro":      150,
	"Apple M3 Ultra":    819,
	"Apple M4":          120,
	"Apple M4 Pro":      273,
}

// MemoryBandwidth is the chip's memory bandwidth in GB/s from the spec table,
// or 0 when the table doesn't know it.
func MemoryBandwidth(chip string) float64 {
	chip = strings.TrimPrefix(strings.TrimSpace(chip), "NVIDIA ")
	return bandwidthGBPerS[strings.TrimPrefix(chip, "GeForce ")]
}

// nvidiaName is the first GPU's name, such as "NVIDIA GB10", or "".
func nvidiaName() string {
	smi := nvidia.SMI()
	if smi == "" {
		return ""
	}
	out, err := exec.Command(smi, "--query-gpu=name", "--format=csv,noheader").Output()
	if err != nil {
		return ""
	}
	name, _, _ := strings.Cut(string(out), "\n")
	name = strings.TrimSpace(name)
	if len(name) > 200 {
		name = name[:200]
	}
	return name
}

// nvidiaLoad returns utilization.gpu averaged over the GPUs nvidia-smi lists,
// the hottest temperature.gpu (contract 1.20.0) and power.draw summed over
// every GPU (contract 1.25.0), from one nvidia-smi call. Utilization and
// temperature are nil when no GPU reports them; power is nil when any GPU
// doesn't, since a partial sum would read low.
func nvidiaLoad() (util, temp *int, power *float64) {
	smi := nvidia.SMI()
	if smi == "" {
		return nil, nil, nil
	}
	out, err := exec.Command(smi, "--query-gpu=utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return nil, nil, nil
	}
	sum, n := 0, 0
	watts, powered, gpus := 0.0, 0, 0
	for _, line := range strings.Split(string(out), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		gpus++
		f := strings.Split(line, ",")
		for len(f) < 3 {
			f = append(f, "")
		}
		// "[N/A]" or "[Not Supported]" fails to parse and is skipped.
		if v, err := strconv.Atoi(strings.TrimSpace(f[0])); err == nil && v >= 0 && v <= 100 {
			sum, n = sum+v, n+1
		}
		if v, err := strconv.Atoi(strings.TrimSpace(f[1])); err == nil && v >= -50 && v <= 150 && (temp == nil || v > *temp) {
			temp = &v
		}
		if v, err := strconv.ParseFloat(strings.TrimSpace(f[2]), 64); err == nil && v >= 0 {
			watts, powered = watts+v, powered+1
		}
	}
	if n > 0 {
		avg := sum / n
		util = &avg
	}
	if gpus > 0 && powered == gpus && watts <= 10000 {
		w := math.Round(watts*10) / 10
		power = &w
	}
	return util, temp, power
}

// cpuTemperature is the hottest CPU or SoC sensor under sys (/sys), in whole
// degrees Celsius, for contract 1.20.0: the highest hwmon temp*_input of a
// coretemp, k10temp, zenpower or acpitz chip, else the highest thermal zone,
// such as a DGX Spark's SoC zones. Both are millidegrees and readable without
// root. nil when no sensor gives a plausible value.
func cpuTemperature(sys string) *int {
	hottest := func(paths []string) *int {
		var best *int
		for _, p := range paths {
			b, err := os.ReadFile(p)
			if err != nil {
				continue
			}
			milli, err := strconv.Atoi(strings.TrimSpace(string(b)))
			if err != nil {
				continue
			}
			c := int(math.Round(float64(milli) / 1000))
			if c >= -50 && c <= 150 && (best == nil || c > *best) {
				best = &c
			}
		}
		return best
	}
	var inputs []string
	chips, _ := filepath.Glob(filepath.Join(sys, "class", "hwmon", "hwmon*"))
	for _, chip := range chips {
		name, _ := os.ReadFile(filepath.Join(chip, "name"))
		switch strings.TrimSpace(string(name)) {
		case "coretemp", "k10temp", "zenpower", "acpitz":
			m, _ := filepath.Glob(filepath.Join(chip, "temp*_input"))
			inputs = append(inputs, m...)
		}
	}
	if t := hottest(inputs); t != nil {
		return t
	}
	zones, _ := filepath.Glob(filepath.Join(sys, "class", "thermal", "thermal_zone*", "temp"))
	return hottest(zones)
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

// darwinMemory reads hw.memsize and vm_stat; see availableFromVMStat.
func darwinMemory() (total, free int64) {
	var bytes int64
	if out, err := exec.Command("sysctl", "-n", "hw.memsize").Output(); err == nil {
		bytes, _ = strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
	}
	out, err := exec.Command("vm_stat").Output()
	if err != nil {
		return bytes >> 20, 0
	}
	return bytes >> 20, availableFromVMStat(string(out), bytes) >> 20
}

// availableFromVMStat returns the bytes available out of total, as Activity
// Monitor counts them: total minus app memory (anonymous pages that aren't
// purgeable), wired memory and memory the compressor occupies, clamped to
// [0, total]. Free plus inactive pages alone miss the reclaimable file cache
// macOS keeps in active pages, which understates it by half on an idle Mac.
func availableFromVMStat(vmstat string, total int64) int64 {
	page := int64(4096)
	var anon, purgeable, wired, compressed int64
	for _, line := range strings.Split(vmstat, "\n") {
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
		n, _ := strconv.ParseInt(strings.TrimSuffix(strings.TrimSpace(val), "."), 10, 64)
		switch name {
		case "Anonymous pages":
			anon = n
		case "Pages purgeable":
			purgeable = n
		case "Pages wired down":
			wired = n
		case "Pages occupied by compressor":
			compressed = n
		}
	}
	avail := total - (anon-purgeable+wired+compressed)*page
	return min(max(avail, 0), total)
}

// AppleGPUShareMB is how much of an Apple silicon Mac's unified memory the GPU
// may use, in MB: iogpu.wired_limit_mb when an owner set it, otherwise
// macOS's default share of totalMB (see gpuShareMB). Roundhouse uses the same.
func AppleGPUShareMB(totalMB int64) int64 {
	var limit int64
	if out, err := exec.Command("sysctl", "-n", "iogpu.wired_limit_mb").Output(); err == nil {
		limit, _ = strconv.ParseInt(strings.TrimSpace(string(out)), 10, 64)
	}
	return gpuShareMB(totalMB, limit)
}

// gpuShareMB is wiredLimitMB when it is set (above 0), otherwise two thirds
// of totalMB up to 36 GB and three quarters above.
func gpuShareMB(totalMB, wiredLimitMB int64) int64 {
	switch {
	case wiredLimitMB > 0:
		return wiredLimitMB
	case totalMB <= 36<<10:
		return totalMB * 2 / 3
	}
	return totalMB * 3 / 4
}
