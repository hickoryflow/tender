package node

import (
	"context"
	"math"
	"os"
	"os/exec"
	goruntime "runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

// cpuSampler measures whole-machine CPU use for the heartbeat's cpu_percent
// (contract 1.17.0). On Linux, including WSL's VM, it compares /proc/stat with
// the previous call's reading, so the first call returns nil. On macOS, where
// Tender has no cgo for host_processor_info, it reads a one-second sample
// from top.
type cpuSampler struct {
	mu                sync.Mutex
	prevBusy, prevAll uint64
}

func (c *cpuSampler) percent(ctx context.Context) *int {
	if goruntime.GOOS == "darwin" {
		return darwinCPU(ctx)
	}
	b, err := os.ReadFile("/proc/stat")
	if err != nil {
		return nil
	}
	busy, all, ok := procStatCPU(string(b))
	if !ok {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	prevBusy, prevAll := c.prevBusy, c.prevAll
	c.prevBusy, c.prevAll = busy, all
	if prevAll == 0 || all <= prevAll || busy < prevBusy {
		return nil
	}
	p := int(math.Round(100 * float64(busy-prevBusy) / float64(all-prevAll)))
	p = min(max(p, 0), 100)
	return &p
}

// procStatCPU sums the first "cpu" line of /proc/stat: busy is every column
// but idle and iowait. Guest time is already inside user and nice, so the
// guest columns are left out.
func procStatCPU(stat string) (busy, all uint64, ok bool) {
	line, _, _ := strings.Cut(stat, "\n")
	f := strings.Fields(line)
	if len(f) < 5 || f[0] != "cpu" {
		return 0, 0, false
	}
	for i, s := range f[1:min(len(f), 9)] { // user nice system idle iowait irq softirq steal
		v, err := strconv.ParseUint(s, 10, 64)
		if err != nil {
			return 0, 0, false
		}
		all += v
		if i != 3 && i != 4 {
			busy += v
		}
	}
	return busy, all, true
}

// darwinCPU runs top for two samples a second apart; the first covers the
// time since boot, so only the last "CPU usage: … idle" line counts.
func darwinCPU(ctx context.Context) *int {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "top", "-l", "2", "-n", "0", "-s", "1").Output()
	if err != nil {
		return nil
	}
	var idle float64
	found := false
	for _, line := range strings.Split(string(out), "\n") {
		rest, ok := strings.CutPrefix(line, "CPU usage:")
		if !ok {
			continue
		}
		for _, part := range strings.Split(rest, ",") {
			if v, ok := strings.CutSuffix(strings.TrimSpace(part), "% idle"); ok {
				if f, err := strconv.ParseFloat(v, 64); err == nil {
					idle, found = f, true
				}
			}
		}
	}
	if !found {
		return nil
	}
	p := min(max(int(math.Round(100-idle)), 0), 100)
	return &p
}
