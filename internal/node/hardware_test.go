package node

import "testing"

// A 16 GB Apple silicon Mac, nearly idle, with a large file cache in active
// pages. By hand, in 16 KB pages: app memory 180504 - 12345 = 168159, plus
// wired 135472 and compressor 45210, is 348841 in use of 1048576, leaving
// 699735 pages = 10933 MB. Free + inactive + speculative would give only
// 303255 pages = 4738 MB.
const vmStatMac16 = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                3870.
Pages active:                            301242.
Pages inactive:                          297514.
Pages speculative:                         1871.
Pages throttled:                              0.
Pages wired down:                        135472.
Pages purgeable:                          12345.
"Translation faults":                 912345678.
Pages copy-on-write:                   23456789.
Pages zero filled:                    345678901.
Pages reactivated:                      4567890.
Pages purged:                           1234567.
File-backed pages:                       420123.
Anonymous pages:                         180504.
Pages stored in compressor:              150321.
Pages occupied by compressor:             45210.
Decompressions:                         2345678.
Compressions:                           3456789.
Pageins:                               12345678.
Pageouts:                                 23456.
Swapins:                                      0.
Swapouts:                                     0.
`

func TestAvailableFromVMStat(t *testing.T) {
	const total = 16 << 30
	if got := availableFromVMStat(vmStatMac16, total) >> 20; got != 10933 {
		t.Errorf("16 GB Mac: available = %d MB, want 10933", got)
	}
	// More in use than the total, as on a machine under pressure, clamps to 0.
	if got := availableFromVMStat(vmStatMac16, 1<<30); got != 0 {
		t.Errorf("1 GB total: available = %d, want 0", got)
	}
}

func TestGPUShareMB(t *testing.T) {
	for _, c := range []struct{ total, limit, want int64 }{
		{16384, 0, 10922},     // 2/3 of 16 GB
		{36864, 0, 24576},     // 2/3 at exactly 36 GB
		{65536, 0, 49152},     // 3/4 of 64 GB
		{131072, 0, 98304},    // 3/4 of 128 GB
		{16384, 12288, 12288}, // iogpu.wired_limit_mb set by the owner
	} {
		if got := gpuShareMB(c.total, c.limit); got != c.want {
			t.Errorf("gpuShareMB(%d, %d) = %d, want %d", c.total, c.limit, got, c.want)
		}
	}
}
