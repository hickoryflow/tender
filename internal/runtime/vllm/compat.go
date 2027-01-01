package vllm

// CUDA forward compatibility (contract 1.16.0). vLLM's wheels are built with
// CUDA 13.2. A driver that supports only an older CUDA, such as the DGX
// Spark's 580 driver with 13.0, runs their compiled kernels but can't compile
// their PTX. NVIDIA's cuda-compat package carries a newer driver's user-space
// libraries (libcuda and its PTX JIT compiler). With them first on
// LD_LIBRARY_PATH, the old kernel driver runs the newer CUDA. NVIDIA
// documents this only for datacenter, NGC-ready RTX and Jetson GPUs; others
// may refuse it with CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE (804), so
// Tender tries it once, records the answer and uses the libraries only for
// vLLM's processes.

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/hickoryflow/tender/internal/download"
	"github.com/hickoryflow/tender/internal/runtime/pyrt"
)

// compatDriver is the driver whose user-space libraries the pinned
// cuda-compat packages carry.
const compatDriver = "595.112.13"

// compatDebs are NVIDIA's cuda-compat packages by CUDA version and GOARCH,
// with their SHA-256 from the repository's Packages index.
var compatDebs = map[string]map[string][2]string{
	"13.2": {
		"arm64": {"https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/cuda-compat-13-2_" + compatDriver + "-1ubuntu1_arm64.deb",
			"00ed9ea05248a3028f0008f00e19f6a45c32d3f975bb1089e756afdbd6da6477"},
		"amd64": {"https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-compat-13-2_" + compatDriver + "-1ubuntu1_amd64.deb",
			"4f9da9a375d81919a7013ea0281d0c12318566e0470285783e741cde61916dee"},
	},
}

// Compat is what Tender found out about forward compatibility for one CUDA
// version on this node, kept in <runtimes>/cuda-compat/<cuda>/tender-install.json.
type Compat struct {
	CUDA   string `json:"cuda"`   // such as "13.2"
	Driver string `json:"driver"` // the user-space driver it carries
	Usable bool   `json:"usable"`
	Reason string `json:"reason,omitempty"` // why it is not usable
}

func compatDir(runtimesDir, cuda string) string {
	return filepath.Join(runtimesDir, "cuda-compat", cuda)
}

// ReadCompat returns what Tender recorded about forward compatibility for
// CUDA version cuda, and false when it hasn't tried it yet.
func ReadCompat(runtimesDir, cuda string) (Compat, bool) {
	var c Compat
	b, err := os.ReadFile(filepath.Join(compatDir(runtimesDir, cuda), "tender-install.json"))
	if err != nil || json.Unmarshal(b, &c) != nil {
		return Compat{}, false
	}
	return c, true
}

// CompatStatus is the heartbeat's view: "usable" with the CUDA version, or
// "unavailable", for the CUDA the newest pinned vLLM needs, or "" when Tender
// hasn't tried forward compatibility.
func CompatStatus(runtimesDir string) (status, cuda string) {
	need := RequiredCUDA(PinnedVersion)
	c, ok := ReadCompat(runtimesDir, need)
	switch {
	case !ok:
		return "", ""
	case c.Usable:
		return "usable", c.CUDA
	}
	return "unavailable", ""
}

// compatLib is the directory to put first on LD_LIBRARY_PATH for a build
// that needs CUDA cuda, or "" when the driver supports it already or forward
// compatibility isn't usable.
func (a *Adapter) compatLib(cuda string) string {
	if _, have := a.cfg.Driver(); have == "" || !OlderCUDA(have, cuda) {
		return ""
	}
	if c, ok := ReadCompat(a.cfg.RuntimeDir, cuda); ok && c.Usable {
		return filepath.Join(compatDir(a.cfg.RuntimeDir, cuda), "lib")
	}
	return ""
}

// withLib puts dir first on env's LD_LIBRARY_PATH.
func withLib(env []string, dir string) []string { return prependPath(env, "LD_LIBRARY_PATH", dir) }

// prependPath puts dir first on the colon-separated variable name in env.
func prependPath(env []string, name, dir string) []string {
	if dir == "" {
		return env
	}
	out := make([]string, 0, len(env)+1)
	found := false
	for _, kv := range env {
		if v, ok := strings.CutPrefix(kv, name+"="); ok {
			found = true
			if v != "" {
				kv = name + "=" + dir + ":" + v
			} else {
				kv = name + "=" + dir
			}
		}
		out = append(out, kv)
	}
	if !found {
		out = append(out, name+"="+dir)
	}
	return out
}

// ErrCompatUnavailable means this GPU refused the forward-compat libraries.
var ErrCompatUnavailable = errors.New("forward compatibility is unavailable on this GPU")

// ensureCompat makes the forward-compat libraries for CUDA cuda ready, using
// the venv's Python in venvDir to unpack them and to ask the driver, once.
// It returns ErrCompatUnavailable, wrapped with the driver's versions, when
// the GPU refuses them, then and on every later call.
func (a *Adapter) ensureCompat(ctx context.Context, cuda, venvDir string) error {
	_, have := a.cfg.Driver()
	refused := func(c Compat) error {
		return fmt.Errorf("driver CUDA %s is older than runtime CUDA %s and %w (%s)", have, cuda, ErrCompatUnavailable, c.Reason)
	}
	if c, ok := ReadCompat(a.cfg.RuntimeDir, cuda); ok {
		if !c.Usable {
			return refused(c)
		}
		return nil
	}
	pin, ok := compatDebs[cuda][runtime.GOARCH]
	if !ok {
		return fmt.Errorf("driver CUDA %s is older than runtime CUDA %s, and Tender has no CUDA %s forward-compat package for %s; update the NVIDIA driver", have, cuda, cuda, runtime.GOARCH)
	}
	dir := compatDir(a.cfg.RuntimeDir, cuda)
	deb := filepath.Join(dir, "downloads", filepath.Base(pin[0]))
	if err := download.Fetch(ctx, a.cfg.HTTPClient, pin[0], deb, pin[1], nil); err != nil {
		return fmt.Errorf("cuda-compat: %w", err)
	}
	lib := filepath.Join(dir, "lib")
	for _, d := range []string{lib, lib + ".tmp"} {
		if err := os.RemoveAll(d); err != nil {
			return err
		}
	}
	python := filepath.Join(venvDir, "venv", "bin", "python")
	cmd := exec.CommandContext(ctx, python, "-I", "-c", extractCompat, deb, lib, "./usr/local/cuda-"+cuda+"/compat/")
	cmd.Env = pyrt.Env()
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("cuda-compat: unpack: %v: %s", err, strings.TrimSpace(string(out)))
	}
	os.Remove(deb)

	cmd = exec.CommandContext(ctx, python, "-I", "-c", probeCompat)
	cmd.Env = withLib(pyrt.Env(), lib)
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("cuda-compat: asking the driver: %v", err)
	}
	c := Compat{CUDA: cuda, Driver: compatDriver}
	switch rc, version := parseProbe(string(out)); {
	case rc == 0 && version >= cudaNumber(cuda):
		c.Usable = true
	case rc == 804:
		c.Reason = "CUDA error 804, CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE"
	case rc == 0:
		c.Reason = fmt.Sprintf("with the compat libraries the driver reports CUDA %d.%d", version/1000, version%1000/10)
	default:
		// Another error, such as no GPU right now, says nothing about
		// forward compatibility, so nothing is recorded and a later install
		// tries again.
		return fmt.Errorf("cuda-compat: cuInit failed with CUDA error %d", rc)
	}
	b, _ := json.Marshal(c)
	if err := os.WriteFile(filepath.Join(dir, "tender-install.json"), b, 0o644); err != nil {
		return err
	}
	if !c.Usable {
		return refused(c)
	}
	return nil
}

// cudaNumber is cuDriverGetVersion's number for a version: 13.2 is 13020.
func cudaNumber(v string) int {
	major, minor, _ := strings.Cut(v, ".")
	m, _ := strconv.Atoi(major)
	n, _ := strconv.Atoi(minor)
	return m*1000 + n*10
}

// parseProbe reads probeCompat's "<cuInit result> <driver version>".
func parseProbe(out string) (rc, version int) {
	f := strings.Fields(out)
	if len(f) != 2 {
		return -1, 0
	}
	rc, err1 := strconv.Atoi(f[0])
	version, err2 := strconv.Atoi(f[1])
	if err1 != nil || err2 != nil {
		return -1, 0
	}
	return rc, version
}

// probeCompat initialises CUDA through whichever libcuda LD_LIBRARY_PATH
// finds first and prints cuInit's result and the driver's CUDA version.
const probeCompat = `import ctypes
c = ctypes.CDLL("libcuda.so.1")
rc = c.cuInit(0)
v = ctypes.c_int(0)
if rc == 0:
    c.cuDriverGetVersion(ctypes.byref(v))
print(rc, v.value)`

// extractCompat unpacks the regular files and symlinks directly under prefix
// in a .deb's data.tar.xz into dest, by base name only, so nothing lands
// outside dest. A .deb is an ar archive: an 8-byte magic, then members with
// 60-byte headers, each padded to an even length.
const extractCompat = `import io, os, sys, tarfile
deb, dest, prefix = sys.argv[1:4]
data = open(deb, "rb").read()
if data[:8] != b"!<arch>\n":
    sys.exit("not a .deb")
pos, payload = 8, None
while pos + 60 <= len(data):
    name = data[pos:pos+16].decode().strip().rstrip("/")
    size = int(data[pos+48:pos+58].decode().strip())
    if name == "data.tar.xz":
        payload = data[pos+60:pos+60+size]
    pos += 60 + size + (size % 2)
if payload is None:
    sys.exit("no data.tar.xz in the .deb")
tmp = dest + ".tmp"
os.makedirs(tmp, exist_ok=True)
n = 0
with tarfile.open(fileobj=io.BytesIO(payload), mode="r:xz") as t:
    for m in t.getmembers():
        if not m.name.startswith(prefix):
            continue
        base = m.name[len(prefix):]
        if not base or "/" in base or base.startswith("."):
            continue
        out = os.path.join(tmp, base)
        if m.issym():
            if "/" in m.linkname:
                continue
            os.symlink(m.linkname, out)
        elif m.isfile():
            with t.extractfile(m) as src, open(out, "wb") as dst:
                dst.write(src.read())
            os.chmod(out, 0o755)
        else:
            continue
        n += 1
if n == 0:
    sys.exit("no files under " + prefix)
os.rename(tmp, dest)`
