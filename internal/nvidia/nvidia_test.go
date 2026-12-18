package nvidia

import (
	"os"
	"path/filepath"
	"testing"
)

// TestPresentWSL stubs WSL: /dev/dxg, and nvidia-smi only in the WSL driver
// directory, which is not on PATH, as under the systemd service.
func TestPresentWSL(t *testing.T) {
	dir := t.TempDir()
	procDriver, dxg, WSLLib = filepath.Join(dir, "proc-nvidia"), filepath.Join(dir, "dxg"), filepath.Join(dir, "wsl-lib")
	t.Setenv("PATH", filepath.Join(dir, "empty"))
	smi := filepath.Join(WSLLib, "nvidia-smi")
	write := func(path, body string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	write(smi, "#!/bin/sh\necho 'NVIDIA GeForce RTX 4090'\n")

	if Present() {
		t.Fatal("Present without /dev/dxg or /proc/driver/nvidia")
	}
	write(dxg, "")
	if SMI() != smi || !Present() {
		t.Fatalf("SMI() = %q, Present() = false; want the WSL nvidia-smi and true", SMI())
	}
	write(smi, "#!/bin/sh\necho 'Failed to initialize NVML: GPU access blocked' >&2\nexit 9\n")
	if Present() {
		t.Fatal("Present with a failing nvidia-smi")
	}
	env := Env([]string{"PATH=/usr/bin", "HOME=/root"})
	if env[0] != "PATH=/usr/bin:"+WSLLib || env[2] != "LD_LIBRARY_PATH="+WSLLib {
		t.Fatalf("Env = %q", env)
	}
}
