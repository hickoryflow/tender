package config

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func write(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestDefaultsPerOS(t *testing.T) {
	linux, mac := Default("linux"), Default("darwin")
	if linux.ModelDir != "/var/lib/tender/models" || linux.StateFile != "/var/lib/tender/state.json" {
		t.Errorf("linux defaults = %+v", linux)
	}
	if linux.KeyFile() != "/var/lib/tender/node.key" || mac.KeyFile() != "/Library/Application Support/Tender/node.key" {
		t.Errorf("key files = %q, %q; want them next to the state file", linux.KeyFile(), mac.KeyFile())
	}
	if mac.RuntimesDir != "/Library/Application Support/Tender/runtimes" {
		t.Errorf("macOS defaults = %+v", mac)
	}
	for _, c := range []Config{linux, mac} {
		if err := c.Validate(); err != nil {
			t.Errorf("defaults do not validate: %v", err)
		}
	}
}

func TestLoadMissingFileGivesDefaults(t *testing.T) {
	c, err := Load(filepath.Join(t.TempDir(), "none.json"))
	if err != nil {
		t.Fatal(err)
	}
	if c != Default(runtime.GOOS) {
		t.Fatalf("got %+v, want defaults", c)
	}
}

func TestLoadPartialFileKeepsOtherDefaults(t *testing.T) {
	c, err := Load(write(t, `{"roundhouse_url":"https://rh.example:8443","disk_limit_gb":500}`))
	if err != nil {
		t.Fatal(err)
	}
	want := Default(runtime.GOOS)
	want.RoundhouseURL, want.DiskLimitGB = "https://rh.example:8443", 500
	if c != want {
		t.Fatalf("got %+v, want %+v", c, want)
	}
}

func TestSaveLoadRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "etc", "config.json")
	want := Config{
		RoundhouseURL: "http://100.64.0.1:8080", Listen: "100.101.102.103:9000",
		ModelDir: "/data/models", DiskLimitGB: 2000, RuntimesDir: "/opt/tender/runtimes", StateFile: "/data/state.json",
	}
	if err := Save(path, want); err != nil {
		t.Fatal(err)
	}
	got, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("got %+v, want %+v", got, want)
	}
}

func TestLoadRejects(t *testing.T) {
	for name, tc := range map[string]struct{ content, inError string }{
		"misspelled key":    {`{"model_directory":"/m"}`, "model_directory"},
		"not JSON":          {`roundhouse_url: x`, "invalid character"},
		"URL without host":  {`{"roundhouse_url":"https://"}`, "roundhouse_url"},
		"URL wrong scheme":  {`{"roundhouse_url":"ftp://rh.example"}`, "roundhouse_url"},
		"bare host URL":     {`{"roundhouse_url":"rh.example"}`, "roundhouse_url"},
		"listen no port":    {`{"listen":"0.0.0.0"}`, "listen"},
		"listen port 0":     {`{"listen":":0"}`, "listen"},
		"listen port range": {`{"listen":":70000"}`, "listen"},
		"listen host name":  {`{"listen":"my-node.ts.net:8740"}`, "IP address"},
		"relative dir":      {`{"model_dir":"models"}`, "model_dir"},
		"zero disk limit":   {`{"disk_limit_gb":0}`, "disk_limit_gb"},
		"negative limit":    {`{"disk_limit_gb":-5}`, "disk_limit_gb"},
	} {
		_, err := Load(write(t, tc.content))
		if err == nil || !strings.Contains(err.Error(), tc.inError) {
			t.Errorf("%s: err = %v, want one mentioning %q", name, err, tc.inError)
		}
	}
}

func TestSaveRefusesInvalid(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	c := Default("linux")
	c.Listen = "nope"
	if err := Save(path, c); err == nil {
		t.Fatal("Save accepted an invalid config")
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("Save wrote a file for an invalid config")
	}
}

func TestDefaultPathHonoursEnv(t *testing.T) {
	t.Setenv(EnvPath, "/tmp/x.json")
	if p := DefaultPath(); p != "/tmp/x.json" {
		t.Fatalf("DefaultPath = %q", p)
	}
}
