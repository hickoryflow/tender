package runtime

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDeleteModelFiles(t *testing.T) {
	dir := t.TempDir()
	write := func(rel string, n int) {
		p := filepath.Join(dir, rel)
		os.MkdirAll(filepath.Dir(p), 0o755)
		if err := os.WriteFile(p, make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("org--m.gguf", 100)
	write("org--m.gguf.sha256", 64)
	write("org--m.gguf.part", 10)
	write("org--m/model-00001-of-00002.gguf", 1000)
	write(".downloads/org--m.tar.part", 5)
	write("org--m2.gguf", 7) // a model whose name starts the same
	write("org--m.txt", 3)   // not a model file
	outside := filepath.Join(t.TempDir(), "victim")
	os.WriteFile(outside, []byte("keep"), 0o644)
	os.Symlink(outside, filepath.Join(dir, "org--m.sha256"))

	freed, found, err := DeleteModelFiles(dir, "org/m")
	if err != nil || !found || freed != 100+64+10+1000+5 {
		t.Fatalf("delete = %d, %v, %v; want 1179 bytes found", freed, found, err)
	}
	for _, keep := range []string{"org--m2.gguf", "org--m.txt"} {
		if _, err := os.Stat(filepath.Join(dir, keep)); err != nil {
			t.Errorf("%s was deleted", keep)
		}
	}
	if _, err := os.Stat(outside); err != nil {
		t.Error("the symlink's target outside the model dir was deleted")
	}
	if _, err := os.Lstat(filepath.Join(dir, "org--m")); !os.IsNotExist(err) {
		t.Error("split model dir is still there")
	}
	if freed, found, err := DeleteModelFiles(dir, "org/m"); freed != 0 || found || err != nil {
		t.Errorf("second delete = %d, %v, %v; want nothing found", freed, found, err)
	}
	for _, bad := range []string{"../x", "a/../../x", ".hidden", "a//b", "", `a\b`, "c:x"} {
		if _, _, err := DeleteModelFiles(dir, bad); err == nil {
			t.Errorf("%q: no error", bad)
		}
	}
}
