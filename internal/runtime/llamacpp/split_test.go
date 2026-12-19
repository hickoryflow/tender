package llamacpp

import (
	"archive/tar"
	"bytes"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/hickoryflow/tender/internal/download"
)

// writeTar writes a GNU tar of the given files, in order, as Roundhouse does.
func writeTar(t *testing.T, path string, names []string, data map[string][]byte) {
	t.Helper()
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	for _, n := range names {
		if err := tw.WriteHeader(&tar.Header{Name: n, Mode: 0o644, Size: int64(len(data[n])), Typeflag: tar.TypeReg, Format: tar.FormatGNU}); err != nil {
			t.Fatal(err)
		}
		tw.Write(data[n])
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
}

// Unpacking copies the splits out from the end of the tar and cuts the tar
// after each, so a wrong offset or order corrupts a split. Uneven sizes that
// are not multiples of the 512-byte tar block make such a mistake show.
func TestUnpackSplitsInPlace(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	names := []string{"m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"}
	data := map[string][]byte{}
	for i, n := range names {
		data[n] = make([]byte, []int{70001, 1023, 40960}[i])
		rng.Read(data[n])
	}
	dir := t.TempDir()
	archive := filepath.Join(dir, "m.tar")
	writeTar(t, archive, names, data)
	out := filepath.Join(dir, "m")
	if err := unpackSplits(archive, out); err != nil {
		t.Fatal(err)
	}
	for _, n := range names {
		got, err := os.ReadFile(filepath.Join(out, n))
		if err != nil || !bytes.Equal(got, data[n]) {
			t.Errorf("%s: %d bytes, err %v; want the %d bytes from the tar", n, len(got), err, len(data[n]))
		}
	}
	if entries, _ := os.ReadDir(out); len(entries) != len(names) {
		t.Errorf("unpacked %d files, want %d", len(entries), len(names))
	}
	if fi, err := os.Stat(archive); err != nil || fi.Size() != 0 {
		t.Errorf("tar not cut down to nothing after unpacking: %v %v", fi, err)
	}

	// A set with a split missing, or with any other file, is refused, and
	// the tar is left as downloaded.
	for _, bad := range [][]string{
		{"m-00001-of-00003.gguf", "m-00003-of-00003.gguf"},
		{"m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf", "README.md"},
	} {
		data["README.md"] = []byte("hi")
		writeTar(t, archive, bad, data)
		before, _ := download.FileSHA256(archive)
		os.RemoveAll(out)
		if err := unpackSplits(archive, out); err == nil {
			t.Errorf("unpacked %q", bad)
		}
		if after, _ := download.FileSHA256(archive); after != before {
			t.Errorf("refusing %q changed the tar", bad)
		}
		if _, err := os.Stat(out); !os.IsNotExist(err) {
			t.Errorf("refusing %q left %s behind", bad, out)
		}
	}
}
