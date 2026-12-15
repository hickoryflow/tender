// Package pyrttest serves a real Hugging Face model as the tar archive
// Roundhouse's cache serves, for the vLLM and MLX tests that need the network.
package pyrttest

import (
	"archive/tar"
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hickoryflow/tender/internal/download"
)

// ModelArchive downloads files of a Hugging Face repo into the user cache
// directory, once, packs them into a tar and serves it. It returns the
// archive's URL and SHA-256.
func ModelArchive(t *testing.T, repo string, files ...string) (url, sha256 string) {
	t.Helper()
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	src := filepath.Join(cache, "tender-test", "hf", strings.ReplaceAll(repo, "/", "--"))
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		dest := filepath.Join(src, f)
		if _, err := os.Stat(dest); err == nil {
			continue
		}
		if err := fetch(t.Context(), "https://huggingface.co/"+repo+"/resolve/main/"+f, dest); err != nil {
			t.Fatalf("download %s/%s: %v", repo, f, err)
		}
	}

	archive := filepath.Join(t.TempDir(), "model.tar")
	out, err := os.Create(archive)
	if err != nil {
		t.Fatal(err)
	}
	tw := tar.NewWriter(out)
	for _, f := range files {
		in, err := os.Open(filepath.Join(src, f))
		if err != nil {
			t.Fatal(err)
		}
		fi, _ := in.Stat()
		tw.WriteHeader(&tar.Header{Name: f, Mode: 0o644, Size: fi.Size(), Typeflag: tar.TypeReg})
		if _, err := io.Copy(tw, in); err != nil {
			t.Fatal(err)
		}
		in.Close()
	}
	if err := tw.Close(); err != nil {
		t.Fatal(err)
	}
	out.Close()
	sum, err := download.FileSHA256(archive)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, archive)
	}))
	t.Cleanup(srv.Close)
	return srv.URL + "/model.tar", sum
}

func fetch(ctx context.Context, url, dest string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return &os.PathError{Op: "GET", Path: url, Err: os.ErrNotExist}
	}
	tmp := dest + ".tmp"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	if _, err := io.Copy(f, resp.Body); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, dest)
}
