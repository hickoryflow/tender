package pyrt

import (
	"archive/tar"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
	rt "github.com/hickoryflow/tender/internal/runtime"
)

// A tokenizer folder sent apart from the model (contract 1.18.0) is checked
// against its own sha256, lands beside the model's files and never inside
// them, is fetched once per sha256, and goes with delete_files.
func TestTokenizerSource(t *testing.T) {
	var buf bytes.Buffer
	tw := tar.NewWriter(&buf)
	tw.WriteHeader(&tar.Header{Name: "./", Typeflag: tar.TypeDir, Mode: 0o755})
	tw.WriteHeader(&tar.Header{Name: "./tokenizer.json", Typeflag: tar.TypeReg, Mode: 0o644, Size: 2})
	tw.Write([]byte("{}"))
	tw.Close()
	sum := sha256.Sum256(buf.Bytes())
	var fetches atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fetches.Add(1)
		http.ServeContent(w, r, "t.tar", time.Time{}, bytes.NewReader(buf.Bytes()))
	}))
	defer srv.Close()

	dir := t.TempDir()
	s := Models{Dir: dir}
	model := filepath.Join(dir, "org--m")
	if err := os.MkdirAll(model, 0o755); err != nil {
		t.Fatal(err)
	}
	m := contract.PlacedModel{Model: "org/m", Tokenizer: "tokenizer-compat", TokenizerSource: srv.URL + "/t.tar"}

	m.TokenizerSHA256 = hex.EncodeToString(make([]byte, 32))
	if _, err := s.Tokenizer(context.Background(), m); err == nil {
		t.Fatal("a tokenizer archive with the wrong sha256 was accepted")
	}
	m.TokenizerSHA256 = hex.EncodeToString(sum[:])
	got, err := s.Tokenizer(context.Background(), m)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(dir, ".tokenizers", "org--m"); got != want {
		t.Errorf("tokenizer dir = %s, want %s", got, want)
	}
	if _, err := os.Stat(filepath.Join(got, "tokenizer.json")); err != nil {
		t.Errorf("tokenizer.json not unpacked: %v", err)
	}
	if entries, _ := os.ReadDir(model); len(entries) != 0 {
		t.Errorf("the model's own files changed: %v", entries)
	}
	before := fetches.Load()
	if _, err := s.Tokenizer(context.Background(), m); err != nil || fetches.Load() != before {
		t.Errorf("same sha256 again: err %v, %d more fetches", err, fetches.Load()-before)
	}

	if _, _, err := rt.DeleteModelFiles(dir, "org/m"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(got); !os.IsNotExist(err) {
		t.Errorf("delete left the tokenizer folder: %v", err)
	}
}
