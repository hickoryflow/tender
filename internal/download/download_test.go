package download

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
	"time"
)

func testFile() ([]byte, string) {
	data := make([]byte, 300_000)
	for i := range data {
		data[i] = byte(i*7 + i/251)
	}
	sum := sha256.Sum256(data)
	return data, hex.EncodeToString(sum[:])
}

// server serves data with Range support, or ignores Range when noRange is set,
// and records the Range header and body bytes of each request.
type server struct {
	*httptest.Server
	mu      sync.Mutex
	ranges  []string
	written int64
}

func newServer(t *testing.T, data []byte, noRange bool) *server {
	s := &server{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		s.ranges = append(s.ranges, r.Header.Get("Range"))
		s.mu.Unlock()
		if noRange {
			r.Header.Del("Range")
		}
		cw := &countingWriter{ResponseWriter: w, s: s}
		http.ServeContent(cw, r, "model.gguf", time.Time{}, bytes.NewReader(data))
	}))
	t.Cleanup(s.Close)
	return s
}

type countingWriter struct {
	http.ResponseWriter
	s *server
}

func (w *countingWriter) Write(p []byte) (int, error) {
	w.s.mu.Lock()
	w.s.written += int64(len(p))
	w.s.mu.Unlock()
	return w.ResponseWriter.Write(p)
}

func TestFetchResumesPartialFile(t *testing.T) {
	data, sum := testFile()
	srv := newServer(t, data, false)
	dest := filepath.Join(t.TempDir(), "m.gguf")
	const have = 123_457
	if err := os.WriteFile(dest+".part", data[:have], 0o644); err != nil {
		t.Fatal(err)
	}

	var lastDone, lastTotal int64
	err := Fetch(context.Background(), nil, srv.URL, dest, sum, func(done, total int64) { lastDone, lastTotal = done, total })
	if err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile(dest)
	if !bytes.Equal(got, data) {
		t.Fatalf("dest has %d bytes and differs from the source", len(got))
	}
	if srv.ranges[0] != "bytes=123457-" || srv.written != int64(len(data)-have) {
		t.Fatalf("server saw Range %q and sent %d bytes; want a resume that sends %d", srv.ranges[0], srv.written, len(data)-have)
	}
	if lastDone != int64(len(data)) || lastTotal != int64(len(data)) {
		t.Fatalf("last progress %d/%d, want %d/%d", lastDone, lastTotal, len(data), len(data))
	}
	if _, err := os.Stat(dest + ".part"); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("part file left behind: %v", err)
	}

	// A second call finds the verified file and downloads nothing.
	if err := Fetch(context.Background(), nil, srv.URL, dest, sum, nil); err != nil || len(srv.ranges) != 1 {
		t.Fatalf("second Fetch: err %v, %d requests", err, len(srv.ranges))
	}
}

func TestFetchRestartsWhenServerIgnoresRange(t *testing.T) {
	defer func(m int64) { minPiece = m }(minPiece)
	minPiece = 50_000 // large enough for pieces, but the server can't serve them
	data, sum := testFile()
	srv := newServer(t, data, true)
	dest := filepath.Join(t.TempDir(), "m.gguf")
	// A stale part file whose bytes are wrong: a resume would keep them.
	if err := os.WriteFile(dest+".part", bytes.Repeat([]byte{0xff}, 1000), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Fetch(context.Background(), nil, srv.URL, dest, sum, nil); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dest); !bytes.Equal(got, data) || len(srv.ranges) != 1 {
		t.Fatalf("dest correct: %v after %d requests, want 1", bytes.Equal(got, data), len(srv.ranges))
	}
}

func TestFetchCompletePartFileOnlyNeedsVerifying(t *testing.T) {
	data, sum := testFile()
	srv := newServer(t, data, false)
	dest := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(dest+".part", data, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Fetch(context.Background(), nil, srv.URL, dest, sum, nil); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dest); !bytes.Equal(got, data) || srv.ranges[0] != "bytes=300000-" {
		t.Fatalf("dest correct: %v, Range %q", bytes.Equal(got, data), srv.ranges[0])
	}
}

func TestFetchRejectsChecksumMismatch(t *testing.T) {
	data, _ := testFile()
	srv := newServer(t, data, false)
	dest := filepath.Join(t.TempDir(), "m.gguf")
	other := sha256.Sum256([]byte("something else"))
	err := Fetch(context.Background(), nil, srv.URL, dest, hex.EncodeToString(other[:]), nil)
	if !errors.Is(err, ErrChecksum) {
		t.Fatalf("got %v, want ErrChecksum", err)
	}
	for _, p := range []string{dest, dest + ".part"} {
		if _, err := os.Stat(p); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s exists after a checksum mismatch", p)
		}
	}
}

func TestFetchChecksFreeSpaceBeforeWriting(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "4611686018427387904") // 4 EiB
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()
	dest := filepath.Join(t.TempDir(), "huge.gguf")
	_, sum := testFile()
	err := Fetch(context.Background(), nil, srv.URL, dest, sum, nil)
	if !errors.Is(err, ErrNoSpace) {
		t.Fatalf("got %v, want ErrNoSpace", err)
	}
	if fi, err := os.Stat(dest + ".part"); err != nil || fi.Size() != 0 {
		t.Fatalf("part file should exist and be empty: %v", err)
	}
}

// A cache link that redirects to presigned storage on another host resumes
// with Range there and never hands the signed link over as Referer.
func TestFetchFollowsRedirectWithoutReferer(t *testing.T) {
	data, sum := testFile()
	var referer string
	store := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		referer = r.Header.Get("Referer")
		http.ServeContent(w, r, "m", time.Time{}, bytes.NewReader(data))
	}))
	defer store.Close()
	cache := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, store.URL+"/bucket/m?X-Amz-Signature=x", http.StatusFound)
	}))
	defer cache.Close()

	dest := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(dest+".part", data[:1000], 0o644); err != nil {
		t.Fatal(err)
	}
	// Go sets Referer on a redirect when the request had one, as a browser would.
	client := &http.Client{Transport: refererTransport{}}
	if err := Fetch(context.Background(), client, cache.URL+"/cache/m?sig=secret", dest, sum, nil); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dest); !bytes.Equal(got, data) {
		t.Fatal("downloaded file differs")
	}
	if referer != "" {
		t.Fatalf("storage got Referer %q", referer)
	}
}

// refererTransport sets Referer on every request that lacks one, as the
// signed link would be sent if Fetch did not remove it.
type refererTransport struct{}

func (refererTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.Header.Get("Referer") == "" && r.Response == nil {
		r = r.Clone(r.Context())
		r.Header.Set("Referer", r.URL.String())
	}
	return http.DefaultTransport.RoundTrip(r)
}

// A large file comes in Streams pieces, the first from the request that found
// the server serves ranges. When one piece breaks off, the record keeps every
// piece's progress and the next call fetches only the missing bytes.
func TestFetchPiecesResumeOnlyMissingBytes(t *testing.T) {
	defer func(m int64) { minPiece = m }(minPiece)
	minPiece = 50_000 // 300000 bytes in 4 pieces of 75000
	data, sum := testFile()
	var mu sync.Mutex
	var ranges []string
	var sent int64
	broke, try := false, "1"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// A request the first try canceled can still arrive during the second,
		// so each try's requests carry its number and only the current try counts.
		this := r.Header.Get("X-Try")
		mu.Lock()
		if this == try {
			ranges = append(ranges, r.Header.Get("Range"))
		}
		breakThis := this == "1" && r.Header.Get("Range") == "bytes=150000-224999" && !broke
		broke = broke || breakThis
		mu.Unlock()
		cw := &cutWriter{ResponseWriter: w, mu: &mu, left: -1, count: func(n int) {
			if this == "2" {
				sent += int64(n)
			}
		}}
		if breakThis {
			cw.left = 10_000
		}
		http.ServeContent(cw, r, "m", time.Time{}, bytes.NewReader(data))
	}))
	defer srv.Close()
	dest := filepath.Join(t.TempDir(), "m.gguf")

	client := func(n string) *http.Client { return &http.Client{Transport: tryTransport(n)} }
	if err := Fetch(context.Background(), client("1"), srv.URL, dest, sum, nil); err == nil {
		t.Fatal("first Fetch succeeded though a piece broke off")
	}
	mu.Lock()
	first := ranges
	mu.Unlock()
	want := map[string]bool{"bytes=0-": true, "bytes=75000-149999": true, "bytes=150000-224999": true, "bytes=225000-299999": true}
	// The broken piece cancels the others, so some may never be sent.
	for _, r := range first {
		if !want[r] {
			t.Fatalf("first Fetch sent ranges %q, want only the 4 pieces", first)
		}
	}
	if !slices.Contains(first, "bytes=0-") || !slices.Contains(first, "bytes=150000-224999") {
		t.Fatalf("first Fetch sent ranges %q, want the first and the broken piece among them", first)
	}
	ps, err := readPieces(dest + ".part.pieces")
	if err != nil {
		t.Fatal(err)
	}
	var missing int64
	for _, p := range ps.Pieces {
		missing += p.End - p.Pos
	}
	if p := ps.Pieces[2]; p.Pos < 160_000 || missing >= int64(len(data)) {
		t.Fatalf("record %+v keeps too little of the first try", ps.Pieces)
	}

	mu.Lock()
	ranges, try = nil, "2"
	mu.Unlock()
	var lastDone int64
	if err := Fetch(context.Background(), client("2"), srv.URL, dest, sum, func(done, total int64) { lastDone = done }); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(dest); !bytes.Equal(got, data) {
		t.Fatal("dest differs from the source")
	}
	mu.Lock()
	defer mu.Unlock()
	if sent != missing || lastDone != int64(len(data)) {
		t.Fatalf("resume sent %d bytes for %d missing (ranges %q), progress ended at %d", sent, missing, ranges, lastDone)
	}
	for _, p := range []string{dest + ".part", dest + ".part.pieces"} {
		if _, err := os.Stat(p); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("%s left behind", p)
		}
	}
}

// tryTransport sets X-Try on each request to the try it belongs to.
type tryTransport string

func (n tryTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	r = r.Clone(r.Context())
	r.Header.Set("X-Try", string(n))
	return http.DefaultTransport.RoundTrip(r)
}

// cutWriter passes the number of body bytes it sends to count, under mu, and,
// when left is not negative, breaks the connection after that many.
type cutWriter struct {
	http.ResponseWriter
	mu    *sync.Mutex
	count func(n int)
	left  int
}

func (w *cutWriter) Write(p []byte) (int, error) {
	if w.left >= 0 && len(p) > w.left {
		p = p[:w.left]
		w.ResponseWriter.Write(p)
		w.ResponseWriter.(http.Flusher).Flush()
		w.mu.Lock()
		w.count(len(p))
		w.mu.Unlock()
		panic(http.ErrAbortHandler)
	}
	if w.left >= 0 {
		w.left -= len(p)
	}
	w.mu.Lock()
	w.count(len(p))
	w.mu.Unlock()
	return w.ResponseWriter.Write(p)
}
