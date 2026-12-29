// Package download fetches files from Roundhouse's model cache: it checks free
// disk space first, downloads a large file over several parallel Range
// requests, resumes an interrupted download, and verifies a SHA-256 checksum
// before the file appears at its final path. Runtime adapters use it for model
// files and runtime packages.
package download

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/hickoryflow/tender/internal/state"
)

// Streams is how many parallel Range requests download a large file; 1
// downloads every file with one request. cmd/tender sets it from the config.
// One HTTPS stream from the cache reaches about 380 MB/s, and 4 fill 10 GbE.
var Streams = 4

// minPiece is the smallest piece worth its own stream: a file whose missing
// part is under two of them downloads with one request.
var minPiece int64 = 64 << 20

var (
	// ErrNoSpace means the rest of the file does not fit on the destination's
	// filesystem. The partial file is kept, so a later call resumes it.
	ErrNoSpace = errors.New("download: not enough free disk space")
	// ErrChecksum means the finished file did not match the expected SHA-256.
	// The bad file is removed, so a later call starts over.
	ErrChecksum = errors.New("download: checksum mismatch")
)

// Fetch downloads url to dest and returns nil once dest holds a file whose
// SHA-256 is wantSHA256 (hex). An existing dest with the right checksum is kept
// as is. Bytes arrive in dest+".part", which a later call resumes with an HTTP
// Range request, and dest is only created by renaming the verified part file.
// When the server answers Range with 206 and the rest of the file is large,
// up to Streams requests each fetch one piece of it into its place in the part
// file, and dest+".part.pieces" records how far each piece got, so a later
// call fetches only what is missing. A server that ignores Range, or a small
// file, gets one request.
// progress, when not nil, receives the bytes written so far and the total
// size, which is 0 when the server does not report one.
func Fetch(ctx context.Context, client *http.Client, url, dest, wantSHA256 string, progress func(done, total int64)) error {
	want := strings.ToLower(wantSHA256)
	if len(want) != sha256.Size*2 {
		return fmt.Errorf("download %s: want a hex sha256, got %q", filepath.Base(dest), wantSHA256)
	}
	if client == nil {
		client = http.DefaultClient
	}
	// A cache link may redirect to presigned storage on another host. Go
	// would send the signed link there as Referer, so drop it on redirects.
	c := *client
	check := client.CheckRedirect
	c.CheckRedirect = func(r *http.Request, via []*http.Request) error {
		r.Header.Del("Referer")
		if check != nil {
			return check(r, via)
		}
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return nil
	}
	client = &c
	if got, err := FileSHA256(dest); err == nil {
		if got == want {
			return nil
		}
		if err := os.Remove(dest); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return err
	}

	part := dest + ".part"
	f, err := os.OpenFile(part, os.O_CREATE|os.O_RDWR, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := os.Stat(part + ".pieces"); err == nil {
		ps, err := readPieces(part + ".pieces")
		if fi, serr := f.Stat(); err == nil && serr == nil && fi.Size() == ps.Size {
			return fetchPieces(ctx, client, url, dest, want, f, ps, nil, progress)
		}
		// The record doesn't match the part file, whose holes would pass for
		// bytes, so start over.
		if err := f.Truncate(0); err != nil {
			return err
		}
		os.Remove(part + ".pieces")
	}
	h := sha256.New()
	// Hashing the bytes already on disk lets the checksum cover the whole file
	// without reading it a second time at the end.
	offset, err := io.Copy(h, f)
	if err != nil {
		return err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	// Range from byte 0 too: a 206 says the server can serve pieces.
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("download %s: %w", filepath.Base(dest), err)
	}
	defer resp.Body.Close()

	var total int64
	switch resp.StatusCode {
	case http.StatusPartialContent:
		start, size, err := parseContentRange(resp.Header.Get("Content-Range"))
		if err != nil || start != offset {
			return fmt.Errorf("download %s: unexpected Content-Range %q for offset %d", filepath.Base(dest), resp.Header.Get("Content-Range"), offset)
		}
		total = size
	case http.StatusOK:
		// The server ignored the Range header, so start again from byte 0.
		if offset > 0 {
			if err := f.Truncate(0); err != nil {
				return err
			}
			if _, err := f.Seek(0, io.SeekStart); err != nil {
				return err
			}
			h.Reset()
			offset = 0
		}
		if resp.ContentLength > 0 {
			total = resp.ContentLength
		}
	case http.StatusRequestedRangeNotSatisfiable:
		// The part file already holds every byte; only the checksum is left.
		total = offset
	default:
		return fmt.Errorf("download %s: server answered %s", filepath.Base(dest), resp.Status)
	}

	if total > 0 {
		free, err := freeBytes(filepath.Dir(dest))
		if err != nil {
			return err
		}
		if need := total - offset; need > free {
			return fmt.Errorf("%w: %s needs %d more bytes, %d free", ErrNoSpace, filepath.Base(dest), need, free)
		}
	}

	if rest := total - offset; resp.StatusCode == http.StatusPartialContent && total > 0 && Streams > 1 && rest >= 2*minPiece {
		n := min(int64(Streams), rest/minPiece)
		ps := &pieces{Size: total}
		for i := range n {
			start := offset + rest*i/n
			ps.Pieces = append(ps.Pieces, piece{Start: start, End: offset + rest*(i+1)/n, Pos: start})
		}
		if err := f.Truncate(total); err != nil {
			return err
		}
		if err := ps.save(part+".pieces", f); err != nil {
			return err
		}
		// This response already streams from offset, so it fetches the first piece.
		return fetchPieces(ctx, client, url, dest, want, f, ps, resp, progress)
	}

	if resp.StatusCode != http.StatusRequestedRangeNotSatisfiable {
		w := io.MultiWriter(f, h, &counter{done: offset, total: total, progress: progress})
		if _, err := io.Copy(w, resp.Body); err != nil {
			return fmt.Errorf("download %s: %w", filepath.Base(dest), err)
		}
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}

	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		os.Remove(part)
		return fmt.Errorf("%w: %s is %s, want %s", ErrChecksum, filepath.Base(dest), got, want)
	}
	return os.Rename(part, dest)
}

// piece is the bytes [Start, End) of a file, of which [Start, Pos) are on disk.
type piece struct {
	Start int64 `json:"start"`
	End   int64 `json:"end"`
	Pos   int64 `json:"pos"`
}

// pieces is the record in a part file's .pieces file: the file's size and its
// pieces, which together cover the bytes still to fetch when it was made.
type pieces struct {
	Size   int64   `json:"size"`
	Pieces []piece `json:"pieces"`
}

func readPieces(path string) (*pieces, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var ps pieces
	if err := json.Unmarshal(data, &ps); err != nil {
		return nil, err
	}
	for _, p := range ps.Pieces {
		if p.Start < 0 || p.Start > p.Pos || p.Pos > p.End || p.End > ps.Size {
			return nil, fmt.Errorf("bad piece %+v of %d bytes", p, ps.Size)
		}
	}
	return &ps, nil
}

// save syncs f, so every byte the record counts is on disk, then writes the
// record.
func (ps *pieces) save(path string, f *os.File) error {
	if err := f.Sync(); err != nil {
		return err
	}
	data, err := json.Marshal(ps)
	if err != nil {
		return err
	}
	return state.WriteFile(path, data, 0o644)
}

// fetchPieces fetches every piece's missing bytes into f, one request each at
// the same time, with first, when not nil, as the response for the first
// piece. It saves the record every 2 seconds and when it stops, so an
// interrupted download resumes from there, then checks the whole file's
// SHA-256 and renames it to dest.
func fetchPieces(ctx context.Context, client *http.Client, url, dest, want string, f *os.File, ps *pieces, first *http.Response, progress func(done, total int64)) error {
	name, record := filepath.Base(dest), f.Name()+".pieces"
	if first != nil {
		defer first.Body.Close()
	}
	var mu sync.Mutex // guards ps's positions, done and progress calls
	done := ps.Size
	for _, p := range ps.Pieces {
		done -= p.End - p.Pos
	}
	free, err := freeBytes(filepath.Dir(dest))
	if err != nil {
		return err
	}
	if need := ps.Size - done; need > free {
		return fmt.Errorf("%w: %s needs %d more bytes, %d free", ErrNoSpace, name, need, free)
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	errs := make(chan error, len(ps.Pieces))
	running := 0
	for i := range ps.Pieces {
		if ps.Pieces[i].Pos == ps.Pieces[i].End {
			continue
		}
		var resp *http.Response
		if i == 0 {
			resp = first
		}
		running++
		go func(p *piece) {
			errs <- fetchPiece(ctx, client, url, f, ps.Size, p, resp, func(n int64) {
				mu.Lock()
				defer mu.Unlock()
				p.Pos += n
				done += n
				if progress != nil {
					progress(done, ps.Size)
				}
			})
		}(&ps.Pieces[i])
	}
	tick := time.NewTicker(2 * time.Second)
	defer tick.Stop()
	for running > 0 {
		select {
		case e := <-errs:
			running--
			if e != nil && err == nil {
				err = fmt.Errorf("download %s: %w", name, e)
				cancel()
			}
		case <-tick.C:
			mu.Lock()
			serr := ps.save(record, f)
			mu.Unlock()
			if serr != nil && err == nil {
				err = serr
				cancel()
			}
		}
	}
	if err != nil {
		ps.save(record, f)
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	os.Remove(record)
	got, err := FileSHA256(f.Name())
	if err != nil {
		return err
	}
	if got != want {
		os.Remove(f.Name())
		return fmt.Errorf("%w: %s is %s, want %s", ErrChecksum, name, got, want)
	}
	return os.Rename(f.Name(), dest)
}

// fetchPiece writes p's missing bytes to f at their offsets, from resp when
// it is not nil and otherwise from a Range request of its own, calling wrote
// after each write.
func fetchPiece(ctx context.Context, client *http.Client, url string, f *os.File, size int64, p *piece, resp *http.Response, wrote func(n int64)) error {
	pos, end := p.Pos, p.End
	if resp == nil {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return err
		}
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", pos, end-1))
		if resp, err = client.Do(req); err != nil {
			return err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusPartialContent {
			return fmt.Errorf("server answered %s to a request for bytes %d-%d", resp.Status, pos, end-1)
		}
		start, total, err := parseContentRange(resp.Header.Get("Content-Range"))
		if err != nil || start != pos || total != size {
			return fmt.Errorf("unexpected Content-Range %q for bytes %d-%d of %d", resp.Header.Get("Content-Range"), pos, end-1, size)
		}
	}
	body := io.LimitReader(resp.Body, end-pos)
	buf := make([]byte, 1<<20)
	for pos < end {
		n, err := body.Read(buf)
		if n > 0 {
			if _, werr := f.WriteAt(buf[:n], pos); werr != nil {
				return werr
			}
			pos += int64(n)
			wrote(int64(n))
		}
		if err == io.EOF && pos < end {
			return io.ErrUnexpectedEOF
		}
		if err != nil && err != io.EOF {
			return err
		}
	}
	return nil
}

// FileSHA256 returns the hex SHA-256 of the file at path.
func FileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// parseContentRange reads "bytes start-end/size". It returns size 0 when the
// size is "*".
func parseContentRange(v string) (start, size int64, err error) {
	rangePart, sizePart, ok := strings.Cut(strings.TrimPrefix(v, "bytes "), "/")
	startPart, _, ok2 := strings.Cut(rangePart, "-")
	if !ok || !ok2 {
		return 0, 0, fmt.Errorf("bad Content-Range %q", v)
	}
	if start, err = strconv.ParseInt(startPart, 10, 64); err != nil {
		return 0, 0, err
	}
	if sizePart == "*" {
		return start, 0, nil
	}
	size, err = strconv.ParseInt(sizePart, 10, 64)
	return start, size, err
}

func freeBytes(dir string) (int64, error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return 0, fmt.Errorf("free space of %s: %w", dir, err)
	}
	return int64(st.Bavail) * int64(st.Bsize), nil
}

type counter struct {
	done, total int64
	progress    func(done, total int64)
}

func (c *counter) Write(p []byte) (int, error) {
	c.done += int64(len(p))
	if c.progress != nil {
		c.progress(c.done, c.total)
	}
	return len(p), nil
}
