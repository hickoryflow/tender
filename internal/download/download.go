// Package download fetches files from Roundhouse's model cache: it checks free
// disk space first, resumes an interrupted download, and verifies a SHA-256
// checksum before the file appears at its final path. Runtime adapters use it
// for model files and runtime packages.
package download

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
)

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
	if offset > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
	}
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
