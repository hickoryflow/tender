package llamacpp

import (
	"archive/tar"
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"syscall"

	"github.com/hickoryflow/tender/internal/download"
)

// A split GGUF model (source_format tar) arrives as one uncompressed tar of
// <stem>-0000k-of-0000N.gguf files. It is unpacked into a directory of the
// same name as the single-file model would have, without the .gguf, and
// llama-server is started on the -00001- file, which finds its siblings.

// splitEntry is one split inside the tar: where its header starts, which is
// where the tar is cut once the split is copied out, and where its data is.
type splitEntry struct {
	name             string
	hdr, data, bytes int64
}

// firstSplit returns the -00001- file of the split model in dir.
func firstSplit(dir string) (string, bool) {
	m, _ := filepath.Glob(filepath.Join(dir, "*-00001-of-*.gguf"))
	if len(m) != 1 {
		return "", false
	}
	return m[0], true
}

// unpackSplits unpacks the tar at path into dir in place: it reads and checks
// every header first, then copies the splits out from the end of the tar
// backwards, cutting the tar off after each one, so the disk holds the tar
// plus at most one split more than its size. It changes nothing when the
// headers are refused or the largest split does not fit in the free space.
// Once it has started it removes dir and the tar on failure, since the tar
// is cut and has to be downloaded again.
func unpackSplits(path, dir string) error {
	f, err := os.OpenFile(path, os.O_RDWR, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	splits, err := readSplits(f)
	if err != nil {
		return err
	}
	var largest int64
	for _, s := range splits {
		largest = max(largest, s.bytes)
	}
	var st syscall.Statfs_t
	if err := syscall.Statfs(filepath.Dir(path), &st); err != nil {
		return fmt.Errorf("free space of %s: %w", filepath.Dir(path), err)
	}
	if free := int64(st.Bavail) * int64(st.Bsize); largest > free {
		return fmt.Errorf("%w: unpacking needs %d MB free for the largest split, %d MB is free", download.ErrNoSpace, (largest+1<<20-1)>>20, free>>20)
	}

	err = copySplits(f, splits, dir)
	if err != nil {
		os.RemoveAll(dir)
		os.Remove(path)
		if errors.Is(err, syscall.ENOSPC) {
			err = fmt.Errorf("%w: %v", download.ErrNoSpace, err)
		}
	}
	return err
}

func copySplits(f *os.File, splits []splitEntry, dir string) error {
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for i := len(splits) - 1; i >= 0; i-- {
		s := splits[i]
		if _, err := f.Seek(s.data, io.SeekStart); err != nil {
			return err
		}
		out, err := os.OpenFile(filepath.Join(dir, s.name), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o644)
		if err != nil {
			return err
		}
		n, err := io.Copy(out, io.LimitReader(f, s.bytes))
		if err == nil && n != s.bytes {
			err = io.ErrUnexpectedEOF
		}
		if err == nil {
			err = out.Sync()
		}
		if cerr := out.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return fmt.Errorf("copying %s: %w", s.name, err)
		}
		if err := f.Truncate(s.hdr); err != nil {
			return err
		}
	}
	return nil
}

// readSplits reads every header of the tar and checks that it holds one
// complete set of splits and nothing else: top-level regular files named
// <stem>-0000k-of-0000N.gguf with one stem and one N, each k from 1 to N once.
func readSplits(f *os.File) ([]splitEntry, error) {
	fi, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if magic, _ := bufio.NewReader(f).Peek(2); len(magic) == 2 && magic[0] == 0x1f && magic[1] == 0x8b {
		return nil, errors.New("archive is compressed; split GGUF models must come as an uncompressed tar")
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, err
	}
	// tar.Reader reads headers block by block and seeks over file data, so
	// the file's offset after Next is where the entry's data starts.
	tr := tar.NewReader(f)
	var splits []splitEntry
	var stem string
	var total int
	seen := map[int]bool{}
	next := int64(0) // where the next header starts
	for {
		h, err := tr.Next()
		if err == io.EOF {
			break
		} else if err != nil {
			return nil, err
		}
		if h.Typeflag != tar.TypeReg || hasSparse(h) {
			return nil, fmt.Errorf("archive entry %q is not a regular file", h.Name)
		}
		s, k, n, ok := parseSplitName(h.Name)
		if !ok {
			return nil, fmt.Errorf("archive entry %q is not named <stem>-0000k-of-0000N.gguf", h.Name)
		}
		if total == 0 {
			stem, total = s, n
		}
		if s != stem || n != total || k > n || seen[k] {
			return nil, fmt.Errorf("archive entry %q does not belong to %s-*-of-%05d.gguf", h.Name, stem, total)
		}
		seen[k] = true
		data, err := f.Seek(0, io.SeekCurrent)
		if err != nil {
			return nil, err
		}
		if h.Size < 0 || data+h.Size > fi.Size() {
			return nil, fmt.Errorf("archive entry %q runs past the end of the archive", h.Name)
		}
		splits = append(splits, splitEntry{name: h.Name, hdr: next, data: data, bytes: h.Size})
		next = (data + h.Size + 511) &^ 511
	}
	if total == 0 {
		return nil, errors.New("archive holds no GGUF splits")
	}
	if len(splits) != total {
		return nil, fmt.Errorf("archive holds %d of the %d splits of %s", len(splits), total, stem)
	}
	return splits, nil
}

func hasSparse(h *tar.Header) bool {
	for k := range h.PAXRecords {
		if strings.HasPrefix(k, "GNU.sparse.") {
			return true
		}
	}
	return false
}

// splitName matches the names llama-gguf-split writes.
var splitName = regexp.MustCompile(`^([^/\\]+)-([0-9]{5})-of-([0-9]{5})\.gguf$`)

// parseSplitName splits "<stem>-0000k-of-0000N.gguf" into its parts.
func parseSplitName(name string) (stem string, k, n int, ok bool) {
	m := splitName.FindStringSubmatch(name)
	if m == nil || !filepath.IsLocal(name) {
		return "", 0, 0, false
	}
	k, _ = strconv.Atoi(m[2])
	n, _ = strconv.Atoi(m[3])
	return m[1], k, n, k >= 1 && n >= 1
}
