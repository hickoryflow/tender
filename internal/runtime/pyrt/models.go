package pyrt

import (
	"context"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/hickoryflow/tender/internal/contract"
	"github.com/hickoryflow/tender/internal/download"
	rt "github.com/hickoryflow/tender/internal/runtime"
)

// Models keeps Hugging Face style model directories in Dir, one per model:
// config.json, the *.safetensors weights and the tokenizer files. A placement
// gives one link and one SHA-256, so Roundhouse's cache serves each model
// directory as one tar (or tar.gz) archive. Download verifies the archive,
// unpacks it, and records its checksum in Dir/<name>.sha256, which also marks
// the directory complete.
type Models struct {
	Dir    string
	Client *http.Client
	// Check checks that a model directory holds what the runtime loads.
	// Default: the Hugging Face files above.
	Check func(dir string) error
}

func (s Models) check(dir string) error {
	if s.Check != nil {
		return s.Check(dir)
	}
	return checkModelDir(dir)
}

// Path maps a model name, which may contain slashes, to its directory.
func (s Models) Path(model string) (string, error) {
	name := strings.ReplaceAll(model, "/", "--")
	for _, seg := range strings.Split(model, "/") {
		if seg == "" || strings.HasPrefix(seg, ".") || strings.ContainsAny(seg, `\`) {
			return "", fmt.Errorf("bad model name %q", model)
		}
	}
	return filepath.Join(s.Dir, name), nil
}

// Ready returns the model's directory once it is downloaded and complete.
func (s Models) Ready(model string) (string, error) {
	dir, err := s.Path(model)
	if err != nil {
		return "", err
	}
	if _, err := os.Stat(dir + ".sha256"); err != nil {
		return "", fmt.Errorf("model %s is not downloaded", model)
	}
	return dir, s.check(dir)
}

// checkModelDir checks for the files every runtime needs to load a model:
// Hugging Face format (config.json, tokenizer_config.json, *.safetensors) or
// Mistral format (params.json, tekken.json, consolidated*.safetensors), such
// as Voxtral, which vLLM detects from those files.
func checkModelDir(dir string) error {
	has := func(pattern string) bool {
		m, _ := filepath.Glob(filepath.Join(dir, pattern))
		return len(m) > 0
	}
	if has("params.json") && has("tekken.json") && has("consolidated*.safetensors") {
		return nil
	}
	for _, f := range []string{"config.json", "tokenizer_config.json"} {
		if !has(f) {
			return fmt.Errorf("model directory %s has no %s (or params.json, tekken.json and consolidated*.safetensors for a Mistral-format model)", filepath.Base(dir), f)
		}
	}
	if !has("*.safetensors") {
		return fmt.Errorf("model directory %s has no *.safetensors weights", filepath.Base(dir))
	}
	return nil
}

// Download fetches and unpacks m.Source. The archive is resumed and checked
// by internal/download and deleted once unpacked.
func (s Models) Download(ctx context.Context, m contract.PlacedModel, progress rt.Progress) error {
	dir, err := s.Path(m.Model)
	if err != nil {
		return err
	}
	sum := strings.ToLower(m.SHA256)
	if b, err := os.ReadFile(dir + ".sha256"); err == nil && strings.TrimSpace(string(b)) == sum {
		return nil
	}
	name := filepath.Base(dir)
	archive := filepath.Join(s.Dir, ".downloads", name+".tar")
	if err := download.Fetch(ctx, s.Client, m.Source, archive, m.SHA256, progress); err != nil {
		return err
	}
	tmp := filepath.Join(s.Dir, ".tmp-"+name)
	if err := os.RemoveAll(tmp); err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	if err := extractArchive(archive, tmp, false); err != nil {
		return fmt.Errorf("unpack %s: %w", m.Model, err)
	}
	// Accept an archive that wraps the files in one top directory.
	root := tmp
	if entries, _ := os.ReadDir(tmp); len(entries) == 1 && entries[0].IsDir() {
		root = filepath.Join(tmp, entries[0].Name())
	}
	if err := s.check(root); err != nil {
		return fmt.Errorf("archive for %s: %w", m.Model, err)
	}
	os.Remove(dir + ".sha256")
	if err := os.RemoveAll(dir); err != nil {
		return err
	}
	if err := os.Rename(root, dir); err != nil {
		return err
	}
	if err := os.WriteFile(dir+".sha256", []byte(sum+"\n"), 0o644); err != nil {
		return err
	}
	os.Remove(archive)
	return nil
}

// TokenizersDir holds tokenizer folders Roundhouse sends apart from a
// model's files (contract 1.18.0), one per model, named like the model's
// directory. A model name can't start with a dot, so no model directory
// lands here.
const TokenizersDir = ".tokenizers"

// Tokenizer returns the directory holding m's tokenizer folder from
// m.TokenizerSource, downloading, checking and unpacking it first unless the
// one on disk has m.TokenizerSHA256. It never touches the model's own files.
func (s Models) Tokenizer(ctx context.Context, m contract.PlacedModel) (string, error) {
	model, err := s.Path(m.Model)
	if err != nil {
		return "", err
	}
	name := filepath.Base(model)
	dir := filepath.Join(s.Dir, TokenizersDir, name)
	sum := strings.ToLower(m.TokenizerSHA256)
	if b, err := os.ReadFile(dir + ".sha256"); err == nil && strings.TrimSpace(string(b)) == sum {
		return dir, nil
	}
	archive := filepath.Join(s.Dir, ".downloads", name+".tokenizer.tar")
	if err := download.Fetch(ctx, s.Client, m.TokenizerSource, archive, sum, nil); err != nil {
		return "", fmt.Errorf("tokenizer for %s: %w", m.Model, err)
	}
	tmp := filepath.Join(s.Dir, TokenizersDir, ".tmp-"+name)
	if err := os.RemoveAll(tmp); err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)
	if err := extractArchive(archive, tmp, false); err != nil {
		return "", fmt.Errorf("unpack tokenizer for %s: %w", m.Model, err)
	}
	if entries, _ := os.ReadDir(tmp); len(entries) == 0 {
		return "", fmt.Errorf("tokenizer archive for %s is empty", m.Model)
	}
	os.Remove(dir + ".sha256")
	if err := os.RemoveAll(dir); err != nil {
		return "", err
	}
	if err := os.Rename(tmp, dir); err != nil {
		return "", err
	}
	if err := os.WriteFile(dir+".sha256", []byte(sum+"\n"), 0o644); err != nil {
		return "", err
	}
	os.Remove(archive)
	return dir, nil
}

// List lists the complete model directories, with the archive checksum and
// the total size of their files.
func (s Models) List() ([]rt.ModelFile, error) {
	sums, err := filepath.Glob(filepath.Join(s.Dir, "*.sha256"))
	if err != nil {
		return nil, err
	}
	var out []rt.ModelFile
	for _, p := range sums {
		dir := strings.TrimSuffix(p, ".sha256")
		if s.check(dir) != nil {
			continue
		}
		sum, _ := os.ReadFile(p)
		var size int64
		filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
			if err == nil && d.Type().IsRegular() {
				if fi, err := d.Info(); err == nil {
					size += fi.Size()
				}
			}
			return nil
		})
		out = append(out, rt.ModelFile{
			Model:  strings.ReplaceAll(filepath.Base(dir), "--", "/"),
			Path:   dir,
			SHA256: strings.TrimSpace(string(sum)),
			Bytes:  size,
		})
	}
	return out, nil
}
