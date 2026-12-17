package llamacpp

import (
	"bufio"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"strings"
)

// isEmbeddingModel reports whether the GGUF file at path is an embedding
// model, which llama.cpp marks with a "<arch>.pooling_type" metadata key.
// Chat models have none. Any read error counts as not an embedding model.
func isEmbeddingModel(path string) bool {
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	r := bufio.NewReader(f)
	var hdr struct {
		Magic   [4]byte
		Version uint32
		Tensors uint64
		KVs     uint64
	}
	if binary.Read(r, binary.LittleEndian, &hdr) != nil || string(hdr.Magic[:]) != "GGUF" || hdr.Version < 2 {
		return false
	}
	for i := uint64(0); i < hdr.KVs; i++ {
		key, err := ggufString(r)
		if err != nil {
			return false
		}
		if strings.HasSuffix(key, ".pooling_type") {
			return true
		}
		var typ uint32
		if binary.Read(r, binary.LittleEndian, &typ) != nil || skipGGUFValue(r, typ) != nil {
			return false
		}
	}
	return false
}

func ggufString(r *bufio.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 1<<20 {
		return "", errors.New("gguf: string too long")
	}
	b := make([]byte, n)
	_, err := io.ReadFull(r, b)
	return string(b), err
}

// ggufSizes holds the byte size of each fixed-size GGUF value type.
var ggufSizes = map[uint32]int64{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

func skipGGUFValue(r *bufio.Reader, typ uint32) error {
	switch typ {
	case 8: // string
		var n uint64
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return err
		}
		_, err := r.Discard(int(n))
		return err
	case 9: // array: element type, count, elements
		var elem uint32
		var n uint64
		if err := binary.Read(r, binary.LittleEndian, &elem); err != nil {
			return err
		}
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return err
		}
		if size, ok := ggufSizes[elem]; ok {
			_, err := io.CopyN(io.Discard, r, size*int64(n))
			return err
		}
		for j := uint64(0); j < n; j++ {
			if err := skipGGUFValue(r, elem); err != nil {
				return err
			}
		}
		return nil
	}
	size, ok := ggufSizes[typ]
	if !ok {
		return errors.New("gguf: unknown value type")
	}
	_, err := r.Discard(int(size))
	return err
}
