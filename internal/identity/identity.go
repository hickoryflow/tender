// Package identity holds the node's Ed25519 key pair and signs control calls
// to Roundhouse in the format described in api/openapi.yaml.
package identity

import (
	"crypto/ed25519"
	"crypto/rand"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/hex"
	"encoding/pem"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

// MaxSkew is the largest clock difference Roundhouse accepts on a signed call.
const MaxSkew = 60 * time.Second

// Identity is a node's key pair. The private key never leaves the node.
type Identity struct {
	priv ed25519.PrivateKey
}

// Generate creates a new key pair.
func Generate() (*Identity, error) {
	_, priv, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		return nil, err
	}
	return &Identity{priv: priv}, nil
}

// Load reads a key saved by Save. It refuses a file that other users can read.
func Load(path string) (*Identity, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if info.Mode().Perm()&0o077 != 0 {
		return nil, fmt.Errorf("identity: %s is readable by other users (mode %v); run chmod 600", path, info.Mode().Perm())
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	block, _ := pem.Decode(data)
	if block == nil || block.Type != "PRIVATE KEY" {
		return nil, fmt.Errorf("identity: %s holds no PEM private key", path)
	}
	key, err := x509.ParsePKCS8PrivateKey(block.Bytes)
	if err != nil {
		return nil, fmt.Errorf("identity: %s: %w", path, err)
	}
	priv, ok := key.(ed25519.PrivateKey)
	if !ok {
		return nil, fmt.Errorf("identity: %s holds a %T, not an Ed25519 key", path, key)
	}
	return &Identity{priv: priv}, nil
}

// Save writes the private key as PKCS#8 PEM with mode 0600, replacing the file
// atomically so a crash never leaves a half-written key.
func (id *Identity) Save(path string) error {
	der, err := x509.MarshalPKCS8PrivateKey(id.priv)
	if err != nil {
		return err
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".node-key-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if err := pem.Encode(tmp, &pem.Block{Type: "PRIVATE KEY", Bytes: der}); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// PublicKey returns the node's public key.
func (id *Identity) PublicKey() ed25519.PublicKey {
	return id.priv.Public().(ed25519.PublicKey)
}

// PublicKeyBase64 returns the public key as sent in EnrollRequest.public_key.
func (id *Identity) PublicKeyBase64() string {
	return base64.StdEncoding.EncodeToString(id.PublicKey())
}

// Sign sets the X-Tender-Node, X-Tender-Timestamp and X-Tender-Signature
// headers on req. body must be the exact bytes sent as the request body.
func (id *Identity) Sign(req *http.Request, nodeID string, body []byte, now time.Time) {
	ts := now.Unix()
	sig := ed25519.Sign(id.priv, []byte(SigningString(req.Method, req.URL.Path, ts, body)))
	req.Header.Set(contract.HeaderNode, nodeID)
	req.Header.Set(contract.HeaderTimestamp, strconv.FormatInt(ts, 10))
	req.Header.Set(contract.HeaderSignature, base64.StdEncoding.EncodeToString(sig))
}

// SigningString is the message a control-call signature covers:
// METHOD "\n" PATH "\n" TIMESTAMP "\n" hex(sha256(body)).
func SigningString(method, path string, timestamp int64, body []byte) string {
	sum := sha256.Sum256(body)
	return method + "\n" + path + "\n" + strconv.FormatInt(timestamp, 10) + "\n" + hex.EncodeToString(sum[:])
}

// Verify checks the signature headers on req against pub, as Roundhouse does.
// body must be the exact bytes received.
func Verify(pub ed25519.PublicKey, req *http.Request, body []byte, now time.Time) error {
	tsHeader := req.Header.Get(contract.HeaderTimestamp)
	sigHeader := req.Header.Get(contract.HeaderSignature)
	if tsHeader == "" || sigHeader == "" {
		return errors.New("missing signature headers")
	}
	ts, err := strconv.ParseInt(tsHeader, 10, 64)
	if err != nil {
		return errors.New("bad timestamp")
	}
	if skew := now.Sub(time.Unix(ts, 0)); skew > MaxSkew || skew < -MaxSkew {
		return fmt.Errorf("timestamp skew %v is over %v", skew.Round(time.Second), MaxSkew)
	}
	sig, err := base64.StdEncoding.DecodeString(sigHeader)
	if err != nil {
		return errors.New("signature is not standard padded base64")
	}
	if !ed25519.Verify(pub, []byte(SigningString(req.Method, req.URL.Path, ts, body)), sig) {
		return errors.New("bad signature")
	}
	return nil
}
