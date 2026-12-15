package identity

import (
	"crypto/ed25519"
	"encoding/base64"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// The signing string must match the format in api/openapi.yaml byte for byte,
// since Roundhouse implements it independently.
func TestSigningStringFormat(t *testing.T) {
	got := SigningString("POST", "/api/nodes/n1/heartbeat", 1700000000, []byte("abc"))
	want := "POST\n/api/nodes/n1/heartbeat\n1700000000\nba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
	if got != want {
		t.Fatalf("signing string\n got %q\nwant %q", got, want)
	}
}

func TestSignVerify(t *testing.T) {
	id, err := Generate()
	if err != nil {
		t.Fatal(err)
	}
	now := time.Unix(1700000000, 0)
	body := []byte(`{"a":1}`)
	req := httptest.NewRequest("POST", "https://rh.example/api/nodes/n1/heartbeat?x=1", nil)
	id.Sign(req, "n1", body, now)

	// The signature is checkable with only the public string sent at enrollment.
	pubBytes, _ := base64.StdEncoding.DecodeString(id.PublicKeyBase64())
	pub := ed25519.PublicKey(pubBytes)
	if err := Verify(pub, req, body, now.Add(59*time.Second)); err != nil {
		t.Fatalf("valid request refused: %v", err)
	}

	other, _ := Generate()
	cases := []struct {
		name string
		pub  ed25519.PublicKey
		body []byte
		now  time.Time
		mut  func()
	}{
		{"changed body", pub, []byte(`{"a":2}`), now, nil},
		{"other key", other.PublicKey(), body, now, nil},
		{"too late", pub, body, now.Add(61 * time.Second), nil},
		{"too early", pub, body, now.Add(-61 * time.Second), nil},
		{"other path", pub, body, now, func() { req.URL.Path = "/api/nodes/n2/heartbeat" }},
		{"other method", pub, body, now, func() { req.Method = "PUT" }},
	}
	for _, c := range cases {
		saved := *req.URL
		method := req.Method
		if c.mut != nil {
			c.mut()
		}
		if err := Verify(c.pub, req, c.body, c.now); err == nil {
			t.Errorf("%s: accepted", c.name)
		}
		*req.URL = saved
		req.Method = method
	}
}

func TestSaveLoad(t *testing.T) {
	id, _ := Generate()
	path := filepath.Join(t.TempDir(), "sub", "node.key")
	if err := id.Save(path); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o600 {
		t.Fatalf("mode %v, want 0600", info.Mode().Perm())
	}
	loaded, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if !loaded.PublicKey().Equal(id.PublicKey()) {
		t.Fatal("loaded key differs")
	}

	if err := os.Chmod(path, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); err == nil || !strings.Contains(err.Error(), "readable") {
		t.Fatalf("world-readable key accepted: %v", err)
	}
}
