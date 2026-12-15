package mockroundhouse

import (
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

func loadContract(t *testing.T) *Contract {
	t.Helper()
	c, err := LoadContract("../../api/openapi.yaml")
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// The validator must catch drift, or a passing heartbeat test proves nothing.
func TestContractCatchesDrift(t *testing.T) {
	c := loadContract(t)
	valid := `{"tender_version":"0.1.0","hardware":{"os":"linux","accelerator":"nvidia","memory_total_mb":1,"memory_free_mb":1},` +
		`"runtimes":[],"models_on_disk":[],"models_loaded":[],"queue_depth":0,"placement_version":3}`
	if err := c.Validate(SchemaHeartbeat, []byte(valid)); err != nil {
		t.Fatalf("valid heartbeat refused: %v", err)
	}
	bad := map[string]string{
		"unknown field":    strings.Replace(valid, `"queue_depth":0`, `"queue_depth":0,"gpu":"x"`, 1),
		"missing required": strings.Replace(valid, `"queue_depth":0,`, ``, 1),
		"bad enum":         strings.Replace(valid, `"nvidia"`, `"amd"`, 1),
		"null array":       strings.Replace(valid, `"runtimes":[]`, `"runtimes":null`, 1),
		"negative":         strings.Replace(valid, `"queue_depth":0`, `"queue_depth":-1`, 1),
		"float for int":    strings.Replace(valid, `"placement_version":3`, `"placement_version":3.5`, 1),
	}
	for name, body := range bad {
		if err := c.Validate(SchemaHeartbeat, []byte(body)); err == nil {
			t.Errorf("%s: accepted %s", name, body)
		}
	}

	events := map[string]bool{
		`{"events":[{"type":"loaded","at":"2026-12-15T10:00:00Z"}]}`: true,
		`{"events":[]}`: false,
		`{"events":[{"type":"loaded","at":"yesterday"}]}`:              false,
		`{"events":[{"type":"exploded","at":"2026-12-15T10:00:00Z"}]}`: false,
	}
	for body, ok := range events {
		if err := c.Validate(SchemaEventBatch, []byte(body)); (err == nil) != ok {
			t.Errorf("events %s: valid=%v, err=%v", body, ok, err)
		}
	}
	if err := c.Validate(SchemaPlacement, []byte(`{"version":1,"models":[{"model":"m","runtime":"vllm","runtime_version":"1","source":"not a uri","sha256":"x","context":1,"memory_mb":1}]}`)); err == nil {
		t.Error("placement with a relative source accepted")
	}
}

func TestMintInferenceToken(t *testing.T) {
	now := time.Unix(1700000000, 0)
	s, err := New(Options{Now: func() time.Time { return now }})
	if err != nil {
		t.Fatal(err)
	}
	s.nodes["node_1"] = &node{}

	tok, err := s.MintInferenceToken("node_1", "qwen3", true, 90*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	parts := strings.Split(tok, ".")
	if len(parts) != 3 {
		t.Fatalf("not a JWS compact token: %q", tok)
	}
	enc := base64.RawURLEncoding
	header, _ := enc.DecodeString(parts[0])
	if string(header) != `{"alg":"EdDSA","typ":"JWT"}` {
		t.Fatalf("header %s", header)
	}
	sig, _ := enc.DecodeString(parts[2])
	if !ed25519.Verify(s.PublicKey(), []byte(parts[0]+"."+parts[1]), sig) {
		t.Fatal("signature does not verify with the enrollment key")
	}
	payload, _ := enc.DecodeString(parts[1])
	var claims contract.InferenceClaims
	if err := json.Unmarshal(payload, &claims); err != nil {
		t.Fatal(err)
	}
	if claims.Issuer != "roundhouse" || claims.Audience != "node_1" || claims.Model != "qwen3" || !claims.NoStore ||
		claims.IssuedAt != now.Unix() || claims.Expires != now.Unix()+90 || claims.ID == "" {
		t.Fatalf("claims %+v", claims)
	}

	if _, err := s.MintInferenceToken("node_1", "qwen3", false, 121*time.Second); err == nil {
		t.Error("ttl over 120 seconds accepted")
	}
	if _, err := s.MintInferenceToken("node_2", "qwen3", false, time.Minute); err != ErrUnknownNode {
		t.Errorf("unknown node: %v", err)
	}
}
