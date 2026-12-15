package proxy

import (
	"crypto/ed25519"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/hickoryflow/tender/internal/contract"
)

// Issuer is the iss claim Roundhouse puts in every inference token.
const Issuer = "roundhouse"

// MaxTokenLifetime is the longest exp - iat the contract allows.
const MaxTokenLifetime = 120 * time.Second

// ErrInvalidToken is wrapped by every error VerifyToken returns.
var ErrInvalidToken = errors.New("invalid inference token")

// VerifyToken checks a Roundhouse-signed EdDSA JWT as api/openapi.yaml
// describes: the signature against key, iss, aud equal to nodeID, an exp after
// now, and a lifetime of at most MaxTokenLifetime. It returns the claims.
func VerifyToken(key ed25519.PublicKey, nodeID, token string, now time.Time) (contract.InferenceClaims, error) {
	var claims contract.InferenceClaims
	fail := func(reason string) (contract.InferenceClaims, error) {
		return contract.InferenceClaims{}, fmt.Errorf("%w: %s", ErrInvalidToken, reason)
	}
	if len(key) != ed25519.PublicKeySize {
		return fail("no Roundhouse public key")
	}
	parts := strings.Split(token, ".")
	if len(parts) != 3 {
		return fail("not a JWT")
	}
	var header struct {
		Alg string `json:"alg"`
	}
	if err := decodeSegment(parts[0], &header); err != nil {
		return fail("bad header")
	}
	if header.Alg != "EdDSA" {
		return fail("alg is not EdDSA")
	}
	sig, err := base64.RawURLEncoding.DecodeString(parts[2])
	if err != nil || !ed25519.Verify(key, []byte(parts[0]+"."+parts[1]), sig) {
		return fail("bad signature")
	}
	if err := decodeSegment(parts[1], &claims); err != nil {
		return fail("bad claims")
	}
	switch {
	case claims.Issuer != Issuer:
		return fail("wrong issuer")
	case nodeID == "" || claims.Audience != nodeID:
		return fail("wrong audience")
	case claims.Expires == 0 || !now.Before(time.Unix(claims.Expires, 0)):
		return fail("expired")
	case claims.Expires-claims.IssuedAt > int64(MaxTokenLifetime/time.Second):
		return fail("lifetime too long")
	case claims.Model == "":
		return fail("no model")
	}
	return claims, nil
}

func decodeSegment(seg string, v any) error {
	b, err := base64.RawURLEncoding.DecodeString(seg)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}
