// Command tender-release makes and uses the Ed25519 release key that signs
// Tender binaries. The private key file holds the base64 32-byte seed. Keep
// the real one offline; internal/update/testdata/dev-release.key is a dev key
// for tests and local builds only.
//
//	tender-release keygen <key-file>         write a new private key, print the public key
//	tender-release pubkey <key-file>         print the base64 public key
//	tender-release sign <key-file> <file>    print the base64 signature of file
package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"strings"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "tender-release:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) < 2 {
		return errors.New("usage: tender-release keygen|pubkey <key-file> | sign <key-file> <file>")
	}
	switch args[0] {
	case "keygen":
		_, key, err := ed25519.GenerateKey(rand.Reader)
		if err != nil {
			return err
		}
		f, err := os.OpenFile(args[1], os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintln(f, base64.StdEncoding.EncodeToString(key.Seed())); err != nil {
			f.Close()
			return err
		}
		if err := f.Close(); err != nil {
			return err
		}
		fmt.Println(base64.StdEncoding.EncodeToString(key.Public().(ed25519.PublicKey)))
	case "pubkey":
		key, err := load(args[1])
		if err != nil {
			return err
		}
		fmt.Println(base64.StdEncoding.EncodeToString(key.Public().(ed25519.PublicKey)))
	case "sign":
		if len(args) != 3 {
			return errors.New("usage: tender-release sign <key-file> <file>")
		}
		key, err := load(args[1])
		if err != nil {
			return err
		}
		data, err := os.ReadFile(args[2])
		if err != nil {
			return err
		}
		fmt.Println(base64.StdEncoding.EncodeToString(ed25519.Sign(key, data)))
	default:
		return fmt.Errorf("unknown command %q", args[0])
	}
	return nil
}

func load(path string) (ed25519.PrivateKey, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	seed, err := base64.StdEncoding.DecodeString(strings.TrimSpace(string(b)))
	if err != nil || len(seed) != ed25519.SeedSize {
		return nil, fmt.Errorf("%s is not a base64 Ed25519 seed", path)
	}
	return ed25519.NewKeyFromSeed(seed), nil
}
