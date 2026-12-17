#!/bin/sh
# Builds and signs Tender release binaries. Plain shell and Go only, so it runs
# the same on a laptop, GitHub or Forgejo.
#
#   RELEASE_KEY=/path/to/release.key sh scripts/release.sh 1.2.0
#
# For each target it writes dist/tender-<version>-<os>-<arch>, its .sha256 and
# its .sig (base64 Ed25519 signature over the binary). Each binary has the
# version and the release key's public half built in, so it only accepts
# updates signed with the same key. Without RELEASE_KEY it uses the dev key,
# whose binaries must never reach a real node.
set -eu

version="${1:?usage: RELEASE_KEY=key sh scripts/release.sh <version>}"
cd "$(dirname "$0")/.."

key="${RELEASE_KEY:-internal/update/testdata/dev-release.key}"
if [ -z "${RELEASE_KEY:-}" ]; then
  echo "RELEASE_KEY is not set: signing with the DEV key. Do not ship these binaries." >&2
fi

mkdir -p dist
tool="dist/.tender-release"
go build -o "$tool" ./cmd/tender-release
pub="$("$tool" pubkey "$key")"

for target in linux/amd64 linux/arm64 darwin/arm64; do
  os="${target%/*}"
  arch="${target#*/}"
  out="dist/tender-$version-$os-$arch"
  CGO_ENABLED=0 GOOS="$os" GOARCH="$arch" go build -trimpath \
    -ldflags "-s -w -X main.version=$version -X main.releaseKey=$pub" \
    -o "$out" ./cmd/tender
  "$tool" sign "$key" "$out" > "$out.sig"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$out" | cut -d' ' -f1 > "$out.sha256"
  else
    shasum -a 256 "$out" | cut -d' ' -f1 > "$out.sha256"
  fi
  echo "$out"
done
rm -f "$tool"
cp scripts/node-install.sh dist/install.sh
echo dist/install.sh
