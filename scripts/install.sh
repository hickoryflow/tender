#!/bin/sh
# Builds tender from this checkout and installs it as /usr/local/bin/tender.
# Run it as yourself, not with sudo; it asks for your password to install.
# This is how to try Tender before there are signed release binaries.
set -eu
cd "$(dirname "$0")/.."

if ! command -v go >/dev/null 2>&1; then
  echo "Go is not installed. See docs/user/getting-started.md." >&2
  exit 1
fi
CGO_ENABLED=0 go build -trimpath -o dist/tender ./cmd/tender
sudo install -d /usr/local/bin
sudo install -m 0755 dist/tender /usr/local/bin/tender
echo "Installed /usr/local/bin/tender"
