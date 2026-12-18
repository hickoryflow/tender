#!/bin/sh
# Installs Tender from a Roundhouse server and joins this machine to it.
# Roundhouse serves this file at <roundhouse>/tender/install.sh, and the
# console's "Add a machine" line runs it:
#
#   curl -fsSL <roundhouse>/tender/install.sh | sudo sh -s -- <roundhouse> <join-code>
#
# Extra arguments, such as --proxy-url URL, go on to `tender join`. The join
# code reaches `tender join` in TENDER_JOIN_CODE, so it is not in the process
# list while join runs its checks.
set -eu

if [ "$#" -lt 2 ]; then
  echo "usage: install.sh <roundhouse-url> <join-code> [tender join options]" >&2
  exit 2
fi
rh="${1%/}"
code="$2"
shift 2
if [ "$(id -u)" -ne 0 ]; then
  echo "Run this with sudo." >&2
  exit 1
fi

os="$(uname -s)"
arch="$(uname -m)"
case "$os/$arch" in
  Linux/x86_64) target=linux-amd64 ;;
  Linux/aarch64 | Linux/arm64) target=linux-arm64 ;;
  Darwin/arm64) target=darwin-arm64 ;;
  *) echo "Tender does not run on $os $arch. It needs Linux, WSL 2 or an Apple silicon Mac." >&2; exit 1 ;;
esac

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "Downloading Tender for $target from $rh..."
curl -fsSL -o "$tmp/tender" "$rh/tender/tender-$target"
curl -fsSL -o "$tmp/tender.sha256" "$rh/tender/tender-$target.sha256"

want="$(cut -d' ' -f1 "$tmp/tender.sha256")"
if command -v sha256sum >/dev/null 2>&1; then
  got="$(sha256sum "$tmp/tender" | cut -d' ' -f1)"
else
  got="$(shasum -a 256 "$tmp/tender" | cut -d' ' -f1)"
fi
if [ "$got" != "$want" ]; then
  echo "The download is damaged (checksum mismatch). Try again." >&2
  exit 1
fi

# Ask the new binary whether join would refuse, such as for another
# Roundhouse or during an update's probation, before it replaces Tender.
# It is staged beside the old one, as /tmp may not allow running programs.
install -d /usr/local/bin
new=/usr/local/bin/.tender.new
trap 'rm -rf "$tmp" "$new"' EXIT
install -m 0755 "$tmp/tender" "$new"
"$new" join --check "$@" "$rh"
mv -f "$new" /usr/local/bin/tender
echo "Installed /usr/local/bin/tender"
rm -rf "$tmp"
TENDER_JOIN_CODE="$code" exec /usr/local/bin/tender join "$@" "$rh"
