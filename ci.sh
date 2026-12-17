#!/bin/sh
# CI for Tender. Kept to plain shell so it runs the same on GitHub, Forgejo or a laptop.
# Every run: formatting and vet. With "main": also a short test run.
set -eu

unformatted="$(gofmt -l .)"
if [ -n "$unformatted" ]; then
  echo "gofmt needed:"; echo "$unformatted"; exit 1
fi
go vet ./...

if [ "${1:-}" = main ]; then
  go test -short ./...
fi
