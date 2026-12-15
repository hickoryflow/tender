#!/bin/sh
# Phase 0 spike: unattended, isolated install of a pinned mlx-lm.
# Usage: install.sh <runtime-dir> [mlx-lm-version]
# Everything lands under <runtime-dir>; nothing touches the system Python.
set -eu

DIR=${1:?runtime dir}
VERSION=${2:-0.32.2}
UV_VERSION=0.12.9
PY_VERSION=3.12

# Preflight: MLX only runs natively on Apple silicon.
[ "$(uname -s)" = Darwin ] || { echo "mlx: needs macOS on Apple silicon (got $(uname -s))" >&2; exit 2; }
[ "$(uname -m)" = arm64 ] || { echo "mlx: needs Apple silicon (got $(uname -m))" >&2; exit 2; }
if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" = 1 ]; then
  echo "mlx: running under Rosetta; run Tender as a native arm64 binary" >&2; exit 2
fi

mkdir -p "$DIR/bin"
export UV_CACHE_DIR="$DIR/uv-cache" UV_PYTHON_INSTALL_DIR="$DIR/python" UV_NO_CONFIG=1

# 1. A pinned uv binary, unpacked into the runtime dir.
if [ ! -x "$DIR/bin/uv" ]; then
  curl -fsSL "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-aarch64-apple-darwin.tar.gz" \
    | tar -xz -C "$DIR/bin" --strip-components 1
fi

# 2. A managed Python (python-build-standalone) and a venv, both inside the dir.
"$DIR/bin/uv" python install "$PY_VERSION"
"$DIR/bin/uv" venv --python "$PY_VERSION" --managed-python "$DIR/venv"

# 3. The pinned runtime. --no-index --find-links <wheelhouse> makes this offline.
"$DIR/bin/uv" pip install --python "$DIR/venv/bin/python" "mlx-lm==$VERSION"

# 4. Record what was installed, for Detect.
"$DIR/venv/bin/python" -I -c 'import importlib.metadata as m; print(m.version("mlx-lm"), m.version("mlx"))' > "$DIR/VERSION"
cat "$DIR/VERSION"
