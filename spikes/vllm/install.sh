#!/bin/sh
# Phase 0 spike: unattended, isolated install of a pinned vLLM.
# Usage: install.sh <runtime-dir> [version] [variant]
#   variant: cuda (default, NVIDIA; x86_64 or aarch64 such as DGX Spark) or cpu.
set -eu

DIR=${1:?runtime dir}
VERSION=${2:-0.35.0}
VARIANT=${3:-cuda}
UV_VERSION=0.12.9
PY_VERSION=3.12

[ "$(uname -s)" = Linux ] || { echo "vllm: needs Linux or WSL (got $(uname -s))" >&2; exit 2; }
ARCH=$(uname -m)   # x86_64 or aarch64

if [ "$VARIANT" = cuda ]; then
  # Driver preflight. vLLM ships its own CUDA runtime in the wheel; only the
  # kernel driver and libcuda come from the owner.
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "vllm: no NVIDIA driver found (nvidia-smi missing); install the NVIDIA driver first" >&2; exit 3
  fi
  if ! nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; then
    echo "vllm: nvidia-smi cannot talk to the driver; check the driver install" >&2; exit 3
  fi
fi

mkdir -p "$DIR/bin"
export UV_CACHE_DIR="$DIR/uv-cache" UV_PYTHON_INSTALL_DIR="$DIR/python" UV_NO_CONFIG=1

if [ ! -x "$DIR/bin/uv" ]; then
  curl -fsSL "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$ARCH-unknown-linux-gnu.tar.gz" \
    | tar -xz -C "$DIR/bin" --strip-components 1
fi
"$DIR/bin/uv" python install "$PY_VERSION"
"$DIR/bin/uv" venv --python "$PY_VERSION" --managed-python "$DIR/venv"

if [ "$VARIANT" = cpu ]; then
  # CPU wheel from the GitHub release; torch CPU build from the PyTorch index.
  WHEEL="https://github.com/vllm-project/vllm/releases/download/v$VERSION/vllm-$VERSION+cpu-cp38-abi3-manylinux_2_39_$ARCH.whl"
  "$DIR/bin/uv" pip install --python "$DIR/venv/bin/python" "$WHEEL" \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
else
  # PyPI wheel; it pins the matching CUDA torch build.
  "$DIR/bin/uv" pip install --python "$DIR/venv/bin/python" "vllm==$VERSION" --torch-backend auto
fi

"$DIR/venv/bin/python" -I -c 'import importlib.metadata as m; print(m.version("vllm"), m.version("torch"))' > "$DIR/VERSION"
cat "$DIR/VERSION"
