#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${POINTCLOUD_COMPLETION_ROOT:-$PWD}"
MODE="--dry-run"

usage() {
  cat <<'USAGE'
Usage: install_cuda116_toolchain.sh [--root PATH] [--dry-run|--execute]

Preview or create the isolated CUDA 11.6 compiler prefix required by the
ComPC/PoinTr PyTorch 1.12.1+cu116 environments. It never changes system CUDA.

  --root PATH   project root; the target is ROOT/toolchains/cuda-11.6
  --dry-run     print the conda command (default)
  --execute     create or update only the pinned toolchain components
USAGE
}

while (($#)); do
  case "$1" in
    --root) ROOT="$2"; shift 2 ;;
    --execute) MODE="--execute"; shift ;;
    --dry-run) MODE="--dry-run"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$ROOT" && pwd)"
PREFIX="$ROOT/toolchains/cuda-11.6"
CHANNEL="https://conda.anaconda.org/nvidia/label/cuda-11.6.2"
PACKAGES=(
  cuda-nvcc=11.6.124 cuda-cudart-dev=11.6.55 cuda-driver-dev=11.6.55
  cuda-nvrtc-dev=11.6.124 cuda-cccl=11.6.55 cuda-nvtx=11.6.124
  libcublas-dev=11.9.2.110 libcusparse-dev=11.7.2.124 libcusolver-dev=11.3.4.124
)

if [[ -L "$PREFIX" ]]; then
  echo "Refusing symlink toolchain prefix: $PREFIX" >&2
  exit 1
fi
if [[ -e "$PREFIX" && ! -f "$PREFIX/conda-meta/history" ]]; then
  echo "Refusing to modify a non-Conda directory: $PREFIX" >&2
  exit 1
fi

if [[ -f "$PREFIX/conda-meta/history" ]]; then
  ACTION=(conda install -y --prefix "$PREFIX")
else
  ACTION=(conda create -y --prefix "$PREFIX")
fi
CMD=("${ACTION[@]}" --override-channels -c "$CHANNEL" "${PACKAGES[@]}")
printf 'Target prefix %s\n' "$PREFIX"
printf 'Pinned packages %s\n' "${PACKAGES[*]}"
printf 'Command'
printf ' %q' "${CMD[@]}"
printf '\n'
if [[ "$MODE" == "--dry-run" ]]; then
  echo "CUDA116_TOOLCHAIN_PLAN_READY"
  exit 0
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "Missing conda. Install Miniforge/Conda before this optional toolchain step." >&2
  exit 1
fi

"${CMD[@]}"
"$PREFIX/bin/nvcc" --version
python3 - "$PREFIX" <<'PY'
from pathlib import Path
import re, subprocess, sys
root = Path(sys.argv[1])
version = subprocess.check_output([str(root / 'bin/nvcc'), '--version'], text=True)
if not re.search(r'release 11\.6\b', version):
    raise SystemExit('CUDA 11.6 toolkit check failed')
for name in ('cuda_runtime.h', 'cublas_v2.h', 'cusparse.h', 'cusolverDn.h', 'nvrtc.h'):
    if not (root / 'include' / name).is_file():
        raise SystemExit(f'Missing CUDA development header {name}')
if not any((root / lib / 'libcudart.so').is_file() for lib in ('lib', 'lib64')):
    raise SystemExit('Missing libcudart.so')
print('CUDA_116_TOOLCHAIN_READY')
PY
