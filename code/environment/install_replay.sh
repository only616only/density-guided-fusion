#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
exec "${PYTHON_BIN:-python3}" -B "$here/install.py" "$@" --env replay
