#!/usr/bin/env bash
set -euo pipefail
# Install this local checkout, or a separately published wheel with its SHA-256.
WHEEL_URL="${ARITHEIA_WHEEL_URL:-${COMPUTEPROOF_WHEEL_URL:-}}"
WHEEL_SHA256="${ARITHEIA_WHEEL_SHA256:-${COMPUTEPROOF_WHEEL_SHA256:-}}"
INSTALL_ROOT="${ARITHEIA_INSTALL_ROOT:-$HOME/.local/share/aritheia}"
RUN_ROOT="${ARITHEIA_RUN_ROOT:-$HOME/aritheia-runs}"
PYTHON_BIN="${ARITHEIA_PYTHON:-${COMPUTEPROOF_PYTHON:-python3}}"
SOURCE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --help ]]; then
  echo 'Aritheia Linux installer: bash install-linux.sh [--install-only]'
  echo 'Uses this checkout and the active Python environment: an installed PyTorch is used and never replaced; pip installs one where it is missing. It never installs drivers.'
  echo 'Set ARITHEIA_PYTHON to select Python. For a published wheel set ARITHEIA_WHEEL_URL and ARITHEIA_WHEEL_SHA256.'
  exit 0
fi
if [[ "$#" -gt 1 || ( "$#" -eq 1 && "$1" != --install-only ) ]]; then
  echo 'Unknown argument. Use --help.' >&2; exit 2
fi
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'This installer supports Linux x86_64.' >&2; exit 2; }
command -v "$PYTHON_BIN" >/dev/null || { echo 'Python 3.10+ is required.' >&2; exit 2; }
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ is required"'
if [[ -n "$WHEEL_URL" || -n "$WHEEL_SHA256" ]]; then
  [[ "$WHEEL_URL" == https://* && "$WHEEL_SHA256" =~ ^[0-9a-fA-F]{64}$ ]] || { echo 'Both an HTTPS wheel URL and SHA-256 are required.' >&2; exit 2; }
elif [[ ! -f "$SOURCE_ROOT/pyproject.toml" || ! -f "$SOURCE_ROOT/src/agrel_public/exact.py" ]]; then
  echo 'Run this script from the complete source checkout, or provide a published wheel URL and SHA-256.' >&2; exit 2
fi
mkdir -p "$INSTALL_ROOT" "$RUN_ROOT"
"$PYTHON_BIN" -m venv --system-site-packages "$INSTALL_ROOT/client-venv"
PY="$INSTALL_ROOT/client-venv/bin/python"
# A nested venv does not inherit its parent's site-packages. Reuse the selected
# environment explicitly; new client dependencies are installed in this venv.
"$PYTHON_BIN" "$SOURCE_ROOT/scripts/reuse_environment.py" "$PY"
TMP_DIR="$(mktemp -d "$INSTALL_ROOT/download.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT
if [[ -n "$WHEEL_URL" ]]; then
  WHEEL_NAME="$(basename "${WHEEL_URL%%[?#]*}")"  # pip needs the published file name (it carries the version)
  [[ "$WHEEL_NAME" == aritheia-*.whl ]] || { echo 'The wheel URL must end in the published aritheia-*.whl file name.' >&2; exit 2; }
  CLIENT_WHEEL="$TMP_DIR/$WHEEL_NAME"
  curl --proto '=https' --proto-redir '=https' --tlsv1.2 --fail --location --silent --show-error "$WHEEL_URL" -o "$CLIENT_WHEEL"
  "$PY" - "$CLIENT_WHEEL" "$WHEEL_SHA256" <<'PY'
import hashlib,sys
from pathlib import Path
if hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2].lower():
    raise SystemExit('Wheel SHA-256 mismatch; refusing installation')
PY
  TARGET="${CLIENT_WHEEL}"
else
  TARGET="${SOURCE_ROOT}"
fi
"$PY" -m pip install --disable-pip-version-check "$TARGET"
"$PY" -m aritheia doctor
if [[ "${1:-}" == --install-only ]]; then
  echo "Installed. Run: '$PY' -m aritheia guided"
  exit 0
fi
OUT="$RUN_ROOT/run-$(date -u +%Y%m%dT%H%M%SZ)"
"$PY" -m aritheia guided --all-devices --out "$OUT"
