#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi
AGENT="${1:-uniform}"

cd "$ROOT_DIR"
if [[ $# -gt 0 ]]; then
  shift
fi
exec "$PYTHON_BIN" -m reasonbudget_gym.cli episode --agent "$AGENT" --pause "$@"
