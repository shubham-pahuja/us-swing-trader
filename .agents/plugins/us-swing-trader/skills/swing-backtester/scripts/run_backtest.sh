#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="${SWING_TRADER_HOME:-$(cd "$SCRIPT_DIR/../../../../../.." && pwd)}"
cd "$REPO_ROOT"

if [[ ! -x "$REPO_ROOT/.venv/bin/swing-backtest" ]]; then
  python3 -m venv "$REPO_ROOT/.venv"
  "$REPO_ROOT/.venv/bin/pip" install --quiet setuptools -r "$REPO_ROOT/requirements.txt"
  "$REPO_ROOT/.venv/bin/pip" install --quiet -e "$REPO_ROOT" --no-build-isolation --no-deps
fi

exec "$REPO_ROOT/.venv/bin/swing-backtest" "$@"
