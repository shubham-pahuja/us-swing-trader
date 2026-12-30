#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="${SWING_TRADER_HOME:-$(cd "$SCRIPT_DIR/../../../../../.." && pwd)}"
cd "$REPO_ROOT"

if [[ ! -x "$REPO_ROOT/.venv/bin/swing-scan" ]]; then
  python3 -m venv "$REPO_ROOT/.venv"
  "$REPO_ROOT/.venv/bin/pip" install --quiet setuptools -r "$REPO_ROOT/requirements.txt"
  "$REPO_ROOT/.venv/bin/pip" install --quiet -e "$REPO_ROOT" --no-build-isolation --no-deps
fi

REFRESH_FLAG=""
if [[ "${1:-}" == "--refresh" ]]; then
  "$REPO_ROOT/.venv/bin/python" -m swing_trader.indmoney --market us --export-csv reports/indmoney_us_holdings.csv
  REFRESH_FLAG="--refresh-indmoney"
  shift
fi

"$REPO_ROOT/.venv/bin/swing-scan" ${REFRESH_FLAG:+"$REFRESH_FLAG"} "$@"
"$REPO_ROOT/.venv/bin/swing-risk"
