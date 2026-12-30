#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$REPO_ROOT"

echo "1/3 Creating Python virtual environment in $REPO_ROOT/.venv ..."
if [[ ! -d "$REPO_ROOT/.venv" ]]; then
  python3 -m venv "$REPO_ROOT/.venv"
fi

echo "2/3 Installing dependencies and swing-trader package ..."
"$REPO_ROOT/.venv/bin/pip" install --quiet --upgrade pip setuptools
"$REPO_ROOT/.venv/bin/pip" install --quiet -r "$REPO_ROOT/requirements.txt"
"$REPO_ROOT/.venv/bin/pip" install --quiet -e "$REPO_ROOT" --no-build-isolation --no-deps

echo "3/3 Linking us-swing-trader Antigravity plugin & sidecar ..."
mkdir -p "$HOME/.gemini/config/plugins"
ln -sfn "$REPO_ROOT/.agents/plugins/us-swing-trader" "$HOME/.gemini/config/plugins/us-swing-trader"

echo "Done! Restart Antigravity to load the us-swing-trader plugin and Daily US Swing Scan sidecar."
