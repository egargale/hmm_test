#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$DIR/.venv"
# yfinance is a base dependency; gate the install on the import so a stale
# pre-existing .venv gets topped up rather than rebuilt.
[ -f "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12 >&2
"$VENV/bin/python" -c 'import yfinance' 2>/dev/null \
  || uv pip install --python "$VENV/bin/python" "$DIR" >&2
exec "$VENV/bin/python" "-m" "hmm_futures_analysis.cli" "$@"
