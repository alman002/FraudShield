#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
uv sync --locked
.venv/bin/python -m fraudshield.train
.venv/bin/python -m uvicorn fraudshield.api:app --host 127.0.0.1 --port 8000 &
api=$!
.venv/bin/python -m streamlit run dashboard.py --server.address=127.0.0.1 --server.headless=true --server.port=8501 &
ui=$!
trap 'kill "$api" "$ui" 2>/dev/null || true; wait' EXIT
trap 'exit 0' INT TERM
while kill -0 "$api" 2>/dev/null && kill -0 "$ui" 2>/dev/null; do sleep 1; done
exit 1
