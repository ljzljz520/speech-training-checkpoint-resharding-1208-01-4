#!/usr/bin/env bash
# Start the pronunciation training sandbox web UI + API.
# Usage: scripts/start_sandbox.sh [host] [port]
set -euo pipefail
cd "$(dirname "$0")/.."
HOST="${1:-127.0.0.1}"
PORT="${2:-8000}"
exec python3 -m sandbox serve --host "$HOST" --port "$PORT"
