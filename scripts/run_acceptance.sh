#!/usr/bin/env bash
# Run the full pause/save/resume/swap acceptance protocol.
# Usage: scripts/run_acceptance.sh [--dual-core]
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 verify.py "$@"
