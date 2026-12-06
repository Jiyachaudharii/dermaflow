#!/usr/bin/env bash
# Kept for convenience on macOS/Linux; the setup itself is scripts/setup_db.py (works everywhere).
set -euo pipefail
cd "$(dirname "$0")/.."
docker compose up -d oracle
exec "${PYTHON:-python3}" scripts/setup_db.py "$@"
