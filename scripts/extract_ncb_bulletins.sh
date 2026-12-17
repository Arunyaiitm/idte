#!/usr/bin/env bash
set -euo pipefail

cd /app
python scripts/extract_ncb_bulletins.py "$@"
