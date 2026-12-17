#!/usr/bin/env bash
set -euo pipefail

cd /app
python scripts/extract_events_oneke.py "$@"
