#!/usr/bin/env bash
set -euo pipefail

cd /app
python scripts/segment_bulletin_articles.py "$@"
