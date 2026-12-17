#!/usr/bin/env bash
set -euo pipefail

cd /app
python scripts/cluster_event_mentions.py "$@"
