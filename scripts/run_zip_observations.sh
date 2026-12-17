#!/usr/bin/env bash
set -euo pipefail

ZIP_PATH="${1:-/app/tmp/Kalidas-SanjuTiwari-DrugTrafficking-Collaboration.zip}"
OUTPUT_PATH="${2:-/app/observations.txt}"

if [[ ! -f "$ZIP_PATH" ]]; then
  cat >&2 <<MSG
Zip file not found:
  $ZIP_PATH

Usage:
  cd /app
  scripts/run_zip_observations.sh [zip_path] [output_path]
MSG
  exit 2
fi

python /app/scripts/inspect_collaboration_zip.py \
  --zip-path "$ZIP_PATH" \
  --output "$OUTPUT_PATH"

echo "Observation report written to: $OUTPUT_PATH"
