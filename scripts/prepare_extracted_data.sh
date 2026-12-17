#!/usr/bin/env bash
set -euo pipefail

cd /app

scripts/extract_ncb_bulletins.sh
scripts/inspect_seizure_excel.sh

echo "Prepared extracted data under /app/data/processed"
