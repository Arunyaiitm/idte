#!/usr/bin/env bash
set -euo pipefail

cd /app

if ! python -c "import openpyxl" >/dev/null 2>&1; then
  cat >&2 <<'MSG'
Missing Python dependency: openpyxl

Install updated runtime dependencies inside this container:
  cd /app
  pip install -r requirements.txt

Then resume the failed step:
  scripts/inspect_seizure_excel.sh
MSG
  exit 1
fi

python scripts/inspect_seizure_excel.py "$@"
