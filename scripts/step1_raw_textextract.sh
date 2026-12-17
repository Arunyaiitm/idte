#!/usr/bin/env bash
#
# step1_raw_textextract.sh
# -------------------------
# Step 1 of the drug-trafficking pipeline: native text extraction from the
# NCB bulletin PDFs inside the collaboration zip.
#
# Runs inside the Linux Docker container (drug-trafficking-dev), where the repo
# is mounted at /app. It wraps scripts/extract_ncb_bulletins.py (PyMuPDF engine)
# so there is one source of truth for the extraction logic.
#
#   NO OCR. NO translation. Native PDF text only, with the single Hindi
#   repeated-vowel-sign repair documented in extract_ncb_bulletins.py.
#
# Usage (inside the container):
#   cd /app
#   scripts/step1_raw_textextract.sh
#
# Optional overrides (env vars):
#   ZIP_PATH   path to the collaboration zip   (default: /app/tmp/Kalidas-SanjuTiwari-DrugTrafficking-Collaboration.zip)
#   OUT_DIR    output directory                (default: /app/data/processed/ncb_bulletins)
#   ENGINE     pymupdf | pypdf                 (default: pymupdf)
#
# Any extra arguments are passed straight through to extract_ncb_bulletins.py
# (e.g. --low-text-threshold 80).

set -euo pipefail

cd /app

ZIP_PATH="${ZIP_PATH:-/app/tmp/Kalidas-SanjuTiwari-DrugTrafficking-Collaboration.zip}"
OUT_DIR="${OUT_DIR:-/app/data/processed/ncb_bulletins}"
ENGINE="${ENGINE:-pymupdf}"

echo "=== Step 1: raw text extraction ==="
echo "Zip    : ${ZIP_PATH}"
echo "Output : ${OUT_DIR}"
echo "Engine : ${ENGINE}"
echo

mkdir -p "${OUT_DIR}"

python scripts/extract_ncb_bulletins.py \
  --zip-path "${ZIP_PATH}" \
  --output-dir "${OUT_DIR}" \
  --engine "${ENGINE}" \
  "$@"

# Bundle the per-bulletin .txt files into one shareable archive for the
# issue/Drive link (step2_extracted_texts).
if [ -d "${OUT_DIR}/text" ]; then
  ( cd "${OUT_DIR}" && rm -f step2_extracted_texts.zip && zip -q -r step2_extracted_texts.zip text )
fi

echo
echo "=== Outputs generated in ${OUT_DIR} ==="
echo "  bulletins.jsonl             one JSON line per page: pdf_filename, bulletin_date, page_number, text"
echo "  manifest.csv                one row per bulletin: pages, chars, empty/low-text pages, status"
echo "  text/<bulletin>.txt         readable text per bulletin, pages marked '===== Page N ====='"
echo "  step2_extracted_texts.zip   zip of text/ for uploading to Drive / attaching to issue #7"
