#!/usr/bin/env python3
"""Extract native text from NCB bulletin PDFs in the collaboration zip.

This script does not perform OCR and does not translate extracted text. It
flags low/empty native text extraction in the manifest.

The default engine is PyMuPDF. pypdf garbles Hindi from these bulletins: it
emits conjuncts as stray Latin glyphs (`Ťाम` for `ग्राम`) and puts the i-matra
before its consonant (`िलए` for `लिए`). PyMuPDF reads them correctly but
repeats some vowel signs (`ग्रााम`). Use --engine pypdf to reproduce the
original extraction.

The native extracted text is kept unchanged: `text` in bulletins.jsonl and the
files under text/ are exactly what the PDF engine returned. Normalisation is
written separately, to `text_normalized`, and named in `normalization`:

  collapse_repeated_devanagari_signs (PyMuPDF only)
      a Devanagari vowel sign or modifier repeated back to back ("ाा") is
      collapsed to one; a repeated identical sign is never valid Hindi.

`normalization_changes` counts the runs collapsed on that page. This is the
only transformation; with --engine pypdf, `text_normalized` equals `text`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from pypdf import PdfReader


DEFAULT_ZIP = Path("/app/tmp/Kalidas-SanjuTiwari-DrugTrafficking-Collaboration.zip")
DEFAULT_OUTPUT_DIR = Path("/app/data/processed/ncb_bulletins")
DATE_RE = re.compile(r"NCB_News_Bulletin_(\d{4}-\d{2}-\d{2})_id\d+\.pdf$", re.IGNORECASE)
# A Devanagari vowel sign or modifier repeated back to back, e.g. "ाा".
NORMALIZATION = "collapse_repeated_devanagari_signs"
REPEATED_SIGN_RE = re.compile(r"([\u0900-\u0903\u093A-\u094F\u0962\u0963])\1+")


def page_texts(data: bytes, engine: str) -> list:
    """One callable per page returning that page's text, so a single bad
    page fails on its own rather than taking the whole PDF with it."""
    if engine == "pypdf":
        return [page.extract_text for page in PdfReader(io.BytesIO(data)).pages]
    doc = pymupdf.open(stream=data, filetype="pdf")
    return [page.get_text for page in doc]


def normalize(text: str, engine: str) -> tuple[str, list[str], int]:
    """Return (normalised text, transformations applied, number of changes).
    The input is not modified."""
    if engine != "pymupdf":
        return text, [], 0
    normalized, changes = re.subn(REPEATED_SIGN_RE, r"\1", text)
    return normalized, [NORMALIZATION], changes


@dataclass
class PdfResult:
    pdf_filename: str
    bulletin_date: str
    pages: int
    extracted_characters: int
    empty_pages: int
    low_text_pages: int
    extraction_status: str


def infer_bulletin_date(filename: str) -> str:
    match = DATE_RE.search(Path(filename).name)
    return match.group(1) if match else ""


def safe_text_filename(pdf_filename: str) -> str:
    stem = Path(pdf_filename).stem
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem) + ".txt"


def find_ncb_pdfs(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    infos = []
    for info in archive.infolist():
        normalized = info.filename.replace("\\", "/")
        if info.is_dir():
            continue
        if "/data_ncb_bulletins/" not in f"/{normalized}":
            continue
        if normalized.lower().endswith(".pdf"):
            infos.append(info)
    return sorted(infos, key=lambda item: item.filename.lower())


def extract_pdf(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    text_dir: Path,
    jsonl_handle,
    low_text_threshold: int,
    engine: str,
) -> PdfResult:
    """Extract the text of one bulletin PDF page by page.

    Writes one JSON line per page (native text plus the normalised copy) and a readable
    text/<bulletin>.txt, and returns the per-PDF counts and status for the manifest. A PDF
    that cannot be read is recorded as pdf_read_failed instead of stopping the run.
    """
    pdf_filename = info.filename
    bulletin_date = infer_bulletin_date(pdf_filename)
    output_path = text_dir / safe_text_filename(pdf_filename)

    try:
        data = archive.read(info)
        pages = page_texts(data, engine)
    except Exception as exc:
        output_path.write_text(f"[PDF read failed: {exc}]\n", encoding="utf-8")
        return PdfResult(pdf_filename, bulletin_date, 0, 0, 0, 0, f"pdf_read_failed:{type(exc).__name__}")

    page_blocks: list[str] = []
    extracted_characters = 0
    empty_pages = 0
    low_text_pages = 0
    page_errors = 0

    for index, read_page in enumerate(pages, start=1):
        try:
            text = read_page() or ""
        except Exception as exc:
            text = f"[page extraction failed: {type(exc).__name__}: {exc}]"
            page_errors += 1

        stripped_length = len(text.strip())
        if stripped_length == 0:
            empty_pages += 1
        if stripped_length < low_text_threshold:
            low_text_pages += 1

        text_normalized, normalization, normalization_changes = normalize(text, engine)
        extracted_characters += len(text)
        page_blocks.append(f"===== Page {index} =====\n{text.rstrip()}\n")
        jsonl_handle.write(
            json.dumps(
                {
                    "pdf_filename": pdf_filename,
                    "bulletin_date": bulletin_date,
                    "page_number": index,
                    "text": text,
                    "text_normalized": text_normalized,
                    "normalization": normalization,
                    "normalization_changes": normalization_changes,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    output_path.write_text("\n".join(page_blocks), encoding="utf-8")

    status_parts = ["ok"]
    if page_errors:
        status_parts.append(f"page_errors:{page_errors}")
    if empty_pages:
        status_parts.append(f"empty_pages:{empty_pages}")
    if low_text_pages:
        status_parts.append(f"low_text_pages:{low_text_pages}")

    return PdfResult(
        pdf_filename=pdf_filename,
        bulletin_date=bulletin_date,
        pages=len(pages),
        extracted_characters=extracted_characters,
        empty_pages=empty_pages,
        low_text_pages=low_text_pages,
        extraction_status=";".join(status_parts),
    )


def write_manifest(manifest_path: Path, results: list[PdfResult]) -> None:
    """Write manifest.csv: one row per bulletin with pages, characters and quality flags."""
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "pdf_filename",
                "bulletin_date",
                "pages",
                "extracted_characters",
                "empty_pages",
                "low_text_pages",
                "extraction_status",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(result.__dict__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", default=str(DEFAULT_ZIP))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--low-text-threshold", type=int, default=50)
    parser.add_argument("--engine", choices=["pymupdf", "pypdf"], default="pymupdf")
    return parser.parse_args()


def main() -> None:
    """Extract all NCB bulletin PDFs from the collaboration zip (Stage 1)."""
    args = parse_args()
    zip_path = Path(args.zip_path)
    output_dir = Path(args.output_dir)
    text_dir = output_dir / "text"
    manifest_path = output_dir / "manifest.csv"
    jsonl_path = output_dir / "bulletins.jsonl"

    if not zip_path.exists():
        raise FileNotFoundError(f"Collaboration zip not found: {zip_path}")

    text_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[PdfResult] = []
    with zipfile.ZipFile(zip_path) as archive, jsonl_path.open("w", encoding="utf-8") as jsonl_handle:
        pdf_infos = find_ncb_pdfs(archive)
        if not pdf_infos:
            raise FileNotFoundError("No PDF files found under data_ncb_bulletins/ in the collaboration zip")
        for info in pdf_infos:
            results.append(
                extract_pdf(
                    archive,
                    info,
                    text_dir=text_dir,
                    jsonl_handle=jsonl_handle,
                    low_text_threshold=args.low_text_threshold,
                    engine=args.engine,
                )
            )

    write_manifest(manifest_path, results)

    pdfs_processed = len(results)
    pages_processed = sum(result.pages for result in results)
    extraction_failures = sum(1 for result in results if result.extraction_status.startswith("pdf_read_failed"))
    low_or_empty_pdfs = sum(1 for result in results if result.empty_pages or result.low_text_pages)

    print(f"Engine: {args.engine}")
    print(f"PDFs processed: {pdfs_processed}")
    print(f"Pages processed: {pages_processed}")
    print(f"Extraction failures: {extraction_failures}")
    print(f"PDFs with low/empty text: {low_or_empty_pdfs}")
    print(f"Text output: {text_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"JSONL: {jsonl_path}")


if __name__ == "__main__":
    main()
