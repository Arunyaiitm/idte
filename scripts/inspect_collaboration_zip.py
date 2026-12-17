#!/usr/bin/env python3
"""Create a concise observation report for the collaboration zip.

Run inside the Docker container from /app:

    python scripts/inspect_collaboration_zip.py

The default output is /app/observations.txt. The script intentionally writes
summaries and bounded previews instead of expanding the whole archive into the
Codex conversation.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree


DEFAULT_ZIP = Path("/app/tmp/Kalidas-SanjuTiwari-DrugTrafficking-Collaboration.zip")
DEFAULT_OUTPUT = Path("/app/observations.txt")

TEXT_EXTENSIONS = {
    ".bib",
    ".csv",
    ".json",
    ".log",
    ".md",
    ".rst",
    ".tex",
    ".txt",
    ".yaml",
    ".yml",
}

INTEREST_PATTERNS = [
    "abstract",
    "author",
    "bibliography",
    "citation",
    "dataset",
    "experiment",
    "figure",
    "keyword",
    "method",
    "model",
    "result",
    "table",
    "title",
]


def human_size(size: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{size} B"


def safe_decode(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def normalize_preview(text: str, limit: int) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if len(text) > limit:
        return text[:limit].rstrip() + "\n[preview truncated]"
    return text


def zip_timestamp(info: zipfile.ZipInfo) -> str:
    try:
        return datetime(*info.date_time).isoformat(sep=" ", timespec="minutes")
    except ValueError:
        return "unknown"


def iter_file_infos(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    return [info for info in archive.infolist() if not info.is_dir()]


def read_docx_text(data: bytes) -> str:
    texts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as docx:
        xml_names = [
            name
            for name in docx.namelist()
            if name.startswith("word/")
            and name.endswith(".xml")
            and any(part in name for part in ("document", "header", "footer", "footnotes", "endnotes"))
        ]
        for name in xml_names:
            try:
                root = ElementTree.fromstring(docx.read(name))
            except ElementTree.ParseError:
                continue
            for node in root.iter():
                if node.tag.endswith("}t") and node.text:
                    texts.append(node.text)
                elif node.tag.endswith("}tab"):
                    texts.append("\t")
                elif node.tag.endswith("}br") or node.tag.endswith("}p"):
                    texts.append("\n")
    return "".join(texts)


def read_pdf_text(data: bytes, max_pages: int) -> str:
    try:
        from pypdf import PdfReader
    except Exception as exc:  # pragma: no cover - depends on runtime install
        return f"[PDF text skipped: pypdf unavailable: {exc}]"

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages[:max_pages]:
            pages.append(page.extract_text() or "")
        return "\n\n".join(pages)
    except Exception as exc:  # pragma: no cover - depends on input PDF
        return f"[PDF text extraction failed: {exc}]"


def preview_csv(text: str, max_rows: int = 8) -> str:
    sample = io.StringIO(text)
    try:
        reader = csv.reader(sample)
        rows = []
        for index, row in enumerate(reader):
            if index >= max_rows:
                break
            rows.append(" | ".join(cell.strip() for cell in row[:12]))
        return "\n".join(rows)
    except csv.Error:
        return text


def extract_preview(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    text_limit: int,
    pdf_pages: int,
) -> str | None:
    suffix = Path(info.filename).suffix.lower()
    if info.file_size > 25 * 1024 * 1024:
        return "[skipped preview: file is larger than 25 MB]"

    data = archive.read(info)
    if suffix in TEXT_EXTENSIONS:
        text = safe_decode(data[: min(len(data), 2_000_000)])
        if suffix == ".csv":
            text = preview_csv(text)
        elif suffix == ".json":
            try:
                text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
            except json.JSONDecodeError:
                pass
        return normalize_preview(text, text_limit)
    if suffix == ".docx":
        return normalize_preview(read_docx_text(data), text_limit)
    if suffix == ".pdf":
        return normalize_preview(read_pdf_text(data, pdf_pages), text_limit)
    return None


def score_interest(path: str, text: str | None) -> int:
    haystack = path.lower()
    if text:
        haystack += "\n" + text[:5000].lower()
    return sum(1 for pattern in INTEREST_PATTERNS if pattern in haystack)


def top_level(name: str) -> str:
    parts = Path(name).parts
    return parts[0] if parts else name


def write_section(lines: list[str], title: str) -> None:
    lines.append("")
    lines.append(f"## {title}")
    lines.append("")


def build_report(args: argparse.Namespace) -> str:
    zip_path = Path(args.zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip file not found: {zip_path}")

    with zipfile.ZipFile(zip_path) as archive:
        infos = iter_file_infos(archive)
        total_uncompressed = sum(info.file_size for info in infos)
        total_compressed = sum(info.compress_size for info in infos)
        extensions = Counter(Path(info.filename).suffix.lower() or "[no extension]" for info in infos)
        top_levels = Counter(top_level(info.filename) for info in infos)
        sizes = [info.file_size for info in infos]

        lines: list[str] = []
        lines.append("# Collaboration Zip Observations")
        lines.append("")
        lines.append(f"- Zip path: `{zip_path}`")
        lines.append(f"- Files: {len(infos)}")
        lines.append(f"- Uncompressed size: {human_size(total_uncompressed)}")
        lines.append(f"- Compressed size: {human_size(total_compressed)}")
        if sizes:
            lines.append(f"- Median file size: {human_size(int(statistics.median(sizes)))}")
            lines.append(f"- Largest file size: {human_size(max(sizes))}")

        write_section(lines, "Top-Level Groups")
        for name, count in top_levels.most_common(args.max_groups):
            lines.append(f"- `{name}`: {count} file(s)")

        write_section(lines, "File Types")
        for ext, count in extensions.most_common():
            lines.append(f"- `{ext}`: {count}")

        write_section(lines, "Largest Files")
        for info in sorted(infos, key=lambda item: item.file_size, reverse=True)[: args.max_largest]:
            lines.append(f"- `{info.filename}`: {human_size(info.file_size)}; modified {zip_timestamp(info)}")

        write_section(lines, "Manifest")
        for info in sorted(infos, key=lambda item: item.filename.lower())[: args.max_manifest]:
            lines.append(
                f"- `{info.filename}` | {human_size(info.file_size)} | "
                f"compressed {human_size(info.compress_size)} | {zip_timestamp(info)}"
            )
        if len(infos) > args.max_manifest:
            lines.append(f"- [manifest truncated after {args.max_manifest} files]")

        write_section(lines, "Document Previews")
        previews: list[tuple[int, str, str]] = []
        skipped_by_ext: defaultdict[str, int] = defaultdict(int)
        previewable = [
            info
            for info in infos
            if Path(info.filename).suffix.lower() in TEXT_EXTENSIONS | {".docx", ".pdf"}
        ]
        for info in sorted(previewable, key=lambda item: item.file_size)[: args.max_preview_candidates]:
            preview = extract_preview(archive, info, text_limit=args.text_limit, pdf_pages=args.pdf_pages)
            if preview:
                previews.append((score_interest(info.filename, preview), info.filename, preview))
            else:
                skipped_by_ext[Path(info.filename).suffix.lower() or "[no extension]"] += 1

        for _, filename, preview in sorted(previews, reverse=True)[: args.max_previews]:
            lines.append(f"### {filename}")
            lines.append("")
            lines.append("```text")
            lines.append(preview)
            lines.append("```")
            lines.append("")

        if not previews:
            lines.append("No text, PDF, or DOCX previews could be extracted.")

        if skipped_by_ext:
            write_section(lines, "Skipped Preview Types")
            for ext, count in sorted(skipped_by_ext.items()):
                lines.append(f"- `{ext}`: {count}")

        write_section(lines, "Likely Next Questions")
        lines.append("- Which files define the intended venue, title, authors, and submission target?")
        lines.append("- Which documents are source material versus prior drafts?")
        lines.append("- Which figures, tables, datasets, and references should be treated as paper-ready?")
        lines.append("- Are any files confidential, personally identifying, or unsuitable for Git?")

    return "\n".join(lines).rstrip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-path", default=str(DEFAULT_ZIP), help="Path to the collaboration zip")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Path for observations.txt")
    parser.add_argument("--text-limit", type=int, default=3500, help="Maximum characters per preview")
    parser.add_argument("--pdf-pages", type=int, default=5, help="Maximum pages to read from each PDF")
    parser.add_argument("--max-groups", type=int, default=30)
    parser.add_argument("--max-largest", type=int, default=20)
    parser.add_argument("--max-manifest", type=int, default=250)
    parser.add_argument("--max-preview-candidates", type=int, default=80)
    parser.add_argument("--max-previews", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
