#!/usr/bin/env python3
"""Segment page-level bulletin text into article-level records.

Prerequisite for event extraction: OneKE needs one record per article, but
extract_ncb_bulletins.py produces one record per page. Articles run across
several pages, and the opening pages hold an index table rather than prose.

Segmentation only. No entity extraction, OCR or de-duplication. Reads
bulletins.jsonl; never reopens or modifies the PDFs or the page records.

Input text: each page's `text_normalized` (see extract_ncb_bulletins.py), or
`text` for page files written before that field existed. Lines are then
Unicode NFKC-normalised and whitespace-collapsed before segmenting; the native
page text stays available in bulletins.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

_IN_CONTAINER = Path("/app").is_dir()
_ROOT = Path("/app") if _IN_CONTAINER else Path(__file__).resolve().parent.parent
DEFAULT_DIR = _ROOT / "data" / "processed" / "ncb_bulletins"

# A bare URL line: no spaces, a dot, optional scheme. Prose lines contain spaces.
URL_RE = re.compile(r"^(?:https?://)?(?:www\.)?[a-z0-9][a-z0-9.-]*\.[a-z]{2,}(?:/[^\s]*)?$", re.I)
# A wrapped URL continues on a line made only of URL-safe characters.
URLSAFE_RE = re.compile(r"^[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+$")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "")).strip()


def page_lines(text: str) -> list[str]:
    return [norm(l) for l in (text or "").split("\n") if norm(l)]


def find_url_line(lines: list[str], scan: int = 4) -> int | None:
    """Index of the bare-URL line near the top of a page, if any."""
    for i in range(1, min(scan + 1, len(lines))):
        if URL_RE.match(lines[i]) and len(lines[i]) > 8:
            return i
    return None


def is_url_trailer(line: str, url: str) -> bool:
    """A line printed under the URL that is not part of it: the site's own
    domain (`www.punjabkesari.in`, `hindustantimes.com`), an author link
    (`/author/vishalsingh/`) or a contact email."""
    low = line.lower()
    host = url.split("/")[0].lower()
    return (low.startswith(("www.", "http://", "https://", "/author/")) or "@" in low
            or ("/" not in low and host.endswith(low)))


def join_wrapped_url(lines: list[str], start: int) -> tuple[str, int]:
    """Rejoin a URL split across lines. Returns (url, index after it)."""
    url = lines[start]
    i = start + 1
    while i < len(lines) and URLSAFE_RE.match(lines[i]) and len(lines[i]) > 3 \
            and not is_url_trailer(lines[i], url) \
            and ("/" in lines[i] or "." in lines[i] or url.endswith(("-", "/", "_", "="))):
        url += lines[i]
        i += 1
    return url, i


def page_text(page: dict) -> str:
    """The normalised page text if the extractor wrote one, else the native text."""
    return page["text_normalized"] if "text_normalized" in page else page.get("text", "")


def segment(pages: list[dict]) -> list[dict]:
    """Group a bulletin's pages into articles."""
    articles: list[dict] = []
    for page in pages:
        lines = page_lines(page_text(page))
        if not lines:
            continue
        idx = find_url_line(lines)
        if idx is not None:
            url, body_start = join_wrapped_url(lines, idx)
            articles.append({
                "headline": norm(" ".join(lines[:idx])),
                "source_url": url,
                "start_page": page["page_number"],
                "end_page": page["page_number"],
                "body": lines[body_start:],
                "pages": [page["page_number"]],
            })
        elif articles:
            articles[-1]["body"].extend(lines)
            articles[-1]["end_page"] = page["page_number"]
            articles[-1]["pages"].append(page["page_number"])
    return articles


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=Path(os.environ.get("PAGES_JSONL", DEFAULT_DIR / "bulletins.jsonl")))
    p.add_argument("--output-dir", type=Path, default=Path(os.environ.get("OUTPUT_DIR", DEFAULT_DIR)))
    p.add_argument("--min-chars", type=int, default=200, help="articles shorter than this are flagged, not dropped")
    return p.parse_args()


def main() -> int:
    """Split the page text of every bulletin into articles (Stage 2) and write the report."""
    args = parse_args()
    if not args.input.is_file():
        print(f"ERROR: input not found: {args.input}", file=sys.stderr)
        print("Run scripts/extract_ncb_bulletins.sh first.", file=sys.stderr)
        return 1

    by_pdf: dict[str, list[dict]] = {}
    for line in args.input.open(encoding="utf-8"):
        r = json.loads(line)
        by_pdf.setdefault(r["pdf_filename"], []).append(r)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "articles.jsonl"
    report_path = args.output_dir / "segmentation_report.json"

    per_pdf, total, short, no_art = {}, 0, 0, []
    with out_path.open("w", encoding="utf-8") as out:
        for pdf in sorted(by_pdf):
            pages = sorted(by_pdf[pdf], key=lambda r: r["page_number"])
            date = pages[0].get("bulletin_date", "")
            arts = segment(pages)
            if not arts:
                no_art.append(pdf)
            for n, a in enumerate(arts, start=1):
                text = "\n".join(a["body"]).strip()
                if len(text) < args.min_chars:
                    short += 1
                rec = {
                    "article_id": f"{date}_p{a['start_page']:03d}" if date else f"{Path(pdf).stem}_p{a['start_page']:03d}",
                    "source_file": pdf,
                    "bulletin_date": date,
                    "source_page": a["start_page"],
                    "start_page": a["start_page"],
                    "end_page": a["end_page"],
                    "pages": a["pages"],
                    "headline": a["headline"],
                    "source_url": a["source_url"],
                    "text": text,
                    "char_count": len(text),
                    "is_short": len(text) < args.min_chars,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                total += 1
            per_pdf[pdf] = {"pages": len(pages), "articles": len(arts), "bulletin_date": date}

    report = {
        "input": str(args.input),
        "output": str(out_path),
        "min_chars": args.min_chars,
        "page_text_field": "text_normalized" if any("text_normalized" in r for rs in by_pdf.values() for r in rs) else "text",
        "bulletins": len(by_pdf),
        "pages_read": sum(v["pages"] for v in per_pdf.values()),
        "articles": total,
        "short_articles": short,
        "bulletins_with_no_articles": no_art,
        "per_bulletin": per_pdf,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Bulletins:        {report['bulletins']}")
    print(f"Pages read:       {report['pages_read']}")
    print(f"Articles:         {total}")
    print(f"Short (<{args.min_chars} ch): {short}")
    print(f"No articles:      {len(no_art)} {no_art}")
    print()
    print(f"Articles: {out_path}")
    print(f"Report:   {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
