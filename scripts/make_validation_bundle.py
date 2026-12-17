#!/usr/bin/env python3
"""Build a compact, shareable validation bundle for checked OneKE runs.

    python scripts/make_validation_bundle.py working-a-50 liquor-20

For each run (after scripts/check_event_mentions.py) this writes
validation/<run>/:

  run_report.json       the run's own report (command, model, OneKE commit,
                        schema version, article ids, counts, timing)
  check_report.json     the automatic-check report
  annotations.jsonl     one line per event mention: ids, provenance, source_url,
                        event type, trigger, arguments, check status/reasons
  articles.csv          one line per article: source_url, mentions, accepted,
                        check status and reasons
  failures_summary.json extraction failures by kind, rejected-mention reasons,
                        flagged articles with the headline vs extracted amounts
  SHA256SUMS            checksums of the files above, and of the full local
                        outputs and inputs that are NOT included

No raw article text is written: no article body, headline, evidence sentence
or model prompt/response; triggers longer than 80 characters are cut and
marked `event_trigger_truncated`. The full outputs stay under data/ (git-ignored);
their checksums let anyone holding the data verify they match this bundle.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "data" / "processed" / "ncb_bulletins" / "event_runs"
OUT = ROOT / "validation"

# Mention fields copied into annotations.jsonl. evidence_text (a verbatim
# article sentence) and raw_oneke_output are left out.
MENTION_FIELDS = ("mention_id", "article_id", "source_file", "source_page", "bulletin_date",
                  "source_url", "event_type", "event_type_original", "event_trigger",
                  "arguments", "unmapped_arguments", "evidence_source",
                  "check_status", "check_reasons")
# The model sometimes returns a whole sentence as the trigger; longer triggers
# are cut so the bundle never carries article sentences.
MAX_TRIGGER_CHARS = 80
# Full outputs kept locally, listed by checksum only.
LOCAL_OUTPUTS = ("event_mentions.jsonl", "oneke_raw.jsonl", "oneke_failures.jsonl",
                 "checked_mentions.jsonl", "accepted_mentions.jsonl", "issue_articles.jsonl")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def bundle(run: str) -> Path:
    """Copy the reports of one checked run into validation/<run>/ without article text.

    Writes run_report.json, check_report.json, annotations.jsonl (triggers over 80
    characters cut), articles.csv, failures_summary.json and SHA256SUMS.
    """
    src = RUNS / run
    if not (src / "check_report.json").is_file():
        raise SystemExit(f"{src}: no check_report.json - run scripts/check_event_mentions.py {run} first")
    dst = OUT / run
    dst.mkdir(parents=True, exist_ok=True)

    run_report = json.loads((src / "run_report.json").read_text(encoding="utf-8"))
    check_report = json.loads((src / "check_report.json").read_text(encoding="utf-8"))
    mentions = read_jsonl(src / "checked_mentions.jsonl")
    failures = read_jsonl(src / "oneke_failures.jsonl")
    issues = {a["article_id"]: a for a in read_jsonl(src / "issue_articles.jsonl")}

    for name, data in (("run_report.json", run_report), ("check_report.json", check_report)):
        (dst / name).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with (dst / "annotations.jsonl").open("w", encoding="utf-8") as f:
        for m in mentions:
            rec = {k: m[k] for k in MENTION_FIELDS if k in m}
            trigger = rec.get("event_trigger")
            if isinstance(trigger, str) and len(trigger) > MAX_TRIGGER_CHARS:
                rec["event_trigger"] = trigger[:MAX_TRIGGER_CHARS] + "…"
                rec["event_trigger_truncated"] = True
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_article: dict[str, list[dict]] = {}
    for m in mentions:
        by_article.setdefault(m["article_id"], []).append(m)
    urls = {m["article_id"]: m.get("source_url", "") for m in mentions}
    urls.update({a: i.get("source_url", "") for a, i in issues.items()})
    with (dst / "articles.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["article_id", "source_url", "mentions", "accepted", "status", "reasons"])
        for aid in run_report["article_ids"]:
            ms = by_article.get(aid, [])
            reasons = issues.get(aid, {}).get("reasons", [])
            w.writerow([aid, urls.get(aid, ""), len(ms),
                        sum(m.get("check_status") == "accepted" for m in ms),
                        "flagged" if reasons else "passed", ";".join(reasons)])

    summary = {
        "run": run,
        "extraction_failures": dict(Counter(x.get("error", "unknown") for x in failures)),
        "rejected_mention_reasons": dict(Counter(r for m in mentions for r in m.get("check_reasons", []))),
        "flagged_articles": [
            {k: a.get(k) for k in ("article_id", "source_url", "reasons", "headline_amounts", "extracted_quantities")}
            for a in issues.values()
        ],
    }
    (dst / "failures_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")

    lines = [f"{sha256(dst / n)}  {n}" for n in
             ("run_report.json", "check_report.json", "annotations.jsonl", "articles.csv", "failures_summary.json")]
    lines.append("")
    lines.append("# Not included (raw text or full outputs); paths relative to the repository root")
    for n in LOCAL_OUTPUTS:
        if (src / n).is_file():
            lines.append(f"{sha256(src / n)}  {(src / n).relative_to(ROOT)}")
    inp = ROOT / run_report.get("input", "data/processed/ncb_bulletins/articles.jsonl").removeprefix("/app/")
    for p in (inp, ROOT / "data" / "processed" / "ncb_bulletins" / "articles.jsonl"):
        if p.is_file() and f"  {p.relative_to(ROOT)}" not in "\n".join(lines):
            lines.append(f"{sha256(p)}  {p.relative_to(ROOT)}")
    (dst / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dst


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    for run in argv:
        dst = bundle(run)
        print(f"{run}: {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
