#!/usr/bin/env python3
"""Route articles into a working set for OneKE and an issue set for annotation.

Pipeline:  articles.jsonl -> routing rules -> working_a / working_b / issue_cases

Working articles report a specific seizure or arrest in their headline. Set A
also has a quantity in the headline, which later lets the extraction be checked
against it automatically; set B does not. Everything else (court verdicts on
old cases, meetings and awareness drives, statistics, long feature articles,
headlines with no clear event) goes to the issue set with a route_reason, to be
annotated by hand later.

Rules live in config/routing_rules.yaml and match the headline only. The
routing is deterministic. articles.jsonl is never modified; the output files
carry the full article records plus routing fields, so each can be passed to
extract_events_oneke.py with --input.

  data/processed/ncb_bulletins/routing/
    working_a.jsonl           working, quantity in the headline
    working_b.jsonl           working, no quantity in the headline
    issue_cases.jsonl         everything else, with route_reason
    routing.csv               one row per article: id, route, reason, headline
    review_sample.csv         stratified random sample to check by hand
    routing_report.json       counts, rules version, input
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

try:
    import yaml
except ImportError:
    print("ERROR: PyYAML is required. Add 'pyyaml' to requirements.txt", file=sys.stderr)
    raise

_IN_CONTAINER = Path("/app").is_dir()
_ROOT = Path("/app") if _IN_CONTAINER else Path(__file__).resolve().parent.parent
DEFAULT_DIR = _ROOT / "data" / "processed" / "ncb_bulletins"
DEFAULT_RULES = _ROOT / "config" / "routing_rules.yaml"

ROUTES = ("working_a", "working_b", "issue")


def compile_rules(path: Path) -> dict:
    rules = yaml.safe_load(path.read_text(encoding="utf-8"))
    compiled = {k: re.compile("|".join(f"(?:{p})" for p in rules[k]), re.I)
                for k in ("drug", "action", "quantity", "court", "non_event")}
    return {"version": rules.get("rules_version"), "max_chars": rules["max_chars"], **compiled}


def route(article: dict, rules: dict) -> tuple[str, str, str]:
    """(route, route_reason, headline_quantity) for one article."""
    h = article.get("headline", "")
    if article.get("char_count", len(article.get("text", ""))) > rules["max_chars"]:
        return "issue", "long_article", ""
    if rules["court"].search(h):
        return "issue", "court_case", ""
    if rules["non_event"].search(h):
        return "issue", "non_event", ""
    if rules["drug"].search(h) and rules["action"].search(h):
        q = rules["quantity"].search(h)
        if q:
            return "working_a", "seizure_or_arrest_with_quantity", q.group(0).strip()
        return "working_b", "seizure_or_arrest", ""
    if rules["drug"].search(h):
        return "issue", "drug_no_action", ""
    return "issue", "unclear", ""


def review_sample(rows: list[dict], size: int, seed: int) -> list[dict]:
    """A sample spread over every reason, so rare reasons are checked too."""
    rng = random.Random(seed)
    by_reason: dict[str, list[dict]] = {}
    for r in rows:
        by_reason.setdefault(r["route_reason"], []).append(r)
    per = max(1, size // len(by_reason))
    picked = []
    for reason in sorted(by_reason):
        group = by_reason[reason]
        picked += rng.sample(group, min(per, len(group)))
    return picked


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_DIR / "articles.jsonl")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_DIR / "routing")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES)
    p.add_argument("--review-size", type=int, default=50, help="articles in review_sample.csv")
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args()


def main() -> int:
    """Route every article to working_a, working_b or the issue set and write the reports."""
    args = parse_args()
    if not args.input.is_file():
        print(f"ERROR: input not found: {args.input}", file=sys.stderr)
        print("Run scripts/segment_bulletin_articles.py first.", file=sys.stderr)
        return 1
    rules = compile_rules(args.rules)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    outs = {r: (args.output_dir / f"{'issue_cases' if r == 'issue' else r}.jsonl").open("w", encoding="utf-8")
            for r in ROUTES}
    rows, counts, reasons = [], Counter(), Counter()
    try:
        with args.input.open(encoding="utf-8") as fh:
            for line in fh:
                a = json.loads(line)
                rt, reason, qty = route(a, rules)
                rec = {**a, "route": rt, "route_reason": reason, "headline_quantity": qty}
                outs[rt].write(json.dumps(rec, ensure_ascii=False) + "\n")
                rows.append({"article_id": a["article_id"], "route": rt, "route_reason": reason,
                             "headline_quantity": qty, "char_count": a.get("char_count", ""),
                             "headline": a.get("headline", ""), "source_url": a.get("source_url", "")})
                counts[rt] += 1
                reasons[reason] += 1
    finally:
        for f in outs.values():
            f.close()

    fields = list(rows[0]) if rows else []
    with (args.output_dir / "routing.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (args.output_dir / "review_sample.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields + ["route_correct", "correct_route", "note"])
        w.writeheader()
        w.writerows(review_sample(rows, args.review_size, args.seed))

    total = sum(counts.values())
    report = {
        "input": str(args.input),
        "rules": str(args.rules),
        "rules_version": rules["version"],
        "articles": total,
        "routes": dict(counts),
        "reasons": dict(reasons.most_common()),
    }
    (args.output_dir / "routing_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for r in ROUTES:
        print(f"{r:10} {counts[r]:5}  {counts[r] / max(total, 1):5.1%}")
    print()
    for reason, n in reasons.most_common():
        print(f"  {reason:34} {n:5}")
    print(f"\nOutput: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
