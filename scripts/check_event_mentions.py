#!/usr/bin/env python3
"""Check a Stage 3 run automatically; split accepted mentions from issue articles.

Pipeline:  event_runs/<run>/ -> checks -> checked_mentions.jsonl + issue_articles.jsonl

Relabelling (before the checks): a drug_seizure whose substance is only
alcohol (शराब, liquor, beer…) becomes liquor_seizure. The model follows the
schema's liquor instruction only about a third of the time. The model's label
is kept in event_type_original.

Mention checks (a failing mention is rejected, the rest of its article stays):
  empty_arguments           no argument has a value
  seizure_no_substance      drug_ or liquor_seizure without a substance
  seizure_no_quantity       drug_ or liquor_seizure without a quantity
  no_evidence               no sentence in the article supports the mention

Article checks (a failing article goes to the issue set with all its mentions):
  extraction_failed         OneKE raised or returned malformed output
  no_mentions               nothing extracted, or every mention rejected
  headline_quantity_mismatch  the headline states a quantity (route set A) and
                            neither one drug_ or liquor_seizure nor the total of
                            all of them has it, after converting units:
                            within 5% (2.8 किलो ~ 2.84 किलोग्राम), or up to 15%
                            above a rounded-down headline ("200kg" ~ 214 kg,
                            "over 1 kg" ~ 1.120 kg); totals cover headlines
                            like "12 ग्राम MD जब्त" over seizures of 5 g and 7 g.
                            A weight in the headline must be matched by a weight

Nothing in the run directory is modified; the outputs are new files in it:
  checked_mentions.jsonl    every mention, with check_status and check_reasons
  accepted_mentions.jsonl   mentions that passed, from articles that passed
  issue_articles.jsonl      one line per failing article: id, headline, reasons
  check_report.json         counts per check
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

_IN_CONTAINER = Path("/app").is_dir()
_ROOT = Path("/app") if _IN_CONTAINER else Path(__file__).resolve().parent.parent
DEFAULT_DIR = _ROOT / "data" / "processed" / "ncb_bulletins"

TOLERANCE = 0.05
# Headlines round down: "200kg" for 214 kg, "over 1 kg" for 1.120 kg.
ROUNDED_DOWN = 0.15
# Seizures per article considered when looking for a total (2^n subsets).
MAX_SUBSET = 12

# unit word -> (dimension, factor to the base unit: grams, litres or items)
UNITS = [
    (r"quintals?|क्विंटल", ("mass", 100_000)),
    (r"kgs?|kilo\w*|किलो\w*|किग्रा|केजी", ("mass", 1000)),
    (r"mg|milligrams?|मिलीग्राम", ("mass", 0.001)),
    (r"g|gms?|grams?|grammes?|ग्राम", ("mass", 1)),
    (r"litres?|liters?|लीटर", ("volume", 1)),
    (r"tablets?|capsules?|pills|injections?|bottles?|packets?|टैबलेट|गोलियां|गोलियों|बोतल|पैकेट|पुड़िया|इंजेक्शन",
     ("count", 1)),
]
UNIT_RE = "|".join(f"(?:{u})" for u, _ in UNITS)
COUNT_RE = UNITS[-1][0]
WORDS = {"एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "छह": 6, "सात": 7, "आठ": 8,
         "नौ": 9, "दस": 10, "डेढ़": 1.5, "ढाई": 2.5}
NUM = r"\d[\d,]*(?:\.\d+)?|" + "|".join(WORDS)
AMOUNT_RE = re.compile(rf"(साढ़े\s*)?({NUM})\s*-?\s*({UNIT_RE})(?![a-z])", re.I)
# Counts usually name the drug in between: "9,500 Yaba tablets", "540 Pentazocine injections".
# The words in between carry no punctuation: "7 आरोपी गिरफ्तार:हेरोइन-नशीली गोलियां"
# is seven people, not seven tablets.
COUNT_GAP_RE = re.compile(rf"()({NUM})(?:\s+[^\s\d:;,|]+){{1,2}}\s+({COUNT_RE})(?![a-z])", re.I)


def unit_of(word: str):
    for pattern, unit in UNITS:
        if re.fullmatch(pattern, word, re.I):
            return unit
    return None


def amounts(text: str) -> list[tuple[str, float]]:
    """Every (dimension, value in base units) stated in `text`. Adjacent mass
    amounts are also summed, so "1 किलो 632 ग्राम" yields 1000, 632 and 1632."""
    found = []
    matches = list(AMOUNT_RE.finditer(text or ""))
    matches += [m for m in COUNT_GAP_RE.finditer(text or "")
                if not any(m.start() < o.end() and o.start() < m.end() for o in matches)]
    for m in sorted(matches, key=lambda m: m.start()):
        raw = m.group(2)
        n = WORDS.get(raw)
        if n is None:
            n = float(raw.replace(",", ""))
        if m.group(1):
            n += 0.5
        dim, factor = unit_of(m.group(3))
        found.append((dim, n * factor, m.start(), m.end()))
    out = [(d, v) for d, v, _, _ in found]
    for a, b in zip(found, found[1:]):
        if a[0] == b[0] == "mass" and b[2] - a[3] <= 3:
            out.append(("mass", a[1] + b[1]))
    return out


def mention_amounts(args: dict) -> list[tuple[str, float]]:
    q, u = str(args.get("quantity") or ""), str(args.get("unit") or "")
    got = amounts(f"{q} {u}")
    return got or amounts(q)


def close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(a, b)


def agrees(headline: float, extracted: float) -> bool:
    return close(headline, extracted) or headline <= extracted <= headline * (1 + ROUNDED_DOWN)


def headline_matches(stated: list[tuple[str, float]], seizures: list[dict]) -> bool:
    """True if one seizure, or a total of several distinct seizures, agrees
    with a quantity in the headline.

    Each mention counts once, at its largest amount (the compound total for
    "1 किलो 35 ग्राम"). Any subset may add up, since an article can report
    other operations besides the headline's total ("19kg in two cases" plus a
    third case). If the headline gives a weight, a weight must match: "62 किलो
    गांजा और 31 लीटर शराब" is not passed by extracting only the liquor."""
    if any(d == "mass" for d, _ in stated):
        stated = [(d, v) for d, v in stated if d == "mass"]
    per_mention = sorted({max(amts, key=lambda a: a[1]) for m in seizures
                          if (amts := mention_amounts(m["arguments"]))})
    for dim, target in stated:
        values = [v for d, v in per_mention if d == dim][:MAX_SUBSET]
        sums = {0.0}
        for v in values:
            sums |= {t + v for t in sums}
        if any(agrees(target, t) for t in sums if t):
            return True
    return False


LIQUOR_RE = re.compile(r"liquor|alcohol|beer|whisky|hooch|wine|शराब|बीयर|मदिरा|दारू|महुआ", re.I)


def is_liquor_only(substance) -> bool:
    """True if every substance named is alcohol: "अवैध देशी शराब", ["देशी शराब", "बीयर"]."""
    items = substance if isinstance(substance, list) else [substance]
    items = [str(i) for i in items if i]
    return bool(items) and all(LIQUOR_RE.search(i) for i in items)


def relabel_liquor(m: dict) -> None:
    if m.get("event_type") == "drug_seizure" and is_liquor_only((m.get("arguments") or {}).get("substance")):
        m["event_type_original"] = m["event_type"]
        m["event_type"] = "liquor_seizure"


def check_mention(m: dict) -> list[str]:
    """Return the reasons to reject one mention (empty list = accepted).

    Rejects a mention with no argument values, a seizure (drug or liquor) without a
    substance or a quantity, and a mention whose evidence sentence was not found.
    """
    args = m.get("arguments") or {}
    reasons = []
    if not any(v not in (None, "", [], {}) for v in args.values()):
        reasons.append("empty_arguments")
    elif m.get("event_type") in ("drug_seizure", "liquor_seizure"):
        if not args.get("substance"):
            reasons.append("seizure_no_substance")
        if not args.get("quantity"):
            reasons.append("seizure_no_quantity")
    if m.get("evidence_source") == "none":
        reasons.append("no_evidence")
    return reasons


def check_article(article: dict, mentions: list[dict], failed: bool) -> list[str]:
    """Return the reasons to send an article to the issue set (empty list = passed).

    In order: extraction failed; no accepted mention; the headline states an amount that
    no accepted seizure (or the sum of the seizures) matches within the 5% tolerance.
    """
    if failed:
        return ["extraction_failed"]
    accepted = [m for m in mentions if m["check_status"] == "accepted"]
    if not accepted:
        return ["no_mentions"]
    stated = amounts(article.get("headline", ""))
    if stated:
        seizures = [m for m in accepted if m["event_type"] in ("drug_seizure", "liquor_seizure")]
        if not headline_matches(stated, seizures):
            return ["headline_quantity_mismatch"]
    return []


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="run directory, or a run name under --runs-dir")
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_DIR / "event_runs")
    p.add_argument("--articles", type=Path, default=DEFAULT_DIR / "articles.jsonl")
    return p.parse_args()


def main() -> int:
    """Check one extraction run and write the checked, accepted and issue files.

    Reads event_mentions.jsonl and oneke_failures.jsonl of the run, relabels liquor-only
    drug seizures, applies check_mention and check_article, and writes
    checked_mentions.jsonl, accepted_mentions.jsonl, issue_articles.jsonl and
    check_report.json into the run folder. Returns the process exit code.
    """
    args = parse_args()
    run = args.run if args.run.is_dir() else args.runs_dir / args.run
    report_path = run / "run_report.json"
    if not report_path.is_file():
        print(f"ERROR: not a run directory: {run}", file=sys.stderr)
        return 1
    ids = json.loads(report_path.read_text(encoding="utf-8"))["article_ids"]
    wanted = set(ids)
    articles = {a["article_id"]: a for a in read_jsonl(args.articles) if a["article_id"] in wanted}
    failed = {f["article_id"] for f in read_jsonl(run / "oneke_failures.jsonl")
              if f.get("error") in ("exception", "malformed_output")}

    by_article: dict[str, list[dict]] = {}
    mention_reasons = Counter()
    relabelled = 0
    for m in read_jsonl(run / "event_mentions.jsonl"):
        relabel_liquor(m)
        relabelled += "event_type_original" in m
        reasons = check_mention(m)
        m["check_status"] = "rejected" if reasons else "accepted"
        m["check_reasons"] = reasons
        mention_reasons.update(reasons)
        by_article.setdefault(m["article_id"], []).append(m)

    issues, article_reasons, accepted = [], Counter(), []
    for aid in ids:
        a, ms = articles[aid], by_article.get(aid, [])
        reasons = check_article(a, ms, aid in failed)
        if reasons:
            article_reasons.update(reasons)
            for m in ms:
                if m["check_status"] == "accepted":
                    m["check_status"] = "article_rejected"
            issues.append({"article_id": aid, "headline": a.get("headline", ""),
                           "source_url": a.get("source_url", ""), "reasons": reasons,
                           "headline_amounts": amounts(a.get("headline", "")),
                           "extracted_quantities": [
                               f"{m['arguments'].get('quantity')} {m['arguments'].get('unit') or ''}".strip()
                               for m in ms if m["event_type"] in ("drug_seizure", "liquor_seizure")]})
        else:
            accepted += [m for m in ms if m["check_status"] == "accepted"]

    all_mentions = [m for aid in ids for m in by_article.get(aid, [])]
    for name, rows in (("checked_mentions", all_mentions), ("accepted_mentions", accepted),
                       ("issue_articles", issues)):
        with (run / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    report = {
        "run": str(run),
        "articles": len(ids),
        "articles_passed": len(ids) - len(issues),
        "articles_to_issue_set": len(issues),
        "article_reasons": dict(article_reasons),
        "mentions": len(all_mentions),
        "mentions_accepted": len(accepted),
        "mention_reasons": dict(mention_reasons),
        "relabelled_liquor": relabelled,
        "tolerance": TOLERANCE,
        "rounded_down": ROUNDED_DOWN,
    }
    (run / "check_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Articles passed      {report['articles_passed']} / {len(ids)}")
    for r, n in article_reasons.most_common():
        print(f"  {r:28} {n}")
    print(f"Mentions accepted    {len(accepted)} / {len(all_mentions)}")
    print(f"  relabelled drug_seizure -> liquor_seizure: {relabelled}")
    for r, n in mention_reasons.most_common():
        print(f"  {r:28} {n}")
    print(f"\nOutput: {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
