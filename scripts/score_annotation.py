#!/usr/bin/env python3
"""Check and score the independent annotation of release v0.1 (ESWC resource plan, section 1).

  python scripts/score_annotation.py --name working-a \
      --a  FILLED_pairs_annotator_A.csv  --b FILLED_pairs_annotator_B.csv \
      [--mentions FILLED_mentions_sample.csv] [--adjudication adjudication.csv] [--allow-incomplete]

Steps
  1. validate   every item present once, nothing added, shown content unchanged,
                allowed values only, annotator name and date (YYYY-MM-DD) filled,
                a reason for every SAME_EVENT and UNCERTAIN label, two different
                annotators, no model named as annotator
  2. agreement  A vs B on the overlapping items: raw agreement, Cohen's kappa
                (three labels, and SAME_EVENT vs not), confusion matrix
  3. adjudicate writes adjudication.csv with every A/B disagreement; filled rows
                of an existing adjudication.csv are kept
  4. final      independent label per pair: the adjudicated label where there is
                one, otherwise annotator A's (final_independent_labels.csv, no text)
  5. compare    the independent labels against the existing labels (Claude and
                manual) of the 581 candidate pairs: agreement and kappa
  6. blocking   SAME_EVENT rate in each blocked stratum with a Wilson 95% interval,
                scaled to the stratum size = estimated links missed by blocking
  7. mentions   accuracy of event type, trigger and each argument, per stratum and
                weighted to the whole set of mentions

Writes annotation/NAME-v0.1/results/ : annotation_report.json, annotation_report.md,
adjudication.csv, final_independent_labels.csv. The report holds counts only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

_dir = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pkgmod = _load("make_annotation_package")
cm = pkgmod.cm

LABELS = ("SAME_EVENT", "DIFFERENT_EVENT", "UNCERTAIN")
IS_EVENT = ("YES", "NO")
FIELD_VALUES = ("CORRECT", "WRONG", "MISSING", "EMPTY_OK", "NA")
NOT_A_PERSON = re.compile(r"\b(claude|gpt|chatgpt|gemini|llm|qwen|model|ai|bot)\b", re.I)
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# --------------------------------------------------------------------------- reading and checks

def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return [{k: (v or "").strip() for k, v in r.items() if k is not None} for r in csv.DictReader(fh)]


def validate(rows: list[dict], key: dict[str, dict], shown: list[str], kind: str,
             allow_incomplete: bool) -> tuple[dict[str, dict], list[str]]:
    """Return item_id -> row for annotated rows, and a list of problems."""
    problems, seen, done = [], Counter(r.get("item_id", "") for r in rows), {}
    for iid, n in seen.items():
        if iid not in key:
            problems.append(f"{iid or '(empty item_id)'}: not in this package")
        elif n > 1:
            problems.append(f"{iid}: appears {n} times")
    for r in rows:
        iid = r.get("item_id", "")
        if iid not in key or seen[iid] > 1:
            continue
        if pkgmod.row_hash(r, shown) != key[iid]["content_hash"]:
            problems.append(f"{iid}: the shown text or values were changed; only fill the answer columns")
        answered = (r.get("label") if kind == "pairs" else r.get("is_event"))
        answered = (answered or "").upper()
        if not answered:
            continue
        if kind == "pairs":
            if answered not in LABELS:
                problems.append(f"{iid}: label {answered!r}; use one of {', '.join(LABELS)}")
            elif answered != "DIFFERENT_EVENT" and not r.get("reason"):
                problems.append(f"{iid}: {answered} needs a reason")
        else:
            if answered not in IS_EVENT:
                problems.append(f"{iid}: is_event {answered!r}; use YES or NO")
            for f in pkgmod.MENTION_FIELDS:
                v = (r.get(f"{f}_ok") or "").upper()
                if answered == "YES" and v not in FIELD_VALUES:
                    problems.append(f"{iid}: {f}_ok {v!r}; use one of {', '.join(FIELD_VALUES)}")
            if answered == "NO" and not r.get("reason"):
                problems.append(f"{iid}: is_event NO needs a reason")
        who = r.get("annotator", "")
        if not who:
            problems.append(f"{iid}: annotator is empty")
        elif NOT_A_PERSON.search(who):
            problems.append(f"{iid}: annotator {who!r} is not a person; independent labels must be human")
        if not DATE.match(r.get("annotated_on", "")):
            problems.append(f"{iid}: annotated_on {r.get('annotated_on')!r}; use YYYY-MM-DD")
        done[iid] = {**r, "_answer": answered}
    missing = sorted(set(key) - set(done))
    if missing and not allow_incomplete:
        problems.append(f"{len(missing)} items not annotated yet (first: {', '.join(missing[:5])}); "
                        "use --allow-incomplete for a progress report")
    return done, problems


# --------------------------------------------------------------------------- statistics

def kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / (n * n)
    if pe == 1:
        return 1.0 if po == 1 else None
    return round((po - pe) / (1 - pe), 3)


def agreement(a: list[str], b: list[str]) -> dict:
    """Raw agreement, Cohen's kappa (3 labels and SAME vs not) and the confusion matrix."""
    n = len(a)
    binary = lambda xs: ["SAME" if x == "SAME_EVENT" else "NOT_SAME" for x in xs]
    conf = Counter(f"{x} | {y}" for x, y in zip(a, b))
    note = ""
    if n and (len(set(a)) == 1 or len(set(b)) == 1):
        note = ("kappa is not informative here: one side uses a single label, so chance agreement "
                "equals observed agreement; read the confusion matrix instead")
    return {"note": note,"items": n,
            "raw_agreement": None if not n else round(sum(x == y for x, y in zip(a, b)) / n, 3),
            "kappa_3_labels": kappa(a, b),
            "kappa_same_vs_not": kappa(binary(a), binary(b)),
            "confusion_first_vs_second": dict(sorted(conf.items()))}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)


# --------------------------------------------------------------------------- steps

ADJ_COLS = ["item_id", "label_A", "reason_A", "annotator_A", "label_B", "reason_B", "annotator_B",
            "adjudicated_label", "adjudicator", "adjudicated_on", "adjudication_reason"]


def adjudication(a: dict, b: dict, path: Path, shown_rows: dict) -> tuple[dict[str, dict], list[str], int]:
    """Write/refresh the adjudication sheet; return filled adjudications, problems, open count."""
    old = {r["item_id"]: r for r in read_csv(path)} if path.is_file() else {}
    rows, filled, problems = [], {}, []
    for iid in sorted(set(a) & set(b)):
        if a[iid]["_answer"] == b[iid]["_answer"]:
            continue
        o = old.get(iid, {})
        row = {"item_id": iid,
               "label_A": a[iid]["_answer"], "reason_A": a[iid].get("reason", ""), "annotator_A": a[iid]["annotator"],
               "label_B": b[iid]["_answer"], "reason_B": b[iid].get("reason", ""), "annotator_B": b[iid]["annotator"],
               **{k: o.get(k, "") for k in ADJ_COLS[7:]}}
        row.update({k: v for k, v in shown_rows.get(iid, {}).items() if k not in row})
        lab = row["adjudicated_label"].upper()
        if lab:
            if lab not in LABELS:
                problems.append(f"adjudication {iid}: label {lab!r}")
            elif not row["adjudicator"] or NOT_A_PERSON.search(row["adjudicator"]):
                problems.append(f"adjudication {iid}: adjudicator must be a person")
            elif not DATE.match(row["adjudicated_on"]) or not row["adjudication_reason"]:
                problems.append(f"adjudication {iid}: needs adjudicated_on (YYYY-MM-DD) and a reason")
            else:
                filled[iid] = {**row, "adjudicated_label": lab}
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = [c for c in (next(iter(shown_rows.values()), {}).keys()) if c not in ADJ_COLS]
    pkgmod.write_csv(path, rows, ADJ_COLS + extra)
    return filled, problems, len(rows) - len(filled)


def same_person_items(a: dict, b: dict) -> list[str]:
    """Items whose A and B labels come from the same person.

    Checked per item, not per file: when two annotators share the work (each the first
    labeller of some items and the second labeller of others), both names appear in both
    the A and the B file, and that is fine as long as no item has one person twice.
    """
    return sorted(i for i in set(a) & set(b)
                  if a[i]["annotator"].strip().casefold() == b[i]["annotator"].strip().casefold())


def score(args) -> int:
    """Validate the filled annotation files and write the reports and final labels.

    Fails with a list of problems if items are missing, duplicated or edited, labels are
    not allowed, names, dates or reasons are missing, an item has the same person in A and B, or a
    name looks like a model. Writes annotation_report.{md,json}, adjudication.csv and
    final_independent_labels.csv under results/.
    """
    pkg = args.package_root / f"{args.name}-v0.1"
    manifest = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    key = {r["item_id"]: r for r in read_csv(pkg / "key_pairs.csv")}
    side_cols = [f"{p}_{c}" for p in ("a", "b") for c in pkgmod.PAIR_SIDE]
    overlap_key = {k: v for k, v in key.items() if v["in_overlap"] == "True"}

    a, prob_a = validate(read_csv(args.a), key, side_cols, "pairs", args.allow_incomplete)
    b, prob_b = ({}, []) if not args.b else validate(read_csv(args.b), overlap_key, side_cols, "pairs",
                                                       args.allow_incomplete)
    problems = [f"A {p}" for p in prob_a] + [f"B {p}" for p in prob_b]
    names_a = {r["annotator"] for r in a.values()}
    names_b = {r["annotator"] for r in b.values()}
    twice = same_person_items(a, b)
    if twice:
        problems.append(f"{len(twice)} item(s) labelled twice by the same person, e.g. "
                        f"{twice[0]} by {a[twice[0]]['annotator']}")

    out = pkg / "results"
    out.mkdir(parents=True, exist_ok=True)
    shown = {r["item_id"]: {c: r.get(c, "") for c in side_cols} for r in read_csv(pkg / "pairs_annotator_A.csv")}
    adj, prob_adj, open_adj = adjudication(a, b, Path(args.adjudication or out / "adjudication.csv"), shown)
    problems += prob_adj

    report: dict = {"package": pkg.name, "seed": manifest["seed"],
                    "annotators": {"A": sorted(names_a), "B": sorted(names_b)},
                    "annotated": {"A": len(a), "A_expected": len(key), "B": len(b), "B_expected": len(overlap_key)}}

    both = sorted(set(a) & set(b))
    report["agreement_A_vs_B"] = agreement([a[i]["_answer"] for i in both], [b[i]["_answer"] for i in both])
    report["agreement_A_vs_B_candidates_only"] = agreement(
        [a[i]["_answer"] for i in both if key[i]["origin"] == "candidate"],
        [b[i]["_answer"] for i in both if key[i]["origin"] == "candidate"])
    report["adjudication"] = {"disagreements": report["agreement_A_vs_B"]["items"]
                              - sum(a[i]["_answer"] == b[i]["_answer"] for i in both),
                              "adjudicated": len(adj), "open": open_adj}

    # final independent labels
    final = {}
    for iid, r in a.items():
        if iid in adj:
            src = adj[iid]
            final[iid] = {"label": src["adjudicated_label"], "decided_by": "adjudication",
                          "annotator": src["adjudicator"], "annotated_on": src["adjudicated_on"],
                          "reason": src["adjudication_reason"]}
        else:
            final[iid] = {"label": r["_answer"], "decided_by": "annotator_A", "annotator": r["annotator"],
                          "annotated_on": r["annotated_on"], "reason": r.get("reason", "")}
        k = key[iid]
        final[iid].update({"item_id": iid, "pair_id": k["pair_id"], "origin": k["origin"], "stratum": k["stratum"],
                           "label_A": r["_answer"], "label_B": b.get(iid, {}).get("_answer", "")})
    pkgmod.write_csv(out / "final_independent_labels.csv", [final[i] for i in sorted(final)],
                     ["item_id", "pair_id", "origin", "stratum", "label", "decided_by", "annotator",
                      "annotated_on", "reason", "label_A", "label_B"])

    # compare with the existing labels (read only now, after annotation)
    existing = cm.all_labels(args.out_dir / args.name)
    cand = [i for i in final if key[i]["origin"] == "candidate" and key[i]["pair_id"] in existing]
    report["independent_vs_existing"] = agreement([final[i]["label"] for i in cand],
                                                  [existing[key[i]["pair_id"]]["label"] for i in cand])
    for src in ("manual", "claude"):
        ids = [i for i in cand if existing[key[i]["pair_id"]]["source"] == src]
        report[f"independent_vs_existing_{src}"] = agreement(
            [final[i]["label"] for i in ids], [existing[key[i]["pair_id"]]["label"] for i in ids])
    report["note_existing"] = ("first = independent label, second = existing label; existing labels were "
                               "read only after annotation")

    # blocking
    blocking = {}
    est_lo = est = est_hi = 0.0
    for s in pkgmod.BLOCKED_STRATA:
        ids = [i for i in final if key[i]["stratum"] == f"blocked_{s}"]
        k = sum(final[i]["label"] == "SAME_EVENT" for i in ids)
        pop = manifest["blocked_population"][s]
        ci = wilson(k, len(ids))
        row = {"population": pop, "sampled_and_annotated": len(ids), "same_event": k,
               "rate": None if not ids else round(k / len(ids), 4), "rate_95ci": ci}
        if ids:
            row["estimated_missed_links"] = round(pop * k / len(ids), 1)
            row["estimated_missed_links_95ci"] = [round(pop * ci[0], 1), round(pop * ci[1], 1)]
            est += pop * k / len(ids)
            est_lo += pop * ci[0]
            est_hi += pop * ci[1]
        blocking[s] = row
    blocking["total_estimated_missed_links"] = round(est, 1)
    blocking["note"] = ("per-stratum Wilson intervals summed: a conservative range, not a joint interval")
    blocking["total_range_from_stratum_intervals"] = [round(est_lo, 1), round(est_hi, 1)]
    cand_same = sum(final[i]["label"] == "SAME_EVENT" for i in final if key[i]["origin"] == "candidate")
    blocking["candidate_same_event_independent"] = cand_same
    if est + cand_same:
        blocking["estimated_blocking_recall"] = round(cand_same / (cand_same + est), 3)
    report["blocking"] = blocking

    # mentions
    if args.mentions:
        mkey = {r["item_id"]: r for r in read_csv(pkg / "key_mentions.csv")}
        m, prob_m = validate(read_csv(args.mentions), mkey, pkgmod.MENTION_SHOW, "mentions", args.allow_incomplete)
        problems += [f"mentions {p}" for p in prob_m]
        report["mentions"] = mention_report(m, mkey, manifest)

    report["problems"] = problems
    out.mkdir(parents=True, exist_ok=True)
    (out / "annotation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
    (out / "annotation_report.md").write_text(render(report), encoding="utf-8")

    print(f"Wrote {out}")
    print(f"  annotated A {len(a)}/{len(key)}, B {len(b)}/{len(overlap_key)}")
    ag = report["agreement_A_vs_B"]
    print(f"  A vs B: {ag['items']} items, agreement {ag['raw_agreement']}, kappa {ag['kappa_3_labels']}")
    print(f"  adjudication: {report['adjudication']['open']} open")
    if problems:
        print(f"{len(problems)} PROBLEMS:")
        for p in problems[:50]:
            print("  " + p)
        return 1
    return 0


def mention_report(m: dict, mkey: dict, manifest: dict) -> dict:
    """Extraction quality from the mention sample: is-an-event rate and per-field accuracy,
    per stratum and weighted to the stratum sizes of all mentions.
    """
    pop = manifest["mention_population"]
    per = defaultdict(lambda: defaultdict(Counter))
    is_event = defaultdict(Counter)
    for iid, r in m.items():
        s = mkey[iid]["stratum"]
        is_event[s][r["_answer"]] += 1
        if r["_answer"] == "YES":
            for f in pkgmod.MENTION_FIELDS:
                per[f][s][(r.get(f"{f}_ok") or "").upper()] += 1

    def acc(c: Counter) -> float | None:
        judged = c["CORRECT"] + c["EMPTY_OK"] + c["WRONG"] + c["MISSING"]
        return None if not judged else (c["CORRECT"] + c["EMPTY_OK"]) / judged

    def weighted(by_stratum: dict, f) -> float | None:
        num = den = 0.0
        for s, c in by_stratum.items():
            v = f(c)
            if v is not None:
                num += pop[s] * v
                den += pop[s]
        return None if not den else round(num / den, 3)

    total_ev = Counter()
    for c in is_event.values():
        total_ev.update(c)
    rep = {"annotated": len(m),
           "is_event": {"yes": total_ev["YES"], "no": total_ev["NO"],
                        "precision_unweighted": None if not m else round(total_ev["YES"] / len(m), 3),
                        "precision_95ci": wilson(total_ev["YES"], len(m)),
                        "precision_weighted": weighted(is_event, lambda c: c["YES"] / sum(c.values()))},
           "fields": {}}
    for f in pkgmod.MENTION_FIELDS:
        tot = Counter()
        for c in per[f].values():
            tot.update(c)
        judged = tot["CORRECT"] + tot["EMPTY_OK"] + tot["WRONG"] + tot["MISSING"]
        rep["fields"][f] = {**{k.lower(): tot[k] for k in FIELD_VALUES},
                            "accuracy_unweighted": None if not judged else round(acc(tot), 3),
                            "accuracy_95ci": wilson(tot["CORRECT"] + tot["EMPTY_OK"], judged),
                            "accuracy_weighted": weighted(per[f], acc)}
    rep["note"] = ("accuracy = (CORRECT + EMPTY_OK) / (CORRECT + EMPTY_OK + WRONG + MISSING), over mentions "
                   "judged to be events; weighted = stratum results weighted by stratum size in all mentions")
    return rep


def render(r: dict) -> str:
    """Render annotation_report.md (counts and statistics only, no text)."""
    L = [f"# Independent annotation report: {r['package']}", "",
         f"Annotators A: {', '.join(r['annotators']['A']) or '-'}; B: {', '.join(r['annotators']['B']) or '-'}",
         f"Annotated: A {r['annotated']['A']}/{r['annotated']['A_expected']}, "
         f"B {r['annotated']['B']}/{r['annotated']['B_expected']}", ""]

    def ag(title, x):
        L.extend([f"## {title}", "",
                  f"{x['items']} items, raw agreement {x['raw_agreement']}, kappa (3 labels) {x['kappa_3_labels']}, "
                  f"kappa (SAME vs not) {x['kappa_same_vs_not']}", "", "| first | second | n |", "|---|---|---|"])
        L.extend(f"| {k} | {v} |" for k, v in x["confusion_first_vs_second"].items())
        if x.get("note"):
            L.extend(["", x["note"]])
        L.append("")
    L += ["In every table, first = the first-named labels, second = the second-named.", ""]
    ag("Annotator A vs B (overlap)", r["agreement_A_vs_B"])
    ag("Annotator A vs B (overlap, candidate pairs only)", r["agreement_A_vs_B_candidates_only"])
    L += [f"Adjudication: {r['adjudication']['disagreements']} disagreements, "
          f"{r['adjudication']['adjudicated']} adjudicated, {r['adjudication']['open']} open", ""]
    ag("Independent labels vs existing labels (581 candidates)", r["independent_vs_existing"])
    ag("... existing labels by a person", r["independent_vs_existing_manual"])
    ag("... existing labels by Claude", r["independent_vs_existing_claude"])
    b = r["blocking"]
    L += ["## Blocking", "", "| stratum | population | annotated | SAME_EVENT | rate (95% CI) | est. missed |",
          "|---|---|---|---|---|---|"]
    for s in pkgmod.BLOCKED_STRATA:
        x = b[s]
        L.append(f"| {s} | {x['population']} | {x['sampled_and_annotated']} | {x['same_event']} | "
                 f"{x['rate']} {x['rate_95ci']} | {x.get('estimated_missed_links', '-')} |")
    L += ["", f"Estimated links missed by blocking: {b['total_estimated_missed_links']} "
          f"(range {b['total_range_from_stratum_intervals']}); candidate SAME_EVENT: "
          f"{b['candidate_same_event_independent']}; estimated blocking recall: "
          f"{b.get('estimated_blocking_recall')}", ""]
    if "mentions" in r:
        m = r["mentions"]
        L += ["## Event mentions", "", f"{m['annotated']} annotated; is an event: {m['is_event']}", "",
              "| field | correct | empty ok | wrong | missing | accuracy | 95% CI | weighted |",
              "|---|---|---|---|---|---|---|---|"]
        for f, x in m["fields"].items():
            L.append(f"| {f} | {x['correct']} | {x['empty_ok']} | {x['wrong']} | {x['missing']} | "
                     f"{x['accuracy_unweighted']} | {x['accuracy_95ci']} | {x['accuracy_weighted']} |")
        L += ["", m["note"], ""]
    if r["problems"]:
        L += ["## Problems", ""] + [f"- {p}" for p in r["problems"]] + [""]
    return "\n".join(L)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="working-a")
    p.add_argument("--a", type=Path, required=True, help="filled pairs_annotator_A.csv")
    p.add_argument("--b", type=Path, help="filled pairs_annotator_B.csv")
    p.add_argument("--mentions", type=Path, help="filled mentions_sample.csv")
    p.add_argument("--adjudication", type=Path, help="default: results/adjudication.csv in the package")
    p.add_argument("--allow-incomplete", action="store_true", help="report on partly filled files")
    p.add_argument("--out-dir", type=Path, default=cm.DEFAULT_DIR / "coreference")
    p.add_argument("--package-root", type=Path, default=cm.DEFAULT_DIR / "annotation")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(score(parse_args()))
