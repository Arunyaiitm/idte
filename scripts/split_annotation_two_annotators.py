#!/usr/bin/env python3
"""Share the annotation package between two annotators (B and C) instead of A + B.

The package (make_annotation_package.py) is built for one annotator A who labels all 731
pairs and 150 mentions, and an annotator B who labels 200 of the same pairs. With two
annotators of similar time and a third person as adjudicator, this script splits the work:

  - the 200 overlap pairs are split 100/100; each annotator is the first labeller of one
    half and the second labeller of the other, so all 200 are labelled by both;
  - the other 531 pairs are split in half, labelled once;
  - the 150 mentions are split in half.

Each annotator's file is in its own random order, so nobody can tell which items are the
overlap ones. Item ids and row contents are unchanged, so the key files still apply.

  split  PKG OUTDIR          writes OUTDIR/Annotator_B/, OUTDIR/Annotator_C/ (task files only)
                             and OUTDIR/assignment.csv (coordinator only: who labels what)
  merge  ASSIGNMENT PAIRS_B PAIRS_C MENTIONS_B MENTIONS_C OUTDIR
                             writes pairs_first.csv (pass to score_annotation.py as --a),
                             pairs_second.csv (--b) and mentions_all.csv (--mentions)

The scorer checks per item that the two labels of an overlap pair come from two people.
Deterministic for a given --seed.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

SEED = 20261214


def read(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p: Path, rows: list[dict], cols: list[str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols, lineterminator="\r\n")
        w.writeheader()
        w.writerows(rows)


def assign(pair_ids: list[str], overlap: set[str], mention_ids: list[str], seed: int) -> dict[str, tuple[str, str]]:
    """item id -> (first labeller, second labeller or "")."""
    rng = random.Random(seed)
    ov = sorted(overlap)
    rng.shuffle(ov)
    single = sorted(i for i in pair_ids if i not in overlap)
    rng.shuffle(single)
    mids = sorted(mention_ids)
    rng.shuffle(mids)
    h, s, m = len(ov) // 2, (len(single) + 1) // 2, (len(mids) + 1) // 2
    out = {}
    for i in ov[:h]:
        out[i] = ("B", "C")
    for i in ov[h:]:
        out[i] = ("C", "B")
    for i in single[:s]:
        out[i] = ("B", "")
    for i in single[s:]:
        out[i] = ("C", "")
    for i in mids[:m]:
        out[i] = ("B", "")
    for i in mids[m:]:
        out[i] = ("C", "")
    return out


def split(pkg: Path, outdir: Path, seed: int) -> int:
    pairs, ments = read(pkg / "pairs_annotator_A.csv"), read(pkg / "mentions_sample.csv")
    overlap = {r["item_id"] for r in read(pkg / "pairs_annotator_B.csv")}
    asg = assign([r["item_id"] for r in pairs], overlap, [r["item_id"] for r in ments], seed)
    rng = random.Random(seed + 1)
    for p in "BC":
        rows = [r for r in pairs if p in asg[r["item_id"]]]
        mrows = [r for r in ments if asg[r["item_id"]][0] == p]
        rng.shuffle(rows)
        rng.shuffle(mrows)
        write(outdir / f"Annotator_{p}" / f"pairs_annotator_{p}.csv", rows, list(pairs[0]))
        write(outdir / f"Annotator_{p}" / "mentions_sample.csv", mrows, list(ments[0]))
        print(f"annotator {p}: {len(rows)} pairs, {len(mrows)} mentions")
    write(outdir / "assignment.csv",
          [{"item_id": i, "first_labeller": f, "second_labeller": s} for i, (f, s) in sorted(asg.items())],
          ["item_id", "first_labeller", "second_labeller"])
    print(f"overlap {len(overlap)} pairs labelled by both; assignment.csv is for the coordinator only")
    return 0


def merge(asg_path: Path, pb: Path, pc: Path, mb: Path, mc: Path, outdir: Path) -> int:
    asg = {r["item_id"]: r for r in read(asg_path)}
    pairs = {"B": read(pb), "C": read(pc)}
    ments = {"B": read(mb), "C": read(mc)}
    by = {k: {r["item_id"]: r for r in v} for k, v in pairs.items()}
    mby = {k: {r["item_id"]: r for r in v} for k, v in ments.items()}
    missing = [f"{i} ({w})" for i, r in asg.items()
               for w in (r["first_labeller"], r["second_labeller"]) if w
               and i not in (by if i.startswith("P") else mby)[w]]
    if missing:
        print(f"{len(missing)} assigned item(s) are not in the filled files, e.g. {missing[:3]}", file=sys.stderr)
        return 1
    pid = sorted(i for i in asg if i.startswith("P"))
    mid = sorted(i for i in asg if i.startswith("M"))
    pcols, mcols = list(pairs["B"][0]), list(ments["B"][0])
    write(outdir / "pairs_first.csv", [by[asg[i]["first_labeller"]][i] for i in pid], pcols)
    write(outdir / "pairs_second.csv",
          [by[asg[i]["second_labeller"]][i] for i in pid if asg[i]["second_labeller"]], pcols)
    write(outdir / "mentions_all.csv", [mby[asg[i]["first_labeller"]][i] for i in mid], mcols)
    print(f"wrote {outdir}: score with --a pairs_first.csv --b pairs_second.csv --mentions mentions_all.csv")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("pkg", type=Path)
    s.add_argument("outdir", type=Path)
    s.add_argument("--seed", type=int, default=SEED)
    m = sub.add_parser("merge")
    for n in ("assignment", "pairs_b", "pairs_c", "mentions_b", "mentions_c", "outdir"):
        m.add_argument(n, type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "split":
        return split(a.pkg, a.outdir, a.seed)
    return merge(a.assignment, a.pairs_b, a.pairs_c, a.mentions_b, a.mentions_c, a.outdir)


if __name__ == "__main__":
    raise SystemExit(main())
