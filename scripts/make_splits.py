#!/usr/bin/env python3
"""Fixed, leakage-safe train/dev/test split for release v0.1 (ESWC resource plan, section 4).

  python scripts/make_splits.py --name working-a

Unit of splitting: a *component*. Two mentions are in the same component when
they are in the same article, or form a candidate pair (any label), or form a
blocked pair that was sent to the independent annotators, or form any other
pair that already has a label. Every component goes
wholly into one split. So no article, no candidate or annotated pair, and no
event cluster (clusters are built only from labelled pairs) can cross splits,
whatever label a pair gets now or after the independent annotation.

Assignment (--mode):
  balanced (default)  components, largest first (ties by a hash of their first
                      mention id), each go to the split furthest below its target
                      share (--ratios, default 70/15/15) of mentions, Hindi mentions,
                      candidate pairs, multi-mention and cross-article clusters. (Not SAME_EVENT pairs:
                      one cluster of n mentions gives n(n-1)/2 of them, so a single
                      9-mention event would dominate.)
  temporal            components ordered by first bulletin date, cut by mention
                      count. Candidate pairs chain mentions over up to ~17 days, so
                      date ranges of the splits overlap, and the latest bulletins
                      hold few pairs (39 test pairs for Working A + liquor).
SAME_EVENT counts use the current labels; only the balance depends on them, never
the leakage guarantee.

Writes validation/splits-NAME-v0.1/ (ids and counts only, safe to commit):
    split_mentions.csv   mention_id, article_id, component, split
    split_pairs.csv      pair_id, origin, split          (candidate + annotated blocked)
    split_clusters.csv   cluster_id, anchor_mention, split
    split_report.json    counts per split and the leakage checks
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "make_annotation_package", Path(__file__).resolve().parent / "make_annotation_package.py")
pkgmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pkgmod)
cm = pkgmod.cm

SPLITS = ("train", "dev", "test")


class DSU:
    """Disjoint-set union over mention ids; the smallest id becomes the root."""
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def components(mention_ids, edges):
    d = DSU(mention_ids)
    for a, b in edges:
        d.union(a, b)
    groups = defaultdict(list)
    for m in mention_ids:
        groups[d.find(m)].append(m)
    return list(groups.values())


def assign(comps: list[list[str]], date_of: dict, ratios: tuple[float, float, float]) -> dict[str, str]:
    """mention_id -> split. Components in (first date, first id) order, cut by mention count."""
    comps = sorted(comps, key=lambda c: (min(date_of[m] for m in c), min(c)))
    total = sum(len(c) for c in comps)
    cut1, cut2 = ratios[0] * total, (ratios[0] + ratios[1]) * total
    out, seen = {}, 0
    for c in comps:
        split = "train" if seen < cut1 else "dev" if seen < cut2 else "test"
        for m in c:
            out[m] = split
        seen += len(c)
    return out


BALANCE = ("mentions", "hindi", "pairs", "multi_mention_clusters", "cross_article_clusters")


def balanced(comps: list[list[str]], stats: dict[int, Counter], ratios) -> dict[str, str]:
    """Greedy: largest component first, to the split with the largest weighted deficit."""
    totals = Counter()
    for c in stats.values():
        totals.update(c)
    target = {s: {t: r * totals[t] for t in BALANCE} for s, r in zip(SPLITS, ratios)}
    have = {s: Counter() for s in SPLITS}
    order = sorted(range(len(comps)), key=lambda i: (-len(comps[i]),
                                                      hashlib.sha1(min(comps[i]).encode()).hexdigest()))
    out = {}
    for i in order:
        c = stats[i]

        def gain(s):
            return sum(c[t] / max(totals[t], 1) * (target[s][t] - have[s][t]) / max(target[s][t], 1e-9)
                       for t in BALANCE)
        best = max(SPLITS, key=lambda s: (gain(s), -SPLITS.index(s)))
        have[best].update(c)
        for m in comps[i]:
            out[m] = best
    return out


def crossing(pairs, split_of) -> int:
    return sum(split_of[a] != split_of[b] for a, b in pairs)


def build(args) -> int:
    """Build the leakage-free train / dev / test split and write it to validation/.

    Mentions are joined when they share an article, a candidate pair, an annotated blocked
    pair or any labelled pair; each connected group goes whole into one split. Groups are
    placed largest first into the split furthest below its target share. The function
    stops if any article, pair or cluster crosses splits.
    """
    coref_dir = args.out_dir / args.name
    inputs = json.loads((coref_dir / "inputs.json").read_text(encoding="utf-8"))
    cfg = cm.load_config(args.config)
    runs = [cm._ROOT / p for p in inputs["run_paths"]]
    mentions, _ = cm.load_mentions(runs, cfg)
    by_id = {m["mention_id"]: m for m in mentions}
    pairs = cm.read_jsonl(coref_dir / "coreference_pairs.jsonl")
    clusters = cm.read_jsonl(coref_dir / "event_clusters.jsonl")
    labels = cm.all_labels(coref_dir)

    blocked = []
    key_path = args.package_root / f"{args.name}-v0.1" / "key_pairs.csv"
    if key_path.is_file():
        blocked = [(r["mention_a"], r["mention_b"], r["pair_id"]) for r in pkgmod_read(key_path)
                   if r["origin"] == "blocked"]
    elif not args.no_annotation_package:
        raise SystemExit(f"ERROR: {key_path} not found. Build the annotation package first, so blocked pairs "
                         "sent to annotators stay inside one split, or pass --no-annotation-package")

    by_article = defaultdict(list)
    for m in mentions:
        by_article[m["article_id"]].append(m["mention_id"])
    edges = [(ms[0], x) for ms in by_article.values() for x in ms[1:]]
    edges += [(p["mention_a"], p["mention_b"]) for p in pairs]
    edges += [(a, b) for a, b, _ in blocked]
    edges += [(c["mention_ids"][0], x) for c in clusters for x in c["mention_ids"][1:]]
    # any other labelled pair (e.g. blocked pairs of the earlier review sample)
    labelled_other = sorted(set(labels) - {p["pair_id"] for p in pairs} - {pid for _, _, pid in blocked})
    edges += [tuple(pid.split("__")) for pid in labelled_other]

    comps = components(list(by_id), edges)
    comp_of = {m: i for i, c in enumerate(sorted(comps, key=lambda c: min(c))) for m in c}
    date_of = {m["mention_id"]: m["bulletin_date"] for m in mentions}
    if args.mode == "temporal":
        split_of = assign(comps, date_of, tuple(args.ratios))
    else:
        stats = {}
        cl_by_m = {c["mention_ids"][0]: c for c in clusters}
        pairs_by_m = Counter(p["mention_a"] for p in pairs)
        same_by_m = Counter(p["mention_a"] for p in pairs if labels.get(p["pair_id"], {}).get("label") == "SAME_EVENT")
        for i, c in enumerate(comps):
            stats[i] = Counter({
                "mentions": len(c),
                "hindi": sum(pkgmod.is_hindi(by_id[m]) for m in c),
                "pairs": sum(pairs_by_m[m] for m in c),
                "same_pairs": sum(same_by_m[m] for m in c),
                "multi_mention_clusters": sum(cl_by_m[m]["size"] > 1 for m in c if m in cl_by_m),
                "cross_article_clusters": sum(len(cl_by_m[m]["article_ids"]) > 1 for m in c if m in cl_by_m)})
        split_of = balanced(comps, stats, tuple(args.ratios))

    # ---- leakage checks
    checks = {
        "articles_in_more_than_one_split": sum(len({split_of[x] for x in ms}) > 1 for ms in by_article.values()),
        "candidate_pairs_crossing": crossing([(p["mention_a"], p["mention_b"]) for p in pairs], split_of),
        "annotated_blocked_pairs_crossing": crossing([(a, b) for a, b, _ in blocked], split_of),
        "other_labelled_pairs_crossing": crossing([tuple(pid.split("__")) for pid in labelled_other], split_of),
        "clusters_crossing": sum(len({split_of[x] for x in c["mention_ids"]}) > 1 for c in clusters),
    }
    if any(checks.values()):
        raise SystemExit(f"ERROR: leakage: {checks}")

    # ---- report
    def lang(mid):
        return "hi" if pkgmod.is_hindi(by_id[mid]) else "en"

    rep = {"name": args.name, "mode": args.mode, "ratios": args.ratios, "components": len(comps),
           "largest_component_mentions": max(len(c) for c in comps),
           "leakage_checks": checks, "label_note": "pair labels are the current (not yet independent) labels",
           "splits": {}}
    for s in SPLITS:
        ms = [m for m in by_id if split_of[m] == s]
        cs = [c for c in clusters if split_of[c["mention_ids"][0]] == s]
        ps = [p for p in pairs if split_of[p["mention_a"]] == s]
        dates = sorted(date_of[m] for m in ms)
        rep["splits"][s] = {
            "mentions": len(ms),
            "articles": len({by_id[m]["article_id"] for m in ms}),
            "bulletin_dates": [dates[0], dates[-1]] if dates else None,
            "bulletins": len(set(dates)),
            "event_types": dict(Counter(by_id[m]["event_type"] for m in ms).most_common()),
            "language": dict(Counter(lang(m) for m in ms)),
            "clusters": len(cs),
            "multi_mention_clusters": sum(c["size"] > 1 for c in cs),
            "cross_article_clusters": sum(len(c["article_ids"]) > 1 for c in cs),
            "candidate_pairs": len(ps),
            "candidate_pair_labels": dict(Counter(labels.get(p["pair_id"], {}).get("label", "UNLABELLED")
                                                  for p in ps)),
            "annotated_blocked_pairs": sum(split_of[a] == s for a, _, _ in blocked),
        }
    # a date shared by two splits is fine (components differ) but worth reporting
    rep["bulletin_dates_in_two_splits"] = sorted(
        d for d in set(date_of.values()) if len({split_of[m] for m in by_id if date_of[m] == d}) > 1)

    out = args.bundle_dir / f"splits-{args.name}-v0.1"
    out.mkdir(parents=True, exist_ok=True)
    pkgmod.write_csv(out / "split_mentions.csv",
                     [{"mention_id": m, "article_id": by_id[m]["article_id"], "component": f"G{comp_of[m]:04d}",
                       "split": split_of[m]} for m in sorted(by_id)],
                     ["mention_id", "article_id", "component", "split"])
    pkgmod.write_csv(out / "split_pairs.csv",
                     sorted([{"pair_id": p["pair_id"], "origin": "candidate", "split": split_of[p["mention_a"]]}
                             for p in pairs]
                            + [{"pair_id": pid, "origin": "annotated_blocked", "split": split_of[a]}
                               for a, _, pid in blocked], key=lambda r: r["pair_id"]),
                     ["pair_id", "origin", "split"])
    pkgmod.write_csv(out / "split_clusters.csv",
                     [{"cluster_id": c["cluster_id"], "anchor_mention": min(c["mention_ids"]),
                       "split": split_of[c["mention_ids"][0]]} for c in clusters],
                     ["cluster_id", "anchor_mention", "split"])
    rep["files_sha256"] = {f: pkgmod.sha256(out / f) for f in
                           ("split_mentions.csv", "split_pairs.csv", "split_clusters.csv")}
    rep["inputs_sha256"] = {"coreference_pairs.jsonl": pkgmod.sha256(coref_dir / "coreference_pairs.jsonl"),
                            "event_clusters.jsonl": pkgmod.sha256(coref_dir / "event_clusters.jsonl")}
    (out / "split_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {out}")
    print(f"  components {len(comps)} (largest {rep['largest_component_mentions']} mentions); leakage {checks}")
    for s in SPLITS:
        x = rep["splits"][s]
        print(f"  {s:<5} {x['mentions']:>5} mentions {x['articles']:>5} articles  {x['bulletin_dates']}  "
              f"clusters {x['clusters']} (multi {x['multi_mention_clusters']}, cross-article "
              f"{x['cross_article_clusters']})  pairs {x['candidate_pairs']} {x['candidate_pair_labels']}")
    return 0


def pkgmod_read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="working-a")
    p.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15], metavar=("TRAIN", "DEV", "TEST"))
    p.add_argument("--mode", choices=("balanced", "temporal"), default="balanced")
    p.add_argument("--config", type=Path, default=cm.DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, default=cm.DEFAULT_DIR / "coreference")
    p.add_argument("--package-root", type=Path, default=cm.DEFAULT_DIR / "annotation")
    p.add_argument("--bundle-dir", type=Path, default=cm._ROOT / "validation")
    p.add_argument("--no-annotation-package", action="store_true")
    a = p.parse_args(argv)
    if abs(sum(a.ratios) - 1) > 1e-9:
        p.error("ratios must sum to 1")
    return a


if __name__ == "__main__":
    sys.exit(build(parse_args()))
