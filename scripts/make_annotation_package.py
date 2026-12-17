#!/usr/bin/env python3
"""Blind files for the independent annotation of release v0.1 (ESWC resource plan, section 1).

The annotators must not see any earlier label (Claude's or a person's), the
system's suggestion, its score or the pair features. This script writes files
that contain only what an annotator needs to read, in a random order, under
opaque item ids (P0001, M001). The link from item id to pair or mention id is
kept in key_*.csv, which stays with the coordinator.

  python scripts/make_annotation_package.py --name working-a

Reads   coreference/NAME/coreference_pairs.jsonl and inputs.json (the 581 candidate
        pairs and the runs they came from), the runs' accepted_mentions.jsonl and
        articles.jsonl.
Writes  annotation/NAME-v0.1/ (under data/, never committed: it holds article text)
          pairs_annotator_A.csv     every candidate pair + a stratified sample of
                                    blocked pairs, mixed and shuffled
          pairs_annotator_B.csv     a stratified overlapping subset, in another order
          mentions_sample.csv       a stratified sample of extracted event mentions
          articles.csv              article text for the items above (for context)
          key_pairs.csv             item id -> pair id, origin, stratum   (coordinator only)
          key_mentions.csv          item id -> mention id, stratum        (coordinator only)
          manifest.json             seed, counts, stratum sizes, SHA-256 of every file

Blocked pairs are pairs of the same event family within max_days_apart that
blocking dropped. They are sampled in four strata so the rate of missed links
can be estimated per stratum and scaled to the stratum size:
    same_article   same article, no substance/quantity conflict
    near_miss      different articles, no conflict, at least one shared signal
    conflict       substance or quantity conflict
    nothing_shared different articles, no conflict, no shared signal

Nothing here reads a label, so the files cannot leak one. The overlap subset is
stratified by the current label (read from the review CSVs) only to make it
representative; the label itself is not written anywhere in the package.

The choice is deterministic for a given --seed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "cluster_event_mentions", Path(__file__).resolve().parent / "cluster_event_mentions.py")
cm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cm)

PACKAGE_VERSION = 1
MAX_CELL = 30000   # Excel stops at 32,767 characters per cell

PAIR_SIDE = ["article_id", "bulletin_date", "headline", "source_url", "event_type", "event_trigger",
             "substance", "quantity", "unit", "location", "event_date", "agency", "evidence"]
PAIR_ANSWER = ["label", "reason", "annotator", "annotated_on"]
MENTION_SHOW = ["item_id", "article_id", "bulletin_date", "headline", "source_url", "evidence",
                "event_type", "event_trigger", "substance", "quantity", "unit", "location", "event_date", "agency"]
MENTION_FIELDS = ["event_type", "event_trigger", "substance", "quantity", "unit", "location", "event_date",
                  "agency"]
MENTION_ANSWER = (["is_event"] + [f"{f}_ok" for f in MENTION_FIELDS]
                  + ["corrections", "reason", "annotator", "annotated_on"])

BLOCKED_STRATA = ("same_article", "near_miss", "conflict", "nothing_shared")


# --------------------------------------------------------------------------- helpers

def text(v) -> str:
    return cm.as_text(v).replace("\r", " ").strip()


def clip(s: str) -> str:
    return s if len(s) <= MAX_CELL else s[:MAX_CELL - 20] + " [...cut...]"


def is_hindi(m: dict) -> bool:
    t = (m.get("evidence_text") or "") + text(m.get("event_trigger"))
    return any("ऀ" <= ch <= "ॿ" for ch in t)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row_hash(row: dict, cols: list[str]) -> str:
    """Hash of what the annotator was shown, to detect edited content later."""
    return hashlib.sha256("\x1f".join(str(row.get(c, "")) for c in cols).encode("utf-8")).hexdigest()[:16]


def write_csv(path: Path, rows: list[dict], cols: list[str]) -> None:
    # utf-8-sig so Excel shows Hindi correctly
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def allocate(sizes: dict[str, int], total: int, minimum: int) -> dict[str, int]:
    """Split total over strata in proportion to their size (largest remainder),
    with at least `minimum` per stratum (or the whole stratum if smaller)."""
    sizes = {k: v for k, v in sizes.items() if v > 0}
    total = min(total, sum(sizes.values()))
    alloc = {k: min(v, minimum) for k, v in sizes.items()}
    left = total - sum(alloc.values())
    if left <= 0:
        return alloc
    room = {k: sizes[k] - alloc[k] for k in sizes}
    pool = sum(room.values())
    exact = {k: left * room[k] / pool for k in sizes}
    for k in sizes:
        alloc[k] += min(room[k], int(exact[k]))
    order = sorted(sizes, key=lambda k: (-(exact[k] - int(exact[k])), k))
    while sum(alloc.values()) < total:
        for k in order:
            if sum(alloc.values()) < total and alloc[k] < sizes[k]:
                alloc[k] += 1
    return alloc


# --------------------------------------------------------------------------- blocked pairs

def blocked_pairs(mentions: list[dict], cfg: dict) -> dict[str, list[tuple[str, str]]]:
    """Every pair compared by blocking but not made a candidate, by stratum.
    Mirrors cm.candidate_pairs (same pool, same order, same tests)."""
    out = defaultdict(list)
    pool = sorted((m for m in mentions if not m["_aggregate"]), key=lambda m: (m["_date"], m["mention_id"]))
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            if (b["_date"] - a["_date"]).days > cfg["max_days_apart"]:
                break
            if a["_family"] != b["_family"]:
                continue
            f = cm.features(a, b)
            if cm.is_candidate(f, cfg):
                continue
            if "conflict" in (f["substance"], f["quantity"]):
                stratum = "conflict"
            elif f["same_article"]:
                stratum = "same_article"
            elif cm.shared_signals(f) >= 1:
                stratum = "near_miss"
            else:
                stratum = "nothing_shared"
            out[stratum].append(tuple(sorted((a["mention_id"], b["mention_id"]))))
    return out


# --------------------------------------------------------------------------- building

def side(m: dict, articles: dict, prefix: str) -> dict:
    a = m["arguments"]
    art = articles.get(m["article_id"], {})
    vals = {"article_id": m["article_id"], "bulletin_date": m["bulletin_date"],
            "headline": text(art.get("headline")), "source_url": text(m.get("source_url")),
            "event_type": m["event_type"], "event_trigger": text(m.get("event_trigger")),
            "substance": text(a.get("substance")), "quantity": text(a.get("quantity")),
            "unit": text(a.get("unit")), "location": text(a.get("location")),
            "event_date": text(a.get("date")), "agency": text(a.get("agency")), "evidence": clip(text(m.get("evidence_text")))}
    return {f"{prefix}_{k}": v for k, v in vals.items()}


def build(args) -> int:
    """Build the blind independent-annotation package (files under data/, never committed).

    Items are all candidate pairs plus a stratified sample of blocked pairs, shuffled with
    a fixed seed and given opaque ids. Annotator A gets all items, annotator B a stratified
    overlap subset, plus a stratified mention sample for extraction quality. The keys and
    a manifest with counts and SHA-256 hashes are written separately. Stops if the inputs
    changed since the pairs were made.
    """
    coref_dir = args.out_dir / args.name
    inputs = json.loads((coref_dir / "inputs.json").read_text(encoding="utf-8"))
    cfg = cm.load_config(args.config)
    if cfg.get("config_version") != inputs.get("config_version"):
        raise SystemExit(f"ERROR: config version {cfg.get('config_version')} differs from the one the "
                         f"pairs were made with ({inputs.get('config_version')})")
    runs = [cm._ROOT / p for p in inputs["run_paths"]]
    mentions, _ = cm.load_mentions(runs, cfg)
    by_id = {m["mention_id"]: m for m in mentions}
    if len(mentions) != inputs["mentions"]:
        raise SystemExit(f"ERROR: {len(mentions)} mentions now, {inputs['mentions']} when the pairs were made")

    pairs = cm.read_jsonl(coref_dir / "coreference_pairs.jsonl")
    if len(pairs) != inputs["candidate_pairs"]:
        raise SystemExit(f"ERROR: {len(pairs)} pairs in coreference_pairs.jsonl, inputs.json says "
                         f"{inputs['candidate_pairs']}")
    labels = cm.all_labels(coref_dir)   # used only to stratify the overlap subset

    rng = random.Random(args.seed)

    # ---- items: all candidates + blocked sample
    items = []
    for p in pairs:
        f = p["features"]
        lab = labels.get(p["pair_id"], {}).get("label", "UNLABELLED")
        items.append({"pair_id": p["pair_id"], "mention_a": p["mention_a"], "mention_b": p["mention_b"],
                      "origin": "candidate",
                      "stratum": f"candidate_{lab.lower()}_{'same' if f['same_article'] else 'cross'}_article"})
    blocked = blocked_pairs(mentions, cfg)
    want = {"same_article": args.blocked_same_article, "near_miss": args.blocked_near_miss,
            "conflict": args.blocked_conflict, "nothing_shared": args.blocked_nothing_shared}
    blocked_sizes = {s: len(blocked.get(s, [])) for s in BLOCKED_STRATA}
    expected = inputs["blocked_conflict"] + inputs["blocked_same_article"] + inputs["blocked_weak"]
    if sum(blocked_sizes.values()) != expected:
        raise SystemExit(f"ERROR: {sum(blocked_sizes.values())} blocked pairs now, {expected} in inputs.json")
    for s in BLOCKED_STRATA:
        pop = sorted(blocked.get(s, []))
        for a, b in rng.sample(pop, min(want[s], len(pop))):
            items.append({"pair_id": f"{a}__{b}", "mention_a": a, "mention_b": b,
                          "origin": "blocked", "stratum": f"blocked_{s}"})

    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it["item_id"] = f"P{i:04d}"

    # ---- overlap subset for annotator B
    by_stratum = defaultdict(list)
    for it in items:
        by_stratum[it["stratum"]].append(it)
    alloc = allocate({k: len(v) for k, v in by_stratum.items()}, args.overlap, args.overlap_min)
    overlap = set()
    for k, n in alloc.items():
        overlap.update(it["item_id"] for it in rng.sample(sorted(by_stratum[k], key=lambda x: x["item_id"]), n))
    for it in items:
        it["in_overlap"] = it["item_id"] in overlap

    # ---- mention sample
    def m_stratum(m):
        return f"{m['event_type']}_{'hi' if is_hindi(m) else 'en'}"
    m_by = defaultdict(list)
    for m in sorted(mentions, key=lambda m: m["mention_id"]):
        m_by[m_stratum(m)].append(m)
    m_alloc = allocate({k: len(v) for k, v in m_by.items()}, args.mentions, args.mentions_min)
    m_items = []
    for k, n in sorted(m_alloc.items()):
        for m in rng.sample(m_by[k], n):
            m_items.append({"mention_id": m["mention_id"], "stratum": k})
    rng.shuffle(m_items)
    for i, it in enumerate(m_items, 1):
        it["item_id"] = f"M{i:03d}"

    # ---- files
    articles = {}
    with args.articles.open(encoding="utf-8") as fh:
        for line in fh:
            a = json.loads(line)
            articles[a["article_id"]] = a

    pkg = args.package_root / f"{args.name}-v0.1"
    if pkg.exists() and any(pkg.iterdir()) and not args.force:
        raise SystemExit(f"ERROR: {pkg} already exists. Annotators may already have these files; "
                         "use --force only if nobody has started")
    pkg.mkdir(parents=True, exist_ok=True)

    side_cols = [f"{p}_{c}" for p in ("a", "b") for c in PAIR_SIDE]
    pair_cols = ["item_id"] + side_cols + PAIR_ANSWER
    rows = []
    for it in items:
        r = {"item_id": it["item_id"]}
        r.update(side(by_id[it["mention_a"]], articles, "a"))
        r.update(side(by_id[it["mention_b"]], articles, "b"))
        it["content_hash"] = row_hash(r, side_cols)
        rows.append(r)
    write_csv(pkg / "pairs_annotator_A.csv", rows, pair_cols)
    rows_b = [r for r in rows if r["item_id"] in overlap]
    random.Random(args.seed + 1).shuffle(rows_b)
    write_csv(pkg / "pairs_annotator_B.csv", rows_b, pair_cols)

    m_rows = []
    for it in m_items:
        m = by_id[it["mention_id"]]
        s = side(m, articles, "x")
        r = {"item_id": it["item_id"], **{k[2:]: v for k, v in s.items()}}
        it["content_hash"] = row_hash(r, MENTION_SHOW)
        m_rows.append(r)
    write_csv(pkg / "mentions_sample.csv", m_rows, MENTION_SHOW + MENTION_ANSWER)

    used_articles = sorted({by_id[it[k]]["article_id"] for it in items for k in ("mention_a", "mention_b")}
                           | {by_id[it["mention_id"]]["article_id"] for it in m_items})
    write_csv(pkg / "articles.csv",
              [{"article_id": a, "bulletin_date": articles.get(a, {}).get("bulletin_date", ""),
                "headline": text(articles.get(a, {}).get("headline")),
                "source_url": text(articles.get(a, {}).get("source_url")),
                "text": clip(text(articles.get(a, {}).get("text")))} for a in used_articles],
              ["article_id", "bulletin_date", "headline", "source_url", "text"])

    write_csv(pkg / "key_pairs.csv", sorted(items, key=lambda x: x["item_id"]),
              ["item_id", "pair_id", "mention_a", "mention_b", "origin", "stratum", "in_overlap", "content_hash"])
    write_csv(pkg / "key_mentions.csv", sorted(m_items, key=lambda x: x["item_id"]),
              ["item_id", "mention_id", "stratum", "content_hash"])

    files = ["pairs_annotator_A.csv", "pairs_annotator_B.csv", "mentions_sample.csv", "articles.csv",
             "key_pairs.csv", "key_mentions.csv"]
    manifest = {
        "package_version": PACKAGE_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "coreference_name": args.name, "seed": args.seed,
        "config_version": cfg.get("config_version"),
        "mentions_total": len(mentions),
        "pair_items": len(items),
        "candidate_pairs": sum(it["origin"] == "candidate" for it in items),
        "blocked_pairs_sampled": dict(Counter(it["stratum"] for it in items if it["origin"] == "blocked")),
        "blocked_population": blocked_sizes,
        "overlap_items": len(overlap),
        "overlap_by_stratum": alloc,
        "pair_strata": {k: len(v) for k, v in sorted(by_stratum.items())},
        "mention_items": len(m_items),
        "mention_population": {k: len(v) for k, v in sorted(m_by.items())},
        "mention_sample": dict(sorted(m_alloc.items())),
        "inputs_sha256": {
            "coreference_pairs.jsonl": sha256(coref_dir / "coreference_pairs.jsonl"),
            "articles.jsonl": sha256(args.articles),
            **{f"{r.name}/accepted_mentions.jsonl": sha256(r / "accepted_mentions.jsonl") for r in runs}},
        "files_sha256": {f: sha256(pkg / f) for f in files},
        "share_with_annotators": ["pairs_annotator_A.csv (annotator A)", "pairs_annotator_B.csv (annotator B)",
                                  "mentions_sample.csv", "articles.csv", "annotation/GUIDELINES.md"],
        "do_not_share": ["key_pairs.csv", "key_mentions.csv", "manifest.json",
                         "anything under data/processed/ncb_bulletins/coreference/"],
    }
    (pkg / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {pkg}")
    print(f"  pair items        {len(items)}  ({manifest['candidate_pairs']} candidates + "
          f"{len(items) - manifest['candidate_pairs']} blocked)")
    for s in BLOCKED_STRATA:
        print(f"    blocked {s:<15} {manifest['blocked_pairs_sampled'].get('blocked_' + s, 0):>4} "
              f"of {blocked_sizes[s]}")
    print(f"  annotator B       {len(overlap)} overlapping items")
    print(f"  mention sample    {len(m_items)} of {len(mentions)}")
    print("Share with annotators only: pairs_annotator_A/B.csv, mentions_sample.csv, articles.csv, GUIDELINES.md")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="working-a", help="coreference output folder (default working-a)")
    p.add_argument("--config", type=Path, default=cm.DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, default=cm.DEFAULT_DIR / "coreference")
    p.add_argument("--articles", type=Path, default=cm.DEFAULT_DIR / "articles.jsonl")
    p.add_argument("--package-root", type=Path, default=cm.DEFAULT_DIR / "annotation")
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--blocked-same-article", type=int, default=40)
    p.add_argument("--blocked-near-miss", type=int, default=60)
    p.add_argument("--blocked-conflict", type=int, default=30)
    p.add_argument("--blocked-nothing-shared", type=int, default=20)
    p.add_argument("--overlap", type=int, default=200, help="items for annotator B (default 200)")
    p.add_argument("--overlap-min", type=int, default=5, help="minimum per stratum in the overlap")
    p.add_argument("--mentions", type=int, default=150, help="mention sample size (default 150)")
    p.add_argument("--mentions-min", type=int, default=5, help="minimum per stratum in the mention sample")
    p.add_argument("--force", action="store_true", help="overwrite an existing package")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(build(parse_args()))
