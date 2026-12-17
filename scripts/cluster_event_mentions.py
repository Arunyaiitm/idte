#!/usr/bin/env python3
"""Group extracted event mentions that refer to the same real-world event (issue #4).

Pipeline:  accepted mentions -> candidate pairs -> same-event scoring
           -> manual verification -> event clusters

One raid is often reported more than once: by two papers in two bulletins, in
Hindi and in English, or twice in one article. This script finds such
duplicates. It does not create canonical events or KG triples.

Two commands, run one after the other:

  pairs RUN [RUN ...] --name NAME
      Reads accepted_mentions.jsonl from each run (checked by
      check_event_mentions.py), makes candidate pairs, scores them and writes
          coreference/NAME/coreference_pairs.jsonl   every pair: features, score, label
          coreference/NAME/coreference_review.csv    the same pairs, for manual labelling
      Labels already in coreference_review.csv are kept when this is rerun.

  sample --name NAME [--per-stratum N]
      Writes coreference/NAME/review_sample.csv: a small stratified sample for
      manual verification, N pairs from each of
          likely_match      suggested SAME_EVENT
          borderline        suggested UNCERTAIN
          likely_non_match  suggested DIFFERENT_EVENT
          blocked           compared but dropped by blocking although they share
                            a substance, quantity, place or URL (to find missed matches)
      Same-article and cross-article pairs alternate in each stratum. The
      choice is deterministic (ordered by a hash of the pair ID). Labels already
      in the sample are kept when it is rerun.

  review --name NAME
      Writes coreference/NAME/final_review.csv for the final manual check: every
      candidate pair whose current label is SAME_EVENT (it creates a cluster
      link) or UNCERTAIN (it may be a missed link). label, labelled_by and note
      are left for the reviewer (a person's name in labelled_by); claude_label,
      claude_note and earlier_manual_label show what is already known. Labels
      already in final_review.csv are kept when it is rerun.

  clusters --name NAME [--provisional] [--human-only]
      Reads the labels from coreference_review.csv, review_sample.csv and
      final_review.csv (a label there replaces any earlier one), joins
      mentions linked by SAME_EVENT into clusters and writes
          coreference/NAME/event_clusters.jsonl      one line per cluster, with provenance
          coreference/NAME/coreference_report.md     counts, example clusters, false and missed matches
          coreference/NAME/coreference_report.json   the counts
      Only labelled pairs link mentions. --provisional also uses the suggested
      label of pairs not yet labelled; those links are marked "suggested".
      A SAME_EVENT label on a blocked pair (from the sample) also links.

      Who labelled a pair is the labelled_by column: empty or a person's name
      gives label_source "manual"; "claude" gives label_source "claude" (a
      model's judgement, not human-verified). --human-only ignores those.

  bundle --name NAME
      Writes validation/coreference-NAME/ for the repository: the reports,
      pairs.csv and clusters.jsonl without evidence text, and SHA256SUMS of
      them and of the full local outputs (which stay under data/).

Candidate pairs (blocking): same event family (config), bulletin dates at most
max_days_apart apart, no substance or quantity conflict, and at least two of:
same substance, same quantity, overlapping location, same source URL.
Inside one article (roundups list several raids) only a pair with the same
substance AND the same quantity, and no different location, is a candidate:
a seizure listed twice.

Mentions listing several substances or quantities ("liquor, ganja, smack")
summarise other mentions; they are kept as their own cluster and not paired,
so they cannot chain separate seizures together.

Labels: SAME_EVENT, DIFFERENT_EVENT, UNCERTAIN (UNCERTAIN does not link).
Settings: config/coreference.yaml.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import yaml

_IN_CONTAINER = Path("/app").is_dir()
_ROOT = Path("/app") if _IN_CONTAINER else Path(__file__).resolve().parent.parent
DEFAULT_DIR = _ROOT / "data" / "processed" / "ncb_bulletins"
DEFAULT_CONFIG = _ROOT / "config" / "coreference.yaml"

LABELS = ("SAME_EVENT", "DIFFERENT_EVENT", "UNCERTAIN")

# Unit conversion is shared with the checks so both stages agree on "same quantity".
_spec = importlib.util.spec_from_file_location(
    "check_event_mentions", Path(__file__).resolve().parent / "check_event_mentions.py")
checks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(checks)


# --------------------------------------------------------------------------- config

def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_family_of"] = {t: fam for fam, types in cfg["families"].items() for t in types}
    cfg["_substances"] = {k: [re.compile(p, re.I) for p in pats] for k, pats in cfg["substances"].items()}
    cfg["_stopwords"] = {str(w).lower() for w in cfg["stopwords"]}
    return cfg


# --------------------------------------------------------------------------- normalising

def as_text(value) -> str:
    if isinstance(value, list):
        return " ".join(str(v) for v in value)
    return "" if value is None else str(value)


def is_aggregate(m: dict) -> bool:
    """A mention that lists several substances or quantities."""
    a = m["arguments"]
    return any(isinstance(a.get(k), list) and len(a[k]) > 1 for k in ("substance", "quantity"))


def substance_keys(value, cfg: dict) -> frozenset[str]:
    text = as_text(value).lower()
    return frozenset(k for k, pats in cfg["_substances"].items() if any(p.search(text) for p in pats))


def tokens(value, cfg: dict) -> frozenset[str]:
    parts = re.split(r"[\s,.;:|()\[\]\-/'\"।]+", as_text(value).lower())
    return frozenset(t for t in parts if len(t) > 1 and not t.isdigit() and t not in cfg["_stopwords"])


def trigrams(text: str) -> frozenset[str]:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    return frozenset(t[i:i + 3] for i in range(len(t) - 2))


def jaccard(a: frozenset, b: frozenset) -> float | None:
    if not a or not b:
        return None
    return len(a & b) / len(a | b)


def mention_quantities(m: dict) -> list[tuple[str, float]]:
    a = m["arguments"]
    return checks.mention_amounts({"quantity": as_text(a.get("quantity")), "unit": as_text(a.get("unit"))})


def prepare(m: dict, cfg: dict) -> dict:
    """Mention plus the normalised values the comparison needs (keys start with _)."""
    a = m["arguments"]
    m = dict(m)
    m["_family"] = cfg["_family_of"].get(m["event_type"], m["event_type"])
    m["_date"] = date.fromisoformat(m["bulletin_date"])
    m["_aggregate"] = is_aggregate(m)
    m["_substances"] = substance_keys(a.get("substance"), cfg)
    m["_quantities"] = mention_quantities(m)
    m["_location"] = tokens(a.get("location"), cfg)
    m["_agency"] = tokens(a.get("agency"), cfg)
    m["_text"] = trigrams(m.get("evidence_text") or m.get("event_trigger") or "")
    m["_url"] = (m.get("source_url") or "").strip().lower()
    return m


# --------------------------------------------------------------------------- comparing

def compare_substance(a: dict, b: dict) -> str:
    if not a["_substances"] or not b["_substances"]:
        return "missing"
    return "match" if a["_substances"] & b["_substances"] else "conflict"


def compare_quantity(a: dict, b: dict) -> str:
    """match: some amount agrees within 5% after unit conversion; conflict: both
    give an amount of the same kind (weight, volume, count) and none agrees."""
    qa, qb = a["_quantities"], b["_quantities"]
    shared = {d for d, _ in qa} & {d for d, _ in qb}
    if not shared:
        return "missing"
    if any(checks.close(x, y) for d, x in qa for e, y in qb if d == e):
        return "match"
    return "conflict"


def features(a: dict, b: dict) -> dict:
    """Compute the pair features of mentions a and b.

    Same article / URL, days between bulletin dates, substance and quantity state
    (match / missing / conflict), word overlap (Jaccard) of location and agency
    (None if a side is empty) and character-trigram overlap of the evidence text.
    """
    loc, agency = jaccard(a["_location"], b["_location"]), jaccard(a["_agency"], b["_agency"])
    return {
        "same_article": a["article_id"] == b["article_id"],
        "same_url": bool(a["_url"]) and a["_url"] == b["_url"],
        "days_apart": abs((a["_date"] - b["_date"]).days),
        "substance": compare_substance(a, b),
        "quantity": compare_quantity(a, b),
        "location_overlap": None if loc is None else round(loc, 3),
        "agency_overlap": None if agency is None else round(agency, 3),
        "text_similarity": round(jaccard(a["_text"], b["_text"]) or 0.0, 3),
    }


def is_candidate(f: dict, cfg: dict) -> bool:
    """Blocking rule: True if the pair should be scored and labelled.

    A pair is dropped when the dates are too far apart or substance / quantity conflict.
    Inside one article it needs a repeated substance AND quantity at a place that does
    not differ; across articles it needs at least two shared signals among substance,
    quantity, place overlap and URL.
    """
    if f["days_apart"] > cfg["max_days_apart"]:
        return False
    if "conflict" in (f["substance"], f["quantity"]):
        return False
    if f["same_article"]:
        # Roundup articles list several raids by the same police; inside one
        # article only a repeated substance AND quantity, at a place that does
        # not differ, is a duplicate ("4.10 ग्राम" in Mandi, "4 ग्राम" in Sangat).
        return (f["substance"] == "match" and f["quantity"] == "match"
                and f["location_overlap"] != 0)
    # Across articles one shared signal is too weak: "ganja" alone matches
    # seizures all over India within three days (full Working A: ~5,000 such
    # pairs). Two of substance, quantity, place, URL are required.
    signals = (f["substance"] == "match", f["quantity"] == "match",
               (f["location_overlap"] or 0) > 0, f["same_url"])
    return sum(signals) >= 2


def score(f: dict, cfg: dict) -> float:
    """Rule score in [0, 1]: weighted mean of the six features (weights in the config).

    Match = 1, missing = 0.5, conflict = 0 for substance and quantity; missing location or
    agency counts 0.5; the date feature falls linearly with the day gap. The same URL with
    similar text (the same story printed twice) scores at least 0.9.
    """
    level = {"match": 1.0, "missing": 0.5, "conflict": 0.0}
    values = {
        "substance": level[f["substance"]],
        "quantity": level[f["quantity"]],
        "location": 0.5 if f["location_overlap"] is None else f["location_overlap"],
        "agency": 0.5 if f["agency_overlap"] is None else f["agency_overlap"],
        "text": f["text_similarity"],
        "date": 1 - f["days_apart"] / (cfg["max_days_apart"] + 1),
    }
    w = cfg["weights"]
    s = sum(w[k] * v for k, v in values.items()) / sum(w.values())
    if f["same_url"] and f["text_similarity"] >= 0.5:
        s = max(s, 0.9)   # the same story printed in two bulletins
    return round(s, 3)


def suggest(f: dict, s: float, cfg: dict) -> str:
    if "conflict" in (f["substance"], f["quantity"]):
        return "DIFFERENT_EVENT"
    t = cfg["thresholds"]
    return "SAME_EVENT" if s >= t["same_event"] else "UNCERTAIN" if s >= t["uncertain"] else "DIFFERENT_EVENT"


def shared_signals(f: dict) -> int:
    return sum((f["substance"] == "match", f["quantity"] == "match",
                (f["location_overlap"] or 0) > 0, f["same_url"]))


def candidate_pairs(mentions: list[dict], cfg: dict, near_misses: list | None = None) -> tuple[list[dict], Counter]:
    """Score every pair of comparable mentions that passes blocking. If a list
    is given as near_misses, blocked pairs without a conflict that still share
    a substance, quantity, place or URL are appended to it."""
    stats = Counter()
    pool = sorted((m for m in mentions if not m["_aggregate"]), key=lambda m: (m["_date"], m["mention_id"]))
    pairs = []
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            if (b["_date"] - a["_date"]).days > cfg["max_days_apart"]:
                break
            if a["_family"] != b["_family"]:
                continue
            stats["compared"] += 1
            f = features(a, b)
            if not is_candidate(f, cfg):
                conflict = "conflict" in (f["substance"], f["quantity"])
                stats["blocked_conflict" if conflict
                      else "blocked_same_article" if f["same_article"] else "blocked_weak"] += 1
                if near_misses is not None and not conflict and shared_signals(f) >= 1:
                    x, y = sorted((a["mention_id"], b["mention_id"]))
                    near_misses.append({"pair_id": f"{x}__{y}", "mention_a": x, "mention_b": y,
                                        "event_family": a["_family"], "features": f, "score": score(f, cfg),
                                        "suggested_label": "BLOCKED", "label": None, "label_source": None})
                continue
            s = score(f, cfg)
            x, y = sorted((a["mention_id"], b["mention_id"]))
            pairs.append({"pair_id": f"{x}__{y}", "mention_a": x, "mention_b": y,
                          "event_family": a["_family"], "features": f, "score": s,
                          "suggested_label": suggest(f, s, cfg), "label": None, "label_source": None})
    pairs.sort(key=lambda p: (-p["score"], p["pair_id"]))
    return pairs, stats


# --------------------------------------------------------------------------- clustering

class UnionFind:
    """Union-find over mention ids; the smallest id becomes the root, so output is stable."""
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_clusters(mentions: list[dict], links: list[dict]) -> list[dict]:
    """Connected components of the SAME_EVENT links; every mention is in exactly one cluster."""
    by_id = {m["mention_id"]: m for m in mentions}
    uf = UnionFind(by_id)
    for p in links:
        uf.union(p["mention_a"], p["mention_b"])
    groups: dict[str, list[str]] = {}
    for mid in by_id:
        groups.setdefault(uf.find(mid), []).append(mid)

    clusters = []
    for members in groups.values():
        ms = sorted((by_id[i] for i in members), key=lambda m: (m["_date"], m["mention_id"]))
        member_set = set(members)
        own_links = [{"pair_id": p["pair_id"], "label_source": p["label_source"]}
                     for p in links if p["mention_a"] in member_set]
        warnings = []
        for i, a in enumerate(ms):   # links are transitive: check every pair inside the cluster
            for b in ms[i + 1:]:
                for field, how in (("substance", compare_substance(a, b)), ("quantity", compare_quantity(a, b))):
                    if how == "conflict":
                        warnings.append(f"{field}_conflict: {a['mention_id']} / {b['mention_id']}")
        clusters.append({
            "event_family": ms[0]["_family"],
            "size": len(ms),
            "event_types": sorted({m["event_type"] for m in ms}),
            "mention_ids": [m["mention_id"] for m in ms],
            "article_ids": sorted({m["article_id"] for m in ms}),
            "first_bulletin_date": ms[0]["bulletin_date"],
            "last_bulletin_date": ms[-1]["bulletin_date"],
            "aggregate": any(m["_aggregate"] for m in ms),
            "links": own_links,
            "warnings": warnings,
            "mentions": [provenance(m) for m in ms],
        })
    clusters.sort(key=lambda c: (c["first_bulletin_date"], c["mention_ids"][0]))
    for n, c in enumerate(clusters, 1):
        c["cluster_id"] = f"C{n:05d}"
    return [{"cluster_id": c.pop("cluster_id"), **c} for c in clusters]


def provenance(m: dict) -> dict:
    keep = ("mention_id", "run", "article_id", "source_file", "source_page", "bulletin_date",
            "source_url", "event_type", "arguments", "evidence_text", "evidence_source", "extractor")
    return {k: m.get(k) for k in keep}


# --------------------------------------------------------------------------- files

def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_mentions(runs: list[Path], cfg: dict) -> tuple[list[dict], dict]:
    """Accepted mentions of all runs. An article extracted in more than one run
    (working-a-50 is part of Working A) is taken from the first run only."""
    seen_articles: dict[str, str] = {}
    mentions, info = [], {"runs": [], "duplicate_articles_skipped": 0}
    for run in runs:
        path = run / "accepted_mentions.jsonl"
        if not path.is_file():
            raise SystemExit(f"ERROR: {path} not found; run check_event_mentions.py on {run.name} first")
        rows = read_jsonl(path)
        skipped = set()
        for m in rows:
            owner = seen_articles.setdefault(m["article_id"], run.name)
            if owner != run.name:
                skipped.add(m["article_id"])
                continue
            m["run"] = run.name
            mentions.append(prepare(m, cfg))
        info["runs"].append({"run": run.name, "accepted_mentions": len(rows),
                             "articles_already_in_earlier_run": len(skipped)})
        info["duplicate_articles_skipped"] += len(skipped)
    return mentions, info


REVIEW_FIELDS = ["pair_id", "label", "labelled_by", "note", "suggested_label", "score", "days_apart",
                 "substance", "quantity", "location_overlap", "text_similarity", "same_article"]
SIDE_FIELDS = ["mention_id", "bulletin_date", "event_type", "substance", "quantity", "unit",
               "location", "agency", "source_url", "evidence"]


def label_source(labelled_by: str) -> str:
    return "claude" if labelled_by.strip().lower() == "claude" else "manual"


def read_labels(path: Path) -> dict[str, dict]:
    """pair_id -> {label, note, labelled_by, source} from a review CSV; empty labels are skipped."""
    if not path.is_file():
        return {}
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            label = (row.get("label") or "").strip().upper()
            if label:
                if label not in LABELS:
                    raise SystemExit(f"ERROR: {path}: pair {row['pair_id']} has label {label!r}; "
                                     f"use one of {', '.join(LABELS)}")
                by = (row.get("labelled_by") or "").strip()
                labels[row["pair_id"]] = {"label": label, "note": row.get("note") or "",
                                          "labelled_by": by, "source": label_source(by)}
    return labels


LABEL_FILES = ("coreference_review.csv", "review_sample.csv", "final_review.csv")


def all_labels(out: Path) -> dict[str, dict]:
    """Labels from coreference_review.csv and review_sample.csv. A person's label
    (manual) replaces Claude's for the same pair; two labels of the same kind
    that disagree are an error. A label in final_review.csv (the final manual
    check) replaces both."""
    labels = read_labels(out / "coreference_review.csv")
    for pid, lab in read_labels(out / "review_sample.csv").items():
        old = labels.get(pid)
        if old is None or (old["source"] == "claude" and lab["source"] == "manual"):
            labels[pid] = lab
        elif old["source"] == lab["source"] and old["label"] != lab["label"]:
            raise SystemExit(f"ERROR: pair {pid} is {old['label']} in coreference_review.csv "
                             f"but {lab['label']} in review_sample.csv; make them agree")
    for pid, lab in read_labels(out / "final_review.csv").items():
        if lab["source"] == "claude":
            raise SystemExit(f"ERROR: final_review.csv is for a person's check; pair {pid} has labelled_by=claude")
        labels[pid] = lab
    return labels


def human_vs_claude(out: Path) -> dict:
    """How often a person's label agrees with Claude's on the same pair (either file)."""
    files = [read_labels(out / n) for n in LABEL_FILES]
    final = files[2]
    files[1] = {k: v for k, v in files[1].items() if k not in final}   # the final check supersedes the sample
    human = {k: v["label"] for f in files for k, v in f.items() if v["source"] == "manual"}
    claude = {k: v["label"] for f in files for k, v in f.items() if v["source"] == "claude"}
    # the claude label of a pair checked by a person may survive only in the other file
    both = sorted(set(human) & set(claude))
    return {"human_labelled_pairs": len(human),
            "human_checked_claude_labels": len(both),
            "human_agrees_with_claude": sum(human[k] == claude[k] for k in both)}


def write_review(path: Path, pairs: list[dict], by_id: dict, labels: dict, extra: dict | None = None) -> None:
    """extra: pair_id -> {column: value}, written after the label columns."""
    def side(m, prefix):
        a = m["arguments"]
        vals = [m["mention_id"], m["bulletin_date"], m["event_type"], as_text(a.get("substance")),
                as_text(a.get("quantity")), as_text(a.get("unit")), as_text(a.get("location")),
                as_text(a.get("agency")), m.get("source_url") or "", (m.get("evidence_text") or "")[:300]]
        return {f"{prefix}_{k}": v for k, v in zip(SIDE_FIELDS, vals)}

    lead = ["stratum"] if any("stratum" in p for p in pairs) else []
    extra = extra or {}
    more = list(next(iter(extra.values()), {}).keys())
    fields = lead + REVIEW_FIELDS[:4] + more + REVIEW_FIELDS[4:]
    with path.open("w", encoding="utf-8-sig", newline="") as fh:   # utf-8-sig: Excel shows Hindi
        w = csv.DictWriter(fh, fieldnames=fields + [f"{s}_{k}" for s in "ab" for k in SIDE_FIELDS])
        w.writeheader()
        for p in pairs:
            f = p["features"]
            lab = labels.get(p["pair_id"], {})
            w.writerow({**({"stratum": p["stratum"]} if lead else {}),
                        "pair_id": p["pair_id"], "label": lab.get("label", ""),
                        "labelled_by": lab.get("labelled_by", ""), "note": lab.get("note", ""),
                        **extra.get(p["pair_id"], {}),
                        "suggested_label": p["suggested_label"], "score": p["score"],
                        "days_apart": f["days_apart"], "substance": f["substance"], "quantity": f["quantity"],
                        "location_overlap": f["location_overlap"], "text_similarity": f["text_similarity"],
                        "same_article": f["same_article"],
                        **side(by_id[p["mention_a"]], "a"), **side(by_id[p["mention_b"]], "b")})


# --------------------------------------------------------------------------- commands

def cmd_pairs(args, cfg) -> int:
    """`pairs` command: load the checked runs, block and score all pairs, keep earlier labels.

    Writes coreference_pairs.jsonl, coreference_review.csv and inputs.json under
    coreference/<name>/. Labels already in coreference_review.csv are carried over; labels
    of pairs that are no longer candidates are reported.
    """
    runs = [r if r.is_dir() else args.runs_dir / r for r in args.runs]
    for r in runs:
        if not r.is_dir():
            print(f"ERROR: not a run directory: {r}", file=sys.stderr)
            return 1
    out = args.out_dir / args.name
    out.mkdir(parents=True, exist_ok=True)

    mentions, info = load_mentions(runs, cfg)
    pairs, stats = candidate_pairs(mentions, cfg)
    labels = read_labels(out / "coreference_review.csv")
    kept = 0
    for p in pairs:
        if p["pair_id"] in labels:
            p["label"], p["label_source"] = labels[p["pair_id"]]["label"], labels[p["pair_id"]]["source"]
            kept += 1
    lost = sorted(set(labels) - {p["pair_id"] for p in pairs})

    write_jsonl(out / "coreference_pairs.jsonl", pairs)
    by_id = {m["mention_id"]: m for m in mentions}
    write_review(out / "coreference_review.csv", pairs, by_id, labels)
    (out / "inputs.json").write_text(json.dumps({
        **info, "runs_dir": str(args.runs_dir), "run_paths": [str(r) for r in runs],
        "mentions": len(mentions), "aggregate_mentions": sum(m["_aggregate"] for m in mentions),
        "config": str(args.config), "config_version": cfg.get("config_version"),
        "pairs_compared": stats["compared"], "blocked_conflict": stats["blocked_conflict"],
        "blocked_same_article": stats["blocked_same_article"],
        "blocked_weak": stats["blocked_weak"], "candidate_pairs": len(pairs),
        "suggested": dict(Counter(p["suggested_label"] for p in pairs)),
        "labels_kept": kept, "labels_for_pairs_no_longer_generated": lost,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Mentions             {len(mentions)}  (from {', '.join(r.name for r in runs)})")
    print(f"  aggregate, not paired          {sum(m['_aggregate'] for m in mentions)}")
    print(f"  articles skipped (earlier run) {info['duplicate_articles_skipped']}")
    print(f"Pairs compared       {stats['compared']}")
    print(f"  blocked: conflict              {stats['blocked_conflict']}")
    print(f"  blocked: same article, not a repeat {stats['blocked_same_article']}")
    print(f"  blocked: nothing in common     {stats['blocked_weak']}")
    print(f"Candidate pairs      {len(pairs)}")
    for label, n in Counter(p["suggested_label"] for p in pairs).most_common():
        print(f"  suggested {label:20} {n}")
    print(f"Manual labels kept   {kept}" + (f"  ({len(lost)} for pairs no longer generated)" if lost else ""))
    print(f"\nLabel the 'label' column in {out / 'coreference_review.csv'}")
    print(f"or make a stratified sample:  python scripts/cluster_event_mentions.py sample --name {args.name}")
    print(f"then run:  python scripts/cluster_event_mentions.py clusters --name {args.name}")
    return 0


def stable_order(pid: str) -> str:
    return hashlib.sha1(pid.encode("utf-8")).hexdigest()


def pick(pairs: list[dict], n: int) -> list[dict]:
    """n pairs, same-article and cross-article alternating, in hash order (deterministic)."""
    groups = [sorted((p for p in pairs if p["features"]["same_article"] == sa), key=lambda p: stable_order(p["pair_id"]))
              for sa in (False, True)]
    chosen = []
    while len(chosen) < n and any(groups):
        for g in groups:
            if g and len(chosen) < n:
                chosen.append(g.pop(0))
    return chosen


STRATA = (("likely_match", "SAME_EVENT"), ("borderline", "UNCERTAIN"),
          ("likely_non_match", "DIFFERENT_EVENT"), ("blocked", "BLOCKED"))


def cmd_sample(args, cfg) -> int:
    """`sample` command: write review_sample.csv, a stratified sample for manual checking.

    Strata: likely match, borderline, likely non-match (by suggested label) and blocked
    near misses. The choice is deterministic (SHA-1 of the pair id).
    """
    out = args.out_dir / args.name
    inputs_path = out / "inputs.json"
    if not inputs_path.is_file():
        print(f"ERROR: {inputs_path} not found; run the pairs command first", file=sys.stderr)
        return 1
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    mentions, _ = load_mentions([Path(p) for p in inputs["run_paths"]], cfg)
    near = []
    pairs, _ = candidate_pairs(mentions, cfg, near_misses=near)
    sample = []
    for stratum, suggested in STRATA:
        pool = near if suggested == "BLOCKED" else [p for p in pairs if p["suggested_label"] == suggested]
        for p in pick(pool, args.per_stratum):
            sample.append({**p, "stratum": stratum})
    labels = all_labels(out)
    by_id = {m["mention_id"]: m for m in mentions}
    write_review(out / "review_sample.csv", sample, by_id, labels)
    counts = Counter(p["stratum"] for p in sample)
    print(f"Review sample        {len(sample)} pairs -> {out / 'review_sample.csv'}")
    for stratum, suggested in STRATA:
        pool = len(near) if suggested == "BLOCKED" else sum(p["suggested_label"] == suggested for p in pairs)
        print(f"  {stratum:18} {counts[stratum]:3}  (of {pool})")
    print(f"  already labelled   {sum(p['pair_id'] in labels for p in sample)}")
    return 0


def cmd_review(args, cfg) -> int:
    """`review` command: write final_review.csv with every SAME_EVENT or UNCERTAIN pair.

    Each row shows the label before the review, Claude's label and note and any earlier
    manual label next to empty columns for the reviewer. Labels already filled in
    final_review.csv are kept.
    """
    out = args.out_dir / args.name
    inputs_path = out / "inputs.json"
    if not inputs_path.is_file():
        print(f"ERROR: {inputs_path} not found; run the pairs command first", file=sys.stderr)
        return 1
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    mentions, _ = load_mentions([Path(p) for p in inputs["run_paths"]], cfg)
    pairs, _ = candidate_pairs(mentions, cfg)
    final = read_labels(out / "final_review.csv")
    current = all_labels(out)
    rest = {k: v for k, v in current.items() if k not in final}   # labels before the final check
    claude = read_labels(out / "coreference_review.csv")
    sample = read_labels(out / "review_sample.csv")
    order = {"SAME_EVENT": 0, "UNCERTAIN": 1}
    todo = sorted((p for p in pairs if (current.get(p["pair_id"]) or {}).get("label") in order
                   or p["pair_id"] in final),
                  key=lambda p: (order.get((rest.get(p["pair_id"]) or current[p["pair_id"]])["label"], 2), p["pair_id"]))
    extra = {}
    for p in todo:
        pid = p["pair_id"]
        c = claude.get(pid) if (claude.get(pid) or {}).get("source") == "claude" else None
        s = sample.get(pid) if (sample.get(pid) or {}).get("source") == "manual" else None
        extra[pid] = {"label_before_review": (rest.get(pid) or current[pid])["label"],
                      "claude_label": c["label"] if c else "", "claude_note": c["note"] if c else "",
                      "earlier_manual_label": f"{s['label']} ({s['labelled_by']})" if s else ""}
    by_id = {m["mention_id"]: m for m in mentions}
    write_review(out / "final_review.csv", todo, by_id, final, extra)
    n = Counter(e["label_before_review"] for e in extra.values())
    print(f"Final review         {len(todo)} pairs -> {out / 'final_review.csv'}")
    for label in order:
        print(f"  {label:18} {n[label]}")
    print(f"  checked earlier    {sum(bool(e['earlier_manual_label']) for e in extra.values())}")
    print(f"  labelled here      {len(final)}")
    return 0


def cmd_clusters(args, cfg) -> int:
    """`clusters` command: build event clusters from the labelled SAME_EVENT links.

    Clusters are the connected components (transitive closure) of the links; every mention
    is in exactly one cluster, singletons included. --human-only ignores Claude labels,
    --provisional also links unlabelled pairs suggested SAME_EVENT. Writes
    event_clusters.jsonl and coreference_report.{md,json}.
    """
    out = args.out_dir / args.name
    inputs_path = out / "inputs.json"
    if not inputs_path.is_file():
        print(f"ERROR: {inputs_path} not found; run the pairs command first", file=sys.stderr)
        return 1
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    mentions, _ = load_mentions([Path(p) for p in inputs["run_paths"]], cfg)
    pairs = read_jsonl(out / "coreference_pairs.jsonl")
    labels = all_labels(out)
    if args.human_only:
        labels = {k: v for k, v in labels.items() if v["source"] == "manual"}
    for p in pairs:
        if p["pair_id"] in labels:
            p["label"], p["label_source"] = labels[p["pair_id"]]["label"], labels[p["pair_id"]]["source"]
        elif args.provisional:
            p["label"], p["label_source"] = p["suggested_label"], "suggested"
        else:
            p["label"], p["label_source"] = None, None
    write_jsonl(out / "coreference_pairs.jsonl", pairs)

    # Blocked pairs labelled in the review sample: a SAME_EVENT there is a match
    # the blocking rules missed, and it links like any other verified pair.
    known = {p["pair_id"] for p in pairs}
    by_id = {m["mention_id"]: m for m in mentions}
    blocked = []
    for pid, lab in sorted(labels.items()):
        a, _, b = pid.partition("__")
        if pid not in known and a in by_id and b in by_id:
            blocked.append({"pair_id": pid, "mention_a": a, "mention_b": b, "suggested_label": "BLOCKED",
                            "label": lab["label"], "label_source": lab["source"]})
    links = [p for p in pairs + blocked if p["label"] == "SAME_EVENT"]
    clusters = build_clusters(mentions, links)
    write_jsonl(out / "event_clusters.jsonl", clusters)

    sizes = Counter(c["size"] for c in clusters)
    report = {
        "name": args.name, "provisional": args.provisional, "mentions": len(mentions),
        "candidate_pairs": len(pairs),
        "human_only": args.human_only,
        "labelled_manually": sum(p["label_source"] == "manual" for p in pairs + blocked),
        "labelled_by_claude": sum(p["label_source"] == "claude" for p in pairs + blocked),
        "labels": dict(Counter(p["label"] or "unlabelled" for p in pairs)),
        "same_event_links": len(links),
        "clusters": len(clusters),
        "clusters_by_size": {str(k): v for k, v in sorted(sizes.items())},
        "mentions_in_multi_mention_clusters": sum(c["size"] for c in clusters if c["size"] > 1),
        "clusters_with_warnings": sum(bool(c["warnings"]) for c in clusters),
        **human_vs_claude(out),
        "blocked_pairs_labelled": len(blocked),
        "missed_by_blocking": sum(p["label"] == "SAME_EVENT" for p in blocked),
        "missed_by_scoring": sum(p["label"] == "SAME_EVENT" and p["suggested_label"] != "SAME_EVENT"
                                 and p["label_source"] in ("manual", "claude") for p in pairs),
        "false_matches_by_scoring": sum(p["suggested_label"] == "SAME_EVENT" and p["label"] == "DIFFERENT_EVENT"
                                        for p in pairs),
    }
    (out / "coreference_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "coreference_report.md").write_text(render_report(report, clusters, pairs + blocked, mentions,
                                                                {k: v["note"] for k, v in labels.items()}),
                                              encoding="utf-8")

    print(f"Mentions             {len(mentions)}")
    print(f"Candidate pairs      {len(pairs)}  (manual labels: {report['labelled_manually']}, "
          f"labelled by Claude: {report['labelled_by_claude']})")
    for label, n in sorted(report["labels"].items()):
        print(f"  {label:20} {n}")
    print(f"Clusters             {len(clusters)}  "
          f"({report['mentions_in_multi_mention_clusters']} mentions in clusters of 2+)")
    print(f"  with warnings      {report['clusters_with_warnings']}")
    print(f"Missed by scoring    {report['missed_by_scoring']}   missed by blocking {report['missed_by_blocking']}"
          f" (of {report['blocked_pairs_labelled']} blocked pairs labelled)")
    if report["human_checked_claude_labels"]:
        print(f"Human vs Claude      {report['human_agrees_with_claude']} of "
              f"{report['human_checked_claude_labels']} agree ({report['human_labelled_pairs']} pairs labelled by a person)")
    print(f"False matches        {report['false_matches_by_scoring']}  (suggested SAME_EVENT, labelled DIFFERENT_EVENT)")
    if args.provisional:
        print("  PROVISIONAL: unlabelled pairs use the suggested label")
    print(f"\nOutput: {out}")
    return 0



def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_bundle(args, cfg) -> int:
    """Shareable copy of a coreference run: no article text, no evidence sentences."""
    src = args.out_dir / args.name
    needed = ("inputs.json", "coreference_pairs.jsonl", "event_clusters.jsonl", "coreference_report.json",
              "coreference_report.md")
    missing = [n for n in needed if not (src / n).is_file()]
    if missing:
        print(f"ERROR: {src} lacks {', '.join(missing)}; run pairs and clusters first", file=sys.stderr)
        return 1
    dst = args.bundle_dir / f"coreference-{args.name}"
    dst.mkdir(parents=True, exist_ok=True)

    inputs = json.loads((src / "inputs.json").read_text(encoding="utf-8"))
    inputs["run_paths"] = [str(Path(p).relative_to(_ROOT)) if Path(p).is_relative_to(_ROOT) else Path(p).name
                           for p in inputs["run_paths"]]   # no machine-specific absolute paths
    inputs["runs_dir"] = Path(inputs["runs_dir"]).name
    inputs["config"] = Path(inputs["config"]).name
    (dst / "inputs.json").write_text(json.dumps(inputs, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in ("coreference_report.json", "coreference_report.md"):
        (dst / name).write_bytes((src / name).read_bytes())

    pairs = read_jsonl(src / "coreference_pairs.jsonl")
    cols = ["pair_id", "mention_a", "mention_b", "event_family", "score", "suggested_label", "label",
            "label_source", "note", "days_apart", "same_article", "same_url", "substance", "quantity",
            "location_overlap", "agency_overlap", "text_similarity"]
    with (dst / "pairs.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")   # LF: git keeps the checksum valid
        w.writeheader()
        notes = {k: v["note"] for k, v in all_labels(src).items()}
        for p in pairs:
            w.writerow({**{k: p.get(k) for k in cols[:8]}, "note": notes.get(p["pair_id"], ""),
                        **{k: p["features"][k] for k in cols[9:]}})

    names = ["inputs.json", "coreference_report.json", "coreference_report.md", "pairs.csv", "clusters.jsonl"]
    for sheet in LABEL_FILES[1:]:   # review sheets without evidence sentences
        if not (src / sheet).is_file():
            continue
        with (src / sheet).open(encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        keep = [c for c in (rows[0].keys() if rows else []) if not c.endswith("_evidence")]
        with (dst / sheet).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keep, lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        names.append(sheet)

    with (dst / "clusters.jsonl").open("w", encoding="utf-8") as fh:
        for c in read_jsonl(src / "event_clusters.jsonl"):
            c = {k: v for k, v in c.items() if k != "mentions"}
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    lines = [f"{sha256(dst / n)}  {n}" for n in names]
    for n in needed[1:3] + LABEL_FILES:
        if (src / n).is_file():
            f = (src / n).resolve()
            shown = f.relative_to(_ROOT) if f.is_relative_to(_ROOT) else f.relative_to(args.out_dir.resolve())
            lines.append(f"{sha256(f)}  {shown}")
    (dst / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Bundle: {dst}")
    return 0


def render_report(report: dict, clusters: list[dict], pairs: list[dict], mentions: list[dict],
                  labels_note: dict | None = None) -> str:
    """Render coreference_report.md: counts, example clusters, missed matches, false matches,
    possible false matches and open UNCERTAIN pairs (extracted values only, no article text).
    """
    by_id = {m["mention_id"]: m for m in mentions}
    labels_note = labels_note or {}

    def line(mid: str) -> str:
        m = by_id[mid]
        a = m["arguments"]
        q = f"{as_text(a.get('quantity'))} {as_text(a.get('unit'))}".strip()
        return (f"`{mid}` · {m['bulletin_date']} · {m['event_type']} · {as_text(a.get('substance')) or '–'} · "
                f"{q or '–'} · {as_text(a.get('location')) or '–'}")

    out = [f"# Coreference report: {report['name']}", ""]
    if report["provisional"]:
        out += ["**Provisional:** pairs without a label use the suggested label.", ""]
    if report.get("labelled_by_claude"):
        out += [f"**{report['labelled_by_claude']} labels were made by Claude (label_source `claude`), "
                "not verified by a person.** `clusters --human-only` builds clusters without them.", ""]
    out += ["| | |", "|---|---|"]
    out += [f"| {k.replace('_', ' ')} | {v} |" for k, v in report.items() if k not in ("name", "provisional")]
    out += ["", "## Example clusters (2+ mentions)", ""]
    multi = [c for c in clusters if c["size"] > 1]
    if not multi:
        out.append("None yet.")
    for c in sorted(multi, key=lambda c: -c["size"])[:15]:
        out.append(f"**{c['cluster_id']}** · {c['size']} mentions · {c['event_family']}"
                   + (" · ⚠ " + "; ".join(c["warnings"]) if c["warnings"] else ""))
        out += [f"- {line(mid)}" for mid in c["mention_ids"]]
        out.append("")

    def pair_lines(ps):
        res = []
        for p in ps[:15]:
            note = labels_note.get(p["pair_id"], "")
            res.append(f"- `{p['pair_id']}` suggested {p['suggested_label']}, labelled {p['label']} "
                       f"({p['label_source']})" + (f": {note}" if note else ""))
            res += [f"  - {line(p['mention_a'])}", f"  - {line(p['mention_b'])}"]
        return res or ["None found."]

    labelled = [p for p in pairs if p["label_source"] in ("manual", "claude")]
    out += ["## Missed matches", "",
            "Pairs labelled SAME_EVENT that the program did not suggest as SAME_EVENT: by scoring (a candidate "
            "pair scored too low) and by blocking (a pair from the review sample that blocking dropped).", ""]
    out += [f"**By scoring:** {report['missed_by_scoring']}", ""]
    out += pair_lines([p for p in labelled if p["label"] == "SAME_EVENT" and p["suggested_label"] not in
                       ("SAME_EVENT", "BLOCKED")])
    out += ["", f"**By blocking:** {report['missed_by_blocking']} of {report['blocked_pairs_labelled']} "
            "blocked pairs labelled", ""]
    out += pair_lines([p for p in labelled if p["label"] == "SAME_EVENT" and p["suggested_label"] == "BLOCKED"])

    out += ["", "## False matches", "",
            "Pairs suggested as SAME_EVENT but labelled DIFFERENT_EVENT.", ""]
    out += pair_lines([p for p in labelled if p["suggested_label"] == "SAME_EVENT" and p["label"] == "DIFFERENT_EVENT"])
    out += ["", "## Possible false matches", "",
            "Clusters whose members conflict (links are transitive, so A=B and B=C can join an A and C "
            "that disagree), and SAME_EVENT links between mentions far apart in text or date.", ""]
    risky = [c for c in clusters if c["warnings"]]
    for c in risky:
        out.append(f"- **{c['cluster_id']}**: {'; '.join(c['warnings'])}")
    weak = [p for p in pairs if p["label"] == "SAME_EVENT" and "features" in p
            and (p["features"]["text_similarity"] < 0.15 or p["features"]["days_apart"] >= 2)]
    for p in weak[:15]:
        f = p["features"]
        out.append(f"- link `{p['pair_id']}` ({p['label_source']}): text similarity {f['text_similarity']}, "
                   f"{f['days_apart']} days apart")
        out += [f"  - {line(p['mention_a'])}", f"  - {line(p['mention_b'])}"]
    if not risky and not weak:
        out.append("None found.")

    out += ["", "## Uncertain pairs to review first", ""]
    unsure = [p for p in pairs if p["suggested_label"] == "UNCERTAIN" and p["label_source"] is None]
    for p in unsure[:15]:
        out.append(f"- `{p['pair_id']}` score {p['score']}")
        out += [f"  - {line(p['mention_a'])}", f"  - {line(p['mention_b'])}"]
    if not unsure:
        out.append("None.")
    return "\n".join(out) + "\n"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_DIR / "coreference")
    p.add_argument("--bundle-dir", type=Path, default=_ROOT / "validation")
    sub = p.add_subparsers(dest="command", required=True)
    pp = sub.add_parser("pairs", help="make, score and write candidate pairs")
    pp.add_argument("runs", nargs="+", type=Path, help="run directories, or run names under --runs-dir")
    pp.add_argument("--name", required=True, help="output folder under --out-dir")
    pp.add_argument("--runs-dir", type=Path, default=DEFAULT_DIR / "event_runs")
    ps = sub.add_parser("sample", help="write a stratified review sample (review_sample.csv)")
    ps.add_argument("--name", required=True)
    ps.add_argument("--per-stratum", type=int, default=15, help="pairs per stratum (default 15)")
    pr = sub.add_parser("review", help="write final_review.csv: all SAME_EVENT and UNCERTAIN pairs for a person")
    pr.add_argument("--name", required=True)
    pc = sub.add_parser("clusters", help="build clusters from the labelled pairs")
    pc.add_argument("--name", required=True)
    pc.add_argument("--provisional", action="store_true",
                    help="also link unlabelled pairs whose suggested label is SAME_EVENT")
    pc.add_argument("--human-only", action="store_true", help="ignore labels made by Claude (labelled_by=claude)")
    pb = sub.add_parser("bundle", help="write validation/coreference-NAME/ without article text")
    pb.add_argument("--name", required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    return {"pairs": cmd_pairs, "sample": cmd_sample, "review": cmd_review, "clusters": cmd_clusters,
            "bundle": cmd_bundle}[args.command](args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
