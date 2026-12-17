#!/usr/bin/env python3
"""Baselines on the fixed split of release v0.1 (ESWC resource plan, section 4).

  python scripts/run_baselines.py --name working-a [--labels current|PATH] [--hardware "..."]

Task: given the event mentions of one split, decide which candidate pairs denote
the same real-world event, then cluster by transitive closure (the same way the
released clusters are built).

Baselines (all work on the candidate pairs the blocking rules produce; a pair
blocked by the rules is always predicted DIFFERENT_EVENT):
  singletons      no links; every mention is its own event
  all_candidates  every candidate pair is SAME_EVENT
  rule_default    the pipeline's rule score >= 0.75 (config/coreference.yaml), untuned
  rule_tuned      the same score, threshold chosen on train for the best pair F1
  logreg          logistic regression on the pair features, trained on train

Gold:
  --labels current  the current labels (Claude + manual, NOT independent). Note that
                    the reviewer saw the rule suggestion, so the rule baselines may
                    agree with these labels more than with independent ones.
  --labels PATH     final_independent_labels.csv from scripts/score_annotation.py
  Gold clusters = transitive closure of SAME_EVENT over all labelled pairs. UNCERTAIN
  pairs are not links, and are left out of the pair scores.

Metrics: pair precision/recall/F1 on the labelled pairs of the split (Wilson 95%
interval), by gold label source and by language; MUC, B-cubed, CEAF-e, LEA and
CoNLL F1 with singletons (scripts/coref_metrics.py, checked against CoVal); a
bootstrap 95% interval over split components for pair F1 and CoNLL F1. Runtime,
peak memory, versions and hardware are recorded.

Writes validation/baselines-NAME-v0.1/ (ids, labels and scores only):
    baseline_results.json, baseline_results.csv, baseline_report.md,
    predictions.csv (pair_id, split, baseline, predicted)
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import platform
import random
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sp = _load("make_splits")
pkgmod, cm = sp.pkgmod, sp.cm
metrics = _load("coref_metrics")

SPLITS = ("train", "dev", "test")
BASELINES = ("singletons", "all_candidates", "rule_default", "rule_tuned", "logreg")
SEED = 20261201
BOOTSTRAP = 1000


# --------------------------------------------------------------------------- data

def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load_gold(args, coref_dir: Path) -> dict[str, dict]:
    """pair_id -> {label, source}."""
    if args.labels == "current":
        return {k: {"label": v["label"], "source": v["source"]} for k, v in cm.all_labels(coref_dir).items()}
    rows = read_csv(Path(args.labels))
    gold = {}
    for r in rows:
        lab = (r.get("label") or "").strip().upper()
        if lab not in ("SAME_EVENT", "DIFFERENT_EVENT", "UNCERTAIN"):
            raise SystemExit(f"ERROR: {args.labels}: pair {r.get('pair_id')} has label {lab!r}")
        gold[r["pair_id"]] = {"label": lab, "source": "independent"}
    return gold


def closure(mention_ids, links) -> list[list[str]]:
    return sp.components(list(mention_ids), list(links))


# --------------------------------------------------------------------------- features

LEVEL = {"match": 1.0, "missing": 0.5, "conflict": 0.0}


def vector(p: dict, lang: dict) -> list[float]:
    f = p["features"]
    loc, ag = f["location_overlap"], f["agency_overlap"]
    return [
        f["substance"] == "match", f["substance"] == "missing",
        f["quantity"] == "match", f["quantity"] == "missing",
        loc or 0.0, loc is None,
        ag or 0.0, ag is None,
        f["text_similarity"], f["days_apart"], f["same_article"], f["same_url"],
        lang[p["mention_a"]] != lang[p["mention_b"]],
    ]


FEATURE_NAMES = ["substance_match", "substance_missing", "quantity_match", "quantity_missing",
                 "location_overlap", "location_missing", "agency_overlap", "agency_missing",
                 "text_similarity", "days_apart", "same_article", "same_url", "cross_lingual"]


# --------------------------------------------------------------------------- scoring

def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def pair_scores(items, pred) -> dict:
    """items: [(pair_id, gold_label)] without UNCERTAIN; pred: set of pair ids predicted SAME."""
    tp = sum(g == "SAME_EVENT" and pid in pred for pid, g in items)
    fp = sum(g == "DIFFERENT_EVENT" and pid in pred for pid, g in items)
    fn = sum(g == "SAME_EVENT" and pid not in pred for pid, g in items)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"n": len(items), "gold_same": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(100 * p, 1), "recall": round(100 * r, 1), "f1": round(100 * f, 1),
            "precision_ci": wilson(tp, tp + fp), "recall_ci": wilson(tp, tp + fn)}


def best_threshold(items, scores) -> float:
    """Threshold on the rule score with the best pair F1 on these items (ties: the higher threshold)."""
    best = (-1.0, 1.01)
    for t in sorted({scores[pid] for pid, _ in items}):
        f = pair_scores(items, {pid for pid, _ in items if scores[pid] >= t})["f1"]
        if (f, t) > best:
            best = (f, t)
    return best[1]


def bootstrap(comp_items, comp_mentions, pred, gold_links, pred_links, rng) -> dict:
    """95% intervals of pair F1 and CoNLL F1, resampling split components with replacement."""
    comps = sorted(comp_mentions)
    f1s, conlls = [], []
    for _ in range(BOOTSTRAP):
        sample = [comps[rng.randrange(len(comps))] for _ in comps]
        items, key, resp = [], [], []
        for n, c in enumerate(sample):
            tag = f"#{n}"   # a component drawn twice is two separate copies
            items += [(pid + tag, g) for pid, g in comp_items[c]]
            key += [[m + tag for m in cl] for cl in gold_links[c]]
            resp += [[m + tag for m in cl] for cl in pred_links[c]]
        pr = {pid for pid, _ in items if pid.rsplit("#", 1)[0] in pred}
        f1s.append(pair_scores(items, pr)["f1"])
        conlls.append(metrics.score(key, resp)["conll_f1"])
    q = lambda xs: [round(float(np.percentile(xs, 2.5)), 1), round(float(np.percentile(xs, 97.5)), 1)]
    return {"pair_f1_ci": q(f1s), "conll_f1_ci": q(conlls)}


# --------------------------------------------------------------------------- main

def run(args) -> int:
    """Run all baselines on dev and test and write the results to validation/.

    Gold events are the closure of SAME_EVENT labels; blocked pairs count as predicted
    different. Thresholds and the logistic regression are fitted on train only. Reports
    pair P/R/F1 (UNCERTAIN excluded), MUC, B3, CEAF-e, LEA and CoNLL F1 with bootstrap
    intervals over split components, and breakdowns by language and label source.
    """
    t_start = time.time()
    coref_dir = args.out_dir / args.name
    inputs = json.loads((coref_dir / "inputs.json").read_text(encoding="utf-8"))
    cfg = cm.load_config(args.config)
    mentions, _ = cm.load_mentions([cm._ROOT / p for p in inputs["run_paths"]], cfg)
    by_id = {m["mention_id"]: m for m in mentions}
    lang = {m: ("hi" if pkgmod.is_hindi(by_id[m]) else "en") for m in by_id}
    pairs = cm.read_jsonl(coref_dir / "coreference_pairs.jsonl")
    cand = {p["pair_id"]: p for p in pairs}
    gold = load_gold(args, coref_dir)

    split_dir = args.split_dir or (cm._ROOT / "validation" / f"splits-{args.name}-v0.1")
    srows = read_csv(split_dir / "split_mentions.csv")
    split_of = {r["mention_id"]: r["split"] for r in srows}
    comp_of = {r["mention_id"]: r["component"] for r in srows}
    if set(split_of) != set(by_id):
        raise SystemExit("ERROR: the split does not cover exactly the current mentions; rebuild it")

    # every labelled pair must lie inside one split (the split guarantees it)
    for pid in gold:
        a, _, b = pid.partition("__")
        if a not in by_id or b not in by_id:
            raise SystemExit(f"ERROR: labelled pair {pid} refers to an unknown mention")
        if split_of[a] != split_of[b]:
            raise SystemExit(f"ERROR: labelled pair {pid} crosses splits")

    gold_same = [tuple(pid.split("__")) for pid, g in gold.items() if g["label"] == "SAME_EVENT"]

    # ---- predictions on candidate pairs
    scores = {pid: p["score"] for pid, p in cand.items()}
    train_items = [(pid, gold[pid]["label"]) for pid in cand
                   if pid in gold and gold[pid]["label"] != "UNCERTAIN" and split_of[cand[pid]["mention_a"]] == "train"]
    runtime, preds, info = {}, {}, {}

    t = time.time(); preds["singletons"] = set(); runtime["singletons"] = time.time() - t
    t = time.time(); preds["all_candidates"] = set(cand); runtime["all_candidates"] = time.time() - t
    t = time.time()
    preds["rule_default"] = {pid for pid, p in cand.items() if p["suggested_label"] == "SAME_EVENT"}
    runtime["rule_default"] = time.time() - t
    info["rule_default"] = {"threshold": cfg["thresholds"]["same_event"]}

    t = time.time()
    thr = best_threshold(train_items, scores)
    preds["rule_tuned"] = {pid for pid in cand if scores[pid] >= thr}
    runtime["rule_tuned"] = time.time() - t
    info["rule_tuned"] = {"threshold": thr, "tuned_on": f"train ({len(train_items)} labelled candidate pairs)"}

    t = time.time()
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.array([vector(cand[pid], lang) for pid, _ in train_items], dtype=float)
    y = np.array([g == "SAME_EVENT" for _, g in train_items])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
    model.fit(X, y)
    ids = sorted(cand)
    prob = model.predict_proba(np.array([vector(cand[pid], lang) for pid in ids], dtype=float))[:, 1]
    preds["logreg"] = {pid for pid, pr in zip(ids, prob) if pr >= 0.5}
    runtime["logreg"] = time.time() - t
    coef = model[-1].coef_[0]
    info["logreg"] = {"trained_on": f"train ({len(train_items)} labelled candidate pairs, {int(y.sum())} SAME_EVENT)",
                      "C": 1.0, "class_weight": "balanced", "threshold": 0.5,
                      "coefficients": {n: round(float(c), 3) for n, c in zip(FEATURE_NAMES, coef)}}

    # ---- evaluation per split
    results, rows, pred_rows = {}, [], []
    rng = random.Random(SEED)
    for s in SPLITS:
        ms = [m for m in by_id if split_of[m] == s]
        mset = set(ms)
        labelled = [(pid, g["label"]) for pid, g in sorted(gold.items())
                    if pid.split("__")[0] in mset and g["label"] != "UNCERTAIN"]
        key = closure(ms, [l for l in gold_same if l[0] in mset])
        comp_ms = defaultdict(list)
        for m in ms:
            comp_ms[comp_of[m]].append(m)
        comp_items = defaultdict(list)
        for pid, g in labelled:
            comp_items[comp_of[pid.split("__")[0]]].append((pid, g))
        results[s] = {"mentions": len(ms), "gold_clusters": len(key),
                      "gold_multi_mention_clusters": sum(len(c) > 1 for c in key),
                      "labelled_pairs": len(labelled),
                      "labelled_pairs_blocked": sum(pid not in cand for pid, _ in labelled),
                      "gold_same_pairs": sum(g == "SAME_EVENT" for _, g in labelled),
                      "baselines": {}}
        for b in BASELINES:
            links = [(cand[pid]["mention_a"], cand[pid]["mention_b"]) for pid in preds[b]
                     if cand[pid]["mention_a"] in mset]
            resp = closure(ms, links)
            r = {"pairs": pair_scores(labelled, preds[b]), "coref": metrics.score(key, resp),
                 "predicted_links": len(links), "predicted_multi_mention_clusters": sum(len(c) > 1 for c in resp)}
            groups = defaultdict(list)
            for pid, g in labelled:
                a, _, c = pid.partition("__")
                groups["lang:" + "-".join(sorted({lang[a], lang[c]})) if lang[a] == lang[c] else "lang:cross"].append((pid, g))
                groups["gold:" + gold[pid]["source"]].append((pid, g))
            r["pairs_by_group"] = {k: pair_scores(v, preds[b]) for k, v in sorted(groups.items())}
            if s != "train":
                gl = {c: [cl for cl in closure(comp_ms[c], [l for l in gold_same if comp_of.get(l[0]) == c])] for c in comp_ms}
                pl = {c: [cl for cl in closure(comp_ms[c], [l for l in links if comp_of[l[0]] == c])] for c in comp_ms}
                r.update(bootstrap(comp_items, comp_ms, preds[b], gl, pl, rng))
            results[s]["baselines"][b] = r
            rows.append({"split": s, "baseline": b, **{f"pair_{k}": r["pairs"][k] for k in
                                                        ("n", "gold_same", "tp", "fp", "fn", "precision", "recall", "f1")},
                         "pair_f1_ci": r.get("pair_f1_ci", ""),
                         **{f"{m}_{k}": r["coref"][m][k] for m in ("muc", "b3", "ceafe", "lea") for k in ("r", "p", "f1")},
                         "conll_f1": r["coref"]["conll_f1"], "conll_f1_ci": r.get("conll_f1_ci", ""),
                         "runtime_s": round(runtime[b], 3)})
            if s != "train":
                for pid, p in sorted(cand.items()):
                    if p["mention_a"] in mset:
                        pred_rows.append({"pair_id": pid, "split": s, "baseline": b,
                                          "predicted": "SAME_EVENT" if pid in preds[b] else "DIFFERENT_EVENT"})

    import scipy
    import sklearn
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rep = {
        "name": args.name, "labels": args.labels,
        "label_sources": dict(Counter(g["source"] for g in gold.values())),
        "label_note": ("current labels: Claude + manual, not independent; the reviewer saw the rule suggestion"
                       if args.labels == "current" else "independent labels"),
        "split_dir": str(split_dir.relative_to(cm._ROOT)) if split_dir.is_relative_to(cm._ROOT) else str(split_dir),
        "baseline_settings": info, "seed": SEED, "bootstrap_resamples": BOOTSTRAP,
        "runtime_seconds_total": round(time.time() - t_start, 1),
        "peak_memory_mb": round(rss / (1024 * 1024 if sys.platform == "darwin" else 1024)),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                        "scikit-learn": sklearn.__version__, "platform": platform.platform(),
                        "machine": platform.machine(), "hardware": args.hardware},
        "splits": results,
    }
    out = cm._ROOT / "validation" / f"baselines-{args.name}-v0.1"
    if args.labels != "current":
        out = out.with_name(out.name + "-independent")
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_results.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    pkgmod.write_csv(out / "baseline_results.csv", rows, list(rows[0]))
    pkgmod.write_csv(out / "predictions.csv", pred_rows, ["pair_id", "split", "baseline", "predicted"])
    (out / "baseline_report.md").write_text(render(rep), encoding="utf-8")
    print(render(rep))
    print(f"Output: {out}")
    return 0


def render(rep) -> str:
    """Render baseline_report.md from the results dictionary."""
    L = [f"# Baselines, {rep['name']} v0.1", "",
         f"Gold: {rep['label_note']} ({', '.join(f'{k} {v}' for k, v in sorted(rep['label_sources'].items()))}).",
         "Pair scores exclude UNCERTAIN. Coreference metrics include singletons. Intervals: 95%, "
         f"bootstrap over components ({rep['bootstrap_resamples']} resamples).", ""]
    for s in ("dev", "test"):
        r = rep["splits"][s]
        L += [f"## {s}: {r['mentions']} mentions, {r['gold_clusters']} gold clusters "
              f"({r['gold_multi_mention_clusters']} multi-mention), {r['labelled_pairs']} labelled pairs "
              f"({r['gold_same_pairs']} SAME_EVENT, {r['labelled_pairs_blocked']} blocked)", "",
              "| baseline | pair P | pair R | pair F1 [95%] | MUC | B³ | CEAF-e | LEA | CoNLL [95%] |",
              "|---|---|---|---|---|---|---|---|---|"]
        for b, x in r["baselines"].items():
            c, p = x["coref"], x["pairs"]
            L.append(f"| {b} | {p['precision']} | {p['recall']} | {p['f1']} {x['pair_f1_ci']} | "
                     f"{c['muc']['f1']} | {c['b3']['f1']} | {c['ceafe']['f1']} | {c['lea']['f1']} | "
                     f"{c['conll_f1']} {x['conll_f1_ci']} |")
        L.append("")
    L += ["## Settings", ""]
    for b, x in rep["baseline_settings"].items():
        L.append(f"- {b}: " + ", ".join(f"{k} {v}" for k, v in x.items() if k != "coefficients"))
    e = rep["environment"]
    L += ["", f"Runtime {rep['runtime_seconds_total']} s in total (including the bootstrap), peak memory "
              f"{rep['peak_memory_mb']} MB. Python {e['python']}, numpy {e['numpy']}, scipy {e['scipy']}, "
              f"scikit-learn {e['scikit-learn']}; {e['platform']}; {e['hardware']}.", ""]
    return "\n".join(L)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="working-a")
    ap.add_argument("--labels", default="current", help="'current' or a final_independent_labels.csv")
    ap.add_argument("--split-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=cm.DEFAULT_DIR / "coreference")
    ap.add_argument("--config", type=Path, default=cm.DEFAULT_CONFIG)
    ap.add_argument("--hardware", default="unknown")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
