#!/usr/bin/env python3
"""GraphSAGE edge classifier for event-mention coreference (Issue #10).

  python scripts/run_gnn_edge_classifier.py --name working-a [--labels current|PATH] [--hardware "..."]
  (or: bash scripts/run_gnn_edge_classifier.sh, which runs this inside the container)

A controlled GNN baseline for the IDTE resource paper, not a new method. For every
candidate pair (mention_a, mention_b) it predicts SAME_EVENT or DIFFERENT_EVENT;
predicted SAME_EVENT links become events by transitive closure, and everything is
scored with the code of scripts/run_baselines.py on the fixed split.

Graph
  One node per event mention. Undirected message-passing edges come only from
  extracted fields (config/gnn_edge_classifier.yaml):
    R1 same article;
    R2 different articles, same event family, bulletin dates <= 3 days apart, no
       substance or quantity conflict, at least one shared location word.
  Edges across splits are dropped. Every target pair (candidate, annotated blocked,
  or labelled) is removed from the graph in all splits, for training and evaluation.

Node features (82, text-free): event type, language, bulletin date, quantity (log
amount, kind, missing, several), substance keys, hashed location and agency words.
No evidence text, article text, trigger, label, cluster id or event id.

Model
  2 GraphSAGE layers (mean aggregator, hidden 64, ReLU, dropout 0.3) and an MLP
  decoder on [h_a, h_b, |h_a-h_b|, h_a*h_b, the 13 logistic-regression pair features].
  Class-weighted BCE on train pairs, Adam (lr 1e-3, weight decay 1e-4), at most 300
  epochs, early stopping on dev PR-AUC (patience 30), threshold tuned on dev, test
  scored once afterwards. Seeds 13, 42, 73, 101, 2026. Ablation: the same model with
  no edges.

Labels
  --labels current  the current labels (Claude + manual, NOT independent): results are
                    PROVISIONAL.
  --labels PATH     final_independent_labels.csv from scripts/score_annotation.py;
                    output goes to validation/gnn-NAME-v0.1-independent/.

Leakage checks run before training and stop the run on any violation.

Writes validation/gnn-NAME-v0.1/ (ids, scores and metrics only, no text):
    gnn_results.json, gnn_results.csv, predictions.csv, run_manifest.json,
    gnn_report.md, SHA256SUMS
Model checkpoints go to data/processed/ncb_bulletins/gnn/NAME/ (not committed);
their SHA-256 is in run_manifest.json.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import platform
import random
import resource
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rb = _load("run_baselines")          # loaders, pair features, metrics, bootstrap
cm, pkgmod, metrics = rb.cm, rb.pkgmod, rb.metrics
ROOT = cm._ROOT
DEFAULT_GNN_CONFIG = ROOT / "config" / "gnn_edge_classifier.yaml"
SPLITS = rb.SPLITS
MODELS = ("graphsage", "graphsage_no_edges")
BASELINES = ("rule_default", "rule_tuned", "logreg", "logreg_dev_threshold")


class LeakageError(SystemExit):
    """Raised when a leakage check fails; stops the run."""


# --------------------------------------------------------------------------- node features

# The only mention fields the feature and graph code may see. Anything else
# (evidence text, trigger, labels, cluster or event ids) never reaches the model.
VIEW_FIELDS = ("mention_id", "article_id", "event_type", "bulletin_date", "language",
               "substance", "quantity", "unit", "location", "agency")


def node_view(m: dict, language: str) -> dict:
    """The whitelisted, text-free fields of one mention."""
    a = m.get("arguments") or {}
    return {"mention_id": m["mention_id"], "article_id": m["article_id"], "event_type": m["event_type"],
            "bulletin_date": m["bulletin_date"], "language": language,
            "substance": a.get("substance"), "quantity": a.get("quantity"), "unit": a.get("unit"),
            "location": a.get("location"), "agency": a.get("agency")}


def bucket(token: str, n: int) -> int:
    """Stable hash bucket of a word (SHA-1, independent of PYTHONHASHSEED)."""
    return int(hashlib.sha1(token.encode("utf-8")).hexdigest(), 16) % n


def feature_names(gcfg: dict, ccfg: dict) -> list[str]:
    f = gcfg["features"]
    return ([f"type:{t}" for t in f["event_types"]] + ["type:other", "lang:hi", "lang:en",
            "date:day", "date:weekday_sin", "date:weekday_cos",
            "qty:log_amount", "qty:mass", "qty:volume", "qty:count", "qty:missing", "qty:several"]
            + [f"subst:{k}" for k in ccfg["substances"]] + ["subst:unrecognised", "subst:missing"]
            + [f"loc:{i}" for i in range(f["location_buckets"])] + ["loc:missing"]
            + [f"agency:{i}" for i in range(f["agency_buckets"])] + ["agency:missing"])


def node_features(views: list[dict], gcfg: dict, ccfg: dict) -> np.ndarray:
    """Feature matrix (one row per view, in the given order). Uses only VIEW_FIELDS."""
    f = gcfg["features"]
    names = feature_names(gcfg, ccfg)
    col = {n: i for i, n in enumerate(names)}
    days = [date.fromisoformat(v["bulletin_date"]) for v in views]
    d0, d1 = min(days), max(days)
    span = max((d1 - d0).days, 1)
    X = np.zeros((len(views), len(names)), dtype=np.float32)
    for i, v in enumerate(views):
        t = v["event_type"] if v["event_type"] in f["event_types"] else "other"
        X[i, col[f"type:{t}"]] = 1
        X[i, col["lang:hi" if v["language"] == "hi" else "lang:en"]] = 1
        X[i, col["date:day"]] = (days[i] - d0).days / span
        wd = 2 * math.pi * days[i].weekday() / 7
        X[i, col["date:weekday_sin"]], X[i, col["date:weekday_cos"]] = math.sin(wd), math.cos(wd)
        amts = cm.mention_quantities({"arguments": {"quantity": v["quantity"], "unit": v["unit"]}})
        if amts:
            kind = amts[0][0]
            X[i, col["qty:log_amount"]] = math.log1p(max(x for k, x in amts if k == kind)) / f["quantity_log_scale"]
            X[i, col[f"qty:{kind}"]] = 1
            X[i, col["qty:several"]] = float(len({k for k, _ in amts}) > 1
                                             or cm.is_aggregate({"arguments": {"substance": v["substance"],
                                                                               "quantity": v["quantity"]}}))
        else:
            X[i, col["qty:missing"]] = 1
        keys = cm.substance_keys(v["substance"], ccfg)
        for k in keys:
            X[i, col[f"subst:{k}"]] = 1
        if not keys:
            X[i, col["subst:unrecognised" if cm.as_text(v["substance"]).strip() else "subst:missing"]] = 1
        for field, n in (("location", f["location_buckets"]), ("agency", f["agency_buckets"])):
            toks = cm.tokens(v[field], ccfg)
            prefix = "loc" if field == "location" else "agency"
            for tok in toks:
                X[i, col[f"{prefix}:{bucket(tok, n)}"]] = 1
            if not toks:
                X[i, col[f"{prefix}:missing"]] = 1
    return X


# --------------------------------------------------------------------------- graph

def build_graph(views: list[dict], split_of: dict, target_ids: set, gcfg: dict, ccfg: dict) -> tuple[list, dict]:
    """Message-passing edges (a, b, rule) with a < b, and their statistics.

    Takes no labels: the topology depends only on the extracted fields, the split
    and the ids of the target pairs (which are removed).
    """
    by_id = {v["mention_id"]: v for v in views}
    raw = []
    if gcfg["graph"]["same_article"]:
        by_article = defaultdict(list)
        for v in views:
            by_article[v["article_id"]].append(v["mention_id"])
        for ms in by_article.values():
            ms = sorted(ms)
            raw += [(a, b, "R1_same_article") for i, a in enumerate(ms) for b in ms[i + 1:]]
    if gcfg["graph"]["same_place"]:
        prep = {}
        for v in views:
            prep[v["mention_id"]] = {
                "_family": ccfg["_family_of"].get(v["event_type"], v["event_type"]),
                "_date": date.fromisoformat(v["bulletin_date"]),
                "_substances": cm.substance_keys(v["substance"], ccfg),
                "_quantities": cm.mention_quantities({"arguments": {"quantity": v["quantity"], "unit": v["unit"]}}),
                "_location": cm.tokens(v["location"], ccfg)}
        by_family = defaultdict(list)
        for mid, p in prep.items():
            by_family[p["_family"]].append(mid)
        for ms in by_family.values():
            ms.sort(key=lambda m: (prep[m]["_date"], m))
            for i, a in enumerate(ms):
                for b in ms[i + 1:]:
                    pa, pb = prep[a], prep[b]
                    if (pb["_date"] - pa["_date"]).days > ccfg["max_days_apart"]:
                        break
                    if by_id[a]["article_id"] == by_id[b]["article_id"]:
                        continue
                    if "conflict" in (cm.compare_substance(pa, pb), cm.compare_quantity(pa, pb)):
                        continue
                    if (cm.jaccard(pa["_location"], pb["_location"]) or 0) > 0:
                        raw.append((min(a, b), max(a, b), "R2_same_place"))
    stats = {"raw": Counter(), "dropped_cross_split": Counter(), "dropped_target_pair": Counter(),
             "kept": {s: Counter() for s in SPLITS}}
    edges = []
    for a, b, rule in sorted(raw):
        stats["raw"][rule] += 1
        if split_of[a] != split_of[b]:
            stats["dropped_cross_split"][rule] += 1
        elif f"{a}__{b}" in target_ids:
            stats["dropped_target_pair"][rule] += 1
        else:
            edges.append((a, b, rule))
            stats["kept"][split_of[a]][rule] += 1
    deg = Counter()
    for a, b, _ in edges:
        deg[a] += 1
        deg[b] += 1
    out = {"raw": dict(stats["raw"]), "dropped_cross_split": dict(stats["dropped_cross_split"]),
           "dropped_target_pair": dict(stats["dropped_target_pair"]), "by_split": {}}
    for s in SPLITS:
        ns = [v["mention_id"] for v in views if split_of[v["mention_id"]] == s]
        out["by_split"][s] = {"nodes": len(ns), "edges": sum(stats["kept"][s].values()),
                              "edges_by_rule": dict(stats["kept"][s]),
                              "isolated_nodes": sum(1 for m in ns if deg[m] == 0),
                              "mean_degree": round(2 * sum(stats["kept"][s].values()) / max(len(ns), 1), 2)}
    return edges, out


def graph_hash(edges, X) -> str:
    h = hashlib.sha256()
    for a, b, r in edges:
        h.update(f"{a}|{b}|{r}\n".encode())
    h.update(np.ascontiguousarray(X).tobytes())
    return h.hexdigest()


def leakage_checks(ids, edges, split_of, target_ids, gold, cand, items) -> dict:
    """Stop the run (LeakageError) if anything can leak labels or cross splits."""
    params = set(inspect.signature(build_graph).parameters) | set(inspect.signature(node_features).parameters)
    checks = {
        "split_covers_mentions_exactly": int(set(split_of) != set(ids)),
        "edges_crossing_splits": sum(split_of[a] != split_of[b] for a, b, _ in edges),
        "edges_that_are_target_pairs": sum(f"{a}__{b}" in target_ids for a, b, _ in edges),
        "labelled_pairs_not_masked": sum(pid not in target_ids for pid in gold),
        "labelled_pairs_crossing_splits": sum(split_of[a] != split_of[b]
                                              for a, _, b in (pid.partition("__") for pid in gold)),
        "graph_or_features_take_labels": int(bool(params & {"gold", "labels", "label", "clusters"})),
        "uncertain_in_supervised_items": sum(g == "UNCERTAIN" for s in items for _, g in items[s]),
        "items_outside_their_split": sum(split_of[cand[pid]["mention_a"]] != s
                                         for s in items for pid, _ in items[s] if pid in cand),
    }
    bad = {k: v for k, v in checks.items() if v}
    if bad:
        raise LeakageError(f"LEAKAGE CHECK FAILED: {bad}")
    return {k: "pass (0)" for k in checks}


# --------------------------------------------------------------------------- model

def make_model(in_dim: int, pair_dim: int, mcfg: dict):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SAGELayer(nn.Module):
        """h_v' = W_self h_v + W_neigh mean_{u in N(v)} h_u (mean of nothing = 0); A = (src, dst, 1/degree)."""
        def __init__(self, i, o):
            super().__init__()
            self.self_lin = nn.Linear(i, o)
            self.neigh_lin = nn.Linear(i, o, bias=False)

        def forward(self, h, A):
            src, dst, inv_deg = A
            agg = torch.zeros_like(h).index_add_(0, dst, h[src]) * inv_deg
            return self.self_lin(h) + self.neigh_lin(agg)

    class EdgeClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            h = mcfg["hidden"]
            self.layers = nn.ModuleList([SAGELayer(in_dim if k == 0 else h, h) for k in range(mcfg["layers"])])
            self.dropout = mcfg["dropout"]
            self.decoder = nn.Sequential(nn.Linear(4 * h + pair_dim, mcfg["decoder_hidden"]), nn.ReLU(),
                                         nn.Dropout(mcfg["dropout"]), nn.Linear(mcfg["decoder_hidden"], 1))

        def embed(self, x, A):
            h = x
            for k, layer in enumerate(self.layers):
                h = layer(h, A)
                if k < len(self.layers) - 1:
                    h = F.dropout(F.relu(h), self.dropout, self.training)
            return h

        def forward(self, x, A, ia, ib, z):
            h = self.embed(x, A)
            ha, hb = h[ia], h[ib]
            return self.decoder(torch.cat([ha, hb, (ha - hb).abs(), ha * hb, z], dim=1)).squeeze(1)

    return EdgeClassifier()


def set_determinism(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def average_precision(y_true, scores) -> float:
    from sklearn.metrics import average_precision_score
    y = np.asarray(y_true, dtype=int)
    if y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, np.asarray(scores, dtype=float)))


def dev_threshold(items, scores) -> float:
    """Threshold with the best pair F1 on the dev items (ties: the higher one).

    items: [(pair_id, gold)] without UNCERTAIN, including blocked pairs (never
    predicted); scores: pair_id -> score for candidate pairs only.
    """
    best = (-1.0, 1.01)
    for t in sorted({scores[pid] for pid, _ in items if pid in scores}):
        f = rb.pair_scores(items, {pid for pid, _ in items if pid in scores and scores[pid] >= t})["f1"]
        if (f, t) > best:
            best = (f, t)
    return best[1]


class TestGuard:
    """Lets test pairs be scored exactly once, and only after the model is frozen."""
    def __init__(self):
        self.frozen, self.calls = False, 0

    def freeze(self):
        self.frozen = True

    def use(self):
        if not self.frozen:
            raise LeakageError("test scored before the model and threshold were frozen")
        self.calls += 1
        if self.calls > 1:
            raise LeakageError("test scored more than once")




def neighbour_index(n: int, edge_index: list[tuple[int, int]]):
    """(src, dst, 1/degree) for mean aggregation over undirected edges; a node
    without edges aggregates nothing (zero vector)."""
    import torch
    src = [i for i, j in edge_index] + [j for i, j in edge_index]
    dst = [j for i, j in edge_index] + [i for i, j in edge_index]
    deg = torch.zeros(n, 1)
    for d in dst:
        deg[d, 0] += 1
    return (torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long), 1.0 / deg.clamp(min=1.0))


def train_seed(seed, X, A, pairs, labels, dev_items, tcfg, mcfg, guard: TestGuard, init_state=None) -> dict:
    """Train one model for one seed, pick the epoch and threshold on dev, then score test once.

    pairs[s]: {"ids", "ia", "ib", "z"} for every candidate pair of split s.
    labels: {"train": {pair_id: 1/0}, "dev": {pair_id: 1/0}}; test labels are never passed in.
    dev_items: [(pair_id, gold)] of dev without UNCERTAIN (blocked pairs included), for the threshold.
    init_state: optional weights to start from (pre-training, scripts/run_gnn_pretraining.py);
    None = random initialisation from the seed.
    """
    import torch
    set_determinism(seed)
    t0 = time.time()
    x = torch.tensor(X)
    model = make_model(X.shape[1], pairs["train"]["z"].shape[1], mcfg)
    if init_state is not None:
        model.load_state_dict(init_state)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tr, dv = pairs["train"], pairs["dev"]
    tr_k = torch.tensor([k for k, pid in enumerate(tr["ids"]) if pid in labels["train"]], dtype=torch.long)
    y_tr = torch.tensor([labels["train"][tr["ids"][k]] for k in tr_k.tolist()], dtype=torch.float32)
    dv_k = [k for k, pid in enumerate(dv["ids"]) if pid in labels["dev"]]
    y_dv = [labels["dev"][dv["ids"][k]] for k in dv_k]
    pos = float(y_tr.sum())
    pw = (len(y_tr) - pos) / pos if tcfg["class_weighted_bce"] and pos else 1.0
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"])

    def predict(s):
        model.eval()
        with torch.no_grad():
            p = pairs[s]
            return torch.sigmoid(model(x, A, p["ia"], p["ib"], p["z"])).numpy()

    best_ap, best_state, best_epoch, wait, history = -1.0, None, 0, 0, []
    for epoch in range(1, tcfg["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x, A, tr["ia"][tr_k], tr["ib"][tr_k], tr["z"][tr_k]), y_tr)
        loss.backward()
        opt.step()
        ap = average_precision(y_dv, predict("dev")[dv_k])
        history.append([epoch, round(float(loss), 5), round(ap, 5)])
        if ap > best_ap:
            best_ap, best_epoch, wait = ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= tcfg["patience"]:
                break
    model.load_state_dict(best_state)
    dev_scores = dict(zip(dv["ids"], predict("dev").tolist()))
    threshold = dev_threshold(dev_items, dev_scores)
    guard.freeze()                       # epoch, weights and threshold are fixed from here on
    guard.use()
    test_scores = dict(zip(pairs["test"]["ids"], predict("test").tolist()))
    return {"seed": seed, "best_epoch": best_epoch, "epochs_run": len(history), "best_dev_pr_auc": round(best_ap, 4),
            "threshold": threshold, "pos_weight": round(pw, 4), "trainable_parameters": n_params,
            "train_pairs": len(y_tr), "train_same": int(pos), "history": history,
            "scores": {"dev": dev_scores, "test": test_scores}, "state": best_state,
            "runtime_seconds": round(time.time() - t0, 2)}


# --------------------------------------------------------------------------- data

def sha256(path: Path) -> str:
    return pkgmod.sha256(path)


def load_inputs(args, gcfg: dict) -> dict:
    """Mentions, candidate pairs, labels, split, node features and the graph."""
    ccfg = cm.load_config(args.config)
    coref_dir = args.out_dir / args.name
    inputs = json.loads((coref_dir / "inputs.json").read_text(encoding="utf-8"))
    run_paths = [cm._ROOT / p for p in inputs["run_paths"]]
    mentions, _ = cm.load_mentions(run_paths, ccfg)
    by_id = {m["mention_id"]: m for m in mentions}
    lang = {m: ("hi" if pkgmod.is_hindi(by_id[m]) else "en") for m in by_id}
    cand = {p["pair_id"]: p for p in cm.read_jsonl(coref_dir / "coreference_pairs.jsonl")}
    gold = rb.load_gold(args, coref_dir)
    split_dir = args.split_dir or (ROOT / "validation" / f"splits-{args.name}-v0.1")
    srows = rb.read_csv(split_dir / "split_mentions.csv")
    split_of = {r["mention_id"]: r["split"] for r in srows}
    comp_of = {r["mention_id"]: r["component"] for r in srows}
    split_pair_ids = {r["pair_id"] for r in rb.read_csv(split_dir / "split_pairs.csv")}
    for pid in gold:
        a, _, b = pid.partition("__")
        if a not in by_id or b not in by_id:
            raise SystemExit(f"ERROR: labelled pair {pid} refers to an unknown mention")
    # every pair that is or may be scored or labelled is a target pair (ids only, never label values)
    target_ids = set(cand) | split_pair_ids | set(cm.all_labels(coref_dir)) | set(gold)

    ids = sorted(by_id)
    views = [node_view(by_id[m], lang[m]) for m in ids]
    X = node_features(views, gcfg, ccfg)
    edges, gstats = build_graph(views, split_of, target_ids, gcfg, ccfg)

    labelled = {s: [] for s in SPLITS}           # non-UNCERTAIN gold pairs, incl. blocked ones
    for pid, g in sorted(gold.items()):
        if g["label"] != "UNCERTAIN":
            labelled[split_of[pid.split("__")[0]]].append((pid, g["label"]))
    sup = {s: [(pid, g) for pid, g in labelled[s] if pid in cand] for s in SPLITS}
    checks = leakage_checks(ids, edges, split_of, target_ids, gold, cand, sup)

    # the 13 logistic-regression pair features, standardised on the labelled train pairs (as LR)
    vec = {pid: rb.vector(p, lang) for pid, p in cand.items()}
    Ztr = np.array([vec[pid] for pid, _ in sup["train"]], dtype=float)
    mu, sd = Ztr.mean(0), Ztr.std(0)
    sd[sd == 0] = 1.0
    cand_by_split = {s: sorted(pid for pid, p in cand.items() if split_of[p["mention_a"]] == s) for s in SPLITS}
    return {"ccfg": ccfg, "coref_dir": coref_dir, "inputs": inputs, "run_paths": run_paths, "split_dir": split_dir,
            "by_id": by_id, "lang": lang, "cand": cand, "gold": gold, "split_of": split_of, "comp_of": comp_of,
            "ids": ids, "X": X, "edges": edges, "graph_stats": gstats, "graph_hash": graph_hash(edges, X),
            "target_ids": target_ids, "labelled": labelled, "sup": sup, "leakage_checks": checks,
            "vec": vec, "z_mean": mu, "z_std": sd, "cand_by_split": cand_by_split}


def pair_tensors(d: dict) -> dict:
    import torch
    pos = {m: i for i, m in enumerate(d["ids"])}
    out = {}
    for s in SPLITS:
        pids = d["cand_by_split"][s]
        z = (np.array([d["vec"][p] for p in pids], dtype=float).reshape(-1, 13) - d["z_mean"]) / d["z_std"]
        out[s] = {"ids": pids,
                  "ia": torch.tensor([pos[d["cand"][p]["mention_a"]] for p in pids], dtype=torch.long),
                  "ib": torch.tensor([pos[d["cand"][p]["mention_b"]] for p in pids], dtype=torch.long),
                  "z": torch.tensor(z, dtype=torch.float32)}
    return out


# --------------------------------------------------------------------------- baselines and evaluation

def baselines(d: dict) -> dict:
    """Predictions and scores of the comparison baselines, computed exactly as run_baselines.py,
    plus logreg_dev_threshold (logistic regression with its threshold tuned on dev, as the GNN)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    cand, cfg, vec = d["cand"], d["ccfg"], d["vec"]
    score = {pid: p["score"] for pid, p in cand.items()}
    train_items = d["sup"]["train"]
    out = {"rule_default": {"pred": {pid for pid, p in cand.items() if p["suggested_label"] == "SAME_EVENT"},
                            "scores": score, "settings": {"threshold": cfg["thresholds"]["same_event"]}}}
    thr = rb.best_threshold(train_items, score)
    out["rule_tuned"] = {"pred": {pid for pid in cand if score[pid] >= thr}, "scores": score,
                         "settings": {"threshold": thr, "tuned_on": "train"}}
    X = np.array([vec[pid] for pid, _ in train_items], dtype=float)
    y = np.array([g == "SAME_EVENT" for _, g in train_items])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
    model.fit(X, y)
    ids = sorted(cand)
    prob = dict(zip(ids, model.predict_proba(np.array([vec[p] for p in ids], dtype=float))[:, 1].tolist()))
    out["logreg"] = {"pred": {pid for pid in ids if prob[pid] >= 0.5}, "scores": prob,
                     "settings": {"threshold": 0.5, "C": 1.0, "class_weight": "balanced"}}
    t = dev_threshold(d["labelled"]["dev"], {p: prob[p] for p in d["cand_by_split"]["dev"]})
    out["logreg_dev_threshold"] = {"pred": {pid for pid in ids if prob[pid] >= t}, "scores": prob,
                                   "settings": {"threshold": round(t, 6), "tuned_on": "dev"}}
    return out


def split_context(d: dict, s: str) -> dict:
    """Everything the scorer needs for split s: gold events, components and labelled pairs."""
    ms = [m for m in d["ids"] if d["split_of"][m] == s]
    mset = set(ms)
    gold_same = [tuple(pid.split("__")) for pid, g in d["gold"].items() if g["label"] == "SAME_EVENT"]
    comp_ms = defaultdict(list)
    for m in ms:
        comp_ms[d["comp_of"][m]].append(m)
    comp_items = defaultdict(list)
    for pid, g in d["labelled"][s]:
        comp_items[d["comp_of"][pid.split("__")[0]]].append((pid, g))
    links_in = [l for l in gold_same if l[0] in mset]
    return {"ms": ms, "mset": mset, "labelled": d["labelled"][s], "key": rb.closure(ms, links_in),
            "comp_ms": comp_ms, "comp_items": comp_items,
            "gl": {c: rb.closure(comp_ms[c], [l for l in links_in if d["comp_of"][l[0]] == c]) for c in comp_ms}}


def evaluate(d: dict, ctx: dict, pred: set, scores: dict | None, seed: int) -> dict:
    """Pair P/R/F1 (UNCERTAIN excluded; blocked pairs count as predicted different), PR-AUC on
    labelled candidate pairs, MUC/B3/CEAF-e/LEA/CoNLL after transitive closure, scores by
    language group and bootstrap 95% intervals over split components (run_baselines.py code)."""
    cand, lang = d["cand"], d["lang"]
    links = [(cand[p]["mention_a"], cand[p]["mention_b"]) for p in sorted(pred) if cand[p]["mention_a"] in ctx["mset"]]
    resp = rb.closure(ctx["ms"], links)
    r = {"pairs": rb.pair_scores(ctx["labelled"], pred), "coref": metrics.score(ctx["key"], resp),
         "predicted_links": len(links), "predicted_multi_mention_clusters": sum(len(c) > 1 for c in resp)}
    if scores is not None:
        lab = [(p, g) for p, g in ctx["labelled"] if p in cand]
        r["pr_auc"] = round(100 * average_precision([g == "SAME_EVENT" for _, g in lab], [scores[p] for p, _ in lab]), 1)
    groups = defaultdict(list)
    for pid, g in ctx["labelled"]:
        a, _, c = pid.partition("__")
        groups["lang:" + lang[a] if lang[a] == lang[c] else "lang:cross"].append((pid, g))
    r["pairs_by_group"] = {k: rb.pair_scores(v, pred) for k, v in sorted(groups.items())}
    pl = {c: rb.closure(ctx["comp_ms"][c], [l for l in links if d["comp_of"][l[0]] == c]) for c in ctx["comp_ms"]}
    # a fresh generator per call: every model is resampled with the same components (paired bootstrap)
    r.update(rb.bootstrap(ctx["comp_items"], ctx["comp_ms"], pred, ctx["gl"], pl, random.Random(seed)))
    return r


def flat(r: dict) -> dict:
    """The headline numbers of one evaluation."""
    p, c = r["pairs"], r["coref"]
    cross = r["pairs_by_group"].get("lang:cross", {})
    return {"pair_n": p["n"], "gold_same": p["gold_same"], "tp": p["tp"], "fp": p["fp"], "fn": p["fn"],
            "precision": p["precision"], "recall": p["recall"], "f1": p["f1"], "pr_auc": r.get("pr_auc", ""),
            "muc_f1": c["muc"]["f1"], "b3_f1": c["b3"]["f1"], "ceafe_f1": c["ceafe"]["f1"], "lea_f1": c["lea"]["f1"],
            "conll_f1": c["conll_f1"], "cross_lingual_gold_same": cross.get("gold_same", 0),
            "cross_lingual_tp": cross.get("tp", 0), "cross_lingual_f1": cross.get("f1", ""),
            "pair_f1_ci": r["pair_f1_ci"], "conll_f1_ci": r["conll_f1_ci"]}


AGG = ("precision", "recall", "f1", "pr_auc", "muc_f1", "b3_f1", "ceafe_f1", "lea_f1", "conll_f1",
       "cross_lingual_tp", "cross_lingual_f1")


def aggregate(rows: list[dict]) -> dict:
    out = {}
    for k in AGG:
        xs = [float(r[k]) for r in rows if r[k] != ""]
        if xs:
            out[k] = {"mean": round(statistics.mean(xs), 1),
                      "sd": round(statistics.stdev(xs), 1) if len(xs) > 1 else 0.0,
                      "min": min(xs), "max": max(xs)}
    return out


def check_baselines_match(d: dict, args, base_eval: dict) -> str:
    """The baselines recomputed here must equal the committed run_baselines.py results."""
    ref_dir = ROOT / "validation" / f"baselines-{args.name}-v0.1"
    if args.labels != "current":
        ref_dir = ref_dir.with_name(ref_dir.name + "-independent")
    ref_file = ref_dir / "baseline_results.json"
    if not ref_file.is_file():
        return f"not checked: {ref_file.relative_to(ROOT)} not found (run scripts/run_baselines.py with the same labels)"
    ref = json.loads(ref_file.read_text(encoding="utf-8"))["splits"]
    bad = []
    for b in ("rule_default", "rule_tuned", "logreg"):
        for s in ("dev", "test"):
            mine, theirs = base_eval[b][s], ref[s]["baselines"][b]
            if (mine["pairs"]["f1"], mine["coref"]["conll_f1"]) != (theirs["pairs"]["f1"], theirs["coref"]["conll_f1"]):
                bad.append(f"{b}/{s}")
    if bad:
        raise SystemExit(f"ERROR: recomputed baselines differ from {ref_file}: {bad}")
    return f"pair F1 and CoNLL F1 of rule_default, rule_tuned, logreg on dev and test equal {ref_file.relative_to(ROOT)}"


# --------------------------------------------------------------------------- provenance

def git_commit() -> dict:
    try:
        sha = subprocess.run(["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-c", f"safe.directory={ROOT}", "-C", str(ROOT), "status", "--porcelain",
                                "--untracked-files=no"], capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": sha, "uncommitted_changes_to_tracked_files": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "uncommitted_changes_to_tracked_files": None}


def rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def input_hashes(d: dict, args) -> dict:
    files = [ROOT / "validation" / "working-a-full" / "annotations.jsonl", ROOT / "validation" / "liquor-20" / "annotations.jsonl",
             d["split_dir"] / "split_mentions.csv", d["split_dir"] / "split_pairs.csv", d["split_dir"] / "split_report.json",
             ROOT / "validation" / f"coreference-{args.name}" / "pairs.csv",
             d["coref_dir"] / "inputs.json", d["coref_dir"] / "coreference_pairs.jsonl"]
    files += [p / "accepted_mentions.jsonl" for p in d["run_paths"]]
    files += [d["coref_dir"] / f for f in cm.LABEL_FILES]
    if args.labels != "current":
        files.append(Path(args.labels))
    return {rel(f): sha256(f) for f in files if Path(f).is_file()}


def code_hashes(args) -> dict:
    files = [HERE / f"{n}.py" for n in ("run_gnn_edge_classifier", "run_baselines", "cluster_event_mentions",
                                        "coref_metrics", "make_splits", "make_annotation_package", "check_event_mentions")]
    files += [HERE / "run_gnn_edge_classifier.sh", args.gnn_config, args.config]
    return {rel(f): sha256(f) for f in files if Path(f).is_file()}


# --------------------------------------------------------------------------- main

def run(args) -> int:
    """Build the graph, check for leakage, train every seed, evaluate, write the bundle."""
    import torch
    t_start = time.time()
    gcfg = yaml.safe_load(Path(args.gnn_config).read_text(encoding="utf-8"))
    seeds = args.seeds or gcfg["training"]["seeds"]
    d = load_inputs(args, gcfg)
    provisional = args.labels == "current"
    print(f"{len(d['ids'])} mentions, {d['X'].shape[1]} node features, {len(d['edges'])} edges, "
          f"{len(d['target_ids'])} target pairs masked; leakage checks passed")
    for s in SPLITS:
        g = d["graph_stats"]["by_split"][s]
        print(f"  {s:5s} nodes {g['nodes']:5d} edges {g['edges']:5d} {g['edges_by_rule']} isolated {g['isolated_nodes']}")

    pt = pair_tensors(d)
    pos = {m: i for i, m in enumerate(d["ids"])}
    edge_index = [(pos[a], pos[b]) for a, b, _ in d["edges"]]
    graphs = {"graphsage": neighbour_index(len(d["ids"]), edge_index), "graphsage_no_edges": neighbour_index(len(d["ids"]), [])}
    models = [m for m in MODELS if m != "graphsage_no_edges" or gcfg.get("ablation_no_edges", True)]
    labels = {s: {pid: int(g == "SAME_EVENT") for pid, g in d["sup"][s]} for s in ("train", "dev")}
    ctx = {s: split_context(d, s) for s in ("dev", "test")}
    bseed = gcfg["evaluation"]["bootstrap_seed"]
    if gcfg["evaluation"]["bootstrap_resamples"] != rb.BOOTSTRAP:
        raise SystemExit("ERROR: bootstrap_resamples must equal run_baselines.BOOTSTRAP for a like-for-like comparison")

    ckpt_dir = cm.DEFAULT_DIR / "gnn" / (args.name + ("" if provisional else "-independent"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    runs, checkpoints, pred_rows, csv_rows = {}, {}, [], []
    for model_name in models:
        runs[model_name] = []
        for seed in seeds:
            guard = TestGuard()
            r = train_seed(seed, d["X"], graphs[model_name], pt, labels, d["labelled"]["dev"],
                           gcfg["training"], gcfg["model"], guard)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            r["peak_memory_mb_process"] = round(rss / (1024 * 1024 if sys.platform == "darwin" else 1024))
            ck = ckpt_dir / f"{model_name}_seed{seed}.pt"
            torch.save(r.pop("state"), ck)
            checkpoints[rel(ck)] = sha256(ck)
            r["eval"] = {}
            for s in ("dev", "test"):
                sc = r["scores"][s]
                pred = {p for p, v in sc.items() if v >= r["threshold"]}
                r["eval"][s] = evaluate(d, ctx[s], pred, sc, bseed)
                for p in sorted(sc):
                    pred_rows.append({"pair_id": p, "split": s, "model": model_name, "seed": seed,
                                      "score": f"{sc[p]:.6f}", "threshold": f"{r['threshold']:.6f}",
                                      "predicted": "SAME_EVENT" if p in pred else "DIFFERENT_EVENT"})
                csv_rows.append({"model": model_name, "seed": seed, "split": s, **flat(r["eval"][s]),
                                 "best_epoch": r["best_epoch"], "threshold": round(r["threshold"], 6),
                                 "runtime_s": r["runtime_seconds"]})
            del r["scores"]
            runs[model_name].append(r)
            e = r["eval"]
            print(f"{model_name:19s} seed {seed:4d}: epoch {r['best_epoch']:3d}/{r['epochs_run']:3d} "
                  f"thr {r['threshold']:.3f}  dev F1 {e['dev']['pairs']['f1']:5.1f} CoNLL {e['dev']['coref']['conll_f1']:5.1f}"
                  f"  test F1 {e['test']['pairs']['f1']:5.1f} CoNLL {e['test']['coref']['conll_f1']:5.1f}  {r['runtime_seconds']} s")

    t = time.time()
    base = baselines(d)
    base_eval = {b: {s: evaluate(d, ctx[s], base[b]["pred"], {p: base[b]["scores"][p] for p in d["cand_by_split"][s]}, bseed)
                     for s in ("dev", "test")} for b in BASELINES}
    base_check = check_baselines_match(d, args, base_eval)
    for b in BASELINES:
        for s in ("dev", "test"):
            csv_rows.append({"model": b, "seed": "", "split": s, **flat(base_eval[b][s]),
                             "best_epoch": "", "threshold": base[b]["settings"]["threshold"], "runtime_s": ""})
            for p in d["cand_by_split"][s]:
                pred_rows.append({"pair_id": p, "split": s, "model": b, "seed": "",
                                  "score": f"{base[b]['scores'][p]:.6f}", "threshold": base[b]["settings"]["threshold"],
                                  "predicted": "SAME_EVENT" if p in base[b]["pred"] else "DIFFERENT_EVENT"})
    print(f"baselines evaluated in {time.time() - t:.1f} s; {base_check}")

    summary = {}
    for m in models:
        summary[m] = {}
        for s in ("dev", "test"):
            rows = [x for x in csv_rows if x["model"] == m and x["split"] == s]
            summary[m][s] = aggregate(rows)
    for m in models:
        for s in ("dev", "test"):
            agg = summary[m][s]
            csv_rows.append({"model": m, "seed": "mean", "split": s, **{k: v["mean"] for k, v in agg.items()}})
            csv_rows.append({"model": m, "seed": "sd", "split": s, **{k: v["sd"] for k, v in agg.items()}})

    comparison = {}
    for s in ("dev", "test"):
        lr = flat(base_eval["logreg"][s])
        gs = [x for x in csv_rows if x["model"] == "graphsage" and x["split"] == s and isinstance(x["seed"], int)]
        ne = {x["seed"]: x for x in csv_rows if x["model"] == "graphsage_no_edges" and x["split"] == s
              and isinstance(x["seed"], int)}
        comparison[s] = {
            "logreg_pair_f1": lr["f1"], "logreg_conll_f1": lr["conll_f1"],
            "seeds_graphsage_pair_f1_above_logreg": sum(x["f1"] > lr["f1"] for x in gs),
            "seeds_graphsage_conll_f1_above_logreg": sum(x["conll_f1"] > lr["conll_f1"] for x in gs),
            "seeds_graphsage_pair_f1_above_no_edges": sum(x["f1"] > ne[x["seed"]]["f1"] for x in gs if x["seed"] in ne),
            "seeds": len(gs)}

    import scipy
    import sklearn
    out = ROOT / "validation" / f"gnn-{args.name}-v0.1"
    if not provisional:
        out = out.with_name(out.name + "-independent")
    out.mkdir(parents=True, exist_ok=True)
    one = runs["graphsage"][0]
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "platform": platform.platform(),
           "machine": platform.machine(), "hardware": args.hardware, "torch_threads": torch.get_num_threads()}
    rep = {
        "name": args.name, "labels": args.labels, "provisional": provisional,
        "label_note": ("PROVISIONAL: current labels (Claude + manual, not independent); the reviewer saw the rule "
                       "suggestion" if provisional else "independent labels"),
        "label_sources": dict(Counter(g["source"] for g in d["gold"].values())),
        "split_dir": rel(d["split_dir"]),
        "config": gcfg, "node_features": {"dimensions": int(d["X"].shape[1]),
                                          "names": feature_names(gcfg, d["ccfg"])},
        "pair_features": rb.FEATURE_NAMES,
        "graph": {**d["graph_stats"], "target_pairs_masked": len(d["target_ids"]), "graph_sha256": d["graph_hash"],
                  "target_pair_edges_in_message_passing": 0},
        "leakage_checks": {**d["leakage_checks"], "test_scored_once_per_run_after_freezing": "pass"},
        "supervision": {s: {"labelled_candidate_pairs": len(d["sup"][s]),
                            "same_event": sum(g == "SAME_EVENT" for _, g in d["sup"][s]),
                            "uncertain_excluded": sum(1 for pid, g in d["gold"].items() if g["label"] == "UNCERTAIN"
                                                      and d["split_of"][pid.split("__")[0]] == s)} for s in SPLITS},
        "trainable_parameters": one["trainable_parameters"],
        "runs": runs, "summary": summary,
        "baselines": {b: {"settings": base[b]["settings"], **{s: base_eval[b][s] for s in ("dev", "test")}}
                      for b in BASELINES},
        "baseline_check": base_check, "comparison_with_logreg": comparison,
        "runtime_seconds_total": round(time.time() - t_start, 1),
        "peak_memory_mb_process": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                        / (1024 * 1024 if sys.platform == "darwin" else 1024)),
        "environment": env,
    }
    manifest = {"name": args.name, "labels": args.labels, "provisional": provisional, "command": " ".join(sys.argv),
                "regenerate": "bash scripts/run_gnn_edge_classifier.sh" + ("" if provisional else f" --labels {args.labels}"),
                "git": git_commit(), "seeds": seeds, "config_sha256": sha256(Path(args.gnn_config)),
                "code_sha256": code_hashes(args), "input_sha256": input_hashes(d, args),
                "graph_sha256": d["graph_hash"],
                "checkpoints_sha256": checkpoints, "checkpoints_note": "not committed; regenerate with the command above",
                "environment": env}
    (out / "gnn_results.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=_json), encoding="utf-8")
    cols = ["model", "seed", "split", "pair_n", "gold_same", "tp", "fp", "fn", "precision", "recall", "f1", "pr_auc",
            "muc_f1", "b3_f1", "ceafe_f1", "lea_f1", "conll_f1", "cross_lingual_gold_same", "cross_lingual_tp",
            "cross_lingual_f1", "pair_f1_ci", "conll_f1_ci", "best_epoch", "threshold", "runtime_s"]
    pkgmod.write_csv(out / "gnn_results.csv", csv_rows, cols)
    pkgmod.write_csv(out / "predictions.csv", pred_rows, ["pair_id", "split", "model", "seed", "score", "threshold", "predicted"])
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=_json), encoding="utf-8")
    (out / "gnn_report.md").write_text(render(rep, manifest), encoding="utf-8")
    names = ["gnn_results.json", "gnn_results.csv", "predictions.csv", "run_manifest.json", "gnn_report.md"]
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / n)}  {n}\n" for n in names), encoding="utf-8")
    print(render(rep, manifest))
    print(f"Output: {rel(out)}")
    return 0


def _json(o):
    """numpy scalars to plain Python numbers for json.dumps."""
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def ms(agg: dict, k: str) -> str:
    return f"{agg[k]['mean']} ± {agg[k]['sd']}" if k in agg else "–"


def render(rep: dict, man: dict) -> str:
    """gnn_report.md from the results dictionary."""
    L = [f"# GraphSAGE edge classifier, {rep['name']} v0.1", ""]
    if rep["provisional"]:
        L += ["> **PROVISIONAL.** Gold = current labels (Claude + manual, not independent; the reviewer saw the "
              "rule suggestion). Rerun with `--labels PATH` when the adjudicated independent labels exist.", ""]
    L += [f"Commit `{man['git']['commit']}`"
          + (" (with uncommitted changes)" if man["git"]["uncommitted_changes_to_tracked_files"] else "")
          + f", config sha256 `{man['config_sha256'][:12]}`, graph sha256 `{rep['graph']['graph_sha256'][:12]}`, "
          f"seeds {', '.join(map(str, man['seeds']))}.",
          "Pair scores exclude UNCERTAIN; blocked labelled pairs count as predicted different. PR-AUC is on labelled "
          "candidate pairs. Coreference metrics include singletons. Intervals: 95%, bootstrap over split components "
          "(1000 resamples, the same resamples for every model).", "",
          "## Graph", "",
          f"{rep['node_features']['dimensions']} node features; {rep['graph']['target_pairs_masked']} target pairs "
          f"removed from message passing; raw edges {rep['graph']['raw']}; dropped as cross-split "
          f"{rep['graph']['dropped_cross_split']}; dropped as target pairs {rep['graph']['dropped_target_pair']}.", "",
          "| split | nodes | R1 same article | R2 same place | edges | isolated nodes | mean degree |",
          "|---|---|---|---|---|---|---|"]
    for s, g in rep["graph"]["by_split"].items():
        L.append(f"| {s} | {g['nodes']} | {g['edges_by_rule'].get('R1_same_article', 0)} | "
                 f"{g['edges_by_rule'].get('R2_same_place', 0)} | {g['edges']} | {g['isolated_nodes']} | {g['mean_degree']} |")
    L += ["", "Leakage checks: " + ", ".join(f"{k} {v}" for k, v in rep["leakage_checks"].items()) + ".", ""]
    for s in ("dev", "test"):
        sup = rep["supervision"][s]
        L += [f"## {s}: {sup['labelled_candidate_pairs']} labelled candidate pairs ({sup['same_event']} SAME_EVENT)", "",
              "| model | pair P | pair R | pair F1 | PR-AUC | MUC | B³ | CEAF-e | LEA | CoNLL | Hindi–English TP |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, agg in rep["summary"].items():
            a = agg[s]
            L.append(f"| {m} (mean ± sd, {len(rep['runs'][m])} seeds) | {ms(a, 'precision')} | {ms(a, 'recall')} | "
                     f"{ms(a, 'f1')} | {ms(a, 'pr_auc')} | {ms(a, 'muc_f1')} | {ms(a, 'b3_f1')} | {ms(a, 'ceafe_f1')} | "
                     f"{ms(a, 'lea_f1')} | {ms(a, 'conll_f1')} | {ms(a, 'cross_lingual_tp')} |")
        for b, x in rep["baselines"].items():
            p, c = x[s]["pairs"], x[s]["coref"]
            cross = x[s]["pairs_by_group"].get("lang:cross", {})
            L.append(f"| {b} | {p['precision']} | {p['recall']} | {p['f1']} {x[s]['pair_f1_ci']} | {x[s].get('pr_auc', '–')} | "
                     f"{c['muc']['f1']} | {c['b3']['f1']} | {c['ceafe']['f1']} | {c['lea']['f1']} | "
                     f"{c['conll_f1']} {x[s]['conll_f1_ci']} | {cross.get('tp', 0)} of {cross.get('gold_same', 0)} |")
        L += ["", "Per seed:", "", "| model | seed | best epoch | threshold | pair F1 [95%] | PR-AUC | CoNLL [95%] | Hindi–English TP |",
              "|---|---|---|---|---|---|---|---|"]
        for m, rs in rep["runs"].items():
            for r in rs:
                e = r["eval"][s]
                cross = e["pairs_by_group"].get("lang:cross", {})
                L.append(f"| {m} | {r['seed']} | {r['best_epoch']} | {r['threshold']:.3f} | {e['pairs']['f1']} "
                         f"{e['pair_f1_ci']} | {e.get('pr_auc')} | {e['coref']['conll_f1']} {e['conll_f1_ci']} | "
                         f"{cross.get('tp', 0)} of {cross.get('gold_same', 0)} |")
        c = rep["comparison_with_logreg"][s]
        L += ["", f"GraphSAGE pair F1 above logistic regression ({c['logreg_pair_f1']}) in "
              f"{c['seeds_graphsage_pair_f1_above_logreg']} of {c['seeds']} seeds; CoNLL F1 above "
              f"({c['logreg_conll_f1']}) in {c['seeds_graphsage_conll_f1_above_logreg']} of {c['seeds']}; "
              f"pair F1 above the no-edge ablation in {c['seeds_graphsage_pair_f1_above_no_edges']} of {c['seeds']}.", ""]
    e = rep["environment"]
    first = rep["runs"]["graphsage"]
    L += ["## Cost and settings", "",
          f"Trainable parameters {rep['trainable_parameters']:,}. Training time per seed (GraphSAGE): "
          + ", ".join(f"{r['runtime_seconds']} s" for r in first)
          + f". Whole run {rep['runtime_seconds_total']} s including baselines and bootstrap; peak memory of the process "
          f"{rep['peak_memory_mb_process']} MB. Python {e['python']}, torch {e['torch']} (CPU, {e['torch_threads']} thread), "
          f"numpy {e['numpy']}, scikit-learn {e['scikit-learn']}; {e['platform']}; {e['hardware']}.", "",
          f"Baselines: {rep['baseline_check']}. Settings: "
          + "; ".join(f"{b} " + ", ".join(f"{k} {v}" for k, v in x["settings"].items()) for b, x in rep["baselines"].items())
          + ". `logreg_dev_threshold` is an extra control: the same logistic regression with its threshold tuned on dev, "
            "as the GNN's.", ""]
    return "\n".join(L)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="working-a")
    ap.add_argument("--labels", default="current", help="'current' or a final_independent_labels.csv")
    ap.add_argument("--split-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=cm.DEFAULT_DIR / "coreference")
    ap.add_argument("--config", type=Path, default=cm.DEFAULT_CONFIG, help="coreference config")
    ap.add_argument("--gnn-config", type=Path, default=DEFAULT_GNN_CONFIG)
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override the seeds of the config")
    ap.add_argument("--hardware", default="unknown")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
