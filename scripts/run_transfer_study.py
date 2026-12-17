#!/usr/bin/env python3
"""Transfer, overfitting and ECB+ test study (Issue #10, the professor's questions of 2026-12-13).

  python scripts/run_transfer_study.py --name working-a [--labels current|PATH]          # parts A-C
  python scripts/run_transfer_study.py --name working-a --part text                     # part D (~3 h)
  python scripts/run_transfer_study.py --name working-a --part report                   # rebuild the report

A. Logistic regression with and without public data, with and without sentence embeddings.
   Features: the 13 rule-based pair features (run_baselines.py), or those + 1 embedding feature
   (`emb_cosine`, cosine similarity of the two mentions' frozen multilingual MiniLM embeddings of
   "trigger | sentence", the encoder of config/text_pretraining.yaml). Variants, per feature set:
     idte              trained on IDTE train (= the committed baseline with 13 features)
     <src>_only        trained on the public train split only, applied to IDTE (zero-shot)
     <src>+idte        trained on both, each dataset weighted to the same total (data augmentation)
     <src>->idte       pre-trained on <src>, then fine-tuned on IDTE with an L2 prior centred on the
                       pre-trained weights (the linear-model form of pre-training + fine-tuning)
   <src> = ecb (ECB+) or gvc (Gun Violence Corpus): the public data of run_gnn_pretraining.py.
   All variants: features standardised with the IDTE-train scaler, class-balanced weights, C = 1,
   threshold tuned on IDTE dev (as the GNN and text models), test scored once. The committed baseline
   (threshold 0.5) is shown for reference.
B. Overfitting: train vs dev vs test scores of every IDTE model; logistic regression over C; a
   learning curve (25 / 50 / 75 / 100 % of the train components, 20 draws each).
C. Every model on the ECB+ test split, never used before: the lemma-heuristic candidate pairs of the
   test topics. Gold same-event pairs the heuristic misses count as false negatives. Each model's
   threshold is tuned on ECB+ dev. Pair P/R/F1, PR-AUC (candidates) and CoNLL F1 (transitive closure,
   all test mentions, singletons included). Models: rule score, logistic-regression variants, every
   saved GraphSAGE checkpoint (with and without pre-training, with and without embeddings), and two
   references: every candidate linked (the lemma heuristic alone) and no links.
D. (--part text) The text model pre-trained on ECB+ (saved checkpoint) on ECB+ test; and the
   text model fine-tuned on IDTE, with and without ECB+ pre-training, is trained
   again with its committed protocol (its checkpoints were not saved), checked against the committed
   IDTE scores, then scored on ECB+ test.

All IDTE results use the current labels unless --labels is given: PROVISIONAL.
Writes validation/transfer-NAME-v0.1/ (ids, scores and metrics only, no text).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ptm = _load("run_gnn_pretraining")
gnn = ptm.gnn
rb, cm, metrics = gnn.rb, gnn.cm, gnn.metrics
ROOT = gnn.ROOT
SPLITS = ("train", "dev", "test")
SOURCES = ("ecb", "gvc")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
DRAWS = 20
CURVE_SEED = 20261213


# --------------------------------------------------------------------------- logistic regression

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """sklearn's class_weight='balanced': n / (2 * n_class)."""
    n, pos = len(y), int(y.sum())
    w = np.where(y, n / (2.0 * max(pos, 1)), n / (2.0 * max(n - pos, 1)))
    return w.astype(float)


def fit_lr(X: np.ndarray, y: np.ndarray, w: np.ndarray, C: float = 1.0, prior: np.ndarray | None = None) -> np.ndarray:
    """Weighted logistic regression, L2 penalty (1/2C)·||coef - prior||² (bias not penalised).
    With prior = 0 and balanced weights it is sklearn's LogisticRegression(C, class_weight='balanced').
    Returns [coef..., bias]."""
    from scipy.optimize import minimize
    k = X.shape[1]
    Xb = np.hstack([X, np.ones((len(X), 1))])
    p0 = np.zeros(k + 1) if prior is None else prior.copy()
    pr = np.zeros(k) if prior is None else prior[:k]
    yf = y.astype(float)

    def f(t):
        z = Xb @ t
        loss = float(np.sum(w * (np.logaddexp(0.0, z) - yf * z)))
        g = Xb.T @ (w * (sigmoid(z) - yf))
        r = t[:k] - pr
        return loss + 0.5 / C * float(r @ r), g + np.concatenate([r / C, [0.0]])

    res = minimize(f, p0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-8})
    return res.x


def predict_lr(theta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return sigmoid(np.hstack([X, np.ones((len(X), 1))]) @ theta)


# --------------------------------------------------------------------------- data

def unit(E: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(E, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return E / n


def idte_matrices(d: dict, E: np.ndarray | None) -> dict:
    """Raw 13 (+1) pair features of every IDTE candidate pair, by pair id."""
    pos = {m: i for i, m in enumerate(d["ids"])}
    U = unit(E) if E is not None else None
    out = {}
    for pid, p in d["cand"].items():
        v = list(map(float, d["vec"][pid]))
        if U is not None:
            v.append(float(U[pos[p["mention_a"]]] @ U[pos[p["mention_b"]]]))
        out[pid] = np.array(v)
    return out


def load_public(src: str, scfg: dict, gcfg: dict, ccfg: dict) -> dict:
    """All three splits of a public dataset: candidates, raw pair features, labels, missed gold pairs,
    node features and a graph whose edges never join a candidate pair (any split)."""
    src_dir = ROOT / scfg["path"]
    mentions = ptm.public_mentions(src_dir, scfg["entities"])
    by_id = {m["mention_id"]: m for m in mentions}
    cand, Z, y, missed, lh = {}, {}, {}, {}, {}
    for s in SPLITS:
        ids_s = {m["mention_id"] for m in mentions if m["split"] == s}
        cand[s] = ptm.public_candidates(src_dir, s, ids_s)
        if any(by_id[a]["split"] != s or by_id[b]["split"] != s for a, b in cand[s]):
            raise gnn.LeakageError(f"LEAKAGE CHECK FAILED ({src}): candidate pairs cross splits")
        Z[s] = np.array([rb.vector({"features": ptm.public_pair_features(by_id[a], by_id[b], ccfg), "mention_a": a,
                                    "mention_b": b}, defaultdict(lambda: "en")) for a, b in cand[s]],
                        dtype=float).reshape(-1, 13)
        y[s] = np.array([by_id[a]["gold_cluster"] == by_id[b]["gold_cluster"] for a, b in cand[s]])
        sizes = Counter(by_id[m]["gold_cluster"] for m in ids_s)
        total_same = sum(n * (n - 1) // 2 for n in sizes.values())
        missed[s] = total_same - int(y[s].sum())
        tp, fp, _tn, fn = ptm.load_pickle(src_dir / "lh" / f"mp_mp_t_{s}.pkl")[0]
        lh[s] = {"candidates": len(cand[s]), "same": int(y[s].sum()), "gold_same_pairs": total_same,
                 "missed_by_heuristic": missed[s], "lh_pickle_tp": len(tp), "lh_pickle_fp": len(fp),
                 "lh_pickle_fn": len(fn)}
    targets = {f"{a}__{b}" for s in SPLITS for a, b in cand[s]}
    edges, gstats = ptm.public_graph(mentions, targets, scfg["entities"], ccfg)
    ids = [m["mention_id"] for m in mentions]
    pos = {m: i for i, m in enumerate(ids)}
    if any(by_id[a]["split"] != by_id[b]["split"] for a, b, _ in edges) or any(f"{a}__{b}" in targets for a, b, _ in edges):
        raise gnn.LeakageError(f"LEAKAGE CHECK FAILED ({src}): graph edges")
    return {"name": scfg["name"], "mentions": mentions, "by_id": by_id, "ids": ids, "pos": pos, "cand": cand,
            "Z": Z, "y": y, "missed": missed, "lh": lh, "texts": [ptm.public_text(m) for m in mentions],
            "X": ptm.public_features(mentions, gcfg, ccfg),
            "A": gnn.neighbour_index(len(ids), [(pos[a], pos[b]) for a, b, _ in edges]),
            "graph": gstats, "files": [src_dir / "mention_map.pkl"] + [src_dir / "lh" / f"mp_mp_t_{s}.pkl" for s in SPLITS]}


def public_cos(P: dict, E: np.ndarray, s: str) -> np.ndarray:
    U = unit(E)
    return np.array([float(U[P["pos"][a]] @ U[P["pos"][b]]) for a, b in P["cand"][s]])


# --------------------------------------------------------------------------- public-data scoring

def best_threshold(y: np.ndarray, s: np.ndarray, missed: int) -> float:
    """Threshold with the best pair F1 on candidates; missed gold pairs are false negatives."""
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    k = np.arange(1, len(ys) + 1)
    total = int(y.sum()) + missed
    f1 = 2 * tp / (k + total)
    last = np.r_[ss[1:] != ss[:-1], True]          # only cut between distinct scores
    i = int(np.argmax(np.where(last, f1, -1)))
    return float(ss[i])


def public_eval(P: dict, s: str, scores: np.ndarray, thr: float) -> dict:
    y, miss = P["y"][s], P["missed"][s]
    pred = scores >= thr
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn = int((~pred & y).sum()) + miss
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    ms = [m for m in P["ids"] if P["by_id"][m]["split"] == s]
    key = defaultdict(list)
    for m in ms:
        key[P["by_id"][m]["gold_cluster"]].append(m)
    links = [(a, b) for (a, b), p in zip(P["cand"][s], pred) if p]
    co = metrics.score(list(key.values()), rb.closure(ms, links))
    return {"threshold": round(thr, 6), "tp": tp, "fp": fp, "fn": fn, "precision": round(100 * pr, 1),
            "recall": round(100 * rc, 1), "f1": round(100 * f, 1),
            "pr_auc": round(100 * gnn.average_precision(y.tolist(), scores.tolist()), 1),
            "conll_f1": co["conll_f1"], "muc_f1": co["muc"]["f1"], "b3_f1": co["b3"]["f1"], "ceafe_f1": co["ceafe"]["f1"]}


def ecb_scores_eval(P, dev_sc, test_sc) -> dict:
    thr = best_threshold(P["y"]["dev"], dev_sc, P["missed"]["dev"])
    return {"dev": public_eval(P, "dev", dev_sc, thr), "test": public_eval(P, "test", test_sc, thr)}


# --------------------------------------------------------------------------- IDTE scoring helpers

def train_view(d: dict, scores: dict, thr: float) -> dict:
    items = d["labelled"]["train"]
    pred = {p for p, v in scores.items() if v >= thr}
    lab = [(p, g) for p, g in items if p in scores]
    return {"f1": rb.pair_scores(items, pred)["f1"],
            "pr_auc": round(100 * gnn.average_precision([g == "SAME_EVENT" for _, g in lab], [scores[p] for p, _ in lab]), 1)}


def idte_eval(d, ctx, scores: dict, thr: float, bseed: int) -> dict:
    out = {s: gnn.flat(gnn.evaluate(d, ctx[s], {p for p, v in scores.items() if v >= thr}, scores, bseed))
           for s in ("dev", "test")}
    out["train"] = train_view(d, scores, thr)
    out["threshold"] = round(thr, 6)
    return out


def dev_thr(d, scores: dict) -> float:
    return gnn.dev_threshold(d["labelled"]["dev"], {p: scores[p] for p in d["cand_by_split"]["dev"]})


# --------------------------------------------------------------------------- parts A-C

def part_main(a, d, gcfg, pcfg, tcfg, ccfg, out: Path) -> dict:
    import torch
    torch.set_num_threads(10)
    bseed = gcfg["evaluation"]["bootstrap_seed"]
    ctx = {s: gnn.split_context(d, s) for s in ("dev", "test")}
    ecfg = tcfg["encoder"]
    rep = {"idte": {}, "ecb_test": {}, "overfitting": {}, "public": {}}

    # ---- embeddings (cached from the earlier runs)
    E_idte, _ = ptm.text_embeddings([ptm.idte_text(d["by_id"][m]) for m in d["ids"]], "idte", ecfg)
    feats = {"13": idte_matrices(d, None), "14": idte_matrices(d, E_idte)}
    pubs, E_pub = {}, {}
    for src in SOURCES:
        t0 = time.time()
        pubs[src] = load_public(src, pcfg["sources"][src], gcfg, ccfg)
        E_pub[src], _ = ptm.text_embeddings(pubs[src]["texts"], src, ecfg)
        P = pubs[src]
        rep["public"][src] = {"name": P["name"], "splits": P["lh"], "graph": P["graph"],
                              "input_sha256": {gnn.rel(f): gnn.sha256(f) for f in P["files"]}}
        print(f"{src}: " + ", ".join(f"{s} {P['lh'][s]['candidates']} cand ({P['lh'][s]['same']} same, "
                                     f"{P['missed'][s]} missed)" for s in SPLITS) + f"  [{time.time() - t0:.0f} s]", flush=True)
    ecb = pubs["ecb"]

    tr = [p for p, _ in d["sup"]["train"]]
    ytr = np.array([g == "SAME_EVENT" for _, g in d["sup"]["train"]])
    all_ids = sorted(d["cand"])

    def pub_X(src, s, fs):
        Z = pubs[src]["Z"][s]
        return np.hstack([Z, public_cos(pubs[src], E_pub[src], s)[:, None]]) if fs == "14" else Z

    # ---- A. logistic-regression variants
    lr_models = {}
    for fs in ("13", "14"):
        Xtr_raw = np.array([feats[fs][p] for p in tr])
        mu, sd = Xtr_raw.mean(0), Xtr_raw.std(0)
        sd[sd == 0] = 1.0
        std = lambda M: (M - mu) / sd                      # noqa: E731  (IDTE-train scaler, every variant)
        Xtr, wtr = std(Xtr_raw), balanced_weights(ytr)
        thetas = {"idte": fit_lr(Xtr, ytr, wtr)}
        for src in SOURCES:
            Xs, ys = std(pub_X(src, "train", fs)), pubs[src]["y"]["train"]
            ws = balanced_weights(ys)
            thetas[f"{src}_only"] = fit_lr(Xs, ys, ws)
            thetas[f"{src}+idte"] = fit_lr(np.vstack([Xs, Xtr]), np.concatenate([ys, ytr]),
                                           np.concatenate([ws * (wtr.sum() / ws.sum()), wtr]))
            thetas[f"{src}->idte"] = fit_lr(Xtr, ytr, wtr, prior=thetas[f"{src}_only"])
        for v, th in thetas.items():
            name = f"logreg_{v}" + ("_emb" if fs == "14" else "")
            sc = dict(zip(all_ids, predict_lr(th, std(np.array([feats[fs][p] for p in all_ids]))).tolist()))
            lr_models[name] = {"theta": th, "fs": fs, "std": (mu, sd), "scores": sc}
            r = idte_eval(d, ctx, sc, dev_thr(d, sc), bseed)
            names = list(rb.FEATURE_NAMES) + (["emb_cosine"] if fs == "14" else [])
            r["coefficients"] = {n: round(float(c), 3) for n, c in zip(names + ["bias"], th)}
            rep["idte"][name] = r
            e = ecb_scores_eval(ecb, predict_lr(th, std(pub_X("ecb", "dev", fs))), predict_lr(th, std(pub_X("ecb", "test", fs))))
            rep["ecb_test"][name] = {"seeds": 1, **e["test"], "dev_f1": e["dev"]["f1"], "trained_on": v}
            print(f"{name:26s} IDTE test F1 {r['test']['f1']:5.1f} PR-AUC {r['test']['pr_auc']:5.1f} | "
                  f"ECB+ test F1 {e['test']['f1']:5.1f} PR-AUC {e['test']['pr_auc']:5.1f} CoNLL {e['test']['conll_f1']:5.1f}", flush=True)

    # equivalence with the committed baseline (sklearn, threshold 0.5)
    base = gnn.baselines(d)
    sk = base["logreg"]["scores"]
    mine = lr_models["logreg_idte"]["scores"]
    rep["baseline_check"] = {"max_abs_probability_difference_vs_sklearn": float(max(abs(sk[p] - mine[p]) for p in all_ids))}
    rep["idte"]["logreg_baseline_thr0.5"] = idte_eval(d, ctx, sk, 0.5, bseed)
    rep["idte"]["rule_tuned"] = idte_eval(d, ctx, base["rule_tuned"]["scores"], base["rule_tuned"]["settings"]["threshold"], bseed)
    print(f"logreg (committed, thr 0.5)  IDTE test F1 {rep['idte']['logreg_baseline_thr0.5']['test']['f1']}; "
          f"max |p - sklearn| = {rep['baseline_check']['max_abs_probability_difference_vs_sklearn']:.2e}", flush=True)

    # rule score on ECB+ (the pair-scoring function of the coreference step)
    def rule_score(P, s):
        return np.array([cm.score(ptm.public_pair_features(P["by_id"][x], P["by_id"][y], ccfg), ccfg)
                         for x, y in P["cand"][s]], dtype=float)
    e = ecb_scores_eval(ecb, rule_score(ecb, "dev"), rule_score(ecb, "test"))
    rep["ecb_test"]["rule_score"] = {"seeds": 1, **e["test"], "dev_f1": e["dev"]["f1"], "trained_on": "none (rules)"}

    # ---- C. GraphSAGE checkpoints on ECB+ test (and train-split view on IDTE for B)
    mcfg = gcfg["model"]
    seeds = gcfg["training"]["seeds"]
    pt_idte = gnn.pair_tensors(d)
    posi = {m: i for i, m in enumerate(d["ids"])}
    A_idte = gnn.neighbour_index(len(d["ids"]), [(posi[x], posi[y]) for x, y, _ in d["edges"]])
    zmu, zsd = ecb["Z"]["train"].mean(0), ecb["Z"]["train"].std(0)
    zsd[zsd == 0] = 1.0

    def ecb_pairs(s):
        return {"ids": [f"{x}__{y}" for x, y in ecb["cand"][s]],
                "ia": torch.tensor([ecb["pos"][x] for x, _ in ecb["cand"][s]], dtype=torch.long),
                "ib": torch.tensor([ecb["pos"][y] for _, y in ecb["cand"][s]], dtype=torch.long),
                "z": torch.tensor((ecb["Z"][s] - zmu) / zsd, dtype=torch.float32)}
    ep = {s: ecb_pairs(s) for s in ("dev", "test")}
    gdir = cm.DEFAULT_DIR / "gnn"
    groups = [("graphsage", gdir / f"{a.name}", "graphsage_seed{}.pt", False)]
    for emb in (False, True):
        tag = "-textemb" if emb else ""
        for src in ("gvc", "ecb"):
            groups.append((f"pretrained_{src}{'_emb' if emb else ''}", gdir / f"{a.name}-pretrain{tag}", f"pretrained_{src}_seed{{}}.pt", emb))
            groups.append((f"graphsage_pt_{src}{'_emb' if emb else ''}", gdir / f"{a.name}-pretrain{tag}", f"graphsage_pt_{src}_seed{{}}.pt", emb))
    X_ecb = {False: ecb["X"], True: ptm.add_embeddings(ecb["X"], E_pub["ecb"])}
    X_idte = {False: d["X"], True: ptm.add_embeddings(d["X"], E_idte)}
    rep["checkpoints"] = {}
    for model, folder, pattern, emb in groups:
        per_seed, over = [], []
        for seed in seeds:
            ck = folder / pattern.format(seed)
            if not ck.is_file():
                continue
            rep["checkpoints"][gnn.rel(ck)] = gnn.sha256(ck)
            state = torch.load(ck, map_location="cpu", weights_only=True)
            dsc = ptm.score_state(state, X_ecb[emb], ecb["A"], ep["dev"], mcfg)
            tsc = ptm.score_state(state, X_ecb[emb], ecb["A"], ep["test"], mcfg)
            per_seed.append(ecb_scores_eval(ecb, np.array([dsc[p] for p in ep["dev"]["ids"]]),
                                            np.array([tsc[p] for p in ep["test"]["ids"]])))
            isc = {}
            for s in SPLITS:
                isc.update(ptm.score_state(state, X_idte[emb], A_idte, pt_idte[s], mcfg))
            over.append(idte_eval(d, ctx, isc, dev_thr(d, isc), bseed))
        if not per_seed:
            print(f"{model}: no checkpoints, skipped", flush=True)
            continue
        rep["ecb_test"][model] = aggregate_public(per_seed, model)
        rep["idte"][model] = aggregate_idte(over)
        t = rep["ecb_test"][model]
        print(f"{model:26s} ({len(per_seed)} seeds) IDTE test F1 {rep['idte'][model]['test']['f1']:5.1f} | "
              f"ECB+ test F1 {t['f1']:5.1f} ± {t['f1_sd']:.1f} PR-AUC {t['pr_auc']:5.1f} CoNLL {t['conll_f1']:5.1f}", flush=True)

    # reference rows: every candidate linked (= the lemma heuristic alone) and no links (singletons)
    n_dev, n_test = len(ecb["cand"]["dev"]), len(ecb["cand"]["test"])
    for nm, v, what in (("ref_all_candidates", 1.0, "lemma heuristic alone: every candidate linked"),
                        ("ref_no_links", 0.0, "no links: every mention a singleton")):
        e = {s: public_eval(ecb, s, np.full(n_dev if s == "dev" else n_test, v), 0.5) for s in ("dev", "test")}
        rep["ecb_test"][nm] = {"seeds": 1, **e["test"], "dev_f1": e["dev"]["f1"], "trained_on": what}
        print(f"{nm:26s} ECB+ test F1 {e['test']['f1']:5.1f} CoNLL {e['test']['conll_f1']:5.1f}", flush=True)
    del pubs["gvc"], E_pub["gvc"], X_ecb, X_idte

    # ---- B. overfitting: logistic regression over C, learning curve
    Xall13 = {p: feats["13"][p] for p in all_ids}
    mu13, sd13 = lr_models["logreg_idte"]["std"]
    S = lambda ids: (np.array([Xall13[p] for p in ids]) - mu13) / sd13   # noqa: E731
    Xtr13 = S(tr)
    csweep = []
    for C in C_GRID:
        th = fit_lr(Xtr13, ytr, balanced_weights(ytr), C=C)
        sc = dict(zip(all_ids, predict_lr(th, S(all_ids)).tolist()))
        r = idte_eval(d, ctx, sc, dev_thr(d, sc), bseed)
        csweep.append({"C": C, "train_pr_auc": r["train"]["pr_auc"], "dev_pr_auc": r["dev"]["pr_auc"],
                       "test_pr_auc": r["test"]["pr_auc"], "train_f1": r["train"]["f1"], "dev_f1": r["dev"]["f1"],
                       "test_f1": r["test"]["f1"], "max_abs_coef": round(float(np.abs(th[:-1]).max()), 3)})
    rep["overfitting"]["logreg_C_sweep"] = csweep

    comp_of = {p: d["comp_of"][d["cand"][p]["mention_a"]] for p in tr}
    comps = sorted(set(comp_of.values()))
    rng = random.Random(CURVE_SEED)
    ecb_prior = lr_models["logreg_ecb->idte"]
    Xecb13 = (ecb["Z"]["train"] - mu13) / sd13
    th_ecb = fit_lr(Xecb13, ecb["y"]["train"], balanced_weights(ecb["y"]["train"]))
    dev_l = [(p, g) for p, g in d["labelled"]["dev"] if p in d["cand"]]
    test_l = [(p, g) for p, g in d["labelled"]["test"] if p in d["cand"]]
    curve = []
    for frac in FRACTIONS:
        for draw in range(1 if frac == 1.0 else DRAWS):
            keep = set(comps) if frac == 1.0 else set(rng.sample(comps, max(1, round(frac * len(comps)))))
            idx = [i for i, p in enumerate(tr) if comp_of[p] in keep]
            if ytr[idx].sum() == 0:
                continue
            row = {"fraction": frac, "draw": draw, "train_pairs": len(idx), "train_same": int(ytr[idx].sum())}
            for v, prior in (("idte", None), ("ecb->idte", th_ecb)):
                th = fit_lr(Xtr13[idx], ytr[idx], balanced_weights(ytr[idx]), prior=prior)
                for nm, lab in (("dev", dev_l), ("test", test_l)):
                    p = predict_lr(th, S([q for q, _ in lab]))
                    row[f"{v}_{nm}_pr_auc"] = round(100 * gnn.average_precision([g == "SAME_EVENT" for _, g in lab], p.tolist()), 1)
            curve.append(row)
    rep["overfitting"]["learning_curve"] = curve
    _ = ecb_prior
    return rep


def text_public_data(P: dict, zmu, zsd) -> dict:
    import torch
    out = {}
    for s in ("dev", "test"):
        out[s] = {"ids": [f"{x}__{y}" for x, y in P["cand"][s]],
                  "a": [ptm.public_text(P["by_id"][x]) for x, _ in P["cand"][s]],
                  "b": [ptm.public_text(P["by_id"][y]) for _, y in P["cand"][s]],
                  "z": torch.tensor((P["Z"][s] - zmu) / zsd, dtype=torch.float32)}
    return out


def aggregate_public(per_seed: list[dict], model: str) -> dict:
    t = [e["test"] for e in per_seed]
    out = {"seeds": len(t), "trained_on": model}
    for k in ("precision", "recall", "f1", "pr_auc", "conll_f1", "muc_f1", "b3_f1", "ceafe_f1"):
        v = np.array([x[k] for x in t], dtype=float)
        out[k] = round(float(v.mean()), 1)
        out[k + "_sd"] = round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 1)
    out["dev_f1"] = round(float(np.mean([e["dev"]["f1"] for e in per_seed])), 1)
    out["per_seed_f1"] = [x["f1"] for x in t]
    return out


def aggregate_idte(over: list[dict]) -> dict:
    out = {"seeds": len(over)}
    for s in ("train", "dev", "test"):
        out[s] = {}
        for k in ("f1", "pr_auc", "conll_f1"):
            v = [o[s][k] for o in over if k in o[s] and o[s][k] is not None]
            if v:
                out[s][k] = round(float(np.mean(v)), 1)
                out[s][k + "_sd"] = round(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, 1)
    return out


# --------------------------------------------------------------------------- part D: text models

def part_text(a, d, gcfg, pcfg, tcfg, ccfg, out: Path) -> dict:
    import torch
    txt = _load("run_text_pretraining")
    bseed = gcfg["evaluation"]["bootstrap_seed"]
    ctx = {s: gnn.split_context(d, s) for s in ("dev", "test")}
    ecfg, hcfg, threads, L = tcfg["encoder"], tcfg["head"], tcfg["threads"], tcfg["encoder"]["max_length"]
    seeds = gcfg["training"]["seeds"]
    data, labels = txt.idte_data(d)
    ecb = load_public("ecb", pcfg["sources"]["ecb"], gcfg, ccfg)
    zmu, zsd = ecb["Z"]["train"].mean(0), ecb["Z"]["train"].std(0)
    zsd[zsd == 0] = 1.0
    pdata = text_public_data(ecb, zmu, zsd)
    committed = json.loads((ROOT / "validation" / f"text-pretrain-{a.name}-v0.1" / "text_results.json").read_text(encoding="utf-8"))
    ref = {(m, r["seed"]): r["eval"]["test"]["pairs"]["f1"] for m, rs in committed["runs"].items() for r in rs}
    tck = cm.DEFAULT_DIR / "gnn" / f"{a.name}-text" / "text_ce_pretrained_ecb_seed13.pt"
    init = torch.load(tck, map_location="cpu", weights_only=True)
    rep = {"ecb_test": {}, "idte": {}, "reproduced": []}
    # the text model pre-trained on ECB+ (saved checkpoint), as it is
    t0 = time.time()
    tok, enc = txt.load_encoder(ecfg)
    model = txt.make_model(enc, hcfg, 13, ecfg["freeze_embeddings"])
    model.load_state_dict(init)
    e = ecb_scores_eval(ecb, txt.predict(model, tok, pdata["dev"], L), txt.predict(model, tok, pdata["test"], L))
    rep["ecb_test"]["text_ce_ecb_only"] = {"seeds": 1, **e["test"], "dev_f1": e["dev"]["f1"], "trained_on": "ecb (seed 13)"}
    print(f"{'text_ce_ecb_only':16s}           ECB+ test F1 {e['test']['f1']:5.1f} PR-AUC {e['test']['pr_auc']:5.1f} "
          f"CoNLL {e['test']['conll_f1']:5.1f}  [{time.time() - t0:.0f} s]", flush=True)
    del model, enc
    names = {"text_ce": (None, "text_ce"), "text_ce_pt_ecb": (init, "text_ce_ecb")}   # name -> (start, committed name)
    for model_name, (init_state, cname) in names.items():
        per_seed, over = [], []
        for seed in seeds:
            t0 = time.time()
            txt.set_determinism(seed, threads)
            tok, enc = txt.load_encoder(ecfg)
            model = txt.make_model(enc, hcfg, 13, ecfg["freeze_embeddings"])
            if init_state is not None:
                model.load_state_dict(init_state)
            fcfg = tcfg["finetuning"]
            txt.fit(model, tok, data["train"], labels["train"], fcfg, seed, L, data["dev"], labels["dev"],
                    fcfg["max_epochs"], fcfg["patience"])
            isc = {}
            for s in SPLITS:
                isc.update(zip(data[s]["ids"], txt.predict(model, tok, data[s], L).tolist()))
            r = idte_eval(d, ctx, isc, dev_thr(d, isc), bseed)
            over.append(r)
            rep["reproduced"].append({"model": model_name, "committed_as": cname, "seed": seed,
                                      "test_f1_now": r["test"]["f1"], "test_f1_committed": ref.get((cname, seed))})
            e = ecb_scores_eval(ecb, txt.predict(model, tok, pdata["dev"], L), txt.predict(model, tok, pdata["test"], L))
            per_seed.append(e)
            print(f"{model_name:16s} seed {seed:4d}: IDTE test F1 {r['test']['f1']:5.1f} (committed {ref.get((cname, seed))}) | "
                  f"ECB+ test F1 {e['test']['f1']:5.1f} PR-AUC {e['test']['pr_auc']:5.1f}  [{time.time() - t0:.0f} s]", flush=True)
            del model, enc
        rep["ecb_test"][model_name] = aggregate_public(per_seed, model_name)
        rep["idte"][model_name] = aggregate_idte(over)
    return rep


# --------------------------------------------------------------------------- output

def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


LABELS = {
    "logreg_idte": "Logistic regression, IDTE only",
    "logreg_ecb_only": "LR, trained on ECB+ only",
    "logreg_gvc_only": "LR, trained on GVC only",
    "logreg_ecb+idte": "LR, ECB+ and IDTE together",
    "logreg_gvc+idte": "LR, GVC and IDTE together",
    "logreg_ecb->idte": "LR, pre-trained on ECB+, fine-tuned on IDTE",
    "logreg_gvc->idte": "LR, pre-trained on GVC, fine-tuned on IDTE",
    "graphsage": "GraphSAGE, IDTE only",
    "pretrained_ecb": "GraphSAGE, ECB+ only",
    "pretrained_gvc": "GraphSAGE, GVC only",
    "graphsage_pt_ecb": "GraphSAGE, pre-trained on ECB+, fine-tuned on IDTE",
    "graphsage_pt_gvc": "GraphSAGE, pre-trained on GVC, fine-tuned on IDTE",
    "text_ce": "Text model, IDTE only",
    "text_ce_pt_ecb": "Text model, pre-trained on ECB+, fine-tuned on IDTE",
    "text_ce_ecb_only": "Text model, ECB+ only",
    "rule_score": "Rule score (no training)",
    "ref_all_candidates": "Reference: link every candidate (lemma heuristic)",
    "ref_no_links": "Reference: no links",
    "rule_tuned": "Rule score, threshold tuned on IDTE train",
    "logreg_baseline_thr0.5": "LR, IDTE only, threshold 0.5 (committed baseline)",
}


def label(m: str) -> str:
    emb = m.endswith("_emb")
    base = m[:-4] if emb else m
    return LABELS.get(base, base) + (" + embedding" if emb else "")


def ms(v, sd=None):
    if v is None:
        return "–"
    return f"{v:.1f}" if sd is None else f"{v:.1f} ± {sd:.1f}"


def render(rep: dict) -> str:
    L = ["# Transfer, overfitting and ECB+ test study (Issue #10)", "",
         f"Run {rep.get('date', '')}, commit `{rep.get('commit', '')}`. IDTE labels: **{rep['labels']}**"
         + (" (PROVISIONAL)" if rep["provisional"] else "") + ". Code: `scripts/run_transfer_study.py`.", ""]
    idte = rep.get("idte", {})
    if idte:
        L += ["## A. Logistic regression with and without public data and embeddings (IDTE)", "",
              "13 rule-based pair features, or + 1 embedding feature (cosine of the two mentions' MiniLM embeddings). "
              "Threshold tuned on IDTE dev; test scored once. Pair F1 with 95% bootstrap interval.", "",
              "| Model | Train PR-AUC | Dev F1 | Test pair F1 [95%] | Test PR-AUC | Test CoNLL |", "|---|---|---|---|---|---|"]
        order = ["logreg_baseline_thr0.5"] + [f"logreg_{v}{e}" for e in ("", "_emb") for v in
                                              ("idte", "ecb_only", "ecb+idte", "ecb->idte", "gvc_only", "gvc+idte", "gvc->idte")]
        for m in order:
            r = idte.get(m)
            if not r:
                continue
            t = r["test"]
            ci = t.get("pair_f1_ci")
            L.append(f"| {label(m)} | {ms(r['train']['pr_auc'])} | {ms(r['dev']['f1'])} | {t['f1']:.1f}"
                     + (f" [{ci[0]}, {ci[1]}]" if ci else "") + f" | {ms(t.get('pr_auc'))} | {ms(t.get('conll_f1'))} |")
        L.append("")
    ov = rep.get("overfitting", {})
    if idte:
        L += ["## B. Overfitting", "", "### Train vs dev vs test, every IDTE model", "",
              "Pair F1 at each model's dev threshold; PR-AUC is threshold-free. A large train–test gap means overfitting.", "",
              "| Model | Seeds | Train F1 | Train PR-AUC | Dev F1 | Test F1 | Test PR-AUC |", "|---|---|---|---|---|---|---|"]
        for m, r in idte.items():
            if m == "logreg_baseline_thr0.5":
                continue
            sd = r.get("seeds", 1)
            g = lambda s, k: r[s].get(k)            # noqa: E731
            L.append(f"| {label(m)} | {sd} | {ms(g('train', 'f1'))} | {ms(g('train', 'pr_auc'))} | {ms(g('dev', 'f1'))} | "
                     f"{ms(g('test', 'f1'), r['test'].get('f1_sd') if sd and sd > 1 else None)} | {ms(g('test', 'pr_auc'))} |")
        L.append("")
    if ov.get("logreg_C_sweep"):
        L += ["### Logistic regression over the regularisation strength C (IDTE only, 13 features)", "",
              "Smaller C = stronger regularisation. C = 1 is the setting used everywhere else.", "",
              "| C | Train PR-AUC | Dev PR-AUC | Test PR-AUC | Train F1 | Dev F1 | Test F1 | Largest weight |",
              "|---|---|---|---|---|---|---|---|"]
        for r in ov["logreg_C_sweep"]:
            L.append(f"| {r['C']:g} | {r['train_pr_auc']} | {r['dev_pr_auc']} | {r['test_pr_auc']} | {r['train_f1']} | "
                     f"{r['dev_f1']} | {r['test_f1']} | {r['max_abs_coef']} |")
        L.append("")
    if ov.get("learning_curve"):
        L += ["### Learning curve (13 features; mean ± sd over 20 draws of train components)", "",
              "| Train share | Train pairs | IDTE only: dev PR-AUC | test PR-AUC | ECB+ → IDTE: dev PR-AUC | test PR-AUC |",
              "|---|---|---|---|---|---|"]
        by = defaultdict(list)
        for r in ov["learning_curve"]:
            by[r["fraction"]].append(r)
        for f, rs in sorted(by.items()):
            def mm(k):
                v = np.array([r[k] for r in rs], dtype=float)
                return f"{v.mean():.1f}" + (f" ± {v.std(ddof=1):.1f}" if len(v) > 1 else "")
            L.append(f"| {int(100 * f)}% | {mm('train_pairs')} | {mm('idte_dev_pr_auc')} | {mm('idte_test_pr_auc')} | "
                     f"{mm('ecb->idte_dev_pr_auc')} | {mm('ecb->idte_test_pr_auc')} |")
        L.append("")
    et = rep.get("ecb_test", {})
    if et:
        e = rep["public"]["ecb"]["splits"]["test"]
        ub = 100 * e["same"] / e["gold_same_pairs"]
        L += ["## C. Every model on the ECB+ test set", "",
              f"ECB+ test: {e['candidates']:,} lemma-heuristic candidate pairs ({e['same']:,} same event); "
              f"{e['missed_by_heuristic']:,} same-event pairs are not candidates and count as false negatives, "
              f"so no model can exceed {ub:.1f}% pair recall. Threshold per model tuned on ECB+ dev. "
              "Mean ± sd over seeds where a model has several.", "",
              "| Model | Trained on | Seeds | Pair P | Pair R | Pair F1 | PR-AUC | CoNLL F1 |", "|---|---|---|---|---|---|---|---|"]
        for m, r in sorted(et.items(), key=lambda kv: -kv[1]["f1"]):
            sdv = r["seeds"] > 1
            L.append(f"| {label(m)} | {r.get('trained_on', '')} | {r['seeds']} | {ms(r['precision'])} | {ms(r['recall'])} | "
                     f"{ms(r['f1'], r.get('f1_sd') if sdv else None)} | {ms(r['pr_auc'], r.get('pr_auc_sd') if sdv else None)} | "
                     f"{ms(r['conll_f1'], r.get('conll_f1_sd') if sdv else None)} |")
        L.append("")
    if rep.get("reproduced"):
        L += ["## D. Text models re-trained (checkpoints were not saved)", "",
              "| Model | Seed | IDTE test F1 now | Committed |", "|---|---|---|---|"]
        for r in rep["reproduced"]:
            L.append(f"| {r['model']} | {r['seed']} | {r['test_f1_now']} | {r['test_f1_committed']} |")
        L.append("")
    return "\n".join(L) + "\n"


def write_bundle(out: Path, rep: dict):
    out.mkdir(parents=True, exist_ok=True)
    (out / "transfer_results.json").write_text(json.dumps(rep, indent=1, default=gnn._json) + "\n", encoding="utf-8")
    rows = [{"model": m, "split": s, **{k: v for k, v in r[s].items() if not isinstance(v, (list, dict))}}
            for m, r in rep.get("idte", {}).items() for s in ("train", "dev", "test") if s in r]
    write_csv(out / "idte_results.csv", rows)
    write_csv(out / "ecb_test_results.csv", [{"model": m, **{k: v for k, v in r.items() if not isinstance(v, list)}}
                                             for m, r in rep.get("ecb_test", {}).items()])
    write_csv(out / "logreg_C_sweep.csv", rep.get("overfitting", {}).get("logreg_C_sweep", []))
    write_csv(out / "learning_curve.csv", rep.get("overfitting", {}).get("learning_curve", []))
    (out / "transfer_report.md").write_text(render(rep), encoding="utf-8")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{gnn.sha256(p)}  {p.name}\n" for p in files), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="working-a")
    ap.add_argument("--labels", default="current")
    ap.add_argument("--part", choices=("main", "text", "report"), default="main",
                    help="main: parts A-C; text: part D (text models, ~3 h); report: rebuild the report from transfer_results.json")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.part == "report":
        out = ROOT / "validation" / (f"transfer-{a.name}-v0.1" + ("" if a.labels == "current" else "-independent"))
        write_bundle(out, json.loads((out / "transfer_results.json").read_text(encoding="utf-8")))
        print(f"rebuilt {gnn.rel(out)}")
        return 0
    gargs = gnn.parse_args(["--name", a.name, "--labels", a.labels])
    gcfg = yaml.safe_load(Path(gargs.gnn_config).read_text(encoding="utf-8"))
    pcfg = yaml.safe_load(ptm.DEFAULT_PT_CONFIG.read_text(encoding="utf-8"))
    tcfg = yaml.safe_load((ROOT / "config" / "text_pretraining.yaml").read_text(encoding="utf-8"))
    ccfg = cm.load_config(gargs.config)
    d = gnn.load_inputs(gargs, gcfg)
    provisional = a.labels == "current"
    out = ROOT / "validation" / (f"transfer-{a.name}-v0.1" + ("" if provisional else "-independent"))
    path = out / "transfer_results.json"
    rep = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    rep.update({"name": a.name, "labels": a.labels, "provisional": provisional, "commit": gnn.git_commit().get("commit", ""),
                "date": time.strftime("%Y-%m-%d")})
    if a.part == "main":
        new = part_main(a, d, gcfg, pcfg, tcfg, ccfg, out)
        for k in ("ecb_test", "idte"):          # keep part D results if they exist
            new[k] = {**{m: v for m, v in rep.get(k, {}).items() if m.startswith("text_ce")}, **new[k]}
        rep.update(new)
    else:
        new = part_text(a, d, gcfg, pcfg, tcfg, ccfg, out)
        for k in ("ecb_test", "idte"):
            rep.setdefault(k, {}).update(new[k])
        rep["reproduced"] = new["reproduced"]
    rep.setdefault("runtime_seconds", {})[a.part] = round(time.time() - t0, 1)
    write_bundle(out, rep)
    print(f"wrote {gnn.rel(out)} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
