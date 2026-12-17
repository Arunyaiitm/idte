#!/usr/bin/env python3
"""GraphSAGE edge classifier with pre-training on public data (Issue #10 follow-up).

  python scripts/run_gnn_pretraining.py --name working-a [--labels current|PATH] [--sources gvc ecb]
  (or: bash scripts/run_gnn_pretraining.sh)

Compares, on the same IDTE split, seeds, metrics and bootstrap:
  graphsage            no pre-training (recomputed; must equal validation/gnn-working-a-v0.1/)
  pretrained_<src>     pre-trained on a public dataset, then used on IDTE as it is
                       (zero-shot; only the threshold is tuned on IDTE dev)
  graphsage_pt_<src>   pre-trained on <src>, then fine-tuned on IDTE with exactly the
                       protocol of the run without pre-training

Public datasets (config/gnn_pretraining.yaml): the Gun Violence Corpus (GVC) and ECB+, as
preprocessed by lemma_ce_coref (Issue #8; already under data/benchmarks/, no new download).
Their pickles are read with a restricted unpickler (plain containers and numpy arrays only).

A public mention is mapped onto the same 82 node features and 13 pair features as an IDTE
mention (see the config), so the same model and weights apply to both. The model, the IDTE
graph and the fine-tuning settings come from config/gnn_edge_classifier.yaml.

Pre-training: the lemma-heuristic candidate pairs of the public train split (label = same
gold cluster), class-weighted BCE, Adam, early stopping on the public dev PR-AUC. Public test
data are never used. Pre-training uses the same seed as the IDTE run it starts.

With --text-embeddings, every node (IDTE and public) also gets a sentence embedding of its text,
"trigger | sentence", from a frozen multilingual encoder (config/text_pretraining.yaml, section
encoder; mean pooling, 384 dimensions), concatenated to the 82 rule-based features. Everything else
is unchanged. Output then goes to validation/gnn-pretrain-textemb-NAME-v0.1/, compared with the
run without embeddings.

Writes validation/gnn-pretrain-NAME-v0.1/ (ids, scores and metrics only, no text):
    pretrain_results.json, pretrain_results.csv, predictions.csv, run_manifest.json,
    pretrain_report.md, SHA256SUMS
Checkpoints go to data/processed/ncb_bulletins/gnn/NAME-pretrain/ (not committed).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import pickle
import platform
import resource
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


gnn = _load("run_gnn_edge_classifier")
rb, cm, pkgmod = gnn.rb, gnn.cm, gnn.pkgmod
ROOT = gnn.ROOT
DEFAULT_PT_CONFIG = ROOT / "config" / "gnn_pretraining.yaml"
NO_DATE = date(2000, 1, 3)            # public mentions have no bulletin date; date features are zeroed


# --------------------------------------------------------------------------- public data

SAFE_GLOBALS = {("builtins", n) for n in ("dict", "list", "set", "frozenset", "tuple", "str", "int", "float", "bool")}
SAFE_GLOBALS |= {("collections", "OrderedDict"), ("collections", "defaultdict"),
                 ("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
                 ("numpy.core.multiarray", "scalar")}


class SafeUnpickler(pickle.Unpickler):
    """Unpickler for downloaded files: refuses everything except plain data and numpy arrays."""
    def find_class(self, module, name):
        if (module, name) in SAFE_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name} from a downloaded pickle")


def load_pickle(path: Path):
    with path.open("rb") as fh:
        return SafeUnpickler(fh).load()


def public_mentions(src_dir: Path, entities: bool) -> list[dict]:
    """Event mentions of a public dataset with the fields the mapping needs."""
    mm = load_pickle(src_dir / "mention_map.pkl")
    loc, org = defaultdict(list), defaultdict(list)
    if entities:
        for v in mm.values():
            if v["men_type"] != "ent":
                continue
            key = (v["doc_id"], str(v.get("sentence_id", v.get("sent_id"))))
            t = str(v.get("type") or "")
            if t.startswith("loc"):
                loc[key].append(v["mention_text"])
            elif t == "human_part_org":
                org[key].append(v["mention_text"])
    out = []
    for k, v in sorted(mm.items()):
        if v["men_type"] != "evt":
            continue
        key = (v["doc_id"], str(v.get("sentence_id", v.get("sent_id"))))
        out.append({"mention_id": str(k), "doc_id": v["doc_id"], "topic": str(v["topic"]), "split": v["split"],
                    "sentence": v["sentence"], "trigger": v["mention_text"], "gold_cluster": str(v["gold_cluster"]),
                    "location": " ".join(loc[key]) or None, "agency": " ".join(org[key]) or None})
    return out


def public_candidates(src_dir: Path, split: str, ids: set) -> list[tuple[str, str]]:
    """Pairs kept by the lemma heuristic (true + false positives) in one split, as (a, b) with a < b."""
    tp, fp, _tn, _fn = load_pickle(src_dir / "lh" / f"mp_mp_t_{split}.pkl")[0]
    pairs = {tuple(sorted((str(a), str(b)))) for a, b in list(tp) + list(fp)}
    return sorted(p for p in pairs if p[0] in ids and p[1] in ids and p[0] != p[1])


def public_view(m: dict, ccfg: dict) -> dict:
    """The IDTE node view of a public mention (see config/gnn_pretraining.yaml). The substance
    is the sentence only when it names a known substance; otherwise it is missing (in IDTE,
    "unrecognised" means an extracted substance outside the list, which a sentence is not)."""
    has_substance = bool(cm.substance_keys(m["sentence"], ccfg))
    return {"mention_id": m["mention_id"], "article_id": m["doc_id"], "event_type": "public_event",
            "bulletin_date": NO_DATE.isoformat(), "language": "en",
            "substance": m["sentence"] if has_substance else None, "quantity": m["sentence"], "unit": "",
            "location": m["location"], "agency": m["agency"]}


def public_features(mentions: list[dict], gcfg: dict, ccfg: dict) -> np.ndarray:
    X = gnn.node_features([public_view(m, ccfg) for m in mentions], gcfg, ccfg)
    names = gnn.feature_names(gcfg, ccfg)
    for c in ("date:day", "date:weekday_sin", "date:weekday_cos"):
        X[:, names.index(c)] = 0.0
    return X


def public_pair_features(a: dict, b: dict, ccfg: dict) -> dict:
    """The IDTE pair-feature dict (cm.features) of two public mentions."""
    def prep(m):
        return {"article_id": m["doc_id"], "_url": m["doc_id"], "_date": NO_DATE,
                "_substances": cm.substance_keys(m["sentence"], ccfg),
                "_quantities": cm.mention_quantities({"arguments": {"quantity": m["sentence"], "unit": ""}}),
                "_location": cm.tokens(m["location"], ccfg), "_agency": cm.tokens(m["agency"], ccfg),
                "_text": cm.trigrams(m["sentence"])}
    return cm.features(prep(a), prep(b))


def public_graph(mentions: list[dict], targets: set, entities: bool, ccfg: dict) -> tuple[list, dict]:
    """R1 same document; R2 (with entities) other documents of the same topic sharing a location
    word. Candidate pairs and cross-split edges are removed."""
    raw = []
    by_doc, by_topic = defaultdict(list), defaultdict(list)
    for m in mentions:
        by_doc[m["doc_id"]].append(m["mention_id"])
        by_topic[(m["split"], m["topic"])].append(m)
    for ms in by_doc.values():
        ms = sorted(ms)
        raw += [(a, b, "R1_same_document") for i, a in enumerate(ms) for b in ms[i + 1:]]
    if entities:
        for ms in by_topic.values():
            toks = {m["mention_id"]: cm.tokens(m["location"], ccfg) for m in ms}
            ms = sorted(ms, key=lambda m: m["mention_id"])
            for i, a in enumerate(ms):
                for b in ms[i + 1:]:
                    if a["doc_id"] != b["doc_id"] and toks[a["mention_id"]] & toks[b["mention_id"]]:
                        raw.append((a["mention_id"], b["mention_id"], "R2_same_place"))
    split = {m["mention_id"]: m["split"] for m in mentions}
    stats = {"raw": Counter(), "dropped_cross_split": Counter(), "dropped_target_pair": Counter(), "kept": Counter()}
    edges = []
    for a, b, r in sorted(raw):
        stats["raw"][r] += 1
        if split[a] != split[b]:
            stats["dropped_cross_split"][r] += 1
        elif f"{a}__{b}" in targets:
            stats["dropped_target_pair"][r] += 1
        else:
            edges.append((a, b, r))
            stats["kept"][r] += 1
    return edges, {k: dict(v) for k, v in stats.items()}


def load_public(name: str, scfg: dict, gcfg: dict, ccfg: dict) -> dict:
    """Mentions, features, candidate pairs, labels and graph of one public dataset."""
    import torch
    src_dir = ROOT / scfg["path"]
    mentions = public_mentions(src_dir, scfg["entities"])
    by_id = {m["mention_id"]: m for m in mentions}
    topic_splits = defaultdict(set)
    for m in mentions:
        topic_splits[m["topic"]].add(m["split"])
    cand = {s: public_candidates(src_dir, s, {m["mention_id"] for m in mentions if m["split"] == s})
            for s in ("train", "dev")}
    targets = {f"{a}__{b}" for s in cand for a, b in cand[s]}
    edges, gstats = public_graph(mentions, targets, scfg["entities"], ccfg)
    ids = [m["mention_id"] for m in mentions]
    pos = {m: i for i, m in enumerate(ids)}
    checks = {"topics_in_more_than_one_split": sum(len(v) > 1 for v in topic_splits.values()),
              "edges_crossing_splits": sum(by_id[a]["split"] != by_id[b]["split"] for a, b, _ in edges),
              "edges_that_are_candidate_pairs": sum(f"{a}__{b}" in targets for a, b, _ in edges),
              "candidate_pairs_crossing_splits": sum(by_id[a]["split"] != by_id[b]["split"]
                                                     for s in cand for a, b in cand[s])}
    if any(checks.values()):
        raise gnn.LeakageError(f"LEAKAGE CHECK FAILED ({name}): {checks}")
    feats = {s: [rb.vector({"features": public_pair_features(by_id[a], by_id[b], ccfg), "mention_a": a,
                            "mention_b": b}, defaultdict(lambda: "en")) for a, b in cand[s]] for s in cand}
    Z = {s: np.array(feats[s], dtype=float).reshape(-1, 13) for s in cand}
    mu, sd = Z["train"].mean(0), Z["train"].std(0)
    sd[sd == 0] = 1.0
    pairs, labels = {}, {}
    for s in ("train", "dev"):
        pids = [f"{a}__{b}" for a, b in cand[s]]
        pairs[s] = {"ids": pids, "ia": torch.tensor([pos[a] for a, _ in cand[s]], dtype=torch.long),
                    "ib": torch.tensor([pos[b] for _, b in cand[s]], dtype=torch.long),
                    "z": torch.tensor((Z[s] - mu) / sd, dtype=torch.float32)}
        labels[s] = {f"{a}__{b}": int(by_id[a]["gold_cluster"] == by_id[b]["gold_cluster"]) for a, b in cand[s]}
    pairs["test"] = {"ids": [], "ia": torch.zeros(0, dtype=torch.long), "ib": torch.zeros(0, dtype=torch.long),
                     "z": torch.zeros((0, 13), dtype=torch.float32)}     # public test data are never used
    X = public_features(mentions, gcfg, ccfg)
    A = gnn.neighbour_index(len(ids), [(pos[a], pos[b]) for a, b, _ in edges])
    files = [src_dir / "mention_map.pkl"] + [src_dir / "lh" / f"mp_mp_t_{s}.pkl" for s in ("train", "dev")]
    names = gnn.feature_names(gcfg, ccfg)
    stats = {"name": scfg["name"], "licence": scfg["licence"], "path": scfg["path"],
             "mentions": dict(Counter(m["split"] for m in mentions)),
             "topics": dict(Counter(next(iter(v)) for v in topic_splits.values())),
             "candidate_pairs": {s: len(cand[s]) for s in cand},
             "candidate_pairs_same_event": {s: sum(labels[s].values()) for s in cand},
             "graph": gstats, "leakage_checks": {k: "pass (0)" for k in checks},
             "mentions_with_location": sum(m["location"] is not None for m in mentions),
             "mentions_with_agency": sum(m["agency"] is not None for m in mentions),
             "mentions_with_substance": int((X[:, [i for i, n in enumerate(names) if n.startswith("subst:")
                                                    and n not in ("subst:missing", "subst:unrecognised")]].sum(1) > 0).sum()),
             "mentions_with_quantity": int((X[:, names.index("qty:missing")] == 0).sum()),
             "input_sha256": {gnn.rel(f): gnn.sha256(f) for f in files}}
    return {"X": X, "A": A, "pairs": pairs, "labels": labels, "stats": stats,
            "texts": [public_text(m) for m in mentions]}


# --------------------------------------------------------------------------- sentence embeddings

DEFAULT_TEXT_CONFIG = ROOT / "config" / "text_pretraining.yaml"


def idte_text(m: dict) -> str:
    """Trigger and evidence sentence of an IDTE mention (no label, cluster, event or pair id)."""
    return f"{(m.get('event_trigger') or '').strip()} | {(m.get('evidence_text') or '').strip()}"


def public_text(m: dict) -> str:
    return f"{(m.get('trigger') or '').strip()} | {(m.get('sentence') or '').strip()}"


def text_embeddings(texts: list[str], name: str, ecfg: dict, threads: int = 10) -> tuple[np.ndarray, dict]:
    """Mean-pooled embeddings of the texts from the frozen encoder (safetensors only), cached under
    data/processed/ncb_bulletins/gnn/embeddings/ by a hash of the weights, settings and texts."""
    import hashlib
    import torch
    mdir = ROOT / ecfg["path"]
    if not (mdir / "model.safetensors").is_file():
        raise SystemExit(f"ERROR: {gnn.rel(mdir)}/model.safetensors not found (see config/text_pretraining.yaml)")
    h = hashlib.sha256()
    h.update(gnn.sha256(mdir / "model.safetensors").encode())
    h.update(str(ecfg["max_length"]).encode())
    for t in texts:
        h.update(t.encode("utf-8") + b"\0")
    key = h.hexdigest()
    cache = cm.DEFAULT_DIR / "gnn" / "embeddings" / f"{name}_{key[:16]}.npy"
    if cache.is_file():
        E = np.load(cache, allow_pickle=False)
    else:
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        tok = AutoTokenizer.from_pretrained(mdir)
        enc = AutoModel.from_pretrained(mdir, use_safetensors=True).eval()
        E = np.zeros((len(texts), enc.config.hidden_size), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda j: len(texts[j]))
        with torch.no_grad():
            for i in range(0, len(order), 64):
                k = order[i:i + 64]
                b = tok([texts[j] for j in k], truncation=True, max_length=ecfg["max_length"], padding=True,
                        return_tensors="pt")
                out = enc(**b).last_hidden_state
                mask = b["attention_mask"].unsqueeze(-1).to(out.dtype)
                E[k] = ((out * mask).sum(1) / mask.sum(1).clamp(min=1.0)).numpy()
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, E, allow_pickle=False)
    info = {"texts": len(texts), "dim": int(E.shape[1]), "input_key_sha256": key,
            "embeddings_sha256": hashlib.sha256(E.tobytes()).hexdigest(), "cache": gnn.rel(cache)}
    return E, info


def add_embeddings(X: np.ndarray, E: np.ndarray) -> np.ndarray:
    """[rule-based features | sentence embedding], one row per node in the same order."""
    if X.shape[0] != E.shape[0]:
        raise ValueError(f"{X.shape[0]} nodes but {E.shape[0]} embeddings")
    return np.concatenate([X, E.astype(X.dtype)], axis=1)


# --------------------------------------------------------------------------- scoring helpers

def score_state(state, X, A, pairs_s, mcfg) -> dict:
    """Scores of a fixed model on one split's candidate pairs."""
    import torch
    model = gnn.make_model(X.shape[1], 13, mcfg)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(X), A, pairs_s["ia"], pairs_s["ib"], pairs_s["z"])).numpy()
    return dict(zip(pairs_s["ids"], p.tolist()))


def evaluate_scores(d, ctx, scores, threshold, bseed) -> dict:
    return gnn.evaluate(d, ctx, {p for p, v in scores.items() if v >= threshold}, scores, bseed)


# --------------------------------------------------------------------------- main

def run(args) -> int:
    """Pre-train on each public dataset, fine-tune on IDTE, evaluate, write the bundle."""
    import torch
    t_start = time.time()
    gcfg = yaml.safe_load(Path(args.gnn_config).read_text(encoding="utf-8"))
    pcfg = yaml.safe_load(Path(args.pretrain_config).read_text(encoding="utf-8"))
    ccfg = cm.load_config(args.config)
    seeds = args.seeds or gcfg["training"]["seeds"]
    sources = args.sources or list(pcfg["sources"])
    provisional = args.labels == "current"

    d = gnn.load_inputs(args, gcfg)
    emb = getattr(args, "text_embeddings", False)
    tag = "-textemb" if emb else ""
    embeddings = {}
    if emb:
        ecfg = yaml.safe_load(Path(args.text_config).read_text(encoding="utf-8"))["encoder"]
        E, embeddings["idte"] = text_embeddings([idte_text(d["by_id"][m]) for m in d["ids"]], "idte", ecfg)
        d["X"] = add_embeddings(d["X"], E)
        print(f"IDTE node features + sentence embeddings: {d['X'].shape}")
    pt = gnn.pair_tensors(d)
    pos = {m: i for i, m in enumerate(d["ids"])}
    A = gnn.neighbour_index(len(d["ids"]), [(pos[a], pos[b]) for a, b, _ in d["edges"]])
    labels = {s: {pid: int(g == "SAME_EVENT") for pid, g in d["sup"][s]} for s in ("train", "dev")}
    ctx = {s: gnn.split_context(d, s) for s in ("dev", "test")}
    bseed = gcfg["evaluation"]["bootstrap_seed"]
    print(f"IDTE: {len(d['ids'])} mentions, {len(d['edges'])} edges; leakage checks passed")

    ckpt_dir = cm.DEFAULT_DIR / "gnn" / (args.name + "-pretrain" + tag + ("" if provisional else "-independent"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    runs, public, checkpoints, rows, pred_rows = defaultdict(list), {}, {}, [], []

    def record(model, seed, r, extra):
        r["eval"] = {}
        for s in ("dev", "test"):
            sc = r["scores"][s]
            r["eval"][s] = evaluate_scores(d, ctx[s], sc, r["threshold"], bseed)
            for p in sorted(sc):
                pred_rows.append({"pair_id": p, "split": s, "model": model, "seed": seed, "score": f"{sc[p]:.6f}",
                                  "threshold": f"{r['threshold']:.6f}",
                                  "predicted": "SAME_EVENT" if sc[p] >= r["threshold"] else "DIFFERENT_EVENT"})
            rows.append({"model": model, "seed": seed, "split": s, **gnn.flat(r["eval"][s]),
                         "best_epoch": r.get("best_epoch", ""), "threshold": round(r["threshold"], 6),
                         "runtime_s": r.get("runtime_seconds", "")})
        del r["scores"]
        runs[model].append({**r, **extra})
        e = r["eval"]
        print(f"{model:22s} seed {seed:4d}: thr {r['threshold']:.3f}  dev F1 {e['dev']['pairs']['f1']:5.1f}"
              f"  test F1 {e['test']['pairs']['f1']:5.1f} CoNLL {e['test']['coref']['conll_f1']:5.1f}")

    # no pre-training (must reproduce the committed run)
    for seed in seeds:
        r = gnn.train_seed(seed, d["X"], A, pt, labels, d["labelled"]["dev"], gcfg["training"], gcfg["model"],
                           gnn.TestGuard())
        r.pop("state")
        r.pop("history")
        record("graphsage", seed, r, {})

    for src in sources:
        t0 = time.time()
        P = load_public(src, pcfg["sources"][src], gcfg, ccfg)
        if emb:
            E, embeddings[src] = text_embeddings(P["texts"], src, ecfg)
            P["X"] = add_embeddings(P["X"], E)
        public[src] = P["stats"]
        print(f"{src}: {P['stats']['mentions']} mentions, candidates {P['stats']['candidate_pairs']} "
              f"(same event {P['stats']['candidate_pairs_same_event']}), edges {P['stats']['graph']['kept']}, "
              f"loaded in {time.time() - t0:.1f} s")
        ptcfg = {**pcfg["pretraining"]}
        public[src]["pretraining"] = []
        for seed in seeds:
            pre = gnn.train_seed(seed, P["X"], P["A"], P["pairs"], P["labels"], [], ptcfg, gcfg["model"],
                                 gnn.TestGuard())
            state = pre["state"]
            ck = ckpt_dir / f"pretrained_{src}_seed{seed}.pt"
            torch.save(state, ck)
            checkpoints[gnn.rel(ck)] = gnn.sha256(ck)
            public[src]["pretraining"].append({"seed": seed, "best_epoch": pre["best_epoch"],
                                               "epochs_run": pre["epochs_run"],
                                               "best_public_dev_pr_auc": pre["best_dev_pr_auc"],
                                               "train_pairs": pre["train_pairs"], "train_same": pre["train_same"],
                                               "runtime_seconds": pre["runtime_seconds"]})
            print(f"  pre-trained on {src}, seed {seed}: epoch {pre['best_epoch']}/{pre['epochs_run']}, "
                  f"public dev PR-AUC {pre['best_dev_pr_auc']}, {pre['runtime_seconds']} s")

            # zero-shot: pre-trained weights as they are; threshold from IDTE dev, test scored once
            guard = gnn.TestGuard()
            dev_sc = score_state(state, d["X"], A, pt["dev"], gcfg["model"])
            thr = gnn.dev_threshold(d["labelled"]["dev"], dev_sc)
            guard.freeze()
            guard.use()
            test_sc = score_state(state, d["X"], A, pt["test"], gcfg["model"])
            record(f"pretrained_{src}", seed, {"seed": seed, "threshold": thr, "scores": {"dev": dev_sc, "test": test_sc}},
                   {})

            # fine-tuning on IDTE with the protocol of the run without pre-training
            r = gnn.train_seed(seed, d["X"], A, pt, labels, d["labelled"]["dev"], gcfg["training"], gcfg["model"],
                               gnn.TestGuard(), init_state=state)
            ck = ckpt_dir / f"graphsage_pt_{src}_seed{seed}.pt"
            torch.save(r.pop("state"), ck)
            checkpoints[gnn.rel(ck)] = gnn.sha256(ck)
            r.pop("history")
            record(f"graphsage_pt_{src}", seed, r, {})

    # the run without pre-training must equal the committed one (without embeddings only)
    ref = ROOT / "validation" / (f"gnn-{args.name}-v0.1" + ("" if provisional else "-independent"))
    ref_csv = ref / "gnn_results.csv"
    without = {}
    if emb:
        wf = ROOT / "validation" / (f"gnn-pretrain-{args.name}-v0.1" + ("" if provisional else "-independent")) / "pretrain_results.json"
        if wf.is_file():
            wr = json.loads(wf.read_text(encoding="utf-8"))
            without = {"source": gnn.rel(wf), "summary": wr["summary"],
                       "per_seed": {m: [{"seed": r["seed"], **{s: {"f1": r["eval"][s]["pairs"]["f1"],
                                                                   "pr_auc": r["eval"][s].get("pr_auc")} for s in ("dev", "test")}}
                                        for r in rs] for m, rs in wr["runs"].items()}}
        no_pt_check = "not applicable (node features differ); compared with " + (without.get("source") or "nothing: run without embeddings not found")
    elif ref_csv.is_file():
        old = {(r["seed"], r["split"]): r for r in csv.DictReader(ref_csv.open(encoding="utf-8-sig"))
               if r["model"] == "graphsage" and r["seed"].isdigit()}
        mine = {(str(r["seed"]), r["split"]): r for r in rows if r["model"] == "graphsage"}
        bad = [k for k in mine if k in old and (str(mine[k]["f1"]), str(mine[k]["conll_f1"])) != (old[k]["f1"], old[k]["conll_f1"])]
        if bad:
            raise SystemExit(f"ERROR: GraphSAGE without pre-training differs from {ref_csv}: {bad}")
        no_pt_check = f"equal to {gnn.rel(ref_csv)} (pair F1 and CoNLL F1, every seed and split)"
    else:
        no_pt_check = f"not checked: {gnn.rel(ref_csv)} not found"
    print(f"GraphSAGE without pre-training: {no_pt_check}")

    base = gnn.baselines(d)
    base_eval = {b: {s: gnn.evaluate(d, ctx[s], base[b]["pred"], {p: base[b]["scores"][p] for p in d["cand_by_split"][s]},
                                     bseed) for s in ("dev", "test")} for b in ("rule_tuned", "logreg")}
    for b, x in base_eval.items():
        for s in ("dev", "test"):
            rows.append({"model": b, "seed": "", "split": s, **gnn.flat(x[s]), "best_epoch": "",
                         "threshold": base[b]["settings"]["threshold"], "runtime_s": ""})

    summary, comparison = {}, {}
    for m in runs:
        summary[m] = {s: gnn.aggregate([r for r in rows if r["model"] == m and r["split"] == s]) for s in ("dev", "test")}
        for s in ("dev", "test"):
            rows.append({"model": m, "seed": "mean", "split": s, **{k: v["mean"] for k, v in summary[m][s].items()}})
            rows.append({"model": m, "seed": "sd", "split": s, **{k: v["sd"] for k, v in summary[m][s].items()}})
    no_pt = {(r["seed"], r["split"]): r for r in rows if r["model"] == "graphsage" and isinstance(r["seed"], int)}
    for src in sources:
        m = f"graphsage_pt_{src}"
        comparison[m] = {}
        for s in ("dev", "test"):
            rs = [r for r in rows if r["model"] == m and r["split"] == s and isinstance(r["seed"], int)]
            lr = gnn.flat(base_eval["logreg"][s])
            comparison[m][s] = {
                "seeds": len(rs),
                "pair_f1_above_no_pretraining": sum(r["f1"] > no_pt[(r["seed"], s)]["f1"] for r in rs),
                "pair_f1_equal_to_no_pretraining": sum(r["f1"] == no_pt[(r["seed"], s)]["f1"] for r in rs),
                "conll_f1_above_no_pretraining": sum(r["conll_f1"] > no_pt[(r["seed"], s)]["conll_f1"] for r in rs),
                "pr_auc_above_no_pretraining": sum(r["pr_auc"] > no_pt[(r["seed"], s)]["pr_auc"] for r in rs),
                "pair_f1_above_logreg": sum(r["f1"] > lr["f1"] for r in rs), "logreg_pair_f1": lr["f1"]}

    import scipy
    import sklearn
    out = ROOT / "validation" / (f"gnn-pretrain{tag}-{args.name}-v0.1" + ("" if provisional else "-independent"))
    out.mkdir(parents=True, exist_ok=True)
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "platform": platform.platform(),
           "hardware": args.hardware, "torch_threads": torch.get_num_threads()}
    rep = {"name": args.name, "labels": args.labels, "provisional": provisional,
           "label_note": ("PROVISIONAL: current labels (Claude + manual, not independent)" if provisional
                          else "independent labels"),
           "seeds": seeds, "sources": sources, "public_datasets": public, "pretrain_config": pcfg,
           "model_config": gcfg["model"], "finetune_config": gcfg["training"],
           "idte_graph": d["graph_stats"], "idte_leakage_checks": d["leakage_checks"],
           "no_pretraining_check": no_pt_check, "runs": dict(runs), "summary": summary,
           "text_embeddings": embeddings or None, "without_text_embeddings": without or None,
           "node_features": int(d["X"].shape[1]),
           "baselines": {b: {"settings": base[b]["settings"], **base_eval[b]} for b in base_eval},
           "comparison": comparison, "runtime_seconds_total": round(time.time() - t_start, 1),
           "peak_memory_mb_process": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                           / (1024 * 1024 if sys.platform == "darwin" else 1024)),
           "environment": env}

    class A_:   # code_hashes expects these attributes
        gnn_config, config = args.gnn_config, args.config
    code = gnn.code_hashes(A_)
    for f in (HERE / "run_gnn_pretraining.py", HERE / "run_gnn_pretraining.sh", Path(args.pretrain_config),
              Path(args.text_config)):
        if f.is_file():
            code[gnn.rel(f)] = gnn.sha256(f)
    manifest = {"name": args.name, "labels": args.labels, "provisional": provisional, "command": " ".join(sys.argv),
                "regenerate": "bash scripts/run_gnn_pretraining.sh" + (" --text-embeddings" if emb else "")
                              + ("" if provisional else f" --labels {args.labels}"),
                "text_embeddings": embeddings or None,
                "git": gnn.git_commit(), "seeds": seeds, "sources": sources, "code_sha256": code,
                "idte_input_sha256": gnn.input_hashes(d, args), "idte_graph_sha256": d["graph_hash"],
                "public_input_sha256": {s: public[s]["input_sha256"] for s in sources},
                "checkpoints_sha256": checkpoints, "checkpoints_note": "not committed; regenerate with the command above",
                "environment": env}
    (out / "pretrain_results.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=gnn._json), encoding="utf-8")
    cols = ["model", "seed", "split", "pair_n", "gold_same", "tp", "fp", "fn", "precision", "recall", "f1", "pr_auc",
            "muc_f1", "b3_f1", "ceafe_f1", "lea_f1", "conll_f1", "cross_lingual_gold_same", "cross_lingual_tp",
            "cross_lingual_f1", "pair_f1_ci", "conll_f1_ci", "best_epoch", "threshold", "runtime_s"]
    pkgmod.write_csv(out / "pretrain_results.csv", rows, cols)
    pkgmod.write_csv(out / "predictions.csv", pred_rows, ["pair_id", "split", "model", "seed", "score", "threshold", "predicted"])
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=gnn._json), encoding="utf-8")
    (out / "pretrain_report.md").write_text(render(rep, manifest), encoding="utf-8")
    names = ["pretrain_results.json", "pretrain_results.csv", "predictions.csv", "run_manifest.json", "pretrain_report.md"]
    (out / "SHA256SUMS").write_text("".join(f"{gnn.sha256(out / n)}  {n}\n" for n in names), encoding="utf-8")
    print(render(rep, manifest))
    print(f"Output: {gnn.rel(out)}")
    return 0


LABEL = {"graphsage": "GraphSAGE, no pre-training", "rule_tuned": "rule_tuned", "logreg": "logreg"}


def label(m: str) -> str:
    if m.startswith("graphsage_pt_"):
        return f"GraphSAGE, pre-trained on {m[13:].upper()} + fine-tuned"
    if m.startswith("pretrained_"):
        return f"pre-trained on {m[11:].upper()} only (zero-shot)"
    return LABEL.get(m, m)


def render(rep: dict, man: dict) -> str:
    """pretrain_report.md from the results dictionary."""
    ms = gnn.ms
    emb = bool(rep.get("text_embeddings"))
    L = [f"# GraphSAGE with and without pre-training{', with sentence embeddings' if emb else ''}, {rep['name']} v0.1", ""]
    if rep["provisional"]:
        L += ["> **PROVISIONAL.** IDTE gold = current labels (Claude + manual, not independent).", ""]
    L += [f"Commit `{man['git']['commit']}`" + (" (with uncommitted changes)" if man["git"]["uncommitted_changes_to_tracked_files"] else "")
          + f"; seeds {', '.join(map(str, rep['seeds']))}. Same IDTE split, graph, metrics and bootstrap as "
          "`validation/gnn-working-a-v0.1/`. GraphSAGE without pre-training: " + rep["no_pretraining_check"] + ".", "",
          *([f"Node features: the 82 rule-based features + a {rep['text_embeddings']['idte']['dim']}-dimensional sentence "
             "embedding of \"trigger | sentence\" from a frozen multilingual encoder (paraphrase-multilingual-MiniLM-L12-v2, "
             f"mean pooling) = {rep['node_features']}. Everything else as in the run without embeddings.", ""] if emb else []),
          "## Public datasets used for pre-training", "",
          "| Dataset | Licence | Mentions (train / dev) | Candidate pairs train (same event) | Dev pairs | Edges kept | With location / agency / substance / quantity |",
          "|---|---|---|---|---|---|---|"]
    for s, p in rep["public_datasets"].items():
        L.append(f"| {p['name']} | {p['licence']} | {p['mentions'].get('train', 0)} / {p['mentions'].get('dev', 0)} | "
                 f"{p['candidate_pairs']['train']} ({p['candidate_pairs_same_event']['train']}) | {p['candidate_pairs']['dev']} | "
                 f"{sum(p['graph']['kept'].values())} {p['graph']['kept']} | {p['mentions_with_location']} / "
                 f"{p['mentions_with_agency']} / {p['mentions_with_substance']} / {p['mentions_with_quantity']} |")
    L += ["", "Pre-training per seed (best epoch, public dev PR-AUC):", ""]
    for s, p in rep["public_datasets"].items():
        L.append(f"- {p['name']}: " + "; ".join(f"seed {x['seed']} epoch {x['best_epoch']}, PR-AUC {x['best_public_dev_pr_auc']}, "
                                                f"{x['runtime_seconds']} s" for x in p["pretraining"]))
    for split in ("dev", "test"):
        L += ["", f"## IDTE {split}", "",
              "| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English TP |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, agg in rep["summary"].items():
            a = agg[split]
            L.append(f"| {label(m)} | {ms(a, 'precision')} | {ms(a, 'recall')} | {ms(a, 'f1')} | {ms(a, 'pr_auc')} | "
                     f"{ms(a, 'muc_f1')} | {ms(a, 'lea_f1')} | {ms(a, 'conll_f1')} | {ms(a, 'cross_lingual_tp')} |")
        for b, x in rep["baselines"].items():
            p, c = x[split]["pairs"], x[split]["coref"]
            cross = x[split]["pairs_by_group"].get("lang:cross", {})
            L.append(f"| {b} | {p['precision']} | {p['recall']} | {p['f1']} {x[split]['pair_f1_ci']} | {x[split].get('pr_auc')} | "
                     f"{c['muc']['f1']} | {c['lea']['f1']} | {c['conll_f1']} | {cross.get('tp', 0)} |")
        L += ["", "Per seed (pair F1 / CoNLL F1):", "", "| Model | " + " | ".join(str(s) for s in rep["seeds"]) + " |",
              "|---|" + "---|" * len(rep["seeds"])]
        for m, rs in rep["runs"].items():
            L.append(f"| {label(m)} | " + " | ".join(f"{r['eval'][split]['pairs']['f1']} / {r['eval'][split]['coref']['conll_f1']}"
                                                     for r in rs) + " |")
        for m, c in rep["comparison"].items():
            x = c[split]
            L.append("")
            L.append(f"{label(m)}: pair F1 above no pre-training in {x['pair_f1_above_no_pretraining']} of {x['seeds']} seeds "
                     f"(equal in {x['pair_f1_equal_to_no_pretraining']}); CoNLL F1 above in {x['conll_f1_above_no_pretraining']}; "
                     f"PR-AUC above in {x['pr_auc_above_no_pretraining']}; pair F1 above logreg ({x['logreg_pair_f1']}) in "
                     f"{x['pair_f1_above_logreg']}.")
    w = rep.get("without_text_embeddings")
    if w:
        L += ["", "## With and without sentence embeddings", "", f"Without: `{w['source']}`.", "",
              "| Model | Test pair F1 without | with | Test PR-AUC without | with | Dev pair F1 without | with |",
              "|---|---|---|---|---|---|---|"]
        for m in rep["summary"]:
            if m in w["summary"]:
                a, b = w["summary"][m], rep["summary"][m]
                L.append(f"| {label(m)} | {ms(a['test'], 'f1')} | {ms(b['test'], 'f1')} | {ms(a['test'], 'pr_auc')} | "
                         f"{ms(b['test'], 'pr_auc')} | {ms(a['dev'], 'f1')} | {ms(b['dev'], 'f1')} |")
        L += ["", "Seeds where pair F1 is higher with embeddings (test / dev):", ""]
        for m, rs in rep["runs"].items():
            if m in w["per_seed"]:
                old = {x["seed"]: x for x in w["per_seed"][m]}
                up = {sp: sum(r["eval"][sp]["pairs"]["f1"] > old[r["seed"]][sp]["f1"] for r in rs if r["seed"] in old)
                      for sp in ("test", "dev")}
                L.append(f"- {label(m)}: {up['test']} / {up['dev']} of {len(rs)}")
    e = rep["environment"]
    L += ["", "## Cost", "", f"Whole run {rep['runtime_seconds_total']} s (pre-training, fine-tuning, baselines, bootstrap); "
          f"peak memory of the process {rep['peak_memory_mb_process']} MB. Python {e['python']}, torch {e['torch']} "
          f"(CPU, {e['torch_threads']} thread); {e['platform']}; {e['hardware']}.", ""]
    return "\n".join(L)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="working-a")
    ap.add_argument("--labels", default="current", help="'current' or a final_independent_labels.csv")
    ap.add_argument("--split-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=cm.DEFAULT_DIR / "coreference")
    ap.add_argument("--config", type=Path, default=cm.DEFAULT_CONFIG, help="coreference config")
    ap.add_argument("--gnn-config", type=Path, default=gnn.DEFAULT_GNN_CONFIG)
    ap.add_argument("--pretrain-config", type=Path, default=DEFAULT_PT_CONFIG)
    ap.add_argument("--sources", nargs="*", default=None, help="public datasets (default: all in the config)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--text-embeddings", action="store_true",
                    help="add a frozen sentence embedding of each mention's text to the node features")
    ap.add_argument("--text-config", type=Path, default=DEFAULT_TEXT_CONFIG, help="encoder settings (section encoder)")
    ap.add_argument("--hardware", default="unknown")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
