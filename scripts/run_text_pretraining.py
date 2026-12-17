#!/usr/bin/env python3
"""A pre-trained text model, pre-trained on ECB+ and fine-tuned on IDTE (Issue #10 follow-up).

  python scripts/run_text_pretraining.py --name working-a [--labels current|PATH]
  (or: bash scripts/run_text_pretraining.sh)

IDTE is small (404 labelled train pairs), so the model starts from a multilingual language
model and from public event-coreference data instead of from scratch. Compares, on the same
IDTE split, seeds, metrics and bootstrap as the GNN runs:
  text_ce            multilingual MiniLM cross-encoder fine-tuned on IDTE only
  text_ce_ecb_only   the same model after ECB+ pre-training, used on IDTE as it is
                     (zero-shot; only the threshold is tuned on IDTE dev)
  text_ce_ecb        pre-trained on ECB+, then fine-tuned on IDTE exactly as text_ce

Model (config/text_pretraining.yaml): paraphrase-multilingual-MiniLM-L12-v2 (Apache-2.0, a local
copy under data/models/, loaded from safetensors only). Input = "trigger | sentence" of both
mentions as one pair; the mean-pooled output is joined with the 13 logistic-regression pair
features (same article, days apart, substance, quantity, location, ...) and an MLP gives the
SAME_EVENT score. Word embeddings are frozen.

ECB+ pre-training: the lemma-heuristic candidate pairs of the ECB+ train split (label = same
gold cluster), one epoch, done once with the first seed; ECB+ dev PR-AUC is reported; ECB+ test
is never used. IDTE fine-tuning: class-weighted BCE, early stopping on IDTE dev PR-AUC,
threshold tuned on IDTE dev, test scored once afterwards (TestGuard).

Writes validation/text-pretrain-NAME-v0.1/ (ids, scores and metrics only, no text):
    text_results.json, text_results.csv, predictions.csv, run_manifest.json,
    text_report.md, SHA256SUMS
The ECB+ pre-trained checkpoint goes to data/processed/ncb_bulletins/gnn/NAME-text/ (not committed).
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import platform
import resource
import sys
import time
from collections import defaultdict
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
rb, cm, pkgmod = gnn.rb, gnn.cm, gnn.pkgmod
ROOT = gnn.ROOT
DEFAULT_TEXT_CONFIG = ROOT / "config" / "text_pretraining.yaml"


# --------------------------------------------------------------------------- text of a mention

def idte_text(m: dict) -> str:
    """Trigger and evidence sentence of an IDTE mention (no label, cluster, event or pair id)."""
    return f"{(m.get('event_trigger') or '').strip()} | {(m.get('evidence_text') or '').strip()}"


def public_text(m: dict) -> str:
    return f"{(m.get('trigger') or '').strip()} | {(m.get('sentence') or '').strip()}"


# --------------------------------------------------------------------------- model

def make_model(encoder, hcfg: dict, pair_dim: int = 13, freeze_embeddings: bool = True):
    """Cross-encoder: encoder(pair text) -> mean pool -> [pooled, pair features] -> MLP -> logit."""
    import torch

    class CrossEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            h = encoder.config.hidden_size
            self.head = torch.nn.Sequential(torch.nn.Linear(h + pair_dim, hcfg["hidden"]), torch.nn.ReLU(),
                                            torch.nn.Dropout(hcfg["dropout"]), torch.nn.Linear(hcfg["hidden"], 1))

        def forward(self, enc, z):
            out = self.encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
            pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            return self.head(torch.cat([pooled, z], dim=1)).squeeze(1)

    model = CrossEncoder()
    if freeze_embeddings and hasattr(encoder, "embeddings"):
        encoder.embeddings.requires_grad_(False)
    return model


def load_encoder(ecfg: dict):
    """Tokenizer and encoder from the local copy; weights from safetensors only (no pickle)."""
    from transformers import AutoModel, AutoTokenizer
    path = ROOT / ecfg["path"]
    if not (path / "model.safetensors").is_file():
        raise SystemExit(f"ERROR: {gnn.rel(path)}/model.safetensors not found. Download {ecfg['hub_id']} "
                         f"(revision {ecfg['revision']}) into {ecfg['path']} first (see config/text_pretraining.yaml).")
    tok = AutoTokenizer.from_pretrained(path)
    enc = AutoModel.from_pretrained(path, use_safetensors=True)
    return tok, enc


def set_determinism(seed: int, threads: int):
    import torch
    gnn.set_determinism(seed)
    torch.set_num_threads(threads)


def batches(tok, ta, tb, z, idx, bs, max_length):
    import torch
    for i in range(0, len(idx), bs):
        k = idx[i:i + bs]
        enc = tok([ta[j] for j in k], [tb[j] for j in k], truncation=True, max_length=max_length,
                  padding=True, return_tensors="pt")
        yield k, dict(enc), z[torch.tensor(k, dtype=torch.long)]


def predict(model, tok, data: dict, max_length: int, bs: int = 64) -> np.ndarray:
    import torch
    model.eval()
    out = np.zeros(len(data["ids"]), dtype=float)
    order = sorted(range(len(data["ids"])), key=lambda j: len(data["a"][j]) + len(data["b"][j]))  # less padding
    with torch.no_grad():
        for k, enc, z in batches(tok, data["a"], data["b"], data["z"], order, bs, max_length):
            out[k] = torch.sigmoid(model(enc, z)).numpy()
    return out


def fit(model, tok, data: dict, y: dict, cfg: dict, seed: int, max_length: int, dev: dict | None, y_dev: dict | None,
        epochs: int, patience: int | None) -> dict:
    """Train on data[ids in y]; with dev, keep the epoch with the best dev PR-AUC."""
    import torch
    train_k = [j for j, pid in enumerate(data["ids"]) if pid in y]
    target = torch.tensor([float(y.get(pid, 0)) for pid in data["ids"]])      # used only at labelled positions
    pos = float(sum(y[data["ids"][j]] for j in train_k))
    pw = (len(train_k) - pos) / pos if cfg["class_weighted_bce"] and pos else 1.0
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    head_p = [p for n, p in model.named_parameters() if n.startswith("head.") and p.requires_grad]
    enc_p = [p for n, p in model.named_parameters() if not n.startswith("head.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": cfg["lr_encoder"]}, {"params": head_p, "lr": cfg["lr_head"]}],
                            weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    dev_k = [j for j, pid in enumerate(dev["ids"]) if pid in y_dev] if dev is not None else []
    best = {"ap": -1.0, "epoch": 0, "state": None}
    history, wait = [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = [train_k[i] for i in torch.randperm(len(train_k), generator=gen).tolist()]
        total, n = 0.0, 0
        for k, enc, z in batches(tok, data["a"], data["b"], data["z"], order, cfg["batch_size"], max_length):
            opt.zero_grad()
            loss = loss_fn(model(enc, z), target[torch.tensor(k, dtype=torch.long)])
            loss.backward()
            opt.step()
            total, n = total + float(loss) * len(k), n + len(k)
        if dev is None:
            history.append([epoch, round(total / n, 5), None])
            continue
        p = predict(model, tok, dev, max_length)
        ap = gnn.average_precision([y_dev[dev["ids"][j]] for j in dev_k], p[dev_k])
        history.append([epoch, round(total / n, 5), round(ap, 5)])
        if ap > best["ap"]:
            best, wait = {"ap": ap, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}, 0
        else:
            wait += 1
            if patience is not None and wait >= patience:
                break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return {"best_epoch": best["epoch"] or len(history), "epochs_run": len(history),
            "best_dev_pr_auc": round(best["ap"], 4) if dev is not None else None, "pos_weight": round(pw, 4),
            "train_pairs": len(train_k), "train_same": int(pos), "history": history}


# --------------------------------------------------------------------------- data

def idte_data(d: dict) -> tuple[dict, dict]:
    """Per split: candidate pair ids, both texts and the standardised 13 pair features (as the GNN)."""
    pt = gnn.pair_tensors(d)
    data = {}
    for s in gnn.SPLITS:
        ids = pt[s]["ids"]
        data[s] = {"ids": ids, "a": [idte_text(d["by_id"][d["cand"][p]["mention_a"]]) for p in ids],
                   "b": [idte_text(d["by_id"][d["cand"][p]["mention_b"]]) for p in ids], "z": pt[s]["z"]}
    labels = {s: {pid: int(g == "SAME_EVENT") for pid, g in d["sup"][s]} for s in ("train", "dev")}
    return data, labels


def public_data(src: str, scfg: dict, ccfg: dict) -> dict:
    """ECB+ (or GVC) candidate pairs of train and dev with texts, pair features and labels."""
    import torch
    src_dir = ROOT / scfg["path"]
    mentions = ptm.public_mentions(src_dir, scfg["entities"])
    by_id = {m["mention_id"]: m for m in mentions}
    cand = {s: ptm.public_candidates(src_dir, s, {m["mention_id"] for m in mentions if m["split"] == s})
            for s in ("train", "dev")}
    bad = sum(by_id[a]["split"] != by_id[b]["split"] for s in cand for a, b in cand[s])
    if bad:
        raise gnn.LeakageError(f"LEAKAGE CHECK FAILED ({src}): {bad} candidate pairs cross splits")
    Z = {s: np.array([rb.vector({"features": ptm.public_pair_features(by_id[a], by_id[b], ccfg), "mention_a": a,
                                 "mention_b": b}, defaultdict(lambda: "en")) for a, b in cand[s]], dtype=float).reshape(-1, 13)
         for s in cand}
    mu, sd = Z["train"].mean(0), Z["train"].std(0)
    sd[sd == 0] = 1.0
    data, labels = {}, {}
    for s in cand:
        ids = [f"{a}__{b}" for a, b in cand[s]]
        data[s] = {"ids": ids, "a": [public_text(by_id[a]) for a, _ in cand[s]],
                   "b": [public_text(by_id[b]) for _, b in cand[s]],
                   "z": torch.tensor((Z[s] - mu) / sd, dtype=torch.float32)}
        labels[s] = {f"{a}__{b}": int(by_id[a]["gold_cluster"] == by_id[b]["gold_cluster"]) for a, b in cand[s]}
    files = [src_dir / "mention_map.pkl"] + [src_dir / "lh" / f"mp_mp_t_{s}.pkl" for s in cand]
    stats = {"name": scfg["name"], "licence": scfg["licence"], "path": scfg["path"],
             "candidate_pairs": {s: len(cand[s]) for s in cand},
             "candidate_pairs_same_event": {s: sum(labels[s].values()) for s in cand},
             "input_sha256": {gnn.rel(f): gnn.sha256(f) for f in files}}
    return {"data": data, "labels": labels, "stats": stats}


# --------------------------------------------------------------------------- main

def run(args) -> int:
    import torch
    t_start = time.time()
    gcfg = yaml.safe_load(Path(args.gnn_config).read_text(encoding="utf-8"))
    tcfg = yaml.safe_load(Path(args.text_config).read_text(encoding="utf-8"))
    pcfg = yaml.safe_load(Path(args.pretrain_config).read_text(encoding="utf-8"))
    ccfg = cm.load_config(args.config)
    seeds = args.seeds or gcfg["training"]["seeds"]
    provisional = args.labels == "current"
    ecfg, hcfg, threads = tcfg["encoder"], tcfg["head"], tcfg["threads"]
    L = ecfg["max_length"]

    d = gnn.load_inputs(args, gcfg)
    data, labels = idte_data(d)
    ctx = {s: gnn.split_context(d, s) for s in ("dev", "test")}
    bseed = gcfg["evaluation"]["bootstrap_seed"]
    print(f"IDTE: {len(d['ids'])} mentions; candidate pairs " + ", ".join(f"{s} {len(data[s]['ids'])}" for s in gnn.SPLITS)
          + f"; labelled train {len(labels['train'])} ({sum(labels['train'].values())} same); leakage checks passed")

    ckpt_dir = cm.DEFAULT_DIR / "gnn" / (args.name + "-text" + ("" if provisional else "-independent"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    runs, rows, pred_rows, checkpoints = defaultdict(list), [], [], {}

    def record(model_name, seed, r, scores, thr):
        r["eval"] = {}
        for s in ("dev", "test"):
            sc = scores[s]
            r["eval"][s] = gnn.evaluate(d, ctx[s], {p for p, v in sc.items() if v >= thr}, sc, bseed)
            for p in sorted(sc):
                pred_rows.append({"pair_id": p, "split": s, "model": model_name, "seed": seed, "score": f"{sc[p]:.6f}",
                                  "threshold": f"{thr:.6f}", "predicted": "SAME_EVENT" if sc[p] >= thr else "DIFFERENT_EVENT"})
            rows.append({"model": model_name, "seed": seed, "split": s, **gnn.flat(r["eval"][s]),
                         "best_epoch": r.get("best_epoch", ""), "threshold": round(thr, 6),
                         "runtime_s": r.get("runtime_seconds", "")})
        runs[model_name].append({**r, "threshold": thr})
        e = r["eval"]
        print(f"{model_name:18s} seed {seed:4d}: thr {thr:.3f}  dev F1 {e['dev']['pairs']['f1']:5.1f}"
              f"  test F1 {e['test']['pairs']['f1']:5.1f} CoNLL {e['test']['coref']['conll_f1']:5.1f}", flush=True)

    def finetune_and_score(model_name, seed, init_state):
        """IDTE fine-tuning (same protocol with and without pre-training); test scored once."""
        t0 = time.time()
        set_determinism(seed, threads)
        tok, enc = load_encoder(ecfg)
        model = make_model(enc, hcfg, 13, ecfg["freeze_embeddings"])
        if init_state is not None:
            model.load_state_dict(init_state)
        fcfg = tcfg["finetuning"]
        r = fit(model, tok, data["train"], labels["train"], fcfg, seed, L, data["dev"], labels["dev"],
                fcfg["max_epochs"], fcfg["patience"])
        dev_sc = dict(zip(data["dev"]["ids"], predict(model, tok, data["dev"], L).tolist()))
        thr = gnn.dev_threshold(d["labelled"]["dev"], dev_sc)
        guard = gnn.TestGuard()
        guard.freeze()                      # weights and threshold fixed from here on
        guard.use()
        test_sc = dict(zip(data["test"]["ids"], predict(model, tok, data["test"], L).tolist()))
        r["seed"], r["runtime_seconds"] = seed, round(time.time() - t0, 1)
        r["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        record(model_name, seed, r, {"dev": dev_sc, "test": test_sc}, thr)

    # 1. no pre-training on event data (the language model only)
    if not args.skip_no_pretraining:
        for seed in seeds:
            finetune_and_score("text_ce", seed, None)

    # 2. pre-training on ECB+, once (first seed)
    src = tcfg["pretraining"]["source"]
    P = public_data(src, pcfg["sources"][src], ccfg)
    pre_cfg = tcfg["pretraining"]
    t0 = time.time()
    set_determinism(seeds[0], threads)
    tok, enc = load_encoder(ecfg)
    model = make_model(enc, hcfg, 13, ecfg["freeze_embeddings"])
    print(f"pre-training on {src}: {P['stats']['candidate_pairs']} pairs "
          f"(same {P['stats']['candidate_pairs_same_event']}), {pre_cfg['epochs']} epoch(s)", flush=True)
    pre = fit(model, tok, P["data"]["train"], P["labels"]["train"], pre_cfg, seeds[0], L, None, None,
              pre_cfg["epochs"], None)
    pdev = predict(model, tok, P["data"]["dev"], L)
    ydev = [P["labels"]["dev"][p] for p in P["data"]["dev"]["ids"]]
    pre.update({"seed": seeds[0], "public_dev_pr_auc": round(gnn.average_precision(ydev, pdev), 4),
                "public_dev_chance": round(sum(ydev) / len(ydev), 4), "runtime_seconds": round(time.time() - t0, 1)})
    state = copy.deepcopy(model.state_dict())
    ck = ckpt_dir / f"text_ce_pretrained_{src}_seed{seeds[0]}.pt"
    torch.save(state, ck)
    checkpoints[gnn.rel(ck)] = gnn.sha256(ck)
    print(f"  {src} dev PR-AUC {pre['public_dev_pr_auc']} (chance {pre['public_dev_chance']}), {pre['runtime_seconds']} s",
          flush=True)

    # 3. zero-shot on IDTE (deterministic given the weights: one row, the threshold from IDTE dev)
    dev_sc = dict(zip(data["dev"]["ids"], predict(model, tok, data["dev"], L).tolist()))
    thr = gnn.dev_threshold(d["labelled"]["dev"], dev_sc)
    guard = gnn.TestGuard()
    guard.freeze()
    guard.use()
    test_sc = dict(zip(data["test"]["ids"], predict(model, tok, data["test"], L).tolist()))
    record(f"text_ce_{src}_only", seeds[0], {"seed": seeds[0]}, {"dev": dev_sc, "test": test_sc}, thr)
    del model, enc

    # 4. ECB+ pre-training + IDTE fine-tuning, every seed
    for seed in seeds:
        finetune_and_score(f"text_ce_{src}", seed, state)

    # baselines and the GraphSAGE runs for comparison (committed results, not recomputed)
    base = gnn.baselines(d)
    base_eval = {b: {s: gnn.evaluate(d, ctx[s], base[b]["pred"], {p: base[b]["scores"][p] for p in d["cand_by_split"][s]},
                                     bseed) for s in ("dev", "test")} for b in ("rule_default", "rule_tuned", "logreg")}
    baseline_check = gnn.check_baselines_match(d, args, base_eval)
    base_eval.pop("rule_default")
    for b, x in base_eval.items():
        for s in ("dev", "test"):
            rows.append({"model": b, "seed": "", "split": s, **gnn.flat(x[s]), "best_epoch": "",
                         "threshold": base[b]["settings"]["threshold"], "runtime_s": ""})
    summary = {}
    for m in runs:
        summary[m] = {s: gnn.aggregate([r for r in rows if r["model"] == m and r["split"] == s]) for s in ("dev", "test")}
        for s in ("dev", "test"):
            rows.append({"model": m, "seed": "mean", "split": s, **{k: v["mean"] for k, v in summary[m][s].items()}})
            rows.append({"model": m, "seed": "sd", "split": s, **{k: v["sd"] for k, v in summary[m][s].items()}})
    comparison = {}
    nopt = {(r["seed"], r["split"]): r for r in rows if r["model"] == "text_ce" and isinstance(r["seed"], int)}
    if nopt:
        for s in ("dev", "test"):
            rs = [r for r in rows if r["model"] == f"text_ce_{src}" and r["split"] == s and isinstance(r["seed"], int)]
            lr = gnn.flat(base_eval["logreg"][s])
            comparison[s] = {"seeds": len(rs),
                             "pair_f1_above_no_pretraining": sum(r["f1"] > nopt[(r["seed"], s)]["f1"] for r in rs),
                             "pr_auc_above_no_pretraining": sum(r["pr_auc"] > nopt[(r["seed"], s)]["pr_auc"] for r in rs),
                             "pair_f1_above_logreg": sum(r["f1"] > lr["f1"] for r in rs), "logreg_pair_f1": lr["f1"]}
    gnn_ref = {}
    for folder, fname, models in ((f"gnn-{args.name}-v0.1", "gnn_results.json", ("graphsage",)),
                                  (f"gnn-pretrain-{args.name}-v0.1", "pretrain_results.json", ("graphsage_pt_ecb",))):
        f = ROOT / "validation" / (folder + ("" if provisional else "-independent")) / fname
        if f.is_file():
            sm = json.loads(f.read_text(encoding="utf-8"))["summary"]
            for m in models:
                if m in sm:
                    gnn_ref[m] = {"source": gnn.rel(f), **{s: sm[m][s] for s in ("dev", "test")}}

    import sklearn
    import transformers
    out = ROOT / "validation" / (f"text-pretrain-{args.name}-v0.1" + ("" if provisional else "-independent"))
    out.mkdir(parents=True, exist_ok=True)
    env = {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
           "numpy": np.__version__, "scikit-learn": sklearn.__version__, "platform": platform.platform(),
           "hardware": args.hardware, "torch_threads": torch.get_num_threads()}
    for r in runs.values():
        for x in r:
            x.pop("history", None)
    rep = {"name": args.name, "labels": args.labels, "provisional": provisional,
           "label_note": ("PROVISIONAL: current labels (Claude + manual, not independent)" if provisional
                          else "independent labels"),
           "seeds": seeds, "text_config": tcfg, "pretraining": {src: {**P["stats"], **pre}},
           "idte_leakage_checks": d["leakage_checks"], "baseline_check": baseline_check, "runs": dict(runs),
           "summary": summary, "comparison": comparison, "graphsage_reference": gnn_ref,
           "baselines": {b: {"settings": base[b]["settings"], **base_eval[b]} for b in base_eval},
           "runtime_seconds_total": round(time.time() - t_start, 1),
           "peak_memory_mb_process": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                           / (1024 * 1024 if sys.platform == "darwin" else 1024)),
           "environment": env}

    class A_:
        gnn_config, config = args.gnn_config, args.config
    code = gnn.code_hashes(A_)
    for f in (HERE / "run_text_pretraining.py", HERE / "run_text_pretraining.sh", HERE / "run_gnn_pretraining.py",
              Path(args.text_config), Path(args.pretrain_config)):
        if f.is_file():
            code[gnn.rel(f)] = gnn.sha256(f)
    mdir = ROOT / ecfg["path"]
    manifest = {"name": args.name, "labels": args.labels, "provisional": provisional, "command": " ".join(sys.argv),
                "regenerate": "bash scripts/run_text_pretraining.sh" + ("" if provisional else f" --labels {args.labels}"),
                "git": gnn.git_commit(), "seeds": seeds, "code_sha256": code,
                "idte_input_sha256": gnn.input_hashes(d, args), "public_input_sha256": P["stats"]["input_sha256"],
                "encoder": {"hub_id": ecfg["hub_id"], "revision": ecfg["revision"], "licence": ecfg["licence"],
                            "model_safetensors_sha256": gnn.sha256(mdir / "model.safetensors")},
                "checkpoints_sha256": checkpoints, "checkpoints_note": "not committed; regenerate with the command above",
                "environment": env}
    (out / "text_results.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=gnn._json), encoding="utf-8")
    cols = ["model", "seed", "split", "pair_n", "gold_same", "tp", "fp", "fn", "precision", "recall", "f1", "pr_auc",
            "muc_f1", "b3_f1", "ceafe_f1", "lea_f1", "conll_f1", "cross_lingual_gold_same", "cross_lingual_tp",
            "cross_lingual_f1", "pair_f1_ci", "conll_f1_ci", "best_epoch", "threshold", "runtime_s"]
    pkgmod.write_csv(out / "text_results.csv", rows, cols)
    pkgmod.write_csv(out / "predictions.csv", pred_rows, ["pair_id", "split", "model", "seed", "score", "threshold", "predicted"])
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=gnn._json), encoding="utf-8")
    (out / "text_report.md").write_text(render(rep, manifest), encoding="utf-8")
    names = ["text_results.json", "text_results.csv", "predictions.csv", "run_manifest.json", "text_report.md"]
    (out / "SHA256SUMS").write_text("".join(f"{gnn.sha256(out / n)}  {n}\n" for n in names), encoding="utf-8")
    print(render(rep, manifest))
    print(f"Output: {gnn.rel(out)}")
    return 0


LABEL = {"text_ce": "Text model, no pre-training on event data", "text_ce_ecb": "Text model, pre-trained on ECB+ + fine-tuned",
         "text_ce_ecb_only": "Text model, pre-trained on ECB+ only (zero-shot)",
         "graphsage": "GraphSAGE, no pre-training", "graphsage_pt_ecb": "GraphSAGE, pre-trained on ECB+ + fine-tuned"}


def render(rep: dict, man: dict) -> str:
    ms = gnn.ms
    pre = next(iter(rep["pretraining"].values()))
    e, c = rep["environment"], rep["text_config"]
    L = [f"# Pre-trained text model (ECB+ -> IDTE), {rep['name']} v0.1", ""]
    if rep["provisional"]:
        L += ["> **PROVISIONAL.** IDTE gold = current labels (Claude + manual, not independent).", ""]
    L += [f"Commit `{man['git']['commit']}`" + (" (with uncommitted changes)" if man["git"]["uncommitted_changes_to_tracked_files"] else "")
          + f"; seeds {', '.join(map(str, rep['seeds']))}. Same IDTE split, metrics, dev threshold and bootstrap as "
          f"`validation/gnn-{rep['name']}-v0.1/`. Baselines: {rep['baseline_check']}.", "",
          f"Encoder `{c['encoder']['hub_id']}` ({c['encoder']['licence']}, revision `{c['encoder']['revision'][:7]}`), "
          f"input \"trigger | sentence\" of both mentions (max {c['encoder']['max_length']} tokens) + the 13 pair features; "
          f"word embeddings frozen.", "",
          f"ECB+ pre-training ({pre['licence']}): {pre['candidate_pairs']['train']} train pairs "
          f"({pre['candidate_pairs_same_event']['train']} same event), {pre['epochs_run']} epoch, seed {pre['seed']}, "
          f"{pre['runtime_seconds']} s. ECB+ dev PR-AUC {pre['public_dev_pr_auc']} (chance {pre['public_dev_chance']}).", ""]
    for split in ("dev", "test"):
        L += [f"## IDTE {split}", "",
              "| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English TP |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, agg in rep["summary"].items():
            a = agg[split]
            L.append(f"| {LABEL.get(m, m)} | {ms(a, 'precision')} | {ms(a, 'recall')} | {ms(a, 'f1')} | {ms(a, 'pr_auc')} | "
                     f"{ms(a, 'muc_f1')} | {ms(a, 'lea_f1')} | {ms(a, 'conll_f1')} | {ms(a, 'cross_lingual_tp')} |")
        for m, x in rep["graphsage_reference"].items():
            a = x[split]
            L.append(f"| {LABEL.get(m, m)} (from `{x['source']}`) | {ms(a, 'precision')} | {ms(a, 'recall')} | {ms(a, 'f1')} | "
                     f"{ms(a, 'pr_auc')} | {ms(a, 'muc_f1')} | {ms(a, 'lea_f1')} | {ms(a, 'conll_f1')} | {ms(a, 'cross_lingual_tp')} |")
        for b, x in rep["baselines"].items():
            p, co = x[split]["pairs"], x[split]["coref"]
            cross = x[split]["pairs_by_group"].get("lang:cross", {})
            L.append(f"| {b} | {p['precision']} | {p['recall']} | {p['f1']} {x[split]['pair_f1_ci']} | {x[split].get('pr_auc')} | "
                     f"{co['muc']['f1']} | {co['lea']['f1']} | {co['conll_f1']} | {cross.get('tp', 0)} |")
        L += ["", "Per seed (pair F1 / CoNLL F1, best epoch):", "", "| Model | " + " | ".join(str(s) for s in rep["seeds"]) + " |",
              "|---|" + "---|" * len(rep["seeds"])]
        for m, rs in rep["runs"].items():
            L.append(f"| {LABEL.get(m, m)} | " + " | ".join(
                f"{r['eval'][split]['pairs']['f1']} / {r['eval'][split]['coref']['conll_f1']}"
                + (f" (ep {r['best_epoch']})" if r.get("best_epoch") else "") for r in rs) + " |")
        if rep["comparison"]:
            x = rep["comparison"][split]
            L += ["", f"Pre-trained + fine-tuned vs no pre-training: pair F1 higher in {x['pair_f1_above_no_pretraining']} "
                  f"of {x['seeds']} seeds, PR-AUC higher in {x['pr_auc_above_no_pretraining']}; pair F1 above logreg "
                  f"({x['logreg_pair_f1']}) in {x['pair_f1_above_logreg']}."]
        L.append("")
    L += ["## Cost", "", f"Whole run {rep['runtime_seconds_total']} s; peak memory {rep['peak_memory_mb_process']} MB. "
          f"Python {e['python']}, torch {e['torch']}, transformers {e['transformers']} (CPU, {e['torch_threads']} threads); "
          f"{e['platform']}; {e['hardware']}.", ""]
    return "\n".join(L)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="working-a")
    ap.add_argument("--labels", default="current", help="'current' or a final_independent_labels.csv")
    ap.add_argument("--split-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=cm.DEFAULT_DIR / "coreference")
    ap.add_argument("--config", type=Path, default=cm.DEFAULT_CONFIG, help="coreference config")
    ap.add_argument("--gnn-config", type=Path, default=gnn.DEFAULT_GNN_CONFIG)
    ap.add_argument("--pretrain-config", type=Path, default=ptm.DEFAULT_PT_CONFIG)
    ap.add_argument("--text-config", type=Path, default=DEFAULT_TEXT_CONFIG)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--skip-no-pretraining", action="store_true", help="debugging only")
    ap.add_argument("--hardware", default="unknown")
    return ap.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
