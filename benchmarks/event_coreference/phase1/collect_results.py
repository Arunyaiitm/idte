"""Issue #8 Phase 1: score the reproduced ECB+ outputs and write machine-readable results.

Reads the gold and system key files written by lemma_ce_coref in the run directory,
scores them with the CoVal scorer bundled in that repository (the paper's scorer),
adds mention-pair (link) precision/recall/F1 computed from the same clusters, and
writes results/phase1_results.{json,csv} in the Issue #8 result schema.

PR-AUC is the average precision of the cross-encoder's pair scores, mean of both directions
(the score the method thresholds at 0.5), computed two ways:
  pr_auc             over all gold coreference links of the split (pairs the heuristic never
                     proposed count as missed), the same universe as pair_precision/recall/f1;
  pr_auc_candidates  over the heuristic's candidate pairs only.
It is only defined for the cross-encoder rows; the heuristic rows make hard decisions.

Run inside the coref-bench container:
    python benchmarks/event_coreference/phase1/collect_results.py                 # Phase 1 (released checkpoint)
    python benchmarks/event_coreference/phase1/collect_results.py \
        --data data/benchmarks/runs/phase1b/results --logs data/benchmarks/runs/phase1b/results/logs \
        --out phase1b_results --checkpoint "D_small retrained (seed 42)" --seed 42  # a retraining run
"""
import argparse
import csv
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "data/benchmarks/runs/phase1/lemma_ce_coref"
LOGS = ROOT / "data/benchmarks/runs/phase1/logs"
OUT = HERE / "results"
sys.path.insert(0, str(RUN))
from coval.coval.conll.reader import get_coref_infos  # noqa: E402
from coval.coval.eval.evaluator import evaluate_documents, muc, b_cubed, ceafe, lea  # noqa: E402

MENTION_MAP = RUN / "datasets/ecb/mention_map.pkl"   # same file (SHA-256 checked) in every run
RELEASED_CKPT = "authors' released ecb_small (sha256 ce57858bd8d1ca953fc666158f635d1411ceb63dce5d3449971962f145977849)"
SCORER = "CoVal as bundled in lemma_ce_coref@55cc618"
HEU_OF = {"LH+D_small": "lh", "LH_Ora+D_small": "lh_oracle"}
CONFIG = {
    "LH": "lh('ecb', threshold=0.05); predict('ecb', 'test', heu='lh')",
    "LH_Ora": "lh_oracle('ecb', threshold=0.05); predict('ecb', 'test', heu='lh_oracle')",
    "LH+D_small": "save_dpos_scores('ecb', 'test', <checkpoint>, heu='lh', text_key='bert_sentence', "
                  "max_sentence_len=512, long=False); predict_with_dpos(..., heu='lh', threshold=0.5)",
    "LH_Ora+D_small": "save_dpos_scores('ecb', 'test', <checkpoint>, heu='lh_oracle', text_key='bert_sentence', "
                      "max_sentence_len=512, long=False); predict_with_dpos(..., heu='lh_oracle', threshold=0.5)",
}

METHOD_COMMIT = "55cc6185b5ae901d9f5375bc90cb96820aa38581"
DATASET_COMMIT = "3aa071e12fd08fc0705b16bb1841e7a9c5c22420"

# Paper Table 5 (ECB+ test, gold mentions, predicted topics), CoNLL F1 and sub-scores.
PAPER = {
    "LH": dict(muc=(85.1, 75.6, 80.1), b3=(83.2, 72.2, 77.3), ceafe=(66.2, 78.1, 71.7), lea=(67.3, 62.6, 64.9), conll=76.4),
    "LH_Ora": dict(muc=(99.1, 79.6, 88.3), b3=(97.9, 67.7, 80.0), ceafe=(65.9, 93.7, 77.4), lea=(85.1, 63.8, 72.9), conll=81.9),
    "LH+D_small": dict(muc=(76.2, 86.9, 81.2), b3=(77.8, 85.7, 81.6), ceafe=(83.9, 73.0, 78.1), lea=(68.7, 71.5, 70.1), conll=80.3),
    "LH_Ora+D_small": dict(muc=(89.8, 87.6, 88.7), b3=(90.7, 80.2, 85.1), ceafe=(82.5, 85.1, 83.8), lea=(83.3, 72.2, 77.3), conll=85.9),
}

SYSTEMS = {
    "LH": "evt_gold_lh_test.keyfile",
    "LH_Ora": "evt_gold_lh_oracle_test.keyfile",
    "LH+D_small": "evt_gold_dpos_lh.keyfile",
    "LH_Ora+D_small": "evt_gold_dpos_lh_oracle.keyfile",
}
LOG_OF = {"LH+D_small": "lh_dsmall_ecb_test.log", "LH_Ora+D_small": "lhora_dsmall_ecb_test.log"}


def r1(x):
    # Same rounding as lemma_ce_coref/prediction.py
    return float(round(round(x, 3) * 100, 1))


def clusters_of(keyfile):
    out = {}
    for line in Path(keyfile).read_text().splitlines():
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 5:
            out[parts[3]] = re.sub(r"[()]", "", parts[4])
    return out


def links(cmap):
    groups = {}
    for m, c in cmap.items():
        groups.setdefault(c, []).append(m)
    return {tuple(sorted(p)) for g in groups.values() for p in itertools.combinations(g, 2)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path and Path(path).is_file() else None


def average_precision(scored, n_pos):
    """Step-wise average precision (as sklearn's average_precision_score) of (score, label) pairs;
    n_pos may exceed the positives in `scored`, which then count as never retrieved."""
    if not n_pos:
        return None
    ap, tp = 0.0, 0
    ranked = sorted(scored, key=lambda x: -x[0])
    i = 0
    while i < len(ranked):  # ties share one threshold
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        new_tp = sum(l for _, l in ranked[i:j])
        if new_tp:
            tp += new_tp
            ap += (new_tp / n_pos) * (tp / j)
        i = j
    return ap


def pr_auc(data, heu, gold, gold_links):
    """PR-AUC of the cross-encoder pair scores, over all gold links and over candidates only.

    The pair score is the mean of both directions (a,b) and (b,a), as the method uses.
    Also returns SHA-256 hashes of the pair file and of the score values.
    """
    import pickle
    import torch  # noqa: F401  (the score pickles hold torch tensors)
    d = Path(data) / "dpos"
    pf, af, bf = (d / f"test_{heu}_pairs.pkl", d / f"test_{heu}_scores_ab.pkl", d / f"test_{heu}_scores_ba.pkl")
    if not (pf.is_file() and af.is_file() and bf.is_file()):
        return None, None, {}
    pairs = pickle.load(open(pf, "rb"))
    ab = pickle.load(open(af, "rb")).reshape(-1).tolist()
    ba = pickle.load(open(bf, "rb")).reshape(-1).tolist()
    best = {}
    for (m1, m2), x, y in zip(pairs, ab, ba):
        k = tuple(sorted((m1, m2)))
        best[k] = max(best.get(k, 0.0), (x + y) / 2)
    scored = [(v, int(k in gold_links)) for k, v in best.items()]
    n_cand_pos = sum(l for _, l in scored)
    # Hash the values, not the pickle bytes: torch pickles embed storage ids, so identical scores
    # can give different files. float32 little-endian, in the method's pair order.
    import struct
    vh = lambda xs: hashlib.sha256(struct.pack(f"<{len(xs)}f", *xs)).hexdigest()
    hashes = {"pairs_sha256": sha256(pf), "scores_ab_values_sha256": vh(ab), "scores_ba_values_sha256": vh(ba)}
    return average_precision(scored, len(gold_links)), average_precision(scored, n_cand_pos), hashes


def log_stats(name):
    """Read candidate-pair P/R/F1, runtime and peak memory from a run log."""
    p = LOGS / name
    if not name or not p.is_file():
        return {}
    t = p.read_text(errors="replace")
    g = lambda pat: (re.findall(pat, t) or [None])[-1]
    stats = {
        "candidate_pair_precision": g(r"Test precision: tensor\(([\d.]+)\)"),
        "candidate_pair_recall": g(r"Test recall: tensor\(([\d.]+)\)"),
        "candidate_pair_f1": g(r"Test f1: tensor\(([\d.]+)\)"),
        "runtime_seconds": g(r"ELAPSED_S ([\d.]+)"),
        "peak_rss_kb": g(r"Maximum resident set size \(kbytes\): (\d+)"),
        "peak_gpu_mb": g(r"PEAK_GPU_MB (\d+)"),
    }
    return {k: float(v) for k, v in stats.items() if v is not None}


def main():
    """Score every system key file against the gold key and write results/<out>.{json,csv}."""
    global LOGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(RUN / "datasets/ecb"), help="folder with the key files and dpos/")
    ap.add_argument("--logs", default=str(LOGS))
    ap.add_argument("--out", default="phase1_results", help="output name under results/")
    ap.add_argument("--checkpoint", default=RELEASED_CKPT, help="which D_small weights produced the scores")
    ap.add_argument("--seed", type=int, default=None, help="training seed (none for the released checkpoint)")
    ap.add_argument("--hardware", default="Apple M4 CPU, Docker (linux/aarch64)")
    a = ap.parse_args()
    LOGS = Path(a.logs)
    OUT.mkdir(parents=True, exist_ok=True)
    data = Path(a.data)
    gold_file = data / "evt_gold_test.keyfile"
    gold = clusters_of(gold_file)
    gold_links = links(gold)
    rows = []
    for name, fn in SYSTEMS.items():
        sys_file = data / fn
        if not sys_file.exists():
            print(f"skip {name}: {fn} not found")
            continue
        doc = get_coref_infos(str(gold_file), str(sys_file), False, False, True)
        sc = {k: [r1(v) for v in evaluate_documents(doc, f)] for k, f in
              [("muc", muc), ("b3", b_cubed), ("ceafe", ceafe), ("lea", lea)]}
        conll = float(round((sc["muc"][2] + sc["b3"][2] + sc["ceafe"][2]) / 3, 1))
        sys_links = links(clusters_of(sys_file))
        tp = len(sys_links & gold_links)
        lp = tp / len(sys_links) if sys_links else 0.0
        lr = tp / len(gold_links) if gold_links else 0.0
        lf = 2 * lp * lr / (lp + lr) if lp + lr else 0.0
        st = log_stats(LOG_OF.get(name, ""))
        auc, auc_cand, hashes = pr_auc(data, HEU_OF[name], gold, gold_links) if name in HEU_OF else (None, None, {})
        log_file = LOGS / LOG_OF[name] if name in LOG_OF else None
        paper = PAPER[name]
        rows.append({
            "dataset": "ECB+",
            "dataset_version": f"cltl/ecbPlus@{DATASET_COMMIT[:7]} + lemma_ce_coref preprocessed mention_map",
            "split_protocol": "Cybulska&Vossen2015 topics (train 25 / dev 8 / test 10)",
            "method": name,
            "method_commit": f"ahmeshaf/lemma_ce_coref@{METHOD_COMMIT[:7]}",
            "mention_setting": "gold",
            "topic_setting": "predicted (test, 20 sub-topics shipped with the data)",
            "singletons": "included",
            "seed": a.seed if name in HEU_OF else None,
            "pair_precision": round(lp * 100, 1),
            "pair_recall": round(lr * 100, 1),
            "pair_f1": round(lf * 100, 1),
            "pr_auc": round(auc * 100, 1) if auc is not None else None,
            "pr_auc_candidates": round(auc_cand * 100, 1) if auc_cand is not None else None,
            "muc_r": sc["muc"][0], "muc_p": sc["muc"][1], "muc_f1": sc["muc"][2],
            "b3_r": sc["b3"][0], "b3_p": sc["b3"][1], "b3_f1": sc["b3"][2],
            "ceafe_r": sc["ceafe"][0], "ceafe_p": sc["ceafe"][1], "ceafe_f1": sc["ceafe"][2],
            "lea_f1": sc["lea"][2],
            "conll_f1": conll,
            "paper_conll_f1": paper["conll"],
            "delta_conll_vs_paper": round(conll - paper["conll"], 1),
            "all_metrics_match_paper": (
                tuple(sc["muc"]) == paper["muc"] and tuple(sc["b3"]) == paper["b3"]
                and tuple(sc["ceafe"]) == paper["ceafe"] and tuple(sc["lea"]) == paper["lea"]
                and conll == paper["conll"]),
            "cross_encoder_candidate_pair_p_r_f1": [st.get("candidate_pair_precision"),
                                                    st.get("candidate_pair_recall"),
                                                    st.get("candidate_pair_f1")] if st else None,
            "runtime_seconds": st.get("runtime_seconds"),
            "peak_memory_mb": round(st["peak_rss_kb"] / 1024) if "peak_rss_kb" in st else None,
            "peak_gpu_mb": st.get("peak_gpu_mb"),
            # provenance: what produced this row, and hashes of the raw outputs it was scored from
            "checkpoint": a.checkpoint if name in HEU_OF else None,
            "hardware": a.hardware,
            "config": CONFIG[name],
            "scorer": SCORER,
            "system_keyfile_sha256": sha256(sys_file),
            "log_sha256": sha256(log_file),
            **hashes,
        })
    gold_sha = sha256(gold_file)
    (OUT / f"{a.out}.json").write_text(json.dumps({"gold_keyfile_sha256": gold_sha, "rows": rows}, indent=2) + "\n")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"{a.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})
    for r in rows:
        print(f"{r['method']:16} CoNLL {r['conll_f1']} (paper {r['paper_conll_f1']}) "
              f"MUC {r['muc_f1']} B3 {r['b3_f1']} CEAFe {r['ceafe_f1']} LEA {r['lea_f1']} "
              f"pairF1 {r['pair_f1']} PR-AUC {r['pr_auc']}/{r['pr_auc_candidates']} match={r['all_metrics_match_paper']}")


if __name__ == "__main__":
    main()
