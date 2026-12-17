# Event-coreference benchmark (Issue #8)

Benchmark for deciding whether two event mentions refer to the same real-world event,
with standard cluster evaluation. It is kept separate from the NCB pipeline: its own Docker
image, and no NCB data.

**Status:** Phase 1 (a faithful reproduction of one published dataset–method pair) and Phase 1b
(retraining its cross-encoder) are done. No other datasets or methods are run until Phase 1 has
been reviewed.

**Role in the project:** our own coreference metric code (`scripts/coref_metrics.py`, used for the
NCB baselines) is tested against the reference scorer on these ECB+ outputs. Back to the
[method flow in the repository README](../../README.md#method-flow); all results:
[RESULTS.md §11](../../RESULTS.md#11-ecb-reproduction-issue-8).

## Contents

- [Layout](#layout)
- [Phase 1: ECB+ with lemma heuristic + cross-encoder](#phase-1-ecb-with-lemma-heuristic--cross-encoder)
  - [Changes from the published code](#changes-from-the-published-code)
  - [Findings from validation](#findings-from-validation)
  - [Result](#result)
  - [Phase 1b: retraining D_small](#phase-1b-retraining-d_small)

## Layout

| Path | What | In git |
|---|---|---|
| `docker/` | `Dockerfile` and `requirements.txt` for the `coref-bench` image (CPU) | yes |
| `docker-compose.yml` | the `coref-bench` service; mounts the repository at `/bench` | yes |
| `manifest.json` | datasets, methods and weights: source URLs, commits, licences, SHA-256 | yes |
| `phase1/run_phase1.sh` | the full Phase 1 run (fetch, prepare, run, validate, collect) | yes |
| `phase1/lemma_ce_coref_cpu.patch` | the only change made to the method code (see below) | yes |
| `phase1/validate_split.py` | split, overlap and raw-release checks | yes |
| `phase1/collect_results.py` | scoring with the paper's scorer (plus pair P/R/F1, PR-AUC, provenance), results in the Issue #8 schema | yes |
| `phase1/lemma_ce_coref_train.patch`, `colab_retrain_dsmall.ipynb`, `local_retrain_dsmall_win.ps1`, `score_phase1b.sh` | D_small retraining (Phase 1b) and its scoring | yes |
| `phase1/results/` | `phase1_results.{json,csv}`, `split_validation.json` (ids and counts only, no text) | yes |
| `data/benchmarks/src/` | cloned third-party repositories (ECB+, lemma_ce_coref) | **no** |
| `data/benchmarks/models/` | released model weights | **no** |
| `data/benchmarks/runs/phase1/` | working copy of the method, key files, scores and logs | **no** |

`data/` is git-ignored. Third-party text, data and weights are never committed.

## Phase 1: ECB+ with lemma heuristic + cross-encoder

- **Dataset:** ECB+ (Cybulska & Vossen 2014), `cltl/ecbPlus@3aa071e`, CC BY 3.0.
- **Method:** *2\*n is better than n²* (Ahmed et al., Findings of ACL 2023), `ahmeshaf/lemma_ce_coref@55cc618`.
- **Setting (the paper's own):**
  - gold mentions;
  - gold topics for train and dev, and the 20 predicted test sub-topics shipped with the data;
  - singletons included;
  - heuristic threshold 0.05;
  - cross-encoder decision threshold 0.5;
  - CoVal scorer as bundled in the method repository;
  - CoNLL F1 = mean of MUC, B³ and CEAF-e.
- **Rows reproduced (paper Table 5):**
  - LH and LH_Ora, which are fully recomputed;
  - LH + D_small and LH_Ora + D_small, which use the authors' released `ecb_small` checkpoint. Inference is rerun; the model is not retrained.

```bash
# from the repository root; about 5.5 h on an Apple M4 CPU, almost all of it cross-encoder inference
bash benchmarks/event_coreference/phase1/run_phase1.sh
# or individual steps:
STEPS="prepare heuristic baselines validate collect" bash benchmarks/event_coreference/phase1/run_phase1.sh
```

### Changes from the published code

`phase1/lemma_ce_coref_cpu.patch` changes 3 lines of `prediction.py`:

1. The device is `cuda:0` only when CUDA is available, otherwise CPU, and `torch.load` gets `map_location='cpu'`. Docker on macOS has no GPU.
2. `save_dpos_scores` passed `long=True` to `predict_trained_model` whatever the caller asked for. With the RoBERTa D_small model this crashes (`RobertaModel.forward() got an unexpected keyword argument 'global_attention_mask'`), so the published code cannot produce the D_small rows as written. The patch passes the caller's `long` argument through, which is what the notebook asks for (`long=False`).

Nothing else changed: the split, candidate generation, thresholds, scorer, singleton treatment and topic setting are all as published.

### Findings from validation

- The LH pair files shipped in `datasets/ecb/lh/` are from an older run (test 3,506 TP / 2,055 FP). Rerunning the heuristic at the pinned commit gives the counts in the paper and notebook (3,517 / 2,058). The run script deletes all shipped outputs and regenerates them.
- Topics 15 and 17 of the standard training split do not exist in the ECB+ release, so train has 25 topics.
- Train, dev and test share no topics, documents or mentions. A few gold cluster ids reuse the same small integers in different topics. That is harmless for dev and test, where no gold cluster spans topics. In train, 4 gold clusters span two topics each; train is used only to build training pairs, which we do not rerun.

- The cross-encoder key files the repository ships (`evt_gold_dpos_0.5_*`) are from other runs: they score 82.7 and 87.4 (the paper's LH_Ora + D_long). We score only the outputs this run produces.

### Result

All 4 rows match the paper's Table 5 exactly: CoNLL F1, plus every MUC, B³, CEAF-e and LEA recall/precision/F1:

| Method | CoNLL F1 |
|---|---|
| LH | 76.4 |
| LH_Ora | 81.9 |
| LH + D_small | 80.3 |
| LH_Ora + D_small | 85.9 |

Full numbers are in `phase1/results/phase1_results.{json,csv}`. Detailed progress is posted in Issue #8.

Each result row also records its provenance: the checkpoint, hardware, the exact call, the scorer,
and SHA-256 hashes of the system key file, the log, the pair file and the score values it was scored from.
Score values are hashed rather than the pickle files, because torch pickles embed storage ids and so
differ byte-wise even when the scores are identical.

**Determinism check.** A second clean run from scratch (`RUN_NAME=phase1_rerun`, results in
`phase1/results/phase1_rerun_results.*`) gave bit-identical cross-encoder scores, identical key files and
identical metrics for all 4 rows. Only the wall time differs: 5,426 s and 7,340 s, against 6,843 s and
12,126 s in the first run, on the same machine.

**PR-AUC** (cross-encoder rows only; the heuristics make hard decisions) is the average precision of
the cross-encoder's pair score, the mean of both directions that the method thresholds at 0.5:

| Method | PR-AUC, all gold links | PR-AUC, candidate pairs only |
|---|---|---|
| LH + D_small | 44.0 | 86.3 |
| LH_Ora + D_small | 67.7 | 86.6 |

"All gold links" uses the same pair universe as pair P/R/F1: gold pairs the heuristic never proposes
count as missed, which caps recall. The paper does not report PR-AUC.

### Phase 1b: retraining D_small

The released checkpoint is evaluated above. To reproduce training as well, D_small is retrained from
`roberta-base` with the authors' settings (10 iterations, batch 20, lr 1e-6 / 1e-4, seed 42) on a GPU:

- `phase1/colab_retrain_dsmall.ipynb`: Google Colab (T4);
- `phase1/local_retrain_dsmall_win.ps1`: native Windows with an NVIDIA GPU.

Both apply `phase1/lemma_ce_coref_train.patch` to `training.py`. It adds two options, both off by default:

- gradient accumulation (`ACCUM_STEPS`): each batch of 20 is split into equal chunks. Each update is
  the same as the full-batch update, but dropout masks are drawn per chunk. This fits 8–16 GB GPUs.
- resume (`RESUME_DIR`): model, optimizer and RNG states are saved after every iteration. A resumed
  run was verified bit-identical to an uninterrupted one.

Score a finished run with
`bash benchmarks/event_coreference/phase1/score_phase1b.sh phase1b_results.zip "<hardware>"`.

**Result (2026-11-30).** Retrained once (seed 42) on an NVIDIA RTX 4060 Laptop GPU (8 GB), native
Windows, torch 2.1.2+cu121, with gradient accumulation. Scored in the `coref-bench` container with
the same scorer; full rows with provenance in `phase1/results/phase1b_results.{json,csv}`.

| Method | Paper CoNLL F1 | Retrained CoNLL F1 | Δ | MUC | B³ | CEAF-e | LEA | Pair F1 | PR-AUC all / candidates |
|---|---|---|---|---|---|---|---|---|---|
| LH + D_small | 80.3 | 80.6 | +0.3 | 82.0 | 81.2 | 78.6 | 70.2 | 56.8 | 43.7 / 85.7 |
| LH_Ora + D_small | 85.9 | 86.8 | +0.9 | 90.5 | 85.3 | 84.6 | 78.6 | 68.8 | 67.2 / 85.9 |

Both are within one point of the paper. This is one seed, so it shows that training reproduces,
not how much results vary between seeds. Inference with the retrained model took 6–9 minutes per
setting on the GPU.

The bundle step of `local_retrain_dsmall_win.ps1` requires the 3 cross-encoder key files and 6
score files, and adds the two heuristic key files only if present.
