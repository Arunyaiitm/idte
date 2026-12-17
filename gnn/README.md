# GraphSAGE edge classifier for event coreference (Issue #10)

A controlled GNN baseline for the IDTE resource paper, not a new method. It predicts whether two
event mentions describe the same real-world event, and it is compared like for like with the
rule and logistic-regression baselines of step 11.

Back to the [method flow](../README.md#method-flow). All numbers in one place:
[RESULTS.md §10](../RESULTS.md#10-graphsage-edge-classifier-issue-10). Splits and baselines:
[rdf/README.md](../rdf/README.md#baselines-validationbaselines-working-a-v01).

> **Results are PROVISIONAL.** Gold labels are the current labels (Claude + manual, not
> independent). The run is repeated without code changes once the adjudicated independent labels
> exist (`--labels PATH`).

## Contents

1. [Result in brief](#1-result-in-brief)
2. [Files](#2-files)
3. [Commands](#3-commands)
4. [Task](#4-task)
5. [Graph](#5-graph)
6. [Node and pair features](#6-node-and-pair-features)
7. [Model and training](#7-model-and-training)
8. [Leakage safeguards](#8-leakage-safeguards)
9. [Results](#9-results)
10. [Cost](#10-cost)
11. [Reproducibility and provenance](#11-reproducibility-and-provenance)
12. [Limitations](#12-limitations)
13. [Recommendation for the paper](#13-recommendation-for-the-paper)
14. [With pre-training on public data](#14-with-pre-training-on-public-data)
15. [A pre-trained text model, pre-trained on ECB+](#15-a-pre-trained-text-model-pre-trained-on-ecb)
16. [With sentence embeddings as node features](#16-with-sentence-embeddings-as-node-features)
17. [Transfer, overfitting and the ECB+ test set](#17-transfer-overfitting-and-the-ecb-test-set)

## 1. Result in brief

- **GraphSAGE does not beat logistic regression.**
  - Test pair F1 is 69.8 ± 6.8, against 77.4 for logistic regression. GraphSAGE is higher in
    only 1 of 5 seeds.
  - Dev pair F1 is 81.4 ± 4.0, against 87.5; GraphSAGE is higher in 0 of 5 seeds.
  - Test CoNLL F1 is 88.8 ± 1.9, against 90.3.
- **Message passing adds nothing measurable.** The same model with every edge removed gets test
  pair F1 69.3 ± 2.2 and dev pair F1 83.1 ± 1.2.
- **Hindi–English links are still missed.** GraphSAGE finds none of the 4 Hindi–English test
  links, in every seed.
- **The data is small.**
  - Training has only 404 labelled pairs, 113 of them SAME_EVENT.
  - Dev PR-AUC peaks at epoch 6–9, so the model overfits quickly.
  - Test has 17 SAME_EVENT pairs, so every interval is wide.
- **Every check passes.** All leakage checks pass, and two full runs gave byte-identical
  predictions.
- **Pre-training does not change this** ([§14](#14-with-pre-training-on-public-data)). Pre-trained
  on GVC or ECB+ and then fine-tuned, test pair F1 is 70.2 ± 7.5 and 70.1 ± 2.8, against 69.8
  ± 6.8 without pre-training.

## 2. Files

| File | Role |
|---|---|
| [`config/gnn_edge_classifier.yaml`](../config/gnn_edge_classifier.yaml) | Graph rules, feature sizes, model, training, seeds, bootstrap |
| [`scripts/run_gnn_edge_classifier.py`](../scripts/run_gnn_edge_classifier.py) | Features, graph, leakage checks, training, evaluation, report |
| [`scripts/run_gnn_edge_classifier.sh`](../scripts/run_gnn_edge_classifier.sh) | One command for the whole five-seed experiment (fixed thread count and hash seed) |
| [`tests/test_gnn_edge_classifier.py`](../tests/test_gnn_edge_classifier.py) | 13 tests (toy cases and real data) |
| [`validation/gnn-working-a-v0.1/`](../validation/gnn-working-a-v0.1/) | Committed results: ids, scores and metrics only, no text |

The output bundle:

| File | Contents |
|---|---|
| `gnn_report.md` | Readable report: graph, leakage checks, dev and test tables, per-seed results, cost |
| `gnn_results.json` | Everything: config, feature names, graph statistics, leakage checks, every run (with training history), aggregates, baselines, comparison |
| `gnn_results.csv` | One row per model, seed (or mean / sd) and split |
| `predictions.csv` | `pair_id, split, model, seed, score, threshold, predicted` for every dev and test candidate pair, GNN and baselines |
| `run_manifest.json` | Commit, command, seeds, SHA-256 of config, code, inputs, graph and checkpoints, environment |
| `SHA256SUMS` | Checksums of the five files above |

Checkpoints (`<model>_seed<seed>.pt`, about 150 KB each) are written to
`data/processed/ncb_bulletins/gnn/working-a/` and are not committed. Their SHA-256 values are in
`run_manifest.json`.

## 3. Commands

Inside the container (`docker exec -it drug-trafficking-dev bash`):

```bash
cd /app
bash scripts/run_gnn_edge_classifier.sh                         # current labels, PROVISIONAL
python -m unittest tests.test_gnn_edge_classifier               # 13 tests
bash scripts/run_gnn_edge_classifier.sh --labels PATH           # independent labels, when available
```

From the host: `docker compose exec drug-trafficking-dev bash scripts/run_gnn_edge_classifier.sh`.

- **Inputs.**
  - The script needs the local release outputs under `data/`: the accepted mentions of
    `working-a-full` and `liquor-20`, and `coreference/working-a/`.
  - It also reads the committed split in `validation/splits-working-a-v0.1/`.
- **Independent labels.** `--labels PATH` reads `final_independent_labels.csv` from
  `scripts/score_annotation.py` and writes to `validation/gnn-working-a-v0.1-independent/`.
- **Baselines.** Run `scripts/run_baselines.py --labels PATH` first, so the recomputed
  baselines can be checked against its output.

## 4. Task

For every candidate pair `(mention_a, mention_b)` of the coreference step, the model predicts
SAME_EVENT or DIFFERENT_EVENT.

- **Linking into events.** Predicted SAME_EVENT links become events by transitive closure.
- **Blocked pairs.** Pairs dropped by blocking count as predicted different, as for every
  baseline.
- **UNCERTAIN pairs** are left out of the loss and of the pair scores.
- **Scoring code.** All scoring uses the functions of
  [`scripts/run_baselines.py`](../scripts/run_baselines.py) and
  [`scripts/coref_metrics.py`](../scripts/coref_metrics.py), on the same split.

## 5. Graph

There is one node per event mention: 2,868 nodes. Undirected message-passing edges come only from
the extracted fields, by two rules:

| Rule | Definition |
|---|---|
| R1 same article | both mentions come from the same article (any event type) |
| R2 same place | different articles, same event family, bulletin dates ≤ 3 days apart, no substance or quantity conflict, at least one shared location word |

Two kinds of pair are then removed:

- **Edges across splits:** 46, all R2.
- **Every target pair**, in all splits, for training and evaluation alike. Target pairs are the
  581 candidate pairs, the annotated blocked pairs and any other labelled pair: 745 in all. This
  removes 147 R1 and 64 R2 edges. A target pair's own evidence reaches the decoder only through
  its pair features, never through the graph.

| Split | Nodes | R1 | R2 | Edges | Isolated nodes | Mean degree |
|---|---|---|---|---|---|---|
| train | 2,007 | 2,629 | 68 | 2,697 | 77 | 2.69 |
| dev | 431 | 757 | 23 | 780 | 17 | 3.62 |
| test | 430 | 523 | 7 | 530 | 15 | 2.47 |

The graph is almost entirely same-article edges: only 98 R2 edges in total. Two other rules were
tested and dropped:

- **Same substance and quantity across articles.** All 436 such pairs are candidate pairs, so
  masking would remove every one of them.
- **Same substance only.** This gives 5,530 pairs, and 1,862 of them cross splits. It links
  seizures all over India; blocking already rejects that signal as too weak.

## 6. Node and pair features

There are 82 node features. They are text-free and computed deterministically. Only the fields
in `VIEW_FIELDS` reach the feature and graph code.

| Block | Size | Encoding |
|---|---|---|
| event type | 6 | one-hot: 5 schema types + other |
| language | 2 | one-hot hi / en |
| bulletin date | 3 | day index scaled to [0, 1]; weekday sin, cos |
| quantity | 6 | log1p(amount in g, l or items) / 15; kind one-hot (mass, volume, count); missing; several amounts |
| substance | 15 | multi-hot over the 13 substance keys of `config/coreference.yaml`; unrecognised; missing |
| location | 33 | content words (coreference stopwords removed), SHA-1 hashed into 32 binary buckets; missing |
| agency | 17 | the same with 16 buckets; missing |

The model never sees evidence sentences, article text, the trigger, pair labels, cluster ids or
event ids.

The **pair features** are the 13 used by logistic regression: substance match/missing, quantity
match/missing, location overlap/missing, agency overlap/missing, text similarity, days apart, same
article, same URL, cross-lingual. They are standardised on the labelled train pairs, as in
logistic regression.

## 7. Model and training

Pure PyTorch (the `torch==2.4.0` CPU build already in the image); no new dependency.

```text
h¹ = ReLU(W₁ x_v + U₁ mean_{u∈N(v)} x_u),  dropout 0.3
h² =      W₂ h¹_v + U₂ mean_{u∈N(v)} h¹_u                (hidden 64; a node without edges gets 0 from N(v))
P(SAME_EVENT) = σ(MLP([h_a, h_b, |h_a − h_b|, h_a ⊙ h_b, z_ab]))   MLP: 269 → 64 → ReLU → dropout 0.3 → 1
```

| Setting | Value |
|---|---|
| Loss | BCE, `pos_weight` = negatives / positives in train (291 / 113 = 2.58) |
| Optimiser | Adam, learning rate 1e-3, weight decay 1e-4, full batch |
| Epochs | at most 300; early stopping on dev PR-AUC, patience 30; the best dev epoch is restored |
| Threshold | the one with the best dev pair F1 (ties: the higher threshold) |
| Seeds | 13, 42, 73, 101, 2026 |
| Determinism | fixed seeds, `torch.use_deterministic_algorithms(True)`, one CPU thread, `PYTHONHASHSEED=0` |
| Ablation | `graphsage_no_edges`: the same model and training with every edge removed |

- **Training pairs:** the 404 labelled train candidate pairs (113 SAME_EVENT, 291
  DIFFERENT_EVENT; the 3 UNCERTAIN candidate pairs are excluded).
- **No search.** There is no hyperparameter search, and nothing is chosen using test results.

**Comparisons.** These are recomputed in the same run with the code of `run_baselines.py`:

- `rule_default`;
- `rule_tuned` (threshold tuned on train);
- `logreg` (threshold 0.5).

The run stops if their pair F1 or CoNLL F1 differ from the committed
[`baseline_results.json`](../validation/baselines-working-a-v0.1/baseline_results.json). They do
not differ.

`logreg_dev_threshold` is an extra control: the same logistic regression with its threshold tuned
on dev, as the GNN's is.

## 8. Leakage safeguards

The run stops (`LeakageError`) before training if any of these is non-zero:

| Check | Result |
|---|---|
| split covers exactly the 2,868 mentions | pass |
| edges crossing splits | 0 |
| edges that are target pairs | 0 |
| labelled pairs not masked from the graph | 0 |
| labelled pairs crossing splits | 0 |
| graph or feature code takes labels | no |
| UNCERTAIN pairs in supervised items | 0 |
| supervised pairs outside their split | 0 |
| test scored more than once, or before the model and threshold are frozen (`TestGuard`) | never |

**Other safeguards:**
- **One graph.** Train, dev and test form disconnected parts of one graph, so a train node never
  aggregates from a dev or test node.
- **What `train_seed` receives.** It gets labels for train and dev only. Dev is used only for
  early stopping and the threshold.
- **Labels never shape the graph.** A test shuffles every label value in an independent-format
  label file and checks that the graph hash and node features do not change.

## 9. Results

Mean ± standard deviation over the 5 seeds; baselines are deterministic.

- **Pair scores** cover the labelled pairs without UNCERTAIN, including blocked ones: test 90 (17
  SAME_EVENT), dev 85 (17).
- **PR-AUC** covers the labelled candidate pairs.
- **Coreference metrics** include singletons.
- **Hindi–English** counts the cross-lingual SAME_EVENT pairs found.

Full intervals: [`gnn_report.md`](../validation/gnn-working-a-v0.1/gnn_report.md).

**Test** (430 mentions):

| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English |
|---|---|---|---|---|---|---|---|---|
| GraphSAGE | 92.4 ± 4.4 | 56.5 ± 8.9 | **69.8 ± 6.8** | 78.0 ± 5.6 | 68.9 ± 5.3 | 96.3 ± 0.4 | 88.8 ± 1.9 | 0 of 4 |
| GraphSAGE, no edges | 80.4 ± 4.1 | 61.2 ± 5.3 | 69.3 ± 2.2 | 77.6 ± 4.9 | 68.5 ± 1.0 | 95.9 ± 0.3 | 88.5 ± 0.4 | 0 of 4 |
| rule_default | 78.6 | 64.7 | 71.0 [47.1, 89.7] | 79.4 | 66.7 | 95.6 | 87.9 | 0 of 4 |
| rule_tuned | 100.0 | 64.7 | 78.6 [58.8, 94.1] | 79.4 | 74.1 | 96.7 | 90.6 | 0 of 4 |
| logreg | 85.7 | 70.6 | **77.4** [56.0, 93.8] | 88.1 | 73.3 | 96.5 | 90.3 | 0 of 4 |
| logreg_dev_threshold | 86.7 | 76.5 | 81.2 [62.1, 96.0] | 88.1 | 77.4 | 97.0 | 91.8 | 1 of 4 |

**Dev** (431 mentions):

| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English |
|---|---|---|---|---|---|---|---|---|
| GraphSAGE | 87.8 ± 9.7 | 76.5 ± 4.2 | **81.4 ± 4.0** | 84.4 ± 4.0 | 80.6 ± 3.8 | 97.4 ± 0.5 | 92.9 ± 1.4 | 1 of 2 |
| GraphSAGE, no edges | 89.6 ± 4.8 | 77.7 ± 2.6 | 83.1 ± 1.2 | 84.5 ± 2.9 | 82.4 ± 1.4 | 97.6 ± 0.2 | 93.6 ± 0.5 | 1 of 2 |
| rule_default | 81.2 | 76.5 | 78.8 | 91.2 | 80.0 | 97.3 | 92.7 | 1 of 2 |
| rule_tuned | 86.7 | 76.5 | 81.2 | 91.2 | 82.8 | 97.8 | 93.7 | 1 of 2 |
| logreg | 93.3 | 82.4 | **87.5** | 94.8 | 83.9 | 97.8 | 94.1 | 2 of 2 |
| logreg_dev_threshold | 88.2 | 88.2 | 88.2 | 94.8 | 84.8 | 97.8 | 94.4 | 2 of 2 |

**Per seed** (test pair F1 / CoNLL F1; best epoch; threshold):

| Seed | GraphSAGE | No edges |
|---|---|---|
| 13 | 61.5 / 86.2; 7; 0.513 | 69.0 / 88.8; 11; 0.498 |
| 42 | 71.4 / 89.7; 6; 0.489 | 66.7 / 87.9; 7; 0.488 |
| 73 | 69.2 / 88.9; 6; 0.451 | 69.0 / 88.7; 12; 0.423 |
| 101 | 80.0 / 91.2; 7; 0.490 | 72.7 / 88.5; 7; 0.493 |
| 2026 | 66.7 / 88.0; 9; 0.520 | 69.0 / 88.8; 16; 0.466 |

**Consistency across seeds:**

| Comparison | Dev | Test |
|---|---|---|
| GraphSAGE pair F1 above logistic regression | 0 of 5 seeds | 1 of 5 |
| GraphSAGE CoNLL F1 above logistic regression | 1 of 5 | 1 of 5 |
| GraphSAGE pair F1 above the no-edge ablation | 1 of 5 | 3 of 5 |

**What this shows:**

- **Recall is the weakness.** GraphSAGE is precise (test P 92) but misses links (R 57). With 113
  positive training pairs, its dev-tuned threshold is not stable across seeds (test recall sd
  8.9).
- **The graph is not the reason.** Removing every edge leaves the result unchanged within one
  standard deviation, and on dev it is slightly better. Most edges join mentions of the same
  article: a seizure with its arrest, or several raids in one round-up. That says little about
  which cross-article pair is the same event.
- **Logistic regression ranks pairs better.** Its PR-AUC is 88.1 against 78.0 on test, and 94.8
  against 84.4 on dev. So the gap is not only a threshold effect.
- **Hindi–English links stay unsolved.** No model finds a Hindi–English test link except
  `logreg_dev_threshold`, which finds 1 of 4. The text-free features cannot match a Hindi place
  name with an English one.
- **The intervals overlap.** With 17 test positives, the 95% intervals of every learned model
  overlap. No ranking among them is statistically safe.

## 10. Cost

| | |
|---|---|
| Trainable parameters | 36,161 (logistic regression: 14) |
| Training time per seed | 0.9–1.9 s (GraphSAGE), 0.6–0.7 s (no edges), CPU, one thread |
| Whole run | 122 s for 10 models plus 4 baselines and every bootstrap (1,000 resamples per model and split) |
| Peak memory | 529 MB for the process (includes data loading and the bootstrap) |
| Hardware | Apple M4, Docker linux/aarch64, CPU only; Python 3.11.18, torch 2.4.0, numpy 1.26.4, scikit-learn 1.9.1 |

## 11. Reproducibility and provenance

- **One command.** `bash scripts/run_gnn_edge_classifier.sh` reproduces all runs.
- **Deterministic.** Two consecutive full runs gave byte-identical `predictions.csv` (SHA-256
  `6e473daf…`) and identical metrics.
- **Traceable.** `run_manifest.json` records:
  - the commit (`b3041d5`, no uncommitted changes);
  - the exact command and the seeds;
  - SHA-256 of the config, the code, every input (split files, annotation bundles, local
    candidate pairs, accepted mentions, label files) and the graph;
  - SHA-256 of every checkpoint.
- **Same procedure as the baselines.** Bootstrap intervals resample split components, as in
  `run_baselines.py`. Each model starts from a fresh generator with the same seed, so all models
  are compared on the same resamples.

## 12. Limitations

- **Provisional labels.** Gold is the current labels: Claude + manual, not independent, and the
  reviewer saw the rule suggestion. The rule and logistic regression use the same features the
  reviewer saw, which may favour them.
- **Small data.**
  - Training has 404 pairs (113 positive), and test has 17 positives.
  - The test intervals are about ±20 points wide.
  - The early-stopping epoch (6–9) shows the model fits the training pairs within a few steps.
- **Sparse graph.** Cross-article structure is sparse after masking (98 R2 edges). With more
  data, place normalisation (district ids) or Working B, the graph could carry more signal.
- **No text features.** Node features are deliberately text-free, so cross-lingual matching
  depends on the substance keys and on hashed place words, which differ between scripts.
- **Fixed configuration.** The configuration is the one the issue specified (hidden 64, two
  layers, dropout 0.3), with no tuning. Another configuration might do better, but searching
  for it was out of scope by design.
- **Approximate memory.** Peak memory is the process maximum (`ru_maxrss`), not the model alone.

## 13. Recommendation for the paper

The experiment meets the issue's inclusion gate:

- one command reproduces it;
- it is leakage-checked;
- it is reported over five seeds;
- it is compared like for like.

GraphSAGE does not outperform logistic regression. Following the issue, the paper can report it
in one table row or one sentence:

> A GraphSAGE edge classifier (36k parameters, five seeds) reached test pair F1 69.8 ± 6.8 versus
> 77.4 for logistic regression, and removing all graph edges did not change the result; the
> current resource does not yet justify a more complex model.

It must be labelled provisional until the independent labels are in, and must not be described
as a new method.

## 14. With pre-training on public data

The professor asked for the same GNN *with* pre-training: train it first on a suitable public
dataset, then fine-tune it on IDTE. Results: [`validation/gnn-pretrain-working-a-v0.1/pretrain_report.md`](../validation/gnn-pretrain-working-a-v0.1/pretrain_report.md).

**Files and commands**

| File | Role |
|---|---|
| [`config/gnn_pretraining.yaml`](../config/gnn_pretraining.yaml) | Public datasets, feature mapping, pre-training settings |
| [`scripts/run_gnn_pretraining.py`](../scripts/run_gnn_pretraining.py), [`.sh`](../scripts/run_gnn_pretraining.sh) | Loading, mapping, pre-training, fine-tuning, evaluation |
| [`tests/test_gnn_pretraining.py`](../tests/test_gnn_pretraining.py) | 7 tests: safe loading, mapping, public graph, starting from pre-trained weights, GVC without leakage |

```bash
cd /app
bash scripts/run_gnn_pretraining.sh                  # 5 seeds x 2 datasets, ~8 min on CPU
python -m unittest tests.test_gnn_pretraining
```

**Datasets.** Both are already on disk from Issue #8: no new download.
- **Gun Violence Corpus (GVC).** CC BY 4.0. Crime news, the closest domain to ours.
- **ECB+.** CC BY 3.0. General news, annotated with locations and organisations.
- **Source files.** Both are the versions preprocessed by `lemma_ce_coref` (commit `55cc618`).
  Their pickles are read with a restricted unpickler that refuses anything except plain data and
  numpy arrays.
- **Candidate pairs.** We use the pairs kept by that repository's lemma heuristic, the public
  counterpart of our blocking. A pair's label is whether both mentions share a gold cluster.
- **Public test split.** Never used.

| Dataset | Mentions (train / dev) | Topics (train / dev) | Train candidate pairs (same event) | Dev pairs (same event) | Graph edges kept |
|---|---|---|---|---|---|
| GVC | 5,313 / 977 | 170 / 37 | 60,092 (19,596) | 9,613 (2,766) | 33,861 (same document) |
| ECB+ | 3,808 / 1,245 | 25 / 8 | 27,347 (12,725) | 8,426 (3,506) | 124,483 (29,665 same document, 94,818 same place) |

**Same model, same inputs.** A public mention is mapped onto the same 82 node features and 13
pair features as an IDTE mention, so the same weights apply to both:

| IDTE input | Public mention |
|---|---|
| event type, language | "other", English |
| bulletin date, days apart | unknown: date features 0, days apart 0 |
| substance, quantity | parsed from the sentence with the IDTE code (when it names a known substance or amount) |
| location, agency | ECB+: `loc_*` and `human_part_org` entities in the same sentence; GVC: missing |
| same article / same URL | same document |
| text similarity | trigram overlap of the two sentences |
| graph | R1 same document; R2 (ECB+) other documents of the same topic sharing a location word |

Candidate pairs and cross-split edges are removed from the public graphs too. The leakage checks
pass: no topic in two splits, and no candidate pair or edge across splits.

**Protocol.**
1. **Pre-train** the same model on the public train pairs: class-weighted BCE, Adam (lr 1e-3,
   weight decay 1e-4), at most 300 epochs, early stopping on the public dev PR-AUC (patience 30).
2. **Fine-tune** on IDTE starting from those weights, with exactly the protocol of §7: IDTE dev
   for early stopping and the threshold, test scored once.
3. **Zero-shot.** As a diagnostic, also use the pre-trained model without fine-tuning; only its
   threshold is tuned on IDTE dev.

Pre-training uses the same seed as the IDTE run it starts (13, 42, 73, 101, 2026). The run
without pre-training is recomputed in the same job and equals the committed results exactly.

**Results** (PROVISIONAL IDTE labels; mean ± sd over 5 seeds):

| IDTE test (17 SAME_EVENT) | Pair P | Pair R | Pair F1 | PR-AUC | CoNLL F1 |
|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 92.4 ± 4.4 | 56.5 ± 8.9 | **69.8 ± 6.8** | 78.0 ± 5.6 | 88.8 ± 1.9 |
| pre-trained on GVC, then fine-tuned | 79.1 ± 17.0 | 65.9 ± 9.7 | **70.2 ± 7.5** | 76.2 ± 4.7 | 88.2 ± 2.7 |
| pre-trained on ECB+, then fine-tuned | 92.8 ± 7.2 | 56.4 ± 3.2 | **70.1 ± 2.8** | 77.6 ± 5.0 | 89.2 ± 1.0 |
| pre-trained on GVC only (zero-shot) | 55.1 ± 12.7 | 60.0 ± 14.6 | 56.4 ± 10.1 | 65.6 ± 12.6 | 83.3 ± 3.1 |
| pre-trained on ECB+ only (zero-shot) | 43.7 ± 17.0 | 58.8 ± 17.2 | 48.1 ± 11.4 | 58.2 ± 15.2 | 81.6 ± 4.2 |
| logreg | 85.7 | 70.6 | 77.4 [56.0, 93.8] | 88.1 | 90.3 |

| IDTE dev (17 SAME_EVENT) | Pair F1 | PR-AUC | CoNLL F1 |
|---|---|---|---|
| GraphSAGE, no pre-training | 81.4 ± 4.0 | 84.4 ± 4.0 | 92.9 ± 1.4 |
| pre-trained on GVC, then fine-tuned | 81.6 ± 5.9 | 85.4 ± 3.0 | 93.2 ± 1.5 |
| pre-trained on ECB+, then fine-tuned | 83.6 ± 2.9 | 85.9 ± 4.3 | 93.6 ± 1.1 |
| logreg | 87.5 | 94.8 | 94.1 |

Per seed, test pair F1:

| Seed | No pre-training | GVC + fine-tune | ECB+ + fine-tune |
|---|---|---|---|
| 13 | 61.5 | 75.0 | 71.4 |
| 42 | 71.4 | 60.5 | 69.0 |
| 73 | 69.2 | 69.0 | 69.2 |
| 101 | 80.0 | 80.0 | 74.1 |
| 2026 | 66.7 | 66.7 | 66.7 |

Seed counts against no pre-training:

| Pre-trained on | Pair F1 higher on test | Pair F1 higher on dev | PR-AUC higher on dev |
|---|---|---|---|
| GVC | 1 of 5 (2 equal) | 2 of 5 (1 equal) | 3 of 5 |
| ECB+ | 1 of 5 (2 equal) | 3 of 5 (2 equal) | 5 of 5 |

No pre-trained model beats logistic regression on test pair F1, except GVC seed 101 (80.0
against 77.4), which equals the run without pre-training.

**What this shows**

- **Pre-training does not improve the test result.** The means differ by less than half a point,
  far inside one standard deviation. It does not help the Hindi–English links either: 0 of 4
  found in every run.
- **ECB+ helps slightly on dev, not on test.**
  - On dev, pair F1 is 83.6 against 81.4, and PR-AUC is higher in all 5 seeds.
  - On test it only steadies the result: sd 2.8 against 6.8.
  - With 17 positives in each split, these differences are within noise.
- **Little transfers through our input format.**
  - GVC has no locations, dates or quantities in this format; 150 of its 7,298 mentions name a
    substance. Pre-trained on it, the model's PR-AUC on GVC dev is 0.34, where chance is 0.29.
  - ECB+ keeps locations and organisations and gets 0.57–0.61, where chance is 0.42.
  - Without fine-tuning, both pre-trained models are far below the IDTE-trained one (test pair F1
    56 and 48).
- **Fine-tuning recovers but does not surpass.** Fine-tuning stops at epoch 2–8 on IDTE dev
  (6–9 without pre-training). Whatever pre-training learned is quickly overwritten or not useful.

**Limitations of this comparison**
- Pre-training had to keep our drug-specific, text-free inputs so that the model stays the same.
  A text-based model, such as a multilingual cross-encoder pre-trained on ECB+/GVC, could transfer
  far more. It would be a different model, not "the same set-up with pre-training".
- The IDTE labels are provisional, and dev and test have 17 positives each.
- There is one pre-training configuration per dataset (the IDTE settings), with no tuning.

**For the paper:** one sentence alongside §13 is enough, for example:

> Pre-training the same GraphSAGE on GVC or ECB+ before fine-tuning did not change test pair F1
> (70.2 ± 7.5 and 70.1 ± 2.8 vs 69.8 ± 6.8).


## 15. A pre-trained text model, pre-trained on ECB+

The professor's follow-up on Issue #10: since IDTE is too small, start from a pre-trained model,
pre-train it on ECB+ and fine-tune it on IDTE. Unlike §14, this model reads the text.

- **Model** ([config/text_pretraining.yaml](../config/text_pretraining.yaml)):
  - encoder: `paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, revision `e8f8c21`; Hindi and English);
  - input: "trigger | sentence" of both mentions, as one pair (max 128 tokens);
  - the mean-pooled output joins the 13 logistic-regression pair features; an MLP (64) gives the score;
  - word embeddings are frozen; the 118M-parameter encoder is otherwise fine-tuned.
- **ECB+ pre-training:** the 27,347 lemma-heuristic train pairs (12,725 same event), one epoch,
  once (seed 13); every IDTE seed starts from that checkpoint. ECB+ test is never used.
- **IDTE fine-tuning:** the same for the model with and without pre-training. Class-weighted
  BCE, at most 20 epochs, early stopping on IDTE dev PR-AUC (patience 5), threshold tuned on dev,
  test scored once. Seeds, split, metrics and bootstrap as above.
- **Code:** [scripts/run_text_pretraining.py](../scripts/run_text_pretraining.py),
  `bash scripts/run_text_pretraining.sh` (~5 h on CPU); 6 tests in
  [tests/test_text_pretraining.py](../tests/test_text_pretraining.py).
  Results: [validation/text-pretrain-working-a-v0.1/](../validation/text-pretrain-working-a-v0.1/text_report.md).

| IDTE test (17 SAME_EVENT; mean ± sd, 5 seeds) | Pair F1 | PR-AUC | CoNLL F1 |
|---|---|---|---|
| Text model, fine-tuned on IDTE only | 61.0 ± 5.9 | 74.2 ± 8.5 | 85.4 ± 2.3 |
| Text model, pre-trained on ECB+, no fine-tuning | 30.6 | 20.1 | 78.0 |
| Text model, pre-trained on ECB+ + fine-tuned | 68.9 ± 4.2 | 73.8 ± 4.1 | 88.4 ± 1.2 |
| GraphSAGE, no pre-training (§9) | 69.8 ± 6.8 | 78.0 ± 5.6 | 88.8 ± 1.9 |
| logreg | 77.4 | 88.1 | 90.3 |

On dev, pair F1 is 55.7 ± 1.8 without and 78.2 ± 5.9 with ECB+ pre-training (GraphSAGE 81.4,
logreg 87.5).

**What it shows**
- **ECB+ pre-training helps the text model.** Pair F1 rises by 8 points on test and 22 on dev,
  and is higher in 5 of 5 seeds on both. On test, PR-AUC does not rise (higher in 2 of 5 seeds),
  so the gain is mostly a better-calibrated threshold, not a better ranking.
- **It is still not better than GraphSAGE or logistic regression.** No seed beats logistic
  regression on test.
- **ECB+ alone does not transfer.** Without fine-tuning, test pair F1 is 30.6. ECB+ dev PR-AUC is
  0.53 after one epoch, where chance is 0.42.
- **Hindi–English links are still missed** after fine-tuning (0 of 4 on test).

**Limitations**
- ECB+ pre-training is one epoch and one seed, because of CPU time (3.1 h for that epoch). The
  spread over seeds does not include pre-training variation.
- The encoder is small (MiniLM). A larger one (XLM-R, MuRIL) would need a GPU.
- Fine-tuning stops at epoch 1–2 after pre-training, so the encoder hardly adapts to IDTE.
- Determinism: the IDTE-only rows were identical in two full runs. The ECB+ part was run once
  with the final inputs; an earlier run without the trigger word is not reported.


## 16. With sentence embeddings as node features

The professor's follow-up on Issue #10: the node features above are rule based, so add a
sentence embedding of each mention's text and compare the same runs with and without it.

- **Embedding:** "trigger | sentence" of each mention (IDTE, GVC and ECB+) through a frozen
  multilingual encoder (`paraphrase-multilingual-MiniLM-L12-v2`, the one in §15), mean pooling,
  384 dimensions. It is computed once and cached; the encoder is not trained.
- **Node features:** the 82 rule-based features + the 384-dimensional embedding = 466.
- **Everything else is the same** as §9 and §14: graph, model, pre-training on GVC / ECB+,
  fine-tuning, seeds, dev threshold, test scored once, metrics and bootstrap.
- **Command:** `bash scripts/run_gnn_pretraining.sh --text-embeddings`. Results:
  [validation/gnn-pretrain-textemb-working-a-v0.1/](../validation/gnn-pretrain-textemb-working-a-v0.1/pretrain_report.md).

| IDTE test (17 SAME_EVENT; mean ± sd, 5 seeds) | Pair F1 without | Pair F1 with | PR-AUC without | PR-AUC with |
|---|---|---|---|---|
| GraphSAGE, no pre-training | 69.8 ± 6.8 | 63.6 ± 6.1 | 78.0 ± 5.6 | 67.3 ± 2.1 |
| pre-trained on GVC + fine-tuned | 70.2 ± 7.5 | 63.6 ± 6.2 | 76.2 ± 4.7 | 72.1 ± 2.6 |
| pre-trained on ECB+ + fine-tuned | 70.1 ± 2.8 | 60.5 ± 4.9 | 77.6 ± 5.0 | 66.2 ± 6.2 |
| pre-trained on GVC only (zero-shot) | 56.4 ± 10.1 | 37.0 ± 5.1 | 65.6 ± 12.6 | 38.9 ± 3.0 |
| pre-trained on ECB+ only (zero-shot) | 48.1 ± 11.4 | 54.1 ± 9.7 | 58.2 ± 15.2 | 59.6 ± 11.4 |
| logreg (no embeddings) | 77.4 | | 88.1 | |

On dev, pair F1 drops the same way: 81.4 → 74.9 (no pre-training), 81.6 → 58.6 (GVC),
83.6 → 76.2 (ECB+).

**What it shows**
- **On IDTE, sentence embeddings lower the result.** Test pair F1 drops by 6–10 points and
  PR-AUC by 4–11 for every fine-tuned model; pair F1 is higher in at most 1 of 5 seeds.
- **On the public data, they help.** Public dev PR-AUC rises from 0.34 to 0.49–0.51 on GVC
  (chance 0.29), and from 0.57–0.61 to 0.59–0.62 on ECB+ (chance 0.42). The text carries the
  information the rule-based features lack there.
- **Only ECB+ zero-shot improves on IDTE** (48.1 → 54.1), still far below fine-tuned models.
- **Likely reason:** 404 labelled train pairs are too few for 384 more input dimensions, and
  the 13 pair features already include a text-overlap feature. The same pattern appears in §15:
  a fine-tuned text model reaches 61.0 (68.9 with ECB+), below the rule-based features.
- **Cost:** 2,417 s for the whole run (462 s without embeddings), on CPU.

**For the paper:** text semantics at sentence level do not help on this small resource; the
rule-based, domain-specific features carry the signal. With the independent labels and more
data this should be re-checked.

## 17. Transfer, overfitting and the ECB+ test set

The professor's questions on Issue #10 (2026-12-13): what are the logistic regression's features;
does it gain from ECB+ the way the other models were tested; is it overfitting on our small data;
and how do all the models do on the ECB+ test set. Command:
`python scripts/run_transfer_study.py --name working-a` (parts A–C, ~12 min) and `--part text`
(part D, ~3 h). Results: [validation/transfer-working-a-v0.1/](../validation/transfer-working-a-v0.1/transfer_report.md).
IDTE labels are **provisional**; IDTE test has 17 SAME_EVENT pairs, so test F1 intervals are ±20 points.

**The logistic regression's features** (from `run_baselines.py`): 13 per pair of mentions, all
computed from the extracted fields, none pre-trained. Weights of the committed model, on
standardised features:

| Feature | What it is | Weight |
|---|---|---|
| `agency_overlap` (+ `agency_missing`) | overlap of the seizing agencies | +1.39 (+0.22) |
| `days_apart` | days between the two bulletins | −1.13 |
| `location_overlap` (+ `location_missing`) | overlap of the places | +0.92 (−0.02) |
| `text_similarity` | word overlap (Jaccard) of the two mentions' texts | +0.53 |
| `cross_lingual` | one mention Hindi, one English | +0.33 |
| `same_article`, `same_url` | from the same article / source URL | +0.23 each |
| `quantity_match` (+ `quantity_missing`) | same normalised quantity | +0.20 (−0.20) |
| `substance_match` (+ `substance_missing`) | same substance | −0.06 (+0.06) |

The optional 14th feature `emb_cosine` is the cosine similarity of the two mentions' frozen
multilingual MiniLM embeddings (the encoder of §15 and §16): the pre-trained part, as a feature.

**A. With and without ECB+ / GVC, with and without the embedding.** Each variant is trained as
the GNN and text models were: on IDTE only; on the public data only (zero-shot on IDTE); on both
together, each dataset weighted to the same total (data augmentation); and pre-trained on the
public data then fine-tuned on IDTE, with an L2 penalty that pulls the weights towards the
pre-trained ones (the linear-model form of pre-training). Threshold tuned on IDTE dev.

| IDTE test | Pair F1 [95%] | PR-AUC |
|---|---|---|
| IDTE only (committed baseline, threshold 0.5) | 77.4 [56.0, 93.8] | 88.1 |
| IDTE only, threshold from dev | 81.2 [62.1, 96.0] | 88.1 |
| ECB+ only / GVC only (zero-shot) | 50.0 / 31.6 | 61.0 / 47.2 |
| ECB+ and IDTE together / GVC and IDTE together | 77.4 / 72.7 | 91.0 / 88.6 |
| pre-trained on ECB+ / GVC, fine-tuned on IDTE | 77.4 / 81.2 | 88.2 / 88.1 |
| IDTE only + embedding | 73.3 [54.5, 88.9] | 89.9 |
| ECB+ and IDTE together + embedding | 82.8 [64.3, 94.7] | 91.2 |

- **The public data alone transfers poorly** (zero-shot 31.6–51.4).
- **Adding it, or pre-training on it, changes little:** every difference is inside the interval.
- **The embedding does not help reliably:** PR-AUC +1.8, pair F1 −7.9 on IDTE alone.

**B. Overfitting.**
- **Logistic regression does not overfit.**
  - Train vs test PR-AUC is 92.0 vs 88.1.
  - Over C = 0.1–100 the test PR-AUC stays at 87.9–88.1; only C ≤ 0.01 underfits.
  - Learning curve (test PR-AUC; 20 draws of the train components): 25% → 82.5 ± 5.2, 50% → 86.2,
    75% → 88.4, 100% → 88.1. It levels off, and ECB+ pre-training does not help even at 25%
    (81.3 ± 6.1).
- **The bigger models do overfit.**
  - GraphSAGE: train vs test PR-AUC 90.7 vs 78.0.
  - GraphSAGE + embedding, pre-trained on GVC: 98.5 vs 72.1.
  - Text model: 92.9 vs 74.2.
  - With 404 labelled train pairs, the 13-weight model is the one with the right size.

**C. Every model on ECB+ test** (never used before). Candidate pairs: the lemma heuristic of
Ahmed et al. (5,561 pairs, 3,506 same event); 3,388 same-event pairs it misses count as false
negatives, so pair recall is at most 50.9%. Threshold per model tuned on ECB+ dev.

| ECB+ test | Pair F1 | PR-AUC | CoNLL F1 |
|---|---|---|---|
| Link every candidate (the heuristic alone; published 76.4) | 56.3 | 63.0 | 76.3 |
| Logistic regression, 14 variants | 50.1–55.0 | 66.8–74.0 | 76.3–78.0 |
| GraphSAGE, 9 variants (5 seeds each) | 51.1–55.7 | 66.0–69.3 | 76.3–76.7 |
| Text model, IDTE only / pre-trained on ECB+ + IDTE / ECB+ only | 55.2 / 49.4 / 49.5 | 62.3 / 68.2 / 65.7 | 76.3 / 78.4 / 78.5 |
| Ahmed et al. cross-encoder, retrained on D_small (Issue #8) | – (see below) | 85.7 | 80.6 |
| No links | 0 | – | 38.8 |

- **No model beats linking every candidate on pair F1**; CoNLL gains are at most 2.2 points.
- **The cross-encoder's pair F1 is not comparable**, so it is left out. Issue #8 reports 56.8, but
  counted after clustering: every pair inside a predicted cluster is a link. Here, pair F1 counts
  each model's own decisions on the candidates. On the same lemma heuristic the two measures give
  54.4 and 56.3. PR-AUC (the same candidate pairs) and CoNLL F1 are comparable. The cross-encoder
  ranks the candidates much better (85.7 against at most 74.0) and clusters better (80.6 against
  at most 78.5).
- **The rule features carry little signal on general news:** substance, quantity, agency and
  bulletin dates are about drug seizures. The best ECB+ results come from models that read the text.
- **Reproduction.** "Link every candidate" gives 76.3 against the published 76.4. The GraphSAGE
  IDTE scores equal the committed ones. The text models, whose checkpoints were not saved, were
  re-trained with the committed protocol: all 10 seed scores equal the committed ones.

**For the paper:** logistic regression wins on IDTE because the domain features carry the signal
and its 13 weights fit 404 pairs without overfitting; ECB+ / GVC add nothing measurable to it. The
features do not transfer to general news, which fits the framing of IDTE as a domain resource,
not a general coreference method. To re-check with the independent labels.
