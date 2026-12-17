# GraphSAGE edge classifier, working-a v0.1

> **PROVISIONAL.** Gold = current labels (Claude + manual, not independent; the reviewer saw the rule suggestion). Rerun with `--labels PATH` when the adjudicated independent labels exist.

Commit `b3041d5fa0306e616bc10cc31cd67b3f47fe84e3`, config sha256 `fc88d909f6ef`, graph sha256 `e7a464ddcf11`, seeds 13, 42, 73, 101, 2026.
Pair scores exclude UNCERTAIN; blocked labelled pairs count as predicted different. PR-AUC is on labelled candidate pairs. Coreference metrics include singletons. Intervals: 95%, bootstrap over split components (1000 resamples, the same resamples for every model).

## Graph

82 node features; 745 target pairs removed from message passing; raw edges {'R1_same_article': 4056, 'R2_same_place': 208}; dropped as cross-split {'R2_same_place': 46}; dropped as target pairs {'R1_same_article': 147, 'R2_same_place': 64}.

| split | nodes | R1 same article | R2 same place | edges | isolated nodes | mean degree |
|---|---|---|---|---|---|---|
| train | 2007 | 2629 | 68 | 2697 | 77 | 2.69 |
| dev | 431 | 757 | 23 | 780 | 17 | 3.62 |
| test | 430 | 523 | 7 | 530 | 15 | 2.47 |

Leakage checks: split_covers_mentions_exactly pass (0), edges_crossing_splits pass (0), edges_that_are_target_pairs pass (0), labelled_pairs_not_masked pass (0), labelled_pairs_crossing_splits pass (0), graph_or_features_take_labels pass (0), uncertain_in_supervised_items pass (0), items_outside_their_split pass (0), test_scored_once_per_run_after_freezing pass.

## dev: 84 labelled candidate pairs (17 SAME_EVENT)

| model | pair P | pair R | pair F1 | PR-AUC | MUC | B³ | CEAF-e | LEA | CoNLL | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|---|---|
| graphsage (mean ± sd, 5 seeds) | 87.8 ± 9.7 | 76.5 ± 4.2 | 81.4 ± 4.0 | 84.4 ± 4.0 | 80.6 ± 3.8 | 99.3 ± 0.2 | 98.9 ± 0.2 | 97.4 ± 0.5 | 92.9 ± 1.4 | 1.0 ± 0.0 |
| graphsage_no_edges (mean ± sd, 5 seeds) | 89.6 ± 4.8 | 77.7 ± 2.6 | 83.1 ± 1.2 | 84.5 ± 2.9 | 82.4 ± 1.4 | 99.4 ± 0.1 | 99.0 ± 0.1 | 97.6 ± 0.2 | 93.6 ± 0.5 | 1.0 ± 0.0 |
| rule_default | 81.2 | 76.5 | 78.8 [72.7, 100.0] | 91.2 | 80.0 | 99.26 | 98.83 | 97.33 | 92.7 [90.3, 100.0] | 1 of 2 |
| rule_tuned | 86.7 | 76.5 | 81.2 [75.7, 100.0] | 91.2 | 82.76 | 99.38 | 99.03 | 97.8 | 93.72 [91.5, 100.0] | 1 of 2 |
| logreg | 93.3 | 82.4 | 87.5 [83.8, 100.0] | 94.8 | 83.87 | 99.3 | 99.0 | 97.83 | 94.06 [92.2, 100.0] | 2 of 2 |
| logreg_dev_threshold | 88.2 | 88.2 | 88.2 [85.0, 100.0] | 94.8 | 84.85 | 99.3 | 98.99 | 97.83 | 94.38 [92.7, 100.0] | 2 of 2 |

Per seed:

| model | seed | best epoch | threshold | pair F1 [95%] | PR-AUC | CoNLL [95%] | Hindi–English TP |
|---|---|---|---|---|---|---|---|
| graphsage | 13 | 7 | 0.513 | 81.2 [66.7, 100.0] | 85.5 | 92.7 [88.3, 100.0] | 1 of 2 |
| graphsage | 42 | 6 | 0.489 | 77.4 [66.7, 100.0] | 80.0 | 91.22 [87.0, 100.0] | 1 of 2 |
| graphsage | 73 | 6 | 0.451 | 86.7 [82.4, 100.0] | 90.7 | 94.81 [92.9, 100.0] | 1 of 2 |
| graphsage | 101 | 7 | 0.490 | 77.8 [72.1, 100.0] | 82.7 | 92.2 [89.9, 100.0] | 1 of 2 |
| graphsage | 2026 | 9 | 0.520 | 83.9 [66.7, 100.0] | 82.9 | 93.73 [88.3, 100.0] | 1 of 2 |
| graphsage_no_edges | 13 | 11 | 0.498 | 81.2 [66.7, 100.0] | 82.2 | 92.7 [88.3, 100.0] | 1 of 2 |
| graphsage_no_edges | 42 | 7 | 0.488 | 83.9 [66.7, 100.0] | 84.9 | 93.73 [88.3, 100.0] | 1 of 2 |
| graphsage_no_edges | 73 | 12 | 0.423 | 83.9 [78.9, 100.0] | 89.4 | 93.73 [91.5, 100.0] | 1 of 2 |
| graphsage_no_edges | 101 | 7 | 0.493 | 82.4 [77.5, 100.0] | 83.9 | 94.09 [92.2, 100.0] | 1 of 2 |
| graphsage_no_edges | 2026 | 16 | 0.466 | 83.9 [66.7, 100.0] | 82.3 | 93.73 [88.3, 100.0] | 1 of 2 |

GraphSAGE pair F1 above logistic regression (87.5) in 0 of 5 seeds; CoNLL F1 above (94.06) in 1 of 5; pair F1 above the no-edge ablation in 1 of 5.

## test: 86 labelled candidate pairs (17 SAME_EVENT)

| model | pair P | pair R | pair F1 | PR-AUC | MUC | B³ | CEAF-e | LEA | CoNLL | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|---|---|
| graphsage (mean ± sd, 5 seeds) | 92.4 ± 4.4 | 56.5 ± 8.9 | 69.8 ± 6.8 | 78.0 ± 5.6 | 68.9 ± 5.3 | 99.0 ± 0.1 | 98.5 ± 0.2 | 96.3 ± 0.4 | 88.8 ± 1.9 | 0.0 ± 0.0 |
| graphsage_no_edges (mean ± sd, 5 seeds) | 80.4 ± 4.1 | 61.2 ± 5.3 | 69.3 ± 2.2 | 77.6 ± 4.9 | 68.5 ± 1.0 | 98.9 ± 0.1 | 98.3 ± 0.2 | 95.9 ± 0.3 | 88.5 ± 0.4 | 0.0 ± 0.0 |
| rule_default | 78.6 | 64.7 | 71.0 [47.1, 89.7] | 79.4 | 66.67 | 98.84 | 98.03 | 95.58 | 87.85 [79.9, 95.7] | 0 of 4 |
| rule_tuned | 100.0 | 64.7 | 78.6 [58.8, 94.1] | 79.4 | 74.07 | 99.18 | 98.6 | 96.74 | 90.62 [83.4, 97.8] | 0 of 4 |
| logreg | 85.7 | 70.6 | 77.4 [56.0, 93.8] | 88.1 | 73.33 | 99.07 | 98.63 | 96.51 | 90.34 [83.5, 97.4] | 0 of 4 |
| logreg_dev_threshold | 86.7 | 76.5 | 81.2 [62.1, 96.0] | 88.1 | 77.42 | 99.19 | 98.83 | 96.98 | 91.81 [85.3, 98.4] | 1 of 4 |

Per seed:

| model | seed | best epoch | threshold | pair F1 [95%] | PR-AUC | CoNLL [95%] | Hindi–English TP |
|---|---|---|---|---|---|---|---|
| graphsage | 13 | 7 | 0.513 | 61.5 [35.3, 85.7] | 79.7 | 86.22 [77.9, 95.0] | 0 of 4 |
| graphsage | 42 | 6 | 0.489 | 71.4 [48.6, 88.9] | 72.4 | 89.71 [82.6, 96.1] | 0 of 4 |
| graphsage | 73 | 6 | 0.451 | 69.2 [50.0, 88.0] | 76.0 | 88.9 [82.2, 96.4] | 0 of 4 |
| graphsage | 101 | 7 | 0.490 | 80.0 [61.5, 94.1] | 86.8 | 91.21 [85.3, 97.8] | 0 of 4 |
| graphsage | 2026 | 9 | 0.520 | 66.7 [46.2, 87.0] | 75.1 | 88.02 [80.9, 96.0] | 0 of 4 |
| graphsage_no_edges | 13 | 11 | 0.498 | 69.0 [48.0, 87.5] | 78.1 | 88.78 [82.3, 96.0] | 0 of 4 |
| graphsage_no_edges | 42 | 7 | 0.488 | 66.7 [46.2, 85.7] | 70.5 | 87.91 [81.2, 95.2] | 0 of 4 |
| graphsage_no_edges | 73 | 12 | 0.423 | 69.0 [51.9, 87.5] | 80.3 | 88.7 [82.8, 96.4] | 0 of 4 |
| graphsage_no_edges | 101 | 7 | 0.493 | 72.7 [54.5, 93.0] | 83.5 | 88.54 [82.2, 97.1] | 0 of 4 |
| graphsage_no_edges | 2026 | 16 | 0.466 | 69.0 [48.0, 87.5] | 75.4 | 88.78 [82.3, 96.0] | 0 of 4 |

GraphSAGE pair F1 above logistic regression (77.4) in 1 of 5 seeds; CoNLL F1 above (90.34) in 1 of 5; pair F1 above the no-edge ablation in 3 of 5.

## Cost and settings

Trainable parameters 36,161. Training time per seed (GraphSAGE): 1.87 s, 0.86 s, 0.86 s, 0.89 s, 0.95 s. Whole run 122.1 s including baselines and bootstrap; peak memory of the process 529 MB. Python 3.11.18, torch 2.4.0 (CPU, 1 thread), numpy 1.26.4, scikit-learn 1.9.1; Linux-6.12.72-linuxkit-aarch64-with-glibc2.36; Apple M4 (10 cores), Docker linux/aarch64, CPU only.

Baselines: pair F1 and CoNLL F1 of rule_default, rule_tuned, logreg on dev and test equal validation/baselines-working-a-v0.1/baseline_results.json. Settings: rule_default threshold 0.75; rule_tuned threshold 0.76, tuned_on train; logreg threshold 0.5, C 1.0, class_weight balanced; logreg_dev_threshold threshold 0.447973, tuned_on dev. `logreg_dev_threshold` is an extra control: the same logistic regression with its threshold tuned on dev, as the GNN's.
