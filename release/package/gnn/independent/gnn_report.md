# GraphSAGE edge classifier, working-a v0.1

Commit `da0ebe575dd4a356ccd5b85237b9c80bdcf5e5f4` (with uncommitted changes), config sha256 `fc88d909f6ef`, graph sha256 `e7a464ddcf11`, seeds 13, 42, 73, 101, 2026.
Pair scores exclude UNCERTAIN; blocked labelled pairs count as predicted different. PR-AUC is on labelled candidate pairs. Coreference metrics include singletons. Intervals: 95%, bootstrap over split components (1000 resamples, the same resamples for every model).

## Graph

82 node features; 745 target pairs removed from message passing; raw edges {'R1_same_article': 4056, 'R2_same_place': 208}; dropped as cross-split {'R2_same_place': 46}; dropped as target pairs {'R1_same_article': 147, 'R2_same_place': 64}.

| split | nodes | R1 same article | R2 same place | edges | isolated nodes | mean degree |
|---|---|---|---|---|---|---|
| train | 2007 | 2629 | 68 | 2697 | 77 | 2.69 |
| dev | 431 | 757 | 23 | 780 | 17 | 3.62 |
| test | 430 | 523 | 7 | 530 | 15 | 2.47 |

Leakage checks: split_covers_mentions_exactly pass (0), edges_crossing_splits pass (0), edges_that_are_target_pairs pass (0), labelled_pairs_not_masked pass (0), labelled_pairs_crossing_splits pass (0), graph_or_features_take_labels pass (0), uncertain_in_supervised_items pass (0), items_outside_their_split pass (0), test_scored_once_per_run_after_freezing pass.

## dev: 85 labelled candidate pairs (22 SAME_EVENT)

| model | pair P | pair R | pair F1 | PR-AUC | MUC | B³ | CEAF-e | LEA | CoNLL | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|---|---|
| graphsage (mean ± sd, 5 seeds) | 58.7 ± 16.7 | 50.4 ± 18.5 | 49.9 ± 2.8 | 60.8 ± 3.2 | 52.6 ± 3.5 | 97.1 ± 0.7 | 95.7 ± 0.9 | 90.6 ± 1.6 | 81.8 ± 0.8 | 2.4 ± 1.9 |
| graphsage_no_edges (mean ± sd, 5 seeds) | 39.7 ± 4.3 | 72.6 ± 4.2 | 51.1 ± 2.5 | 60.9 ± 3.9 | 54.2 ± 2.6 | 95.9 ± 0.7 | 94.2 ± 0.8 | 88.1 ± 1.2 | 81.5 ± 1.3 | 5.0 ± 0.0 |
| rule_default | 62.5 | 37.0 | 46.5 [33.3, 85.7] | 64.2 | 50.0 | 97.52 | 96.13 | 91.49 | 81.22 [77.0, 94.8] | 1 of 5 |
| rule_tuned | 60.0 | 33.3 | 42.9 [31.6, 85.7] | 64.2 | 46.15 | 97.4 | 95.93 | 91.03 | 79.83 [75.6, 94.8] | 1 of 5 |
| logreg | 71.4 | 37.0 | 48.8 [34.1, 85.7] | 67.8 | 51.28 | 97.64 | 96.3 | 91.72 | 81.74 [77.0, 94.8] | 2 of 5 |
| logreg_dev_threshold | 60.0 | 55.6 | 57.7 [30.7, 76.2] | 67.8 | 57.14 | 97.49 | 96.29 | 91.18 | 83.64 [75.4, 91.3] | 5 of 5 |

Per seed:

| model | seed | best epoch | threshold | pair F1 [95%] | PR-AUC | CoNLL [95%] | Hindi–English TP |
|---|---|---|---|---|---|---|---|
| graphsage | 13 | 32 | 0.318 | 50.0 [28.6, 72.0] | 59.3 | 81.62 [73.9, 89.8] | 4 of 5 |
| graphsage | 42 | 8 | 0.497 | 46.5 [30.7, 76.2] | 57.8 | 80.85 [75.3, 91.3] | 1 of 5 |
| graphsage | 73 | 4 | 0.438 | 54.1 [30.7, 80.0] | 66.0 | 82.91 [75.3, 92.8] | 5 of 5 |
| graphsage | 101 | 6 | 0.497 | 48.8 [34.1, 85.7] | 61.7 | 81.29 [77.0, 94.8] | 1 of 5 |
| graphsage | 2026 | 10 | 0.529 | 50.0 [33.3, 80.0] | 59.2 | 82.29 [76.5, 93.0] | 1 of 5 |
| graphsage_no_edges | 13 | 14 | 0.427 | 50.0 [28.6, 72.0] | 57.5 | 80.68 [73.9, 89.8] | 5 of 5 |
| graphsage_no_edges | 42 | 14 | 0.459 | 50.0 [28.6, 72.0] | 59.2 | 80.68 [73.9, 89.8] | 5 of 5 |
| graphsage_no_edges | 73 | 4 | 0.451 | 55.4 [30.7, 80.0] | 67.6 | 83.73 [75.3, 92.8] | 5 of 5 |
| graphsage_no_edges | 101 | 10 | 0.438 | 50.6 [28.6, 72.0] | 59.6 | 81.45 [73.9, 89.8] | 5 of 5 |
| graphsage_no_edges | 2026 | 17 | 0.392 | 49.4 [28.6, 72.0] | 60.4 | 80.71 [73.9, 89.8] | 5 of 5 |

GraphSAGE pair F1 above logistic regression (48.8) in 3 of 5 seeds; CoNLL F1 above (81.74) in 2 of 5; pair F1 above the no-edge ablation in 1 of 5.

## test: 86 labelled candidate pairs (25 SAME_EVENT)

| model | pair P | pair R | pair F1 | PR-AUC | MUC | B³ | CEAF-e | LEA | CoNLL | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|---|---|
| graphsage (mean ± sd, 5 seeds) | 72.7 ± 26.4 | 43.2 ± 9.8 | 50.5 ± 4.6 | 68.9 ± 3.4 | 57.1 ± 4.4 | 97.5 ± 0.6 | 96.4 ± 0.6 | 92.1 ± 1.5 | 83.7 ± 1.6 | 0.8 ± 1.1 |
| graphsage_no_edges (mean ± sd, 5 seeds) | 38.3 ± 6.7 | 60.6 ± 7.3 | 46.2 ± 2.0 | 68.9 ± 2.5 | 57.9 ± 2.4 | 96.4 ± 0.6 | 95.0 ± 0.8 | 89.9 ± 1.3 | 83.1 ± 1.3 | 3.4 ± 1.1 |
| rule_default | 80.0 | 38.7 | 52.2 [32.8, 77.8] | 70.5 | 53.66 | 97.7 | 96.35 | 92.15 | 82.57 [76.1, 90.9] | 0 of 7 |
| rule_tuned | 100.0 | 38.7 | 55.8 [35.3, 81.5] | 70.5 | 57.89 | 98.03 | 96.94 | 93.31 | 84.29 [77.9, 92.5] | 0 of 7 |
| logreg | 86.7 | 41.9 | 56.5 [35.3, 81.3] | 72.7 | 58.54 | 97.93 | 96.72 | 92.85 | 84.4 [77.5, 92.2] | 0 of 7 |
| logreg_dev_threshold | 59.1 | 41.9 | 49.1 [31.2, 76.5] | 72.7 | 51.06 | 97.13 | 95.51 | 90.45 | 81.23 [75.1, 90.3] | 0 of 7 |

Per seed:

| model | seed | best epoch | threshold | pair F1 [95%] | PR-AUC | CoNLL [95%] | Hindi–English TP |
|---|---|---|---|---|---|---|---|
| graphsage | 13 | 32 | 0.318 | 45.9 [29.9, 71.6] | 68.2 | 81.73 [75.6, 90.9] | 2 of 7 |
| graphsage | 42 | 8 | 0.497 | 51.2 [31.4, 73.2] | 66.1 | 83.68 [76.7, 91.0] | 0 of 7 |
| graphsage | 73 | 4 | 0.438 | 50.0 [40.0, 78.6] | 69.4 | 85.54 [80.1, 93.0] | 2 of 7 |
| graphsage | 101 | 6 | 0.497 | 57.8 [37.0, 81.8] | 74.5 | 84.99 [78.7, 92.6] | 0 of 7 |
| graphsage | 2026 | 10 | 0.529 | 47.6 [30.2, 72.0] | 66.3 | 82.32 [76.1, 90.9] | 0 of 7 |
| graphsage_no_edges | 13 | 14 | 0.427 | 46.5 [32.3, 75.0] | 69.7 | 82.96 [76.3, 92.7] | 4 of 7 |
| graphsage_no_edges | 42 | 14 | 0.459 | 46.3 [32.7, 72.0] | 65.9 | 82.16 [76.3, 91.9] | 3 of 7 |
| graphsage_no_edges | 73 | 4 | 0.451 | 49.2 [40.0, 73.3] | 69.6 | 85.05 [80.1, 92.0] | 2 of 7 |
| graphsage_no_edges | 101 | 10 | 0.438 | 44.7 [29.4, 71.8] | 72.4 | 81.88 [75.0, 92.7] | 5 of 7 |
| graphsage_no_edges | 2026 | 17 | 0.392 | 44.2 [30.5, 72.0] | 67.1 | 83.36 [76.4, 93.7] | 3 of 7 |

GraphSAGE pair F1 above logistic regression (56.5) in 1 of 5 seeds; CoNLL F1 above (84.4) in 2 of 5; pair F1 above the no-edge ablation in 4 of 5.

## Cost and settings

Trainable parameters 36,161. Training time per seed (GraphSAGE): 2.55 s, 0.9 s, 0.81 s, 0.85 s, 0.94 s. Whole run 121.5 s including baselines and bootstrap; peak memory of the process 531 MB. Python 3.11.18, torch 2.4.0 (CPU, 1 thread), numpy 1.26.4, scikit-learn 1.9.1; Linux-6.12.72-linuxkit-aarch64-with-glibc2.36; Apple M4 (10 cores), Docker linux/aarch64, CPU only.

Baselines: pair F1 and CoNLL F1 of rule_default, rule_tuned, logreg on dev and test equal validation/baselines-working-a-v0.1-independent/baseline_results.json. Settings: rule_default threshold 0.75; rule_tuned threshold 0.76, tuned_on train; logreg threshold 0.5, C 1.0, class_weight balanced; logreg_dev_threshold threshold 0.337203, tuned_on dev. `logreg_dev_threshold` is an extra control: the same logistic regression with its threshold tuned on dev, as the GNN's.
