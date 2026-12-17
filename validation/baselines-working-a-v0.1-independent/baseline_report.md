# Baselines, working-a v0.1

Gold: independent labels (independent 731).
Pair scores exclude UNCERTAIN. Coreference metrics include singletons. Intervals: 95%, bootstrap over components (1000 resamples).

## dev: 431 mentions, 405 gold clusters (23 multi-mention), 103 labelled pairs (27 SAME_EVENT, 18 blocked)

| baseline | pair P | pair R | pair F1 [95%] | MUC | B³ | CEAF-e | LEA | CoNLL [95%] |
|---|---|---|---|---|---|---|---|---|
| singletons | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 96.89 | 94.95 | 88.63 | 63.95 [63.0, 65.9] |
| all_candidates | 25.9 | 81.5 | 39.3 [26.7, 71.4] | 46.15 | 93.12 | 90.8 | 82.44 | 76.69 [72.9, 89.3] |
| rule_default | 62.5 | 37.0 | 46.5 [34.3, 83.3] | 50.0 | 97.52 | 96.13 | 91.49 | 81.22 [77.0, 94.1] |
| rule_tuned | 60.0 | 33.3 | 42.9 [32.3, 85.7] | 46.15 | 97.4 | 95.93 | 91.03 | 79.83 [75.7, 94.9] |
| logreg | 71.4 | 37.0 | 48.8 [37.8, 85.7] | 51.28 | 97.64 | 96.3 | 91.72 | 81.74 [77.6, 95.0] |

## test: 430 mentions, 403 gold clusters (22 multi-mention), 119 labelled pairs (31 SAME_EVENT, 33 blocked)

| baseline | pair P | pair R | pair F1 [95%] | MUC | B³ | CEAF-e | LEA | CoNLL [95%] |
|---|---|---|---|---|---|---|---|---|
| singletons | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 96.76 | 94.84 | 88.6 | 63.87 [62.8, 65.0] |
| all_candidates | 29.1 | 80.6 | 42.7 [27.8, 68.9] | 50.0 | 94.43 | 92.37 | 85.26 | 78.93 [72.6, 89.8] |
| rule_default | 80.0 | 38.7 | 52.2 [30.5, 77.3] | 53.66 | 97.7 | 96.35 | 92.15 | 82.57 [75.6, 90.8] |
| rule_tuned | 100.0 | 38.7 | 55.8 [34.5, 81.0] | 57.89 | 98.03 | 96.94 | 93.31 | 84.29 [78.0, 92.1] |
| logreg | 86.7 | 41.9 | 56.5 [36.4, 80.0] | 58.54 | 97.93 | 96.72 | 92.85 | 84.4 [77.9, 92.0] |

## Settings

- rule_default: threshold 0.75
- rule_tuned: threshold 0.76, tuned_on train (397 labelled candidate pairs)
- logreg: trained_on train (397 labelled candidate pairs, 132 SAME_EVENT), C 1.0, class_weight balanced, threshold 0.5

Runtime 42.3 s in total (including the bootstrap), peak memory 345 MB. Python 3.11.18, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.9.1; Linux-6.12.72-linuxkit-aarch64-with-glibc2.36; unknown.
