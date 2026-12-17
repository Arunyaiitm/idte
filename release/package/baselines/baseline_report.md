# Baselines, working-a v0.1

Gold: current labels: Claude + manual, not independent; the reviewer saw the rule suggestion (claude 396, manual 200).
Pair scores exclude UNCERTAIN. Coreference metrics include singletons. Intervals: 95%, bootstrap over components (1000 resamples).

## dev: 431 mentions, 415 gold clusters (15 multi-mention), 85 labelled pairs (17 SAME_EVENT, 1 blocked)

| baseline | pair P | pair R | pair F1 [95%] | MUC | B³ | CEAF-e | LEA | CoNLL [95%] |
|---|---|---|---|---|---|---|---|---|
| singletons | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 98.11 | 96.89 | 92.81 | 65.0 [64.3, 66.5] |
| all_candidates | 20.2 | 100.0 | 33.7 [28.9, 88.9] | 39.51 | 93.46 | 91.16 | 83.36 | 74.71 [70.0, 96.1] |
| rule_default | 81.2 | 76.5 | 78.8 [73.1, 100.0] | 80.0 | 99.26 | 98.83 | 97.33 | 92.7 [90.3, 100.0] |
| rule_tuned | 86.7 | 76.5 | 81.2 [75.7, 100.0] | 82.76 | 99.38 | 99.03 | 97.8 | 93.72 [91.5, 100.0] |
| logreg | 93.3 | 82.4 | 87.5 [84.0, 100.0] | 83.87 | 99.3 | 99.0 | 97.83 | 94.06 [92.2, 100.0] |

## test: 430 mentions, 414 gold clusters (15 multi-mention), 90 labelled pairs (17 SAME_EVENT, 4 blocked)

| baseline | pair P | pair R | pair F1 [95%] | MUC | B³ | CEAF-e | LEA | CoNLL [95%] |
|---|---|---|---|---|---|---|---|---|
| singletons | 0.0 | 0.0 | 0.0 [0.0, 0.0] | 0.0 | 98.1 | 96.88 | 92.79 | 64.99 [64.2, 65.7] |
| all_candidates | 19.8 | 100.0 | 33.0 [21.6, 65.5] | 43.84 | 94.51 | 92.5 | 86.07 | 76.95 [71.1, 90.1] |
| rule_default | 78.6 | 64.7 | 71.0 [47.1, 89.7] | 66.67 | 98.84 | 98.03 | 95.58 | 87.85 [79.9, 95.5] |
| rule_tuned | 100.0 | 64.7 | 78.6 [58.1, 93.3] | 74.07 | 99.18 | 98.6 | 96.74 | 90.62 [83.8, 97.3] |
| logreg | 85.7 | 70.6 | 77.4 [57.1, 93.3] | 73.33 | 99.07 | 98.63 | 96.51 | 90.34 [83.7, 97.2] |

## Settings

- rule_default: threshold 0.75
- rule_tuned: threshold 0.76, tuned_on train (404 labelled candidate pairs)
- logreg: trained_on train (404 labelled candidate pairs, 113 SAME_EVENT), C 1.0, class_weight balanced, threshold 0.5

Runtime 23.3 s in total (including the bootstrap), peak memory 348 MB. Python 3.11.18, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.9.1; Linux-6.12.72-linuxkit-aarch64-with-glibc2.36; Apple M4 (10 cores), Docker linux/aarch64, CPU only.
