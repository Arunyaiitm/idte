# GraphSAGE with and without pre-training, working-a v0.1

> **PROVISIONAL.** IDTE gold = current labels (Claude + manual, not independent).

Commit `cd8a42f6f723d483d4bd0c6ffb5d411e53e1cfeb`; seeds 13, 42, 73, 101, 2026. Same IDTE split, graph, metrics and bootstrap as `validation/gnn-working-a-v0.1/`. GraphSAGE without pre-training: equal to validation/gnn-working-a-v0.1/gnn_results.csv (pair F1 and CoNLL F1, every seed and split).

## Public datasets used for pre-training

| Dataset | Licence | Mentions (train / dev) | Candidate pairs train (same event) | Dev pairs | Edges kept | With location / agency / substance / quantity |
|---|---|---|---|---|---|---|
| Gun Violence Corpus (GVC) | CC BY 4.0 (github.com/cltl/GunViolenceCorpus) | 5313 / 977 | 60092 (19596) | 9613 | 33861 {'R1_same_document': 33861} | 0 / 0 / 150 / 0 |
| ECB+ | CC BY 3.0 (ECB+_LREC2014/LICENSEDATA.TXT) | 3808 / 1245 | 27347 (12725) | 8426 | 124483 {'R1_same_document': 29665, 'R2_same_place': 94818} | 3419 / 3082 / 47 / 28 |

Pre-training per seed (best epoch, public dev PR-AUC):

- Gun Violence Corpus (GVC): seed 13 epoch 18, PR-AUC 0.338, 19.28 s; seed 42 epoch 20, PR-AUC 0.3372, 19.16 s; seed 73 epoch 24, PR-AUC 0.3368, 20.0 s; seed 101 epoch 17, PR-AUC 0.3378, 17.68 s; seed 2026 epoch 3, PR-AUC 0.339, 12.85 s
- ECB+: seed 13 epoch 6, PR-AUC 0.5664, 15.12 s; seed 42 epoch 6, PR-AUC 0.5961, 13.76 s; seed 73 epoch 2, PR-AUC 0.6129, 11.93 s; seed 101 epoch 4, PR-AUC 0.5989, 12.66 s; seed 2026 epoch 3, PR-AUC 0.6079, 12.28 s

## IDTE dev

| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 87.8 ± 9.7 | 76.5 ± 4.2 | 81.4 ± 4.0 | 84.4 ± 4.0 | 80.6 ± 3.8 | 97.4 ± 0.5 | 92.9 ± 1.4 | 1.0 ± 0.0 |
| pre-trained on GVC only (zero-shot) | 72.1 ± 4.5 | 75.3 ± 2.6 | 73.6 ± 3.3 | 75.9 ± 2.5 | 75.6 ± 4.1 | 96.5 ± 0.6 | 91.1 ± 1.5 | 1.0 ± 0.0 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 87.8 ± 6.2 | 77.7 ± 12.8 | 81.6 ± 5.9 | 85.4 ± 3.0 | 81.3 ± 4.4 | 97.5 ± 0.4 | 93.2 ± 1.5 | 1.0 ± 0.0 |
| pre-trained on ECB only (zero-shot) | 66.9 ± 15.4 | 76.5 ± 13.2 | 69.6 ± 9.6 | 68.2 ± 11.4 | 69.5 ± 10.2 | 95.3 ± 2.1 | 88.6 ± 3.9 | 1.2 ± 0.8 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 90.9 ± 7.0 | 77.7 ± 2.6 | 83.6 ± 2.9 | 85.9 ± 4.3 | 82.5 ± 3.1 | 97.6 ± 0.5 | 93.6 ± 1.1 | 1.0 ± 0.0 |
| rule_tuned | 86.7 | 76.5 | 81.2 [75.7, 100.0] | 91.2 | 82.76 | 97.8 | 93.72 | 1 |
| logreg | 93.3 | 82.4 | 87.5 [83.8, 100.0] | 94.8 | 83.87 | 97.83 | 94.06 | 2 |

Per seed (pair F1 / CoNLL F1):

| Model | 13 | 42 | 73 | 101 | 2026 |
|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 81.2 / 92.7 | 77.4 / 91.22 | 86.7 / 94.81 | 77.8 / 92.2 | 83.9 / 93.73 |
| pre-trained on GVC only (zero-shot) | 74.3 / 92.2 | 76.5 / 89.97 | 68.6 / 90.04 | 72.2 / 89.95 | 76.5 / 93.12 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 71.4 / 90.62 | 86.5 / 94.7 | 82.4 / 93.15 | 83.9 / 93.73 | 83.9 / 93.73 |
| pre-trained on ECB only (zero-shot) | 80.0 / 92.15 | 60.6 / 84.66 | 74.3 / 89.1 | 58.2 / 84.5 | 75.0 / 92.7 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 83.9 / 93.73 | 78.8 / 91.74 | 86.7 / 94.81 | 84.8 / 94.1 | 83.9 / 93.73 |

GraphSAGE, pre-trained on GVC + fine-tuned: pair F1 above no pre-training in 2 of 5 seeds (equal in 1); CoNLL F1 above in 2; PR-AUC above in 3; pair F1 above logreg (87.5) in 0.

GraphSAGE, pre-trained on ECB + fine-tuned: pair F1 above no pre-training in 3 of 5 seeds (equal in 2); CoNLL F1 above in 3; PR-AUC above in 5; pair F1 above logreg (87.5) in 0.

## IDTE test

| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 92.4 ± 4.4 | 56.5 ± 8.9 | 69.8 ± 6.8 | 78.0 ± 5.6 | 68.9 ± 5.3 | 96.3 ± 0.4 | 88.8 ± 1.9 | 0.0 ± 0.0 |
| pre-trained on GVC only (zero-shot) | 55.1 ± 12.7 | 60.0 ± 14.6 | 56.4 ± 10.1 | 65.6 ± 12.6 | 54.8 ± 8.3 | 93.3 ± 1.4 | 83.3 ± 3.1 | 0.0 ± 0.0 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 79.1 ± 17.0 | 65.9 ± 9.7 | 70.2 ± 7.5 | 76.2 ± 4.7 | 67.9 ± 6.9 | 95.4 ± 1.9 | 88.2 ± 2.7 | 0.0 ± 0.0 |
| pre-trained on ECB only (zero-shot) | 43.7 ± 17.0 | 58.8 ± 17.2 | 48.1 ± 11.4 | 58.2 ± 15.2 | 50.4 ± 11.1 | 92.7 ± 2.1 | 81.6 ± 4.2 | 0.6 ± 1.3 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 92.8 ± 7.2 | 56.4 ± 3.2 | 70.1 ± 2.8 | 77.6 ± 5.0 | 70.1 ± 2.8 | 96.4 ± 0.3 | 89.2 ± 1.0 | 0.0 ± 0.0 |
| rule_tuned | 100.0 | 64.7 | 78.6 [58.8, 94.1] | 79.4 | 74.07 | 96.74 | 90.62 | 0 |
| logreg | 85.7 | 70.6 | 77.4 [56.0, 93.8] | 88.1 | 73.33 | 96.51 | 90.34 | 0 |

Per seed (pair F1 / CoNLL F1):

| Model | 13 | 42 | 73 | 101 | 2026 |
|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 61.5 / 86.22 | 71.4 / 89.71 | 69.2 / 88.9 | 80.0 / 91.21 | 66.7 / 88.02 |
| pre-trained on GVC only (zero-shot) | 61.5 / 84.94 | 38.9 / 77.88 | 61.5 / 84.31 | 63.2 / 85.0 | 57.1 / 84.52 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 75.0 / 89.38 | 60.5 / 83.8 | 69.0 / 88.7 | 80.0 / 91.21 | 66.7 / 88.02 |
| pre-trained on ECB only (zero-shot) | 51.2 / 82.05 | 30.0 / 74.76 | 54.1 / 84.34 | 45.2 / 81.43 | 60.0 / 85.49 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 71.4 / 89.71 | 69.0 / 88.78 | 69.2 / 88.9 | 74.1 / 90.61 | 66.7 / 88.02 |

GraphSAGE, pre-trained on GVC + fine-tuned: pair F1 above no pre-training in 1 of 5 seeds (equal in 2); CoNLL F1 above in 1; PR-AUC above in 0; pair F1 above logreg (77.4) in 1.

GraphSAGE, pre-trained on ECB + fine-tuned: pair F1 above no pre-training in 1 of 5 seeds (equal in 2); CoNLL F1 above in 1; PR-AUC above in 2; pair F1 above logreg (77.4) in 0.

## Cost

Whole run 462.4 s (pre-training, fine-tuning, baselines, bootstrap); peak memory of the process 988 MB. Python 3.11.18, torch 2.4.0 (CPU, 1 thread); Linux-6.12.72-linuxkit-aarch64-with-glibc2.36; Apple M4 (10 cores), Docker linux/aarch64, CPU only.
