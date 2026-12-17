# GraphSAGE with and without pre-training, with sentence embeddings, working-a v0.1

> **PROVISIONAL.** IDTE gold = current labels (Claude + manual, not independent).

Commit `52bd0afbcbe41191304a901137579b4a60d54d10`; seeds 13, 42, 73, 101, 2026. Same IDTE split, graph, metrics and bootstrap as `validation/gnn-working-a-v0.1/`. GraphSAGE without pre-training: not applicable (node features differ); compared with validation/gnn-pretrain-working-a-v0.1/pretrain_results.json.

Node features: the 82 rule-based features + a 384-dimensional sentence embedding of "trigger | sentence" from a frozen multilingual encoder (paraphrase-multilingual-MiniLM-L12-v2, mean pooling) = 466. Everything else as in the run without embeddings.

## Public datasets used for pre-training

| Dataset | Licence | Mentions (train / dev) | Candidate pairs train (same event) | Dev pairs | Edges kept | With location / agency / substance / quantity |
|---|---|---|---|---|---|---|
| Gun Violence Corpus (GVC) | CC BY 4.0 (github.com/cltl/GunViolenceCorpus) | 5313 / 977 | 60092 (19596) | 9613 | 33861 {'R1_same_document': 33861} | 0 / 0 / 150 / 0 |
| ECB+ | CC BY 3.0 (ECB+_LREC2014/LICENSEDATA.TXT) | 3808 / 1245 | 27347 (12725) | 8426 | 124483 {'R1_same_document': 29665, 'R2_same_place': 94818} | 3419 / 3082 / 47 / 28 |

Pre-training per seed (best epoch, public dev PR-AUC):

- Gun Violence Corpus (GVC): seed 13 epoch 288, PR-AUC 0.5017, 84.33 s; seed 42 epoch 283, PR-AUC 0.5083, 83.97 s; seed 73 epoch 291, PR-AUC 0.5001, 85.01 s; seed 101 epoch 237, PR-AUC 0.5039, 80.84 s; seed 2026 epoch 259, PR-AUC 0.4935, 83.83 s
- ECB+: seed 13 epoch 2, PR-AUC 0.6097, 20.72 s; seed 42 epoch 52, PR-AUC 0.5903, 45.45 s; seed 73 epoch 52, PR-AUC 0.6133, 45.19 s; seed 101 epoch 44, PR-AUC 0.6169, 38.12 s; seed 2026 epoch 47, PR-AUC 0.6039, 37.51 s

## IDTE dev

| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 80.7 ± 11.3 | 70.6 ± 10.2 | 74.9 ± 9.0 | 74.8 ± 7.9 | 76.0 ± 7.7 | 96.8 ± 0.9 | 91.2 ± 2.8 | 1.0 ± 0.0 |
| pre-trained on GVC only (zero-shot) | 37.2 ± 14.8 | 71.8 ± 28.0 | 43.3 ± 3.5 | 41.7 ± 4.5 | 48.1 ± 5.0 | 90.5 ± 2.9 | 80.1 ± 1.9 | 2.0 ± 0.0 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 59.0 ± 10.9 | 63.6 ± 17.8 | 58.6 ± 2.6 | 56.8 ± 3.7 | 59.4 ± 3.5 | 94.1 ± 0.8 | 85.0 ± 1.1 | 1.0 ± 0.0 |
| pre-trained on ECB only (zero-shot) | 80.3 ± 17.3 | 67.1 ± 10.7 | 71.1 ± 5.2 | 74.3 ± 7.0 | 71.0 ± 3.5 | 96.1 ± 1.1 | 89.4 ± 1.5 | 1.2 ± 0.4 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 88.6 ± 15.9 | 69.4 ± 11.3 | 76.2 ± 5.1 | 80.3 ± 4.9 | 75.5 ± 3.8 | 96.8 ± 0.6 | 91.1 ± 1.4 | 1.2 ± 0.4 |
| rule_tuned | 86.7 | 76.5 | 81.2 [75.7, 100.0] | 91.2 | 82.76 | 97.8 | 93.72 | 1 |
| logreg | 93.3 | 82.4 | 87.5 [83.8, 100.0] | 94.8 | 83.87 | 97.83 | 94.06 | 2 |

Per seed (pair F1 / CoNLL F1):

| Model | 13 | 42 | 73 | 101 | 2026 |
|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 72.7 / 91.76 | 86.7 / 94.81 | 62.1 / 87.07 | 78.8 / 91.75 | 74.3 / 90.82 |
| pre-trained on GVC only (zero-shot) | 47.1 / 82.22 | 40.0 / 79.11 | 39.0 / 77.35 | 44.9 / 81.0 | 45.3 / 80.67 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 55.2 / 84.46 | 58.8 / 83.95 | 59.6 / 84.64 | 62.2 / 86.88 | 57.1 / 85.26 |
| pre-trained on ECB only (zero-shot) | 63.4 / 86.87 | 69.2 / 89.93 | 76.5 / 90.0 | 71.4 / 90.62 | 75.0 / 89.53 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 73.7 / 90.48 | 69.2 / 89.93 | 76.5 / 90.0 | 82.8 / 93.3 | 78.6 / 91.67 |

GraphSAGE, pre-trained on GVC + fine-tuned: pair F1 above no pre-training in 0 of 5 seeds (equal in 0); CoNLL F1 above in 0; PR-AUC above in 0; pair F1 above logreg (87.5) in 0.

GraphSAGE, pre-trained on ECB + fine-tuned: pair F1 above no pre-training in 4 of 5 seeds (equal in 0); CoNLL F1 above in 3; PR-AUC above in 4; pair F1 above logreg (87.5) in 0.

## IDTE test

| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 84.0 ± 8.2 | 51.8 ± 7.6 | 63.6 ± 6.1 | 67.3 ± 2.1 | 64.5 ± 5.0 | 95.9 ± 0.5 | 87.2 ± 1.8 | 0.0 ± 0.0 |
| pre-trained on GVC only (zero-shot) | 26.7 ± 6.7 | 65.9 ± 14.7 | 37.0 ± 5.1 | 38.9 ± 3.0 | 42.7 ± 3.6 | 89.5 ± 1.8 | 78.0 ± 1.5 | 1.8 ± 0.8 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 69.9 ± 19.4 | 62.3 ± 8.9 | 63.6 ± 6.2 | 72.1 ± 2.6 | 63.5 ± 5.6 | 94.9 ± 1.8 | 86.6 ± 2.3 | 0.0 ± 0.0 |
| pre-trained on ECB only (zero-shot) | 54.5 ± 16.1 | 55.3 ± 6.7 | 54.1 ± 9.7 | 59.6 ± 11.4 | 55.4 ± 7.5 | 93.8 ± 1.7 | 83.7 ± 2.9 | 0.0 ± 0.0 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 63.3 ± 9.2 | 58.8 ± 5.9 | 60.5 ± 4.9 | 66.2 ± 6.2 | 61.4 ± 4.3 | 95.0 ± 1.0 | 85.9 ± 1.7 | 0.0 ± 0.0 |
| rule_tuned | 100.0 | 64.7 | 78.6 [58.8, 94.1] | 79.4 | 74.07 | 96.74 | 90.62 | 0 |
| logreg | 85.7 | 70.6 | 77.4 [56.0, 93.8] | 88.1 | 73.33 | 96.51 | 90.34 | 0 |

Per seed (pair F1 / CoNLL F1):

| Model | 13 | 42 | 73 | 101 | 2026 |
|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 64.5 / 87.1 | 59.3 / 86.14 | 56.0 / 85.15 | 71.4 / 89.71 | 66.7 / 88.02 |
| pre-trained on GVC only (zero-shot) | 34.9 / 78.11 | 43.9 / 79.41 | 33.3 / 77.47 | 32.1 / 75.84 | 40.7 / 79.33 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 71.0 / 87.91 | 64.3 / 88.09 | 54.5 / 83.87 | 61.5 / 84.35 | 66.7 / 88.9 |
| pre-trained on ECB only (zero-shot) | 48.8 / 81.02 | 62.1 / 87.13 | 44.4 / 81.21 | 66.7 / 86.4 | 48.6 / 82.72 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 58.1 / 85.49 | 64.5 / 87.93 | 55.0 / 83.59 | 66.7 / 87.18 | 58.1 / 85.48 |

GraphSAGE, pre-trained on GVC + fine-tuned: pair F1 above no pre-training in 2 of 5 seeds (equal in 1); CoNLL F1 above in 3; PR-AUC above in 4; pair F1 above logreg (77.4) in 0.

GraphSAGE, pre-trained on ECB + fine-tuned: pair F1 above no pre-training in 1 of 5 seeds (equal in 0); CoNLL F1 above in 1; PR-AUC above in 3; pair F1 above logreg (77.4) in 0.

## With and without sentence embeddings

Without: `validation/gnn-pretrain-working-a-v0.1/pretrain_results.json`.

| Model | Test pair F1 without | with | Test PR-AUC without | with | Dev pair F1 without | with |
|---|---|---|---|---|---|---|
| GraphSAGE, no pre-training | 69.8 ± 6.8 | 63.6 ± 6.1 | 78.0 ± 5.6 | 67.3 ± 2.1 | 81.4 ± 4.0 | 74.9 ± 9.0 |
| pre-trained on GVC only (zero-shot) | 56.4 ± 10.1 | 37.0 ± 5.1 | 65.6 ± 12.6 | 38.9 ± 3.0 | 73.6 ± 3.3 | 43.3 ± 3.5 |
| GraphSAGE, pre-trained on GVC + fine-tuned | 70.2 ± 7.5 | 63.6 ± 6.2 | 76.2 ± 4.7 | 72.1 ± 2.6 | 81.6 ± 5.9 | 58.6 ± 2.6 |
| pre-trained on ECB only (zero-shot) | 48.1 ± 11.4 | 54.1 ± 9.7 | 58.2 ± 15.2 | 59.6 ± 11.4 | 69.6 ± 9.6 | 71.1 ± 5.2 |
| GraphSAGE, pre-trained on ECB + fine-tuned | 70.1 ± 2.8 | 60.5 ± 4.9 | 77.6 ± 5.0 | 66.2 ± 6.2 | 83.6 ± 2.9 | 76.2 ± 5.1 |

Seeds where pair F1 is higher with embeddings (test / dev):

- GraphSAGE, no pre-training: 1 / 2 of 5
- pre-trained on GVC only (zero-shot): 1 / 0 of 5
- GraphSAGE, pre-trained on GVC + fine-tuned: 1 / 0 of 5
- pre-trained on ECB only (zero-shot): 2 / 3 of 5
- GraphSAGE, pre-trained on ECB + fine-tuned: 0 / 0 of 5

## Cost

Whole run 795.8 s (pre-training, fine-tuning, baselines, bootstrap); peak memory of the process 1263 MB. Python 3.11.18, torch 2.4.0 (CPU, 1 thread); Linux-6.12.72-linuxkit-aarch64-with-glibc2.36; Apple M4 (10 cores), Docker linux/aarch64, CPU only.
