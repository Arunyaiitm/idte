# Pre-trained text model (ECB+ -> IDTE), working-a v0.1

> **PROVISIONAL.** IDTE gold = current labels (Claude + manual, not independent).

Commit `30283818a017e7b1d7691981d14557a59c1b0cee` (with uncommitted changes); seeds 13, 42, 73, 101, 2026. Same IDTE split, metrics, dev threshold and bootstrap as `validation/gnn-working-a-v0.1/`. Baselines: pair F1 and CoNLL F1 of rule_default, rule_tuned, logreg on dev and test equal validation/baselines-working-a-v0.1/baseline_results.json.

Encoder `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0, revision `e8f8c21`), input "trigger | sentence" of both mentions (max 128 tokens) + the 13 pair features; word embeddings frozen.

ECB+ pre-training (CC BY 3.0 (ECB+_LREC2014/LICENSEDATA.TXT)): 27347 train pairs (12725 same event), 1 epoch, seed 13, 11298.0 s. ECB+ dev PR-AUC 0.5329 (chance 0.4161).

## IDTE dev

| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|
| Text model, no pre-training on event data | 52.9 ± 19.6 | 69.4 ± 17.3 | 55.7 ± 1.8 | 53.5 ± 3.2 | 58.0 ± 1.3 | 93.5 ± 1.2 | 84.3 ± 0.7 | 1.0 ± 0.0 |
| Text model, pre-trained on ECB+ only (zero-shot) | 32.6 ± 0.0 | 82.4 ± 0.0 | 46.7 ± 0.0 | 40.6 ± 0.0 | 45.6 ± 0.0 | 88.4 ± 0.0 | 78.7 ± 0.0 | 2.0 ± 0.0 |
| Text model, pre-trained on ECB+ + fine-tuned | 81.9 ± 10.1 | 75.3 ± 4.9 | 78.2 ± 5.9 | 81.6 ± 3.4 | 79.9 ± 4.8 | 97.2 ± 0.7 | 92.7 ± 1.8 | 1.0 ± 0.0 |
| GraphSAGE, no pre-training (from `validation/gnn-working-a-v0.1/gnn_results.json`) | 87.8 ± 9.7 | 76.5 ± 4.2 | 81.4 ± 4.0 | 84.4 ± 4.0 | 80.6 ± 3.8 | 97.4 ± 0.5 | 92.9 ± 1.4 | 1.0 ± 0.0 |
| GraphSAGE, pre-trained on ECB+ + fine-tuned (from `validation/gnn-pretrain-working-a-v0.1/pretrain_results.json`) | 90.9 ± 7.0 | 77.7 ± 2.6 | 83.6 ± 2.9 | 85.9 ± 4.3 | 82.5 ± 3.1 | 97.6 ± 0.5 | 93.6 ± 1.1 | 1.0 ± 0.0 |
| rule_tuned | 86.7 | 76.5 | 81.2 [75.7, 100.0] | 91.2 | 82.76 | 97.8 | 93.72 | 1 |
| logreg | 93.3 | 82.4 | 87.5 [83.8, 100.0] | 94.8 | 83.87 | 97.83 | 94.06 | 2 |

Per seed (pair F1 / CoNLL F1, best epoch):

| Model | 13 | 42 | 73 | 101 | 2026 |
|---|---|---|---|---|---|
| Text model, no pre-training on event data | 57.1 / 85.02 (ep 3) | 57.8 / 83.86 (ep 1) | 53.3 / 83.86 (ep 2) | 56.0 / 85.05 (ep 1) | 54.5 / 83.65 (ep 1) |
| Text model, pre-trained on ECB+ only (zero-shot) | 46.7 / 78.71 |
| Text model, pre-trained on ECB+ + fine-tuned | 87.5 / 95.14 (ep 1) | 76.5 / 92.19 (ep 2) | 72.7 / 90.9 (ep 2) | 74.3 / 91.3 (ep 2) | 80.0 / 93.72 (ep 1) |

Pre-trained + fine-tuned vs no pre-training: pair F1 higher in 5 of 5 seeds, PR-AUC higher in 5; pair F1 above logreg (87.5) in 0.

## IDTE test

| Model | Pair P | Pair R | Pair F1 | PR-AUC | MUC | LEA | CoNLL F1 | Hindi–English TP |
|---|---|---|---|---|---|---|---|---|
| Text model, no pre-training on event data | 61.7 ± 22.3 | 67.1 ± 13.5 | 61.0 ± 5.9 | 74.2 ± 8.5 | 60.3 ± 6.2 | 94.4 ± 1.2 | 85.4 ± 2.3 | 0.8 ± 0.8 |
| Text model, pre-trained on ECB+ only (zero-shot) | 20.0 ± 0.0 | 64.7 ± 0.0 | 30.6 ± 0.0 | 20.1 ± 0.0 | 43.6 ± 0.0 | 88.8 ± 0.0 | 78.0 ± 0.0 | 2.0 ± 0.0 |
| Text model, pre-trained on ECB+ + fine-tuned | 83.6 ± 4.8 | 58.8 ± 5.9 | 68.9 ± 4.2 | 73.8 ± 4.1 | 68.0 ± 3.4 | 96.0 ± 0.3 | 88.4 ± 1.2 | 0.0 ± 0.0 |
| GraphSAGE, no pre-training (from `validation/gnn-working-a-v0.1/gnn_results.json`) | 92.4 ± 4.4 | 56.5 ± 8.9 | 69.8 ± 6.8 | 78.0 ± 5.6 | 68.9 ± 5.3 | 96.3 ± 0.4 | 88.8 ± 1.9 | 0.0 ± 0.0 |
| GraphSAGE, pre-trained on ECB+ + fine-tuned (from `validation/gnn-pretrain-working-a-v0.1/pretrain_results.json`) | 92.8 ± 7.2 | 56.4 ± 3.2 | 70.1 ± 2.8 | 77.6 ± 5.0 | 70.1 ± 2.8 | 96.4 ± 0.3 | 89.2 ± 1.0 | 0.0 ± 0.0 |
| rule_tuned | 100.0 | 64.7 | 78.6 [58.8, 94.1] | 79.4 | 74.07 | 96.74 | 90.62 | 0 |
| logreg | 85.7 | 70.6 | 77.4 [56.0, 93.8] | 88.1 | 73.33 | 96.51 | 90.34 | 0 |

Per seed (pair F1 / CoNLL F1, best epoch):

| Model | 13 | 42 | 73 | 101 | 2026 |
|---|---|---|---|---|---|
| Text model, no pre-training on event data | 61.1 / 84.38 (ep 3) | 52.4 / 82.6 (ep 1) | 68.3 / 87.6 (ep 2) | 64.0 / 88.04 (ep 1) | 59.1 / 84.6 (ep 1) |
| Text model, pre-trained on ECB+ only (zero-shot) | 30.6 / 77.96 |
| Text model, pre-trained on ECB+ + fine-tuned | 66.7 / 87.91 (ep 1) | 64.3 / 87.12 (ep 2) | 73.3 / 90.34 (ep 2) | 73.3 / 88.79 (ep 2) | 66.7 / 88.02 (ep 1) |

Pre-trained + fine-tuned vs no pre-training: pair F1 higher in 5 of 5 seeds, PR-AUC higher in 2; pair F1 above logreg (77.4) in 0.

## Cost

Whole run 18468.3 s; peak memory 4880 MB. Python 3.11.18, torch 2.4.0, transformers 4.44.0 (CPU, 10 threads); Linux-6.12.72-linuxkit-aarch64-with-glibc2.36; Apple M4 (10 cores), Docker linux/aarch64, CPU only.
