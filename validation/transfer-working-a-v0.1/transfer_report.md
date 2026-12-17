# Transfer, overfitting and ECB+ test study (Issue #10)

Run 2026-12-13, commit `00bcef251141df388c6e5e013b7d2da1fdefae47`. IDTE labels: **current** (PROVISIONAL). Code: `scripts/run_transfer_study.py`.

## A. Logistic regression with and without public data and embeddings (IDTE)

13 rule-based pair features, or + 1 embedding feature (cosine of the two mentions' MiniLM embeddings). Threshold tuned on IDTE dev; test scored once. Pair F1 with 95% bootstrap interval.

| Model | Train PR-AUC | Dev F1 | Test pair F1 [95%] | Test PR-AUC | Test CoNLL |
|---|---|---|---|---|---|
| LR, IDTE only, threshold 0.5 (committed baseline) | 92.0 | 87.5 | 77.4 [56.0, 93.8] | 88.1 | 90.3 |
| Logistic regression, IDTE only | 92.0 | 88.2 | 81.2 [62.1, 96.0] | 88.1 | 91.8 |
| LR, trained on ECB+ only | 83.0 | 78.8 | 50.0 [27.6, 76.9] | 61.0 | 82.8 |
| LR, ECB+ and IDTE together | 90.3 | 97.0 | 77.4 [60.0, 94.1] | 91.0 | 91.2 |
| LR, pre-trained on ECB+, fine-tuned on IDTE | 92.0 | 88.2 | 77.4 [56.0, 93.8] | 88.2 | 90.3 |
| LR, trained on GVC only | 78.0 | 57.9 | 31.6 [15.4, 57.1] | 47.2 | 75.4 |
| LR, GVC and IDTE together | 91.4 | 94.1 | 72.7 [52.6, 93.3] | 88.6 | 89.4 |
| LR, pre-trained on GVC, fine-tuned on IDTE | 92.0 | 88.2 | 81.2 [62.1, 96.0] | 88.1 | 91.8 |
| Logistic regression, IDTE only + embedding | 92.6 | 86.7 | 73.3 [54.5, 88.9] | 89.9 | 90.3 |
| LR, trained on ECB+ only + embedding | 80.1 | 82.4 | 51.4 [25.0, 75.7] | 61.0 | 83.4 |
| LR, ECB+ and IDTE together + embedding | 91.2 | 93.8 | 82.8 [64.3, 94.7] | 91.2 | 92.2 |
| LR, pre-trained on ECB+, fine-tuned on IDTE + embedding | 92.6 | 88.2 | 75.0 [52.6, 90.3] | 89.9 | 89.5 |
| LR, trained on GVC only + embedding | 49.9 | 72.2 | 41.9 [25.4, 69.0] | 35.2 | 79.4 |
| LR, GVC and IDTE together + embedding | 92.0 | 91.4 | 81.2 [66.7, 94.1] | 90.0 | 91.7 |
| LR, pre-trained on GVC, fine-tuned on IDTE + embedding | 92.6 | 88.2 | 75.0 [52.6, 90.3] | 89.7 | 89.5 |

## B. Overfitting

### Train vs dev vs test, every IDTE model

Pair F1 at each model's dev threshold; PR-AUC is threshold-free. A large train–test gap means overfitting.

| Model | Seeds | Train F1 | Train PR-AUC | Dev F1 | Test F1 | Test PR-AUC |
|---|---|---|---|---|---|---|
| Logistic regression, IDTE only | 1 | 87.6 | 92.0 | 88.2 | 81.2 | 88.1 |
| LR, trained on ECB+ only | 1 | 72.0 | 83.0 | 78.8 | 50.0 | 61.0 |
| LR, ECB+ and IDTE together | 1 | 81.8 | 90.3 | 97.0 | 77.4 | 91.0 |
| LR, pre-trained on ECB+, fine-tuned on IDTE | 1 | 87.5 | 92.0 | 88.2 | 77.4 | 88.2 |
| LR, trained on GVC only | 1 | 64.7 | 78.0 | 57.9 | 31.6 | 47.2 |
| LR, GVC and IDTE together | 1 | 84.4 | 91.4 | 94.1 | 72.7 | 88.6 |
| LR, pre-trained on GVC, fine-tuned on IDTE | 1 | 87.6 | 92.0 | 88.2 | 81.2 | 88.1 |
| Logistic regression, IDTE only + embedding | 1 | 84.8 | 92.6 | 86.7 | 73.3 | 89.9 |
| LR, trained on ECB+ only + embedding | 1 | 68.1 | 80.1 | 82.4 | 51.4 | 61.0 |
| LR, ECB+ and IDTE together + embedding | 1 | 82.5 | 91.2 | 93.8 | 82.8 | 91.2 |
| LR, pre-trained on ECB+, fine-tuned on IDTE + embedding | 1 | 87.3 | 92.6 | 88.2 | 75.0 | 89.9 |
| LR, trained on GVC only + embedding | 1 | 62.7 | 49.9 | 72.2 | 41.9 | 35.2 |
| LR, GVC and IDTE together + embedding | 1 | 85.3 | 92.0 | 91.4 | 81.2 | 90.0 |
| LR, pre-trained on GVC, fine-tuned on IDTE + embedding | 1 | 87.3 | 92.6 | 88.2 | 75.0 | 89.7 |
| Rule score, threshold tuned on IDTE train | 1 | 82.9 | 85.7 | 81.2 | 78.6 | 79.4 |
| GraphSAGE, IDTE only | 5 | 83.8 | 90.7 | 81.4 | 69.8 ± 6.8 | 78.0 |
| GraphSAGE, GVC only | 5 | 73.6 | 80.9 | 73.6 | 56.4 ± 10.1 | 65.6 |
| GraphSAGE, pre-trained on GVC, fine-tuned on IDTE | 5 | 78.8 | 89.3 | 81.6 | 70.2 ± 7.5 | 76.2 |
| GraphSAGE, ECB+ only | 5 | 69.4 | 73.3 | 69.6 | 48.1 ± 11.4 | 58.2 |
| GraphSAGE, pre-trained on ECB+, fine-tuned on IDTE | 5 | 84.7 | 90.6 | 83.6 | 70.1 ± 2.8 | 77.6 |
| GraphSAGE, GVC only + embedding | 5 | 36.9 | 30.1 | 43.3 | 37.0 ± 5.1 | 38.9 |
| GraphSAGE, pre-trained on GVC, fine-tuned on IDTE + embedding | 5 | 93.4 | 98.5 | 58.6 | 63.6 ± 6.2 | 72.1 |
| GraphSAGE, ECB+ only + embedding | 5 | 76.1 | 80.0 | 71.1 | 54.1 ± 9.7 | 59.6 |
| GraphSAGE, pre-trained on ECB+, fine-tuned on IDTE + embedding | 5 | 81.1 | 88.9 | 76.2 | 60.5 ± 4.9 | 66.2 |
| Text model, IDTE only | 5 | 80.6 | 92.9 | 55.7 | 61.0 ± 5.9 | 74.2 |
| Text model, pre-trained on ECB+, fine-tuned on IDTE | 5 | 88.5 | 93.7 | 78.2 | 68.9 ± 4.2 | 73.8 |

### Logistic regression over the regularisation strength C (IDTE only, 13 features)

Smaller C = stronger regularisation. C = 1 is the setting used everywhere else.

| C | Train PR-AUC | Dev PR-AUC | Test PR-AUC | Train F1 | Dev F1 | Test F1 | Largest weight |
|---|---|---|---|---|---|---|---|
| 0.001 | 91.0 | 89.8 | 81.7 | 86.4 | 86.7 | 73.3 | 0.103 |
| 0.01 | 91.6 | 88.9 | 84.1 | 83.8 | 83.9 | 73.3 | 0.35 |
| 0.1 | 92.1 | 94.2 | 87.9 | 87.2 | 87.5 | 77.4 | 0.909 |
| 1 | 92.0 | 94.8 | 88.1 | 87.6 | 88.2 | 81.2 | 1.396 |
| 10 | 92.0 | 95.1 | 88.0 | 87.9 | 90.9 | 77.4 | 1.517 |
| 100 | 92.0 | 95.1 | 88.1 | 88.3 | 90.9 | 77.4 | 1.531 |

### Learning curve (13 features; mean ± sd over 20 draws of train components)

| Train share | Train pairs | IDTE only: dev PR-AUC | test PR-AUC | ECB+ → IDTE: dev PR-AUC | test PR-AUC |
|---|---|---|---|---|---|
| 25% | 99.3 ± 43.2 | 84.8 ± 10.2 | 82.5 ± 5.2 | 86.1 ± 9.5 | 81.3 ± 6.1 |
| 50% | 198.0 ± 50.4 | 91.8 ± 3.4 | 86.2 ± 2.9 | 91.7 ± 3.4 | 86.0 ± 2.7 |
| 75% | 303.2 ± 37.4 | 94.5 ± 1.8 | 88.4 ± 1.9 | 94.5 ± 1.7 | 88.4 ± 1.9 |
| 100% | 404.0 | 94.8 | 88.1 | 94.8 | 88.2 |

## C. Every model on the ECB+ test set

ECB+ test: 5,561 lemma-heuristic candidate pairs (3,506 same event); 3,388 same-event pairs are not candidates and count as false negatives, so no model can exceed 50.9% pair recall. Threshold per model tuned on ECB+ dev. Mean ± sd over seeds where a model has several.

| Model | Trained on | Seeds | Pair P | Pair R | Pair F1 | PR-AUC | CoNLL F1 |
|---|---|---|---|---|---|---|---|
| Reference: link every candidate (lemma heuristic) | lemma heuristic alone: every candidate linked | 1 | 63.0 | 50.9 | 56.3 | 63.0 | 76.3 |
| GraphSAGE, GVC only + embedding | pretrained_gvc_emb | 5 | 63.2 | 49.8 | 55.7 ± 0.4 | 69.3 ± 1.0 | 76.3 ± 0.1 |
| Text model, IDTE only | text_ce | 5 | 62.8 | 49.4 | 55.2 ± 2.4 | 62.3 ± 0.5 | 76.3 ± 0.0 |
| LR, trained on GVC only | gvc_only | 1 | 63.4 | 48.5 | 55.0 | 69.9 | 76.5 |
| Rule score (no training) | none (rules) | 1 | 63.7 | 47.3 | 54.3 | 67.4 | 76.3 |
| GraphSAGE, IDTE only | graphsage | 5 | 63.5 | 47.2 | 54.2 ± 0.7 | 66.1 ± 0.5 | 76.6 ± 0.1 |
| GraphSAGE, pre-trained on GVC, fine-tuned on IDTE + embedding | graphsage_pt_gvc_emb | 5 | 63.3 | 47.4 | 54.2 ± 1.2 | 66.9 ± 1.1 | 76.3 ± 0.1 |
| GraphSAGE, pre-trained on ECB+, fine-tuned on IDTE | graphsage_pt_ecb | 5 | 64.1 | 46.7 | 54.0 ± 1.2 | 66.2 ± 0.5 | 76.5 ± 0.3 |
| LR, GVC and IDTE together | gvc+idte | 1 | 64.1 | 45.8 | 53.4 | 67.3 | 76.3 |
| LR, ECB+ and IDTE together | ecb+idte | 1 | 64.1 | 45.6 | 53.3 | 67.9 | 76.7 |
| GraphSAGE, pre-trained on GVC, fine-tuned on IDTE | graphsage_pt_gvc | 5 | 63.8 | 45.3 | 53.0 ± 1.1 | 67.0 ± 0.5 | 76.5 ± 0.3 |
| LR, trained on ECB+ only | ecb_only | 1 | 64.7 | 44.6 | 52.8 | 68.2 | 76.9 |
| GraphSAGE, ECB+ only | pretrained_ecb | 5 | 64.8 | 44.7 | 52.8 ± 2.4 | 67.2 ± 0.7 | 76.7 ± 0.4 |
| GraphSAGE, ECB+ only + embedding | pretrained_ecb_emb | 5 | 64.4 | 44.7 | 52.7 ± 2.4 | 66.6 ± 1.4 | 76.3 ± 0.2 |
| LR, trained on GVC only + embedding | gvc_only | 1 | 65.9 | 43.8 | 52.6 | 74.0 | 77.7 |
| LR, trained on ECB+ only + embedding | ecb_only | 1 | 66.8 | 42.8 | 52.2 | 69.5 | 77.1 |
| LR, GVC and IDTE together + embedding | gvc+idte | 1 | 65.1 | 43.6 | 52.2 | 69.1 | 76.9 |
| GraphSAGE, GVC only | pretrained_gvc | 5 | 64.2 | 44.0 | 52.2 ± 0.9 | 68.2 ± 0.6 | 76.7 ± 0.4 |
| LR, pre-trained on GVC, fine-tuned on IDTE + embedding | gvc->idte | 1 | 66.0 | 42.5 | 51.8 | 69.2 | 77.8 |
| Logistic regression, IDTE only + embedding | idte | 1 | 66.1 | 42.2 | 51.5 | 69.1 | 77.8 |
| LR, pre-trained on ECB+, fine-tuned on IDTE + embedding | ecb->idte | 1 | 66.1 | 42.1 | 51.5 | 69.2 | 77.9 |
| Logistic regression, IDTE only | idte | 1 | 64.6 | 42.5 | 51.3 | 66.8 | 76.7 |
| LR, pre-trained on GVC, fine-tuned on IDTE | gvc->idte | 1 | 64.6 | 42.6 | 51.3 | 66.9 | 76.7 |
| LR, pre-trained on ECB+, fine-tuned on IDTE | ecb->idte | 1 | 64.7 | 42.4 | 51.2 | 67.0 | 76.8 |
| GraphSAGE, pre-trained on ECB+, fine-tuned on IDTE + embedding | graphsage_pt_ecb_emb | 5 | 64.4 | 42.5 | 51.1 ± 2.2 | 66.0 ± 2.0 | 76.3 ± 0.2 |
| LR, ECB+ and IDTE together + embedding | ecb+idte | 1 | 67.5 | 39.8 | 50.1 | 69.7 | 78.0 |
| Text model, ECB+ only | ecb (seed 13) | 1 | 68.5 | 38.8 | 49.5 | 65.7 | 78.5 |
| Text model, pre-trained on ECB+, fine-tuned on IDTE | text_ce_pt_ecb | 5 | 67.3 | 39.0 | 49.4 ± 1.2 | 68.2 ± 0.7 | 78.4 ± 0.2 |
| Reference: no links | no links: every mention a singleton | 1 | 0.0 | 0.0 | 0.0 | 63.0 | 38.8 |

## D. Text models re-trained (checkpoints were not saved)

| Model | Seed | IDTE test F1 now | Committed |
|---|---|---|---|
| text_ce | 13 | 61.1 | 61.1 |
| text_ce | 42 | 52.4 | 52.4 |
| text_ce | 73 | 68.3 | 68.3 |
| text_ce | 101 | 64.0 | 64.0 |
| text_ce | 2026 | 59.1 | 59.1 |
| text_ce_pt_ecb | 13 | 66.7 | 66.7 |
| text_ce_pt_ecb | 42 | 64.3 | 64.3 |
| text_ce_pt_ecb | 73 | 73.3 | 73.3 |
| text_ce_pt_ecb | 101 | 73.3 | 73.3 |
| text_ce_pt_ecb | 2026 | 66.7 | 66.7 |

