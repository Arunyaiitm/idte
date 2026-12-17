# Results so far

All measured results of the project in one place, in pipeline order. Each table says where its
numbers come from: a committed file under `validation/` or `benchmarks/`, which the README of
that step explains. Nothing here is estimated by hand.

Back to the [repository README](README.md). Status and next steps: [HANDOVER.md](HANDOVER.md).
Facts for the paper: [PAPER_NOTES.md](PAPER_NOTES.md).

Last updated: 2026-12-16.

## Contents

1. [Source data](#1-source-data)
2. [Text extraction and articles](#2-text-extraction-and-articles)
3. [Routing](#3-routing)
4. [Event extraction and automatic checks](#4-event-extraction-and-automatic-checks)
5. [Event coreference](#5-event-coreference)
6. [Release v0.1 in numbers](#6-release-v01-in-numbers)
7. [Leakage-free splits](#7-leakage-free-splits)
8. [RDF / JSON-LD export](#8-rdf--json-ld-export)
9. [Baselines on the fixed split](#9-baselines-on-the-fixed-split)
10. [GraphSAGE edge classifier (Issue #10)](#10-graphsage-edge-classifier-issue-10)
11. [ECB+ reproduction (Issue #8)](#11-ecb-reproduction-issue-8)
12. [Tests](#12-tests)
13. [Independent annotation (Issue #9)](#13-independent-annotation-issue-9)
14. [Not yet measured](#14-not-yet-measured)

---

## 1. Source data

| | |
|---|---|
| NCB news bulletins | 79 PDFs, 2026-06-28 to 2026-09-16 (about 11 weeks) |
| Pages | 5,558 (44 to 109 per bulletin, median 67) |
| Languages | Hindi and English clippings, each with the article's source URL |
| News websites in release v0.1 | 139; largest: Dainik Bhaskar 377 articles, Amar Ujala 95, Times of India 76 |

Documented in [scripts/README.md](scripts/README.md).

## 2. Text extraction and articles

| | |
|---|---|
| Engine | PyMuPDF. pypdf garbled the Hindi in 1,155 of 1,603 Hindi articles; PyMuPDF in none |
| Pages normalised | 1,649 of 5,558 pages had repeated Devanagari signs; 19,740 runs collapsed. The native text is kept unchanged in a separate field |
| Unreadable pages | 67 bulletin index pages in a legacy Mangal encoding; no article is on them |
| Articles | **3,339** (pages split at the source URL printed with every clipping) |

Documented in [scripts/README.md](scripts/README.md) and [README_oneke.md](README_oneke.md#stage-2--article-segmentation).

## 3. Routing

Headline keyword rules (`config/routing_rules.yaml`, version 2):

| Set | Articles | Rule |
|---|---|---|
| Working A | **1,124** | headline names a drug, an enforcement action and a quantity |
| Working B | 1,102 | drug and action, no quantity |
| Issue set | 1,113 | everything else (court cases, policy news, roundups, articles over 6,000 characters), kept for manual study |

Documented in [README_oneke.md](README_oneke.md#stage-2b--routing-working-set-and-issue-set).
The 49-article routing review sample has not been checked by hand.

## 4. Event extraction and automatic checks

OneKE at commit `55f701a` with `qwen2.5:7b-instruct` run locally through Ollama (temperature 0.2).
Five event types: `drug_seizure`, `drug_trafficking`, `arrest`, `drug_cultivation`, `liquor_seizure`.

| Run | Schema | Articles | Mentions | Failed articles | Articles passing checks | Mentions accepted | Bundle |
|---|---|---|---|---|---|---|---|
| `working-a-50` | v2 | 50 random Working A (seed 13) | 121 | 0 | 47 / 50 | 113 / 121 | [link](validation/working-a-50/) |
| `liquor-20` | v3 | 20 articles about liquor | 111 | 0 | 19 / 20 | 103 / 111 | [link](validation/liquor-20/) |
| `working-a-full` | v3 | all 1,124 Working A | 3,139 | 0 | **1,013 / 1,124** | **2,781 / 3,139** | [link](validation/working-a-full/) |
| `working-b-full` | v3 | all 1,102 Working B | 3,799 | 1 | 1,091 / 1,102 | 3,449 / 3,799 | [link](validation/working-b-full/) |

Check results on `working-a-full` ([check_report.json](validation/working-a-full/check_report.json)):
- mentions rejected: 99 seizures without quantity, 33 without evidence sentence, 30 seizures
  without substance, 18 with empty arguments;
- articles to the issue set: 108 headline quantity not matched by any seizure (5% tolerance),
  3 with no mention;
- 18 mentions relabelled `drug_seizure` → `liquor_seizure`. On `liquor-20` the model labelled
  liquor correctly only 10 of 31 times, which is why the check relabels.

Hand checks: 12 passed articles of `working-a-50` read by hand were all correct; the 3 flagged
ones were real model errors. Extraction accuracy on the full run is **not yet measured**.
Speed: about 26 s per article on a laptop (working-a-50); the full Working A run took about
8 to 10 hours.

Documented in [README_oneke.md](README_oneke.md) and [validation/README.md](validation/README.md).

## 5. Event coreference

Release v0.1 = `working-a-full` + `liquor-20`. Full report:
[validation/coreference-working-a/coreference_report.md](validation/coreference-working-a/coreference_report.md).

| | |
|---|---|
| Mentions | 2,868 |
| Pairs compared | 179,291 |
| Blocked: conflict / same article / < 2 shared signals | 108,446 / 733 / 69,531 |
| Candidate pairs | **581** |
| Final labels | 147 SAME_EVENT, 427 DIFFERENT_EVENT, 7 UNCERTAIN |
| Label source | manual 185, Claude 396 (Claude labelled only DIFFERENT_EVENT); plus 15 blocked pairs checked by a person |
| Events | **2,756**: 2,658 single, 90 of 2, 7 of 3, 1 of 9; 49 join different articles |
| Rule score vs final labels | precision 111/130 = 85%, recall 111/147 = 76% |
| Links missed by the rule score | 36: 30 with no shared place word, 34 with little shared text, 15 Hindi–English |
| Person vs Claude's first label | 173 / 185 agree |

Documented in [README_coreference.md](README_coreference.md).

## 6. Release v0.1 in numbers

From [validation/splits-working-a-v0.1/split_report.json](validation/splits-working-a-v0.1/split_report.json):

| Event type | Mentions |
|---|---|
| drug_seizure | 1,531 |
| arrest | 1,147 |
| drug_trafficking | 136 |
| liquor_seizure | 36 |
| drug_cultivation | 16 |
| other (case registration, case filed) | 2 |
| **total** | **2,868** |

| Language | Mentions |
|---|---|
| Hindi | 1,622 |
| English | 1,246 |

1,028 articles from 77 bulletins contribute mentions. 1,546 mentions have an amount normalised to
grams, litres or items.

## 7. Leakage-free splits

Connected groups of mentions (same article, candidate pair, annotated blocked pair or any labelled
pair) go whole into one split: 613 groups, the largest with 281 mentions. Leakage checks: 0
articles, 0 pairs and 0 clusters cross splits.

| | Mentions | Articles | Events | Multi-mention | Cross-article | Candidate pairs (SAME / DIFF / UNC) |
|---|---|---|---|---|---|---|
| train | 2,007 | 729 | 1,927 | 68 | 33 | 407 (113 / 291 / 3) |
| dev | 431 | 139 | 415 | 15 | 9 | 87 (17 / 67 / 3) |
| test | 430 | 160 | 414 | 15 | 7 | 87 (17 / 69 / 1) |

A date-based split is available (`--mode temporal`) but not the default: groups span up to 17
days, so date ranges overlap anyway, and test would get only 39 candidate pairs.

Documented in [rdf/README.md](rdf/README.md#splits).

## 8. RDF / JSON-LD export

From [validation/rdf-working-a-v0.1/rdf_report.json](validation/rdf-working-a-v0.1/rdf_report.json)
(public) and [validation/rdf-working-a-v0.1-restricted/rdf_report.json](validation/rdf-working-a-v0.1-restricted/rdf_report.json)
(restricted; the report holds counts only, no text):

| | Public | Restricted |
|---|---|---|
| Triples | 71,596 | 77,054 |
| Bulletins / articles / mentions / events | 77 / 1,028 / 2,868 / 2,756 | same |
| Coreference judgements | 596 (581 candidates + 15 blocked) | same |
| Turtle and JSON-LD parse back to the same triples | yes | yes |
| SHACL | conforms | conforms |
| Blank nodes | 0 | 0 |
| Location / agency values that name a person, left out | 345 / 127 | kept |

Example queries (`rdf/queries/`): events by type and month (20 rows), double counting (11), mass
per event (11), cross-lingual events (17), provenance of one event (102), judgements by source (12),
amounts of 1 tonne or more (27).

Finding: most of the 27 mentions of 1 tonne or more are not single seizures but multi-year or
state statistics (for example "82,971 kg seized in J&K between 2020–2024"). Counts of events are
reliable; summed amounts are not until extraction quality is measured.

Documented in [rdf/README.md](rdf/README.md#rdf-model).

## 9. Baselines on the fixed split

From [validation/baselines-working-a-v0.1/baseline_report.md](validation/baselines-working-a-v0.1/baseline_report.md).
Gold = the current labels (not independent). Pair scores exclude UNCERTAIN; coreference metrics
include singletons; 95% intervals by bootstrap over split groups (1,000 resamples).

**Test** (430 mentions, 90 labelled pairs, 17 SAME_EVENT):

| Baseline | Pair P | Pair R | Pair F1 [95%] | MUC | B³ | CEAF-e | LEA | CoNLL F1 [95%] |
|---|---|---|---|---|---|---|---|---|
| singletons | – | 0.0 | 0.0 | 0.0 | 98.1 | 96.9 | 92.8 | 65.0 [64.2, 65.7] |
| all_candidates | 19.8 | 100.0 | 33.0 [21.6, 65.5] | 43.8 | 94.5 | 92.5 | 86.1 | 77.0 [71.1, 90.1] |
| rule_default (0.75) | 78.6 | 64.7 | 71.0 [47.1, 89.7] | 66.7 | 98.8 | 98.0 | 95.6 | 87.9 [79.9, 95.5] |
| rule_tuned (0.76) | 100.0 | 64.7 | 78.6 [58.1, 93.3] | 74.1 | 99.2 | 98.6 | 96.7 | 90.6 [83.8, 97.3] |
| logreg (13 features) | 85.7 | 70.6 | 77.4 [57.1, 93.3] | 73.3 | 99.1 | 98.6 | 96.5 | 90.3 [83.7, 97.2] |

**Dev** (431 mentions, 85 labelled pairs, 17 SAME_EVENT):

| Baseline | Pair P | Pair R | Pair F1 [95%] | MUC | LEA | CoNLL F1 [95%] |
|---|---|---|---|---|---|---|
| singletons | – | 0.0 | 0.0 | 0.0 | 92.8 | 65.0 [64.3, 66.5] |
| all_candidates | 20.2 | 100.0 | 33.7 [28.9, 88.9] | 39.5 | 83.4 | 74.7 [70.0, 96.1] |
| rule_default | 81.2 | 76.5 | 78.8 [73.1, 100.0] | 80.0 | 97.3 | 92.7 [90.3, 100.0] |
| rule_tuned | 86.7 | 76.5 | 81.2 [75.7, 100.0] | 82.8 | 97.8 | 93.7 [91.5, 100.0] |
| logreg | 93.3 | 82.4 | 87.5 [84.0, 100.0] | 83.9 | 97.8 | 94.1 [92.2, 100.0] |

What they show:
- blocking alone gives precision 20%, so labelling the candidates matters;
- the tuned rule and logistic regression reach pair F1 of about 78 on test; with 17 test links
  their intervals overlap, so they cannot be ranked;
- 96% of events have one mention, so B³ and CEAF-e are near 100 for every baseline and linking
  nothing already gives CoNLL 65; MUC and LEA separate the baselines better;
- every baseline misses all 4 Hindi–English links in test.

Runtime 23 s on CPU (Apple M4, Docker), deterministic. Our metric code equals the CoVal scorer on
the ECB+ outputs to within 0.05 points (unit test).

Documented in [rdf/README.md](rdf/README.md#baselines-validationbaselines-working-a-v01).

## 10. GraphSAGE edge classifier (Issue #10)

From [validation/gnn-working-a-v0.1/gnn_report.md](validation/gnn-working-a-v0.1/gnn_report.md).
**Provisional**: gold = the current labels (not independent). Same split, metrics and bootstrap
as section 9; the baselines were recomputed in the same run and equal section 9 exactly.
Mean ± sd over seeds 13, 42, 73, 101, 2026.

- **Model:** 2-layer GraphSAGE (36,161 parameters) on a text-free graph of the 2,868 mentions.
  - Edges: same article, or same place within 3 days; 4,007 edges in all.
  - The 745 target pairs and every cross-split edge are removed.
- **Decoder input:** the two node embeddings, plus the 13 logistic-regression pair features.

| Test (17 SAME_EVENT) | Pair P | Pair R | Pair F1 | PR-AUC | CoNLL F1 | Hindi–English links |
|---|---|---|---|---|---|---|
| GraphSAGE | 92.4 ± 4.4 | 56.5 ± 8.9 | 69.8 ± 6.8 | 78.0 ± 5.6 | 88.8 ± 1.9 | 0 of 4 |
| GraphSAGE, no edges (ablation) | 80.4 ± 4.1 | 61.2 ± 5.3 | 69.3 ± 2.2 | 77.6 ± 4.9 | 88.5 ± 0.4 | 0 of 4 |
| logreg | 85.7 | 70.6 | 77.4 [56.0, 93.8] | 88.1 | 90.3 | 0 of 4 |
| logreg, threshold tuned on dev | 86.7 | 76.5 | 81.2 [62.1, 96.0] | 88.1 | 91.8 | 1 of 4 |

| Dev (17 SAME_EVENT) | Pair F1 | PR-AUC | CoNLL F1 |
|---|---|---|---|
| GraphSAGE | 81.4 ± 4.0 | 84.4 ± 4.0 | 92.9 ± 1.4 |
| GraphSAGE, no edges | 83.1 ± 1.2 | 84.5 ± 2.9 | 93.6 ± 0.5 |
| logreg | 87.5 | 94.8 | 94.1 |

What it shows:
- **GraphSAGE does not beat logistic regression.** Its pair F1 is higher in 0 of 5 seeds on dev
  and 1 of 5 on test, and it ranks pairs worse (lower PR-AUC).
- **Message passing adds nothing measurable.** Removing every edge gives the same result. The
  graph is mostly same-article edges, and only 98 links join different articles.
- **The resource is too small for a more complex model.** There are 404 training pairs, the
  best epoch comes at 6–9, and test has 17 positives.
- **Checks.** Every leakage check passes, and two full runs gave byte-identical predictions.
- **Cost.** 0.9–1.9 s of training per seed on CPU, 122 s for the whole run.

**With pre-training** (from [validation/gnn-pretrain-working-a-v0.1/pretrain_report.md](validation/gnn-pretrain-working-a-v0.1/pretrain_report.md)):
the same model was pre-trained on a public dataset (already downloaded for Issue #8), then
fine-tuned on IDTE with the same protocol.

| Test (17 SAME_EVENT) | Pair F1 | PR-AUC | CoNLL F1 |
|---|---|---|---|
| GraphSAGE, no pre-training | 69.8 ± 6.8 | 78.0 ± 5.6 | 88.8 ± 1.9 |
| pre-trained on GVC (gun violence news), then fine-tuned | 70.2 ± 7.5 | 76.2 ± 4.7 | 88.2 ± 2.7 |
| pre-trained on ECB+, then fine-tuned | 70.1 ± 2.8 | 77.6 ± 5.0 | 89.2 ± 1.0 |
| pre-trained on GVC only, no fine-tuning | 56.4 ± 10.1 | 65.6 ± 12.6 | 83.3 ± 3.1 |
| pre-trained on ECB+ only, no fine-tuning | 48.1 ± 11.4 | 58.2 ± 15.2 | 81.6 ± 4.2 |

- **Test is unchanged.** Pre-training does not change the test result.
- **Dev improves slightly with ECB+.** Pair F1 is 83.6 ± 2.9 against 81.4 ± 4.0, and PR-AUC is
  higher in 5 of 5 seeds. The gap is within noise.
- **Little transfers** through the drug-specific, text-free inputs. GVC keeps almost none of
  them: public dev PR-AUC is 0.34, where chance is 0.29.
- **Determinism.** Two full runs (462 s each) were byte-identical.

**A pre-trained text model** (from [validation/text-pretrain-working-a-v0.1/text_report.md](validation/text-pretrain-working-a-v0.1/text_report.md)):
a multilingual MiniLM cross-encoder reads the trigger and sentence of both mentions, plus the 13
pair features. It is pre-trained on ECB+ (one epoch), then fine-tuned on IDTE as above.

| Test (17 SAME_EVENT) | Pair F1 | PR-AUC | CoNLL F1 |
|---|---|---|---|
| Text model, fine-tuned on IDTE only | 61.0 ± 5.9 | 74.2 ± 8.5 | 85.4 ± 2.3 |
| Text model, pre-trained on ECB+ + fine-tuned | 68.9 ± 4.2 | 73.8 ± 4.1 | 88.4 ± 1.2 |
| Text model, pre-trained on ECB+ only, no fine-tuning | 30.6 | 20.1 | 78.0 |

- **ECB+ pre-training helps the text model:** pair F1 is higher in 5 of 5 seeds (dev 55.7 → 78.2),
  but PR-AUC on test does not rise.
- **It still does not beat GraphSAGE (69.8) or logistic regression (77.4).**
- **Cost.** 5.1 h on CPU, of which 3.1 h is the ECB+ epoch. The IDTE-only rows were identical in
  two full runs.

**With sentence embeddings as node features** (from [validation/gnn-pretrain-textemb-working-a-v0.1/pretrain_report.md](validation/gnn-pretrain-textemb-working-a-v0.1/pretrain_report.md)):
the same runs, with a frozen multilingual MiniLM embedding of "trigger | sentence" (384 dims)
added to the 82 rule-based node features.

| Test (17 SAME_EVENT) | Pair F1 without | with | PR-AUC without | with |
|---|---|---|---|---|
| GraphSAGE, no pre-training | 69.8 ± 6.8 | 63.6 ± 6.1 | 78.0 ± 5.6 | 67.3 ± 2.1 |
| pre-trained on GVC + fine-tuned | 70.2 ± 7.5 | 63.6 ± 6.2 | 76.2 ± 4.7 | 72.1 ± 2.6 |
| pre-trained on ECB+ + fine-tuned | 70.1 ± 2.8 | 60.5 ± 4.9 | 77.6 ± 5.0 | 66.2 ± 6.2 |

- **Embeddings lower every fine-tuned IDTE result** (also on dev), while they help on the public
  data (GVC dev PR-AUC 0.34 → 0.50). On 404 training pairs, the rule-based features carry the signal.
- **Determinism.** Two full runs gave byte-identical predictions (the embeddings are cached; 2,417 s the first time).

**Transfer, overfitting and the ECB+ test set** (from [validation/transfer-working-a-v0.1/transfer_report.md](validation/transfer-working-a-v0.1/transfer_report.md)), the professor's questions of 2026-12-13:

| | Result |
|---|---|
| Logistic regression features | 13 rule-based pair features (agency, days apart, place, word overlap, language, same article, quantity, substance); none pre-trained |
| LR on IDTE test: IDTE only / + ECB+ together / pre-trained on ECB+ | 81.2 / 77.4 / 77.4 pair F1 (dev threshold); PR-AUC 88.1 / 91.0 / 88.2 |
| LR + embedding: IDTE only / + ECB+ together | 73.3 / 82.8 pair F1; PR-AUC 89.9 / 91.2 |
| LR zero-shot from ECB+ / GVC | 50.0 / 31.6 |
| Overfitting, train vs test PR-AUC | LR 92.0 vs 88.1 (flat over C = 0.1–100, learning curve levels off); GraphSAGE 90.7 vs 78.0; text model 92.9 vs 74.2 |
| ECB+ test, all models | pair F1 49.4–55.7, CoNLL 76.3–78.5; linking every lemma-heuristic candidate 56.3 / 76.3; published cross-encoder 80.6 |

- **ECB+ and GVC add nothing measurable to the logistic regression,** and it does not overfit.
- **On ECB+ no model beats linking every candidate on pair F1:** the drug-seizure features do not
  transfer to general news.
- **The text models were re-trained (5 seeds × 2) and reproduce every committed IDTE score.**

Documented in [gnn/README.md](gnn/README.md) (§14 for pre-training, §15 for the text model, §16 for sentence embeddings, §17 for transfer, overfitting and ECB+ test).

## 11. ECB+ reproduction (Issue #8)

Method: lemma heuristic + cross-encoder of Ahmed et al. (2023), `ahmeshaf/lemma_ce_coref@55cc618`,
on ECB+ (`cltl/ecbPlus@3aa071e`), the paper's own setting. Results:
[benchmarks/event_coreference/phase1/results/](benchmarks/event_coreference/phase1/results/).

**Phase 1, released checkpoint (Apple M4 CPU, Docker).** All four rows match the paper exactly on
every reported metric:

| Method | Paper CoNLL | Ours CoNLL | MUC | B³ | CEAF-e | LEA | PR-AUC all / candidates |
|---|---|---|---|---|---|---|---|
| LH | 76.4 | 76.4 | 80.1 | 77.3 | 71.7 | 64.9 | – |
| LH_Ora | 81.9 | 81.9 | 88.3 | 80.0 | 77.4 | 72.9 | – |
| LH + D_small | 80.3 | 80.3 | 81.2 | 81.6 | 78.1 | 70.1 | 44.0 / 86.3 |
| LH_Ora + D_small | 85.9 | 85.9 | 88.7 | 85.1 | 83.8 | 77.3 | 67.7 / 86.6 |

A second clean run gave bit-identical cross-encoder scores and identical metrics. Cross-encoder
inference took 1.5 to 3.4 h per setting on CPU, about 3.5 GB peak memory.

**Phase 1b, D_small retrained by us** (seed 42, RTX 4060 Laptop GPU 8 GB, gradient accumulation):

| Method | Paper CoNLL | Retrained CoNLL | Δ | MUC | B³ | CEAF-e | LEA |
|---|---|---|---|---|---|---|---|
| LH + D_small | 80.3 | 80.6 | +0.3 | 82.0 | 81.2 | 78.6 | 70.2 |
| LH_Ora + D_small | 85.9 | 86.8 | +0.9 | 90.5 | 85.3 | 84.6 | 78.6 |

One seed only: this shows that training reproduces, not how much it varies.

Problems found in the published code:
- a bug (`long=True` always passed) crashes inference with the D_small model; fixed by a 3-line patch;
- the shipped candidate-pair files are from an older run (3,506 / 2,055 instead of 3,517 / 2,058);
- the shipped cross-encoder outputs are from other runs (they score 82.7 and 87.4);
- the paper lists 7 dev topics; the data use 8.

Documented in [benchmarks/event_coreference/README.md](benchmarks/event_coreference/README.md).

## 12. Tests

17 test files, **221 checks and 34 unit tests, all passing**, plus 6 Node tests for the annotation tool (run 2026-12-16 in the `drug-trafficking-dev` container):

| File | Checks | Covers |
|---|---|---|
| `tests/test_extraction.py` | 5 | native vs normalised text, pypdf vs PyMuPDF |
| `tests/test_routing.py` | 17 | routing rules |
| `tests/test_oneke_parser.py` | 17 | OneKE reply parsing and upstream bug workarounds |
| `tests/test_resume.py` | 5 | resuming an interrupted extraction run |
| `tests/test_checks.py` | 21 | automatic checks, unit conversion, liquor relabelling |
| `tests/test_coreference.py` | 23 | blocking, scoring, clusters, determinism, label provenance |
| `tests/test_annotation.py` | 22 | blind package and scorer validation, same person never labels one pair twice |
| `tests/test_split_annotation.py` | 25 | sharing the package between annotators B and C: every pair covered, the 200 overlap pairs labelled by both, rows unchanged, deterministic, merge back for the scorer |
| `tests/test_annotation_ui.py`, `tests/annotation_ui.test.mjs` | 5 + 6 tests | annotation tool: same rules as the scorer, CSV round trip, only answer columns change, offline |
| `tests/test_release.py` | 19 | splits (no leakage) and RDF export, newspaper domain with or without a URL scheme, byte-identical JSON-LD |
| `tests/test_public_package.py` | 19 | restricted-field detection, data dictionary matches the package, tampered / missing / extra files caught, full build verifies |
| `tests/test_transfer_study.py` | 14 | logistic regression with a pre-training prior equals sklearn without one, bias free, threshold with missed gold pairs, report rebuilds byte for byte, text models reproduced |
| `tests/test_baselines.py` | 9 | metrics on toy cases, thresholds, Wilson interval, CoVal equality on ECB+ |
| `tests/test_gnn_edge_classifier.py` | 13 tests | GNN features, graph rules, leakage checks, seed stability, dev-only threshold, test scored once, independent-label input |
| `tests/test_gnn_pretraining.py` | 10 tests | safe loading of downloaded pickles, public-data mapping and graph, starting from pre-trained weights, GVC without leakage, sentence embeddings (text input, concatenation, determinism) |
| `tests/test_text_pretraining.py` | 6 tests | text input without labels or ids, training only on labelled pairs, determinism, best dev epoch, frozen embeddings, start weights, encoder from safetensors |

## 13. Independent annotation (Issue #9)

From [validation/annotation-working-a-v0.1/annotation_report.md](validation/annotation-working-a-v0.1/annotation_report.md)
(counts only; the filled files quote article text and stay outside the repo). Annotator A
labelled all 731 pair items, annotator B the 200 overlap items, and
the adjudicator (neither annotator nor author) settled all 28 disagreements on
2026-12-15. Final label = the adjudicated one, otherwise A's. No model labelled any item.

| Measure | Value |
|---|---|
| A vs B, 200 overlap items | raw agreement 0.86, kappa 0.688 (3 labels), 0.725 (SAME vs not) |
| A vs B, 151 candidate pairs only | raw 0.861, kappa 0.712, 0.765 (SAME vs not) |
| Adjudication | 28 disagreements, 28 settled (22 as B, 6 as A); 17 DIFFERENT, 10 SAME, 1 UNCERTAIN |
| Independent vs existing labels, 581 candidates | raw 0.861, kappa 0.676 (3 labels), 0.703 (SAME vs not) |
| ... existing labels by a person (185) | raw 0.816, kappa 0.492 |
| ... existing labels by Claude (396, all DIFFERENT) | raw 0.881; 39 of them are SAME_EVENT for the annotators |

**Blocking** (150 blocked pairs, SAME_EVENT rate with Wilson 95% interval):

| Stratum | Population | Annotated | SAME | Rate (95% CI) |
|---|---|---|---|---|
| same_article | 733 | 40 | 21 | 0.525 (0.375, 0.671) |
| near_miss | 5,365 | 60 | 1 | 0.017 (0.003, 0.089) |
| conflict | 108,446 | 30 | 0 | 0.0 (0.0, 0.114) |
| nothing_shared | 64,166 | 20 | 1 | 0.05 (0.009, 0.236) |

Scaled up, blocking misses about 3,700 links (range 860 to 28,000), against 179 SAME_EVENT
candidates: estimated blocking recall 0.05. The point estimate rests on one SAME_EVENT in 20
nothing_shared pairs, so it is very uncertain; the same_article stratum (mentions in one article,
never paired) is the clearest gap: about half of them are the same event.

**Extraction accuracy** (150 mentions, stratified sample, checked by annotator A on
2026-12-15/16; one annotator, so no agreement figure). 147 of 150 are real events: precision
0.98 (Wilson 95% 0.943 to 0.993). Per field, over the 147 events; accuracy = (correct +
rightly empty) / all; weighted = strata weighted by their size among all mentions:

| Field | Correct | Rightly empty | Wrong | Missing | Accuracy (95% CI) | Weighted |
|---|---|---|---|---|---|---|
| event type | 110 | 0 | 36 | 1 | 0.748 (0.672, 0.812) | 0.823 |
| trigger | 84 | 0 | 61 | 2 | 0.571 (0.491, 0.649) | 0.619 |
| substance | 83 | 6 | 21 | 37 | 0.605 (0.525, 0.681) | 0.585 |
| quantity | 66 | 12 | 17 | 52 | 0.531 (0.450, 0.610) | 0.550 |
| unit | 65 | 17 | 13 | 52 | 0.558 (0.477, 0.636) | 0.561 |
| location | 73 | 7 | 39 | 28 | 0.544 (0.464, 0.623) | 0.554 |
| event date | 29 | 97 | 14 | 7 | 0.857 (0.792, 0.905) | 0.859 |
| agency | 103 | 9 | 22 | 13 | 0.762 (0.687, 0.824) | 0.795 |

Event detection is reliable; the arguments are not. Most argument errors are omissions
(quantity and unit missing in 52 of 147), so the graph under-reports rather than invents
values. About 2% of the cells use a neighbouring code (for example CORRECT for a rightly
empty field); none moves a cell between the accurate and inaccurate groups, so the
accuracies are unaffected.

**Baselines and GNN on the independent labels** (from
[validation/baselines-working-a-v0.1-independent/](validation/baselines-working-a-v0.1-independent/baseline_report.md)
and [validation/gnn-working-a-v0.1-independent/](validation/gnn-working-a-v0.1-independent/)).
Test: 430 mentions, 119 labelled pairs (31 SAME_EVENT; 33 of the pairs are blocked, and no
baseline can link those).

| Baseline (test) | Pair P | Pair R | Pair F1 [95%] | MUC | LEA | CoNLL F1 [95%] |
|---|---|---|---|---|---|---|
| singletons | – | 0.0 | 0.0 | 0.0 | 88.6 | 63.9 [62.8, 65.0] |
| all_candidates | 29.1 | 80.6 | 42.7 [27.8, 68.9] | 50.0 | 85.3 | 78.9 [72.6, 89.8] |
| rule_default | 80.0 | 38.7 | 52.2 [30.5, 77.3] | 53.7 | 92.2 | 82.6 [75.6, 90.8] |
| rule_tuned | 100.0 | 38.7 | 55.8 [34.5, 81.0] | 57.9 | 93.3 | 84.3 [78.0, 92.1] |
| logreg | 86.7 | 41.9 | 56.5 [36.4, 80.0] | 58.5 | 92.9 | 84.4 [77.9, 92.0] |

GraphSAGE (5 seeds, test, candidate pairs only): pair F1 50.5 ± 4.6, CoNLL 83.7 ± 1.6; above
logistic regression on pair F1 in 1 of 5 seeds. On dev, logreg pair F1 is 48.8.

Compared with section 9 (gold = the current labels): test pair F1 of logreg falls from 77.4 to
56.5 and CoNLL from 90.3 to 84.4. Precision stays high (86.7); recall falls (70.6 to 41.9)
because the annotators found links the current labels miss: blocked pairs, which no baseline
proposes, and candidates the earlier labels called DIFFERENT. The ranking of the baselines
does not change, and the intervals stay wide (31 test links).

## 14. Not yet measured

- **Working B** in coreference.
- **Variance of D_small retraining** across seeds.
