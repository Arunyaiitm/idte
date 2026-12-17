# Event coreference: event mentions → events (Issue #4)

One raid is often reported more than once: by two newspapers, in two bulletins, in Hindi and
in English, or twice in one article. This step decides which extracted mentions describe the
same real-world event and groups them into events.

`accepted mentions → candidate pairs (blocking) → rule score → labels → event clusters`

Back to the [repository README](README.md#method-flow). Previous step: event extraction and checks
([README_oneke.md](README_oneke.md)). Next steps: independent annotation
([annotation/README.md](annotation/README.md)), and splits, RDF and baselines
([rdf/README.md](rdf/README.md)).

## Contents

1. [Files](#1-files)
2. [How it works](#2-how-it-works)
3. [How the labels were made](#3-how-the-labels-were-made)
4. [Commands](#4-commands)
5. [Outputs](#5-outputs)
6. [Results](#6-results)
7. [Reproducibility and tests](#7-reproducibility-and-tests)
8. [Limitations and open points](#8-limitations-and-open-points)

---

## 1. Files

| File | What it does |
|---|---|
| `scripts/cluster_event_mentions.py` | Commands `pairs`, `sample`, `review`, `clusters` and `bundle` |
| `scripts/cluster_event_mentions.sh` | Wrapper that runs it in the container |
| `config/coreference.yaml` | Event families, date window, substance names, stop words, weights, thresholds (version 1) |
| `tests/test_coreference.py` | 23 checks on synthetic mentions (no data needed) |
| [`validation/coreference-working-a/`](validation/coreference-working-a/) | Committed bundle for release v0.1 (no article text) |
| [`validation/coreference-dev/`](validation/coreference-dev/) | Committed bundle of the first small trial (`working-a-50` + `liquor-20`) |

## 2. How it works

**Input.** `accepted_mentions.jsonl` of one or more checked extraction runs. An article that is
in two runs is taken from the first run only. Release v0.1 uses `working-a-full` and `liquor-20`
(2,868 mentions; 4 liquor articles were already in Working A).

**Normalisation.**
- Substances are mapped to 13 keys by a list of Hindi, English and street names (`smack`,
  `chitta`, `brown sugar`, `हेरोइन` → `heroin`).
- Quantities are converted to grams, litres or item counts. The converter is shared with the
  automatic checks. Two amounts match if they differ by at most 5%.
- Location and agency are compared by word overlap (Jaccard), after removing stop words such
  as *district*, *police*, `थाना`.

**Candidate pairs (blocking).** Only pairs in the same event family (seizure / liquor /
arrest) are compared. A pair is a candidate when:
- the bulletin dates are at most 3 days apart;
- substance and quantity do not conflict;
- across articles, at least **two** signals are shared among substance, quantity, place and
  URL. One was not enough: on Working A, "ganja" alone gave about 5,000 pairs of different
  seizures across India;
- inside one article, the substance and the quantity repeat at a place that does not differ.
  Roundup articles list several raids, so less than this is not a duplicate.

Mentions that list several substances or amounts are not paired.

**Scoring.** Each candidate gets a weighted mean of six features in [0, 1]:

| Feature | Weight | Value |
|---|---|---|
| quantity | 0.30 | match 1, missing 0.5, conflict 0 |
| substance | 0.25 | same |
| location | 0.15 | word overlap (0.5 if missing) |
| evidence text | 0.15 | character-trigram overlap |
| date | 0.10 | 1 − days / 4 |
| agency | 0.05 | word overlap (0.5 if missing) |

The weights were set by hand from domain knowledge: amount and drug identify a seizure best,
agency least (one police force reports many seizures). Suggested label: score ≥ 0.75
SAME_EVENT, ≥ 0.50 UNCERTAIN, otherwise DIFFERENT_EVENT. The same URL with similar text (one
story printed in two bulletins) scores at least 0.9.

**Clusters.** Events are the connected components of the SAME_EVENT links (transitive
closure). UNCERTAIN and DIFFERENT_EVENT do not link. Every mention is in exactly one cluster,
singletons included. Each cluster keeps full provenance: mention id, run, article id, source
file and page, bulletin date, URL, evidence sentence. Cluster ids (`C00001`…) are assigned
after sorting by first date and first mention id, so the same input gives the same ids.
Clusters whose members conflict are flagged.

**Report.** Example clusters, missed matches (by scoring and by blocking), false matches,
possible false matches (conflicts, weak links) and open UNCERTAIN pairs.

## 3. How the labels were made

Every label records who made it: `labelled_by` empty or a person's name gives
`label_source: manual`; `claude` gives `label_source: claude`.

| Date | Step | Pairs |
|---|---|---|
| 2026-11-12 | Claude labelled every candidate pair and the 15 blocked pairs of the review sample, from the extracted fields, the start of the evidence sentence and the URL, with a one-line reason | 581 + 15 |
| 2026-11-14 | Arunya checked the stratified review sample (15 likely match, 15 borderline, 8 likely non-match, 15 blocked) and agreed with all 53 | 53 |
| 2026-11-18 | Final manual review, as the professor asked: Arunya reviewed every SAME_EVENT or UNCERTAIN pair (`final_review.csv`), with Claude's suggestion visible. 12 of the 19 UNCERTAIN changed: 5 to SAME_EVENT, 7 to DIFFERENT_EVENT | 161 |

Result: **every SAME_EVENT link is checked by a person**; the 396 DIFFERENT_EVENT labels on
the other candidate pairs are Claude's only. These labels are **not independent**: the reviewer
is an author and saw the suggestions. The independent annotation in
[annotation/README.md](annotation/README.md) replaces them.

Rules in the code:
- a person's label replaces Claude's label for the same pair;
- two labels of the same kind that disagree are an error;
- `final_review.csv` overrides every other label file and refuses `labelled_by = claude`;
- labels are kept on reruns;
- `clusters --human-only` ignores Claude's labels. After the final review it gives the same
  2,756 clusters as all labels.

## 4. Commands

All from the repository root on the host:

```bash
docker compose exec drug-trafficking-dev scripts/cluster_event_mentions.sh pairs working-a-full liquor-20 --name working-a
docker compose exec drug-trafficking-dev scripts/cluster_event_mentions.sh sample --name working-a
# label coreference/working-a/review_sample.csv and/or coreference_review.csv
docker compose exec drug-trafficking-dev scripts/cluster_event_mentions.sh review --name working-a
# a person fills label, labelled_by (their name) and note in coreference/working-a/final_review.csv
docker compose exec drug-trafficking-dev scripts/cluster_event_mentions.sh clusters --name working-a
#   --provisional: also link unlabelled pairs suggested SAME_EVENT
#   --human-only:  ignore labels with labelled_by = claude
docker compose exec drug-trafficking-dev scripts/cluster_event_mentions.sh bundle --name working-a
docker compose exec drug-trafficking-dev python tests/test_coreference.py
```

## 5. Outputs

Local outputs in `data/processed/ncb_bulletins/coreference/<name>/` (git-ignored):

| File | Content |
|---|---|
| `inputs.json` | Runs used, counts, blocking statistics, config version |
| `coreference_pairs.jsonl` | Every candidate pair: features, score, suggested and final label, label source |
| `coreference_review.csv` | The same pairs side by side, for labelling (opens in Excel) |
| `review_sample.csv` | Stratified sample for manual checking (`stratum` column) |
| `final_review.csv` | Final manual check of every SAME_EVENT / UNCERTAIN pair |
| `event_clusters.jsonl` | One line per cluster: mention ids, articles, dates, links, warnings, provenance |
| `coreference_report.md` / `.json` | Counts, example clusters, missed and false matches |

`bundle` writes `validation/coreference-<name>/` (committed): `inputs.json`, both reports,
`pairs.csv`, `review_sample.csv` and `final_review.csv` without evidence columns,
`clusters.jsonl` without evidence text, and `SHA256SUMS` of these and of the local outputs.
Real example records: [PIPELINE_EXAMPLES.md, Step 7](PIPELINE_EXAMPLES.md#step-7--event-coreference-issue-4).

## 6. Results

Release v0.1 (`working-a`, final labels of 2026-11-18). Full report:
[validation/coreference-working-a/coreference_report.md](validation/coreference-working-a/coreference_report.md).

| | |
|---|---|
| Mentions | 2,868 (2 aggregate mentions not paired) |
| Pairs compared (same family) | 179,291 |
| Blocked: conflict / same article / < 2 signals | 108,446 / 733 / 69,531 |
| Candidate pairs | 581 |
| Suggested labels | 130 SAME_EVENT, 443 UNCERTAIN, 8 DIFFERENT_EVENT |
| Final labels | 147 SAME_EVENT, 427 DIFFERENT_EVENT, 7 UNCERTAIN |
| Label source on candidates | manual 185, claude 396 (all Claude-only labels are DIFFERENT_EVENT) |
| Events (clusters) | **2,756**: 2,658 single, 90 of 2, 7 of 3, 1 of 9; 49 join different articles; 0 flagged |
| Human vs Claude's first label | 173 / 185 agree (the 12 differences are resolved UNCERTAIN pairs) |

**How good is the rule score alone?** Of its 130 suggested matches, 111 are SAME_EVENT
(precision 85%). It finds 111 of the 147 links (recall 76%). For the 36 links it misses:
- in 30, the place names share no word or one is missing;
- in 34, the evidence sentences have little text in common;
- 15 join a Hindi and an English report. The score compares words, so the same place in two
  scripts does not match (`कोयंबटूर` / Coimbatore).

False matches by scoring: 17 (suggested SAME_EVENT, labelled DIFFERENT_EVENT), for example
6.2 kg and 6.3 kg of ganja on two motorcycles of one operation, separate cases in one roundup,
and "2 kg+" ganja in Bhawani Mandi and Payagpur.

**Examples of events.**
- `C01826`: one 132.63 kg doda (poppy husk) seizure that the model listed 9 times in one
  article.
- 30 kg heroin in Amritsar, reported by Punjab Newsline and the Times of India (2026-07-15).
- 25 kg heroin, Times of India 07-08 and The Statesman 07-09.
- 220.6 g heroin at New Haflong, India Today NE 07-19 and NE Now 07-21.

**Missed by blocking.** 0 of the 15 blocked pairs in the review sample. 15 pairs cannot bound
the misses among 179,000 blocked pairs; the independent annotation samples 150 blocked pairs in
four strata to estimate it.

**First trial (`dev`, working-a-50 + liquor-20).** 216 mentions, 17 candidate pairs, 208
clusters (provisional labels):
[validation/coreference-dev/coreference_report.md](validation/coreference-dev/coreference_report.md).

## 7. Reproducibility and tests

- The step is deterministic (no model). On 2026-11-09 the Docker run gave byte-identical
  `coreference_pairs.jsonl`, `event_clusters.jsonl` and `coreference_review.csv` to the host run.
- `tests/test_coreference.py`, 23 checks:
  - blocking, scoring and unit conversion;
  - transitivity, complete coverage and no duplicate membership;
  - stable cluster ids under reordered input, and byte-identical reruns;
  - review-sample strata and label provenance;
  - `final_review.csv` overrides other labels and refuses Claude.
- Bundle checksums verify on Windows and macOS (`.gitattributes`: `validation/** -text`).

## 8. Limitations and open points

- The labels are not independent (section 3). The independent annotation is ready but
  not yet done.
- The 396 DIFFERENT_EVENT labels are Claude's only. They cannot create links, but could hide
  missed matches.
- Hindi and English place names do not match as words. Substance and quantity carry those
  pairs. Mapping places to district identifiers would fix this (see
  [HANDOVER.md, next steps](HANDOVER.md#9-next-steps)).
- Round amounts ("2 kg", "1 kg") match across unrelated seizures; those pairs usually come out
  UNCERTAIN and need a person.
- A seizure and the arrest from the same raid stay separate events (different families).
- Working B (1,102 articles, extracted) is not yet in coreference.
- Issue #4 asked to share the design and the review sample before the full run; the full set
  was run first.
