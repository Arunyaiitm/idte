# Splits, RDF export and baselines, release v0.1

Steps 9–11 of the [method flow](../README.md#method-flow), sections 3 and 4 of the ESWC resource
plan (`paper-plan.md` on the `kali` branch). Input: the events and labelled pairs of step 7
([README_coreference.md](../README_coreference.md)) and, for the split, the blocked pairs of the
annotation package ([annotation/README.md](../annotation/README.md)). All results:
[RESULTS.md §7–9](../RESULTS.md#7-leakage-free-splits).

## Contents

- [Files and commands](#files-and-commands)
- [Splits](#splits)
- [RDF model](#rdf-model)
- [Validation](#validation-written-to-validationrdf-working-a-v01rdf_reportjson)
- [Found while building it](#found-while-building-it)
- [Baselines](#baselines-validationbaselines-working-a-v01)

## Files and commands

| File | What |
|---|---|
| `rdf/vocab.ttl` | the small vocabulary we define (`dte:`), on top of reused ones |
| `rdf/shapes.ttl` | SHACL shapes the export must conform to |
| `rdf/queries/*.rq` | example SPARQL queries (use cases and quality checks) |
| `scripts/make_splits.py` | fixed, leakage-safe train/dev/test split |
| `scripts/export_rdf.py` | RDF (Turtle) and JSON-LD export, with validation |
| `tests/test_release.py` | tests for both scripts |
| `scripts/run_baselines.py` | baselines on the fixed split |
| `scripts/coref_metrics.py` | MUC, B³, CEAF-e, LEA, CoNLL (checked against CoVal) |
| `tests/test_baselines.py` | tests, including the CoVal check on ECB+ |

```bash
docker compose exec drug-trafficking-dev python scripts/make_annotation_package.py   # once; needed by the split
docker compose exec drug-trafficking-dev python scripts/make_splits.py
docker compose exec drug-trafficking-dev python scripts/export_rdf.py [--show-queries 5]
docker compose exec drug-trafficking-dev python scripts/export_rdf.py --include-text  # restricted package
docker compose exec drug-trafficking-dev python scripts/run_baselines.py [--labels results/final_independent_labels.csv]
```

## Splits

`validation/splits-working-a-v0.1/` contains ids and counts only.

**No leakage, by construction.** Two mentions are linked when:
- they are in the same article;
- they form a candidate pair, whatever its label;
- they form a blocked pair sent to the independent annotators;
- they form any other labelled pair.

A whole linked group goes into one split. So no article, labelled pair or event cluster can cross splits, now or after the independent annotation changes labels. The script checks this and stops if anything crosses.

**Balanced (default).** Groups are placed largest first, each into the split furthest below its 70/15/15 share. The share is measured on mentions, Hindi mentions, candidate pairs, multi-mention clusters and cross-article clusters. SAME_EVENT pairs are not used, because one event with 9 mentions alone gives 36 of them.

| | mentions | articles | clusters | multi-mention | cross-article | candidate pairs |
|---|---|---|---|---|---|---|
| train | 2,007 | 729 | 1,927 | 68 | 33 | 407 |
| dev | 431 | 139 | 415 | 15 | 9 | 87 |
| test | 430 | 160 | 414 | 15 | 7 | 87 |

`--mode temporal` orders the groups by date instead. It is not the default, for two reasons:
- the groups chain over up to 17 days, so the splits' date ranges overlap anyway;
- the latest bulletins hold few pairs, which leaves only 39 test pairs.

## RDF model

Established vocabularies first; `dte:` only for what they lack.

| Thing | Class | Key links |
|---|---|---|
| NCB bulletin | `dte:Bulletin` | `dct:date` |
| news report | `schema:NewsArticle` | `dte:inBulletin`, `dte:bulletinPage`, `dte:sourceDomain` |
| extracted event | `dte:EventMention` (a `prov:Entity`) | `dte:inArticle`, `dte:eventType`, `dte:substance` (SKOS concept) + `dte:substanceText`, `dte:quantity` (as written) + `dte:normalisedAmount` (g / l / items, UN/CEFACT codes), `dte:locationText`, `dte:agencyText`, `dte:dateText`, `dct:language`, `dte:inSplit`, `prov:wasGeneratedBy` |
| real-world event = cluster | `sem:Event` | `gaf:denotedBy` → mentions, `sem:eventType`, `dte:mentionCount`, `dte:firstReported` |
| labelled pair | `dte:CoreferenceJudgement` | `dte:mentionA/B`, `dte:label`, `dte:labelSource` (manual / claude), `dte:reviewStatus` |
| extraction run | `dte:ExtractionRun` (a `prov:Activity`) | `prov:wasAssociatedWith` (OneKE commit), `dte:model`, `dte:schemaVersion` |
| dataset | `dcat:Dataset`, `void:Dataset` | `void:triples`, `void:classPartition`, `void:vocabulary` |

IRIs use the pipeline's stable ids. An event is `event/<its smallest mention id>`.

**Namespace:** `https://w3id.org/idte/` (vocabulary `https://w3id.org/idte/vocab#`). Change it with `--base`.

**Public vs restricted.** The public export has no article text, evidence, trigger, headline or URL; only the newspaper domain is kept.
- Argument values longer than 80 characters are left out (69 in v0.1). These are usually a copied sentence, and some name people.
- Location and agency values that name or point to a person (an officer, an accused) are left out too, by `scripts/redact_names.py` (472 in v0.1). The rule is broad on purpose: it also drops some harmless place descriptions.
- `--include-text` writes the restricted version, which keeps all of these.

## Validation (written to `validation/rdf-working-a-v0.1/rdf_report.json`)

- The public graph has 71,596 triples:
  - 77 bulletins and 1,028 articles;
  - 2,868 mentions, of which 1,546 have a normalised amount;
  - 2,756 events, 98 of them multi-mention and 49 cross-article;
  - 596 judgements: the 581 candidate pairs plus the 15 blocked pairs of the earlier review sample.
- There are no blank nodes. The Turtle and JSON-LD files are each parsed back and must give exactly the same set of triples.
- SHACL (pySHACL): conforms, for both the public and the restricted graph.
- All queries in `rdf/queries/` run and their row counts are recorded.

## Found while building it

`06_large_amounts.rq` lists 27 mentions of 1 tonne or more. Most are not single seizures:
- multi-year statistics, for example "82,971 kg seized in J&K between 2020–2024";
- state totals;
- one implausible figure printed in the article, "1,323,740 kg of poppy husk worth Rs 1.98 crore", extracted twice.

These dominate the totals in `02`/`02b`. The extraction-quality sample (`mentions_sample.csv`, `is_event = NO` for statistics) will measure how common they are. Until then, report counts of events rather than summed amounts.

## Baselines (`validation/baselines-working-a-v0.1/`)

Task: decide which candidate pairs of a split are the same event, then cluster by transitive closure. Pairs blocked by the rules are always predicted different.

| baseline | what |
|---|---|
| singletons | no links |
| all_candidates | every candidate pair is the same event |
| rule_default | the pipeline's rule score ≥ 0.75, untuned |
| rule_tuned | the same score, threshold tuned on train (0.76) |
| logreg | logistic regression on the 13 pair features, trained on train |

Test split (430 mentions, 15 multi-mention clusters, 90 labelled pairs of which 17 SAME_EVENT):

| baseline | pair P | pair R | pair F1 [95%] | MUC F1 | LEA F1 | CoNLL F1 [95%] |
|---|---|---|---|---|---|---|
| singletons | – | 0.0 | 0.0 | 0.0 | 92.8 | 65.0 [64.2, 65.7] |
| all_candidates | 19.8 | 100.0 | 33.0 [21.6, 65.5] | 43.8 | 86.1 | 77.0 [71.1, 90.1] |
| rule_default | 78.6 | 64.7 | 71.0 [47.1, 89.7] | 66.7 | 95.6 | 87.9 [79.9, 95.5] |
| rule_tuned | 100.0 | 64.7 | 78.6 [58.1, 93.3] | 74.1 | 96.7 | 90.6 [83.8, 97.3] |
| logreg | 85.7 | 70.6 | 77.4 [57.1, 93.3] | 73.3 | 96.5 | 90.3 [83.7, 97.2] |

Intervals: bootstrap over split components (1,000 resamples). Runs in about 25 s on CPU; two runs give identical results.

How to read these numbers:
- **The gold is the current labels, not the independent ones.** The person labelling saw the rule suggestion, which favours the rule baselines. Rerun with `--labels` once the independent labels exist.
- **All 147 SAME_EVENT labels come from people; Claude labelled only DIFFERENT_EVENT.** So the label source and the label are confounded.
- **96% of mentions are singletons**, so B³ and CEAF-e are close to 100 for every baseline, and the singleton baseline already gets CoNLL 65. MUC and LEA show the differences better.
- **The test set is small** (17 SAME_EVENT pairs), so the intervals are wide and rule_tuned and logreg cannot be told apart.
- **Cross-lingual pairs are the hard case.** All 4 Hindi–English SAME_EVENT pairs in test are missed by every feature baseline (pair F1 0). The features compare words, so they do not work across scripts.
