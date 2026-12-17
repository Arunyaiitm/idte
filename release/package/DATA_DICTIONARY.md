# Data dictionary: IDTE release v0.1, public (text-free) package

Field-level description of every file in the public package built by
`scripts/make_public_package.py`. The overview, intended use and limits are in the dataset card
(`README.md` in the package, `release/DATASET_CARD.md` in the repository).

Licence: CC BY 4.0 (`LICENSE.md`). IRIs use the namespace `https://w3id.org/idte/`. The v0.1 pair
labels in the graph are not independent; the blind, adjudicated independent labels are included as an
additional reference (§5, §6).

## Contents

1. [Files](#1-files)
2. [Identifiers](#2-identifiers)
3. [RDF graph](#3-rdf-graph-rdfeventsttl-rdfeventsjsonld)
4. [Splits](#4-splits-splits)
5. [Baselines](#5-baselines-baselines)
6. [Independent annotation and GraphSAGE](#6-independent-annotation-and-graphsage-annotation-gnn)
7. [Manifest and checksums](#7-manifest-and-checksums)
8. [What is not in this package](#8-what-is-not-in-this-package)

## 1. Files

| Path | Format | Content |
|---|---|---|
| `README.md` | Markdown | Dataset card |
| `LICENSE.md` | Markdown | Licence of the data: CC BY 4.0 |
| `DATA_DICTIONARY.md` | Markdown | This file |
| `MANIFEST.json` | JSON | Version, status, source commit, counts; bytes, SHA-256 and row or triple count per file (§7) |
| `SHA256SUMS.txt` | text | SHA-256 of every other file, for `sha256sum -c SHA256SUMS.txt` |
| `rdf/events.ttl` | RDF Turtle | The knowledge graph: 71,596 triples (§3) |
| `rdf/events.jsonld` | JSON-LD | The same graph; round-trips to the identical triple set |
| `rdf/context.jsonld` | JSON-LD | Prefixes used by `events.jsonld` |
| `rdf/vocab.ttl` | RDF Turtle (OWL) | The `dte:` vocabulary: classes and properties not covered by reused vocabularies |
| `rdf/shapes.ttl` | RDF Turtle (SHACL) | Shapes the graph conforms to |
| `rdf/rdf_report.json` | JSON | Export report: counts, SHACL result, round-trip check, predicate counts, query row counts, file hashes |
| `queries/01_events_by_type_and_month.rq` | SPARQL | Real-world events per event type and month of first report |
| `queries/02_double_counting.rq` | SPARQL | Use case: mentions and mass summed per mention against the number of distinct events (double counting) |
| `queries/02b_mass_per_event.rq` | SPARQL | Mass per substance counted once per event (largest amount among its mentions); compare with 02 |
| `queries/03_cross_lingual_events.rq` | SPARQL | Events reported in both Hindi and English |
| `queries/04_event_provenance.rq` | SPARQL | Provenance of every multi-article event: mention, article, bulletin, page, newspaper domain, extraction run |
| `queries/05_judgements_by_source.rq` | SPARQL | Coreference judgements per label, label source and split |
| `queries/06_large_amounts.rq` | SPARQL | Quality check: mentions stating 1 tonne or more (often totals or statistics, not single seizures) |
| `splits/split_mentions.csv` | CSV, UTF-8 BOM | Split of every mention (§4) |
| `splits/split_pairs.csv` | CSV, UTF-8 BOM | Split of every candidate and annotated blocked pair |
| `splits/split_clusters.csv` | CSV, UTF-8 BOM | Split of every event cluster |
| `splits/split_report.json` | JSON | Split settings, counts per split, leakage checks (all 0) |
| `baselines/baseline_results.csv` | CSV, UTF-8 BOM | Scores per split and baseline against the v0.1 labels (§5) |
| `baselines/baseline_results.json` | JSON | The same results with settings |
| `baselines/baseline_report.md` | Markdown | The same results as readable tables |
| `baselines/predictions.csv` | CSV, UTF-8 BOM | Predicted label per pair, split and baseline |
| `baselines/independent/baseline_results.csv` | CSV, UTF-8 BOM | The same baselines scored against the independent labels (§5) |
| `baselines/independent/baseline_results.json` | JSON | The same results with settings |
| `baselines/independent/baseline_report.md` | Markdown | The same results as readable tables |
| `baselines/independent/predictions.csv` | CSV, UTF-8 BOM | Predicted label per pair, split and baseline |
| `gnn/gnn_results.csv` | CSV, UTF-8 BOM | GraphSAGE edge classifier, per seed and split, against the v0.1 labels (§6) |
| `gnn/gnn_results.json` | JSON | The same results with settings and per-seed details |
| `gnn/gnn_report.md` | Markdown | The same results as readable tables (mean ± sd over five seeds) |
| `gnn/predictions.csv` | CSV, UTF-8 BOM | Score, threshold and predicted label per pair, split and seed |
| `gnn/run_manifest.json` | JSON | Command, seeds, code and configuration hashes, hardware |
| `gnn/independent/gnn_results.csv` | CSV, UTF-8 BOM | GraphSAGE against the independent labels |
| `gnn/independent/gnn_results.json` | JSON | The same results with settings |
| `gnn/independent/gnn_report.md` | Markdown | The same results as readable tables |
| `gnn/independent/predictions.csv` | CSV, UTF-8 BOM | Score, threshold and predicted label per pair, split and seed |
| `gnn/independent/run_manifest.json` | JSON | Command, seeds, code and configuration hashes, hardware |
| `annotation/GUIDELINES.md` | Markdown | Annotation guidelines for the independent pair and mention annotation |
| `annotation/independent_pair_labels.csv` | CSV, UTF-8 | Blind, adjudicated independent labels of 731 pairs (§6) |
| `annotation/annotation_report.md` | Markdown | Agreement, comparison with the v0.1 labels, blocking recall, mention accuracy (counts only) |
| `annotation/annotation_report.json` | JSON | The same report |

## 2. Identifiers

| Identifier | Pattern | Example | Meaning |
|---|---|---|---|
| bulletin | `NCB_News_Bulletin_<date>_id<n>` | `NCB_News_Bulletin_2026-06-30_id634` | Source PDF file name of one NCB bulletin |
| article | `<bulletin date>_p<page>` | `2026-06-30_p081` | The news article starting on that bulletin page |
| mention | `<article id>_m<nn>` | `2026-06-28_p071_m01` | The nn-th event mention extracted from the article |
| event (cluster) | the smallest mention id in the cluster | `2026-06-28_p071_m00` | One real-world event |
| pair | `<mention A>__<mention B>` (A < B) | `2026-06-28_p071_m00__2026-06-28_p071_m02` | Two mentions compared for coreference |
| split cluster | `C<nnnnn>` | `C00001` | Cluster id used only in `split_clusters.csv` |
| component | `G<nnnn>` | `G0000` | Group of linked mentions kept in one split |

IRIs: `<base>bulletin/<id>`, `<base>article/<id>`, `<base>mention/<id>`, `<base>event/<id>`,
`<base>run/<extraction run>`; vocabulary terms `<base>vocab#<term>`.

## 3. RDF graph (`rdf/events.ttl`, `rdf/events.jsonld`)

Prefixes: `dte:` = `<base>vocab#`, `sem:` Simple Event Model, `gaf:` Grounded Annotation Framework,
`prov:` PROV-O, `skos:`, `schema:` schema.org, `dct:` Dublin Core terms, `void:`, `dcat:`.

### Classes

| Class | Count | What it is |
|---|---|---|
| `dte:Bulletin` | 77 | A daily NCB PDF compilation of news reports, 2026-06-28 to 2026-09-16 |
| `schema:NewsArticle` | 1,028 | One news report inside a bulletin |
| `dte:EventMention` (`prov:Entity`) | 2,868 | One enforcement event as extracted from one article |
| `sem:Event` | 2,756 | A real-world event: a cluster of mentions judged to be the same event |
| `dte:CoreferenceJudgement` | 596 | A label on a pair of mentions |
| `dte:ExtractionRun` (`prov:Activity`) | 2 | Extraction runs: `working-a-full` (2,781 mentions) and `liquor-20` (87 mentions) |
| `dte:Split` | 3 | train, dev, test |
| `dcat:Dataset`, `void:Dataset` | 1 | Dataset description with VoID statistics |

### Properties

| Subject | Property | Value | Present on | Notes |
|---|---|---|---|---|
| Bulletin | `dct:identifier` | string | all | Source file name |
| Bulletin | `dct:date` | `xsd:date` | all | Bulletin date |
| Bulletin | `dct:publisher` | string | all | "Narcotics Control Bureau, India" |
| Article | `dct:identifier` | string | all | Article id (§2) |
| Article | `dte:inBulletin` | Bulletin IRI | all | |
| Article | `dte:bulletinPage` | integer | all | First page of the article in the bulletin |
| Article | `dte:sourceDomain` | string | all | Web domain of the newspaper, e.g. `bhaskar.com` (138 domains) |
| Mention | `dct:identifier` | string | all | Mention id (§2) |
| Mention | `dte:inArticle` | Article IRI | all | |
| Mention | `dct:language` | `hi` or `en` | all | Language of the article: 1,622 Hindi, 1,246 English |
| Mention | `dte:eventType` | SKOS concept | all | `drug_seizure` 1,531, `arrest` 1,147, `drug_trafficking` 136, `liquor_seizure` 36, `drug_cultivation` 16, `case_registration` 1, `case_filed` 1 |
| Mention | `dte:substance` | SKOS concept | 1,802 | Normalised substance, 13 concepts (ganja, heroin, charas, opium, cocaine, mephedrone, methamphetamine, amphetamine, liquor, cough syrup, injection, pills, …) |
| Mention | `dte:substanceText` | string | 1,941 | Substance as written (Hindi or English) |
| Mention | `dte:quantity` | `schema:QuantitativeValue` | 1,786 | As written: `schema:value` + `schema:unitText` (e.g. 273, ग्राम); 110 distinct unit spellings |
| Mention | `dte:normalisedAmount` | `schema:QuantitativeValue` | 1,546 | `schema:value` (decimal) + `schema:unitCode`: `GRM` grams, `LTR` litres, `C62` items (UN/CEFACT) |
| Mention | `dte:locationText` | string | 1,825 | Place as written. Left out: values over 80 characters (32) and values that name or point to a person (345) |
| Mention | `dte:agencyText` | string | 2,572 | Police station, unit or agency as written. Left out: values over 80 characters (36) and values that name a person (127) |
| Mention | `dte:dateText` | string | 940 | Event date as written in the article (not normalised) |
| Mention | `prov:wasGeneratedBy` | ExtractionRun IRI | all | |
| Mention | `dte:inSplit` | Split IRI | all | |
| Event | `dct:identifier` | string | all | Smallest mention id in the cluster |
| Event | `gaf:denotedBy` | Mention IRI | 1 or more | The mentions of this event |
| Event | `sem:eventType` | SKOS concept | 2,767 links | Event type(s) of its mentions |
| Event | `dte:mentionCount` | integer | all | 98 events have 2 or more mentions; 49 span more than one article |
| Event | `dte:firstReported` | `xsd:date` | all | Earliest bulletin date among its mentions |
| Event | `dte:inSplit` | Split IRI | all | |
| Judgement | `dte:mentionA`, `dte:mentionB` | Mention IRI | all | The two mentions compared |
| Judgement | `dte:label` | `dte:SAME_EVENT`, `dte:DIFFERENT_EVENT`, `dte:UNCERTAIN` | all | 147 / 440 / 9 (v0.1 labels, not independent) |
| Judgement | `dte:labelSource` | `manual` or `claude` | all | 200 by a person, 396 by a language model (Claude) |
| Judgement | `dte:reviewStatus` | string | all | "not independently reviewed (pre-annotation v0.1)" |
| Judgement | `dte:inSplit` | Split IRI | all | |
| ExtractionRun | `rdfs:label` | string | all | e.g. "extraction run working-a-full" |
| ExtractionRun | `prov:wasAssociatedWith` | IRI | all | Software used: OneKE at commit `55f701a` |
| ExtractionRun | `dte:model` | string | all | `qwen2.5:7b-instruct` |
| ExtractionRun | `dte:schemaVersion` | string | all | Extraction schema version, `3` |
| SKOS concept | `skos:prefLabel`, `skos:inScheme` | string, scheme | all | Event-type and substance schemes |

The dataset node (`<base>dataset/v0.1`, `dcat:Dataset`) carries `dct:license` (CC BY 4.0) and VoID
statistics.

Validation (`rdf/rdf_report.json`): SHACL conforms; Turtle and JSON-LD round-trip to the same 71,596
triples; all 10,695 subjects are IRIs.

## 4. Splits (`splits/`)

70 / 15 / 15 split, balanced on mentions, Hindi mentions, candidate pairs, multi-mention and
cross-article clusters. Linked mentions (same article, any candidate or labelled pair, any blocked pair
sent to annotators) stay in one split, so no article, pair or cluster crosses splits. All leakage
checks in `split_report.json` are 0.

| File | Column | Values |
|---|---|---|
| `split_mentions.csv` (2,868 rows) | `mention_id` | Mention id |
| | `article_id` | Article id |
| | `component` | Component id (`G…`); a whole component is in one split |
| | `split` | `train`, `dev`, `test` |
| `split_pairs.csv` (731 rows) | `pair_id` | Pair id |
| | `origin` | `candidate` (581: pair produced by blocking) or `annotated_blocked` (150: pair excluded by blocking, sampled for the independent annotation) |
| | `split` | `train`, `dev`, `test` |
| `split_clusters.csv` (2,756 rows) | `cluster_id` | `C…` |
| | `anchor_mention` | Smallest mention id in the cluster (= event id) |
| | `split` | `train`, `dev`, `test` |

## 5. Baselines (`baselines/`)

`baselines/` scores against the v0.1 labels; `baselines/independent/` against the independent labels
(`scripts/run_baselines.py --labels …`). Same columns in both.

| File | Column | Meaning |
|---|---|---|
| `baseline_results.csv` | `split`, `baseline` | `train` / `dev` / `test`; `singletons`, `all_candidates`, `rule_default`, `rule_tuned`, `logreg` |
| | `pair_n`, `pair_gold_same` | Labelled pairs scored (UNCERTAIN excluded); of which SAME_EVENT |
| | `pair_tp`, `pair_fp`, `pair_fn` | Pair true positives, false positives, false negatives |
| | `pair_precision`, `pair_recall`, `pair_f1`, `pair_f1_ci` | Pair scores in %, F1 with 95% bootstrap interval |
| | `muc_*`, `b3_*`, `ceafe_*`, `lea_*` (`_r`, `_p`, `_f1`) | Cluster metrics in %, singletons included |
| | `conll_f1`, `conll_f1_ci` | Mean of MUC, B³, CEAF-e F1, with 95% bootstrap interval |
| | `runtime_s` | Seconds |
| `predictions.csv` | `pair_id`, `split`, `baseline`, `predicted` | Predicted label for each pair |

## 6. Independent annotation and GraphSAGE (`annotation/`, `gnn/`)

Two student annotators (not authors), blind to the v0.1 labels and the rule suggestions, labelled all
731 pairs (A) and 200 overlapping pairs (B); an adjudicator decided the 28 disagreements.

| File | Column | Values |
|---|---|---|
| `independent_pair_labels.csv` (731 rows) | `item_id` | Item number in the annotation package |
| | `pair_id` | Pair id (§2) |
| | `origin` | `candidate` (581) or `blocked` (150, sampled from pairs excluded by blocking) |
| | `stratum` | Sampling stratum of the pair |
| | `label` | Final label: `SAME_EVENT` 202, `DIFFERENT_EVENT` 513, `UNCERTAIN` 16 |
| | `decided_by` | `annotator_A` (703: A's label, B agreed or did not annotate) or `adjudication` (28 disagreements) |
| | `label_A`, `label_B` | The two annotators' labels (`label_B` empty outside the overlap) |

Annotators' names, dates and free-text reasons are not published.

`gnn/`: two-layer GraphSAGE over 82 structured mention features, five seeds, on the same split; the
columns follow §5 with `model`, `seed`, `pr_auc`, `best_epoch` and `threshold` added.

## 7. Manifest and checksums

`MANIFEST.json`: `name`, `version`, `status`, `source_commit` (repository commit that built the
package), `namespace`, `placeholder_namespace`, `licence`, `doi`, `counts` (from the RDF report),
`shacl_conforms`, and `files`: one entry per file with `path`, `bytes`, `sha256`, and `rows` (CSV,
header excluded) or `triples` (RDF).

Check a copy: `sha256sum -c SHA256SUMS.txt`, or `python scripts/make_public_package.py --verify DIR`.

## 8. What is not in this package

The **restricted package** (`scripts/export_rdf.py --include-text`) is for authorised project use only
and is not redistributed: bulletin page text, article text, headlines, URLs, evidence sentences,
trigger spans, argument values over 80 characters, prompts and model responses. Authorised users can
rebuild it from the source bulletins with the repository code; the identifiers above link the two.

Short location and agency values are kept unless they name or point to a person
(`scripts/redact_names.py`); police stations and agencies remain.
