# IDTE: Indian Drug-Trafficking Events, release v0.1 (public, text-free)

A provenance-aware knowledge graph of drug- and liquor-enforcement events (seizures, arrests,
trafficking cases, cultivation raids) reported in Hindi and English news and compiled in the news
bulletins of India's Narcotics Control Bureau (NCB). It separates article-level **event mentions**
from the **real-world events** they denote, keeps the **coreference judgements** that link them, and
records the **extraction run** behind every mention.

| | |
|---|---|
| Resource type | Dataset: RDF knowledge graph with splits, queries and baselines |
| Version | 0.1 |
| Licence | Data, annotations and RDF: CC BY 4.0 (`LICENSE.md`); code: MIT |
| DOI | Assigned by Zenodo when the release is archived; see the repository README |
| Namespace | `https://w3id.org/idte/` |
| Field-level description | `DATA_DICTIONARY.md` |
| Integrity | `MANIFEST.json`, `SHA256SUMS.txt` |

**Two label sets.** The 596 coreference judgements in the graph (v0.1 labels) were made by a language
model (396) or by a person who could see a rule-based suggestion (200); they are not independent. A
blind, adjudicated independent annotation of 731 pairs (two student annotators, not authors; kappa
0.688 on 200 shared pairs; 28 disagreements adjudicated) is included as an additional reference
(`annotation/independent_pair_labels.csv`), with baseline and GraphSAGE results against both label
sets.

## At a glance

| | Count |
|---|---|
| NCB bulletins | 77 (28 June to 16 September 2026) |
| News articles | 1,028 from 138 newspaper domains |
| Event mentions | 2,868 (1,622 Hindi, 1,246 English) |
| Real-world events | 2,756; 98 with 2 or more mentions, 49 across articles |
| Coreference judgements | 596: 147 same event, 440 different, 9 uncertain |
| RDF triples | 71,596 (SHACL-valid; Turtle and JSON-LD) |
| Splits (mentions) | train 2,007 / dev 431 / test 430, leakage-free |

Mentions by type: drug seizure 1,531; arrest 1,147; drug trafficking 136; liquor seizure 36; drug
cultivation 16; other 2.

## What is in the package

| Folder | Content |
|---|---|
| `rdf/` | The graph (`events.ttl`, `events.jsonld`), the `dte:` vocabulary, SHACL shapes, the export report |
| `queries/` | Seven SPARQL queries: use cases (double counting, cross-lingual events, provenance) and quality checks |
| `splits/` | Train/dev/test assignment of mentions, pairs and events; leakage checks |
| `baselines/` | Rule and logistic-regression baselines on the fixed split; `independent/`: against the independent labels |
| `gnn/` | GraphSAGE edge classifier, five seeds; `independent/`: against the independent labels |
| `annotation/` | Guidelines, the independent pair labels and the agreement and accuracy report |

The graph reuses SEM (events), GAF (event ↔ mention), PROV-O (extraction provenance), SKOS (event
types and substances), schema.org (articles, quantities) and Dublin Core; `dte:` covers only what they
lack.

## How it was made

1. **Source.** 79 NCB news bulletins (PDF, 5,558 pages), each a compilation of newspaper clippings.
   Release v0.1 uses 77 of them.
2. **Articles.** Pages are segmented into 3,339 articles; articles about drug or liquor enforcement are
   routed to extraction.
3. **Extraction.** OneKE (commit `55f701a`) with `qwen2.5:7b-instruct`, schema version 3, extracts event
   type, trigger, substance, quantity, unit, location, date and agency. Mentions are checked and
   normalised (substance concepts; grams, litres or items).
4. **Coreference.** Blocking proposes 581 candidate pairs of mentions that may describe the same event;
   they are labelled (see above) and clustered into events.
5. **Splits, RDF, baselines.** Leakage-safe split, RDF/JSON-LD export with SHACL validation, and
   baselines. Every step runs in Docker from the project repository.

## Intended uses

- Counting enforcement events without double counting repeated reports (see `queries/02*`).
- Studying cross-lingual (Hindi–English) and cross-document event coreference.
- Benchmarking coreference methods on the fixed split, against both label sets.
- Linking drug-enforcement events to other knowledge graphs through the shared vocabularies.

## Limits and out-of-scope uses

- **Not a complete record.** Coverage is what the NCB chose to compile over 11 weeks, then what the
  pipeline routed and extracted. It is not representative of all drug enforcement in India.
- **Automatic extraction.** Values are model output. On 150 independently checked mentions, argument
  accuracy is 0.53 (quantity) to 0.86 (date), mostly omissions; count events rather than summing
  amounts. Some mentions are yearly totals extracted as one event (`queries/06_large_amounts.rq`).
- **Labels** (see above): against the independent labels, pair F1 of the best baselines falls from
  about 78 to about 56; blocking misses most same-event pairs that share no signal.
- **Not for decisions about individuals.** The resource must not be used to identify, profile or take
  action against any person.

## Privacy and rights

The source articles are copyrighted newspaper reports. This package contains **no article text,
headline, URL, evidence sentence or trigger span**; only identifiers, structured values and the
newspaper's domain. Argument values over 80 characters are dropped because they are usually copied
sentences that can name people. Location and agency values that name or point to a person (an
officer's name or rank, an accused, "from X", "X's house"; `scripts/redact_names.py`) are also dropped:
472 of 4,869 values. The rule is deliberately broad, so some harmless place descriptions are lost too.
Police stations and agencies remain. A restricted package with text exists for authorised project use
only and is not distributed.

## Maintenance

| | |
|---|---|
| Maintainer | The first author (GitHub `Arunyaiitm`) |
| Issues | GitHub issue tracker of the public repository |
| Versioning | Each release gets a Zenodo version and DOI. v0.2 is planned to add the second part of the bulletins (Working B), with the same blind annotation |
| Support period | At least three years after publication |

## Citation

Cite the Zenodo DOI of the release (see `CITATION.cff` in the repository); the resource paper is
under review at ESWC 2027.
