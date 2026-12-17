# IDTE: Indian Drug-Trafficking Events

A multilingual (Hindi and English), provenance-aware event knowledge graph of drug-enforcement
events, built from the news bulletins of India's Narcotics Control Bureau (NCB), with the code that
builds and evaluates it.

| | |
|---|---|
| Resource type | Dataset (event knowledge graph) and software |
| Version | 0.1.0 |
| Licence | Data, annotations and RDF: CC BY 4.0 ([`release/LICENSE-DATA.md`](release/LICENSE-DATA.md)); code: MIT ([`LICENSE`](LICENSE)) |
| DOI | Zenodo DOI: added on archiving |
| Namespace | `https://w3id.org/idte/` (vocabulary `https://w3id.org/idte/vocab#`) |
| Dataset card | [`release/DATASET_CARD.md`](release/DATASET_CARD.md) |
| Data dictionary | [`release/DATA_DICTIONARY.md`](release/DATA_DICTIONARY.md) |

## What is here

| Path | Content |
|---|---|
| [`release/package/`](release/package/) | **The text-free data release v0.1**: RDF graph (Turtle and JSON-LD, 71,596 triples), vocabulary, SHACL shapes, SPARQL queries, splits, independent pair labels, baseline and GraphSAGE results, manifest and SHA-256 checksums |
| [`rdf/`](rdf/) | Vocabulary (`vocab.ttl`), SHACL shapes (`shapes.ttl`), example queries |
| [`scripts/`](scripts/) | The pipeline: segmentation, routing, extraction (OneKE), checks, coreference, splits, RDF export, baselines, GNN, packaging |
| [`config/`](config/) | Routing rules, extraction schema, coreference settings |
| [`annotation/`](annotation/) | Annotation guidelines and the offline annotation tool |
| [`validation/`](validation/) | Committed reports of every evaluated step: counts, scores and checksums, no text |
| [`benchmarks/event_coreference/`](benchmarks/event_coreference/) | Reproduction of a published ECB+ coreference system, used as a regression check |
| [`tests/`](tests/) | 17 test files: 221 checks and 34 unit tests |
| [`docs/`](docs/) | The page that `https://w3id.org/idte/` resolves to |
| [`RESULTS.md`](RESULTS.md) | All measured results |

## The data in brief

- 79 NCB news bulletins (5,558 PDF pages) segmented into 3,339 articles; release v0.1 uses 77
  bulletins: 1,028 articles from 138 newspaper domains, 57% in Hindi.
- 2,868 event mentions (drug seizure, arrest, trafficking, liquor seizure, cultivation) with
  substance, quantity, place, agency and date, grouped into 2,756 real-world events.
- 596 coreference judgements in the graph (v0.1 labels, not independent) and 731 blind,
  adjudicated independent pair labels (kappa 0.688) as an additional reference.
- Reused vocabularies: SEM, GAF, PROV-O, SKOS, schema.org, Dublin Core, DCAT, VoID.

Check a copy of the package: `cd release/package && sha256sum -c SHA256SUMS.txt`.

## What is not here

No bulletin PDFs, article text, headlines, supporting sentences, source URLs or raw model output:
the articles are the copyright of their newspapers. Location and agency values that name or point
to a person are left out of the public graph (`scripts/redact_names.py`). Researchers who lawfully
hold the source bulletins can rebuild the restricted layers with the code; the identifiers link the
two.

The data describe allegations reported in the press, not convictions. Do not use them to identify,
profile or take action against any person.

## Rebuild

The pipeline runs in Docker (`Dockerfile`, `docker-compose.yml`; Python dependencies in
`requirements.txt`). Every step except the language-model extraction is deterministic. The source
bulletins are not distributed; place them under `data/` (git-ignored) to rerun the pipeline.

```bash
docker compose build
docker compose run --rm drug-trafficking-dev python tests/test_redact_names.py      # tests that need no data
docker compose run --rm drug-trafficking-dev python scripts/export_rdf.py --name working-a
docker compose run --rm drug-trafficking-dev python scripts/make_public_package.py --name working-a
```

## Citation

Please cite the Zenodo DOI of the release ([`CITATION.cff`](CITATION.cff)). The resource paper is
under review at ESWC 2027.

## Maintenance

Issues: the issue tracker of this repository. Maintained by the first author for at least three
years after publication; superseded versions remain available under their DOI.
