# Scripts: pipeline code

All processing code of the pipeline. This README documents **step 1, text extraction**, in
detail (as the slide deck asked), the helper scripts, and gives a map of every script with the
README that documents it.

Back to the [method flow in the repository README](../README.md#method-flow). Next step:
segmentation into articles ([README_oneke.md](../README_oneke.md#stage-2--article-segmentation)).

All scripts run inside the Docker container, with the repository mounted at `/app`. Every Python
script starts with a docstring that explains what it does, its inputs, outputs and options
(`python scripts/<name>.py --help`).

## Contents

1. [Map of all scripts](#1-map-of-all-scripts)
2. [Step 1: raw text extraction](#2-step-1-raw-text-extraction)
   - [Algorithm](#algorithm)
   - [Run it](#run-it)
   - [Outputs](#outputs)
   - [Results](#results)
3. [Helper scripts](#3-helper-scripts)
   - [Inspect the collaboration zip](#inspect-the-collaboration-zip)
   - [Import the Issue #2 shared data](#import-the-issue-2-shared-data)
   - [Audit the Issue #3 branch](#audit-the-issue-3-branch)
   - [Inspect the seizure spreadsheet](#inspect-the-seizure-spreadsheet)

---

## 1. Map of all scripts

Steps are numbered as in the [method flow](../README.md#method-flow).

| Step | Script | What it does | Documented in |
|---|---|---|---|
| 1 | `extract_ncb_bulletins.py` (`.sh`, `step1_raw_textextract.sh`) | Bulletin PDFs → page text | [this file](#2-step-1-raw-text-extraction) |
| 2 | `segment_bulletin_articles.py` (`.sh`) | Pages → articles | [README_oneke.md](../README_oneke.md#stage-2--article-segmentation) |
| 3 | `route_articles.py` | Articles → Working A / Working B / issue set | [README_oneke.md](../README_oneke.md#stage-2b--routing-working-set-and-issue-set) |
| 4 | `extract_events_oneke.py` (`.sh`), `oneke_engine.py` | Articles → event mentions with OneKE and a local model | [README_oneke.md](../README_oneke.md#stage-3--oneke-event-extraction) |
| 5 | `check_event_mentions.py` | Automatic checks: accepted mentions, flagged articles | [README_oneke.md](../README_oneke.md#automatic-checks-stage-3b) |
| 6 | `make_validation_bundle.py` | Run outputs → `validation/<run>/` without article text | [validation/README.md](../validation/README.md) |
| 7 | `cluster_event_mentions.py` (`.sh`) | Candidate pairs, review files, labels, event clusters, bundle | [README_coreference.md](../README_coreference.md) |
| 8 | `make_annotation_package.py`, `score_annotation.py` | Blind independent-annotation package; validation, agreement, adjudication | [annotation/README.md](../annotation/README.md) |
| 9 | `make_splits.py` | Leakage-free train / dev / test split | [rdf/README.md](../rdf/README.md#splits) |
| 10 | `export_rdf.py` | RDF (Turtle) and JSON-LD export, SHACL and query validation | [rdf/README.md](../rdf/README.md#rdf-model) |
| 11 | `run_baselines.py`, `coref_metrics.py` | Baselines on the split; MUC, B³, CEAF-e, LEA, CoNLL | [rdf/README.md](../rdf/README.md#baselines-validationbaselines-working-a-v01) |
| 12 | `run_gnn_edge_classifier.py`, `run_gnn_edge_classifier.sh` | GraphSAGE edge classifier: label-free graph, leakage checks, 5 seeds, no-edge ablation | [gnn/README.md](../gnn/README.md) |
| 12 | `run_gnn_pretraining.py`, `run_gnn_pretraining.sh` | The same GNN pre-trained on GVC / ECB+, then fine-tuned; `--text-embeddings` adds sentence embeddings to the node features | [gnn/README.md §14](../gnn/README.md#14-with-pre-training-on-public-data), [§16](../gnn/README.md#16-with-sentence-embeddings-as-node-features) |
| 12 | `run_text_pretraining.py`, `run_text_pretraining.sh` | Multilingual text model (MiniLM cross-encoder) pre-trained on ECB+, then fine-tuned | [gnn/README.md §15](../gnn/README.md#15-a-pre-trained-text-model-pre-trained-on-ecb) |
| – | `extract_events_local.py` | First extraction prototype, superseded by step 4 (kept; removal pending a decision) | – |
| – | `inspect_collaboration_zip.py`, `run_zip_observations.sh` | Inspect the collaboration package | [below](#inspect-the-collaboration-zip) |
| – | `import_issue2_data.sh` | Import and validate the Issue #2 shared archive | [below](#import-the-issue-2-shared-data) |
| – | `audit_issue3_branch.sh` | Auditor's script for the Issue #3 branch | [below](#audit-the-issue-3-branch) |
| – | `inspect_seizure_excel.py` (`.sh`) | Summarise the UNODC seizure spreadsheet | [below](#inspect-the-seizure-spreadsheet) |
| – | `prepare_extracted_data.sh` | Runs step 1 and the spreadsheet summary together | – |
| – | `start_dev_container.ps1` | Starts the container on Windows (`-Build`, `-Shell`) | – |

The ECB+ benchmark has its own scripts in `benchmarks/event_coreference/phase1/`
([README](../benchmarks/event_coreference/README.md)). Tests are in `tests/`
([list](../RESULTS.md#12-tests)).

## 2. Step 1: raw text extraction

**Code:** `extract_ncb_bulletins.py`; shell runners `extract_ncb_bulletins.sh` and
`step1_raw_textextract.sh`.

**What it does:** reads the NCB bulletin PDFs from the collaboration zip and writes their text,
page by page. **No OCR and no translation**: native PDF text only.

### Algorithm

1. **Locate inputs.** Open the collaboration zip in memory; take the files under
   `data_ncb_bulletins/` ending in `.pdf`, sorted by name (79 PDFs).
2. **Date from the file name.** The pattern `NCB_News_Bulletin_(YYYY-MM-DD)_id\d+\.pdf` gives each
   bulletin's `bulletin_date`.
3. **Per-page extraction with PyMuPDF.** Each page is extracted on its own, so a bad page fails
   alone instead of taking the whole PDF down.
4. **Why PyMuPDF, not pypdf.** pypdf garbles Hindi from these bulletins: it emits conjuncts as
   stray Latin glyphs (`Ťाम` for `ग्राम`) and puts the i-matra before its consonant (`िलए` for
   `लिए`), in 1,155 of 1,603 Hindi articles. PyMuPDF reads them correctly. `--engine pypdf`
   reproduces the old output for comparison.
5. **Native text kept; a normalised copy beside it.** PyMuPDF sometimes repeats a Devanagari
   vowel sign (`ग्रााम` for `ग्राम`). A repeated identical sign is never valid Hindi. The native
   text stays unchanged in `text`; `text_normalized` collapses such runs to one sign (regex
   `([ऀ-ःऺ-ॏॢॣ])\1+`). Nothing else is normalised, inferred or translated. Later steps read
   `text_normalized`.
6. **Quality flags.** Per page: empty pages and low-text pages (fewer than 50 characters,
   `--low-text-threshold`). Per PDF: characters, pages and a status (`ok`, `empty_pages:n`,
   `low_text_pages:n` or `pdf_read_failed:…`).
7. **Pages, not articles.** A PDF has only pages; article boundaries are not marked. Step 1
   extracts per page, so every line is traceable to its page; splitting into articles is step 2.

### Run it

```bash
cd /app
scripts/step1_raw_textextract.sh      # or, equivalently: scripts/extract_ncb_bulletins.sh
```

### Outputs

In `data/processed/ncb_bulletins/` (git-ignored):

| Output | What it is |
|---|---|
| `bulletins.jsonl` | One line per page: `pdf_filename`, `bulletin_date`, `page_number`, `text` (native), `text_normalized`, `normalization`, `normalization_changes` |
| `manifest.csv` | One row per bulletin: pages, characters, empty and low-text pages, status |
| `text/<bulletin>.txt` | Native text per bulletin, pages marked `===== Page N =====` |
| `step2_extracted_texts.zip` | Zip of `text/` for sharing (made by `step1_raw_textextract.sh`) |

Example records: [PIPELINE_EXAMPLES.md, step 1](../PIPELINE_EXAMPLES.md#step-1--pdfs--page-text).

### Results

- 79 bulletins → 5,558 pages; 44 to 109 pages per bulletin (median 67).
- 1,649 pages have a normalised copy that differs; 19,740 runs collapsed.
- 67 pages stay unreadable: bulletin index pages set in a legacy Mangal encoding. No article is
  on them.
- Tests: `tests/test_extraction.py` (5 checks).

## 3. Helper scripts

### Inspect the collaboration zip

```bash
cd /app
python scripts/inspect_collaboration_zip.py      # or scripts/run_zip_observations.sh [zip] [output]
```

Reads `/app/tmp/Kalidas-SanjuTiwari-DrugTrafficking-Collaboration.zip` and writes
`/app/observations.txt`: an overview of the package used to plan the work.

### Import the Issue #2 shared data

```bash
cd /app
scripts/import_issue2_data.sh
```

Validates, copies, checksums and extracts the shared Issue #2 archive into the ignored data area
(`/app/data/imports/issue_2/source/` and `.../extracted/data_ncb/processed/ncb_bulletins/`). The
source archive under `/app/tmp` is not changed. The script is deterministic and rerunnable; it
checks archive integrity and the reviewed totals of 79 bulletins and 5,558 page records.

### Audit the Issue #3 branch

Prepare an isolated worktree with Git on the host:

```powershell
git fetch origin arunya
git worktree add --detach tmp/issue3-arunya origin/arunya
```

Then, inside the container:

```bash
cd /app
scripts/audit_issue3_branch.sh
```

The audit does not merge the branch. It reproduces extraction, segmentation and routing, runs the
committed tests and a dry OneKE sample, and writes `/app/data/audits/issue_3/audit_report.txt` and
`audit_summary.json`. The last run (2026-10-28) passed all 12 steps
([HANDOVER.md §10](../HANDOVER.md#10-history-audits-and-decisions)).

### Inspect the seizure spreadsheet

```bash
cd /app
scripts/inspect_seizure_excel.sh
```

Reads `data_undoc_drug_seizures/data.xlsx` from the collaboration zip and writes
`/app/data/processed/seizure_excel_summary.txt` and `.json`: workbook structure, columns,
missing values, inferred types, duplicates, ranges, top values, and example rows with columns that
look personally identifying redacted. The spreadsheet is not used in release v0.1.
