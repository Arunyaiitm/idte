# Event extraction — NCB bulletin articles → structured event mentions

Pipeline: **article text → OneKE → structured event mentions**.

Everything here runs locally (Docker + Ollama). Raw article data and run
outputs under `data/` are git-ignored and never committed.

Steps 2–5 of the [method flow](README.md#method-flow). Stage numbers in this file map to the
steps there as: stage 2 → step 2, stage 2b → step 3, stage 3 → step 4, stage 3b → step 5.
Previous step: text extraction ([scripts/README.md](scripts/README.md)). Next step: event
coreference ([README_coreference.md](README_coreference.md)). Results:
[RESULTS.md §2–4](RESULTS.md#2-text-extraction-and-articles).

## Contents

- [Stages](#stages)
- [Stage 2 — article segmentation](#stage-2--article-segmentation)
- [Stage 2b — routing: working set and issue set](#stage-2b--routing-working-set-and-issue-set)
- [Stage 3 — OneKE event extraction](#stage-3--oneke-event-extraction)
  - [Run it (Docker)](#run-it-docker)
  - [Schema](#schema)
  - [Outputs](#outputs)
  - [Automatic checks (Stage 3b)](#automatic-checks-stage-3b)
  - [Tests](#tests)
- [It runs locally — no API key, no GPU](#it-runs-locally--no-api-key-no-gpu)
  - [Six upstream bugs this works around](#six-upstream-bugs-this-works-around)
  - [Choice of model](#choice-of-model)
  - [Pilot runs](#pilot-run--5-articles-qwen25-coder3b-historical)
  - [What to try next, in order](#what-to-try-next-in-order)
- [Licensing note](#licensing-note)

---

## Stages

| # | Stage | Script | Output |
|---|---|---|---|
| 1 | bulletin PDFs → page text | `scripts/extract_ncb_bulletins.py` | `bulletins.jsonl` (5,558 pages) |
| 2 | page text → articles | `scripts/segment_bulletin_articles.py` | `articles.jsonl` (3,339 articles) |
| 2b | articles → working set + issue set | `scripts/route_articles.py` | `routing/working_a.jsonl`, `working_b.jsonl`, `issue_cases.jsonl` |
| 3 | articles → event mentions | `scripts/extract_events_oneke.py` | `event_runs/<run>/event_mentions.jsonl` |
| 3b | event mentions → accepted + issue articles | `scripts/check_event_mentions.py` | `event_runs/<run>/accepted_mentions.jsonl`, `issue_articles.jsonl` |

All outputs live in `data/processed/ncb_bulletins/`.

Stage 1 is the collaborator's script. Stages 2 and 3 were added here.

Stage 1 now reads PDFs with PyMuPDF instead of pypdf. pypdf garbled the Hindi
in 1,155 of 1,603 Hindi articles (`910 Ťाम … िगरɞार` for `910 ग्राम … गिरफ्तार`);
with PyMuPDF none are garbled. The 67 pages still unreadable are bulletin index
pages set in a legacy Mangal encoding, and no article falls on them.

**Native text is kept unchanged.** PyMuPDF repeats some Devanagari vowel signs
(`ग्रााम`). Each page record in `bulletins.jsonl` carries both:

| Field | Contents |
|---|---|
| `text` | Native text exactly as PyMuPDF returned it (also `text/*.txt`) |
| `text_normalized` | `text` with repeated identical Devanagari signs collapsed to one |
| `normalization` | Transformations applied: `["collapse_repeated_devanagari_signs"]` (empty for pypdf) |
| `normalization_changes` | Number of runs collapsed on the page |

Over the corpus: 1,649 of 5,558 pages differ, 19,740 runs collapsed. Stage 2
segments `text_normalized` (then NFKC + whitespace collapse per line), and
records `page_text_field` in `segmentation_report.json`. Moving the
normalisation out of `text` left `articles.jsonl` and the routing outputs
byte-identical (same SHA-256). Tests: `tests/test_extraction.py`. The pypdf
outputs are kept in `data/processed/ncb_bulletins_pypdf/`, and
`--engine pypdf` reproduces them exactly.

---

## Stage 2 — article segmentation

```bash
bash scripts/segment_bulletin_articles.sh
```

Pages are grouped into articles by locating the publisher URL that the bulletin
prints beneath every headline. The line above the URL is the headline; text
after it is the body, continuing across pages until the next headline/URL pair.

Result of the current run:

```
Bulletins:        79
Pages read:       5558
Articles:         3339
Short (<200 ch):  12
No articles:      1   (NCB_News_Bulletin_2026-09-05_id701.pdf)
```

`id701` is the known image-only bulletin — it carries no extractable text and
would need OCR.

One record per line:

| Field | Meaning |
|---|---|
| `article_id` | `{bulletin_date}_p{start_page:03d}` |
| `source_file`, `bulletin_date` | Which bulletin it came from |
| `source_page`, `start_page`, `end_page`, `pages` | Where in that bulletin |
| `headline` | As printed |
| `source_url` | **Original publisher URL** — the citation anchor |
| `text`, `char_count`, `is_short` | Article body and length |

URLs wrap across PDF lines. An earlier version left **641 of 3,338 (19%)**
truncated; they are now rejoined, and the count is 0. The rejoin stops at the
site's own domain, an author link or an email printed under the URL, so those
are not glued on.

---

## Stage 2b — routing: working set and issue set

Not every article reports a specific seizure or arrest. Court verdicts on old
cases, meetings, awareness drives, statistics roundups and long feature pieces
produce wrong or empty events. These go to an **issue set**, kept aside for
manual annotation later; OneKE runs on the **working set** only.

```bash
docker compose exec drug-trafficking-dev python scripts/route_articles.py
```

Rules are keyword patterns on the headline, in `config/routing_rules.yaml`,
applied in order (first match wins). Rules v2 on 3,339 articles:

| Route | Reason | Articles |
|---|---|---|
| working_a | drug + action (seized, गिरफ्तार, बरामद…) + quantity in headline | 1,124 |
| working_b | drug + action, no quantity (or only a money value) | 1,102 |
| issue | `drug_no_action` — drug mentioned, no seizure/arrest | 524 |
| issue | `court_case` — sentenced, सजा, जमानत… | 242 |
| issue | `non_event` — meetings, awareness, roundups of many cases | 212 |
| issue | `unclear` — no drug term in headline | 77 |
| issue | `long_article` — over 6,000 characters | 58 |

Set A carries `headline_quantity` (e.g. `2.6 किलो`), so its extractions can be
checked against the headline automatically. Money ("Rs 29 lakh") is not a
quantity and sends an article to set B.

Each output line is the full article record plus `route`, `route_reason` and
`headline_quantity`, so it can be fed straight to Stage 3:

```bash
docker compose exec drug-trafficking-dev python scripts/extract_events_oneke.py \
  --input data/processed/ncb_bulletins/routing/working_a.jsonl --pick-random 50 --run-name working-a-50
```

`routing/review_sample.csv` holds 7 articles per reason with blank
`route_correct` / `correct_route` / `note` columns, for checking the rules by
hand. `tests/test_routing.py` pins 17 hand-checked headlines, including the
ones earlier rule versions got wrong. The rules are a filter, not a classifier:
some roundups still reach set B, and some real seizures land in
`drug_no_action`. Checks after extraction catch the first; the second is
recovered from the issue set by annotation.

---

## Stage 3 — OneKE event extraction

### Run it (Docker)

One-time setup on the host. The model runs in Ollama on the host, where it can
use the Mac's GPU; the container reaches it at `host.docker.internal:11434`.

```bash
ollama serve                      # if not already running
ollama pull qwen2.5:7b-instruct
docker compose build
docker compose up -d
```

The pipeline:

```bash
docker compose exec drug-trafficking-dev \
  python scripts/extract_events_oneke.py --pick-random 20 --run-name pilot-20
```

Plumbing check without OneKE or a model (writes what would be sent):

```bash
docker compose exec drug-trafficking-dev \
  python scripts/extract_events_oneke.py --backend dry --pick-random 20 --run-name dry-20
```

The image installs OneKE at a pinned commit in `/opt/OneKE` (see
`Dockerfile`), so every run uses the same extractor code. OneKE's GPU-only
dependencies (`vllm`, `bitsandbytes`) are skipped and torch is CPU-only.

Start small. The default model is `qwen2.5:7b-instruct` at ~26–32 s per
article: Working A (1,124 articles) is about 8–10 hours, all 3,339 about
24–30 hours. Prefer `--pick-random N` over `--limit N`: each bulletin opens
with policy and awareness pieces, so the first N articles are not
representative. `--pick-random` is reproducible via `--seed` (default 13). To
rerun specific articles, pass `--article-ids 2026-08-23_p041,2026-07-12_p020`.

Useful flags: `--backend {local,dry}`, `--model`, `--base-url`, `--mode`,
`--max-tokens`, `--limit`, `--pick-random`, `--seed`, `--article-ids`,
`--run-name`, `--overwrite`, `--resume`, `--sample-size`, `--max-chars`.

**Long runs.** If a run is interrupted (the laptop sleeps, Docker stops, Ctrl-C), rerun
the same command with `--resume`: finished articles are kept, a half-written line or an
unfinished article is dropped, and articles that raised (e.g. a timeout) are retried.
`run_report.json` is written once all articles are done, with counts over all sessions
(`resumed_with_articles_done`). Keep the Mac plugged in with the lid open; `caffeinate -dims`
in front of the command stops idle sleep but not sleep on lid close or low battery.

Outside Docker the same script runs with OneKE's own environment:
`~/Desktop/OneKE/.venv/bin/python scripts/extract_events_oneke.py ...`
(setup under *It runs locally* below).

### Schema

`config/oneke_event_schema.yaml` defines the extraction target. OneKE takes a
constraint of the form `{event_type: [arguments]}`:

```yaml
event_types:
  drug_seizure:     [substance, quantity, unit, location, date, agency]
  drug_trafficking: [substance, quantity, unit, location, date, agency]
  arrest:           [substance, quantity, unit, location, date, agency]
  drug_cultivation: [substance, quantity, unit, location, date, agency]
```

The instruction tells the model to extract **every** event in an article
separately, to use only values stated in the text (no inference, no unit
conversion, no name normalisation), to omit absent arguments rather than guess,
and to keep values in the language of the text.

Edit this file to change the extraction target. Bump `schema_version` when you
do — it is recorded in every run report so runs stay traceable.

The text sent to the model is the headline followed by the body, since
headlines often state the quantity and place. Articles over `--max-chars`
(6,000) are truncated; the run report counts them.

### Outputs

Every run writes to its own folder, `data/processed/ncb_bulletins/event_runs/<run-name>/`,
and refuses to reuse one without `--overwrite` (or `--resume` for an interrupted run),
so runs never overwrite each other.

| File | Contents |
|---|---|
| `event_mentions.jsonl` | One event mention per line |
| `event_mentions_sample.json` | First `--sample-size` mentions, pretty-printed for reading by hand |
| `oneke_raw.jsonl` | Per article: OneKE's result, its trajectory, and every raw model prompt/response |
| `oneke_failures.jsonl` | Exceptions, malformed outputs, and events with no type |
| `run_report.json` | Command, article ids, model, OneKE commit, schema version, counts, timing |

Each mention carries:

| Field | Meaning |
|---|---|
| `mention_id` | `{article_id}_m{NN}`, stable across reruns |
| `article_id`, `source_file`, `source_page`, `bulletin_date`, `source_url` | Provenance |
| `event_type`, `event_trigger` | As OneKE returned them |
| `arguments` | Schema fields the model filled, values unaltered |
| `unmapped_arguments` | Fields outside the schema, kept rather than dropped |
| `evidence_text`, `evidence_source` | Supporting sentence from the article (see below) |
| `raw_oneke_output` | The event exactly as OneKE returned it |
| `extractor` | Tool, OneKE commit, model, mode, schema version |

**Evidence.** OneKE's EE output has no evidence field. The script locates it in
the article instead: the sentence containing the trigger
(`evidence_source: trigger_sentence`), else the sentence containing the most
argument values (`argument_sentence`), else nothing (`none`). Evidence is
always a verbatim sentence from the article, never generated text.

**Failures.** An article whose output contains no events is not a failure
(policy and awareness pieces should yield none); it is counted under
`articles_without_events`. Logged to `oneke_failures.jsonl`:

- `exception`: OneKE or the model call raised (with the model calls made so far)
- `malformed_output`: OneKE returned something that is neither events nor an empty result
- `malformed_event`: an event with no type, skipped

Articles are read-only: the script never writes to `articles.jsonl`.

### Automatic checks (Stage 3b)

```bash
docker compose exec drug-trafficking-dev python scripts/check_event_mentions.py working-a-50
```

Rejects single mentions with no arguments, seizures without substance or
quantity, and mentions with no supporting sentence. Sends a whole article to
`issue_articles.jsonl` if extraction failed, nothing usable came out, or the
headline's quantity is not matched by one seizure or a total of several (units
converted; 5% either way, up to 15% above a rounded-down headline; a weight in
the headline must be matched by a weight). Writes new files into the run
directory and changes nothing else. Tests: `tests/test_checks.py`.

**Run `working-a-50`** (qwen2.5:7b-instruct, 50 random set-A articles, 26 s/article):
0 failures, 121 mentions; **47/50 articles pass**, 113 mentions accepted.
The 3 flagged articles were read by hand and are all real model errors:
the quantity put on the arrest instead of the seizure (429 ग्राम), no seizure
event at all (9.7 ग्राम स्मैक), and only the liquor extracted from
"62 किलो गांजा और 31 लीटर देसी शराब". Of 12 passed articles read by hand, all
had substance, quantity, location and agency right; duplicates of the same
seizure remain (coreference, later stage). The first version of the check
flagged 4 correct articles (headline totals of two cases, headlines rounded
down) and passed the liquor one; those cases are now tests.

**Liquor (schema v3).** Per the professor on issue #3, liquor is its own
category: event type `liquor_seizure`, same fields. The schema instruction tells
the model so, but on the 20 working-set articles that mention liquor it
followed it for only 10 of 31 liquor mentions. The checker therefore relabels a
`drug_seizure` whose substance is only alcohol (शराब, liquor, beer…) as
`liquor_seizure`, keeping the model's label in `event_type_original`. Mixed
lists (`["हेरोइन", "शराब"]`) are left alone. Run `liquor-20`: 0 failures, 12
mentions relabelled, 19/20 articles pass; the one flagged merged heroin and
liquor into one event. `working-a-50` is unchanged at 47/50.

### Tests

```bash
docker compose exec drug-trafficking-dev python tests/test_oneke_parser.py
```

OneKE wraps its result differently depending on mode and version
(`event_list`, `events`, `result.events`, `data.output.event_list`, a bare
list, or JSON inside prose). The tests pin that down, plus OneKE's own
`event_trigger`/`event_argument` shape, Hindi pass-through, evidence lookup,
and the line between "no events" and "malformed output".

---

## It runs locally — no API key, no GPU

The GPU/API-key blocker is resolved. OneKE talks to any OpenAI-compatible
server, and **Ollama** provides one on this machine. Setup outside Docker:

```bash
git clone https://github.com/zjunlp/OneKE.git ~/Desktop/OneKE
git -C ~/Desktop/OneKE checkout 55f701a5d99d76bbad092bd2552d45a82199e516
cd ~/Desktop/OneKE && python3.11 -m venv .venv
./.venv/bin/pip install -r requirements.txt   # skip vllm + bitsandbytes on macOS
./.venv/bin/python -c "import nltk; nltk.download('punkt_tab')"
```

OneKE is cloned **outside** this folder on purpose, so a large third-party
repo is never swept into a commit. `scripts/extract_events_local.py` was the
first local prototype; `extract_events_oneke.py` supersedes it.

### Six upstream bugs this works around

All six were found by running it; each one silently produces nothing or
garbage.

1. **A hardcoded development proxy.** `src/models/llm_def.py` sets
   `http_proxy=http://127.0.0.1:7890` at import time. Nothing listens there, so
   every request dies with "Connection refused" — including requests to a
   server on your own machine. Confusingly, a raw TCP connect still succeeds,
   so the port looks healthy.
2. **`run.py` extracts nothing.** It returns early unless the config has a
   `construct:` section, and OneKE's own `examples/config/EE.yaml` has none.
   The documented `--config` path is therefore dead; we drive the `Pipeline`
   API directly instead.
3. **`LocalServer` hardcodes `max_tokens=1024`.** A reasoning model spends that
   entire budget thinking and returns empty content, which makes OneKE crash on
   a `None`. The budget is now configurable and empty responses are rejected.
4. **The JSON parser mangles non-ASCII.** `extract_json_dict` runs responses
   through `.decode('unicode_escape')`, turning `चरस` into `à¤\x9aà¤°à¤¸` and `₹`
   into `â\x82¹`. Half the articles are Hindi. It is replaced with a parser
   that reads the JSON as-is.
5. **The instruction is discarded.** For EE, `Pipeline` overwrites the
   caller's instruction with "Extract the Events in the given text." Ours is
   now installed as OneKE's default so it reaches the model.
6. **Only the last event survives.** The same parser matches `{...}` objects
   and keeps the last one. Models answer EE with a bare list of events, so a
   four-event answer came back as its fourth event. In the first two pilots the
   models returned 58 and 62 events and OneKE kept 20 of each. The replacement
   decodes the whole JSON value.

All six are handled in `scripts/oneke_engine.py`.

### Choice of model

| Model | Per article | Notes |
|---|---|---|
| `qwen3:4b` | 128 s | Reasoning model — burns the token budget thinking, often returns nothing |
| `qwen2.5-coder:3b` | ~18–23 s | Non-reasoning, always returns parseable JSON; values often in the wrong field |
| `qwen2.5:7b-instruct` | ~26–32 s | **Default.** Same JSON reliability, cleaner fields, separates distinct events |

A reasoning model is the wrong tool here. **`qwen2.5:7b-instruct` is the
default production model** (`DEFAULT_MODEL` in `scripts/oneke_engine.py`),
chosen on the 20-article comparison below; `working-a-50` and `liquor-20` were
run with it. Pass `--model qwen2.5-coder:3b` to reproduce the 3B runs.

### Pilot run — 5 articles (`qwen2.5-coder:3b`, historical)

```
articles 5 · mentions 10 · failures 0 · 22.7 s/article
```

**The pipeline works. The 3B model is not good enough.** From the 10 mentions:

- correct: `methamphetamine tablets / 50,000 / tablets / Khowai district / Assam Rifles`
- `substance: "Narcotic Drugs and Psychotropic Substances (NDPS) Act"` — a law, not a substance
- `substance: "drug-related violence"`, copied into `quantity` and `unit` too
- `location: "Nagaland Police"` — an agency in the location field
- `quantity: "over Rs 5 crore", unit: "Rs"` — a cash value, not a drug quantity
- a `drug_cultivation` event invented for an article that describes no cultivation

Roughly **1–2 of 10 are clean**. That is not good enough to build a knowledge
graph on, and the failure mode is dangerous: the output is well-formed JSON, so
nothing downstream complains — the errors only show up when a human reads them.

### Pilot runs — the same 20 random articles, in Docker

Seed 13, schema v2, OneKE `55f701a`, after the bug-6 fix. Runs in
`event_runs/pilot-20-fixed-*`. (`pilot-20` and `pilot-20-qwen7b` predate the
fix and show one event per article for that reason only.)

| | `qwen2.5-coder:3b` | `qwen2.5:7b-instruct` |
|---|---|---|
| Event mentions | 68 | 71 |
| Failures / malformed | 0 / 0 | 0 / 0 |
| Main seizure right (substance + quantity), 16 news articles | 16 | 16 |
| Second distinct event found (Changlang heroin; Solan's two cases) | no | yes |
| Values in the wrong field (agency as location, bike as substance, head-count as quantity, clause as date) | frequent | rare |
| Seconds per article | 18 | 32 |
| Full corpus (3,339 articles) | ~17 h | ~30 h |

Read by hand against the articles. This is a 20-article reading, not a
gold-standard score.

Both models get the headline facts. The 7B model keeps fields cleaner and
separates distinct operations in one article. Problems common to both:

- **Duplicates.** One seizure is often reported several times (the 7B model
  lists the Tripura 362 kg seizure nine times). Merging them is coreference,
  which is out of scope for this stage.
- **No "no events".** Articles with no new operation still yield events:
  statistics tables become seizures (Dakshina Kannada), a coordination meeting
  yields empty events (NCB JCC meet).
- **Past cases.** Court sentences report the original seizure with its old
  date (2020, 2022). That is what the text says; whether it counts as an event
  is a schema decision.

### What to try next, in order

1. ~~A larger instruct model~~ — done: `qwen2.5:7b-instruct` is now the default.
   `llama3.1:8b` is untested.
2. A hosted model (DeepSeek) for a quality ceiling to compare against. Worth
   doing on a 50-article sample even if the full run stays local.
3. Whichever model is chosen, **read a 30–50 article sample by hand** and count
   the error types above before running all 3,338.

Accuracy has not been measured against a gold standard — the comparison above
is a read of 10 mentions, which indicates the size of the problem, not a score.

## Licensing note

NCB bulletins reproduce third-party newspaper articles, and that copyright
stays with the original publishers. Extraction, annotation and analysis within
the research group are fine. **Do not redistribute the raw article text.** For
any public release, publish the annotations plus `source_url` — every record
carries its original URL for this reason.
