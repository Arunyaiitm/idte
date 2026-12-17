# Annotation tool (`annotation/annotation_ui.html`)

A simple tool for the people who label or verify the IDTE data. They load the files of the
annotation package, answer item by item, and save a CSV that `scripts/score_annotation.py`
accepts. Tracked in a separate GitHub issue (the annotation-UI issue, opened after issue #10).

Part of step 8 of the [method flow](../README.md#method-flow). The package, the guidelines and
the scorer are described in [annotation/README.md](README.md) and [GUIDELINES.md](GUIDELINES.md).

## Contents

1. [In brief](#1-in-brief)
2. [For annotators](#2-for-annotators)
3. [For the coordinator](#3-for-the-coordinator)
4. [How the code is organised](#4-how-the-code-is-organised)
5. [Rules it enforces](#5-rules-it-enforces)
6. [Tests](#6-tests)
7. [Limitations and possible next steps](#7-limitations-and-possible-next-steps)

## 1. In brief

- **One file, nothing to install.** `annotation_ui.html` opens in any recent browser (Chrome,
  Firefox, Edge, Safari) by double-clicking. No server, no internet, no Python. Nothing leaves
  the computer.
- **Two tasks**, chosen automatically from the file loaded:
  - Task 1, `pairs_annotator_A.csv` / `pairs_annotator_B.csv`: are two mentions the same event?
  - Task 2, `mentions_sample.csv`: is the extracted event, and each extracted field, correct?
- **Prepare or verify.** Load the blank package file to annotate, or a saved file to continue,
  review or correct earlier answers. The "Done" and "With problems" filters make review quick.
- **Blind.** It shows only what the package files contain. It never shows earlier labels, scores
  or model suggestions.
- **Safe output.** Only the answer columns can change, so the scorer's content check still
  passes. The saved CSV has the same columns in the same order, UTF-8 with BOM, so Excel shows
  Hindi correctly.

## 2. For annotators

1. Open `annotation_ui.html` in a browser.
2. Type your name at the top. It is written on every row you answer, together with today's date.
3. Drop or choose your task file, and `articles.csv` for the full articles.
4. For each item, read both sides (or the mention), open **Full article** if needed, and answer:
   - Task 1: **Same event**, **Different event** or **Uncertain**, plus a one-line reason
     (required for same event and uncertain).
   - Task 2: **Yes / No** for "is this an event"; for Yes, one of CORRECT, WRONG, MISSING,
     EMPTY_OK, NA per field, and corrections for anything wrong or missing; for No, a reason.
5. **Save CSV** downloads the file, named after you, e.g.
   `pairs_annotator_A_Priya_Sharma.csv`. Send that file to the coordinator.

Keys: ← → previous / next, **U** next item to do, **1 / 2 / 3** label (Task 1),
**Y / N** event or not (Task 2), **Ctrl+S** (⌘S) save.

Work is also kept in the browser as you go. If the browser closes, open the tool, load the same
task file, and it offers to restore the unsaved answers. This draft lives only in that browser,
so **Save CSV** is still the real copy.

Two made-up practice examples (one per task) are on the start page. They are not part of the
package.

## 3. For the coordinator

1. Build the package as before ([annotation/README.md §1](README.md#1-build-the-package-once)).
2. Send each annotator their files (§2 there), `GUIDELINES.md` and `annotation_ui.html`.
   The tool works the same if annotators prefer Excel; both produce the same columns.
3. Score the returned files with `scripts/score_annotation.py` as before
   ([§3](README.md#3-check-progress-and-score)). No change is needed there.

Verification: a checker can load a filled file, filter **Done**, and change answers. A changed
row is stamped with the checker's name and date. For independent labels, keep the two annotators'
files separate; the adjudication step of the scorer stays as it is.

Copyright: the package files hold article text and stay under `data/` (never committed). The
tool itself holds no data and is committed.

## 4. How the code is organised

All in [annotation_ui.html](annotation_ui.html), about 500 lines, no libraries.

| Part | What it does |
|---|---|
| `<style>` | Layout and colours, light and dark (follows the system; ◐ button switches) |
| `<script id="core">` | Pure functions with no page access, shared with the tests (below) |
| second `<script>` | The page: loading, list, item view, answers, draft, save, keys |

Core functions:

| Function | Purpose |
|---|---|
| `parseCSV(text)` / `toCSV(header, rows)` | RFC 4180 CSV with BOM, quotes, newlines in fields; output keeps column order, adds BOM, uses CRLF like the package |
| `detectKind(header)` | `pairs`, `mentions` or `articles` from the column names; any other file is refused |
| `rowProblems(kind, row)` | The same checks as `validate()` in `score_annotation.py` (§5), shown under each item |
| `setAnswer(kind, row, changes, name, date)` | The only function that changes a row: answer columns only, stamps name and date, clears field answers when Task 2 is No |
| `savedName(file, name)` | Output file name with the annotator's name |
| `answerOf`, `today` | Small helpers |

Constants at the top of the core (`LABELS`, `IS_EVENT`, `FIELD_VALUES`, `MENTION_FIELDS`,
`NOT_A_PERSON`, `DATE_RE`, `ANSWER_COLS`) copy those of `make_annotation_package.py` and
`score_annotation.py`; `tests/test_annotation_ui.py` fails if they drift apart.

Page state is one object `S`: task kind, header, rows, file name, articles by id, current item.
The browser draft is stored under the key `idte-annotation:<kind>:<first item id>:<rows>` and
holds the answer columns only.

To add a field to Task 2: add it to `MENTION_FIELDS` in `make_annotation_package.py` and in the
core, then run the tests.

## 5. Rules it enforces

The same as `score_annotation.py`, so a file that shows no problems in the tool passes the scorer:

- label one of SAME_EVENT, DIFFERENT_EVENT, UNCERTAIN; a reason for SAME_EVENT and UNCERTAIN;
- is_event YES or NO; for YES every field answered with CORRECT, WRONG, MISSING, EMPTY_OK or NA;
  for NO a reason;
- annotator filled and a person's name (names like Claude, GPT, Qwen, model, bot are refused);
- annotated_on as YYYY-MM-DD;
- text columns unchanged (the tool cannot edit them).

## 6. Tests

| File | Runs where | Checks |
|---|---|---|
| [tests/annotation_ui.test.mjs](../tests/annotation_ui.test.mjs) | host, Node 18+ (`node tests/annotation_ui.test.mjs`) | CSV round trip (quotes, newlines, Hindi, BOM, LF), file detection, every scorer rule, only answer columns change, file name, no network |
| [tests/test_annotation_ui.py](../tests/test_annotation_ui.py) | container or host | labels, values, fields, patterns and answer columns equal the package and scorer; no network; runs the Node tests when Node is installed |

End-to-end check (2026-12-06): the real package files were filled through the tool's own code
(`node tests/annotation_ui.test.mjs PACKAGE_CSV OUT_CSV`) and checked with the scorer's
`validate()`: 731 (A), 200 (B) and 150 (mentions) items, no problems, content hashes unchanged.
Both task views were also checked by hand in Chrome, in light and dark mode.

## 7. Limitations and possible next steps

- One person per file; no shared server or live merging. This keeps it simple and offline.
- The browser draft is per browser and per computer.
- Possible additions if needed: an adjudication view (both annotators' answers side by side,
  writing `adjudication.csv`), and a timer per item to report annotation effort in the paper.
