# Annotation guidelines: drug-trafficking events, release v0.1

Thank you for helping. These guidelines are for the people who label the data. Please read them
fully before you start, and keep them open while you work.

You need to read **Hindi and English** news text.

## Contents

- [What you get](#what-you-get)
- [Rules for every task](#rules-for-every-task)
- [Task 1: same event or not?](#task-1-same-event-or-not)
- [Task 2: is the extracted event correct?](#task-2-is-the-extracted-event-correct)
- [When you finish](#when-you-finish)
- [Questions](#questions)

## What you get

| File | What you do with it |
|---|---|
| `pairs_annotator_<letter>.csv` (your letter, e.g. `pairs_annotator_B.csv`) | Task 1: decide whether two event mentions describe the same real event |
| `mentions_sample.csv` | Task 2: check whether an extracted event and its details are correct |
| `articles.csv` | Full text of every article in your files, by `article_id`, for context |

Open the CSV files in Excel or LibreOffice. They are saved as UTF-8, so Hindi displays correctly.
If Hindi looks broken, import the file and choose UTF-8.

## Rules for every task

1. **Work alone.** Do not discuss items with the other annotator until both of you have finished.
2. **Do not use AI tools** (ChatGPT, Claude, Gemini, Google Translate's AI summaries, etc.) to
   decide a label. A dictionary or a normal translation of a word is fine.
3. **Only fill the answer columns** (the empty columns on the right). Do not edit, delete or
   reorder the text columns: the scripts check that they are unchanged. Sorting and filtering
   in Excel is fine.
4. **Fill `annotator` with your own name and `annotated_on` with the date as YYYY-MM-DD**
   (for example 2026-12-05) on every row you label.
5. **Write a short reason** where asked. One line is enough, for example *"same raid, same 2 kg
   ganja, same police station, one in Hindi one in English"*.
6. **Use only what the text says.** Do not search the web for other reports of the event. You
   may open `articles.csv` to read the whole article.
7. When you are unsure after reading the articles, use **UNCERTAIN**. That is a valid answer,
   not a failure.

The files contain no earlier labels, scores or suggestions on purpose. Items are in random
order. Some pairs are obviously different and some are hard; that mix is deliberate.

---

## Task 1: same event or not?

Each row shows two **event mentions**, A and B. A mention is one event that a system found in a
news article: a seizure, an arrest, a trafficking case, a cultivation raid or a liquor seizure.
For each side you see the article, the extracted details (substance, quantity, unit, location,
date, agency), and the sentence it was found in (`evidence`).

The question: **do A and B describe the same real-world event?**

"Same real-world event" means the **same operation at the same time and place**: the same
seizure, or the same arrest. Reported twice is still one event, whether it was reported by two
papers, in two bulletins, in Hindi and English, or twice in one article.

### Labels (column `label`)

| Label | Use when | Reason needed? |
|---|---|---|
| `SAME_EVENT` | A and B are clearly the same operation | yes |
| `DIFFERENT_EVENT` | A and B are clearly different operations | optional |
| `UNCERTAIN` | the text does not let you decide | yes: say what is missing |

### How to decide

Look for agreement on the **core facts**:

- **What:** the same substance (ganja = गांजा = marijuana; smack, chitta and brown sugar are
  street names for heroin);
- **How much:** the same quantity. Small differences in rounding or units are fine (2 kg =
  2000 g; 7.5 g vs 7.50 ग्राम). A clearly different amount usually means a different seizure;
- **Where:** the same place, or one place inside the other (a village inside the same district);
- **When:** the same or a nearby date (news often appears 1–2 days after the raid);
- **Who:** the same accused person (if named) and the same police or agency.

Then decide:

- If the core facts agree and nothing contradicts them, choose **SAME_EVENT**.
- If any core fact clearly differs (another substance, another amount, another place, other
  accused), choose **DIFFERENT_EVENT**.
- If the facts are missing or too vague to tell, choose **UNCERTAIN**.

### Special cases

- **Same article, listed twice.** If one article mentions the same seizure twice (in the
  headline and again in the body), that is SAME_EVENT.
- **Round-up articles.** Some articles list several raids, for example *"Police seized ganja in
  three villages"*. Two raids in different villages are DIFFERENT_EVENT, even if they are in
  the same article, on the same day, by the same police.
- **Seizure vs arrest.** You will only get pairs of the same kind, so you will not be asked to
  link a seizure with an arrest.
- **Follow-up stories.** A later report about the *same* seizure (for example, a court hearing
  about it) is SAME_EVENT only if the mention describes that seizure itself. A new seizure that
  results from it, such as a second raid after questioning the accused, is DIFFERENT_EVENT.
- **Totals and statistics.** *"Police seized 500 kg of ganja this year"* is a total and not one
  event. If one side is such a total, choose DIFFERENT_EVENT and write "total/statistic" as the
  reason.
- **The extraction is wrong.** If the extracted details are wrong, judge the **event described
  in the evidence text and article**, not the wrong values. Say so in the reason, for example
  "extracted quantity wrong, article says 2 kg".

### Examples

These examples are made up to show the rules. They are not taken from the files.

| A | B | Label | Reason |
|---|---|---|---|
| "Police seized 2 kg ganja from a youth at Sonpur bus stand on Monday" (English, 5 Jul) | "सोनपुर बस स्टैंड पर युवक से 2 किलो गांजा बरामद" (Hindi, 6 Jul) | SAME_EVENT | same place, same 2 kg ganja, one day apart, Hindi and English |
| "7.5 ग्राम हेरोइन के साथ आरोपी गिरफ्तार" in Hasanpur | "Hasanpur police nab man with 7.50 g heroin" | SAME_EVENT | same town, same 7.5 g heroin |
| "120 g smack seized in Devgarh" | "120 g smack seized in Kalyanpur" (same article) | DIFFERENT_EVENT | round-up article, two different places |
| "10 kg doda post seized in Bhimpura" | "12 kg doda post seized in Bhimpura" (same day) | DIFFERENT_EVENT | different amounts |
| "Ganja seized near the highway, accused fled" | "Ganja recovered in a raid in the district" (no amount, no place) | UNCERTAIN | no amount or place to compare |
| "NCB seized 50 kg heroin at the port" | "This year, agencies seized 900 kg of heroin" | DIFFERENT_EVENT | B is a yearly total |

---

## Task 2: is the extracted event correct?

Each row of `mentions_sample.csv` is one event that the system extracted from an article. You see
the article headline, the evidence sentence, and the extracted values. Read the evidence, and the
full article in `articles.csv` if needed.

### Column `is_event`

- `YES`: the article really describes a drug or liquor enforcement event (a seizure, arrest,
  trafficking case or cultivation raid) at the place the evidence points to.
- `NO`: it does not. For example, it is a statistic, an awareness campaign, a court verdict
  with no new event, or the text has nothing to do with drugs. **Give a reason.**

If `is_event` is `NO`, leave the other answer columns empty.

### Columns `event_type_ok`, `event_trigger_ok`, `substance_ok`, `quantity_ok`, `unit_ok`, `location_ok`, `event_date_ok`, `agency_ok`

For each extracted value, choose one:

| Value | Meaning |
|---|---|
| `CORRECT` | the value is right for this event (Hindi or English as in the text is fine) |
| `WRONG` | a value was extracted, but it is wrong or belongs to another event |
| `MISSING` | the value is empty, but the text states it |
| `EMPTY_OK` | the value is empty, and the text does not state it either |
| `NA` | does not apply |

What each value should be:

- **event_type:** one of `drug_seizure`, `arrest`, `drug_trafficking`, `drug_cultivation`,
  `liquor_seizure`. Alcohol (liquor, शराब, beer, hooch, mahua) is always `liquor_seizure`.
  If an event is both a seizure and an arrest, either type is CORRECT, as long as the rest of
  the mention fits it.
- **event_trigger:** the words that report the event, such as "seized", "बरामद", "arrested".
  CORRECT if it points to this event, even if it is longer or shorter than you would choose.
- **substance, quantity, unit:** as written in the text. Do not convert units.
- **location:** the place where the event happened, not the newspaper's city line, unless that
  is the only place given.
- **event_date:** the date of the event, if the text states it.
- **agency:** the police station, unit or agency that acted.

Use `corrections` to write the correct value for anything WRONG or MISSING, for example
`quantity=2; unit=kg`.

### Example (made up)

Evidence: *"On Sunday, Kotwali police arrested a man near the railway station with 250 g of
charas."* Extracted: drug_seizure / trigger "arrested" / substance "charas" / quantity "250" /
unit "g" / location "" / date "" / agency "Kotwali police".

| is_event | event_type_ok | trigger_ok | substance_ok | quantity_ok | unit_ok | location_ok | event_date_ok | agency_ok | corrections |
|---|---|---|---|---|---|---|---|---|---|
| YES | CORRECT | CORRECT | CORRECT | CORRECT | CORRECT | MISSING | EMPTY_OK | CORRECT | location=near the railway station |

"Sunday" is not a date the text gives, so the empty date is EMPTY_OK.

---

## When you finish

1. Check that every row has a label (Task 1) or `is_event` (Task 2), your name and the date.
2. Save as CSV (UTF-8) under a new name, such as `pairs_annotator_B_<yourname>.csv` (with your own letter).
3. Send the files back to the coordinator. Please do not send them to the other annotator.

Disagreements between annotators are normal. They are resolved afterwards by a third person,
who sees both labels and reasons.


