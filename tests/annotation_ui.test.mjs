// Tests for annotation/annotation_ui.html (the core functions in <script id="core">).
//
//   node tests/annotation_ui.test.mjs                       # toy cases
//   node tests/annotation_ui.test.mjs PACKAGE_CSV OUT_CSV   # also fill a real package file with the UI code
//
// The second form writes OUT_CSV, every item answered through setAnswer(); check it with
//   python scripts/score_annotation.py ... (or the validate() call in annotation/annotation_ui.md).
// Needs Node 18+ only; no packages.
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import vm from "node:vm";
import assert from "node:assert/strict";

const here = dirname(fileURLToPath(import.meta.url));
const html = readFileSync(join(here, "..", "annotation", "annotation_ui.html"), "utf8");
const core = html.match(/<script id="core">([\s\S]*?)<\/script>/)[1];
const ctx = { module: { exports: {} } };
vm.runInNewContext(core, ctx);
const U = ctx.module.exports;
// values made inside the vm context are compared as plain JSON (different realm)
const eq = (a, b) => assert.deepEqual(JSON.parse(JSON.stringify(a)), JSON.parse(JSON.stringify(b)));
let n = 0;
const test = (name, fn) => { fn(); n++; console.log("ok  " + name); };

test("CSV round trip keeps every value (quotes, commas, newlines, Hindi, BOM)", () => {
  const header = ["item_id", "a_evidence", "label", "reason"];
  const rows = [{ item_id: "P0001", a_evidence: 'He said "2 kg", then\nleft, fast', label: "", reason: "" },
                { item_id: "P0002", a_evidence: "सोनपुर बस स्टैंड पर 2 किलो गांजा बरामद", label: "SAME_EVENT", reason: "a, b" }];
  const text = U.toCSV(header, rows);
  assert.equal(text.charCodeAt(0), 0xFEFF);
  const back = U.parseCSV(text);
  eq(back.header, header);
  eq(back.rows, rows);
  eq(U.parseCSV(text.replace(/\r\n/g, "\n")).rows, rows);   // LF files too
});

test("file kind is detected from the columns", () => {
  assert.equal(U.detectKind(["item_id", "a_evidence", "b_evidence", "label"]), "pairs");
  assert.equal(U.detectKind(["item_id", "evidence", "is_event"]), "mentions");
  assert.equal(U.detectKind(["article_id", "text"]), "articles");
  assert.equal(U.detectKind(["pair_id", "label"]), null);           // e.g. a key file is refused
});

test("problems match score_annotation.py", () => {
  const P = r => U.rowProblems("pairs", { annotator: "Priya Sharma", annotated_on: "2026-12-06", reason: "", ...r });
  eq(P({ label: "" }), []);                            // not answered yet
  eq(P({ label: "DIFFERENT_EVENT" }), []);              // reason optional
  assert.match(P({ label: "SAME_EVENT" })[0], /needs a reason/);
  assert.match(P({ label: "UNCERTAIN" })[0], /needs a reason/);
  eq(P({ label: "SAME_EVENT", reason: "same raid" }), []);
  assert.match(P({ label: "MAYBE" })[0], /not one of/);
  assert.match(P({ label: "DIFFERENT_EVENT", annotator: "Claude" })[0], /not a person/);
  assert.match(P({ label: "DIFFERENT_EVENT", annotator: "qwen model" })[0], /not a person/);
  assert.match(P({ label: "DIFFERENT_EVENT", annotated_on: "06/12/2026" })[0], /YYYY-MM-DD/);
  const M = r => U.rowProblems("mentions", { annotator: "A B", annotated_on: "2026-12-06", reason: "", ...r });
  assert.equal(M({ is_event: "YES" }).length, 8);                      // every field needs a value
  const ok = Object.fromEntries(U.MENTION_FIELDS.map(f => [f + "_ok", "CORRECT"]));
  eq(M({ is_event: "YES", ...ok }), []);
  assert.match(M({ is_event: "NO" })[0], /needs a reason/);
  eq(M({ is_event: "NO", reason: "statistic" }), []);
});

test("setAnswer changes only answer columns and stamps name and date", () => {
  const r = { item_id: "P1", a_evidence: "x", label: "", reason: "", annotator: "", annotated_on: "" };
  U.setAnswer("pairs", r, { label: "SAME_EVENT", reason: "same" }, "Priya", "2026-12-06");
  eq(r, { item_id: "P1", a_evidence: "x", label: "SAME_EVENT", reason: "same", annotator: "Priya", annotated_on: "2026-12-06" });
  assert.throws(() => U.setAnswer("pairs", r, { a_evidence: "edited" }, "Priya", "2026-12-06"), /not an answer column/);
  U.setAnswer("pairs", r, { label: "", reason: "" }, "Priya", "2026-12-06");
  assert.equal(r.annotator, ""); assert.equal(r.annotated_on, "");     // cleared answer, cleared stamp
  const m = { item_id: "M1", is_event: "", event_type_ok: "CORRECT", annotator: "", annotated_on: "" };
  U.setAnswer("mentions", m, { is_event: "NO", reason: "campaign" }, "Priya", "2026-12-06");
  assert.equal(m.event_type_ok, "");                                   // guidelines: empty when NO
});

test("saved file name carries the annotator", () => {
  assert.equal(U.savedName("pairs_annotator_A.csv", "Priya Sharma"), "pairs_annotator_A_Priya_Sharma.csv");
  assert.equal(U.savedName("pairs_annotator_A_Priya_Sharma.csv", "Priya Sharma"), "pairs_annotator_A_Priya_Sharma.csv");
  assert.equal(U.today(new Date(2026, 0, 5)), "2026-01-05");
});

test("nothing is loaded from the network", () => {
  assert.doesNotMatch(html, /<script[^>]+src=|<link[^>]+href=|fetch\(|XMLHttpRequest|https?:\/\/(?!claude)/i);
});

const [src, out] = process.argv.slice(2);
if (src && out) {
  const { header, rows } = U.parseCSV(readFileSync(src, "utf8"));
  const kind = U.detectKind(header);
  const okv = Object.fromEntries(U.MENTION_FIELDS.map(f => [f + "_ok", "CORRECT"]));
  rows.forEach((r, i) => {
    const ch = kind === "pairs" ? { label: U.LABELS[i % 3], reason: i % 3 === 1 ? "" : "toy reason, test only" }
                                : (i % 4 ? { is_event: "YES", ...okv } : { is_event: "NO", reason: "toy reason" });
    U.setAnswer(kind, r, ch, "Test Person", "2026-12-06");
    eq(U.rowProblems(kind, r), []);
  });
  writeFileSync(out, U.toCSV(header, rows));
  console.log(`filled ${rows.length} ${kind} rows -> ${out}`);
}
console.log(`${n} tests passed`);
