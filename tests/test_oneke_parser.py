"""Parser tests for scripts/extract_events_oneke.py.

OneKE wraps its result differently depending on mode and version, so the
output parser has to be permissive. These cases pin that behaviour down.

Run:  python tests/test_oneke_parser.py
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "extract_events_oneke", ROOT / "scripts" / "extract_events_oneke.py")
oneke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oneke)

CASES = [
    # name, raw stdout, expected event count
    ("event_list",
     '{"event_list": [{"event_type":"drug_seizure","arguments":'
     '{"substance":"heroin","unit":"kg"},"evidence":"NCB seized heroin."}]}', 1),
    ("bare_list",
     '[{"event_type":"arrest","arguments":{"location":"Delhi"}}]', 1),
    ("nested_result",
     '{"result": {"events": [{"event_type":"drug_trafficking","arguments":'
     '{"substance":"ganja","route":"NH-44"}}]}}', 1),
    ("deeply_nested",
     '{"data":{"output":{"event_list":[{"event_type":"drug_cultivation",'
     '"arguments":{"location":"Manipur"}}]}}}', 1),
    ("list_of_wrappers",
     '[{"event_list":[{"event_type":"arrest","arguments":{"agency":"Police"}}]}]', 1),
    ("several_events",
     '{"event_list":[{"event_type":"drug_seizure","arguments":{"substance":"opium"}},'
     '{"event_type":"arrest","arguments":{"location":"Patna"}}]}', 2),
    ("json_in_prose",
     'Here you go:\n```json\n{"event_list":[{"event_type":"drug_seizure",'
     '"arguments":{"substance":"MDMA"}}]}\n```\nDone.', 1),
    ("oneke_ee_shape",
     '{"event_list":[{"event_type":"drug_seizure","event_trigger":"seized",'
     '"event_argument":{"substance":"चरस","quantity":"910","unit":"ग्राम"}}]}', 1),
    ("unparseable", 'The model refused to answer.', 0),
    ("empty", '', 0),
]


def main() -> int:
    schema = oneke.load_schema(ROOT / "config" / "oneke_event_schema.yaml")
    articles = ROOT / "data" / "processed" / "ncb_bulletins" / "articles.jsonl"
    if articles.exists():
        with articles.open(encoding="utf-8") as fh:
            article = json.loads(fh.readline())
    else:   # public checkout without the restricted data: an invented article of the same shape
        article = {"article_id": "2026-01-01_p001", "source_file": "data_ncb_bulletins/example.pdf",
                   "bulletin_date": "2026-01-01", "source_page": 1, "start_page": 1, "end_page": 1,
                   "pages": [1], "headline": "Police seize 2 kg ganja",
                   "source_url": "example.com/news/1", "text": "Police seized 2 kg of ganja near the bus stand.",
                   "char_count": 47, "is_short": True}
        print("note: articles.jsonl not present, using an invented article")

    failures = []
    for name, raw, expected in CASES:
        got = oneke.parse_oneke_output(raw)
        if len(got) != expected:
            failures.append(f"{name}: expected {expected} event(s), got {len(got)}")
            continue
        for n, ev in enumerate(got):
            oneke.normalise_mention(ev, article, schema, n)  # must not raise
        print(f"ok   {name} ({len(got)})")

    # An argument outside the schema must be kept, not silently dropped.
    raw = ('{"event_list":[{"event_type":"drug_trafficking","arguments":'
           '{"substance":"ganja","route":"NH-44"}}]}')
    mention = oneke.normalise_mention(
        oneke.parse_oneke_output(raw)[0], article, schema, 0)
    if mention["unmapped_arguments"].get("route") != "NH-44":
        failures.append("off-schema argument 'route' was not preserved")
    else:
        print("ok   off_schema_argument_preserved")

    # The headline goes to the model ahead of the body.
    sent = oneke.article_text(article)
    if not sent.startswith(article["headline"]) or article["text"] not in sent:
        failures.append("article_text does not prepend the headline to the body")
    else:
        print("ok   headline_sent_with_body")

    # Random picks are reproducible for a given seed; explicit ids keep their order.
    from types import SimpleNamespace
    pool = [{"article_id": f"a{i}"} for i in range(50)]
    pick = lambda **kw: [a["article_id"] for a in oneke.select_articles(
        pool, SimpleNamespace(**{"article_ids": "", "pick_random": 0, "seed": 13, "limit": 0, **kw}))]
    if pick(pick_random=10) != pick(pick_random=10) or pick(pick_random=10) == pick(limit=10):
        failures.append("--pick-random is not a reproducible random sample")
    elif pick(article_ids="a7, a3") != ["a7", "a3"]:
        failures.append("--article-ids did not select the requested articles in order")
    else:
        print("ok   article_selection")

    # OneKE's own EE shape: event_argument/event_trigger map onto our fields,
    # Hindi passes through unchanged, and mention ids are stable across runs.
    ev = {"event_type": "drug_seizure", "event_trigger": "बरामद",
          "event_argument": {"substance": "चरस", "quantity": "910", "unit": "ग्राम"}}
    art = {"article_id": "2026-07-24_p050", "source_file": "x.pdf", "source_page": 50,
           "headline": "910 ग्राम चरस के साथ पांच गिरफ्तार",
           "text": "पुलिस ने कार्रवाई की। आरोपियों से 910 ग्राम चरस बरामद हुई। मामला दर्ज किया गया।"}
    m = oneke.normalise_mention(ev, art, schema, 3)
    if m["arguments"] != ev["event_argument"] or m["event_trigger"] != "बरामद" or m["mention_id"] != "2026-07-24_p050_m03":
        failures.append(f"OneKE EE shape not normalised: {m['arguments']} {m['mention_id']}")
    elif m["evidence_text"] != "आरोपियों से 910 ग्राम चरस बरामद हुई।" or m["evidence_source"] != "trigger_sentence":
        failures.append(f"evidence not the trigger sentence: {m['evidence_text']!r}")
    else:
        print("ok   oneke_shape_and_evidence")

    # Without a usable trigger, evidence falls back to the sentence with most argument values;
    # with neither, it is left empty rather than invented.
    m = oneke.normalise_mention({"event_type": "arrest", "event_argument": {"location": "Patna", "substance": "opium"}},
                                {**art, "headline": "", "text": "Rain in Delhi. Police in Patna seized opium. End."}, schema, 0)
    m2 = oneke.normalise_mention({"event_type": "arrest", "event_argument": {"location": "Goa"}},
                                 {**art, "headline": "", "text": "Rain in Delhi."}, schema, 0)
    if (m["evidence_text"], m["evidence_source"]) != ("Police in Patna seized opium.", "argument_sentence") \
            or (m2["evidence_text"], m2["evidence_source"]) != ("", "none"):
        failures.append("evidence fallback wrong")
    else:
        print("ok   evidence_fallback")

    # OneKE's return value: empty results are "no events"; junk is "malformed" (None).
    expect = [({"event_list": []}, []), (None, []), ("No valid information found.", []),
              ("I cannot help with that.", None), ({"foo": "bar"}, None),
              ({"event_list": [{"event_type": "arrest"}]}, 1)]
    bad = [(r, want) for r, want in expect
           if (len(got) if isinstance(want, int) and (got := oneke.events_in_result(r)) is not None
               else oneke.events_in_result(r)) != want]
    if bad:
        failures.append(f"events_in_result misclassified: {bad}")
    else:
        print("ok   malformed_output_detection")

    # The replacement for OneKE's JSON parser keeps every event in a bare list
    # (OneKE kept only the last object) and leaves Hindi intact.
    sys.path.insert(0, str(ROOT / "scripts"))
    import oneke_engine
    reply = ('```json\n[{"event_type": "drug_seizure", "event_argument": {"substance": "चरस"}},\n'
             ' {"event_type": "arrest", "event_argument": {"location": "Patna"}}]\n```')
    got = oneke_engine.first_json_value(reply)
    if not (isinstance(got, list) and len(got) == 2 and got[0]["event_argument"]["substance"] == "चरस"):
        failures.append(f"first_json_value lost events or text: {got!r}")
    elif oneke_engine.first_json_value('Result: {"event_list": []} done') != {"event_list": []} \
            or oneke_engine.first_json_value("no json here [x]") is not None:
        failures.append("first_json_value wrong on wrapped object or non-JSON text")
    else:
        print("ok   bare_list_reply_keeps_all_events")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        return 1
    print(f"\n{len(CASES) + 7} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
