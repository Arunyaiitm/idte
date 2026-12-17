"""Tests for scripts/check_event_mentions.py.

Run:  python tests/test_checks.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_event_mentions", ROOT / "scripts" / "check_event_mentions.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)

# headline, extracted quantity, extracted unit, should match
MATCH_CASES = [
    ("नामकुम से 2.8 किलो अफीम के साथ दो तस्कर गिरफ्तार", "2.84", "किलोग्राम", True),
    ("सोलन में 1 किलो 632 ग्राम चरस बरामद", "1632", "ग्राम", True),
    ("47 किलो 110 ग्राम अफीम डोडाचूरा जब्त", "47 किलो 110 ग्राम", "किलो और ग्राम", True),
    ("नाथद्वारा में पुलिस ने पकड़ी साढ़े 4 किलो अफीम", "4.5", "kg", True),
    ("Assam Rifles seizes 9,500 Yaba tablets worth Rs 38 lakh", "9500", "tablets", True),
    ("Mandi News: स्कूटी से 268 ग्राम चरस सहित युवक गिरफ्तार", 268, "ग्राम", True),
    ("Hyderabad: Two Held With 17.1 Kg Ganja Worth Rs 9 Lakh", "171", "grams", False),
    ("2.6 किलो गांजा के साथ तस्कर गिरफ्तार", "26", "किलोग्राम", False),
    ("Over 119 Kg Ganja Seized In Jharsuguda", "119", "kg", True),
    # headlines round down
    ("Truck seized with 200kg of ganja in Jhansi; 2 held", 214, "kg", True),
    ("heroin worth over 1 kg seized from Assam man", "1.120", "kg", True),
    ("Truck seized with 200kg of ganja in Jhansi; 2 held", 240, "kg", False),
    # headlines give the total of several seizures
    ("पाचपावली पुलिस की MD ड्रग्स पर बड़ी कार्रवाई, 12 ग्राम MD जब्त", [5, 7], "ग्राम", True),
    ("DRI sleuths seize 19kg amphetamine in two cases in Bengaluru", ["4.594", "14.98"], "kg", True),
    # a total plus another operation in the same article
    ("DRI sleuths seize 19kg amphetamine in two cases in Bengaluru", ["4.594", "14.98", "3.8", "30"], "kg", True),
    # extracting only the liquor does not pass a headline that weighs the ganja
    ("19 आरोपी गिरफ्तार, 62 किलो गांजा और 31 लीटर देसी शराब जब्त की गई", "31", "लीटर", False),
    # people are not tablets
    ("मोगा में पुलिस का एक्शन, 7 आरोपी गिरफ्तार:हेरोइन-नशीली गोलियां और अवैध शराब बरामद", "7", "गोलियां", False),
    # the same seizure listed twice is counted once
    ("Tripura: 362 kg ganja worth Rs 72 lakh seized", ["362.100", "362.100"], "kg", True),
]


def main() -> int:
    failures = []
    for headline, q, u, want in MATCH_CASES:
        seizures = [{"arguments": {"quantity": qq, "unit": u}} for qq in (q if isinstance(q, list) else [q])]
        hit = checks.headline_matches(checks.amounts(headline), seizures)
        if hit != want:
            failures.append(f"{headline[:50]!r} vs {q} {u}: expected match={want}")
        else:
            print(f"ok   {'match' if want else 'mismatch':8} {headline[:50]}")

    art = {"headline": "2.6 किलो गांजा के साथ तस्कर गिरफ्तार"}
    seizure = {"event_type": "drug_seizure", "arguments": {"substance": "गांजा", "quantity": "2.6", "unit": "किलो"},
               "evidence_source": "trigger_sentence"}
    empty = {"event_type": "arrest", "arguments": {}, "evidence_source": "none"}
    for m in (seizure, empty):
        m["check_reasons"] = checks.check_mention(m)
        m["check_status"] = "rejected" if m["check_reasons"] else "accepted"
    if seizure["check_reasons"] or empty["check_reasons"] != ["empty_arguments", "no_evidence"]:
        failures.append(f"mention checks wrong: {seizure['check_reasons']} {empty['check_reasons']}")
    elif checks.check_article(art, [seizure, empty], False) != [] \
            or checks.check_article(art, [empty], False) != ["no_mentions"] \
            or checks.check_article(art, [seizure], True) != ["extraction_failed"]:
        failures.append("article checks wrong")
    else:
        print("ok   mention_and_article_checks")

    # liquor_seizure needs substance and quantity too, and never satisfies a
    # headline that weighs a drug.
    liquor = {"event_type": "liquor_seizure", "arguments": {"substance": "देसी शराब"},
              "evidence_source": "argument_sentence"}
    liquor["check_reasons"] = checks.check_mention(liquor)
    liquor_ok = {"event_type": "liquor_seizure", "check_status": "accepted", "check_reasons": [],
                 "arguments": {"substance": "देसी शराब", "quantity": "31", "unit": "लीटर"}}
    ganja_headline = {"headline": "19 आरोपी गिरफ्तार, 62 किलो गांजा और 31 लीटर देसी शराब जब्त की गई"}
    if liquor["check_reasons"] != ["seizure_no_quantity"]:
        failures.append(f"liquor_seizure without quantity not rejected: {liquor['check_reasons']}")
    elif checks.check_article(ganja_headline, [liquor_ok], False) != ["headline_quantity_mismatch"]:
        failures.append("a liquor seizure alone passed a headline that weighs ganja")
    else:
        print("ok   liquor_seizure_checks")

    # drug_seizure of only alcohol is relabelled; mixed lists are not.
    cases = [("अवैध देशी शराब", "liquor_seizure"), (["देशी शराब", "बीयर"], "liquor_seizure"),
             ("गांजा", "drug_seizure"), (["हेरोइन", "शराब"], "drug_seizure")]
    got = []
    for sub, _ in cases:
        m = {"event_type": "drug_seizure", "arguments": {"substance": sub}}
        checks.relabel_liquor(m)
        got.append(m["event_type"])
    if got != [want for _, want in cases]:
        failures.append(f"liquor relabelling wrong: {got}")
    else:
        print("ok   liquor_relabelling")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        return 1
    print(f"\n{len(MATCH_CASES) + 3} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
