"""Routing tests for scripts/route_articles.py.

Each case is a real headline from the corpus whose route was checked by hand,
including the ones earlier rule versions got wrong.

Run:  python tests/test_routing.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("route_articles", ROOT / "scripts" / "route_articles.py")
routing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(routing)

CASES = [
    # headline, expected route_reason, expected headline_quantity
    ("2.6 किलो गांजा के साथ तस्कर गिरफ्तार", "seizure_or_arrest_with_quantity", "2.6 किलो"),
    ("Hyderabad: Two Held With 17.1 Kg Ganja Worth Rs 9 Lakh", "seizure_or_arrest_with_quantity", "17.1 Kg"),
    ("Over 119 Kg Ganja Seized In Jharsuguda, Smuggling Bid Foiled", "seizure_or_arrest_with_quantity", "119 Kg"),
    ("घड़साना में 13.21 ग्राम हेरोइन पकड़ी:आरोपी गिरफ्तार,15 दिन में NDPS एक्ट में 8वीं कार्रवाई",
     "seizure_or_arrest_with_quantity", "13.21 ग्राम"),
    # money is a value, not a quantity
    ("Nigerian woman arrested in Indore with cocaine worth Rs 29 lakh", "seizure_or_arrest", ""),
    ("64 packets of suspected heroin were found at the home of a couple in Muzaffarpur",
     "seizure_or_arrest_with_quantity", "64 packets"),
    ("Man caught with 540 Pentazocine injections by ANTF", "seizure_or_arrest", ""),
    ("प्रतापगढ़ पुलिस ने 3 महीने से फरार तस्कर पकड़ा:डेढ़ किलो से ज्यादा अफीम बरामद की थी",
     "seizure_or_arrest_with_quantity", "डेढ़ किलो"),
    ("गांजा तस्कर पिता-पुत्र को मिली चार वर्ष की सजा", "court_case", ""),
    ("Drug peddler sentenced to 2 years rigorous imprisonment", "court_case", ""),
    ("NCB holds JCC meet for K’taka to intensify crackdown on narcotics-related crimes", "drug_no_action", ""),
    ("Jalandhar Police Register 1,201 NDPS Cases, arrest 1,440 drug traffickers in 7 months", "non_event", ""),
    ("Punjab launches major anti-drug crackdown, arrests over 79,000 drug smugglers; seizes 3,803 kg",
     "non_event", ""),
    ("'Safe Punjab' Helpline Drives Major Anti-Drug Action Across the State; Nearly 22,000 Arrested",
     "non_event", ""),
    ("जेएनसीयू ने अपायल में नशा मुक्ति जागरूकता रैली निकाली", "non_event", ""),
    ("DRI seizes 364 MT of Pakistan-origin dry dates worth Rs.3 cr at Kandla Port", "unclear", ""),
]


def main() -> int:
    rules = routing.compile_rules(ROOT / "config" / "routing_rules.yaml")
    failures = []
    for headline, reason, qty in CASES:
        _, got_reason, got_qty = routing.route({"headline": headline, "char_count": 1000}, rules)
        if (got_reason, got_qty) != (reason, qty):
            failures.append(f"{headline[:60]!r}: expected {reason}/{qty!r}, got {got_reason}/{got_qty!r}")
        else:
            print(f"ok   {reason:32} {headline[:60]}")

    _, reason, _ = routing.route({"headline": "2 kg ganja seized", "char_count": 9000}, rules)
    if reason != "long_article":
        failures.append(f"long article routed as {reason}")
    else:
        print("ok   long_article")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        return 1
    print(f"\n{len(CASES) + 1} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
