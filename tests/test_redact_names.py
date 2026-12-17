#!/usr/bin/env python3
"""Checks for scripts/redact_names.py: values that name or point to a person are caught,
place and agency names are kept. All names below are invented.

  python tests/test_redact_names.py
"""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import redact_names  # noqa: E402
from redact_names import names_person  # noqa: E402

PERSON = [
    "थाना प्रभारी रमेश सिंह",                     # officer: Hindi title + surname
    "ACP Priya Yadav, SI A Kumari and her team",   # officer: English ranks
    "special team led by Station House Officer (SHO) Ramlal",
    "home of Amit Kumar, alias Golu",              # accused: holder phrase, surname, alias
    "from Rahul's possession",
    "अमन के पास",                                   # "with Aman"
    "गांव निवासी सोनू",                              # "Sonu, resident of the village"
    "आरोपी के घर",                                  # "the accused's house"
    "travel bags of the accused",
    "12 Some Road, Apartment B, Example County",   # private street address
    "विशेष न्यायाधीश डॉ. एक्स की अदालत",              # a judge
]
KEEP = [
    "Nihal Singh Wala",
    "Kichha area of Udham Singh Nagar",
    "श्रीगंगानगर जिले",
    "थाना देवबंद",
    "Amritsar Rural",
    "NCB",
    "Customs officers",
    "Bhopal Railway Station",
    "सीआईए स्टाफ जैतो",
]


def main():
    failures = []
    for v in PERSON:
        if not names_person(v):
            failures.append(f"not caught: {v}")
    for v in KEEP:
        if names_person(v):
            failures.append(f"wrongly dropped: {v}")
    # the manual list holds hashes only, and a listed value is caught
    hashes = redact_names.MANUAL_VALUE_SHA256
    if not hashes or not all(len(h) == 64 and int(h, 16) >= 0 for h in hashes):
        failures.append("manual list: not a set of SHA-256 hex digests")
    probe = "Probe Value"
    redact_names.MANUAL_VALUE_SHA256 = hashes | {hashlib.sha256(probe.encode()).hexdigest()}
    if not names_person(f"  {probe} "):
        failures.append("manual list: a listed value is not caught")
    redact_names.MANUAL_VALUE_SHA256 = hashes
    n = len(PERSON) + len(KEEP) + 2
    if failures:
        print(f"FAILED: {len(failures)} of {n} checks")
        for x in failures:
            print("  -", x)
        return 1
    print(f"{n} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
