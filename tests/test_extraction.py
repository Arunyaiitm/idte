"""Tests for the text normalisation in scripts/extract_ncb_bulletins.py.

The native extracted text must stay unchanged; normalisation goes to a
separate field.

Run:  python tests/test_extraction.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("extract_ncb_bulletins", ROOT / "scripts" / "extract_ncb_bulletins.py")
extract = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = extract  # the module's dataclass looks itself up here
spec.loader.exec_module(extract)

# native text, engine, expected normalised text, expected number of changes
CASES = [
    ("910 ग्रााम हेरोइन", "pymupdf", "910 ग्राम हेरोइन", 1),
    ("गिरफ्ताार, बराामद", "pymupdf", "गिरफ्तार, बरामद", 2),
    ("2.6 किलो गांजा", "pymupdf", "2.6 किलो गांजा", 0),
    ("Two held with 17.1 kg ganja", "pymupdf", "Two held with 17.1 kg ganja", 0),
    # pypdf output is never normalised
    ("910 ग्रााम", "pypdf", "910 ग्रााम", 0),
]


def main() -> int:
    failures = []
    for native, engine, want, want_changes in CASES:
        before = native
        got, applied, changes = extract.normalize(native, engine)
        if native != before:
            failures.append(f"{before!r}: native text was modified")
        elif (got, changes) != (want, want_changes):
            failures.append(f"{native!r} ({engine}): expected {want!r}/{want_changes}, got {got!r}/{changes}")
        elif applied != ([extract.NORMALIZATION] if engine == "pymupdf" else []):
            failures.append(f"{native!r} ({engine}): wrong normalization list {applied}")
        else:
            print(f"ok   {engine:8} {native}")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        return 1
    print(f"\n{len(CASES)} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
