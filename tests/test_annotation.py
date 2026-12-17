"""Tests for scripts/make_annotation_package.py and scripts/score_annotation.py.

Run:  python tests/test_annotation.py
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pkg = load("make_annotation_package")
sc = load("score_annotation")
SIDE = [f"{p}_{c}" for p in ("a", "b") for c in pkg.PAIR_SIDE]


def check(name, ok, failures, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        failures.append(f"{name} {detail}".strip())


def item(iid, **answer):
    shown = {c: f"{iid}-{c}" for c in SIDE}
    return {"item_id": iid, **shown, **answer}, {"content_hash": pkg.row_hash(shown, SIDE)}


def main():
    f = []

    # allocation
    a = pkg.allocate({"x": 100, "y": 10, "z": 2}, 30, 5)
    check("allocate: total", sum(a.values()) == 30, f, a)
    check("allocate: minimum or whole stratum", a["y"] >= 5 and a["z"] == 2, f, a)
    check("allocate: never more than the stratum", all(a[k] <= n for k, n in {"x": 100, "y": 10, "z": 2}.items()), f)
    check("allocate: total capped at population", sum(pkg.allocate({"x": 3}, 10, 5).values()) == 3, f)

    # kappa / wilson
    check("kappa: perfect", sc.kappa(["S", "D", "S"], ["S", "D", "S"]) == 1.0, f)
    check("kappa: known value", sc.kappa(list("SSDD"), list("SDDD")) == 0.5, f, sc.kappa(list("SSDD"), list("SDDD")))
    check("kappa: empty", sc.kappa([], []) is None, f)
    lo, hi = sc.wilson(0, 40)
    check("wilson: 0/40 lower bound 0, upper > 0", lo == 0 and 0.05 < hi < 0.1, f, (lo, hi))
    check("agreement: single-label note", sc.agreement(["D", "D"], ["D", "S"])["note"] != "", f)

    # validation
    good, k1 = item("P0001", label="SAME_EVENT", reason="same raid", annotator="Asha", annotated_on="2026-12-04")
    diff, k2 = item("P0002", label="different_event", reason="", annotator="Asha", annotated_on="2026-12-04")
    key = {"P0001": k1, "P0002": k2}
    done, probs = sc.validate([good, diff], key, SIDE, "pairs", False)
    check("validate: good rows pass", not probs and done["P0002"]["_answer"] == "DIFFERENT_EVENT", f, probs)

    def problems_for(**change):
        row, k = item("P0001", label="SAME_EVENT", reason="r", annotator="Asha", annotated_on="2026-12-04")
        row.update(change)
        return sc.validate([row], {"P0001": k}, SIDE, "pairs", False)[1]

    check("validate: model as annotator rejected", any("not a person" in p for p in problems_for(annotator="Claude")), f)
    check("validate: SAME_EVENT without reason", any("needs a reason" in p for p in problems_for(reason="")), f)
    check("validate: bad label", any("use one of" in p for p in problems_for(label="MAYBE")), f)
    check("validate: bad date", any("YYYY-MM-DD" in p for p in problems_for(annotated_on="4/12/26")), f)
    check("validate: edited shown text", any("changed" in p for p in problems_for(a_evidence="edited")), f)
    _, probs = sc.validate([good], key, SIDE, "pairs", False)
    check("validate: missing item reported", any("not annotated" in p for p in probs), f, probs)
    _, probs = sc.validate([good], key, SIDE, "pairs", True)
    check("validate: --allow-incomplete", not probs, f, probs)
    extra, _ = item("P9999", label="SAME_EVENT", reason="r", annotator="Asha", annotated_on="2026-12-04")
    _, probs = sc.validate([good, diff, extra], key, SIDE, "pairs", False)
    check("validate: unknown item rejected", any("not in this package" in p for p in probs), f, probs)
    _, probs = sc.validate([good, good, diff], key, SIDE, "pairs", False)
    check("validate: duplicate rejected", any("appears 2 times" in p for p in probs), f, probs)

    a_ = {"P1": {"annotator": "Asha"}, "P2": {"annotator": "Ravi"}, "P3": {"annotator": "Asha"}}
    b_ = {"P1": {"annotator": "Ravi"}, "P2": {"annotator": "Asha"}}
    check("same person: shared work across files is fine", sc.same_person_items(a_, b_) == [], f)
    b_["P1"] = {"annotator": " asha "}
    check("same person: one item labelled twice by one person", sc.same_person_items(a_, b_) == ["P1"], f)

    # adjudication file outside the package: results/ is still created (2026-12-15 bug)
    src = open(sc.__file__, encoding="utf-8").read()
    check("score: results folder made before the first write",
          src.index("out.mkdir(") < src.index('"final_independent_labels.csv"'), f)

    if f:
        print(f"\n{len(f)} FAILED:\n  " + "\n  ".join(f))
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
