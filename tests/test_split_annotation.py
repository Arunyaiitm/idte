#!/usr/bin/env python3
"""Checks for scripts/split_annotation_two_annotators.py on a synthetic package and,
when it exists locally, on the real working-a package."""
import csv
import importlib.util
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sp = load("split_annotation_two_annotators")
sc = load("score_annotation")


def check(name, ok, failures, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else f"  {detail}"))
    if not ok:
        failures.append(name)


def fake_pkg(d: Path, n_pairs=31, n_overlap=10, n_ments=9):
    pc = ["item_id", "a_evidence", "b_evidence", "label", "reason", "annotator", "annotated_on"]
    mc = ["item_id", "evidence", "is_event", "reason", "annotator", "annotated_on"]
    pairs = [{"item_id": f"P{i:04d}", "a_evidence": f"a{i}", "b_evidence": f"b{i}", "label": "", "reason": "",
              "annotator": "", "annotated_on": ""} for i in range(1, n_pairs + 1)]
    ments = [{"item_id": f"M{i:03d}", "evidence": f"e{i}", "is_event": "", "reason": "", "annotator": "",
              "annotated_on": ""} for i in range(1, n_ments + 1)]
    sp.write(d / "pairs_annotator_A.csv", pairs, pc)
    sp.write(d / "pairs_annotator_B.csv", random.Random(0).sample(pairs, n_overlap), pc)
    sp.write(d / "mentions_sample.csv", ments, mc)
    return pairs, ments


def verify(pkg: Path, out: Path, f: list, tag: str):
    A = {r["item_id"]: r for r in sp.read(pkg / "pairs_annotator_A.csv")}
    OV = {r["item_id"] for r in sp.read(pkg / "pairs_annotator_B.csv")}
    M = {r["item_id"]: r for r in sp.read(pkg / "mentions_sample.csv")}
    B, C = sp.read(out / "Annotator_B/pairs_annotator_B.csv"), sp.read(out / "Annotator_C/pairs_annotator_C.csv")
    mB, mC = sp.read(out / "Annotator_B/mentions_sample.csv"), sp.read(out / "Annotator_C/mentions_sample.csv")
    b, c = {r["item_id"] for r in B}, {r["item_id"] for r in C}
    check(f"{tag}: no duplicate rows", len(b) == len(B) and len(c) == len(C), f)
    check(f"{tag}: every pair covered", b | c == set(A), f)
    check(f"{tag}: overlap is exactly the B package", b & c == OV, f, len(b & c))
    check(f"{tag}: workloads differ by at most 1", abs(len(B) - len(C)) <= 1, f, (len(B), len(C)))
    check(f"{tag}: rows unchanged", all(r == A[r["item_id"]] for r in B + C), f)
    mb, mc = {r["item_id"] for r in mB}, {r["item_id"] for r in mC}
    check(f"{tag}: mentions split without overlap", mb | mc == set(M) and not mb & mc, f)
    check(f"{tag}: mention rows unchanged", all(r == M[r["item_id"]] for r in mB + mC), f)
    asg = sp.read(out / "assignment.csv")
    check(f"{tag}: overlap halves balanced",
          abs(sum(r["first_labeller"] == "B" and bool(r["second_labeller"]) for r in asg)
              - sum(r["first_labeller"] == "C" and bool(r["second_labeller"]) for r in asg)) <= 1, f)
    return B, C, mB, mC


def main():
    f = []
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        fake_pkg(t / "pkg")
        sp.split(t / "pkg", t / "out", sp.SEED)
        B, C, mB, mC = verify(t / "pkg", t / "out", f, "synthetic")
        a1 = (t / "out/assignment.csv").read_bytes()
        sp.split(t / "pkg", t / "out2", sp.SEED)
        check("deterministic for a seed", a1 == (t / "out2/assignment.csv").read_bytes(), f)
        check("files hide the overlap (orders differ from the package)",
              [r["item_id"] for r in B] != sorted(r["item_id"] for r in B), f)
        for rows, who in ((B, "Bee"), (C, "Cee"), (mB, "Bee"), (mC, "Cee")):
            for r in rows:
                r["annotator"] = who
        for name, rows in (("pB", B), ("pC", C), ("mB", mB), ("mC", mC)):
            sp.write(t / f"{name}.csv", rows, list(rows[0]))
        rc = sp.merge(t / "out/assignment.csv", t / "pB.csv", t / "pC.csv", t / "mB.csv", t / "mC.csv", t / "m")
        first, second = sp.read(t / "m/pairs_first.csv"), sp.read(t / "m/pairs_second.csv")
        check("merge: ok", rc == 0, f)
        check("merge: first has every pair once, sorted", [r["item_id"] for r in first] == [f"P{i:04d}" for i in range(1, 32)], f)
        check("merge: second has the overlap", {r["item_id"] for r in second} == {r["item_id"] for r in B} & {r["item_id"] for r in C}, f)
        fa = {r["item_id"]: r for r in first}
        sa = {r["item_id"]: r for r in second}
        check("merge: two different people on every overlap pair", sc.same_person_items(fa, sa) == [], f)
        check("merge: mentions complete", len(sp.read(t / "m/mentions_all.csv")) == 9, f)
        sp.write(t / "pC_short.csv", C[:-1], list(C[0]))
        check("merge: missing item refused",
              sp.merge(t / "out/assignment.csv", t / "pB.csv", t / "pC_short.csv", t / "mB.csv", t / "mC.csv", t / "m2") == 1, f)
        real = ROOT / "data/processed/ncb_bulletins/annotation/working-a-v0.1"
        if (real / "pairs_annotator_A.csv").exists():
            sp.split(real, t / "real", sp.SEED)
            B, C, _, _ = verify(real, t / "real", f, "working-a")
            check("working-a: 466 + 465 pairs", (len(B), len(C)) == (466, 465), f, (len(B), len(C)))
        else:
            print("skip working-a (package not present)")
    print("\nall passed" if not f else f"\n{len(f)} FAILED")
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
