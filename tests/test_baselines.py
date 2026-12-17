"""Tests for scripts/coref_metrics.py and scripts/run_baselines.py.

Run:  python tests/test_baselines.py      (in the dev container: needs numpy, scipy, sklearn, yaml)

The ECB+ check compares our metrics with the CoVal scores of Issue #8 Phase 1
(benchmarks/event_coreference/phase1/results/phase1_results.csv). It needs the
Phase 1 key files under data/ and is skipped when they are absent.
"""
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mt = load("coref_metrics")
rb = load("run_baselines")


def check(name, ok, failures, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        failures.append(f"{name} {detail}".strip())


def main():
    f = []

    # toy clusters
    key = [["a", "b", "c"], ["d"], ["e", "f"]]
    s = mt.score(key, key)
    check("perfect response = 100 everywhere",
          all(s[m]["f1"] == 100 for m in ("muc", "b3", "ceafe", "lea")) and s["conll_f1"] == 100, f, s)
    s = mt.score(key, [["a"], ["b"], ["c"], ["d"], ["e"], ["f"]])
    check("singletons: MUC 0, B3 precision 100", s["muc"]["f1"] == 0 and s["b3"]["p"] == 100, f, s)
    s = mt.score(key, [["a", "b"], ["c"], ["d"], ["e", "f"]])
    check("MUC recall 2/3 for one missing link", s["muc"]["r"] == 66.67 and s["muc"]["p"] == 100, f, s["muc"])
    s = mt.score([["a", "b"]], [["a", "b", "x"]])
    check("mention only in response counts as a key singleton", s["muc"]["p"] == 50.0, f, s["muc"])

    # pair scores and threshold
    items = [("p1", "SAME_EVENT"), ("p2", "SAME_EVENT"), ("p3", "DIFFERENT_EVENT")]
    ps = rb.pair_scores(items, {"p1", "p3"})
    check("pair scores", (ps["tp"], ps["fp"], ps["fn"], ps["f1"]) == (1, 1, 1, 50.0), f, ps)
    check("best threshold", rb.best_threshold(items, {"p1": 0.9, "p2": 0.8, "p3": 0.7}) == 0.8, f)
    check("wilson interval", rb.wilson(17, 17)[1] == 100.0 and rb.wilson(0, 0) is None, f)

    # ECB+ against CoVal (Issue #8 Phase 1)
    ecb = ROOT / "data/benchmarks/runs/phase1/lemma_ce_coref/datasets/ecb"
    if (ecb / "evt_gold_test.keyfile").is_file():
        ref = {r["method"]: r for r in csv.DictReader(open(
            ROOT / "benchmarks/event_coreference/phase1/results/phase1_results.csv", encoding="utf-8"))}
        gold = mt.read_keyfile(ecb / "evt_gold_test.keyfile")
        for method, sysfile in (("LH+D_small", "evt_gold_dpos_lh.keyfile"),
                                ("LH_Ora+D_small", "evt_gold_dpos_lh_oracle.keyfile")):
            s = mt.score(gold, mt.read_keyfile(ecb / sysfile))
            ours = [s["muc"]["r"], s["muc"]["p"], s["muc"]["f1"], s["b3"]["r"], s["b3"]["p"], s["b3"]["f1"],
                    s["ceafe"]["r"], s["ceafe"]["p"], s["ceafe"]["f1"], s["lea"]["f1"], s["conll_f1"]]
            cols = ["muc_r", "muc_p", "muc_f1", "b3_r", "b3_p", "b3_f1", "ceafe_r", "ceafe_p", "ceafe_f1",
                    "lea_f1", "conll_f1"]
            diff = max(abs(o - float(ref[method][c])) for o, c in zip(ours, cols))
            check(f"ECB+ {method}: equal to CoVal (max diff {diff:.2f})", diff <= 0.051, f, ours)
    else:
        print("skip ECB+ check (Phase 1 key files not present)")

    if f:
        print(f"\n{len(f)} FAILED:\n  " + "\n  ".join(f))
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
