"""Tests for scripts/run_transfer_study.py (Issue #10 transfer, overfitting and ECB+ test study).

Run:  python tests/test_transfer_study.py
The last check rebuilds the committed report from validation/transfer-working-a-v0.1/transfer_results.json
and compares it byte for byte; it is skipped when that folder is absent.
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_transfer_study", ROOT / "scripts" / "run_transfer_study.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)


def check(name, ok, failures, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        failures.append(f"{name} {detail}".strip())


def toy(seed=0, n=400, k=4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, k))
    y = (X @ np.array([1.5, -1.0, 0.5, 0.0][:k]) + rng.normal(scale=0.8, size=n) - 0.7) > 0
    return X, y


def brute_threshold(y, s, missed):
    best, thr = -1.0, None
    for t in sorted(set(s.tolist()), reverse=True):
        pred = s >= t
        tp = int((pred & y).sum())
        f = 2 * tp / (int(pred.sum()) + int(y.sum()) + missed)
        if f > best:
            best, thr = f, t
    return thr


def main() -> int:
    failures: list[str] = []
    X, y = toy()

    w = ts.balanced_weights(y)
    from sklearn.utils.class_weight import compute_class_weight
    cw = compute_class_weight("balanced", classes=np.array([False, True]), y=y)
    check("balanced_weights equals sklearn's class_weight='balanced'",
          np.allclose(w, np.where(y, cw[1], cw[0])), failures)

    from sklearn.linear_model import LogisticRegression
    sk = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, tol=1e-10).fit(X, y)
    th = ts.fit_lr(X, y, w, C=1.0)
    diff = float(np.max(np.abs(th - np.r_[sk.coef_[0], sk.intercept_])))
    check("fit_lr without prior equals sklearn LogisticRegression", diff < 1e-3, failures, f"max diff {diff:.2e}")

    prior = np.array([3.0, 2.0, -1.0, 4.0, 0.0])
    near = ts.fit_lr(X, y, w, C=1e-6, prior=prior)
    check("fit_lr with a tiny C stays at the prior coefficients", np.allclose(near[:-1], prior[:-1], atol=1e-3), failures)
    free = ts.fit_lr(X, y, w, C=1e6, prior=prior)
    check("fit_lr with a huge C ignores the prior", np.allclose(free[:-1], ts.fit_lr(X, y, w, C=1e6)[:-1], atol=1e-3), failures)
    yi = y & (X[:, 0] > 0.5)                         # imbalanced, unweighted: free bias = logit(share)
    zero = ts.fit_lr(X, yi, np.ones(len(yi)), C=1e-8)
    want = float(np.log(yi.mean() / (1 - yi.mean())))
    check("fit_lr does not penalise the bias",
          np.allclose(zero[:-1], 0, atol=1e-3) and abs(zero[-1] - want) < 1e-3, failures,
          f"bias {zero[-1]:.4f} vs {want:.4f}")

    p = ts.predict_lr(th, X)
    check("predict_lr equals sklearn predict_proba", np.allclose(p, sk.predict_proba(X)[:, 1], atol=1e-3), failures)

    rng = np.random.default_rng(1)
    ok = True
    for _ in range(50):
        n = int(rng.integers(5, 40))
        yy = rng.random(n) < 0.4
        ss = np.round(rng.random(n), 1)              # many ties
        miss = int(rng.integers(0, 10))
        ok &= ts.best_threshold(yy, ss, miss) == brute_threshold(yy, ss, miss)
    check("best_threshold equals brute force, with ties and missed gold pairs", bool(ok), failures)

    yy, ss = np.array([True, False, True, True]), np.array([0.9, 0.9, 0.8, 0.1])
    check("best_threshold only cuts between distinct scores", ts.best_threshold(yy, ss, 0) in (0.9, 0.8, 0.1), failures)

    check("labels: embedding suffix", ts.label("logreg_ecb_only_emb") == "LR, trained on ECB+ only + embedding", failures)
    check("labels: unknown model name passes through", ts.label("something_new") == "something_new", failures)
    check("labels: no model is called zero-shot on IDTE (misleading on ECB+ test)",
          not any("zero-shot on IDTE" in v for v in ts.LABELS.values()), failures)

    committed = ROOT / "validation" / "transfer-working-a-v0.1"
    if (committed / "transfer_results.json").is_file():
        import json
        rep = json.loads((committed / "transfer_results.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            ts.write_bundle(out, rep)
            same = all((out / f).read_bytes() == (committed / f).read_bytes()
                       for f in ("transfer_report.md", "idte_results.csv", "ecb_test_results.csv",
                                 "logreg_C_sweep.csv", "learning_curve.csv", "SHA256SUMS"))
        check("committed report rebuilds byte for byte from transfer_results.json", same, failures)
        rp = rep.get("reproduced", [])
        check("part D re-training reproduced every committed text-model score",
              len(rp) == 10 and all(r["test_f1_now"] == r["test_f1_committed"] for r in rp), failures,
              f"{len(rp)} rows")
        ref = rep["ecb_test"]["ref_all_candidates"]
        check("ECB+ test 'link every candidate' reference matches the published LH CoNLL (76.4 ± 0.2)",
              abs(ref["conll_f1"] - 76.4) <= 0.2, failures, f"{ref['conll_f1']}")
    else:
        print("skip committed report checks (validation/transfer-working-a-v0.1 not present)")

    print(f"\n{'all passed' if not failures else f'{len(failures)} failed'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
