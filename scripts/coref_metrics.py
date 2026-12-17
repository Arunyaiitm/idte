#!/usr/bin/env python3
"""Coreference metrics: MUC, B-cubed, CEAF-e, LEA and CoNLL F1 (the mean of the
first three), with singletons included, following the CoNLL reference scorer
(CoVal). Clusters are lists of mention ids; a mention missing from one side
counts as a singleton there.

Checked against CoVal on the ECB+ key files of Issue #8 Phase 1
(tests/test_baselines.py): identical to the reported precision.

  python scripts/coref_metrics.py KEY.keyfile RESPONSE.keyfile
"""

from __future__ import annotations

import re
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def _prf(rn, rd, pn, pd):
    r = rn / rd if rd else 0.0
    p = pn / pd if pd else 0.0
    return r, p, (2 * p * r / (p + r) if p + r else 0.0)


def _complete(key, resp):
    """Same mention set on both sides: a mention only in one side is a singleton in the other."""
    key = [list(c) for c in key if c]
    resp = [list(c) for c in resp if c]
    km = {m for c in key for m in c}
    rm = {m for c in resp for m in c}
    key += [[m] for m in sorted(rm - km)]
    resp += [[m] for m in sorted(km - rm)]
    return key, resp


def _index(clusters):
    return {m: i for i, c in enumerate(clusters) for m in c}


def muc(key, resp):
    def part(a, b_of):
        num = sum(len(c) - len({b_of[m] for m in c}) for c in a)
        den = sum(len(c) - 1 for c in a)
        return num, den
    rn, rd = part(key, _index(resp))
    pn, pd = part(resp, _index(key))
    return _prf(rn, rd, pn, pd)


def b_cubed(key, resp):
    """B-cubed recall, precision and F1 (Bagga and Baldwin 1998), averaged over mentions."""
    def part(a, b):
        b_of = _index(b)
        num = 0.0
        for c in a:
            counts = defaultdict(int)
            for m in c:
                counts[b_of[m]] += 1
            num += sum(n * n for n in counts.values()) / len(c)
        return num, sum(len(c) for c in a)
    rn, rd = part(key, resp)
    pn, pd = part(resp, key)
    return _prf(rn, rd, pn, pd)


def ceaf_e(key, resp):
    ks, rs = [set(c) for c in key], [set(c) for c in resp]
    sim = np.zeros((len(ks), len(rs)))
    r_of = _index(resp)
    for i, k in enumerate(ks):
        for j in {r_of[m] for m in k}:
            sim[i, j] = 2 * len(k & rs[j]) / (len(k) + len(rs[j]))
    rows, cols = linear_sum_assignment(-sim)
    total = sim[rows, cols].sum()
    return _prf(total, len(ks), total, len(rs))


def lea(key, resp):
    """LEA (Moosavi and Strube 2016): link-based entity-aware recall, precision and F1.

    Each cluster is weighted by its size; a singleton has one self-link that is resolved
    only if the other side also has it as a singleton, as in the CoVal scorer.
    """
    def links(n):
        return n * (n - 1) / 2 if n > 1 else 1   # a singleton has one self-link

    def part(a, b):
        b_of = _index(b)
        b_size = {i: len(c) for i, c in enumerate(b)}
        num = den = 0.0
        for c in a:
            counts = defaultdict(int)
            for m in c:
                counts[b_of[m]] += 1
            if len(c) == 1:
                (j,), = [tuple(counts)]
                common = 1 if b_size[j] == 1 else 0
            else:
                common = sum(n * (n - 1) / 2 for n in counts.values())
            num += len(c) * common / links(len(c))
            den += len(c)
        return num, den
    rn, rd = part(key, resp)
    pn, pd = part(resp, key)
    return _prf(rn, rd, pn, pd)


def score(key, resp) -> dict:
    """All metrics, as percentages rounded to 2 places."""
    key, resp = _complete(key, resp)
    out = {}
    for name, fn in (("muc", muc), ("b3", b_cubed), ("ceafe", ceaf_e), ("lea", lea)):
        r, p, f = fn(key, resp)
        out[name] = {"r": round(100 * r, 2), "p": round(100 * p, 2), "f1": round(100 * f, 2)}
    out["conll_f1"] = round((out["muc"]["f1"] + out["b3"]["f1"] + out["ceafe"]["f1"]) / 3, 2)
    return out


def read_keyfile(path) -> list[list[str]]:
    """Clusters of a one-mention-per-line CoNLL key file (as lemma_ce_coref writes them)."""
    clusters = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 5 or line.startswith("#"):
            continue
        for cid in re.findall(r"\d+", parts[-1]):
            clusters[cid].append(parts[3])
    return list(clusters.values())


if __name__ == "__main__":
    s = score(read_keyfile(sys.argv[1]), read_keyfile(sys.argv[2]))
    for k in ("muc", "b3", "ceafe", "lea"):
        print(f"{k:6} R {s[k]['r']:6.2f}  P {s[k]['p']:6.2f}  F1 {s[k]['f1']:6.2f}")
    print(f"CoNLL F1 {s['conll_f1']:.2f}")
