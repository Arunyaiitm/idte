"""Tests for scripts/make_splits.py and scripts/export_rdf.py.

Run:  python tests/test_release.py      (needs rdflib: run in the dev container)
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sp = load("make_splits")
ex = load("export_rdf")


def check(name, ok, failures, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        failures.append(f"{name} {detail}".strip())


def main():
    f = []

    # components: edges join, isolated mentions stay alone
    comps = sp.components(["a", "b", "c", "d", "e"], [("a", "b"), ("b", "c")])
    for u, d in (("bhaskar.com/local/x", "bhaskar.com"), ("https://www.thehawk.in/news/x", "thehawk.in"),
                 ("http://WWW.Example.com", "example.com"), ("www.amarujala.com/amp/x", "amarujala.com")):
        check(f"source domain: {u}", ex.source_domain(u) == d, f, ex.source_domain(u))
    j1 = '{"@graph": [{"@id": "b", "p": ["y", "x"]}, {"@id": "a", "l": {"@list": [2, 1]}}]}'
    j2 = '{"@graph": [{"@id": "a", "l": {"@list": [2, 1]}}, {"@id": "b", "p": ["x", "y"]}]}'
    c1 = ex.canonical_jsonld(j1)
    check("jsonld: same graph in any order gives identical bytes", c1 == ex.canonical_jsonld(j2), f)
    a_node = [n for n in json.loads(c1)["@graph"] if n["@id"] == "a"][0]
    check("jsonld: @list order kept", a_node["l"]["@list"] == [2, 1], f, a_node)
    check("components: chain joined", sorted(map(sorted, comps)) == [["a", "b", "c"], ["d"], ["e"]], f, comps)

    # temporal: whole components, ordered by first date
    dates = {"a": "2026-07-01", "b": "2026-07-09", "c": "2026-07-02", "d": "2026-07-03", "e": "2026-07-10"}
    s = sp.assign([["a", "b"], ["c"], ["d"], ["e"]], dates, (0.6, 0.2, 0.2))
    check("temporal: component kept together", s["a"] == s["b"], f, s)
    check("temporal: latest goes to test", s["e"] == "test", f, s)

    # balanced: targets respected roughly, every component whole
    comps = [[f"m{i}_{j}" for j in range(n)] for i, n in enumerate([10, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])]
    stats = {i: Counter({"mentions": len(c), "hindi": len(c) // 2, "pairs": len(c) - 1,
                         "multi_mention_clusters": int(len(c) > 1), "cross_article_clusters": 0})
             for i, c in enumerate(comps)}
    s = sp.balanced(comps, stats, (0.7, 0.15, 0.15))
    check("balanced: components whole", all(len({s[m] for m in c}) == 1 for c in comps), f)
    n = Counter(s.values())
    check("balanced: all three splits used", set(n) == {"train", "dev", "test"}, f, n)
    check("balanced: largest component in train", s["m0_0"] == "train", f, s["m0_0"])
    check("balanced: deterministic", s == sp.balanced(comps, stats, (0.7, 0.15, 0.15)), f)

    check("crossing counts pairs across splits", sp.crossing([("a", "b"), ("a", "e")], {"a": "train", "b": "train",
                                                                                   "e": "test"}) == 1, f)

    # normalised amounts
    na = ex.normalised_amount
    check("amount: 2 kg -> 2000 g", na({"quantity": "2", "unit": "kg"}) == ("mass", 2000.0), f,
          na({"quantity": "2", "unit": "kg"}))
    check("amount: Hindi 4.60 ग्राम", na({"quantity": "4.60", "unit": "ग्राम"}) == ("mass", 4.6), f)
    check("amount: litres", na({"quantity": "20", "unit": "लीटर"}) == ("volume", 20.0), f)
    check("amount: none", na({"quantity": "", "unit": ""}) is None, f)
    check("amount: list of two is ambiguous", na({"quantity": ["2", "5"], "unit": "kg"}) is None, f,
          na({"quantity": ["2", "5"], "unit": "kg"}))

    if f:
        print(f"\n{len(f)} FAILED:\n  " + "\n  ".join(f))
        return 1
    print("\nall passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
