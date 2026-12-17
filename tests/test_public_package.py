"""Tests for scripts/make_public_package.py.

Run:  python tests/test_public_package.py
The last check builds the real package into a temporary folder; it is skipped when the
release inputs under data/ are not present (e.g. a clean checkout without data).
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("make_public_package", ROOT / "scripts" / "make_public_package.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def check(name, ok, failures, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        failures.append(f"{name} {detail}".strip())


def tiny_package(d: Path):
    (d / "rdf").mkdir(parents=True)
    (d / "rdf" / "events.ttl").write_text('<a> <b> "c" .\n', encoding="utf-8")
    (d / "splits.csv").write_text("id,split\nm1,train\n", encoding="utf-8")
    files = [{"path": p, "sha256": pp.sha256(d / p)} for p in ("rdf/events.ttl", "splits.csv")]
    (d / "MANIFEST.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    sums = [f"{pp.sha256(p)}  {p.relative_to(d).as_posix()}" for p in sorted(d.rglob("*")) if p.is_file()]
    (d / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")


def main():
    f = []

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        ok = t / "ok.ttl"
        ok.write_text('<m> <https://schema.org/value> "2" .\n', encoding="utf-8")
        bad = t / "bad.ttl"
        bad.write_text('<a> <https://schema.org/headline> "x" .\n<m> <vocab#triggerText> "y" .\n', encoding="utf-8")
        badcsv = t / "bad.csv"
        badcsv.write_text("mention_id,evidence_text\nm1,some sentence\n", encoding="utf-8")
        check("restricted: clean file passes", pp.restricted_hits(ok) == [], f)
        hits = pp.restricted_hits(bad)
        check("restricted: headline and trigger caught", "schema.org/headline" in hits and "triggertext" in hits, f, hits)
        check("is_data: vocabulary and docs exempt, graph and CSV checked",
              not pp.is_data("rdf/vocab.ttl") and not pp.is_data("README.md") and not pp.is_data("queries/01.rq")
              and pp.is_data("rdf/events.ttl") and pp.is_data("splits/split_pairs.csv"), f)
        check("restricted: evidence column caught", pp.restricted_hits(badcsv) == ["evidence_text"], f)

    # the data dictionary documents exactly the package layout (+ manifest and sums)
    documented = pp.documented_paths(ROOT / "release" / "DATA_DICTIONARY.md")
    expected = set(pp.layout("working-a")) | {"MANIFEST.json", "SHA256SUMS.txt"}
    check("dictionary covers every package file", expected <= documented, f, sorted(expected - documented))
    check("dictionary names no extra file", documented <= expected, f, sorted(documented - expected))
    check("dataset card is the package README", pp.layout("working-a")["README.md"].name == "DATASET_CARD.md", f)

    # verify: a good copy passes; tampering, deletion and extra files are caught
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        tiny_package(d)
        check("verify: intact package", pp.verify(d) == [], f, pp.verify(d))
        (d / "splits.csv").write_text("id,split\nm1,test\n", encoding="utf-8")
        probs = pp.verify(d)
        check("verify: changed file caught", any("splits.csv: checksum differs" in p for p in probs), f, probs)
        (d / "extra.txt").write_text("x", encoding="utf-8")
        check("verify: unlisted file caught", any("extra.txt: not in SHA256SUMS" in p for p in pp.verify(d)), f)
        (d / "rdf" / "events.ttl").unlink()
        check("verify: missing file caught", any("rdf/events.ttl: missing" in p for p in pp.verify(d)), f)

    # full build from the real inputs, when present
    files = pp.layout("working-a")
    if all(p.exists() for p in files.values()):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "pkg"
            m = pp.build("working-a", out)
            check("build: verifies", pp.verify(out) == [], f, pp.verify(out)[:5])
            check("build: every layout file present", all((out / p).exists() for p in files), f)
            check("build: licence and w3id namespace recorded",
                  m["licence"].startswith("CC-BY-4.0") and m["namespace"] == "https://w3id.org/idte/"
                  and m["placeholder_namespace"] is False, f, (m["licence"], m["namespace"]))
            labels = (out / "annotation" / "independent_pair_labels.csv").read_text(encoding="utf-8")
            check("build: independent labels have only public columns",
                  labels.splitlines()[0] == ",".join(pp.PUBLIC_LABEL_COLUMNS), f, labels.splitlines()[0])
            reports = [(out / "annotation" / n).read_text(encoding="utf-8")
                       for n in ("annotation_report.md", "annotation_report.json")]
            src = json.loads((ROOT / "validation" / "annotation-working-a-v0.1" / "annotation_report.json")
                             .read_text(encoding="utf-8"))
            names = [n for v in src.get("annotators", {}).values() for n in v if not n.startswith("annotator")]
            check("build: no annotator names in the package",
                  not any(n in r for n in names for r in reports + [labels]), f)
            graph = (out / "rdf" / "events.ttl").read_text(encoding="utf-8")
            check("build: graph uses w3id and has a licence",
                  "https://example.org/" not in graph and "creativecommons.org/licenses/by/4.0" in graph, f)
            ttl = next(e for e in m["files"] if e["path"] == "rdf/events.ttl")
            check("build: triple count recorded", ttl.get("triples", 0) > 0, f, ttl)
            sm = next(e for e in m["files"] if e["path"] == "splits/split_mentions.csv")
            check("build: row count recorded", sm.get("rows") == m["counts"]["mentions"], f, sm)
            check("build: no restricted text in data files",
                  all(not pp.restricted_hits(p) for p in out.rglob("*")
                      if p.is_file() and pp.is_data(p.relative_to(out).as_posix())), f)
            check("build: graph has no trigger text", "triggerText" not in (out / "rdf" / "events.ttl").read_text(encoding="utf-8"), f)
    else:
        print("skip build: release inputs under data/ not present")

    print(f"\n{'FAILED' if f else 'all passed'}: {len(f)} failure(s)")
    for x in f:
        print("  -", x)
    return 1 if f else 0


if __name__ == "__main__":
    sys.exit(main())
