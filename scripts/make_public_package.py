#!/usr/bin/env python3
"""Assemble the text-free public package of release v0.1, with manifest and checksums.

  python scripts/make_public_package.py --name working-a            # build
  python scripts/make_public_package.py --verify PACKAGE_DIR         # check a copy

Licence CC BY 4.0 (data) and MIT (code); namespace https://w3id.org/idte/. Location
and agency values that name a person are already left out by export_rdf.py
(redact_names.py). The DOI is added when the release is archived on Zenodo.

Inputs (all produced by earlier steps; nothing is recomputed here):
    data/processed/ncb_bulletins/rdf/NAME-v0.1/        public RDF (export_rdf.py, no --include-text)
    rdf/queries/*.rq                                   example SPARQL queries
    validation/rdf-NAME-v0.1/rdf_report.json           counts, SHACL result, file hashes
    validation/splits-NAME-v0.1/                       split ids and report (make_splits.py)
    validation/baselines-NAME-v0.1[-independent]/      baseline results (v0.1 / independent labels)
    validation/gnn-NAME-v0.1[-independent]/            GraphSAGE results (v0.1 / independent labels)
    validation/annotation-NAME-v0.1/                   agreement and accuracy report (counts only)
    data/.../annotation/NAME-v0.1/results/final_independent_labels.csv
                                                       independent pair labels; only ids, strata and
                                                       labels are published (no names, dates or reasons)
    release/DATASET_CARD.md, release/DATA_DICTIONARY.md, annotation/GUIDELINES.md

Checks before writing (the build stops on any failure):
    - the RDF report says include_text = false;
    - the RDF files are byte-identical to the hashes in that report;
    - no data file holds a restricted field: headline, trigger text, article URL,
      evidence sentence (RESTRICTED_MARKERS below; vocabulary, shapes, queries
      and documentation may name them and are not checked);
    - every file listed in the data dictionary is present, and vice versa.

Writes data/release/idte-NAME-v0.1-public/ (never committed: built from data/), with
    MANIFEST.json      version, status, source commit, per-file bytes, sha256, rows/triples
    SHA256SUMS.txt     `sha256sum -c` format, every file except itself
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "ncb_bulletins"
VERSION = "0.1"
STATUS = ("release v0.1: text-free; v0.1 pair labels are not independent, the blind adjudicated "
          "independent labels are included as an additional reference")
LICENCE = "CC-BY-4.0 (data, annotations, RDF); MIT (code)"
NAMESPACE = "https://w3id.org/idte/"
# columns of the independent labels that may be published (no annotator names, dates or reasons)
PUBLIC_LABEL_COLUMNS = ("item_id", "pair_id", "origin", "stratum", "label", "decided_by", "label_A", "label_B")

# Text that must never appear in the public package (predicates or column names of
# restricted fields). Lower-cased substring match.
RESTRICTED_MARKERS = (
    "schema.org/headline", "schema:headline", "\"headline\"",
    "triggertext", "schema.org/url", "schema:url",
    "evidence_text", "\"evidence\"", "article_text", "page_text",
)
TEXT_FILES = (".ttl", ".jsonld", ".csv", ".json", ".rq", ".md", ".txt")


def is_data(rel: str) -> bool:
    """Files that hold data and must be free of restricted fields. Documentation and
    schema files (vocabulary, shapes, queries) may name a restricted property to
    declare or explain it, e.g. dte:triggerText in vocab.ttl."""
    return not (rel.endswith(".md") or rel in ("rdf/vocab.ttl", "rdf/shapes.ttl")
                or rel.startswith("queries/"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def layout(name: str) -> dict[str, Path]:
    """Package path -> source path. The data dictionary documents exactly these."""
    rdf = DATA / "rdf" / f"{name}-v0.1"
    val = ROOT / "validation"
    files = {f"rdf/{f}": rdf / f for f in
             ("events.ttl", "events.jsonld", "context.jsonld", "vocab.ttl", "shapes.ttl")}
    files["rdf/rdf_report.json"] = val / f"rdf-{name}-v0.1" / "rdf_report.json"
    for q in sorted((ROOT / "rdf" / "queries").glob("*.rq")):
        files[f"queries/{q.name}"] = q
    for f in ("split_mentions.csv", "split_pairs.csv", "split_clusters.csv", "split_report.json"):
        files[f"splits/{f}"] = val / f"splits-{name}-v0.1" / f
    for f in ("baseline_results.csv", "baseline_results.json", "baseline_report.md", "predictions.csv"):
        files[f"baselines/{f}"] = val / f"baselines-{name}-v0.1" / f
        files[f"baselines/independent/{f}"] = val / f"baselines-{name}-v0.1-independent" / f
    for f in ("gnn_results.csv", "gnn_results.json", "gnn_report.md", "predictions.csv", "run_manifest.json"):
        files[f"gnn/{f}"] = val / f"gnn-{name}-v0.1" / f
        files[f"gnn/independent/{f}"] = val / f"gnn-{name}-v0.1-independent" / f
    for f in ("annotation_report.md", "annotation_report.json"):
        files[f"annotation/{f}"] = val / f"annotation-{name}-v0.1" / f
    files["annotation/independent_pair_labels.csv"] = (
        DATA / "annotation" / f"{name}-v0.1" / "results" / "final_independent_labels.csv")
    files["LICENSE.md"] = ROOT / "release" / "LICENSE-DATA.md"
    files["README.md"] = ROOT / "release" / "DATASET_CARD.md"
    files["DATA_DICTIONARY.md"] = ROOT / "release" / "DATA_DICTIONARY.md"
    files["annotation/GUIDELINES.md"] = ROOT / "annotation" / "GUIDELINES.md"
    return files


def public_labels(src: Path, dst: Path) -> None:
    """Write the independent pair labels with only PUBLIC_LABEL_COLUMNS (ids, strata, labels)."""
    with src.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    with dst.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PUBLIC_LABEL_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def without_annotator_names(src: Path, dst: Path) -> None:
    """Copy the annotation report with the annotators' names replaced by their roles."""
    if src.suffix == ".json":
        report = json.loads(src.read_text(encoding="utf-8"))
        report["annotators"] = {role: [f"annotator {role}"] for role in report.get("annotators", {})}
        dst.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return
    lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
    dst.write_text("".join("Annotators A and B: two student annotators (not authors)\n"
                           if ln.startswith("Annotators A:") else ln for ln in lines), encoding="utf-8")


def restricted_hits(path: Path) -> list[str]:
    if path.suffix not in TEXT_FILES:
        return []
    text = path.read_text(encoding="utf-8-sig", errors="replace").lower()
    return [m for m in RESTRICTED_MARKERS if m in text]


def count_rows(path: Path) -> int | None:
    if path.suffix != ".csv":
        return None
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return max(sum(1 for _ in csv.reader(fh)) - 1, 0)


def documented_paths(dictionary: Path) -> set[str]:
    """Package paths named in the data dictionary's file table: rows like | `rdf/events.ttl` | ..."""
    out = set()
    for line in dictionary.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0].startswith("`") and cells[0].endswith("`"):
            p = cells[0].strip("`")
            if "/" in p or p.endswith((".md", ".json", ".txt")):
                out.add(p)
    return out


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def preflight(name: str, files: dict[str, Path]) -> list[str]:
    problems = [f"missing input: {src.relative_to(ROOT)}" for src in files.values() if not src.exists()]
    if problems:
        return problems
    report = json.loads(files["rdf/rdf_report.json"].read_text(encoding="utf-8"))
    if report.get("include_text") is not False:
        problems.append("rdf_report.json: include_text is not false (restricted export?)")
    for fname, want in report.get("files_sha256", {}).items():
        got = sha256(files[f"rdf/{fname}"])
        if got != want:
            problems.append(f"rdf/{fname}: hash differs from rdf_report.json (re-run export_rdf.py)")
    for pkg, src in files.items():
        if not is_data(pkg):
            continue
        hits = restricted_hits(src)
        if hits:
            problems.append(f"{pkg}: restricted field(s) {hits}")
    documented = documented_paths(files["DATA_DICTIONARY.md"])
    expected = set(files) | {"MANIFEST.json", "SHA256SUMS.txt"}
    for p in sorted(expected - documented):
        problems.append(f"{p}: not described in DATA_DICTIONARY.md")
    for p in sorted(documented - expected):
        problems.append(f"{p}: in DATA_DICTIONARY.md but not in the package")
    return problems


def build(name: str, out: Path) -> dict:
    files = layout(name)
    problems = preflight(name, files)
    if problems:
        raise SystemExit("not built:\n  " + "\n  ".join(problems))
    if out.exists():
        shutil.rmtree(out)
    report = json.loads(files["rdf/rdf_report.json"].read_text(encoding="utf-8"))
    entries = []
    for pkg, src in sorted(files.items()):
        dst = out / pkg
        dst.parent.mkdir(parents=True, exist_ok=True)
        if pkg == "annotation/independent_pair_labels.csv":
            public_labels(src, dst)
        elif pkg in ("annotation/annotation_report.md", "annotation/annotation_report.json"):
            without_annotator_names(src, dst)
        else:
            shutil.copyfile(src, dst)
        e = {"path": pkg, "bytes": dst.stat().st_size, "sha256": sha256(dst)}
        rows = count_rows(dst)
        if rows is not None:
            e["rows"] = rows
        if pkg in ("rdf/events.ttl", "rdf/events.jsonld"):
            e["triples"] = report["triples"]
        entries.append(e)
    manifest = {
        "name": f"IDTE {name} release v{VERSION} (public, text-free)",
        "version": VERSION,
        "status": STATUS,
        "source_commit": git_commit(),
        "namespace": report.get("base"),
        "placeholder_namespace": report.get("placeholder_namespace"),
        "licence": LICENCE,
        "doi": "assigned by Zenodo on archiving (see the repository README)",
        "counts": report.get("counts", {}),
        "shacl_conforms": report.get("shacl", {}).get("conforms"),
        "files": entries,
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    sums = [f"{sha256(p)}  {p.relative_to(out).as_posix()}"
            for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"]
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return manifest


def verify(pkg: Path) -> list[str]:
    """Problems found in a package copy; empty list = it verifies."""
    problems = []
    sums = pkg / "SHA256SUMS.txt"
    if not sums.exists():
        return ["SHA256SUMS.txt missing"]
    listed = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split("  ", 1)
            listed[rel] = digest
    present = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*")
               if p.is_file() and p.name != "SHA256SUMS.txt"}
    for rel in sorted(present - set(listed)):
        problems.append(f"{rel}: not in SHA256SUMS.txt")
    for rel, digest in sorted(listed.items()):
        if rel not in present:
            problems.append(f"{rel}: missing")
        elif sha256(pkg / rel) != digest:
            problems.append(f"{rel}: checksum differs")
    manifest = json.loads((pkg / "MANIFEST.json").read_text(encoding="utf-8")) if (pkg / "MANIFEST.json").exists() else {}
    for e in manifest.get("files", []):
        p = pkg / e["path"]
        if p.exists() and sha256(p) != e["sha256"]:
            problems.append(f"{e['path']}: differs from MANIFEST.json")
    for rel in sorted(present):
        if is_data(rel):
            hits = restricted_hits(pkg / rel)
            if hits:
                problems.append(f"{rel}: restricted field(s) {hits}")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", default="working-a")
    p.add_argument("--out", type=Path, help="default data/release/idte-NAME-v0.1-public")
    p.add_argument("--verify", type=Path, metavar="PACKAGE_DIR", help="only verify an existing package")
    a = p.parse_args(argv)
    if a.verify:
        problems = verify(a.verify)
        print("\n".join(problems) if problems else f"OK: {a.verify} verifies")
        return 1 if problems else 0
    out = a.out or ROOT / "data" / "release" / f"idte-{a.name}-v{VERSION}-public"
    m = build(a.name, out)
    problems = verify(out)
    total = sum(e["bytes"] for e in m["files"])
    print(f"built {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}: "
          f"{len(m['files'])} files + MANIFEST.json + SHA256SUMS.txt, {total / 1e6:.1f} MB, "
          f"source commit {m['source_commit']}")
    print("verify:", "OK" if not problems else problems)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
