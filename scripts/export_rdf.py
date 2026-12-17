#!/usr/bin/env python3
"""RDF / JSON-LD export of release v0.1 (ESWC resource plan, section 3).

  python scripts/export_rdf.py --name working-a [--include-text] [--base URI]

Model (rdf/vocab.ttl):
  dte:Bulletin           an NCB news bulletin (one PDF)
  schema:NewsArticle     a news report inside a bulletin   --dte:inBulletin-->  Bulletin
  dte:EventMention       one extracted event               --dte:inArticle-->   NewsArticle
                         type, substance (text + normalised concept), quantity (as written
                         + normalised to g / l / items), location, date and agency as written,
                         language, split, prov:wasGeneratedBy the extraction run
  sem:Event              one real-world event = one coreference cluster
                         --gaf:denotedBy--> each of its mentions
  dte:CoreferenceJudgement  a labelled mention pair, with label source and review status
  dte:ExtractionRun      prov:Activity: OneKE commit, model, schema version
  skos:ConceptScheme     event types, substances, coreference labels
  dte:Split              train / dev / test (validation/splits-NAME-v0.1)
  dcat:Dataset + VoID    dataset metadata and statistics

IRIs: mention, article and bulletin ids are the pipeline's own stable ids. An
event's IRI is event/<its smallest mention id>, so it does not depend on the
order of clusters.

Public by default: NO article text, evidence sentence, trigger span, headline or
URL. Only the source domain is kept. --include-text adds trigger, headline and
URL for the restricted package. Argument values (substance, location, agency,
date) are kept as written when at most --max-arg-chars long (default 80); longer
ones are usually a copied sentence, can name people, and are left out of the
public package (counted in the report). Location and agency values that name or
point to a person (an officer, an accused; scripts/redact_names.py) are also left
out of the public package. The restricted package keeps every value.

Writes   data/processed/ncb_bulletins/rdf/NAME-v0.1[-restricted]/  (never committed)
            events.ttl, events.jsonld, context.jsonld, vocab.ttl, shapes.ttl
         validation/rdf-NAME-v0.1/rdf_report.json  (counts, SHACL result, query
            result sizes; no text: safe to commit)
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCAT, DCTERMS, OWL, PROV, RDF, RDFS, SKOS, VOID, XSD

_spec = importlib.util.spec_from_file_location(
    "make_annotation_package", Path(__file__).resolve().parent / "make_annotation_package.py")
pkgmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pkgmod)
cm = pkgmod.cm
_spec = importlib.util.spec_from_file_location(
    "redact_names", Path(__file__).resolve().parent / "redact_names.py")
_redact = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_redact)
names_person = _redact.names_person
checks = cm.checks

SEM = Namespace("http://semanticweb.cs.vu.nl/2009/11/sem/")
GAF = Namespace("http://groundedannotationframework.org/gaf#")
SDO = Namespace("https://schema.org/")
BASE = "https://w3id.org/idte/"   # persistent namespace; rdf/*.ttl and rdf/queries use it
LICENCE = URIRef("https://creativecommons.org/licenses/by/4.0/")
UNIT_CODE = {"mass": "GRM", "volume": "LTR", "count": "C62"}   # UN/CEFACT common codes
RDF_DIR = cm._ROOT / "rdf"



def source_domain(url: str) -> str:
    """Newspaper domain of a source URL, with or without a scheme: 'https://www.x.com/a' -> 'x.com'."""
    u = url.strip().lower()
    for scheme in ("https://", "http://"):
        u = u.removeprefix(scheme)
    return u.split("/")[0].removeprefix("www.")

def text(v) -> str:
    return pkgmod.text(v)


def normalised_amount(args: dict) -> tuple[str, float] | None:
    """The single amount stated, in base units; None if none or ambiguous
    (several quantities listed, or several amounts found)."""
    q = args.get("quantity")
    if isinstance(q, list) and len(q) > 1:
        return None
    got = set(checks.mention_amounts({"quantity": text(args.get("quantity")), "unit": text(args.get("unit"))}))
    return got.pop() if len(got) == 1 else None


def build_graph(args) -> tuple[Graph, dict]:
    """Build the RDF graph of release v0.1 and return it with entity counts.

    Adds bulletins, articles, mentions (with SKOS substance concepts and normalised
    amounts), events (sem:Event, gaf:denotedBy their mentions), coreference judgements
    with label source, extraction runs (PROV) and the DCAT / VoID dataset description.
    Text fields (evidence, trigger, headline, URL) and argument values over 80 characters
    are only added with --include-text.
    """
    base = args.base.rstrip("/") + "/"
    D = Namespace(base)
    V = Namespace(base + "vocab#")
    g = Graph()
    for p, ns in (("dte", V), ("d", D), ("sem", SEM), ("gaf", GAF), ("prov", PROV), ("skos", SKOS),
                  ("schema", SDO), ("dct", DCTERMS), ("dcat", DCAT), ("void", VOID), ("xsd", XSD),
                  ("rdfs", RDFS), ("owl", OWL)):
        g.bind(p, ns)

    coref_dir = args.out_dir / args.name
    inputs = json.loads((coref_dir / "inputs.json").read_text(encoding="utf-8"))
    cfg = cm.load_config(args.config)
    runs = [cm._ROOT / p for p in inputs["run_paths"]]
    mentions, _ = cm.load_mentions(runs, cfg)
    clusters = cm.read_jsonl(coref_dir / "event_clusters.jsonl")
    pairs = cm.read_jsonl(coref_dir / "coreference_pairs.jsonl")
    labels = cm.all_labels(coref_dir)
    split_dir = args.bundle_dir / f"splits-{args.name}-v0.1"
    with (split_dir / "split_mentions.csv").open(encoding="utf-8-sig", newline="") as fh:
        split_of = {r["mention_id"]: r["split"] for r in csv.DictReader(fh)}
    missing = [m["mention_id"] for m in mentions if m["mention_id"] not in split_of]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} mentions have no split; rerun scripts/make_splits.py")
    articles = {}
    with args.articles.open(encoding="utf-8") as fh:
        for line in fh:
            a = json.loads(line)
            articles[a["article_id"]] = a

    stats = Counter()

    def keep_value(v: str) -> bool:
        """Public package: an argument longer than --max-arg-chars is usually a copied
        sentence (it can name people), so it is left out. The restricted one keeps it."""
        return args.include_text or len(v) <= args.max_arg_chars

    # ---- concept schemes
    def scheme(name, title):
        s = V[f"{name}Scheme"]
        g.add((s, RDF.type, SKOS.ConceptScheme))
        g.add((s, SKOS.prefLabel, Literal(title, lang="en")))
        return s

    et_scheme = scheme("EventType", "Event types")
    sub_scheme = scheme("Substance", "Substances (normalised)")
    lab_scheme = scheme("CoreferenceLabel", "Coreference labels")

    def concept(ns_part, key, sch, label):
        c = V[f"{ns_part}/{key}"] if ns_part else V[key]
        if (c, RDF.type, SKOS.Concept) not in g:
            g.add((c, RDF.type, SKOS.Concept))
            g.add((c, SKOS.inScheme, sch))
            g.add((c, SKOS.prefLabel, Literal(label, lang="en")))
        return c

    for lab in cm.LABELS:
        concept("", lab, lab_scheme, lab.replace("_", " ").lower())
    for s in ("train", "dev", "test"):
        g.add((V[f"split/{s}"], RDF.type, V.Split))
        g.add((V[f"split/{s}"], RDFS.label, Literal(s)))

    # ---- extraction runs
    run_iri = {}
    for m in mentions:
        if m["run"] in run_iri:
            continue
        r = D[f"run/{m['run']}"]
        run_iri[m["run"]] = r
        ex = m.get("extractor") or {}
        g.add((r, RDF.type, V.ExtractionRun))
        g.add((r, RDFS.label, Literal(f"extraction run {m['run']}")))
        if ex.get("tool"):
            agent = D[f"software/{ex['tool'].lower()}/{ex.get('oneke_commit', 'unknown')}"]
            g.add((agent, RDF.type, PROV.SoftwareAgent))
            g.add((agent, RDFS.label, Literal(f"{ex['tool']} {ex.get('oneke_commit', '')[:7]}".strip())))
            g.add((r, PROV.wasAssociatedWith, agent))
        if ex.get("model"):
            g.add((r, V.model, Literal(ex["model"])))
        if ex.get("schema_version") is not None:
            g.add((r, V.schemaVersion, Literal(str(ex["schema_version"]))))

    # ---- bulletins, articles, mentions
    for m in mentions:
        a = m["arguments"]
        art = articles.get(m["article_id"], {})
        b = D[f"bulletin/{Path(m['source_file']).stem}"]
        if (b, RDF.type, V.Bulletin) not in g:
            g.add((b, RDF.type, V.Bulletin))
            g.add((b, DCTERMS.date, Literal(m["bulletin_date"], datatype=XSD.date)))
            g.add((b, DCTERMS.identifier, Literal(Path(m["source_file"]).name)))
            g.add((b, DCTERMS.publisher, Literal("Narcotics Control Bureau, India")))
            stats["bulletins"] += 1
        ar = D[f"article/{m['article_id']}"]
        if (ar, RDF.type, SDO.NewsArticle) not in g:
            g.add((ar, RDF.type, SDO.NewsArticle))
            g.add((ar, DCTERMS.identifier, Literal(m["article_id"])))
            g.add((ar, V.inBulletin, b))
            g.add((ar, V.bulletinPage, Literal(int(art.get("start_page") or m["source_page"]))))
            url = text(m.get("source_url"))
            if url:
                g.add((ar, V.sourceDomain, Literal(source_domain(url))))
                if args.include_text:
                    g.add((ar, SDO.url, Literal(url)))
            if args.include_text and art.get("headline"):
                g.add((ar, SDO.headline, Literal(text(art["headline"]))))
            stats["articles"] += 1

        mi = D[f"mention/{m['mention_id']}"]
        g.add((mi, RDF.type, V.EventMention))
        g.add((mi, DCTERMS.identifier, Literal(m["mention_id"])))
        g.add((mi, V.inArticle, ar))
        g.add((mi, PROV.wasGeneratedBy, run_iri[m["run"]]))
        g.add((mi, V.eventType, concept("eventType", m["event_type"], et_scheme, m["event_type"].replace("_", " "))))
        g.add((mi, DCTERMS.language, Literal("hi" if pkgmod.is_hindi(m) else "en")))
        g.add((mi, V.inSplit, V[f"split/{split_of[m['mention_id']]}"]))
        if text(a.get("substance")):
            if keep_value(text(a["substance"])):
                g.add((mi, V.substanceText, Literal(text(a["substance"]))))
            else:
                stats["dropped_long_substance"] += 1
            for key in sorted(m["_substances"]):
                g.add((mi, V.substance, concept("substance", key, sub_scheme, key.replace("_", " "))))
        if text(a.get("quantity")) or text(a.get("unit")):
            q = URIRef(f"{mi}#quantity")
            g.add((mi, V.quantity, q))
            g.add((q, RDF.type, SDO.QuantitativeValue))
            if text(a.get("quantity")):
                g.add((q, SDO.value, Literal(text(a["quantity"]))))
            if text(a.get("unit")):
                g.add((q, SDO.unitText, Literal(text(a["unit"]))))
        amt = normalised_amount(a)
        if amt and amt[1] > 0:
            n = URIRef(f"{mi}#amount")
            g.add((mi, V.normalisedAmount, n))
            g.add((n, RDF.type, SDO.QuantitativeValue))
            lex = format(Decimal(str(round(amt[1], 6))).normalize(), "f")
            lex = lex if "." in lex else lex + ".0"   # canonical form, as Turtle writes it
            g.add((n, SDO.value, Literal(lex, datatype=XSD.decimal)))
            g.add((n, SDO.unitCode, Literal(UNIT_CODE[amt[0]])))
            stats["mentions_with_normalised_amount"] += 1
        elif text(a.get("quantity")):
            stats["mentions_quantity_not_normalised"] += 1
        for key, prop in (("location", V.locationText), ("agency", V.agencyText), ("date", V.dateText)):
            if text(a.get(key)):
                if not keep_value(text(a[key])):
                    stats[f"dropped_long_{key}"] += 1
                elif key != "date" and not args.include_text and names_person(text(a[key])):
                    stats[f"dropped_person_{key}"] += 1
                else:
                    g.add((mi, prop, Literal(text(a[key]))))
        if args.include_text and text(m.get("event_trigger")):
            g.add((mi, V.triggerText, Literal(text(m["event_trigger"]))))
        stats["mentions"] += 1

    # ---- events (clusters)
    for c in clusters:
        anchor = min(c["mention_ids"])
        ev = D[f"event/{anchor}"]
        g.add((ev, RDF.type, SEM.Event))
        g.add((ev, DCTERMS.identifier, Literal(anchor)))
        g.add((ev, V.mentionCount, Literal(c["size"])))
        g.add((ev, V.firstReported, Literal(c["first_bulletin_date"], datatype=XSD.date)))
        g.add((ev, V.inSplit, V[f"split/{split_of[anchor]}"]))
        for t in c["event_types"]:
            g.add((ev, SEM.eventType, concept("eventType", t, et_scheme, t.replace("_", " "))))
        for mid in c["mention_ids"]:
            g.add((ev, GAF.denotedBy, D[f"mention/{mid}"]))
        stats["events"] += 1
        stats["multi_mention_events"] += c["size"] > 1
        stats["cross_article_events"] += len(c["article_ids"]) > 1

    # ---- coreference judgements (every labelled pair)
    for pid, lab in sorted(labels.items()):
        a_id, b_id = pid.split("__")
        if split_of[a_id] != split_of[b_id]:
            raise SystemExit(f"ERROR: labelled pair {pid} crosses splits; rerun scripts/make_splits.py")
        j = D[f"pair/{pid}"]
        g.add((j, RDF.type, V.CoreferenceJudgement))
        g.add((j, V.mentionA, D[f"mention/{a_id}"]))
        g.add((j, V.mentionB, D[f"mention/{b_id}"]))
        g.add((j, V.label, V[lab["label"]]))
        g.add((j, V.labelSource, Literal(lab["source"])))
        g.add((j, V.reviewStatus, Literal(args.review_status)))
        g.add((j, V.inSplit, V[f"split/{split_of[a_id]}"]))
        stats["judgements"] += 1
        stats[f"judgements_{lab['label']}"] += 1
        stats[f"judgements_source_{lab['source']}"] += 1

    # ---- dataset metadata (DCAT + VoID)
    ds = D["dataset/v0.1"]
    g.add((ds, RDF.type, DCAT.Dataset))
    g.add((ds, RDF.type, VOID.Dataset))
    g.add((ds, DCTERMS.title, Literal("NCB drug-trafficking events, release v0.1", lang="en")))
    g.add((ds, DCTERMS.description, Literal(
        "Structured drug- and liquor-enforcement event mentions extracted from NCB news bulletins, "
        "with cross-document event coreference links and provenance.", lang="en")))
    g.add((ds, OWL.versionInfo, Literal("0.1")))
    g.add((ds, DCTERMS.conformsTo, URIRef(base + "shapes")))
    for vocab in (SEM, GAF, PROV, SKOS, SDO, DCTERMS, DCAT, VOID):
        g.add((ds, VOID.vocabulary, URIRef(str(vocab))))
    g.add((ds, DCTERMS.license, LICENCE))
    g.add((ds, RDFS.comment, Literal(
        "RESTRICTED graph with article-derived text: not for redistribution." if args.include_text else
        "Text-free public graph: no article text, headline, trigger or URL; argument values that "
        "name a person are left out.", lang="en")))
    for cls, n in ((V.EventMention, stats["mentions"]), (SEM.Event, stats["events"]),
                   (V.CoreferenceJudgement, stats["judgements"]), (SDO.NewsArticle, stats["articles"]),
                   (V.Bulletin, stats["bulletins"])):
        part = URIRef(f"{ds}/partition/{str(cls).rsplit('#', 1)[-1].rsplit('/', 1)[-1]}")
        g.add((ds, VOID.classPartition, part))
        g.add((part, VOID["class"], cls))
        g.add((part, VOID.entities, Literal(n)))
    g.add((ds, VOID.triples, Literal(len(g) + 1)))   # +1: this triple
    return g, dict(stats)


def canonical_jsonld(text: str) -> str:
    """Re-serialise JSON-LD with sorted keys and sorted multi-valued arrays, so the file is
    byte-identical across runs (rdflib's order follows set iteration). Order inside @list is
    kept: there it is meaningful."""
    def canon(x, parent=None):
        if isinstance(x, dict):
            return {k: canon(v, k) for k, v in sorted(x.items())}
        if isinstance(x, list):
            items = [canon(i) for i in x]
            if parent == "@list":
                return items
            return sorted(items, key=lambda i: json.dumps(i, sort_keys=True, ensure_ascii=False))
        return x
    return json.dumps(canon(json.loads(text)), indent=2, ensure_ascii=False) + "\n"


def context(base: str) -> dict:
    """Return the JSON-LD @context used for events.jsonld (prefixes and IRI-valued keys)."""
    return {"@context": {
        "@base": base, "dte": base + "vocab#", "sem": str(SEM), "gaf": str(GAF), "prov": str(PROV),
        "skos": str(SKOS), "schema": str(SDO), "dct": str(DCTERMS), "dcat": str(DCAT), "void": str(VOID),
        "xsd": str(XSD), "rdfs": str(RDFS), "owl": str(OWL),
        "inArticle": {"@id": "dte:inArticle", "@type": "@id"},
        "inBulletin": {"@id": "dte:inBulletin", "@type": "@id"},
        "eventType": {"@id": "dte:eventType", "@type": "@id"},
        "substance": {"@id": "dte:substance", "@type": "@id"},
        "denotedBy": {"@id": "gaf:denotedBy", "@type": "@id"},
        "inSplit": {"@id": "dte:inSplit", "@type": "@id"},
        "label": {"@id": "dte:label", "@type": "@id"},
        "identifier": "dct:identifier",
    }}


def with_base(path: Path, base: str) -> str:
    return path.read_text(encoding="utf-8").replace(BASE, base)


def main(args) -> int:
    """Write events.ttl, events.jsonld, context, vocabulary and shapes, then validate them.

    Validation: both serialisations are parsed back and must give the same triples, the
    graph must have no blank nodes, SHACL must conform, and every query in rdf/queries/
    must run. The report goes to validation/rdf-<name>-v0.1[-restricted]/rdf_report.json.
    """
    base = args.base.rstrip("/") + "/"
    g, stats = build_graph(args)

    out = cm.DEFAULT_DIR / "rdf" / f"{args.name}-v0.1{'-restricted' if args.include_text else ''}"
    out.mkdir(parents=True, exist_ok=True)
    g.serialize(out / "events.ttl", format="turtle")
    ctx = context(base)
    (out / "context.jsonld").write_text(json.dumps(ctx, indent=2) + "\n", encoding="utf-8")
    jsonld = g.serialize(format="json-ld", context=ctx["@context"], auto_compact=True)
    (out / "events.jsonld").write_text(canonical_jsonld(jsonld), encoding="utf-8")
    (out / "vocab.ttl").write_text(with_base(RDF_DIR / "vocab.ttl", base), encoding="utf-8")
    (out / "shapes.ttl").write_text(with_base(RDF_DIR / "shapes.ttl", base), encoding="utf-8")

    # ---- validate: parse back both serialisations, SHACL, queries
    report = {"name": args.name, "base": base, "placeholder_namespace": base != BASE,
              "include_text": args.include_text, "triples": len(g), "counts": stats}
    back_ttl = Graph().parse(out / "events.ttl", format="turtle")
    back_jsonld = Graph().parse(out / "events.jsonld", format="json-ld")
    report["roundtrip"] = {"turtle_triples": len(back_ttl), "jsonld_triples": len(back_jsonld)}

    # the graph has no blank nodes, so graph equality is plain set equality of triples
    if any(isinstance(t, BNode) for tr in g for t in tr):
        raise SystemExit("ERROR: blank node in the graph; every node must have an IRI")
    want = set(g)
    report["roundtrip"]["turtle_identical"] = set(back_ttl) == want
    report["roundtrip"]["jsonld_identical"] = set(back_jsonld) == want

    import pyshacl
    shapes = Graph().parse(data=with_base(RDF_DIR / "shapes.ttl", base), format="turtle")
    conforms, _, results_text = pyshacl.validate(back_ttl, shacl_graph=shapes, inference="none")
    report["shacl"] = {"conforms": bool(conforms)}
    if not conforms:
        (out / "shacl_report.txt").write_text(results_text, encoding="utf-8")
        report["shacl"]["report"] = str(out / "shacl_report.txt")

    report["entities"] = {"subjects": len(set(back_ttl.subjects())),
                          "iri_subjects": sum(isinstance(s, URIRef) for s in set(back_ttl.subjects()))}
    counts = Counter(str(p) for p in back_ttl.predicates())
    report["predicates"] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    queries = {}
    for q in sorted((RDF_DIR / "queries").glob("*.rq")):
        res = list(back_ttl.query(with_base(q, base)))
        queries[q.stem] = {"rows": len(res)}
        if args.show_queries:
            print(f"\n== {q.stem} ({len(res)} rows)")
            for row in res[:args.show_queries]:
                print("  " + " | ".join("" if v is None else str(v) for v in row))
    report["queries"] = queries

    for f in ("events.ttl", "events.jsonld", "context.jsonld", "vocab.ttl", "shapes.ttl"):
        report.setdefault("files_sha256", {})[f] = pkgmod.sha256(out / f)
    rep_dir = args.bundle_dir / f"rdf-{args.name}-v0.1{'-restricted' if args.include_text else ''}"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "rdf_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")

    print(f"Wrote {out}")
    print(f"  triples {len(g)}; {stats}")
    print(f"  round trip {report['roundtrip']}")
    print(f"  SHACL conforms: {conforms}")
    print(f"  queries: {queries}")
    print(f"  report: {rep_dir / 'rdf_report.json'}")
    ok = conforms and report["roundtrip"]["turtle_identical"] and report["roundtrip"]["jsonld_identical"]
    return 0 if ok else 1


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="working-a")
    p.add_argument("--base", default=BASE, help="namespace for the data (default: the w3id namespace)")
    p.add_argument("--include-text", action="store_true", help="restricted package: trigger, headline, URL")
    p.add_argument("--max-arg-chars", type=int, default=80,
                   help="public package: leave out argument values longer than this (default 80)")
    p.add_argument("--review-status", default="not independently reviewed (pre-annotation v0.1)")
    p.add_argument("--show-queries", type=int, default=0, metavar="N", help="print the first N rows of each query")
    p.add_argument("--config", type=Path, default=cm.DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, default=cm.DEFAULT_DIR / "coreference")
    p.add_argument("--articles", type=Path, default=cm.DEFAULT_DIR / "articles.jsonl")
    p.add_argument("--bundle-dir", type=Path, default=cm._ROOT / "validation")
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(main(parse_args()))
