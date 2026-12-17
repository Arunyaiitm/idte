"""Issue #8 Phase 1: validate the ECB+ split used by lemma_ce_coref.

Checks that train/dev/test do not overlap (topics, documents, mention ids,
gold clusters), compares the topics with the standard Cybulska & Vossen (2015)
split, cross-checks documents and sentences against the raw ECB+ release, and
writes counts. Output is text-free (ids and counts only).

Run inside the coref-bench container:
    python benchmarks/event_coreference/phase1/validate_split.py
"""
import csv
import hashlib
import io
import json
import pickle
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
METHOD = ROOT / "data/benchmarks/src/lemma_ce_coref"
ECB = ROOT / "data/benchmarks/src/ecbPlus/ECB+_LREC2014"
OUT = Path(__file__).resolve().parent / "results"

# Cybulska & Vossen (2015) split, used by the paper (Sec. 4) and most ECB+ work.
OFFICIAL = {
    "dev": {2, 5, 12, 18, 21, 23, 34, 35},
    "test": set(range(36, 46)),
}
OFFICIAL["train"] = set(range(1, 36)) - OFFICIAL["dev"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    """Check the ECB+ split: topic, document and mention overlap, counts and raw-release coverage."""
    OUT.mkdir(parents=True, exist_ok=True)
    mm = pickle.load(open(METHOD / "datasets/ecb/mention_map.pkl", "rb"))

    by = defaultdict(lambda: defaultdict(set))
    counts = defaultdict(lambda: defaultdict(int))
    for mid, m in mm.items():
        s, t = m["split"], m["men_type"]
        by[s]["topics"].add(int(m["topic"]))
        by[s]["docs"].add(m["doc_id"])
        by[s]["sentences"].add((m["doc_id"], m["sentence_id"]))
        by[s]["mention_ids"].add(mid)
        by[s][f"{t}_clusters"].add(m["gold_cluster"])
        counts[s][f"{t}_mentions"] += 1
    evt_cluster_size = defaultdict(lambda: defaultdict(int))
    for m in mm.values():
        if m["men_type"] == "evt":
            evt_cluster_size[m["split"]][m["gold_cluster"]] += 1

    splits = ["train", "dev", "test"]
    table = {}
    for s in splits:
        sizes = evt_cluster_size[s].values()
        table[s] = {
            "topics": len(by[s]["topics"]),
            "documents": len(by[s]["docs"]),
            "documents_ecb": sum(1 for d in by[s]["docs"] if "ecbplus" not in d),
            "documents_ecbplus": sum(1 for d in by[s]["docs"] if "ecbplus" in d),
            "sentences_with_mentions": len(by[s]["sentences"]),
            "event_mentions": counts[s]["evt_mentions"],
            "entity_mentions": counts[s]["ent_mentions"],
            "event_clusters": len(by[s]["evt_clusters"]),
            "event_singletons": sum(1 for n in sizes if n == 1),
            "topic_ids": sorted(by[s]["topics"]),
        }

    overlap = {}
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        overlap[f"{a}-{b}"] = {
            k: len(by[a][k] & by[b][k])
            for k in ["topics", "docs", "mention_ids", "evt_clusters", "ent_clusters"]
        }

    # Raw ECB+ cross-check: documents and validated sentences.
    with zipfile.ZipFile(ECB / "ECB+.zip") as z:
        raw_docs = {Path(n).name for n in z.namelist() if n.endswith(".xml") and "__MACOSX" not in n}
    validated = set()
    with open(ECB / "ECBplus_coreference_sentences.csv", newline="") as f:
        for row in csv.DictReader(f):
            validated.add((f"{row['Topic']}_{row['File']}.xml", row["Sentence Number"]))
    all_docs = set().union(*(by[s]["docs"] for s in splits))
    evt = [m for m in mm.values() if m["men_type"] == "evt"]
    evt_in_validated = sum(1 for m in evt if (m["doc_id"], m["sentence_id"]) in validated)

    raw_topics = {int(d.split("_")[0]) for d in raw_docs}
    # Gold cluster ids that also occur in another split are the same *string* reused in
    # unrelated topics (ECB+ uses small integers for unlinked/within-doc instances), not
    # shared events. What matters for scoring is whether a gold cluster spans topics
    # inside one split, because that would merge unrelated events in the gold key.
    cross_topic = {}
    for s in splits:
        topics_of = defaultdict(set)
        for m in evt:
            if m["split"] == s:
                topics_of[m["gold_cluster"]].add(m["topic"])
        cross_topic[s] = {str(c): sorted(t) for c, t in topics_of.items() if len(t) > 1}

    official_diff = {
        s: {
            "missing_vs_official": sorted(OFFICIAL[s] - by[s]["topics"]),
            "missing_topics_absent_from_release": sorted((OFFICIAL[s] - by[s]["topics"]) - raw_topics),
            "extra_vs_official": sorted(by[s]["topics"] - OFFICIAL[s]),
        }
        for s in splits
    }

    result = {
        "dataset": "ECB+",
        "dataset_source": "https://github.com/cltl/ecbPlus",
        "split_source": "lemma_ce_coref datasets/ecb/mention_map.pkl (field 'split')",
        "counts": table,
        "overlap_between_splits": overlap,
        "no_overlap_topics_docs_mentions": all(
            o[k] == 0 for o in overlap.values() for k in ("topics", "docs", "mention_ids")),
        "note_cluster_id_overlap": "evt/ent cluster-id overlaps are reused id strings in different "
                                   "topics, not shared events; see gold_event_clusters_spanning_topics",
        "gold_event_clusters_spanning_topics": cross_topic,
        "topics_vs_cybulska_vossen_2015": official_diff,
        "raw_ecbplus_check": {
            "raw_documents_in_release": len(raw_docs),
            "documents_used_by_method": len(all_docs),
            "used_documents_missing_from_release": len(all_docs - raw_docs),
            "release_documents_not_used": sorted(raw_docs - all_docs),
            "event_mentions_total": len(evt),
            "event_mentions_in_validated_sentences": evt_in_validated,
            "validated_sentences_in_release_csv": len(validated),
        },
        "sha256": {
            "ECB+.zip": sha256(ECB / "ECB+.zip"),
            "ECBplus_coreference_sentences.csv": sha256(ECB / "ECBplus_coreference_sentences.csv"),
            "lemma_ce_coref/datasets/ecb/mention_map.pkl": sha256(METHOD / "datasets/ecb/mention_map.pkl"),
        },
    }
    (OUT / "split_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
