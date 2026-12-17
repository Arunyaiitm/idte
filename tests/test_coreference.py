"""Tests for scripts/cluster_event_mentions.py (issue #4).

Run:  python tests/test_coreference.py
"""
import csv
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("cluster_event_mentions", ROOT / "scripts" / "cluster_event_mentions.py")
coref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(coref)
CFG = coref.load_config()


def mention(mid, date, event_type="drug_seizure", url=None, evidence="", **arguments):
    return {"mention_id": mid, "article_id": mid.rsplit("_m", 1)[0], "bulletin_date": date,
            "source_url": url or f"example.com/{mid}", "event_type": event_type,
            "arguments": arguments, "evidence_text": evidence}


def prep(*ms):
    return [coref.prepare(m, CFG) for m in ms]


def pair_ids(ms):
    pairs, _ = coref.candidate_pairs(prep(*ms), CFG)
    return {p["pair_id"]: p for p in pairs}


def check(name, ok, failures, detail=""):
    if ok:
        print(f"ok   {name}")
    else:
        failures.append(f"{name} {detail}".strip())


def main() -> int:
    failures = []

    # Substances in Hindi, English and street names map to one key.
    keys = {s: coref.substance_keys(s, CFG) for s in
            ["गांजा", "Dry Ganja", "हेरोइन", "chitta", "स्मैक", "brown sugar", "methamphetamine", "Amphetamine",
             "अवैध देशी शराब", "MD drugs", "डोडा पोस्त"]}
    want = {"गांजा": {"ganja"}, "Dry Ganja": {"ganja"}, "हेरोइन": {"heroin"}, "chitta": {"heroin"},
            "स्मैक": {"heroin"}, "brown sugar": {"heroin"}, "methamphetamine": {"methamphetamine"},
            "Amphetamine": {"amphetamine"}, "अवैध देशी शराब": {"liquor"}, "MD drugs": {"mephedrone"},
            "डोडा पोस्त": {"poppy_husk"}}
    check("substance_keys", all(keys[k] == want[k] for k in want), failures,
          str({k: set(v) for k, v in keys.items() if v != want[k]}))

    # The same seizure in Hindi and English, a day apart -> candidate, suggested SAME_EVENT.
    hi = mention("2026-07-12_p019_m00", "2026-07-12", evidence="पुलिस ने 22 किलो गांजा बरामद किया MARKER-7Q",
                 substance="गांजा", quantity="22", unit="किलो",
                 location="कोयंबटूर", agency="पुलिस")
    en = mention("2026-07-13_p031_m00", "2026-07-13", substance="ganja", quantity="22", unit="kg",
                 location="Coimbatore", agency="Coimbatore police")
    p = pair_ids([hi, en]).get("2026-07-12_p019_m00__2026-07-13_p031_m00")
    check("cross_language_duplicate", p and p["features"]["substance"] == "match"
          and p["features"]["quantity"] == "match", failures, str(p and p["features"]))

    # 22 kg vs 2.2 kg is a conflict and is not paired.
    other = mention("2026-07-13_p040_m00", "2026-07-13", substance="ganja", quantity="2.2", unit="kg",
                    location="Coimbatore")
    check("quantity_conflict_blocked", not pair_ids([hi, other]), failures)

    # Across articles the substance alone is not enough: ganja in two cities.
    g1 = mention("2026-07-12_p030_m00", "2026-07-12", substance="ganja", quantity="5", unit="packets",
                 location="Cuttack")
    g2 = mention("2026-07-13_p041_m00", "2026-07-13", substance="गांजा", quantity="3", unit="kg", location="Indore")
    check("one_signal_not_enough", not pair_ids([g1, g2]), failures)

    # Units are converted: 1.5 kg ~ 1500 ग्राम.
    a = mention("2026-08-01_p001_m00", "2026-08-01", substance="चरस", quantity="1500", unit="ग्राम")
    b = mention("2026-08-02_p002_m00", "2026-08-02", substance="charas", quantity="1.5", unit="kg")
    check("unit_conversion", coref.compare_quantity(*prep(a, b)) == "match", failures)

    # More than max_days_apart days apart -> not compared.
    late = dict(en, mention_id="2026-07-20_p031_m00", article_id="2026-07-20_p031", bulletin_date="2026-07-20")
    check("date_window", not pair_ids([hi, late]), failures)

    # A seizure and an arrest are different families -> not compared.
    arrest = dict(en, mention_id="2026-07-13_p031_m01", event_type="arrest")
    check("family_blocking", not pair_ids([hi, arrest]), failures)

    # Roundup article: two raids with near amounts at different places stay apart;
    # the same seizure listed twice in one article is a candidate.
    r1 = mention("2026-07-16_p044_m02", "2026-07-16", substance="हेरोइन", quantity="4.10", unit="ग्राम",
                 location="मंडी")
    r2 = mention("2026-07-16_p044_m05", "2026-07-16", substance="हेरोइन", quantity="4", unit="ग्राम",
                 location="संगत कलां")
    d1 = mention("2026-07-14_p087_m00", "2026-07-14", substance="ब्राउन शुगर", quantity="326", unit="ग्राम")
    d2 = mention("2026-07-14_p087_m02", "2026-07-14", substance="ब्राउन शुगर", quantity="326", unit="ग्राम",
                 location="आरोपितों के पास")
    got = pair_ids([r1, r2, d1, d2])
    check("same_article_rules", list(got) == ["2026-07-14_p087_m00__2026-07-14_p087_m02"], failures, str(list(got)))

    # Aggregate mentions (several substances) are never paired.
    agg = mention("2026-07-12_p020_m00", "2026-07-12", substance=["गांजा", "शराब"], quantity=[22, 5],
                  unit=["किलो", "लीटर"])
    check("aggregate_not_paired", coref.is_aggregate(agg) and not pair_ids([hi, agg]), failures)

    # A substance conflict always suggests DIFFERENT_EVENT, whatever the score.
    f = {"substance": "conflict", "quantity": "match"}
    check("conflict_suggests_different", coref.suggest(f, 0.99, CFG) == "DIFFERENT_EVENT", failures)

    # Clusters are transitive and warn when members conflict.
    x = mention("2026-07-01_p001_m00", "2026-07-01", substance="ganja", quantity="10", unit="kg")
    y = mention("2026-07-01_p002_m00", "2026-07-01", substance="ganja")
    z = mention("2026-07-02_p003_m00", "2026-07-02", substance="ganja", quantity="20", unit="kg")
    links = [{"pair_id": "x", "mention_a": x["mention_id"], "mention_b": y["mention_id"], "label_source": "manual"},
             {"pair_id": "y", "mention_a": y["mention_id"], "mention_b": z["mention_id"], "label_source": "manual"}]
    clusters = coref.build_clusters(prep(x, y, z), links)
    check("transitive_cluster_warns", len(clusters) == 1 and clusters[0]["size"] == 3
          and any("quantity_conflict" in w for w in clusters[0]["warnings"]), failures, str(clusters))

    # End to end: pairs -> manual label -> clusters; labels survive a rerun.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run = tmp / "runs" / "toy"
        run.mkdir(parents=True)
        with (run / "accepted_mentions.jsonl").open("w", encoding="utf-8") as fh:
            for m in (hi, en, other, d1, d2):
                fh.write(json.dumps(m, ensure_ascii=False) + "\n")
        base = ["--out-dir", str(tmp / "out")]
        coref.main(base + ["pairs", str(run), "--name", "t"])
        review = tmp / "out" / "t" / "coreference_review.csv"
        rows = list(csv.DictReader(review.open(encoding="utf-8-sig")))
        for r in rows:
            r["label"] = "SAME_EVENT"
        with review.open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        coref.main(base + ["pairs", str(run), "--name", "t"])   # rerun keeps the labels
        coref.main(base + ["clusters", "--name", "t"])
        inputs = json.loads((tmp / "out" / "t" / "inputs.json").read_text(encoding="utf-8"))
        clusters = [json.loads(l) for l in (tmp / "out" / "t" / "event_clusters.jsonl").open(encoding="utf-8")]
        sizes = sorted(c["size"] for c in clusters)
        provenance_ok = all(m["article_id"] and m["run"] == "toy" for c in clusters for m in c["mentions"])
        check("end_to_end", inputs["labels_kept"] == len(rows) == 2 and sizes == [1, 2, 2] and provenance_ok,
              failures, f"labels_kept={inputs['labels_kept']} rows={len(rows)} sizes={sizes}")

        # The bundle for the repository carries no evidence text (it is in the local clusters).
        local_has_text = "MARKER-7Q" in (tmp / "out" / "t" / "event_clusters.jsonl").read_text(encoding="utf-8")
        coref.main(["--out-dir", str(tmp / "out"), "--bundle-dir", str(tmp / "val"), "bundle", "--name", "t"])
        bundle = tmp / "val" / "coreference-t"
        texts = {f.name: f.read_text(encoding="utf-8") for f in bundle.iterdir()}
        check("bundle_without_text", {"pairs.csv", "clusters.jsonl", "SHA256SUMS", "inputs.json"} <= set(texts)
              and local_has_text and not any("MARKER-7Q" in t or "evidence_text" in t for t in texts.values()),
              failures, str(sorted(texts)))

    # Cluster invariants on a larger toy set: every mention in exactly one cluster,
    # transitive links, and the same output whatever the input order.
    toy = [hi, en, other, d1, d2, x, y, z, r1, r2, g1, g2, agg]
    toy_links = [{"pair_id": "l1", "mention_a": hi["mention_id"], "mention_b": en["mention_id"], "label_source": "manual"},
                 {"pair_id": "l2", "mention_a": en["mention_id"], "mention_b": d1["mention_id"], "label_source": "manual"},
                 {"pair_id": "l3", "mention_a": x["mention_id"], "mention_b": y["mention_id"], "label_source": "manual"}]
    cl = coref.build_clusters(prep(*toy), toy_links)
    members = [mid for c in cl for mid in c["mention_ids"]]
    check("complete_coverage", sorted(members) == sorted(m["mention_id"] for m in toy), failures,
          f"{len(members)} members for {len(toy)} mentions")
    check("no_duplicate_membership", len(members) == len(set(members)), failures)
    joined = next(c for c in cl if hi["mention_id"] in c["mention_ids"])
    check("transitivity", d1["mention_id"] in joined["mention_ids"] and joined["size"] == 3, failures, str(joined["mention_ids"]))
    shuffled = coref.build_clusters(prep(*reversed(toy)), list(reversed(toy_links)))
    check("stable_cluster_ids", [(c["cluster_id"], c["mention_ids"]) for c in cl]
          == [(c["cluster_id"], c["mention_ids"]) for c in shuffled], failures)

    # End to end twice on the same input gives byte-identical files; the stratified
    # sample has every stratum, and labels by Claude are kept apart from human ones.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run = tmp / "runs" / "toy"
        run.mkdir(parents=True)
        many = [hi, en, other, d1, d2, r1, r2, g1, g2,
                mention("2026-07-13_p050_m00", "2026-07-13", substance="ganja", quantity="9", unit="kg",
                        location="Coimbatore")]
        with (run / "accepted_mentions.jsonl").open("w", encoding="utf-8") as fh:
            for m in many:
                fh.write(json.dumps(m, ensure_ascii=False) + "\n")
        outputs = []
        for k in ("one", "two"):
            base = ["--out-dir", str(tmp / k)]
            coref.main(base + ["pairs", str(run), "--name", "t"])
            coref.main(base + ["sample", "--name", "t", "--per-stratum", "2"])
            coref.main(base + ["clusters", "--name", "t", "--provisional"])
            outputs.append({n: (tmp / k / "t" / n).read_bytes() for n in
                            ("coreference_pairs.jsonl", "event_clusters.jsonl", "review_sample.csv")})
        check("stable_output", outputs[0] == outputs[1], failures,
              str([n for n in outputs[0] if outputs[0][n] != outputs[1][n]]))

        out = tmp / "one" / "t"
        sample = list(csv.DictReader((out / "review_sample.csv").open(encoding="utf-8-sig")))
        strata = {r["stratum"] for r in sample}
        check("sample_strata", {"likely_match", "blocked"} <= strata and len(sample) == len({r["pair_id"] for r in sample}),
              failures, str(sorted(strata)))

        # Label the blocked pair SAME_EVENT as Claude: it links, counts as missed by
        # blocking, and --human-only drops it.
        blocked = next(r for r in sample if r["stratum"] == "blocked")
        for r in sample:
            r["label"], r["labelled_by"] = ("SAME_EVENT", "claude") if r is blocked else ("", "")
        with (out / "review_sample.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sample[0].keys())
            w.writeheader()
            w.writerows(sample)
        coref.main(["--out-dir", str(tmp / "one"), "clusters", "--name", "t"])
        rep = json.loads((out / "coreference_report.json").read_text(encoding="utf-8"))
        cls = [json.loads(l) for l in (out / "event_clusters.jsonl").open(encoding="utf-8")]
        a, b = blocked["pair_id"].split("__")
        linked = any(a in c["mention_ids"] and b in c["mention_ids"] for c in cls)
        coref.main(["--out-dir", str(tmp / "one"), "clusters", "--name", "t", "--human-only"])
        rep_h = json.loads((out / "coreference_report.json").read_text(encoding="utf-8"))
        check("blocked_label_links_and_human_only",
              linked and rep["missed_by_blocking"] == 1 and rep["labelled_by_claude"] == 1
              and rep_h["labelled_by_claude"] == 0 and rep_h["same_event_links"] == 0,
              failures, f"linked={linked} rep={rep} human={rep_h}")

        # A person's label in the sample replaces Claude's label in the full sheet,
        # and the report counts how often they agree.
        review = list(csv.DictReader((out / "coreference_review.csv").open(encoding="utf-8-sig")))
        cand = sample[0]["pair_id"]
        for r in review:
            r["label"], r["labelled_by"] = ("SAME_EVENT", "claude") if r["pair_id"] == cand else ("", "")
        with (out / "coreference_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=review[0].keys())
            w.writeheader()
            w.writerows(review)
        for r in sample:
            r["label"], r["labelled_by"] = ("DIFFERENT_EVENT", "arunya") if r["pair_id"] == cand else ("", "")
        with (out / "review_sample.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=sample[0].keys())
            w.writeheader()
            w.writerows(sample)
        coref.main(["--out-dir", str(tmp / "one"), "clusters", "--name", "t"])
        rep = json.loads((out / "coreference_report.json").read_text(encoding="utf-8"))
        pr = {p["pair_id"]: p for p in (json.loads(l) for l in (out / "coreference_pairs.jsonl").open(encoding="utf-8"))}
        check("human_label_overrides_claude",
              pr[cand]["label"] == "DIFFERENT_EVENT" and pr[cand]["label_source"] == "manual"
              and rep["human_checked_claude_labels"] == 1 and rep["human_agrees_with_claude"] == 0,
              failures, f"{pr[cand]['label']} {pr[cand]['label_source']} {rep}")

        # The final review lists every SAME_EVENT / UNCERTAIN pair; a person's label
        # there replaces the earlier ones, and a Claude label there is refused.
        other = next(r for r in review if r["pair_id"] != cand)
        other["label"], other["labelled_by"] = "UNCERTAIN", "claude"
        with (out / "coreference_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=review[0].keys())
            w.writeheader()
            w.writerows(review)
        coref.main(["--out-dir", str(tmp / "one"), "review", "--name", "t"])
        final = list(csv.DictReader((out / "final_review.csv").open(encoding="utf-8-sig")))
        want = {pid for pid, lab in coref.all_labels(out).items() if lab["label"] in ("SAME_EVENT", "UNCERTAIN")}
        check("final_review_lists_links",
              {r["pair_id"] for r in final} == want and all(r["label"] == "" and r["label_before_review"] for r in final),
              failures, f"{sorted(r['pair_id'] for r in final)} vs {sorted(want)}")
        for r in final:
            r["label"], r["labelled_by"], r["note"] = "SAME_EVENT", "arunya", "checked"
        with (out / "final_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=final[0].keys())
            w.writeheader()
            w.writerows(final)
        coref.main(["--out-dir", str(tmp / "one"), "clusters", "--name", "t"])
        pr = {p["pair_id"]: p for p in (json.loads(l) for l in (out / "coreference_pairs.jsonl").open(encoding="utf-8"))}
        final[0]["labelled_by"] = "claude"
        with (out / "final_review.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=final[0].keys())
            w.writeheader()
            w.writerows(final)
        try:
            coref.all_labels(out)
            refused = False
        except SystemExit:
            refused = True
        check("final_review_overrides_and_is_human_only",
              all(pr[r["pair_id"]]["label"] == "SAME_EVENT" and pr[r["pair_id"]]["label_source"] == "manual"
                  for r in final) and refused, failures, f"refused={refused}")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        return 1
    print("\n23 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
