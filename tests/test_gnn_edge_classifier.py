"""Tests for scripts/run_gnn_edge_classifier.py (Issue #10).

Run (in the dev container, from /app):
    python -m unittest tests.test_gnn_edge_classifier
    python tests/test_gnn_edge_classifier.py

Toy cases need only the repository. The real-data cases need the local release
outputs under data/ and are skipped when they are absent.
"""
import csv
import importlib.util
import inspect
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_gnn_edge_classifier", ROOT / "scripts" / "run_gnn_edge_classifier.py")
gnn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gnn)
rb, cm = gnn.rb, gnn.cm

GCFG = yaml.safe_load((ROOT / "config" / "gnn_edge_classifier.yaml").read_text(encoding="utf-8"))
CCFG = cm.load_config(cm.DEFAULT_CONFIG)
HAVE_DATA = (cm.DEFAULT_DIR / "coreference" / "working-a" / "coreference_pairs.jsonl").is_file()


def mention(mid, art, etype="drug_seizure", day="2026-07-01", substance="ganja", quantity="2", unit="kg",
            location="Ludhiana", agency="Sadar police", **extra):
    m = {"mention_id": mid, "article_id": art, "event_type": etype, "bulletin_date": day,
         "arguments": {"substance": substance, "quantity": quantity, "unit": unit, "location": location,
                       "agency": agency}}
    m.update(extra)
    return m


def toy_views():
    return [gnn.node_view(mention("m1", "A"), "en"),
            gnn.node_view(mention("m2", "A", etype="arrest", substance=None, quantity=None, unit=None), "en"),
            gnn.node_view(mention("m3", "B", day="2026-07-02", substance="गांजा", quantity="2", unit="किलो"), "hi"),
            gnn.node_view(mention("m4", "C", substance="heroin", quantity="5", unit="g"), "en"),
            gnn.node_view(mention("m5", "D", day="2026-07-09"), "en")]


def toy_training_setup():
    """12 nodes, three splits, a few edges and candidate pairs; for training-loop tests."""
    import torch
    rs = np.random.RandomState(0)
    X = rs.rand(12, 82).astype(np.float32)
    A = gnn.neighbour_index(12, [(0, 1), (1, 2), (4, 5), (8, 9)])
    pairs, labels = {}, {"train": {}, "dev": {}}
    spec_ = {"train": [(0, 2, 1), (0, 3, 0), (1, 3, 0), (2, 3, 1), (1, 2, 1), (0, 1, 0)],
             "dev": [(4, 6, 1), (4, 7, 0), (5, 6, 0), (6, 7, 1)], "test": [(8, 10, 1), (9, 11, 0)]}
    for s, rows in spec_.items():
        ids = [f"{s}{a}__{s}{b}" for a, b, _ in rows]
        pairs[s] = {"ids": ids, "ia": torch.tensor([a for a, _, _ in rows]), "ib": torch.tensor([b for _, b, _ in rows]),
                    "z": torch.tensor(rs.rand(len(rows), 13).astype(np.float32))}
        if s != "test":
            labels[s] = {pid: y for pid, (_, _, y) in zip(ids, rows)}
    dev_items = [(pid, "SAME_EVENT" if y else "DIFFERENT_EVENT") for pid, y in labels["dev"].items()]
    tcfg = {**GCFG["training"], "max_epochs": 15, "patience": 5}
    return X, A, pairs, labels, dev_items, tcfg


class Features(unittest.TestCase):
    def test_dimensions_and_determinism(self):
        X1 = gnn.node_features(toy_views(), GCFG, CCFG)
        X2 = gnn.node_features(toy_views(), GCFG, CCFG)
        self.assertEqual(X1.shape, (5, 82))
        self.assertEqual(len(gnn.feature_names(GCFG, CCFG)), 82)
        self.assertTrue(np.array_equal(X1, X2))
        names = gnn.feature_names(GCFG, CCFG)
        self.assertEqual(X1[2, names.index("subst:ganja")], 1)          # Hindi substance -> same key
        self.assertEqual(X1[1, names.index("qty:missing")], 1)
        self.assertEqual(X1[2, names.index("lang:hi")], 1)

    def test_text_labels_and_ids_never_reach_features(self):
        extra = {"evidence_text": "पुलिस ने 2 किलो गांजा बरामद किया", "event_trigger": "seized", "label": "SAME_EVENT",
                 "cluster_id": "c7", "event_id": "e7"}
        plain, noisy = mention("m1", "A"), mention("m1", "A", **extra)
        self.assertEqual(gnn.node_view(plain, "en"), gnn.node_view(noisy, "en"))
        self.assertEqual(set(gnn.node_view(noisy, "en")), set(gnn.VIEW_FIELDS))
        params = set(inspect.signature(gnn.node_features).parameters) | set(inspect.signature(gnn.build_graph).parameters)
        self.assertFalse(params & {"gold", "labels", "label", "clusters"})


class Graph(unittest.TestCase):
    def test_rules_on_toy_mentions(self):
        split = {f"m{i}": "train" for i in range(1, 6)}
        edges, stats = gnn.build_graph(toy_views(), split, set(), GCFG, CCFG)
        self.assertEqual(edges, [("m1", "m2", "R1_same_article"), ("m1", "m3", "R2_same_place")])
        # m4: heroin vs ganja (conflict); m5: 8 days later; m2-m3: arrest vs seizure family
        self.assertEqual(stats["by_split"]["train"]["isolated_nodes"], 2)
        self.assertEqual(gnn.build_graph(toy_views(), split, set(), GCFG, CCFG)[0], edges)   # deterministic

    def test_cross_split_and_target_edges_removed(self):
        split = {f"m{i}": "train" for i in range(1, 6)}
        split["m3"] = "dev"
        edges, stats = gnn.build_graph(toy_views(), split, {"m1__m2"}, GCFG, CCFG)
        self.assertEqual(edges, [])
        self.assertEqual(stats["dropped_cross_split"], {"R2_same_place": 1})
        self.assertEqual(stats["dropped_target_pair"], {"R1_same_article": 1})

    def test_leakage_check_stops_on_violation(self):
        split = {"a": "train", "b": "train", "c": "dev"}
        cand = {"a__b": {"mention_a": "a"}}
        ok = gnn.leakage_checks(["a", "b", "c"], [], split, {"a__b"}, {"a__b": {}}, cand, {"train": [("a__b", "SAME_EVENT")]})
        self.assertTrue(all(v.startswith("pass") for v in ok.values()))
        bad_cases = [
            dict(edges=[("a", "c", "R2_same_place")]),                       # crosses splits
            dict(edges=[("a", "b", "R1_same_article")]),                      # is a target pair
            dict(items={"train": [("a__b", "UNCERTAIN")]}),                   # UNCERTAIN supervised
            dict(items={"dev": [("a__b", "SAME_EVENT")]}),                    # train pair used as dev
            dict(target=set()),                                               # labelled pair not masked
        ]
        for case in bad_cases:
            with self.subTest(case=case), self.assertRaises(gnn.LeakageError):
                gnn.leakage_checks(["a", "b", "c"], case.get("edges", []), split, case.get("target", {"a__b"}),
                                   {"a__b": {}}, cand, case.get("items", {"train": [("a__b", "SAME_EVENT")]}))


class Training(unittest.TestCase):
    def test_same_seed_same_output(self):
        X, A, pairs, labels, dev_items, tcfg = toy_training_setup()
        r1 = gnn.train_seed(13, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard())
        r2 = gnn.train_seed(13, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard())
        r3 = gnn.train_seed(42, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard())
        self.assertEqual(r1["scores"], r2["scores"])
        self.assertEqual((r1["best_epoch"], r1["threshold"]), (r2["best_epoch"], r2["threshold"]))
        self.assertNotEqual(r1["scores"], r3["scores"])

    def test_threshold_from_dev_and_no_test_labels(self):
        X, A, pairs, labels, dev_items, tcfg = toy_training_setup()
        self.assertNotIn("test", labels)
        r = gnn.train_seed(13, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard())
        self.assertEqual(r["threshold"], gnn.dev_threshold(dev_items, r["scores"]["dev"]))
        self.assertEqual(r["train_pairs"], len(labels["train"]))
        # test features can change without changing anything chosen on train/dev
        pairs["test"]["z"] = pairs["test"]["z"] * 0 + 9
        r2 = gnn.train_seed(13, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard())
        self.assertEqual((r["best_epoch"], r["threshold"], r["scores"]["dev"]),
                         (r2["best_epoch"], r2["threshold"], r2["scores"]["dev"]))

    def test_test_scored_once_after_freezing(self):
        g = gnn.TestGuard()
        with self.assertRaises(gnn.LeakageError):
            g.use()
        g.freeze()
        g.use()
        with self.assertRaises(gnn.LeakageError):
            g.use()

    def test_dev_threshold_toy(self):
        items = [("p1", "SAME_EVENT"), ("p2", "SAME_EVENT"), ("p3", "DIFFERENT_EVENT"), ("blocked", "SAME_EVENT")]
        self.assertEqual(gnn.dev_threshold(items, {"p1": 0.9, "p2": 0.8, "p3": 0.7}), 0.8)

    def test_decoder_and_clustering_toy(self):
        import torch
        model = gnn.make_model(82, 13, GCFG["model"])
        self.assertEqual(model.decoder[0].in_features, 4 * 64 + 13)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 36161)
        A = gnn.neighbour_index(3, [(0, 1)])
        out = model(torch.zeros(3, 82), A, torch.tensor([0, 1]), torch.tensor([2, 2]), torch.zeros(2, 13))
        self.assertEqual(tuple(out.shape), (2,))
        # predicted SAME_EVENT links -> events by transitive closure
        clusters = rb.closure(["a", "b", "c", "d"], [("a", "b"), ("b", "c")])
        self.assertEqual(sorted(map(sorted, clusters)), [["a", "b", "c"], ["d"]])
        # aggregation: node 2 has no edges -> zero neighbour message
        src, dst, inv = A
        self.assertEqual(inv[2, 0].item(), 1.0)
        self.assertEqual(sorted(dst.tolist()), [0, 1])


@unittest.skipUnless(HAVE_DATA, "local release outputs under data/ not present")
class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = gnn.parse_args([])
        cls.d = gnn.load_inputs(cls.args, GCFG)

    def test_split_coverage_and_counts(self):
        d = self.d
        self.assertEqual(len(d["ids"]), 2868)
        self.assertEqual(set(d["split_of"]), set(d["ids"]))
        self.assertEqual(d["X"].shape, (2868, 82))
        self.assertFalse(any(d["split_of"][a] != d["split_of"][b] for a, b, _ in d["edges"]))
        self.assertFalse(any(f"{a}__{b}" in d["target_ids"] for a, b, _ in d["edges"]))

    def test_supervision_train_only_and_no_uncertain(self):
        d = self.d
        for s in gnn.SPLITS:
            for pid, g in d["sup"][s]:
                self.assertNotEqual(g, "UNCERTAIN")
                self.assertEqual(d["split_of"][d["cand"][pid]["mention_a"]], s)
        self.assertEqual(len(d["sup"]["train"]), 404)

    def test_independent_label_file_and_label_independent_graph(self):
        """A label file in the independent format loads, and shuffling its labels
        leaves the graph and the node features unchanged."""
        gold = {pid: g["label"] for pid, g in self.d["gold"].items()}
        shuffled = list(gold.values())
        random.Random(7).shuffle(shuffled)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "final_independent_labels.csv"
            with path.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["pair_id", "label"])
                w.writerows(zip(gold, shuffled))
            args = gnn.parse_args(["--labels", str(path)])
            d2 = gnn.load_inputs(args, GCFG)
        self.assertEqual(d2["graph_hash"], self.d["graph_hash"])
        self.assertEqual({g["source"] for g in d2["gold"].values()}, {"independent"})
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv"
            bad.write_text("pair_id,label\nx__y,MAYBE\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                gnn.load_inputs(gnn.parse_args(["--labels", str(bad)]), GCFG)


if __name__ == "__main__":
    unittest.main(verbosity=2)
