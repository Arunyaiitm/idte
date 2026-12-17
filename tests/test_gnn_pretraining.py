"""Tests for scripts/run_gnn_pretraining.py (Issue #10 follow-up: GNN with pre-training).

Run (in the dev container, from /app):
    python -m unittest tests.test_gnn_pretraining
    python tests/test_gnn_pretraining.py

Toy cases need only the repository; the public-data case needs the Issue #8 files under
data/benchmarks/ and is skipped when they are absent.
"""
import importlib.util
import io
import os
import pickle
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_gnn_pretraining", ROOT / "scripts" / "run_gnn_pretraining.py")
pt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pt)
gnn, cm = pt.gnn, pt.cm

GCFG = yaml.safe_load((ROOT / "config" / "gnn_edge_classifier.yaml").read_text(encoding="utf-8"))
PCFG = yaml.safe_load((ROOT / "config" / "gnn_pretraining.yaml").read_text(encoding="utf-8"))
CCFG = cm.load_config(cm.DEFAULT_CONFIG)
HAVE_GVC = (ROOT / PCFG["sources"]["gvc"]["path"] / "mention_map.pkl").is_file()


def pm(mid, doc, split="train", topic="t1", sentence="Police seized 2 kg ganja near the station", location=None,
       agency=None, cluster="c1"):
    return {"mention_id": mid, "doc_id": doc, "topic": topic, "split": split, "sentence": sentence,
            "gold_cluster": cluster, "location": location, "agency": agency}


class SafeLoading(unittest.TestCase):
    def test_refuses_code_in_pickles(self):
        evil = pickle.dumps(os.getcwd)            # any callable reference must be refused
        with self.assertRaises(pickle.UnpicklingError):
            pt.SafeUnpickler(io.BytesIO(evil)).load()

    def test_accepts_plain_data_and_arrays(self):
        data = {"a": [1, 2.5, "x"], "v": np.arange(3, dtype=np.float32)}
        out = pt.SafeUnpickler(io.BytesIO(pickle.dumps(data))).load()
        self.assertEqual(out["a"], [1, 2.5, "x"])
        self.assertTrue(np.array_equal(out["v"], data["v"]))


class Mapping(unittest.TestCase):
    def test_node_features_same_schema_no_date(self):
        ms = [pm("a", "d1", location="Salisbury"), pm("b", "d2", sentence="A man was shot")]
        X = pt.public_features(ms, GCFG, CCFG)
        names = gnn.feature_names(GCFG, CCFG)
        self.assertEqual(X.shape, (2, 82))
        for c in ("date:day", "date:weekday_sin", "date:weekday_cos"):
            self.assertTrue((X[:, names.index(c)] == 0).all())
        self.assertTrue((X[:, names.index("type:other")] == 1).all())
        self.assertTrue((X[:, names.index("lang:en")] == 1).all())
        self.assertEqual(X[0, names.index("subst:ganja")], 1)          # parsed from the sentence
        self.assertEqual(X[1, names.index("subst:missing")], 1)
        self.assertEqual(X[1, names.index("loc:missing")], 1)
        self.assertTrue(np.array_equal(X, pt.public_features(ms, GCFG, CCFG)))

    def test_pair_features(self):
        a, b = pm("a", "d1", location="Salisbury"), pm("b", "d1", location="Salisbury town")
        f = pt.public_pair_features(a, b, CCFG)
        self.assertTrue(f["same_article"] and f["same_url"])
        self.assertEqual(f["days_apart"], 0)
        self.assertEqual(f["substance"], "match")
        self.assertGreater(f["location_overlap"], 0)
        self.assertEqual(f["text_similarity"], 1.0)
        self.assertEqual(len(gnn.rb.vector({"features": f, "mention_a": "a", "mention_b": "b"}, {"a": "en", "b": "en"})), 13)

    def test_public_graph_rules_and_masking(self):
        ms = [pm("a", "d1", location="Salisbury"), pm("b", "d1"), pm("c", "d2", location="Salisbury"),
              pm("d", "d3", split="dev", location="Salisbury")]
        edges, st = pt.public_graph(ms, set(), True, CCFG)
        self.assertEqual(edges, [("a", "b", "R1_same_document"), ("a", "c", "R2_same_place")])
        edges, st = pt.public_graph(ms, {"a__c"}, True, CCFG)
        self.assertEqual(edges, [("a", "b", "R1_same_document")])
        self.assertEqual(st["dropped_target_pair"], {"R2_same_place": 1})
        edges, _ = pt.public_graph(ms, set(), False, CCFG)                  # no entities: no R2
        self.assertEqual(edges, [("a", "b", "R1_same_document")])


class InitState(unittest.TestCase):
    def test_fine_tuning_from_state_is_deterministic(self):
        import importlib
        tg = importlib.util.spec_from_file_location("tgnn", ROOT / "tests" / "test_gnn_edge_classifier.py")
        t = importlib.util.module_from_spec(tg)
        tg.loader.exec_module(t)
        X, A, pairs, labels, dev_items, tcfg = t.toy_training_setup()
        base = gnn.train_seed(13, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard())
        again = gnn.train_seed(13, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard(), init_state=None)
        self.assertEqual(base["scores"], again["scores"])                   # None = unchanged behaviour
        f1 = gnn.train_seed(42, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard(), init_state=base["state"])
        f2 = gnn.train_seed(42, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard(), init_state=base["state"])
        self.assertEqual(f1["scores"], f2["scores"])
        fresh = gnn.train_seed(42, X, A, pairs, labels, dev_items, tcfg, GCFG["model"], gnn.TestGuard())
        self.assertNotEqual(f1["scores"], fresh["scores"])                  # the start weights matter


TCFG = yaml.safe_load((ROOT / "config" / "text_pretraining.yaml").read_text(encoding="utf-8"))
HAVE_ENCODER = (ROOT / TCFG["encoder"]["path"] / "model.safetensors").is_file()


class Embeddings(unittest.TestCase):
    def test_texts_use_only_trigger_and_sentence(self):
        m = {"mention_id": "m1", "event_trigger": " seized ", "evidence_text": "Police seized ganja.",
             "label": "SAME_EVENT", "event_id": "E1", "article_id": "a1"}
        self.assertEqual(pt.idte_text(m), "seized | Police seized ganja.")
        self.assertEqual(pt.public_text({"trigger": "shot", "sentence": "A man was shot.", "gold_cluster": "c"}),
                         "shot | A man was shot.")

    def test_add_embeddings_keeps_rule_features_first(self):
        X = np.arange(6, dtype=np.float32).reshape(2, 3)
        E = np.ones((2, 4))
        Y = pt.add_embeddings(X, E)
        self.assertEqual(Y.shape, (2, 7))
        self.assertEqual(Y.dtype, np.float32)
        self.assertTrue(np.array_equal(Y[:, :3], X))
        with self.assertRaises(ValueError):
            pt.add_embeddings(X, np.ones((3, 4)))

    @unittest.skipUnless(HAVE_ENCODER, "encoder not under data/models/")
    def test_embeddings_are_deterministic_and_cached(self):
        import tempfile
        texts = ["seized | Police seized 2 kg ganja.", "जब्त | पुलिस ने गांजा जब्त किया।"]
        with tempfile.TemporaryDirectory() as tmp:
            old = cm.DEFAULT_DIR
            cm.DEFAULT_DIR = Path(tmp)
            try:
                E1, i1 = pt.text_embeddings(texts, "unittest", TCFG["encoder"], threads=2)
                E2, i2 = pt.text_embeddings(texts, "unittest", TCFG["encoder"], threads=2)   # from the cache
            finally:
                cm.DEFAULT_DIR = old
        self.assertEqual(E1.shape, (2, 384))
        self.assertTrue(np.array_equal(E1, E2))
        self.assertEqual(i1["embeddings_sha256"], i2["embeddings_sha256"])


@unittest.skipUnless(HAVE_GVC, "Issue #8 public data under data/benchmarks/ not present")
class PublicData(unittest.TestCase):
    def test_gvc_loads_without_leakage(self):
        P = pt.load_public("gvc", PCFG["sources"]["gvc"], GCFG, CCFG)
        st = P["stats"]
        self.assertEqual(st["candidate_pairs"], {"train": 60092, "dev": 9613})
        self.assertTrue(all(v.startswith("pass") for v in st["leakage_checks"].values()))
        self.assertEqual(P["X"].shape[1], 82)
        self.assertEqual(len(P["pairs"]["test"]["ids"]), 0)                # public test never used
        self.assertEqual(len(P["texts"]), P["X"].shape[0])
        self.assertTrue(all(not t.startswith(" |") for t in P["texts"]))  # every text has its trigger


if __name__ == "__main__":
    unittest.main(verbosity=2)
