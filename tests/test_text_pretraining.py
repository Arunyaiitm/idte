"""Tests for scripts/run_text_pretraining.py (Issue #10 follow-up: pre-trained text model).

Run (in the dev container, from /app):
    python -m unittest tests.test_text_pretraining
    python tests/test_text_pretraining.py

Toy cases use a tiny random encoder and a toy tokenizer (no download needed); the case with the
real encoder is skipped when data/models/ does not have it.
"""
import importlib.util
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run_text_pretraining", ROOT / "scripts" / "run_text_pretraining.py")
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)

TCFG = yaml.safe_load((ROOT / "config" / "text_pretraining.yaml").read_text(encoding="utf-8"))
HAVE_MODEL = (ROOT / TCFG["encoder"]["path"] / "model.safetensors").is_file()


class ToyTokenizer:
    """Whitespace tokens hashed into 50 ids; [CLS] a [SEP] b [SEP], padded."""
    def __call__(self, a, b, truncation=True, max_length=16, padding=True, return_tensors="pt"):
        import torch
        seqs = []
        for x, y in zip(a, b):
            ids = [1] + [2 + sum(map(ord, w)) % 48 for w in x.split()] + [0] + [2 + sum(map(ord, w)) % 48 for w in y.split()]
            seqs.append(ids[:max_length])
        n = max(map(len, seqs))
        return {"input_ids": torch.tensor([s + [0] * (n - len(s)) for s in seqs]),
                "attention_mask": torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs])}


def toy_model(seed):
    import torch
    from transformers import BertConfig, BertModel
    torch.manual_seed(seed)
    enc = BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                               intermediate_size=32, max_position_embeddings=32))
    return tp.make_model(enc, {"hidden": 8, "dropout": 0.1}, 13, True)


def toy_data(n=24):
    import torch
    words = ["police", "seized", "ganja", "heroin", "arrested", "court", "border", "truck"]
    a = [f"{words[i % 8]} | {words[(i + 1) % 8]} near {words[(i * 3) % 8]}" for i in range(n)]
    b = [f"{words[(i + i % 2) % 8]} | {words[(i + 2) % 8]}" for i in range(n)]
    z = torch.randn(n, 13, generator=torch.Generator().manual_seed(0))
    ids = [f"p{i}" for i in range(n)]
    return {"ids": ids, "a": a, "b": b, "z": z}, {p: int(i % 2 == 0) for i, p in enumerate(ids)}


CFG = {"batch_size": 4, "lr_encoder": 1e-3, "lr_head": 1e-2, "weight_decay": 0.0, "class_weighted_bce": True}


class Text(unittest.TestCase):
    def test_idte_text_uses_only_trigger_and_evidence(self):
        m = {"mention_id": "m1", "event_trigger": " seized 2 kg ", "evidence_text": "Police seized 2 kg ganja.",
             "label": "SAME_EVENT", "event_id": "E1", "gold_cluster": "c7", "article_id": "a1"}
        self.assertEqual(tp.idte_text(m), "seized 2 kg | Police seized 2 kg ganja.")
        self.assertEqual(tp.idte_text({"mention_id": "m2"}), " | ")

    def test_public_text(self):
        self.assertEqual(tp.public_text({"trigger": "shot", "sentence": "A man was shot.", "gold_cluster": "x"}),
                         "shot | A man was shot.")


class Training(unittest.TestCase):
    def test_fit_is_deterministic_and_keeps_best_dev_epoch(self):
        data, y = toy_data()
        dev, ydev = toy_data(12)
        out = []
        for _ in range(2):
            tp.set_determinism(13, 1)
            m = toy_model(13)
            r = tp.fit(m, ToyTokenizer(), data, y, CFG, 13, 16, dev, ydev, 4, 2)
            out.append((r, tp.predict(m, ToyTokenizer(), dev, 16).tolist()))
        self.assertEqual(out[0][1], out[1][1])
        r = out[0][0]
        self.assertEqual(r["train_pairs"], 24)
        self.assertEqual(r["best_dev_pr_auc"], round(max(h[2] for h in r["history"]), 4))

    def test_only_labelled_pairs_are_trained_on(self):
        data, y = toy_data()
        some = {p: v for p, v in list(y.items())[:10]}
        tp.set_determinism(13, 1)
        r = tp.fit(toy_model(13), ToyTokenizer(), data, some, CFG, 13, 16, None, None, 1, None)
        self.assertEqual((r["train_pairs"], r["train_same"]), (10, 5))

    def test_start_weights_matter_and_embeddings_are_frozen(self):
        data, y = toy_data()
        dev, ydev = toy_data(12)
        tp.set_determinism(13, 1)
        pre = toy_model(13)
        tp.fit(pre, ToyTokenizer(), data, y, CFG, 13, 16, None, None, 2, None)
        self.assertFalse(any(p.requires_grad for p in pre.encoder.embeddings.parameters()))
        scores = []
        for init in (None, pre.state_dict()):
            tp.set_determinism(42, 1)
            m = toy_model(42)
            if init is not None:
                m.load_state_dict(init)
            tp.fit(m, ToyTokenizer(), data, y, CFG, 42, 16, dev, ydev, 2, None)
            scores.append(tp.predict(m, ToyTokenizer(), dev, 16).tolist())
        self.assertNotEqual(scores[0], scores[1])


@unittest.skipUnless(HAVE_MODEL, "encoder not under data/models/ (see config/text_pretraining.yaml)")
class RealEncoder(unittest.TestCase):
    def test_loads_from_safetensors_and_scores(self):
        import torch
        tok, enc = tp.load_encoder(TCFG["encoder"])
        m = tp.make_model(enc, TCFG["head"], 13, True)
        data = {"ids": ["x"], "a": ["seized | Police seized 2 kg ganja."], "b": ["जब्त | पुलिस ने 2 किलो गांजा जब्त किया।"],
                "z": torch.zeros(1, 13)}
        p = tp.predict(m, tok, data, TCFG["encoder"]["max_length"])
        self.assertEqual(p.shape, (1,))
        self.assertTrue(0.0 < p[0] < 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
