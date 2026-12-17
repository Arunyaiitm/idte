"""Tests for annotation/annotation_ui.html (the annotation tool).

Run:  python -m unittest tests.test_annotation_ui      (or: python tests/test_annotation_ui.py)

Checks that the tool uses exactly the labels, values, fields and answer columns of
scripts/make_annotation_package.py and scripts/score_annotation.py, and that it loads nothing
from the network. The behaviour tests are in tests/annotation_ui.test.mjs; they run here too
when Node.js is installed (it is not in the dev container: run them on the host).
"""
import importlib.util
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "annotation" / "annotation_ui.html").read_text(encoding="utf-8")
CORE = re.search(r'<script id="core">(.*?)</script>', HTML, re.S).group(1)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pkg = load("make_annotation_package")
sc = load("score_annotation")


def js_list(name):
    return json.loads(re.search(rf"const {name} = (\[.*?\]);", CORE).group(1))


class SameRulesAsScorer(unittest.TestCase):
    def test_values(self):
        self.assertEqual(js_list("LABELS"), list(sc.LABELS))
        self.assertEqual(js_list("IS_EVENT"), list(sc.IS_EVENT))
        self.assertEqual(js_list("FIELD_VALUES"), list(sc.FIELD_VALUES))
        self.assertEqual(js_list("MENTION_FIELDS"), list(pkg.MENTION_FIELDS))

    def test_not_a_person_and_date_patterns(self):
        js = re.search(r"const NOT_A_PERSON = /(.*?)/i;", CORE).group(1)
        self.assertEqual(js, sc.NOT_A_PERSON.pattern)
        self.assertEqual(re.search(r"const DATE_RE = /(.*?)/;", CORE).group(1), sc.DATE.pattern)

    def test_answer_columns(self):
        self.assertIn('pairs: ["label", "reason", "annotator", "annotated_on"]', CORE)
        self.assertEqual(pkg.PAIR_ANSWER, ["label", "reason", "annotator", "annotated_on"])
        expected = ["is_event"] + [f"{f}_ok" for f in pkg.MENTION_FIELDS] + ["corrections", "reason", "annotator", "annotated_on"]
        self.assertEqual(list(pkg.MENTION_ANSWER), expected)
        self.assertIn('mentions: ["is_event", ...MENTION_FIELDS.map(f => f + "_ok"), "corrections", "reason", "annotator", "annotated_on"]', CORE)

    def test_offline(self):
        self.assertIsNone(re.search(r"<script[^>]+src=|<link[^>]+href=|fetch\(|XMLHttpRequest", HTML))


@unittest.skipUnless(shutil.which("node"), "Node.js not installed")
class Behaviour(unittest.TestCase):
    def test_node_tests_pass(self):
        r = subprocess.run(["node", str(ROOT / "tests" / "annotation_ui.test.mjs")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
