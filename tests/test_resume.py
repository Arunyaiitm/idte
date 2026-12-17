"""Tests for --resume in scripts/extract_events_oneke.py (no model needed).

Run:  python tests/test_resume.py
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("extract_events_oneke", ROOT / "scripts" / "extract_events_oneke.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def write(path: Path, rows, tail: str = "") -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows) + tail, encoding="utf-8")


def lines(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def main() -> int:
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        out, raw, fail = tmp / "event_mentions.jsonl", tmp / "oneke_raw.jsonl", tmp / "oneke_failures.jsonl"
        # A: finished.  B: mentions written, then interrupted before its raw line.
        # C: raised (timeout) and must be retried.  D: malformed output, finished.
        # The raw file ends in a half-written line.
        write(out, [{"mention_id": "A_m00", "article_id": "A"}, {"mention_id": "A_m01", "article_id": "A"},
                    {"mention_id": "B_m00", "article_id": "B"}])
        write(raw, [{"article_id": "A"}, {"article_id": "D"}], tail='{"article_id": "B", "oneke_res')
        write(fail, [{"article_id": "C", "error": "exception"}, {"article_id": "D", "error": "malformed_output"}])

        done = ex.resume_state(out, raw, fail, {"A", "B", "C", "D", "E"})
        if done != {"A", "D"}:
            failures.append(f"done should be A, D: {sorted(done)}")
        else:
            print("ok   finished_articles")
        if [m["mention_id"] for m in lines(out)] != ["A_m00", "A_m01"]:
            failures.append(f"mentions of unfinished B not dropped: {lines(out)}")
        else:
            print("ok   orphan_mentions_dropped")
        if [r["article_id"] for r in lines(raw)] != ["A", "D"]:
            failures.append(f"half-written raw line not dropped: {lines(raw)}")
        else:
            print("ok   truncated_line_dropped")
        if lines(fail) != [{"article_id": "D", "error": "malformed_output"}]:
            failures.append(f"failed attempt of C not dropped for retry: {lines(fail)}")
        else:
            print("ok   exception_retried")

        articles = [{"article_id": a, "text": "x" * n} for a, n in (("A", 10), ("D", 10), ("E", 7000))]
        counts = ex.count_outputs(out, raw, fail, articles, 6000)
        want = {"articles_with_events": 1, "articles_without_events": 0, "event_mentions": 2,
                "exceptions": 0, "malformed_outputs": 1, "malformed_events": 0, "truncated_articles": 1}
        if counts != want:
            failures.append(f"counts {counts} != {want}")
        else:
            print("ok   counts_from_files")

    if failures:
        print("\nFAILED:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        return 1
    print("\n5 checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
