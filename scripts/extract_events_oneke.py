#!/usr/bin/env python3
"""Run OneKE event extraction over article-level NCB bulletin records.

Pipeline:  articles.jsonl -> OneKE (task=EE) -> event_mentions.jsonl

One article may yield several event mentions. Every mention carries its
provenance (article_id, source_file, source_page, source_url), the extracted
arguments, a supporting evidence sentence, and OneKE's raw output unmodified.

This script does NOT perform coreference, clustering, canonicalisation or KG
construction, and it never modifies articles.jsonl.

OneKE (https://github.com/zjunlp/OneKE) is driven through its Python
`Pipeline` API against a local model served by Ollama; see oneke_engine.py for
the upstream bugs this works around. Each run writes to its own directory:

  data/processed/ncb_bulletins/event_runs/<run-name>/
    event_mentions.jsonl         one event mention per line
    event_mentions_sample.json   first N mentions, pretty-printed for reading
    oneke_raw.jsonl              per article: OneKE result, trajectory, raw model text
    oneke_failures.jsonl         errors and malformed outputs
    run_report.json              counts, model, OneKE commit, schema version, timing

Backends:
  --backend local  OneKE + Ollama (default). No API key, no GPU.
  --backend dry    select articles and write what would be sent; no OneKE, no model.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import yaml
except ImportError:
    print("ERROR: PyYAML is required. Add 'pyyaml' to requirements.txt", file=sys.stderr)
    raise

_IN_CONTAINER = Path("/app").is_dir()
_ROOT = Path("/app") if _IN_CONTAINER else Path(__file__).resolve().parent.parent
DEFAULT_DIR = _ROOT / "data" / "processed" / "ncb_bulletins"
DEFAULT_SCHEMA = _ROOT / "config" / "oneke_event_schema.yaml"


def load_schema(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        schema = yaml.safe_load(fh)
    if "event_types" not in schema:
        raise ValueError(f"{path} has no 'event_types' block")
    return schema


def article_text(article: dict) -> str:
    """Headline + body. Headlines often carry the key facts (quantity, place)."""
    headline = (article.get("headline") or "").strip()
    body = article.get("text") or ""
    return f"{headline}\n\n{body}" if headline else body


def select_articles(articles: list[dict], args) -> list[dict]:
    """Apply --article-ids, then --pick-random, then --limit."""
    if args.article_ids:
        wanted = [i.strip() for i in args.article_ids.split(",") if i.strip()]
        by_id = {a["article_id"]: a for a in articles}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise SystemExit(f"ERROR: article ids not found: {', '.join(missing)}")
        articles = [by_id[i] for i in wanted]
    if args.pick_random:
        rng = random.Random(args.seed)
        articles = rng.sample(articles, min(args.pick_random, len(articles)))
    if args.limit:
        articles = articles[: args.limit]
    return articles


def parse_oneke_output(raw: str) -> list[dict]:
    """Pull event objects out of a string OneKE could not parse itself.

    Be permissive: find the outermost JSON object or array and read events
    from it. Anything unparseable yields no events rather than a guess.
    """
    for match in re.finditer(r"(\{.*\}|\[.*\])", raw, re.S):
        try:
            data = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        events = _events_from(data)
        if events:
            return events
    return []


# Keys OneKE has been seen to wrap its result in, depending on mode and version.
WRAPPER_KEYS = ("event_list", "events", "result", "output", "EE", "data")


def _events_from(data, depth: int = 0) -> list[dict]:
    """Recursively unwrap OneKE's result container and return event objects."""
    if depth > 6:
        return []
    if isinstance(data, list):
        events = [e for e in data if isinstance(e, dict) and _looks_like_event(e)]
        if events:
            return events
        # a list of wrappers, e.g. [{"event_list": [...]}]
        out: list[dict] = []
        for item in data:
            out.extend(_events_from(item, depth + 1))
        return out
    if isinstance(data, dict):
        if _looks_like_event(data):
            return [data]
        for key in WRAPPER_KEYS:
            if key in data:
                events = _events_from(data[key], depth + 1)
                if events:
                    return events
    return []


def _looks_like_event(obj: dict) -> bool:
    return any(k in obj for k in ("event_type", "event_trigger", "event_argument",
                                  "trigger", "arguments", "event"))


def events_in_result(result) -> list[dict] | None:
    """Events in OneKE's return value; None if the output is malformed."""
    if isinstance(result, str):
        events = parse_oneke_output(result)
        return events or (None if result.strip() not in ("", "No valid information found.") else [])
    if result in (None, [], {}):
        return []
    events = _events_from(result)
    if events:
        return events
    # A well-formed but empty container, e.g. {"event_list": []}, means no events.
    if isinstance(result, dict) and any(isinstance(result.get(k), list) for k in WRAPPER_KEYS):
        return []
    return None


_SENTENCE_END_RE = re.compile(r"(?<=[.!?।])\s+")


def sentences(text: str) -> list[str]:
    """Article text with PDF line wraps undone, split into sentences."""
    flat = re.sub(r"\s+", " ", text).strip()
    return [s for s in _SENTENCE_END_RE.split(flat) if s]


def find_evidence(sents: list[str], trigger: str, values: list[str]) -> tuple[str, str]:
    """The sentence supporting a mention, and how it was found.

    OneKE's EE output has no evidence field, so the evidence is located in the
    article: the sentence containing the trigger, else the sentence containing
    the most argument values. Nothing is generated; if neither appears
    verbatim, the evidence is left empty.
    """
    trigger = (trigger or "").strip()
    if trigger:
        for s in sents:
            if trigger.lower() in s.lower():
                return s, "trigger_sentence"
    values = [v.strip().lower() for v in values if isinstance(v, str) and len(v.strip()) > 1]
    best, hits = "", 0
    for s in sents:
        n = sum(v in s.lower() for v in values)
        if n > hits:
            best, hits = s, n
    return (best, "argument_sentence") if best else ("", "none")


def normalise_mention(ev: dict, article: dict, schema: dict, n: int,
                      sents: list[str] | None = None, extractor: dict | None = None) -> dict:
    """Shape one OneKE event into our mention record. Values are not altered."""
    etype = ev.get("event_type") or ev.get("type") or ev.get("event") or ""
    trigger = ev.get("event_trigger") or ev.get("trigger") or ""
    args_in = ev.get("event_argument") or ev.get("arguments") or ev.get("args") or {}
    if isinstance(args_in, list):  # [{role, argument}, ...]
        collapsed: dict = {}
        for item in args_in:
            if not isinstance(item, dict):
                continue
            role = item.get("role") or item.get("argument_role") or item.get("key")
            val = item.get("argument") or item.get("value") or item.get("text")
            if role:
                collapsed.setdefault(str(role), []).append(val)
        args_in = {k: (v[0] if len(v) == 1 else v) for k, v in collapsed.items()}
    if not isinstance(args_in, dict):
        args_in = {}

    known = set()
    for fields in schema["event_types"].values():
        known.update(fields)
    arguments = {k: v for k, v in args_in.items() if k in known}
    extra = {k: v for k, v in args_in.items() if k not in known}

    if sents is None:
        sents = sentences(article_text(article))
    values = [v for v in args_in.values() if isinstance(v, str)]
    evidence, evidence_source = find_evidence(sents, str(trigger), values)

    return {
        "mention_id": f"{article['article_id']}_m{n:02d}",
        "article_id": article["article_id"],
        "source_file": article["source_file"],
        "source_page": article["source_page"],
        "bulletin_date": article.get("bulletin_date", ""),
        "source_url": article.get("source_url", ""),
        "event_type": etype,
        "event_trigger": trigger,
        "arguments": arguments,
        "unmapped_arguments": extra,
        "evidence_text": evidence,
        "evidence_source": evidence_source,
        "raw_oneke_output": ev,
        "extractor": extractor or {"tool": "OneKE"},
    }


def resume_state(out_path: Path, raw_path: Path, failures_path: Path, wanted: set[str]) -> set[str]:
    """Articles finished by an interrupted run; rewrites the three files so they
    hold only those articles (drops a half-written last line, an article whose
    raw line was never written, and failed attempts, which are retried)."""
    def rows(path: Path) -> list[dict]:
        out = []
        if path.is_file():
            for line in path.open(encoding="utf-8"):
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass   # cut off mid-write
        return out

    raw = [r for r in rows(raw_path) if r.get("article_id") in wanted]
    failures = [f for f in rows(failures_path) if f.get("article_id") in wanted]
    done = {r["article_id"] for r in raw}   # articles that raised (e.g. a timeout) are retried
    mentions = [m for m in rows(out_path) if m.get("article_id") in done]
    failures = [f for f in failures if f["article_id"] in done]
    for path, kept in ((out_path, mentions), (raw_path, raw), (failures_path, failures)):
        with path.open("w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return done


def count_outputs(out_path: Path, raw_path: Path, failures_path: Path, articles: list[dict],
                  max_chars: int) -> dict:
    """Run counts from the output files, so a resumed run reports all its sessions."""
    def ids(path: Path, key: str = "article_id") -> list[str]:
        if not path.is_file():
            return []
        return [json.loads(l)[key] for l in path.open(encoding="utf-8") if l.strip()]

    mention_articles = ids(out_path)
    errors: dict[str, list[str]] = {}
    if failures_path.is_file():
        for l in failures_path.open(encoding="utf-8"):
            if l.strip():
                f = json.loads(l)
                errors.setdefault(f["error"], []).append(f["article_id"])
    exceptions, malformed = set(errors.get("exception", [])), set(errors.get("malformed_output", []))
    with_events = set(mention_articles)
    finished = set(ids(raw_path)) - malformed
    return {
        "articles_with_events": len(with_events),
        "articles_without_events": len(finished - with_events),
        "event_mentions": len(mention_articles),
        "exceptions": len(exceptions),
        "malformed_outputs": len(malformed),
        "malformed_events": len(errors.get("malformed_event", [])),
        "truncated_articles": sum(len(article_text(a)) > max_chars for a in articles),
    }


def parse_args() -> argparse.Namespace:
    from oneke_engine import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_ONEKE_HOME

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=DEFAULT_DIR / "articles.jsonl")
    p.add_argument("--runs-dir", type=Path, default=DEFAULT_DIR / "event_runs")
    p.add_argument("--run-name", default="",
                   help="output folder name under --runs-dir (default: <timestamp>_<model>)")
    p.add_argument("--overwrite", action="store_true", help="allow reusing an existing --run-name")
    p.add_argument("--resume", action="store_true",
                   help="continue an interrupted run under the same --run-name and arguments: "
                        "articles already done are kept and skipped")
    p.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    p.add_argument("--oneke-home", type=Path, default=DEFAULT_ONEKE_HOME)
    p.add_argument("--backend", choices=["local", "dry"], default="local")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible endpoint (Ollama)")
    p.add_argument("--mode", default="quick", choices=["quick", "standard", "customized"])
    p.add_argument("--max-tokens", type=int, default=3000, help="response budget per model call")
    p.add_argument("--limit", type=int, default=0, help="process only the first N articles (0 = all)")
    p.add_argument("--pick-random", type=int, default=0,
                   help="process a random sample of N articles instead of the first N")
    p.add_argument("--seed", type=int, default=13, help="random seed for --pick-random (reproducible samples)")
    p.add_argument("--article-ids", default="",
                   help="comma-separated article_ids to process, e.g. 2026-08-23_p041,2026-07-12_p020")
    p.add_argument("--sample-size", type=int, default=20, help="mentions written to the inspectable sample")
    p.add_argument("--max-chars", type=int, default=6000, help="truncate very long articles before sending")
    return p.parse_args()


def main() -> int:
    """Run OneKE on the selected articles and write one run folder.

    Writes event_mentions.jsonl, oneke_raw.jsonl, oneke_failures.jsonl and run_report.json
    (command, model, OneKE commit, schema version, article ids, counts, timing) under
    event_runs/<run-name>/. --resume continues an interrupted run from the files on disk.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import oneke_engine

    args = parse_args()

    if not args.input.is_file():
        print(f"ERROR: input not found: {args.input}", file=sys.stderr)
        print("Run scripts/segment_bulletin_articles.sh first.", file=sys.stderr)
        return 1
    if not args.schema.is_file():
        print(f"ERROR: schema not found: {args.schema}", file=sys.stderr)
        return 1

    schema = load_schema(args.schema)
    instruction = schema.get("instruction", "Extract every distinct drug-related event.")
    articles = select_articles([json.loads(l) for l in args.input.open(encoding="utf-8") if l.strip()], args)

    run_name = args.run_name or f"{datetime.now():%Y%m%d-%H%M%S}_{re.sub(r'[^A-Za-z0-9.-]+', '-', args.model)}"
    run_dir = args.runs_dir / run_name
    if args.resume and args.overwrite:
        print("ERROR: --resume and --overwrite exclude each other.", file=sys.stderr)
        return 1
    if args.resume and not args.run_name:
        print("ERROR: --resume needs the --run-name of the interrupted run.", file=sys.stderr)
        return 1
    if run_dir.exists() and any(run_dir.iterdir()) and not (args.overwrite or args.resume):
        print(f"ERROR: {run_dir} already has results. Pick another --run-name, pass --overwrite, "
              f"or --resume an interrupted run.", file=sys.stderr)
        return 1
    run_dir.mkdir(parents=True, exist_ok=True)

    extractor = {"tool": "OneKE", "oneke_commit": oneke_engine.oneke_commit(args.oneke_home),
                 "model": args.model, "mode": args.mode, "schema_version": schema.get("schema_version")}

    pipeline = engine = None
    if args.backend == "local":
        LocalServer, Pipeline = oneke_engine.load_oneke(args.oneke_home)
        oneke_engine.set_ee_instruction(instruction)
        engine = oneke_engine.make_engine(LocalServer, model=args.model,
                                          base_url=args.base_url, max_tokens=args.max_tokens)
        pipeline = Pipeline(engine)
    constraint = oneke_engine.event_constraint(schema)

    out_path = run_dir / "event_mentions.jsonl"
    sample_path = run_dir / "event_mentions_sample.json"
    raw_path = run_dir / "oneke_raw.jsonl"
    failures_path = run_dir / "oneke_failures.jsonl"
    report_path = run_dir / "run_report.json"

    done: set[str] = set()
    if args.resume:
        if report_path.is_file():
            print(f"ERROR: {run_dir} is complete (run_report.json exists); nothing to resume.", file=sys.stderr)
            return 1
        done = resume_state(out_path, raw_path, failures_path, {a["article_id"] for a in articles})
    started = time.time()
    print(f"Run: {run_dir}  ({len(articles)} articles, backend={args.backend}, model={args.model})"
          + (f"  resuming: {len(done)} already done" if args.resume else ""))

    mode = "a" if args.resume else "w"
    with out_path.open(mode, encoding="utf-8") as out, raw_path.open(mode, encoding="utf-8") as raw_f, \
            failures_path.open(mode, encoding="utf-8") as fail:

        def log_failure(article_id: str, error: str, **detail) -> None:
            fail.write(json.dumps({"article_id": article_id, "error": error, **detail},
                                  ensure_ascii=False) + "\n")

        for i, article in enumerate(articles, start=1):
            aid = article["article_id"]
            if aid in done:
                continue
            full = article_text(article)
            text = full[: args.max_chars]

            if args.backend == "dry":
                raw_f.write(json.dumps({"article_id": aid, "instruction": instruction,
                                        "constraint": constraint, "text": text}, ensure_ascii=False) + "\n")
                continue

            engine.calls.clear()
            t0 = time.time()
            console = io.StringIO()
            try:
                with contextlib.redirect_stdout(console):
                    result, trajectory, *_ = pipeline.get_extract_result(
                        task="EE", text=text, instruction=instruction, constraint=constraint,
                        mode=args.mode, update_case=False, show_trajectory=False)
            except Exception as exc:
                log_failure(aid, "exception", exception=f"{type(exc).__name__}: {exc}",
                            model_calls=engine.calls, console_tail=console.getvalue()[-2000:])
                fail.flush()
                print(f"[{i}/{len(articles)}] {aid} FAILED {type(exc).__name__}")
                continue

            raw_line = json.dumps({"article_id": aid, "oneke_result": result, "trajectory": trajectory,
                                   "model_calls": engine.calls}, ensure_ascii=False, default=str) + "\n"
            events = events_in_result(result)
            if events is None:
                log_failure(aid, "malformed_output", oneke_result=result, model_calls=engine.calls)
                fail.flush()
                raw_f.write(raw_line)
                raw_f.flush()
                print(f"[{i}/{len(articles)}] {aid} MALFORMED output")
                continue

            # Mentions first, then the raw line: a raw line marks the article as
            # done, so --resume never keeps an article whose mentions are missing.
            sents = sentences(full)
            kept = 0
            for ev in events:
                if not (ev.get("event_type") or ev.get("type") or ev.get("event")):
                    log_failure(aid, "malformed_event", event=ev)
                    continue
                out.write(json.dumps(normalise_mention(ev, article, schema, kept, sents, extractor),
                                     ensure_ascii=False) + "\n")
                kept += 1
            out.flush()
            fail.flush()
            raw_f.write(raw_line)
            raw_f.flush()
            print(f"[{i}/{len(articles)}] {aid} -> {kept} event(s) in {time.time() - t0:.0f}s", flush=True)

    sample = []
    with out_path.open(encoding="utf-8") as fh:
        for line in fh:
            if len(sample) >= args.sample_size:
                break
            sample.append(json.loads(line))
    sample_path.write_text(json.dumps(sample, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = time.time() - started
    counts = count_outputs(out_path, raw_path, failures_path, articles, args.max_chars)
    if args.backend == "dry":   # nothing was extracted; the raw file holds the would-be requests
        counts.update(articles_with_events=0, articles_without_events=0)
    report = {
        "run_name": run_name,
        "command": " ".join(sys.argv),
        "input": str(args.input),
        "schema": str(args.schema),
        "backend": args.backend,
        "base_url": args.base_url,
        **extractor,
        "selection": {"limit": args.limit, "pick_random": args.pick_random, "seed": args.seed,
                      "article_ids": args.article_ids or None},
        "articles_processed": len(articles),
        "article_ids": [a["article_id"] for a in articles],
        **counts,
        "failures": counts["exceptions"] + counts["malformed_outputs"],
        "elapsed_seconds": round(elapsed, 1),
        "seconds_per_article": round(elapsed / max(len(articles) - len(done), 1), 1),
        "resumed_with_articles_done": len(done) if args.resume else None,
        "event_types_in_schema": sorted(schema["event_types"]),
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    for key in ("articles_processed", "articles_with_events", "articles_without_events",
                "event_mentions", "exceptions", "malformed_outputs", "malformed_events"):
        print(f"{key.replace('_', ' ').capitalize():26} {report[key]}")
    print(f"\nResults: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
