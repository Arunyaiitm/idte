#!/usr/bin/env python3
"""articles.jsonl -> event_mentions.jsonl, using OneKE against a local model.

No API key and no GPU: the model runs under Ollama on this machine.

    ollama serve                      # if not already running
    python scripts/extract_events_local.py --limit 20

See scripts/oneke_engine.py for the upstream bugs this works around.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from oneke_engine import (DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_ONEKE_HOME,
                          event_constraint, load_oneke, make_engine)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed" / "ncb_bulletins"


def as_events(result) -> list[dict]:
    """OneKE may return one event dict or a list of them."""
    if result is None:
        return []
    if isinstance(result, dict):
        for key in ("event_list", "events", "result"):
            if isinstance(result.get(key), list):
                return [e for e in result[key] if isinstance(e, dict)]
        return [result] if result else []
    if isinstance(result, list):
        return [e for e in result if isinstance(e, dict)]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--articles", type=Path, default=PROC / "articles.jsonl")
    ap.add_argument("--schema", type=Path, default=ROOT / "config" / "oneke_event_schema.yaml")
    ap.add_argument("--out", type=Path, default=PROC / "event_mentions.jsonl")
    ap.add_argument("--oneke-home", type=Path, default=DEFAULT_ONEKE_HOME)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--mode", default="quick", choices=["quick", "standard", "customized"])
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--max-chars", type=int, default=3000)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    schema = yaml.safe_load(args.schema.read_text(encoding="utf-8"))
    constraint = event_constraint(schema)
    instruction = schema.get("instruction", "Extract every distinct drug-related event.")

    LocalServer, Pipeline = load_oneke(args.oneke_home)
    pipeline = Pipeline(make_engine(LocalServer, model=args.model,
                                    base_url=args.base_url, max_tokens=args.max_tokens))

    articles = [json.loads(l) for l in args.articles.open(encoding="utf-8") if l.strip()]
    if args.limit:
        articles = articles[:args.limit]

    failures_path = args.out.with_name("local_failures.jsonl")
    started, mentions, failures = time.time(), 0, 0
    with args.out.open("w", encoding="utf-8") as out, \
            failures_path.open("w", encoding="utf-8") as fail:
        for i, art in enumerate(articles, 1):
            t0 = time.time()
            try:
                result = pipeline.get_extract_result(
                    task="EE", text=art["text"][:args.max_chars],
                    instruction=instruction, constraint=constraint,
                    mode=args.mode, update_case=False, show_trajectory=False)
                events = as_events(result[0])
            except Exception as exc:
                failures += 1
                fail.write(json.dumps({"article_id": art["article_id"],
                                       "error": f"{type(exc).__name__}: {exc}"}) + "\n")
                print(f"[{i}/{len(articles)}] FAIL {art['article_id']}: {type(exc).__name__}")
                continue

            for n, ev in enumerate(events):
                args_in = ev.get("event_argument") or ev.get("arguments") or {}
                out.write(json.dumps({
                    "mention_id": f"{art['article_id']}_m{n}",
                    "article_id": art["article_id"],
                    "source_file": art.get("source_file"),
                    "source_page": art.get("source_page"),
                    "bulletin_date": art.get("bulletin_date"),
                    "source_url": art.get("source_url"),
                    "event_type": ev.get("event_type"),
                    "event_trigger": ev.get("event_trigger"),
                    "arguments": args_in,
                    "extractor": f"OneKE/{args.model}/{args.mode}",
                }, ensure_ascii=False) + "\n")
            mentions += len(events)
            print(f"[{i}/{len(articles)}] {art['article_id']} "
                  f"-> {len(events)} event(s) in {time.time()-t0:.0f}s")

    elapsed = time.time() - started
    report = {"articles": len(articles), "mentions": mentions, "failures": failures,
              "model": args.model, "mode": args.mode, "elapsed_seconds": round(elapsed, 1),
              "seconds_per_article": round(elapsed / max(len(articles), 1), 1)}
    (args.out.with_name("local_report.json")).write_text(json.dumps(report, indent=2))
    print("\n" + json.dumps(report, indent=2))
    print(f"\nMentions: {args.out}\nFailures: {failures_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
