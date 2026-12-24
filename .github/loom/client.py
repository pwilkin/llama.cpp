#!/usr/bin/env python3
"""Greedy requests against an OpenAI-style server, and a report that compares two servers."""

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

DOC = " ".join(f"Record {i}: shelf {i * 7 % 113} holds {i * 31 % 997} boxes." for i in range(1, 400))

PROMPTS = {
    "capital": "What is the capital of France? Answer in one word.",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "polish": "Wyjaśnij w trzech zdaniach, dlaczego niebo jest niebieskie.",
    "document": f"{DOC}\n\nHow many boxes does shelf {250 * 7 % 113} hold in record 250? Give the number.",
}


def request(url, model, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    text, usage, first, last = "", {}, None, None
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=3600) as res:
        for line in res:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (delta.get("content") or "")
                if piece:
                    last = time.monotonic()
                    first = first or last
                    text += piece
    n_out = usage.get("completion_tokens")
    rate = (n_out - 1) / (last - first) if n_out and n_out > 1 and last > first else None
    return {
        "text": text,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": n_out,
        "ttft_s": first - start if first else None,
        "decode_tok_s": rate,
    }


def draft_counts(url):
    """[proposed, accepted] draft tokens so far, None on a server without these loom-serve metrics"""
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=60) as res:
            text = res.read().decode()
    except OSError:
        return None
    found = [re.search(rf'field="{f}"[^}}]*}} (\S+)', text) for f in ("draft_proposed_tokens", "draft_accepted_inputs")]
    return [float(m[1]) for m in found] if all(found) else None


def run(args):
    with urllib.request.urlopen(f"{args.url}/v1/models", timeout=60) as res:
        model = json.load(res)["data"][0]["id"]

    # the first request also loads the weights, so it is not measured
    start = time.monotonic()
    request(args.url, model, "Hi", 1)
    result = {"model": model, "first_request_s": time.monotonic() - start, "requests": {}}

    errors = []
    for name in args.only.split(","):
        prompt = PROMPTS[name]
        before = draft_counts(args.url)
        row = request(args.url, model, prompt, args.max_tokens)
        after = draft_counts(args.url)
        if before and after:
            proposed, accepted = (b - a for a, b in zip(before, after))
            row["draft_proposed"], row["draft_accepted"] = proposed, accepted
            row["tokens_per_pass"] = row["completion_tokens"] / max(1, row["completion_tokens"] - accepted)
        row["repeat_identical"] = args.once or request(args.url, model, prompt, args.max_tokens)["text"] == row["text"]
        result["requests"][name] = row
        print(f"{name}: {json.dumps(row, ensure_ascii=False)}", flush=True)
        if not row["text"].strip():
            errors.append(f"{name}: empty reply")
        if not row["repeat_identical"]:
            errors.append(f"{name}: a greedy request gave two different replies")
    if "paris" not in result["requests"]["capital"]["text"].lower():
        errors.append("capital: the reply does not contain Paris")

    result["errors"] = errors
    Path(args.output).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    for error in errors:
        print(f"::{'error' if args.check else 'warning'}::{error}", file=sys.stderr)
    return 1 if args.check and errors else 0


def fmt(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def drafts(r):
    return f"{r['draft_accepted']:.0f}/{r['draft_proposed']:.0f}" if r.get("draft_proposed") else "-"


def report(args):
    files = [args.dir / "loom.json", args.dir / "llama.json", *sorted(args.dir.glob("loom-*.json"), key=lambda f: f.stat().st_mtime)]
    found = {f.stem: json.loads(f.read_text()) for f in files if f.exists()}
    found = {name: result for name, result in found.items() if "requests" in result}
    if not found:
        print("No requests were run.")
        return 0
    print("| engine | prompt | prompt tokens | reply tokens | TTFT s | decode tok/s | drafts accepted | tokens per pass | repeat identical |\n|---|---|---|---|---|---|---|---|---|")
    for engine, result in found.items():
        for name, r in result["requests"].items():
            print(f"| {engine} | {name} | {fmt(r['prompt_tokens'])} | {fmt(r['completion_tokens'])} | {fmt(r['ttft_s'], 2)} | {fmt(r['decode_tok_s'])} | {drafts(r)} | {fmt(r.get('tokens_per_pass'), 2)} | {r['repeat_identical']} |")
    if len(found) > 1 and "llama" not in found:
        first, *others = found
        for name in others:
            same = [found[first]["requests"][k]["text"] == r["text"] for k, r in found[name]["requests"].items()]
            print(f"\n{name}: {sum(same)} of {len(same)} replies are the same as with {first}")
    if len(found) == 2 and "llama" in found and "loom" in found:
        print("\n| prompt | Loom vs llama.cpp |\n|---|---|")
        for name, r in found["loom"]["requests"].items():
            a, b = r["text"], found["llama"]["requests"][name]["text"]
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            print(f"| {name} | {'identical' if a == b else f'differ from character {at} of {len(b)}'} |")
        print("\nllama.cpp runs with unified memory here, so its speed is not a fair baseline. A difference can be a near-tie: check it before calling it a bug.")
    return 0


parser = argparse.ArgumentParser(description=__doc__)
sub = parser.add_subparsers(required=True)
p = sub.add_parser("run")
p.add_argument("url")
p.add_argument("output")
p.add_argument("--max-tokens", type=int, default=128)
p.add_argument("--check", action="store_true", help="exit 1 when a reply check fails")
p.add_argument("--only", default=",".join(PROMPTS), help="comma-separated prompt names")
p.add_argument("--once", action="store_true", help="send every prompt once: no repeat check")
p.set_defaults(func=run)
p = sub.add_parser("report")
p.add_argument("dir", type=Path)
p.set_defaults(func=report)
args = parser.parse_args()
sys.exit(args.func(args))
