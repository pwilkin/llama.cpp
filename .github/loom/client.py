#!/usr/bin/env python3
"""Greedy requests against an OpenAI-style server, and a report that compares two servers."""

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DOC = " ".join(f"Record {i}: shelf {i * 7 % 113} holds {i * 31 % 997} boxes." for i in range(1, 400))

PROMPTS = {
    "capital": "What is the capital of France? Answer in one word.",
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "polish": "Wyjaśnij w trzech zdaniach, dlaczego niebo jest niebieskie.",
    "document": f"{DOC}\n\nHow many boxes does shelf {250 * 7 % 113} hold in record 250? Give the number.",
}

# other text, close to two full 4096-token chunks: after "document" it finds a warm server but nothing in the prefix cache or on disk pages it has read
LONG = " ".join(f"On day {i} the ferry carried {i * 37 % 911} passengers and {i * 53 % 89} cars to pier {i % 17}." for i in range(1, 428))
# 8192 tokens and about 20 more with a question and the chat template: the prompt ends in a chunk of 16 or 32 tokens
TAIL = " ".join(f"Tank {i} was filled with {i * 41 % 883} litres on shift {i * 13 % 29}." for i in range(1, 585))
# about 8000 tokens of ordinary text; the texts above repeat themselves much more, which helps whatever is done once per distinct token group
GUIDE = (Path(__file__).resolve().parents[2] / "docs" / "build.md").read_text()[:31000]
PROMPTS_MORE = {"guide": f"{GUIDE}\n\nWhich CMake option turns on the CUDA backend? Give only its name.", "sum": "What is 17 + 25?", "log": f"{LONG}\n\nHow many passengers did the ferry carry on day 300? Give the number."}

# --steady: five texts of each kind, none a prefix of another, for the reading speed of a warm machine
PROSE = ["build.md", "backend/SYCL.md", "../tools/server/README.md", "autoparser.md", "backend/OPENCL.md"]

STEADY = ("document", "log", "prose", "prose again")


def steady_prompt(kind, k):
    at = 1000 + 700 * k
    if kind == "document":
        return " ".join(f"Record {i}: shelf {(i * 7 + k) % 113} holds {(i * 31 + 5 * k) % 997} boxes." for i in range(at, at + 380)) + "\n\nHow many boxes does the last record hold?"
    if kind == "log":
        return " ".join(f"On day {i} the ferry carried {(i * 37 + k) % 911} passengers and {(i * 53 + k) % 89} cars to pier {i % 17}." for i in range(at, at + 405)) + "\n\nHow many cars came on the last day?"
    return (Path(__file__).resolve().parents[2] / "docs" / PROSE[k]).read_text()[:29000] + "\n\nWhat is this text about? One sentence."


# longer replies without reasoning, for speed (--bench)
BENCH = {
    "story": "Write a long story about a lighthouse keeper.",
    "tree": "Write a Python class for a red-black tree with insert and delete, fully commented.",
    "cpu": "Explain in detail how a modern CPU executes an instruction.",
    "history": "Napisz streszczenie historii Polski na 300 słów.",
    "edit": "Rewrite this function with type hints and a docstring, and change nothing else:\n\ndef merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    return out + a[i:] + b[j:]",
}


# lookups in the two long prompts (--recall N per kind), answered without reasoning: how well the prefilled cache serves
def recall_jobs(n):
    rng = random.Random(41)
    boxes, people, cars = (lambda i: i * 31 % 997), (lambda i: i * 37 % 911), (lambda i: i * 53 % 89)
    end = "Reply with the number only."
    for _ in range(n):
        i, j = rng.sample(range(1, 400), 2)
        yield "record", f"{DOC}\n\nHow many boxes are there in record {i}? {end}", boxes(i)
        yield "record_sum", f"{DOC}\n\nHow many boxes do records {i} and {j} hold together? {end}", boxes(i) + boxes(j)
        yield "record_of", f"{DOC}\n\nWhich record holds {boxes(i)} boxes? {end}", i
    for _ in range(n):
        i, j = rng.sample(range(1, 428), 2)
        yield "day", f"{LONG}\n\nHow many cars did the ferry carry on day {i}? {end}", cars(i)
        yield "day_sum", f"{LONG}\n\nHow many passengers did the ferry carry on days {i} and {j} together? {end}", people(i) + people(j)
        yield "day_of", f"{LONG}\n\nOn which day did the ferry carry {people(i)} passengers? {end}", i
    for _ in range(n):
        i = rng.randrange(100, 585)
        yield "tank", f"{TAIL}\n\nHow many litres went into tank {i}? {end}", i * 41 % 883


def request(url, model, prompt, max_tokens, **extra):
    body = {
        **extra,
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
    try:
        res = urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}") from None
    with res:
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


def io_wait():
    """seconds in which some task of the machine waited for a disk, or None"""
    try:
        return int(re.search(r"^some .*total=(\d+)", Path("/proc/pressure/io").read_text(), re.M)[1]) / 1e6
    except (OSError, TypeError):
        return None


def together(url, model):
    """greedy replies of requests that share passes against the same requests alone: [case, [first differing character or -1], replies]"""
    from concurrent.futures import ThreadPoolExecutor

    doc = " ".join(p for kind in STEADY[:3] for p in [steady_prompt(kind, 0)])
    text = [f"Question {i}: summarize part {i} of this text.\n\n" + doc[i * 3000:i * 3000 + 700 + 157 * i] for i in range(4)]
    long = [f"Question {i}: summarize part {i} of this text.\n\n" + doc[i * 6000:i * 6000 + 5000 + 700 * i] for i in range(4)]
    short = ["Name the capital of Poland.", "What is 17 + 25?", "Name three colours.", "Say hello in French."]
    cases = {  # prompts, seconds between their starts, reply tokens
        "2 texts": (text[:2], 0, 24), "4 texts": (text, 0, 24), "4 long texts": (long, 0, 24), "4 short": (short, 0, 24),
        "same text twice": ([text[0], text[0]], 0, 24), "text joins a reply": ([short[2] + " Then describe each in detail.", text[1]], 1.5, 120),
        "4 replies together": ([s + " Then explain it in detail." for s in short], 0.8, 160),
    }
    out = []
    for name, (prompts, gap, n) in cases.items():
        ask = lambda p, i: (time.sleep(gap * i), request(url, model, p, n, reasoning_effort="none")["text"])[1]
        alone = [ask(p, 0) for p in prompts]
        with ThreadPoolExecutor(len(prompts)) as pool:
            both = list(pool.map(ask, prompts, range(len(prompts))))
        diff = [-1 if a == b else next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) for a, b in zip(alone, both)]
        out.append([name, diff, alone, both])
        print(f"together: {name}: {diff} {[b[:40] for b in both]}", flush=True)
    return out


def run(args):
    with urllib.request.urlopen(f"{args.url}/v1/models", timeout=60) as res:
        model = json.load(res)["data"][0]["id"]

    # the first request also loads the weights, so it is not measured
    start = time.monotonic()
    request(args.url, model, "Hi", 1)
    result = {"model": model, "started": time.time(), "first_request_s": time.monotonic() - start, "requests": {}}

    errors = []
    jobs = [(name, (PROMPTS | PROMPTS_MORE)[name], args.max_tokens, {}) for name in args.only.split(",")]
    if args.bench:
        jobs += [(name, prompt, 256, {"reasoning_effort": "none"}) for name, prompt in BENCH.items()]
    if args.prompts:
        jobs = [(name, prompt, args.max_tokens, {"reasoning_effort": "none"}) for name, prompt in json.loads(args.prompts.read_text()).items()]
    for name, prompt, max_tokens, extra in jobs:
        before = draft_counts(args.url)
        row = request(args.url, model, prompt, max_tokens, **extra)
        after = draft_counts(args.url)
        if before and after:
            proposed, accepted = (b - a for a, b in zip(before, after))
            row["draft_proposed"], row["draft_accepted"] = proposed, accepted
            row["tokens_per_pass"] = row["completion_tokens"] / max(1, row["completion_tokens"] - accepted)
        row["repeat_identical"] = True
        if not args.once:
            # the repeat finds everything that is read from disk on demand in the page cache
            again = request(args.url, model, prompt, max_tokens, **extra)
            row["repeat_identical"] = again["text"] == row["text"]
            row["repeat_decode_tok_s"] = again["decode_tok_s"]
        result["requests"][name] = row
        print(f"{name}: {json.dumps(row, ensure_ascii=False)}", flush=True)
        if not row["text"].strip():
            errors.append(f"{name}: empty reply")
        if not row["repeat_identical"]:
            errors.append(f"{name}: a greedy request gave two different replies")
    if args.steady:
        # one short round first: the first measured text finds the chip as warm as the last
        steady = {}
        # the prose comes a second time behind another first word: the prefix cache cannot help, but its Engram rows were read from disk before
        jobs = [(None, "Again. " + steady_prompt(kind, 0)) for kind in STEADY[:3]] + [(kind, steady_prompt(kind, k)) for k in range(5) for kind in STEADY[:3]]
        jobs += [(STEADY[3], "Once more. " + steady_prompt("prose", k)) for k in range(5)]
        for kind, prompt in jobs:
            before = io_wait()
            row = request(args.url, model, prompt, 2, reasoning_effort="none")
            if kind:
                steady.setdefault(kind, []).append([row["prompt_tokens"], row["ttft_s"], None if before is None else io_wait() - before])
        result["steady"] = steady
        print("steady:", {kind: [(n, round(n / t), w) for n, t, w in rows] for kind, rows in steady.items()}, flush=True)
    if args.together:
        result["together"] = together(args.url, model)
    if args.recall:
        hits = {}
        for kind, prompt, want in recall_jobs(args.recall):
            text = request(args.url, model, prompt, 24, reasoning_effort="none")["text"]
            hits.setdefault(kind, []).append([want, text, re.findall(r"\d+", text.replace(",", ""))[-1:] == [str(want)]])
        result["recall"] = hits
        print("recall:", {kind: f"{sum(h[2] for h in rows)}/{len(rows)}" for kind, rows in hits.items()}, flush=True)
    if "paris" not in result["requests"].get("capital", {"text": "paris"})["text"].lower():
        errors.append("capital: the reply does not contain Paris")
    if "42" not in result["requests"].get("sum", {"text": "42"})["text"]:
        errors.append("sum: the reply does not contain 42")
    if "GGML_CUDA" not in result["requests"].get("guide", {"text": "GGML_CUDA"})["text"]:
        errors.append("guide: the reply does not contain GGML_CUDA")

    result["errors"] = errors
    Path(args.output).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    for error in errors:
        print(f"::{'error' if args.check else 'warning'}::{error}", file=sys.stderr)
    return 1 if args.check and errors else 0


def fmt(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def drafts(r):
    return f"{r['draft_accepted']:.0f}/{r['draft_proposed']:.0f}" if r.get("draft_proposed") else "-"


def prefill(r):
    """Prompt tokens per second up to the first reply token, as the client sees it (so it includes that token)."""
    return r["prompt_tokens"] / r["ttft_s"] if r.get("prompt_tokens") and r.get("ttft_s") else None


def report(args):
    files = [args.dir / "loom.json", args.dir / "llama.json", *sorted(args.dir.glob("loom-*.json"))]
    found = {f.stem: json.loads(f.read_text()) for f in files if f.exists()}
    found = {name: result for name, result in found.items() if "requests" in result}
    found = dict(sorted(found.items(), key=lambda x: (x[0] == "llama", x[1].get("started", 0))))
    if not found:
        print("No requests were run.")
        return 0
    print("| engine | prompt | prompt tokens | reply tokens | prefill tok/s | decode tok/s | repeat tok/s | drafts accepted | tokens per pass | repeat identical |\n|---|---|---|---|---|---|---|---|---|---|")
    for engine, result in found.items():
        for name, r in result["requests"].items():
            print(f"| {engine} | {name} | {fmt(r['prompt_tokens'])} | {fmt(r['completion_tokens'])} | {fmt(prefill(r))} | {fmt(r['decode_tok_s'])} | {fmt(r.get('repeat_decode_tok_s'))} | {drafts(r)} | {fmt(r.get('tokens_per_pass'), 2)} | {r['repeat_identical']} |")
    print("\n| engine | prefill tok/s, longest prompt | mean decode ms per token | on the repeat | tokens per pass | drafts accepted |\n|---|---|---|---|---|---|")
    for engine, result in found.items():
        rows = result["requests"].values()
        mean = lambda key: sum(1000 / r[key] for r in rows if r.get(key)) / max(1, sum(1 for r in rows if r.get(key))) or None
        proposed, accepted = (sum(r.get(key) or 0 for r in rows) for key in ("draft_proposed", "draft_accepted"))
        out = sum(r["completion_tokens"] for r in rows)
        print(f"| {engine} | {fmt(prefill(max(rows, key=lambda r: r['prompt_tokens'] or 0)))} | {fmt(mean('decode_tok_s'))} | {fmt(mean('repeat_decode_tok_s'))} | {fmt(out / max(1, out - accepted), 2)} | {f'{accepted:.0f}/{proposed:.0f}' if proposed else '-'} |")
    kinds = next((list(r["recall"]) for r in found.values() if "recall" in r), [])
    if kinds:
        print(f"\n| engine, lookups answered right | {' | '.join(kinds)} |\n|---|{'---|' * len(kinds)}")
        for engine, result in found.items():
            print(f"| {engine} | {' | '.join(f'{sum(h[2] for h in rows)}/{len(rows)}' for rows in result.get('recall', {}).values())} |")
    cases = next(([c[0] for c in r["together"]] for r in found.values() if "together" in r), [])
    if cases:
        print(f"\n| engine, requests that share passes: first differing character against the same request alone (= : none) | {' | '.join(cases)} |\n|---|{'---|' * len(cases)}")
        for engine, result in found.items():
            print(f"| {engine} | {' | '.join(' '.join('=' if d < 0 else str(d) for d in c[1]) for c in result.get('together', []))} |")
    groups = sorted({k.split("-")[0] for r in found.values() for k in r["requests"] if "-" in k})
    if groups:
        print(f"\n| engine, ms per token on the repeat | {' | '.join(groups)} |\n|---|{'---|' * len(groups)}")
        for engine, result in found.items():
            cells = []
            for group in groups:
                rates = [r["repeat_decode_tok_s"] for k, r in result["requests"].items() if k.startswith(group + "-") and r.get("repeat_decode_tok_s")]
                cells.append(fmt(sum(1000 / x for x in rates) / len(rates) if rates else None))
            print(f"| {engine} | {' | '.join(cells)} |")
    if any(r.get("steady") for r in found.values()):
        kinds = STEADY
        print("\nReading speed on a warm machine, five texts of each kind (median, then every one, with the seconds the machine waited for a disk from 0.1 s on):")
        print("\n| engine | " + " | ".join(kinds) + " |\n|" + "---|" * (len(kinds) + 1))
        for engine, result in found.items():
            cells = []
            for kind in kinds:
                rows = [(n / t, w[0] if w else None) for n, t, *w in result.get("steady", {}).get(kind, [])]
                rates = sorted(x for x, _ in rows)
                cells.append(f"**{rates[len(rates) // 2]:.0f}** ({', '.join(f'{x:.0f}' + (f' [{w:.1f} s]' if w and w >= .1 else '') for x, w in rows)})" if rows else "-")
            print(f"| {engine} | {' | '.join(cells)} |")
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
        print("\nA difference can be a near-tie: check it before calling it a bug.")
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
p.add_argument("--recall", type=int, default=0, metavar="N", help="also ask N lookups of each kind in the long prompts")
p.add_argument("--steady", action="store_true", help="also time the reading of fifteen long texts")
p.add_argument("--together", action="store_true", help="also compare requests that share passes with the same requests alone")
p.add_argument("--prompts", type=Path, help="a JSON file {name: prompt} to use instead")
p.add_argument("--bench", action="store_true", help="also send the longer speed prompts")
p.set_defaults(func=run)
p = sub.add_parser("report")
p.add_argument("dir", type=Path)
p.set_defaults(func=report)
args = parser.parse_args()
sys.exit(args.func(args))
