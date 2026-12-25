"""Attention of the full layers over position and pool copies of the cache (@g_hy_attn_h32_w0_e) against NumPy, then its speed.
usage: pool.py KERNEL_DIR TOOLS_DIR WORK_DIR [--compile-only]     KERNEL_DIR/*.loom: one variant each"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

variants, tools, work = sorted(Path(sys.argv[1]).glob("*.loom")), Path(sys.argv[2]), Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
compile_only = "--compile-only" in sys.argv
rng = np.random.default_rng(7)
HEADS, NSEL, NAME = 32, 512, "g_hy_attn_h32_w0_e"
TYPES = {"float32": "f32", "float16": "f16", "int32": "i32"}


def save(name, a):
    np.save(work / f"{name}.npy", a)
    return f"tensor<{'x'.join(map(str, a.shape))}x{TYPES[a.dtype.name]}>"


sinks = rng.normal(size=HEADS).astype(np.float32) + 5
types = dict(sinks=save("sinks", sinks))


def inputs(tag, first, live, rows, check):
    n = (first + rows + 15) // 16 * 16
    kk = rng.normal(size=(n, 576)).astype(np.float16)
    pv = kk[:, :512].reshape(n // 4, 4, 512)[:, [0, 2, 1, 3]].transpose(0, 2, 1)
    info = np.array([[0, first + i, 1, 0] if i < live else [-1, 0, 0, -1] for i in range(rows)], np.int32)
    q = rng.normal(size=(rows, HEADS, 576)).astype(np.float16)
    sel = np.full((rows, NSEL), 77777, np.int32)      # tokens that see all pools have no list
    for i in range(live):
        own = (first + i) // 4
        if own >= NSEL:
            sel[i] = [*np.sort(rng.choice(own, NSEL - 1, replace=False)), own]
    a = dict(info=info, q=q, sel=sel, kk=kk, pv=pv.copy())
    if check:
        want = np.zeros((rows, HEADS, 512), np.float16)
        for i in range(live):
            p = first + i
            at = np.arange(p + 1) if p // 4 < NSEL else (sel[i][:, None] * 4 + np.arange(4)).reshape(-1)
            keys = kk[at[at <= p]].astype(np.float64)
            e = q[i].astype(np.float64) @ keys.T / 16
            top = np.maximum(e.max(-1), sinks)[:, None]
            e = np.exp(e - top)
            want[i] = (e @ keys[:, :512]) / (e.sum(-1, keepdims=True) + np.exp(sinks[:, None] - top))
        a["want"] = want
        print(tag, "largest expected value", float(abs(want).max()), "rms", float(np.sqrt((want[:live].astype(np.float64) ** 2).mean())))
    return {f"{tag}_{k}": save(f"{tag}_{k}", v) for k, v in a.items()}


def case(tag, rows, tensors, name=None, extra=()):
    ty = dict(types, **tensors, y=f"tensor<{rows}x{HEADS}x512xf16>", n="index")
    args = ["n", f"{tag}_q", f"{tag}_info", f"{tag}_sel", "sinks", f"{tag}_kk", f"{tag}_pv", "y"]
    out = [f"check.case public @{name or tag} {{"] + [f'  %{n} = check.file.read.npy path("{n}.npy") : {t}' for n, t in dict(types, **tensors).items()]
    out += [f"  %y = check.generate.fill value(0.0) : {ty['y']}", f"  %n = check.literal value({rows}) : index",
            f"  kernel.launch @{NAME}[%n]({', '.join('%' + a for a in args)}) : [index]({', '.join(ty[a] for a in args)})"]
    return "\n".join([*out, *extra, "  check.return", "}", ""])


def run(tool, name, text, *args):
    (work / name).write_text(text)
    return subprocess.run([tools / tool, name, *args], cwd=work, capture_output=True, text=True)


tests, bad = [], 0
for tag, first, live, rows in (("start", 0, 60, 64), ("dense_end", 1990, 128, 128), ("sparse", 3301, 50, 64), ("far", 20000, 64, 64)):
    t = inputs(tag, first, live, rows, True)
    tests.append(case(tag, rows, t, extra=[f"  check.expect.approximate actual(%y) expected(%{tag}_want) atol(0.004) rtol(0.004) nan(different) : tensor<{rows}x{HEADS}x512xf16>, {t[f'{tag}_want']}"]))
for v in variants:
    p = run("loom-benchmark" if compile_only else "loom-test", f"{v.stem}.loom", v.read_text() + "\n" + "\n".join(tests), *(["--dry-run"] if compile_only else ["--device=amdgpu"]))
    bad |= p.returncode
    if compile_only:
        print(v.stem, p.returncode, p.stderr[:1500])
        continue
    try:
        for s in json.loads(p.stdout)["samples"]:
            print(v.stem, s.get("case", s.get("name", "")), "PASS" if s["passed"] else "FAIL", *[str(f.get("detail", f))[:300] for f in s.get("expectations", {}).get("failures", [])[:3]], flush=True)
    except ValueError:
        print(v.stem, p.stdout[-1500:], p.stderr[-3000:])
if compile_only:
    sys.exit(bad)
speed = {tag: inputs(tag, first, 2048, 2048, False) for tag, first in (("first2048", 0), ("next2048", 2048))}
for rnd in range(2):
    for v in variants:
        line = f"{v.stem:10}"
        for tag, t in speed.items():
            p = run("loom-benchmark", f"b_{v.stem}.loom", v.read_text() + "\n" + case(tag, 2048, t, "speed") + "check.benchmark<@speed> @b_speed\n", "--benchmark=@b_speed", "--device=amdgpu", "--measure=dispatch_complete",
                    "--batch-size=8", "--input-ring-count=1", "--min-time-ms=4000", "--warmup-time-ms=1500", "--max-batches=100000", "--stable-p90-to-p50-ppm=0")
            try:
                line += f" | {tag} {json.loads(p.stdout)['work_items'][0]['measurement']['operation_timing_ns']['p50'] / 1e6:7.3f} ms"
            except (ValueError, KeyError, IndexError):
                line += " failed " + (p.stderr or p.stdout)[-800:]
        print(line, flush=True)
sys.exit(bad)
