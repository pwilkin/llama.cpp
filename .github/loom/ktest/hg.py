"""The per-head products (queries, attention output, router): each variant against base.loom bit for bit, then the speed of both.
usage: hg.py KERNEL_DIR TOOLS_DIR WORK_DIR [--compile-only]"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

folder, tools, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
dry = "--compile-only" in sys.argv
base, variants = (folder / "base.loom").read_text(), [f for f in sorted(folder.glob("*.loom")) if f.stem != "base"]
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(5)
TYPES = {"float32": "f32", "float16": "f16", "int8": "i8", "int32": "i32"}
types = {}


def save(name, a):
    np.save(work / f"{name}.npy", a)
    types[name] = f"tensor<{'x'.join(map(str, a.shape))}x{TYPES[a.dtype.name]}>"


def q8(rows, k):
    b = rng.integers(0, 256, (rows * k // 32, 34), dtype=np.uint8)
    b[:, :2] = rng.uniform(1e-4, 6e-4, len(b)).astype(np.float16).view(np.uint8).reshape(-1, 2)
    return b.reshape(-1).view(np.int8)


def inputs(tag, rows, live):
    info = np.zeros((rows, 4), np.int32)
    info[:live, 1], info[:live, 2] = np.arange(live), 1
    save(f"{tag}_info", info)
    for name, shape, ty in (("qb64", (64, 256), np.float16), ("qb32", (32, 256), np.float16), ("acc64", (64, 512), np.float16), ("acc32", (32, 512), np.float16),
                            ("gate64", (64 * 256,), np.float16), ("gate32", (32 * 256,), np.float16), ("h", (3072,), np.float32)):
        a = rng.standard_normal((rows, *shape), np.float32).astype(ty)
        a[live:] = 0
        save(f"{tag}_{name}", a)


def launch(name, tag, rows, y):
    n, info = f"i{rows}", f"{tag}_info"
    if "route" in name:
        return name, rows, [n, f"{tag}_h", "wr", info, y], f"tensor<{rows}x512xf32>"
    h = 64 if "h64" in name else 32
    if "_q_" in name:
        return name, rows, [n, f"{tag}_qb{h}", f"wk{h}", info, y], f"tensor<{rows}x{h * 576}xf16>"
    return name, rows, [n, f"i{h * 256}", f"{tag}_acc{h}", f"wv{h}", f"{tag}_gate{h}", info, y], f"tensor<{rows}x{h * 256}xf16>"


def case(tag, launches, extra=()):
    fills = {args[-1]: t for _, _, args, t in launches}
    ty = {a: types[a] for _, _, args, _ in launches for a in args if a in types}
    ints = sorted({int(a[1:]) for _, _, args, _ in launches for a in args if a[0] == "i"} | {r for _, r, _, _ in launches})
    out = [f"check.case public @{tag} {{"] + [f'  %{n} = check.file.read.npy path("{n}.npy") : {t}' for n, t in ty.items()]
    out += [f"  %{n} = check.generate.fill value(0.0) : {t}" for n, t in fills.items()] + [f"  %i{v} = check.literal value({v}) : index" for v in ints]
    ty.update(fills, **{f"i{v}": "index" for v in ints})
    out += [f"  kernel.launch @{k}[%i{r}]({', '.join('%' + a for a in args)}) : [index]({', '.join(ty[a] for a in args)})" for k, r, args, _ in launches]
    return "\n".join([*out, *extra, "  check.return", "}", ""])


def run(tool, name, text, *args):
    (work / name).write_text(text)
    return subprocess.run([tools / tool, name, *args], cwd=work, capture_output=True, text=True)


for h in (64, 32):
    save(f"wk{h}", q8(h * 512, 192)), save(f"wv{h}", q8(h * 256, 512))
save("wr", (rng.standard_normal((512, 3072), np.float32) * 0.02).view(np.int32).__rshift__(16).astype(np.int16).view(np.int8).reshape(-1))
KERNELS = ("g_hy_hg_q_h64", "g_hy_hg_vof_h64", "g_hy_hg_q_h32", "g_hy_hg_vof_h32", "g_hy_route_gemm")
inputs("a", 512, 300), inputs("b", 256, 256)
bad = 0
for v in variants:
    text = v.read_text()
    has = [k for k in KERNELS if f'"{k}_b"' in text]
    tests = []
    for tag, rows in (("a", 512), ("b", 256)):
        for k in has:
            one, two = launch(k, tag, rows, "y0"), launch(k + "_b", tag, rows, "y1")
            tests.append(case(f"{k}_{rows}", [one, two], [f"  check.expect.approximate actual(%y1) expected(%y0) atol(0.0) rtol(0.0) nan(different) : {one[3]}, {one[3]}"]))
    p = run("loom-benchmark" if dry else "loom-test", f"{v.stem}.loom", base + text + "\n" + "\n".join(tests), "--dry-run" if dry else "--device=amdgpu")
    bad |= p.returncode
    if dry:
        print(v.stem, p.returncode, p.stderr[:1500])
        continue
    try:
        for s in json.loads(p.stdout)["samples"]:
            print(v.stem, s["case"], "SAME" if s["passed"] else "DIFFERENT", *[str(f.get("detail", f))[:300] for f in s.get("expectations", {}).get("failures", [])[:4]], flush=True)
    except ValueError:
        print(v.stem, p.stdout[-1500:], p.stderr[-3000:])
if dry:
    sys.exit(bad)
for rows in (4096, 1024):
    inputs(f"s{rows}", rows, rows)
    for k in KERNELS:
        line = f"{k:18} {rows}:"
        for v in [folder / "base.loom", *variants]:
            name = k if v.stem == "base" else k + "_b"
            text = v.read_text()
            if f'"{name}"' not in text:
                continue
            p = run("loom-benchmark", f"b_{v.stem}.loom", text + "\n" + case("speed", [launch(name, f"s{rows}", rows, "y")]) + "check.benchmark<@speed> @b_speed\n", "--benchmark=@b_speed", "--device=amdgpu", "--measure=dispatch_complete",
                    "--batch-size=8", "--input-ring-count=1", "--min-time-ms=2500", "--warmup-time-ms=1000", "--max-batches=100000", "--stable-p90-to-p50-ppm=0")
            try:
                line += f"  {v.stem} {json.loads(p.stdout)['work_items'][0]['measurement']['operation_timing_ns']['p50'] / 1e6:7.3f} ms"
            except (ValueError, KeyError, IndexError):
                line += f"  {v.stem} failed " + (p.stderr or p.stdout)[-600:]
        print(line, flush=True)
sys.exit(bad)
