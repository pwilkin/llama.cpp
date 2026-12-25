"""The 256-row Q8_0 matrix product: each variant against base.loom, then its speed at the shapes of a 4096-token chunk.
usage: dense.py KERNEL_DIR TOOLS_DIR WORK_DIR [--compile-only]     KERNEL_DIR/*.loom: @g_gemm_test and @g_gemm_test_xp (activation rows 64 values longer)"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

folder, tools, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
variants = [folder / "base.loom", *(f for f in sorted(folder.glob("*.loom")) if f.stem != "base")]
work.mkdir(parents=True, exist_ok=True)
compile_only = "--compile-only" in sys.argv
rng = np.random.default_rng(11)
NAME, PAD = "g_gemm_test", 64
TYPES = {"float32": "f32", "float16": "f16", "int8": "i8"}
SHAPES = {"output": (4096, 16384, 3072, True), "gate": (4096, 3072, 16384, False), "query": (4096, 1024, 16384, True), "up": (4096, 1536, 3072, False)}
types = {}


def save(name, a):
    np.save(work / f"{name}.npy", a)
    types[name] = f"tensor<{'x'.join(map(str, a.shape))}x{TYPES[a.dtype.name]}>"


def data(tag, t, k, n, padded):
    w = rng.integers(-127, 128, (n * k // 32, 34), dtype=np.int8)
    w[:, :2] = rng.uniform(1e-4, 3e-4, (len(w), 1)).astype(np.float16).view(np.int8)
    row = rng.uniform(-1, 1, (64, k + PAD * padded)).astype(np.float16)
    save(f"{tag}_w", w.reshape(-1)), save(f"{tag}_x", np.tile(row, (t // 64, 1))), save(f"{tag}_s", np.ones((t, 2), np.float32))


def launch(tag, t, k, n, padded, y, name=NAME):
    return name + "_xp" * padded, (t, n), [f"i{t}", f"i{k}", f"i{n}", f"{tag}_x", f"{tag}_s", f"{tag}_w", y]


def case(tag, launches, fills, extra=()):
    used = {a for _, _, args in launches for a in args}
    ints = {int(a[1:]) for a in used if a[0] == "i" and a[1:].isdigit()} | {g for _, grid, _ in launches for g in grid}
    ty = {**{k: v for k, v in types.items() if k in used}, **fills}
    out = [f"check.case public @{tag} {{"] + [f'  %{n} = check.file.read.npy path("{n}.npy") : {t}' for n, t in ty.items() if n not in fills]
    out += [f"  %{n} = check.generate.fill value(0.0) : {t}" for n, t in fills.items()] + [f"  %i{v} = check.literal value({v}) : index" for v in sorted(ints)]
    ty.update({f"i{v}": "index" for v in ints})
    for k, grid, args in launches:
        out.append(f"  kernel.launch @{k}[{', '.join(f'%i{g}' for g in grid)}]({', '.join('%' + a for a in args)}) : [{', '.join(['index'] * len(grid))}]({', '.join(ty[a] for a in args)})")
    return "\n".join([*out, *extra, "  check.return", "}", ""])


def run(tool, name, text, *args):
    (work / name).write_text(text)
    return subprocess.run([tools / tool, name, *args], cwd=work, capture_output=True, text=True)


small = {"plain": (512, 1024, 256, False), "padded": (512, 1024, 256, True)}
for tag, s in small.items():
    data(tag, *s)
ref, bad = variants[0].read_text().replace(NAME, "ref_gemm"), 0
y = "tensor<512x256xf32>"
tests = "\n".join(case(tag, [launch(tag, *s, "y0", "ref_gemm"), launch(tag, *s, "y1")], dict(y0=y, y1=y), [f"  check.expect.approximate actual(%y1) expected(%y0) atol(0.0001) rtol(0.0001) nan(different) : {y}, {y}"]) for tag, s in small.items())
ok = []
for v in variants[1:]:
    p = run("loom-benchmark" if compile_only else "loom-test", f"{v.stem}.loom", ref + v.read_text() + "\n" + tests, *(["--dry-run"] if compile_only else ["--device=amdgpu"]))
    if compile_only:
        print(v.stem, p.returncode, p.stderr[:600]); bad |= p.returncode
        continue
    try:
        r = json.loads(p.stdout)["samples"]
        print(v.stem, ["SAME" if s["passed"] else "DIFFERENT" for s in r], *[str(f.get("detail", f))[:200] for s in r for f in s.get("expectations", {}).get("failures", [])[:1]], flush=True)
    except ValueError:
        print(v.stem, p.stdout[-600:], p.stderr[-1200:])
if compile_only:
    sys.exit(bad)
for tag, s in SHAPES.items():
    data(tag, *s)
for rnd in range(2):
    for v in variants:
        line = f"{v.stem:8}"
        for tag, (t, k, n, padded) in SHAPES.items():
            p = run("loom-benchmark", f"b_{v.stem}.loom", v.read_text() + "\n" + case("speed", [launch(tag, t, k, n, padded, "y")], dict(y=f"tensor<{t}x{n}xf32>")) + "check.benchmark<@speed> @b_speed\n", "--benchmark=@b_speed", "--device=amdgpu",
                    "--measure=dispatch_complete", "--batch-size=4", "--input-ring-count=1", "--min-time-ms=1200", "--warmup-time-ms=600", "--max-batches=100000", "--stable-p90-to-p50-ppm=0")
            try:
                ns = json.loads(p.stdout)["work_items"][0]["measurement"]["operation_timing_ns"]["p50"]
                line += f" | {tag} {ns / 1e6:7.3f} ms {2 * t * k * n / ns / 1e3:5.1f} T"
            except (ValueError, KeyError, IndexError):
                line += f" | {tag} failed " + (p.stderr or p.stdout)[-300:]
        print(line, flush=True)
