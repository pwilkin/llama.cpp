"""The matrix kernels of the indexer (rotary of the queries, pool scores) against NumPy, then their speed.
usage: idx.py KERNEL_DIR TOOLS_DIR WORK_DIR [--compile-only]     KERNEL_DIR/*.loom: one variant each"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

variants, tools, work = sorted(Path(sys.argv[1]).glob("*.loom")), Path(sys.argv[2]), Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
compile_only = "--compile-only" in sys.argv
rng = np.random.default_rng(5)
IH, ID, NSEL, THETA = 16, 128, 512, 1e7
TYPES = {"float32": "f32", "float16": "f16", "int32": "i32"}


def save(name, a):
    np.save(work / f"{name}.npy", a)
    return f"tensor<{'x'.join(map(str, a.shape))}x{TYPES[a.dtype.name]}>"


def rope(q, pos):
    out = q.astype(np.float64)
    ang = pos * THETA ** (-np.arange(32) / 32)
    a, b = out[:, 64::2].copy(), out[:, 65::2].copy()
    out[:, 64::2], out[:, 65::2] = a * np.cos(ang) - b * np.sin(ang), a * np.sin(ang) + b * np.cos(ang)
    return out


def inputs(tag, first, live, rows, chunks, check):
    keys = rng.normal(size=(chunks * 256, ID)).astype(np.float16)
    info = np.array([[0, first + i, 1, 0] if i < live else [-1, 0, 0, -1] for i in range(rows)], np.int32)
    q = rng.normal(size=(rows, IH, ID)).astype(np.float16)
    w = rng.normal(size=(rows, IH)).astype(np.float32)
    a = dict(info=info, q=q, w=w, keys=keys)
    if check:
        rot, want, mask = q.copy(), np.zeros((rows, chunks, 256), np.float32), np.zeros((rows, chunks, 256), np.float32)
        for i in range(live):
            own = (first + i) // 4
            if own < NSEL:
                continue
            rot[i] = rope(q[i], first + i).astype(np.float16)
            s = (np.maximum(q[i].astype(np.float64) @ keys[:own].astype(np.float64).T, 0) * w[i][:, None]).sum(0)
            want[i].reshape(-1)[:own], mask[i].reshape(-1)[:own] = s, 1
        a |= dict(rot=rot, want=want, mask=mask)
    return {f"{tag}_{k}": save(f"{tag}_{k}", v) for k, v in a.items()}


def case(tag, kernel, rows, chunks, ty, args, y, extra=(), name=None):
    need = [a for a in dict.fromkeys(args) if a in ty] + [a for a in extra if a in ty]
    out = [f"check.case public @{name or f'{tag}_{kernel[9:]}'} {{"] + [f'  %{n} = check.file.read.npy path("{n}.npy") : {ty[n]}' for n in need]
    out += [f"  %y = check.generate.fill value(0.0) : {y}", f"  %n = check.literal value({rows}) : index", f"  %ch = check.literal value({chunks}) : index"]
    t = lambda a: "index" if a in ("n", "ch") else y if a == "y" else ty[a]
    out.append(f"  kernel.launch @{kernel}[%n]({', '.join('%' + a for a in args)}) : [index]({', '.join(t(a) for a in args)})")
    return out


def run(tool, name, text, *args):
    (work / name).write_text(text)
    return subprocess.run([tools / tool, name, *args], cwd=work, capture_output=True, text=True)


tests, bad = [], 0
for tag, first, live, rows, chunks in (("edge", 2040, 60, 64, 8), ("mid", 5003, 50, 64, 8), ("far", 32000, 64, 64, 32)):
    ty = inputs(tag, first, live, rows, chunks, True)
    y = f"tensor<{rows}x{chunks}x256xf32>"
    # scores past the token's own pool are free: both sides are masked by NumPy's list of valid ones through a tolerance on the rest, so compare a masked copy
    c = case(tag, "g_hy_idx_score_m", rows, chunks, ty, ["n", "ch", f"{tag}_q", f"{tag}_w", f"{tag}_info", f"{tag}_keys", "y"], y, [f"{tag}_want", f"{tag}_mask"])
    c += [f"  %m = check.generate.fill value(0.0) : {y}", f"  %all = check.literal value({rows * chunks * 256}) : index",
          f"  kernel.launch @g_test_mask[%all](%all, %y, %{tag}_mask, %m) : [index](index, {y}, {y}, {y})",
          f"  check.expect.approximate actual(%m) expected(%{tag}_want) atol(0.05) rtol(0.001) nan(different) : {y}, {y}", "  check.return", "}", ""]
    tests.append("\n".join(c))
    r = case(tag, "g_hy_idx_rope", rows, chunks, ty, ["n", f"{tag}_info", f"{tag}_q"], y, [f"{tag}_rot"])
    r += [f"  check.expect.approximate actual(%{tag}_q) expected(%{tag}_rot) atol(0.004) rtol(0.002) nan(different) : {ty[f'{tag}_q']}, {ty[f'{tag}_rot']}", "  check.return", "}", ""]
    tests.append("\n".join(r))
MASK = """
kernel.def export("g_test_mask") @g_test_mask(%n: index) {
  %one = index.constant 1 : index
  %wg = index.constant 256 : index
  %r = index.constant 255 : index
  %a = index.add %n, %r : index
  %g = index.div %a, %wg : index
  kernel.launch.config workgroups(%g, %one, %one) workgroup_size(%wg, %one, %one) : index
} launch(%n_arg: index, %x: buffer, %mask: buffer, %y: buffer) {
  %n = index.assume %n_arg [range(%n_arg, 1, 268435456)] : index
  %z = index.constant 0 : offset
  %xv = buffer.view %x[%z] : buffer -> view<[%n]xf32>
  %mv = buffer.view %mask[%z] : buffer -> view<[%n]xf32>
  %yv = buffer.view %y[%z] : buffer -> view<[%n]xf32>
  %id = kernel.workitem.dispatch.id<x> : index
  %in = index.cmp ult, %id, %n : index
  scf.if %in {
    %i = index.assume %id [lt(%id, %n)] : index
    %m = view.load %mv[%i] : view<[%n]xf32> -> f32
    %half = scalar.constant 0.5 : f32
    %on = scalar.cmpf ogt, %m, %half : f32
    scf.if %on {
      %v = view.load %xv[%i] : view<[%n]xf32> -> f32
      view.store %v, %yv[%i] : f32, view<[%n]xf32>
    }
  }
  kernel.return
}
"""
for v in variants:
    p = run("loom-benchmark" if compile_only else "loom-test", f"{v.stem}.loom", v.read_text() + MASK + "\n".join(tests), *(["--dry-run"] if compile_only else ["--device=amdgpu"]))
    bad |= p.returncode
    if compile_only:
        print(v.stem, p.returncode, p.stderr[:3000])
        continue
    try:
        for s in json.loads(p.stdout)["samples"]:
            print(v.stem, s.get("case", s.get("name", "")), "PASS" if s["passed"] else "FAIL", *[str(f.get("detail", f))[:300] for f in s.get("expectations", {}).get("failures", [])[:3]], flush=True)
    except ValueError:
        print(v.stem, p.stdout[-1500:], p.stderr[-3000:])
if compile_only:
    sys.exit(bad)
ty = {}
for tag, first in (("first4096", 0), ("next4096", 4096)):
    ty[tag] = inputs(tag, first, 4096, 4096, 32, False)
for rnd in range(2):
    for v in variants:
        line = f"{v.stem:10}"
        for tag, t in ty.items():
            y = "tensor<4096x32x256xf32>"
            c = "\n".join([*case(tag, "g_hy_idx_score_m", 4096, 32, t, ["n", "ch", f"{tag}_q", f"{tag}_w", f"{tag}_info", f"{tag}_keys", "y"], y, name="speed"), "  check.return", "}", ""])
            p = run("loom-benchmark", f"b_{v.stem}.loom", v.read_text() + "\n" + c + "check.benchmark<@speed> @b_speed\n", "--benchmark=@b_speed", "--device=amdgpu", "--measure=dispatch_complete",
                    "--batch-size=8", "--input-ring-count=1", "--min-time-ms=3000", "--warmup-time-ms=1000", "--max-batches=100000", "--stable-p90-to-p50-ppm=0")
            try:
                line += f" | {tag} {json.loads(p.stdout)['work_items'][0]['measurement']['operation_timing_ns']['p50'] / 1e6:7.3f} ms"
            except (ValueError, KeyError, IndexError):
                line += " failed " + (p.stderr or p.stdout)[-800:]
        print(line, flush=True)
sys.exit(bad)
