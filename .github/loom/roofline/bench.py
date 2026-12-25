#!/usr/bin/env python3
"""Roofline of the device and of a card's prefill kernels on random data.
usage: bench.py CARD/program/llm.loom LOOM_BIN WORKDIR RESULT.json [--compile-only]
Every benchmark runs alone for several seconds (the sustained power limit counts, not the boost), with power and clock sampled."""
import glob
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

source, loom, work, result = Path(sys.argv[1]).read_text(), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
compile_only = "--compile-only" in sys.argv
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(1)
T, EXPERTS, USED = 2048, 512, 16
SECONDS = 6

PEAK = '''
kernel.def export("bw_peak") @bw_peak(%groups: index) {
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
} launch(%groups_arg: index, %x: buffer, %y: buffer) {
  %groups = index.assume %groups_arg [range(%groups_arg, 1, 65536)] : index
  %zero = index.constant 0 : offset
  %c0 = index.constant 0 : index
  %c1 = index.constant 1 : index
  %c16 = index.constant 16 : index
  %steps = index.constant STEPS : index
  %gid = kernel.workgroup.id<x> : index
  %g = index.assume %gid [lt(%gid, %groups)] : index
  %lid = kernel.workitem.id<x> : index
  %l = index.assume %lid [range(%lid, 0, 255)] : index
  %xv = buffer.view %x[%zero] : buffer -> view<8x256x16xf16>
  %z8 = vector.splatf 0.0 : vector<8xf32>
  %init = vector.fragment<init> %z8 shape [%c16, %c16] : vector<8xf32>
''' + "".join(f'''  %i{i} = index.constant {i} : index
  %r{i} = vector.load %xv[%i{i}, %l, 0] : view<8x256x16xf16> -> vector<16xf16>
  %f{i} = vector.fragment<{"lhs" if i < 4 else "rhs"}> %r{i} shape [%c16, %c16] : vector<16xf16>
''' for i in range(8)) + "  " + ", ".join(f"%o{i}" for i in range(16)) + " = scf.for %s = [%c0 to %steps step %c1](" + ", ".join(f"%a{i} = %init : vector<8xf32>" for i in range(16)) + ") -> (" + ", ".join(["vector<8xf32>"] * 16) + ") {\n" + "".join(
    f"    %n{i} = vector.mma %f{i // 4}, %f{4 + i % 4}, %a{i} : vector<16xf16>, vector<16xf16>, vector<8xf32>\n" for i in range(16)) + "    scf.yield " + ", ".join(f"%n{i}" for i in range(16)) + " : " + ", ".join(["vector<8xf32>"] * 16) + '''
  }
''' + "".join(f"  %s{i} = vector.addf {'%o0' if i == 1 else f'%s{i - 1}'}, %o{i} : vector<8xf32>\n" for i in range(1, 16)) + '''  %yv = buffer.view %y[%zero] : buffer -> view<[%groups]x256x8xf32>
  vector.store %s15, %yv[%g, %l, 0] : vector<8xf32>, view<[%groups]x256x8xf32>
  kernel.return
}
'''


def stream(name, read, write):
    """64 KiB per workgroup: read only (one f32 written per 256 bytes), write only, or copy"""
    body = "".join(f"  %j{i} = index.constant {16 * i} : index\n" for i in range(4))
    if read:
        body += "".join(f"  %v{i} = vector.load %xv[%g, %l, %j{i}] : view<[%groups]x256x64xf32> -> vector<16xf32>\n" for i in range(4))
    if read and write:
        body += "".join(f"  vector.store %v{i}, %yv[%g, %l, %j{i}] : vector<16xf32>, view<[%groups]x256x64xf32>\n" for i in range(4))
    elif write:
        body += "  %one = vector.splatf 1.0 : vector<16xf32>\n" + "".join(f"  vector.store %one, %yv[%g, %l, %j{i}] : vector<16xf32>, view<[%groups]x256x64xf32>\n" for i in range(4))
    else:
        body += "".join(f"  %d{i} = vector.dotf<reassoc|contract> %v{i}, %v{i}, {'%zf' if i == 0 else f'%d{i - 1}'} : vector<16xf32>, vector<16xf32>, f32\n" for i in range(4))
        body += "  view.store %d3, %yr[%g, %l] : f32, view<[%groups]x256xf32>\n"
    views = ("  %xv = buffer.view %x[%zero] : buffer -> view<[%groups]x256x64xf32>\n" if read else "") + ("  %yv = buffer.view %y[%zero] : buffer -> view<[%groups]x256x64xf32>\n" if write else "  %yr = buffer.view %y[%zero] : buffer -> view<[%groups]x256xf32>\n  %zf = scalar.constant 0.0 : f32\n")
    return f'''
kernel.def export("{name}") @{name}(%groups: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%groups_arg: index, {"%x: buffer, " if read else ""}%y: buffer) {{
  %groups = index.assume %groups_arg [range(%groups_arg, 1, 65536)] : index
  %zero = index.constant 0 : offset
  %gid = kernel.workgroup.id<x> : index
  %g = index.assume %gid [lt(%gid, %groups)] : index
  %lid = kernel.workitem.id<x> : index
  %l = index.assume %lid [range(%lid, 0, 255)] : index
{views}{body}  kernel.return
}}
'''


def kernel(name):
    return re.search(r"^kernel\.def[^@]*@" + name + r"\(.*?^\}\n(?=\n|//|[a-z])", source, re.S | re.M)[0]


text, cases, saved = [], [], {}
NP = {"float32": "f32", "float16": "f16", "int8": "i8", "int32": "i32"}


def data(name, make):
    if name not in saved:
        a = make()
        np.save(work / f"{name}.npy", a)
        saved[name] = f"tensor<{'x'.join(map(str, a.shape))}x{NP[a.dtype.name]}>"
    return ("file", name)


def case(tag, name, grid, ints, buffers, flops=0, touched=0, batch=1, **info):
    lines, args, types = [f"check.case public @{tag} {{"], [], []
    for i, v in enumerate([*grid, *ints]):
        lines.append(f"  %i{i} = check.literal value({v}) : index")
    for i, b in enumerate(buffers):
        if b[0] == "file":
            t = saved[b[1]]
            lines.append(f'  %b{i} = check.file.read.npy path("{b[1]}.npy") : {t}')
        else:
            t = b[1]
            lines.append(f"  %b{i} = check.generate.fill value({'0.0' if t.rstrip('>').endswith(('f32', 'f16')) else '0'}) : {t}")
        args.append(f"%b{i}")
        types.append(t)
    n = len(grid)
    lines.append(f"  kernel.launch @{name}[{', '.join(f'%i{i}' for i in range(n))}]({', '.join([f'%i{n + i}' for i in range(len(ints))] + args)}) : [{', '.join(['index'] * n)}]({', '.join(['index'] * len(ints) + types)})")
    text.append("\n".join([*lines, "  check.return", "}", f"check.benchmark<@{tag}> @b_{tag}", ""]))
    cases.append(dict(tag=tag, kernel=name, flops=flops, bytes=touched, batch=batch, **info))


STEPS, GROUPS = 256, 2560
x = data("peak_x", lambda: rng.uniform(-1, 1, (8, 256, 16)).astype(np.float16))
case("wmma_peak", "bw_peak", [GROUPS], [GROUPS], [x, ("fill", f"tensor<{GROUPS}x256x8xf32>")], flops=GROUPS * 8 * STEPS * 16 * 8192, batch=8)
big = 16384      # x 64 KiB = 1 GiB
case("read", "bw_read", [big], [big], [("fill", f"tensor<{big}x256x64xf32>"), ("fill", f"tensor<{big}x256xf32>")], touched=big * 65536 + big * 1024, batch=8)
case("write", "bw_write", [big], [big], [("fill", f"tensor<{big}x256x64xf32>")], touched=big * 65536, batch=8)
case("copy", "bw_copy", [big // 2], [big // 2], [("fill", f"tensor<{big // 2}x256x64xf32>"), ("fill", f"tensor<{big // 2}x256x64xf32>")], touched=big * 65536, batch=8)


def q8(k, n):
    """random Q8_0 rows: blocks of an f16 scale and 32 int8"""
    b = rng.integers(-127, 128, (n, k // 32, 34), dtype=np.int8)
    b[..., :2] = rng.uniform(.0005, .002, (n, k // 32, 1)).astype(np.float16).view(np.int8)
    return b.reshape(-1)


ones = data("scales", lambda: np.ones((T, 2), np.float32))
for k, n in ((3072, 16384), (16384, 3072), (1024, 16384), (1536, 3072), (3072, 1536), (8192, 3072)):
    case(f"dense_{k}_{n}", "g_gemm_q8_0_store_m256", [T, n], [T, k, n],
         [data(f"x{k}", lambda: rng.uniform(-1, 1, (T, k)).astype(np.float16)), ones, data(f"w{k}_{n}", lambda: q8(k, n)), ("fill", f"tensor<{T}x{n}xf32>")],
         flops=2 * T * k * n, touched=T * k * 2 + k * n * 34 // 32 + T * n * 4, batch=max(1, 2 ** 28 // (k * n * 4)))
case("dense_swiglu_3072_1536", "g_gemm_q8_0_swiglu_m256", [T, 1536], [T, 3072, 1536],
     [data("x3072", None), ones, data("w3072_1536", None), data("w3072_1536b", lambda: q8(3072, 1536)), ("fill", f"tensor<{T}x1536xf32>")], flops=4 * T * 3072 * 1536, touched=T * 3072 * 2 + 2 * 3072 * 1536 * 34 // 32 + T * 1536 * 4, batch=16)

# experts: 64-row tiles, from routing where every expert gets the same number of rows (full tiles) and from random routing
L, F = 1536, 1536
TILES = T * USED // 64 + EXPERTS
ROWS = TILES * 64


def nvfp4():
    b = rng.integers(0, 256, (EXPERTS * L * F // 64, 36), dtype=np.uint8)
    b[:, :4] = rng.integers(0x28, 0x40, (len(b), 4))
    return b.reshape(-1).view(np.int8)


def tiles(ids):
    info, rows, tile = np.full((TILES, 2), [-1, 0], np.int32), np.full(ROWS, -1, np.int32), 0
    order = np.argsort(ids.reshape(-1), kind="stable")
    counts = np.bincount(ids.reshape(-1), minlength=EXPERTS)
    at = 0
    for e, c in enumerate(counts):
        for j in range(0, c, 64):
            q = min(64, c - j)
            info[tile] = e, q
            rows[tile * 64:tile * 64 + q] = order[at + j:at + j + q]
            tile += 1
        at += c
    return info, rows, tile


full = (np.arange(T)[:, None] * USED + np.arange(USED)) % EXPERTS
even = np.stack([rng.permutation(EXPERTS)[:USED] for _ in range(T)])
for route, ids in (("full", full), ("random", even)):
    info, rows, used = tiles(ids)
    ti, rm = data(f"ti_{route}", lambda: info), data(f"rm_{route}", lambda: rows)
    fill = T * USED / (used * 64)
    touched = used * 64 * F * 2
    case(f"expert_gate_up_{route}", "g_moe_ggu_nvfp4_k1536", [ROWS, F], [ROWS, L, F, T],
         [ti, rm, data("x1536", None), ones, data("wg", nvfp4), data("wu", nvfp4), ("fill", f"tensor<{ROWS}x{F}xf16>")], flops=2 * 2 * T * USED * L * F, touched=touched + 2 * EXPERTS * L * F * 9 // 16 + T * L * 2, tiles=used, filled=fill)
    case(f"expert_down_{route}", "g_moe_gdn_nvfp4_k1536", [ROWS, L], [ROWS, F, L, ROWS],
         [ti, rm, data("act", lambda: rng.uniform(-1, 1, (ROWS, F)).astype(np.float16)), ones, data("wg", None), ("fill", f"tensor<{ROWS}x{L}xf32>")], flops=2 * T * USED * L * F, touched=touched * 3 + EXPERTS * L * F * 9 // 16, tiles=used, filled=fill)

used = {c["kernel"] for c in cases}
kernels = [PEAK.replace("STEPS", str(STEPS)), stream("bw_read", True, False), stream("bw_write", False, True), stream("bw_copy", True, True)] + [kernel(k) for k in sorted(used) if k.startswith("g_")]
(work / "bench.loom").write_text("".join(kernels) + "\n" + "\n".join(text))
if compile_only:
    p = subprocess.run([loom / "loom-compile", work / "bench.loom", *[f"--root=@{k}" for k in sorted(used)], "--target=amdgpu:gfx1151", "--format=amdgpu-hsaco", f"--output={work / 'bench.hsaco'}"], capture_output=True, text=True)
    print("\n".join(x[:400] for x in (p.stdout + p.stderr).split("\n") if not x.startswith("{"))[:6000], "compiled" if p.returncode == 0 else "FAILED")
    p2 = subprocess.run([loom / "loom-benchmark", work / "bench.loom", "--dry-run"], capture_output=True, text=True)
    print(p2.returncode, (p2.stderr or "")[:3000], len(p2.stdout))
    sys.exit(p.returncode or p2.returncode)

samples, stop = [], threading.Event()


def sample():
    power, clock = (next(iter(glob.glob(f"/sys/class/drm/card*/device/hwmon/hwmon*/{f}")), None) for f in ("power1_input", "freq1_input"))
    power = power or next(iter(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_average")), None)
    while not stop.wait(.1):
        try:
            samples.append((time.time(), int(Path(power).read_text()) / 1e6 if power else None, int(Path(clock).read_text()) / 1e9 if clock else None))
        except OSError:
            pass


threading.Thread(target=sample, daemon=True).start()
out = []
for c in cases:
    start = time.time()
    p = subprocess.run([loom / "loom-benchmark", work / "bench.loom", f"--benchmark=@b_{c['tag']}", "--device=amdgpu", "--measure=dispatch_complete", f"--batch-size={c['batch']}", "--input-ring-count=1",
                        f"--min-time-ms={SECONDS * 1000}", "--warmup-time-ms=2000", "--max-batches=100000", "--stable-p90-to-p50-ppm=0"], capture_output=True, text=True)
    (work / f"{c['tag']}.json").write_text(p.stdout)
    try:
        item = json.loads(p.stdout)["work_items"][0]
        c["ns"] = item["measurement"]["operation_timing_ns"]["p50"]
    except (ValueError, KeyError, IndexError):
        c["error"] = (p.stderr or p.stdout)[-1500:]
    late = [s for s in samples if s[0] > time.time() - SECONDS * .7]
    for i, key in ((1, "watt"), (2, "ghz")):
        v = [s[i] for s in late if s[i] is not None]
        c[key] = sum(v) / len(v) if v else None
    out.append(c)
    ns = c.get("ns")
    print(c["tag"], c.get("error") or f"{ns / 1e6:.3f} ms  {c['flops'] / ns / 1e3:.1f} TFLOP/s  {c['bytes'] / ns:.0f} GB/s  {c['watt'] or 0:.0f} W  {c['ghz'] or 0:.2f} GHz  {time.time() - start:.0f} s", f"tiles {c['filled']:.0%} filled" if "filled" in c else "", flush=True)
stop.set()
result.write_text(json.dumps(out, indent=1))
sys.exit(any("error" in c for c in out))
