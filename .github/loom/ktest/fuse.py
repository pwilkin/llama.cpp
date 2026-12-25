"""The fused attention kernel of the sliding layers (queries, attention, value projection, gate) against NumPy, then its speed next to the kernels it replaces.
usage: fuse.py KERNEL_DIR LLM_LOOM TOOLS_DIR WORK_DIR [--compile-only]     KERNEL_DIR/*.loom: one variant of @g_hy_sw_h64_w512 each
(p_*: reads %vt with a page's even positions first; cut_*: a part is left out, timing only; d_*: the attention alone, @g_hy_attn_h64_w512_d, behind the card's query kernel and before its value kernel)"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

variants, src, tools, work = sorted(Path(sys.argv[1]).glob("*.loom")), Path(sys.argv[2]).read_text(), Path(sys.argv[3]), Path(sys.argv[4])
work.mkdir(parents=True, exist_ok=True)
compile_only = "--compile-only" in sys.argv
rng = np.random.default_rng(5)
HEADS, WINDOW, NAME = 64, 512, "g_hy_sw_h64_w512"
TYPES = {"float32": "f32", "float16": "f16", "int8": "i8", "int32": "i32"}


def q8(rows, k, d):
    b = rng.integers(-127, 128, (rows, k // 32, 34), dtype=np.int8)
    b[..., :2] = rng.uniform(.5 * d, 1.5 * d, (rows, k // 32, 1)).astype(np.float16).view(np.int8)
    return b


def dense(b):
    return (b[..., 2:].astype(np.float32) * np.ascontiguousarray(b[..., :2]).view(np.float16).astype(np.float32)).reshape(b.shape[0], -1)


wkb, wvb = q8(HEADS * 512, 192, .0016), q8(HEADS * 256, 512, .001)
sinks = rng.normal(size=HEADS).astype(np.float32) + 5


def save(name, a):
    np.save(work / f"{name}.npy", a)
    return f"tensor<{'x'.join(map(str, a.shape))}x{TYPES[a.dtype.name]}>"


types = dict(wkb=save("wkb", wkb.reshape(-1)), wvb=save("wvb", wvb.reshape(-1)), sinks=save("sinks", sinks))


def inputs(tag, first, live, rows, check):
    n, base = rows // 16 + 34, max(0, first - WINDOW + 1) // 16
    history = rng.normal(size=(first + live - 16 * base, 576)).astype(np.float16)
    kk = np.zeros((n * 16, 576), np.float16)
    kk[:len(history)] = history
    info = np.array([[0, first + i, 1, 0] if i < live else [-1, 0, 0, -1] for i in range(rows)], np.int32)
    qb, gate = (rng.normal(size=(rows, HEADS, 256)).astype(np.float32) for _ in range(2))
    a = dict(info=info, qb=qb, gate=gate, kk=kk.reshape(n, 16, 576), vt=kk[:, :512].reshape(n, 16, 512).transpose(0, 2, 1))
    a["vs"] = a["vt"][:, :, [*range(0, 16, 2), *range(1, 16, 2)]]
    if check:
        q = np.einsum("thk,hrk->thr", qb[:live, :, :192], dense(wkb).reshape(HEADS, 512, 192), optimize=True)
        ang = (first + np.arange(live))[:, None] * 10000.0 ** (-2 * np.arange(32) / 64)
        x, y = qb[:live, :, 192::2], qb[:live, :, 193::2]
        c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
        rope = np.stack([x * c - y * s, x * s + y * c], -1).reshape(live, HEADS, 64)
        q = np.concatenate([q, rope], -1).astype(np.float64)
        o = np.zeros((live, HEADS, 512))
        for i in range(live):
            keys = kk[max(0, first + i - WINDOW + 1) - 16 * base:first + i + 1 - 16 * base].astype(np.float64)
            e = q[i] @ keys.T / 16
            top = np.maximum(e.max(-1), sinks)[:, None]
            e = np.exp(e - top)
            o[i] = (e @ keys[:, :512]) / (e.sum(-1, keepdims=True) + np.exp(sinks[:, None] - top))
        want = np.zeros((rows, HEADS, 256), np.float16)
        want[:live] = np.einsum("thr,hvr->thv", o, dense(wvb).reshape(HEADS, 256, 512), optimize=True) / (1 + np.exp(-gate[:live].astype(np.float64)))
        a["want"] = want
        print(tag, "largest expected value", float(abs(want).max()), "rms", float(np.sqrt((want[:live].astype(np.float64) ** 2).mean())))
    return {f"{tag}_{k}": save(f"{tag}_{k}", v) for k, v in a.items()}


def case(tag, launches, tensors, fills, ints, extra=()):
    out = [f"check.case public @{tag} {{"]
    ty = dict(tensors, **fills)
    out += [f'  %{n} = check.file.read.npy path("{n}.npy") : {t}' for n, t in tensors.items()]
    out += [f"  %{n} = check.generate.fill value(0.0) : {t}" for n, t in fills.items()]
    ty.update({f"i{v}": "index" for v in ints})
    out += [f"  %i{v} = check.literal value({v}) : index" for v in ints]
    for k, grid, args in launches:
        out.append(f"  kernel.launch @{k}[%i{grid}]({', '.join('%' + a for a in args)}) : [index]({', '.join(ty[a] for a in args)})")
    return "\n".join([*out, *extra, "  check.return", "}", ""])


def run(tool, name, text, *args):
    (work / name).write_text(text)
    return subprocess.run([tools / tool, name, *args], cwd=work, capture_output=True, text=True)


def separate(tag, rows, y):
    n, hg = f"i{rows}", f"i{HEADS * 256}"
    return [("g_hy_test_rope", rows, [n, f"{tag}_qb", f"{tag}_info", "q"]), ("g_hy_hg_q_h64", rows, [n, f"{tag}_qb", "wkb", f"{tag}_info", "q"]),
            ("g_hy_attn_h64_w512_d", rows, [n, "q", f"{tag}_info", "sinks", f"{tag}_kk", f"{tag}_vs", "acc"]), ("g_hy_hg_vof_h64", rows, [n, hg, "acc", "wvb", f"{tag}_gate", f"{tag}_info", y])]


def fused(tag, rows, y, v):
    return (NAME, rows // 32, [f"i{rows // 32}", f"i{HEADS * 256}", f"{tag}_qb", "wkb", f"{tag}_info", "sinks", f"{tag}_kk", f"{tag}_{'vs' if 'p_' in v else 'vt'}", "wvb", f"{tag}_gate", y])


def kernel(name):
    start = src.index(f'kernel.def export("{name}")')
    return src[start:src.index("\n}\n", src.index("\n} launch(", start) + 3) + 3]


ROPE = """// the rotary part of the queries, plainly (the card's kernel also writes the cache)
kernel.def export("g_hy_test_rope") @g_hy_test_rope(%tokens: index) {
  %gc1 = index.constant 64 : index
  %gc2 = index.constant 1 : index
  %gc3 = index.constant 32 : index
  %gone = index.constant 1 : index
  kernel.launch.config workgroups(%tokens, %gc1, %gc2) workgroup_size(%gc3, %gone, %gone) : index
} launch(%tokens_arg: index, %qb: buffer, %info: buffer, %q: buffer) {
  %k0 = index.constant 0 : offset
  %k1 = scalar.constant 0 : i32
  %k2 = scalar.constant -0.28782313662425574 : f32
  %k3 = scalar.constant 0.15915494309189535 : f32
  %k4 = scalar.constant 0.5 : f32
  %k5 = scalar.constant 6.283185307179586 : f32
  %k6 = index.constant 2 : index
  %k7 = index.constant 192 : index
  %k8 = index.constant 193 : index
  %k9 = index.constant 512 : index
  %k10 = index.constant 513 : index
  %tokens = index.assume %tokens_arg [range(%tokens_arg, 1, 8192)] : index
  %i1 = kernel.workgroup.id<x> : index
  %i2 = kernel.workitem.id<x> : index
  %i3 = index.assume %i1 [lt(%i1, %tokens)] : index
  %i4 = index.assume %i2 [range(%i2, 0, 31)] : index
  %i5 = kernel.workgroup.id<y> : index
  %i6 = index.assume %i5 [range(%i5, 0, 63)] : index
  %m7 = buffer.view %qb[%k0] : buffer -> view<[%tokens]x64x256xf32>
  %m8 = buffer.view %q[%k0] : buffer -> view<[%tokens]x64x576xf16>
  %m9 = buffer.view %info[%k0] : buffer -> view<[%tokens]x4xi32>
  %f10 = view.load %m9[%i3, 0] : view<[%tokens]x4xi32> -> i32
  %f11 = view.load %m9[%i3, 1] : view<[%tokens]x4xi32> -> i32
  %f12 = view.load %m9[%i3, 2] : view<[%tokens]x4xi32> -> i32
  %b13 = scalar.cmpi ne, %f12, %k1 : i32
  %f14 = scalar.maxsi %f10, %k1 : i32
  %f15 = scalar.maxsi %f11, %k1 : i32
  %f16 = scalar.assume %f14 [range(%f14, 0, 2147483646)] : i32
  %f17 = scalar.assume %f15 [range(%f15, 0, 262143)] : i32
  %i18 = index.cast %f16 : i32 to index
  %i19 = index.cast %f17 : i32 to index
  %f20 = scalar.sitofp %f17 : i32 to f32
  %f21 = index.cast %i4 : index to i32
  %f22 = scalar.sitofp %f21 : i32 to f32
  %f23 = scalar.mulf %f22, %k2 : f32
  %f24 = scalar.expf<afn> %f23 : f32
  %f25 = scalar.mulf %f20, %f24 : f32
  %f26 = scalar.fmaf %f25, %k3, %k4 : f32
  %f27 = scalar.fptosi %f26 : f32 to i32
  %f28 = scalar.sitofp %f27 : i32 to f32
  %f29 = scalar.mulf %f28, %k5 : f32
  %f30 = scalar.subf %f25, %f29 : f32
  %f31 = scalar.cosf<afn> %f30 : f32
  %f32 = scalar.sinf<afn> %f30 : f32
  %i33 = index.mul %i4, %k6 : index
  %i34 = index.add %i33, %k7 : index
  %i35 = index.assume %i34 [range(%i34, 192, 255)] : index
  %f36 = view.load %m7[%i3, %i6, %i35] : view<[%tokens]x64x256xf32> -> f32
  %i37 = index.add %i33, %k8 : index
  %i38 = index.assume %i37 [range(%i37, 192, 255)] : index
  %f39 = view.load %m7[%i3, %i6, %i38] : view<[%tokens]x64x256xf32> -> f32
  %f40 = scalar.mulf %f36, %f31 : f32
  %f41 = scalar.mulf %f39, %f32 : f32
  %f42 = scalar.subf %f40, %f41 : f32
  %f43 = scalar.mulf %f39, %f31 : f32
  %f44 = scalar.fmaf %f36, %f32, %f43 : f32
  %i45 = index.add %i33, %k9 : index
  %i46 = index.assume %i45 [range(%i45, 512, 575)] : index
  %f47 = scalar.fptrunc %f42 : f32 to f16
  view.store %f47, %m8[%i3, %i6, %i46] : f16, view<[%tokens]x64x576xf16>
  %i48 = index.add %i33, %k10 : index
  %i49 = index.assume %i48 [range(%i48, 512, 575)] : index
  %f50 = scalar.fptrunc %f44 : f32 to f16
  view.store %f50, %m8[%i3, %i6, %i49] : f16, view<[%tokens]x64x576xf16>
  kernel.return
}
"""
bad = 0
cases = [("from_the_start", 0, 128, 128), ("window_fills", 437, 180, 192), ("page_edge", 1023, 64, 64), ("odd_edge", 1211, 100, 128)]
tests = {"p_": [], "d_": [], "": []}
for tag, first, live, rows in cases:
    t = inputs(tag, first, live, rows, True)
    y = f"tensor<{rows}x{HEADS}x256xf16>"
    for kind, to in tests.items():
        to.append(case(tag, separate(tag, rows, "y") if kind == "d_" else [fused(tag, rows, "y", kind)], dict(types, **t), dict(y=y, **(dict(q=f"tensor<{rows}x{HEADS}x576xf16>", acc=f"tensor<{rows}x{HEADS}x512xf16>") if kind == "d_" else {})), sorted({rows, rows // 32, HEADS * 256}),
                          [f"  check.expect.approximate actual(%y) expected(%{tag}_want) atol(0.004) rtol(0.004) nan(different) : {y}, {t[f'{tag}_want']}"]))
for v in variants:
    text = v.read_text()
    mine = tests[v.stem[:2] if v.stem[:2] == "d_" else "p_" if "p_" in v.stem else ""]
    if v.stem.startswith("d_"):
        text = ROPE + text + kernel("g_hy_hg_q_h64") + kernel("g_hy_hg_vof_h64")
    if compile_only:
        p = run("loom-benchmark", f"{v.stem}.loom", text + "\n" + "\n".join(mine), "--dry-run")
        print(v.stem, p.returncode, p.stderr[:1500])
        bad |= p.returncode
        continue
    if v.stem.startswith("cut_"):
        continue
    p = run("loom-test", f"{v.stem}.loom", text + "\n" + "\n".join(mine), "--device=amdgpu")
    bad |= p.returncode
    try:
        for s in json.loads(p.stdout)["samples"]:
            print(v.stem, "PASS" if s["passed"] else "FAIL", s["case"], *[str(f.get("detail", f))[:300] for f in s.get("expectations", {}).get("failures", [])[:4]], flush=True)
    except ValueError:
        print(v.stem, p.stdout[-1500:], p.stderr[-3000:])

# speed: 2048 tokens with full windows
ROWS, FIRST = 2048, 3000
if not compile_only:
    t = inputs("speed", FIRST, ROWS, ROWS, False)
    y, st = f"tensor<{ROWS}x{HEADS}x256xf16>", f"tensor<{ROWS}x{HEADS}x576xf16>"

    def bench(tag, text, launch, fills, ints):
        t_ = {k: v for k, v in dict(types, **t).items() if k in launch[2]}
        p = run("loom-benchmark", f"b_{tag}.loom", text + "\n" + case("speed", [launch], t_, fills, ints) + "check.benchmark<@speed> @b_speed\n", "--benchmark=@b_speed", "--device=amdgpu", "--measure=dispatch_complete",
                "--batch-size=8", "--input-ring-count=1", "--min-time-ms=4000", "--warmup-time-ms=2000", "--max-batches=100000", "--stable-p90-to-p50-ppm=0")
        try:
            ns = json.loads(p.stdout)["work_items"][0]["measurement"]["operation_timing_ns"]["p50"]
        except (ValueError, KeyError, IndexError):
            print(tag, "failed", (p.stderr or p.stdout)[-1500:])
            return 0
        print(f"{tag:28} {ns / 1e6:7.3f} ms per {ROWS} tokens, {ns / 1e6 / ROWS * 1000 * 30:6.1f} ms per 1000 tokens in 30 layers", flush=True)
        return ns
    start = src.index("func.def inline @g_kv_offset(")
    offset = src[start:src.index("\n}\n", start) + 3]
    hg = [f"i{ROWS}"]
    old = 0
    for name, args, fills in (("g_hy_hg_q_h64", [*hg, "speed_qb", "wkb", "speed_info", "q"], dict(q=st)),
                              ("g_hy_attn_h64_w512_c", [*hg, "q", "speed_info", "sinks", "speed_kk", "speed_vt", "acc"], dict(q=st, acc=f"tensor<{ROWS}x{HEADS}x512xf16>")),
                              ("g_hy_hg_vof_h64", [*hg, f"i{HEADS * 256}", "acc", "wvb", "speed_gate", "speed_info", "y"], dict(acc=f"tensor<{ROWS}x{HEADS}x512xf16>", y=y))):
        old += bench(name, offset + kernel(name), (name, ROWS, args), fills, sorted({ROWS, HEADS * 256}))
    print(f"these three: {old / 1e6:.3f} ms (and g_hy_qr_h64)")
    for v in variants:
        if v.stem.startswith("d_"):
            bench(v.stem, v.read_text(), ("g_hy_attn_h64_w512_d", ROWS, [f"i{ROWS}", "q", "speed_info", "sinks", "speed_kk", "speed_vs", "acc"]), dict(q=st, acc=f"tensor<{ROWS}x{HEADS}x512xf16>"), [ROWS])
            continue
        bench("fused " + v.stem, v.read_text(), fused("speed", ROWS, "y", v.stem), dict(y=y), sorted({ROWS // 32, HEADS * 256}))
sys.exit(bad)
