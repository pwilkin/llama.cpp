"""The fused attention kernel of the sliding layers (queries, attention, value projection, gate) against NumPy, then its speed next to the kernels it replaces.
usage: fuse.py KERNEL_DIR LLM_LOOM TOOLS_DIR WORK_DIR [--compile-only]     KERNEL_DIR/*.loom: one variant of @g_hy_sw_h64_w512 each
(p_*: reads %vt with a page's even positions first; cut_*: a part is left out, timing only)"""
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


def fused(tag, rows, y, v):
    return (NAME, rows // 32, [f"i{rows // 32}", f"i{HEADS * 256}", f"{tag}_qb", "wkb", f"{tag}_info", "sinks", f"{tag}_kk", f"{tag}_{'vs' if 'p_' in v else 'vt'}", "wvb", f"{tag}_gate", y])


bad = 0
cases = [("from_the_start", 0, 128, 128), ("window_fills", 437, 180, 192), ("page_edge", 1023, 64, 64), ("odd_edge", 1211, 100, 128)]
tests = {"p_": [], "": []}
for tag, first, live, rows in cases:
    t = inputs(tag, first, live, rows, True)
    y = f"tensor<{rows}x{HEADS}x256xf16>"
    for kind, to in tests.items():
        to.append(case(tag, [fused(tag, rows, "y", kind)], dict(types, **t), dict(y=y), sorted({rows // 32, HEADS * 256}),
                          [f"  check.expect.approximate actual(%y) expected(%{tag}_want) atol(0.004) rtol(0.004) nan(different) : {y}, {t[f'{tag}_want']}"]))
for v in variants:
    text = v.read_text()
    mine = tests["p_" if "p_" in v.stem else ""]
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

    def kernel(name):
        start = src.index(f'kernel.def export("{name}")')
        return src[start:src.index("\n}\n", src.index("\n} launch(", start) + 3) + 3]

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
    # reads and writes over small footprints: does the 32 MB cache take them?
    for mb in (1, 4, 12, 24, 48, 256):
        for op in ("read", "write"):
            reps, groups = 256 // mb, mb * 16
            vt_ = f"view<{groups}x256x64xf32>"
            body = "".join(f"  %j{i} = index.constant {16 * i} : index\n" for i in range(4))
            if op == "read":
                body += "".join(f"  %v{i} = vector.load %xv[%h, %l, %j{i}] : {vt_} -> vector<16xf32>\n" for i in range(4)) + "  %zf = scalar.constant 0.0 : f32\n"
                body += "".join(f"  %d{i} = vector.dotf<reassoc|contract> %v{i}, %v{i}, {'%zf' if i == 0 else f'%d{i - 1}'} : vector<16xf32>, vector<16xf32>, f32\n" for i in range(4))
                body += "  %inf = scalar.constant 1.0e30 : f32\n  %odd = scalar.cmpf ogt, %d3, %inf : f32\n  scf.if %odd {\n    view.store %d3, %xv[%h, %l, %j0] : f32, " + vt_ + "\n  }\n"
            else:
                body += "  %one = vector.splatf 1.0 : vector<16xf32>\n" + "".join(f"  vector.store %one, %xv[%h, %l, %j{i}] : vector<16xf32>, {vt_}\n" for i in range(4))
            text = f"""kernel.def export("small") @small(%groups: index) {{
  %c1 = index.constant 1 : index
  %c256 = index.constant 256 : index
  kernel.launch.config workgroups(%groups, %c1, %c1) workgroup_size(%c256, %c1, %c1) : index
}} launch(%groups_arg: index, %x: buffer) {{
  %zero = index.constant 0 : offset
  %n = index.constant {groups} : index
  %gid = kernel.workgroup.id<x> : index
  %h0 = index.rem %gid, %n : index
  %h = index.assume %h0 [range(%h0, 0, {groups - 1})] : index
  %lid = kernel.workitem.id<x> : index
  %l = index.assume %lid [range(%lid, 0, 255)] : index
  %xv = buffer.view %x[%zero] : buffer -> {vt_}
{body}  kernel.return
}}
"""
            total = groups * reps
            p = run("loom-benchmark", "small.loom", text + case("speed", [("small", total, [f"i{total}", "x"])], {}, dict(x=f"tensor<{groups}x256x64xf32>"), [total]) + "check.benchmark<@speed> @b_speed\n", "--benchmark=@b_speed", "--device=amdgpu",
                    "--measure=dispatch_complete", "--batch-size=16", "--input-ring-count=1", "--min-time-ms=1000", "--warmup-time-ms=300", "--max-batches=100000", "--stable-p90-to-p50-ppm=0")
            try:
                print(f"{op:5} {mb:4} MB: {total * 65536 / json.loads(p.stdout)['work_items'][0]['measurement']['operation_timing_ns']['p50']:.0f} GB/s", flush=True)
            except (ValueError, KeyError, IndexError):
                print(op, mb, "failed", (p.stderr or p.stdout)[-1200:])
    print(f"these three: {old / 1e6:.3f} ms (and g_hy_qr_h64)")
    for v in variants:
        bench("fused " + v.stem, v.read_text(), fused("speed", ROWS, "y", v.stem), dict(y=y), sorted({ROWS // 32, HEADS * 256}))
sys.exit(bad)
