"""Output projections in packed tiles: the load step's reordering against NumPy, every _tp kernel bit for bit against the kernel on plain rows, then the speed of both.
usage: tpack.py KERNEL_DIR TOOLS_DIR WORK_DIR [--compile-only]     KERNEL_DIR/kernels.loom: pairs @K, @K_tp and @g_prep_q8_0c_q8_0t"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

lib, tools, work = (Path(sys.argv[1]) / "kernels.loom").read_text(), Path(sys.argv[2]), Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
compile_only = "--compile-only" in sys.argv
rng = np.random.default_rng(3)
K, N, TILE = 16384, 3072, 128
RUN = int(re.search(r"%pair = index\.constant (\d+) : index", lib)[1])  # blocks of a row that stay together
w = np.empty((N, K // 32, 34), np.uint8)
w[..., 2:] = rng.integers(-127, 128, (N, K // 32, 32), dtype=np.int8).view(np.uint8)
w[..., :2] = rng.uniform(1e-4, 3e-3, (N, K // 32, 1)).astype(np.float16).view(np.uint8).reshape(N, K // 32, 2)
np.save(work / "w.npy", w.reshape(-1).view(np.int8))
np.save(work / "p.npy", w.reshape(N // TILE, TILE, K // 32 // RUN, RUN, 34).transpose(0, 2, 1, 3, 4).reshape(-1).copy().view(np.int8))
W = f"tensor<{w.size}xi8>"


def case(tag, n, rows, both):
    """rows: tokens; both: run the plain and the packed kernel and compare, else only kernel n"""
    base, pad = n.removesuffix("_tp"), 64 if "_xp" in n else 0
    out = [f"check.case public @{tag} {{", f"  %n = check.literal value({N}) : index", f"  %t = check.literal value({rows}) : index"]
    if "gemm" in n:
        x, scales = rng.uniform(-1, 1, (64, K + pad)).astype(np.float16), rng.uniform(.5, 2, (rows, 2)).astype(np.float32)
        np.save(work / f"{tag}_s.npy", scales)
        ty, sig, grid = [f"tensor<{rows}x{K + pad}xf16>", f"tensor<{rows}x2xf32>", W, f"tensor<{rows}x{N}xi32>"], "index, index, index", "%t, %n"
        out += [f"  %k = check.literal value({K}) : index", f'  %s = check.file.read.npy path("{tag}_s.npy") : {ty[1]}']
        args = "%t, %k, %n, %x, %s"
    else:
        x = rng.normal(size=(rows, K)).astype(np.float32)
        ty, sig, grid = [f"tensor<{rows}x{K}xf32>", W, f"tensor<{rows}x{N}xi32>"], "index, index, i32", "%n, %t"
        out.append("  %z = check.literal value(0) : i32")
        args = "%n, %t, %z, %x"
    np.save(work / f"{tag}_x.npy", np.tile(x, (rows // len(x), 1)))
    out.append(f'  %x = check.file.read.npy path("{tag}_x.npy") : {ty[0]}')
    for k, src, y in [(base, "w", "a"), (base + "_tp", "p", "b")] if both else [(n, "p" if n.endswith("_tp") else "w", "a")]:
        out += [f'  %{src} = check.file.read.npy path("{src}.npy") : {W}', f"  %{y} = check.generate.fill value(0) : {ty[-1]}",
                f"  kernel.launch @{k}[{grid}]({args}, %{src}, %{y}) : [index, index]({sig}, {', '.join(ty)})"]
    return "\n".join([*out, *([f"  check.expect.bitwise actual(%b) expected(%a) : {ty[-1]}"] if both else []), "  check.return", "}", ""])


def run(tool, name, text, *args):
    (work / name).write_text(text)
    return subprocess.run([tools / tool, name, *args], cwd=work, capture_output=True, text=True)


pairs = sorted(n for n in re.findall(r'kernel\.def export\("(\w+)"\)', lib) if f'export("{n}_tp")' in lib)
rows = lambda n: 256 if "_m256" in n else 128 if "_m128" in n else 64 if "gemm" in n else 4 if "_t4" in n else 1
pack = f"""check.case public @pack {{
  %b = check.literal value({w.size // 34}) : index
  %o = check.literal value(0) : i64
  %w = check.file.read.npy path("w.npy") : {W}
  %e = check.file.read.npy path("p.npy") : {W}
  %p = check.generate.fill value(0) : {W}
  kernel.launch @g_prep_q8_0c_q8_0t[%b](%b, %o, %p, %w) : [index](index, i64, {W}, {W})
  check.expect.bitwise actual(%p) expected(%e) : {W}
  check.return
}}
"""
p = run("loom-opt" if compile_only else "loom-test", "test.loom", lib + pack + "\n".join(case("t_" + n, n, rows(n), True) for n in pairs), *([] if compile_only else ["--device=amdgpu"]))
if compile_only:
    print(p.returncode, p.stderr[:2000])
    sys.exit(p.returncode)
bad = 1
try:
    samples = json.loads(p.stdout)["samples"]
    bad = sum(not s["passed"] for s in samples) or len(samples) != len(pairs) + 1
    for s in samples:
        print("SAME" if s["passed"] else "DIFFERENT", s["case"], *[str(f.get("detail", f))[:200] for f in s.get("expectations", {}).get("failures", [])[:1]], flush=True)
except ValueError:
    print(p.stdout[-600:], p.stderr[-2000:])
for rnd in range(3):
    for n, t in ((f"{k}{s}", t) for k, t in (("g_gemm_q8_0_store_m256_xp_h", 8192), ("g_mv_q8_0_k16384", 1), ("g_mv_q8_0_k16384_t4", 4)) for s in ("", "_tp")):
        p = run("loom-benchmark", "bench.loom", lib + case("speed", n, t, False) + "check.benchmark<@speed> @b_speed\n", "--benchmark=@b_speed", "--device=amdgpu", "--measure=dispatch_complete", "--batch-size=4",
                "--input-ring-count=1", "--min-time-ms=1000", "--warmup-time-ms=500", "--max-batches=100000", "--stable-p90-to-p50-ppm=0")
        try:
            print(f"{n:32} {t:5} rows {json.loads(p.stdout)['work_items'][0]['measurement']['operation_timing_ns']['p50'] / 1e6:8.3f} ms", flush=True)
        except (ValueError, KeyError, IndexError):
            print(n, "failed", (p.stderr or p.stdout)[-300:], flush=True)
sys.exit(bool(bad))
