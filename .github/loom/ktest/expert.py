"""The grouped expert kernels (gate/up and down): each variant against the first one bit for bit, then its speed.
usage: expert.py KERNEL_DIR TOOLS_DIR WORK_DIR [--compile-only]     KERNEL_DIR/*.loom: one variant of both kernels each, base.loom is the reference"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

folder, tools, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
variants = [folder / "base.loom", *(f for f in sorted(folder.glob("*.loom")) if f.stem != "base")]
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(3)
D, USED, EXPERTS = 1536, 16, 512
TYPES = {"float32": "f32", "float16": "f16", "int8": "i8", "int32": "i32"}
GU, DN = "g_moe_ggu_nvfp4_k1536", "g_moe_gdn_nvfp4_k1536"
types = {}


def save(name, a):
    np.save(work / f"{name}.npy", a)
    types[name] = f"tensor<{'x'.join(map(str, a.shape))}x{TYPES[a.dtype.name]}>"


def weights():
    b = rng.integers(0, 256, (EXPERTS * D * D // 64, 36), dtype=np.uint8)
    b[:, :4] = rng.integers(0x28, 0x40, (len(b), 4))
    return b.reshape(-1).view(np.int8)


routed = {}


def route(tag, tokens, tile):
    """random routing with uneven experts: tile info (expert, rows), row map, padded to whole tiles"""
    if tokens not in routed:
        p = rng.gamma(4.0, size=EXPERTS)
        routed[tokens] = np.stack([rng.choice(EXPERTS, USED, replace=False, p=p / p.sum()) for _ in range(tokens)]).reshape(-1)
    ids = routed[tokens]
    tiles = tokens * USED // tile + EXPERTS
    info, rows, n = np.full((tiles, 2), [-1, 0], np.int32), np.full(tiles * tile, -1, np.int32), 0
    order, at = np.argsort(ids, kind="stable"), 0
    for e, c in enumerate(np.bincount(ids, minlength=EXPERTS)):
        for j in range(0, c, tile):
            q = min(tile, c - j)
            info[n], rows[n * tile:n * tile + q] = (e, q), order[at + j:at + j + q]
            n += 1
        at += c
    save(f"{tag}_ti", info), save(f"{tag}_rm", rows)
    if tag == "test128":      # the same rows as 64-row tiles, two for each
        half = np.stack([info, info], 1)
        half[:, 0, 1], half[:, 1, 1] = np.minimum(info[:, 1], 64), np.maximum(info[:, 1] - 64, 0)
        half[half[:, :, 1] == 0] = -1, 0
        save("test64_ti", half.reshape(-1, 2)), save("test64_rm", rows)
    print(tag, f"{n} tiles, {tokens * USED / n / tile:.0%} filled")
    return tiles * tile


def case(tag, launches, fills, ints, extra=()):
    used = {a for _, _, args in launches for a in args}
    ty = dict({k: v for k, v in types.items() if k in used}, **fills)
    out = [f"check.case public @{tag} {{"] + [f'  %{n} = check.file.read.npy path("{n}.npy") : {t}' for n, t in ty.items() if n not in fills]
    out += [f"  %{n} = check.generate.fill value(0.0) : {t}" for n, t in fills.items()] + [f"  %i{v} = check.literal value({v}) : index" for v in sorted(ints)]
    ty.update({f"i{v}": "index" for v in ints})
    for k, grid, args in launches:
        out.append(f"  kernel.launch @{k}[{', '.join(f'%i{g}' for g in grid)}]({', '.join('%' + a for a in args)}) : [{', '.join(['index'] * len(grid))}]({', '.join(ty[a] for a in args)})")
    return "\n".join([*out, *extra, "  check.return", "}", ""])


def run(tool, name, text, *args):
    (work / name).write_text(text)
    return subprocess.run([tools / tool, name, *args], cwd=work, capture_output=True, text=True)


T = {"test128": 2048, "speed64": 2048, "speed128": 2048, "long64": 4096, "long128": 4096}
save("wg", weights()), save("wu", weights())
R = {tag: route(tag, t, int(tag.lstrip("abcdefghijklmnopqrstuvwxyz"))) for tag, t in T.items()}
T["test64"], R["test64"] = T["test128"], R["test128"]
for tag, t in T.items():
    save(f"{tag}_x", rng.uniform(-1, 1, (t, D)).astype(np.float16) if tag != "test64" else np.load(work / "test128_x.npy")), save(f"{tag}_s", np.ones((t, 2), np.float32))
    if "test" not in tag:
        save(f"{tag}_act", rng.uniform(-1, 1, (R[tag], D)).astype(np.float16)), save(f"{tag}_sa", np.ones((R[tag], 2), np.float32))
tile_of = lambda text: "128" if "%cTL = index.constant 128" in text else "64"


def gate(tag, name, y):
    return name, (R[tag], D), [f"i{R[tag]}", f"i{D}", f"i{D}", f"i{T[tag]}", f"{tag}_ti", f"{tag}_rm", f"{tag}_x", f"{tag}_s", "wg", "wu", y]


def down(tag, name, act, scales, y):
    return name, (R[tag], D), [f"i{R[tag]}", f"i{D}", f"i{D}", f"i{R[tag]}", f"{tag}_ti", f"{tag}_rm", act, scales, "wg", y]


ref = variants[0].read_text().replace(f"@{GU}", "@ref_gu").replace(f"@{DN}", "@ref_dn").replace(f'"{GU}"', '"ref_gu"').replace(f'"{DN}"', '"ref_dn"')
bad, n = 0, R["test128"]
a16, y32, sc = f"tensor<{n}x{D}xf16>", f"tensor<{n}x{D}xf32>", f"tensor<{n}x2xf32>"
same = {t: case("same", [gate("test64", "ref_gu", "a0"), gate("test" + t, GU, "a1"), down("test64", "ref_dn", "a0", "ones", "y0"), down("test" + t, DN, "a0", "ones", "y1")],
            dict(a0=a16, a1=a16, y0=y32, y1=y32, ones=sc), {n, D, T["test128"]},
            [f"  check.expect.approximate actual(%{a}1) expected(%{a}0) atol(0.0) rtol(0.0) nan(different) : {t}, {t}" for a, t in (("a", a16), ("y", y32))]).replace(f"%ones = check.generate.fill value(0.0)", "%ones = check.generate.fill value(1.0)") for t in ("64", "128")}
for v in variants[1:]:
    p = run("loom-benchmark" if "--compile-only" in sys.argv else "loom-test", f"{v.stem}.loom", ref + v.read_text() + "\n" + same[tile_of(v.read_text())], *(["--dry-run"] if "--compile-only" in sys.argv else ["--device=amdgpu"]))
    bad |= p.returncode
    if "--compile-only" in sys.argv:
        print(v.stem, p.returncode, p.stderr[:1500])
        continue
    try:
        for s in json.loads(p.stdout)["samples"]:
            print(v.stem, "SAME" if s["passed"] else "DIFFERENT", *[str(f.get("detail", f))[:300] for f in s.get("expectations", {}).get("failures", [])[:4]], flush=True)
    except ValueError:
        print(v.stem, p.stdout[-1500:], p.stderr[-3000:])
if "--compile-only" in sys.argv:
    sys.exit(bad)
for rnd in range(2):
    for v in variants:
        line = f"{v.stem:14}"
        for tag in ("speed" + tile_of(v.read_text()), "long" + tile_of(v.read_text())):
            n = R[tag]
            for launch, fills in ((gate(tag, GU, "y"), dict(y=f"tensor<{n}x{D}xf16>")), (down(tag, DN, f"{tag}_act", f"{tag}_sa", "y"), dict(y=f"tensor<{n}x{D}xf32>"))):
                p = run("loom-benchmark", f"b_{v.stem}.loom", v.read_text() + "\n" + case("speed", [launch], fills, {n, D, T[tag]}) + "check.benchmark<@speed> @b_speed\n", "--benchmark=@b_speed", "--device=amdgpu", "--measure=dispatch_complete",
                        "--batch-size=8", "--input-ring-count=1", "--min-time-ms=5000", "--warmup-time-ms=2000", "--max-batches=100000", "--stable-p90-to-p50-ppm=0")
                try:
                    ns = json.loads(p.stdout)["work_items"][0]["measurement"]["operation_timing_ns"]["p50"]
                    line += f" | {'gate/up' if 'gu' in launch[0] else 'down'} {T[tag]}: {ns / 1e6:7.3f} ms, {ns / 1e6 / T[tag] * 1000 * 41:6.1f} ms per 1000 tokens in 41 layers"
                except (ValueError, KeyError, IndexError):
                    line += " failed " + (p.stderr or p.stdout)[-800:]
        print(line, flush=True)
sys.exit(bad)
