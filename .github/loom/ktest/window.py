"""Checks a card's sliding-window attention kernels against NumPy on random activations: the kernel over the page copies of a chunk
(g_hy_win_copy, g_hy_attn_h64_w512_c) and the one that looks every key up in the paged cache (g_hy_attn_h64_w512_s1f).
usage: window.py LLM_LOOM TOOLS_DIR WORK_DIR"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

src, tools, work = Path(sys.argv[1]).read_text(), Path(sys.argv[2]), Path(sys.argv[3])
work.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(5)
HEADS, WINDOW, LAYERS, PLANE = 64, 512, 3, 1
TYPES = {"float32": "f32", "float16": "f16", "int8": "i8", "int32": "i32"}


def kernel(name):
    start = src.index(f'kernel.def export("{name}")')
    return src[start:src.index("\n}\n", src.index("\n} launch(", start) + 3) + 3]


start = src.index("func.def inline @g_kv_offset(")
text = [src[start:src.index("\n}\n", start) + 3]] + [kernel(k) for k in ("g_hy_win_copy", "g_hy_attn_h64_w512_c", "g_hy_attn_h64_w512_s1f")]


def case(tag, first, live, rows):
    """one span of `live` tokens from position `first`, padded with dead rows"""
    context = first + rows + 40
    pages = (context + 15) // 16
    pool_pages = pages + 7
    pool = pool_pages * 16
    order = rng.permutation(pool_pages)[:pages].astype(np.int32)
    origins = np.zeros(40 + pages * 4, np.int8)
    origins[32:40] = np.array([40], np.int64).view(np.int8)
    origins[40:] = order.view(np.int8)
    history = rng.normal(size=(first + live, 576)).astype(np.float16)
    arena = np.full((LAYERS * pool, 576), np.nan, np.float16)      # whatever is read past the chunk must not count
    at = PLANE * pool + order[np.arange(first + live) // 16].astype(np.int64) * 16 + np.arange(first + live) % 16
    arena[at] = history
    info = np.array([[0, first + i, 1, 0] if i < live else [-1, 0, 0, -1] for i in range(rows)], np.int32)
    q = (rng.normal(size=(rows, HEADS, 576)) * 1.6).astype(np.float16)
    sinks = rng.normal(size=HEADS).astype(np.float32) + 5
    want = np.zeros((rows, HEADS, 512), np.float16)
    for i in range(live):
        keys = history[max(0, first + i - WINDOW + 1):first + i + 1].astype(np.float64)
        s = q[i].astype(np.float64) @ keys.T / 16
        top = np.maximum(s.max(-1), sinks)[:, None]
        e = np.exp(s - top)
        want[i] = (e @ keys[:, :512]) / (e.sum(-1, keepdims=True) + np.exp(sinks[:, None] - top))
    out = [f"check.case public @{tag} {{"]
    types = {}
    for name, a in dict(info=info, origins=origins, arena=arena, q=q, sinks=sinks, want=want).items():
        np.save(work / f"{tag}_{name}.npy", a)
        types[name] = f"tensor<{'x'.join(map(str, a.shape))}x{TYPES[a.dtype.name]}>"
        out.append(f'  %{name} = check.file.read.npy path("{tag}_{name}.npy") : {types[name]}')
    n = rows // 16 + 34
    for name, shape in dict(new=(rows, HEADS, 512), old=(rows, HEADS, 512), kk=(n, 16, 576), vt=(n, 512, 16)).items():
        types[name] = f"tensor<{'x'.join(map(str, shape))}xf16>"
        out.append(f"  %{name} = check.generate.fill value(0.0) : {types[name]}")
    for name, v in dict(pages=n, rows=rows, plane=PLANE, context=context, pool=pool).items():
        types[name] = "index"
        out.append(f"  %{name} = check.literal value({v}) : index")

    def launch(k, grid, args):
        out.append(f"  kernel.launch @{k}[%{grid}]({', '.join('%' + a for a in args)}) : [index]({', '.join(types[a] for a in args)})")
    launch("g_hy_win_copy", "pages", ["pages", "rows", "plane", "context", "pool", "info", "origins", "arena", "kk", "vt"])
    launch("g_hy_attn_h64_w512_c", "rows", ["rows", "q", "info", "sinks", "kk", "vt", "new"])
    launch("g_hy_attn_h64_w512_s1f", "rows", ["rows", "plane", "context", "pool", "q", "info", "origins", "arena", "sinks", "old"])
    for name in ("old", "new"):
        out.append(f"  check.expect.approximate actual(%{name}) expected(%want) atol(0.004) rtol(0.004) nan(different) : {types[name]}, {types['want']}")
    text.append("\n".join(out + ["  check.return", "}", ""]))
    print(tag, "largest expected value", float(abs(want).max()), "rms", float(np.sqrt((want[:live].astype(np.float64) ** 2).mean())))


case("from_the_start", 0, 128, 128)
case("window_fills", 437, 180, 192)
case("page_edge", 1023, 64, 64)
case("odd_edge", 1211, 100, 128)
(work / "window.loom").write_text("\n".join(text))
if "--write-only" in sys.argv:
    sys.exit()
p = subprocess.run([tools / "loom-test", "window.loom", "--device=amdgpu"], cwd=work, capture_output=True, text=True)
try:
    for s in json.loads(p.stdout)["samples"]:
        print("PASS" if s["passed"] else "FAIL", s["case"], *[str(f.get("detail", f))[:300] for f in s.get("expectations", {}).get("failures", [])[:4]])
except ValueError:
    print(p.stdout[-2000:], p.stderr[-3000:])
sys.exit(p.returncode)
