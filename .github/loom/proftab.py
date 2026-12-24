"""Per-kernel table of a loom-serve dispatch profile. usage: proftab.py LOG [TOKENS] [ROWS]"""
import re, sys
n = float(sys.argv[2]) if len(sys.argv) > 2 else 1; R = {}
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"dispatch (\S+)\s+count=(\d+) total=([\d.]+) (\w+) avg", l)
    if m: c, t = R.get(m[1], (0, 0)); R[m[1]] = (c + int(m[2]), t + float(m[3]) * dict(ns=1e-6, us=1e-3, ms=1, s=1e3)[m[4]])
T = sum(t for _, t in R.values()); print(f"total {T:.1f} ms, {T / n:.3f} ms/token")
for k, (c, t) in sorted(R.items(), key=lambda a: -a[1][1])[:int(sys.argv[3]) if len(sys.argv) > 3 else 25]: print(f"{t / n * 1e3:9.1f} us/token {100 * t / T:5.1f}% {c:7d} x {1e3 * t / c:8.1f} us  {k}")
