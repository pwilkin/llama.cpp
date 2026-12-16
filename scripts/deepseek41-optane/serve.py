"""Supervise the single-slot, mixed-GPU DeepSeek server on this workstation."""

import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
MODEL = Path("/mnt/optane/DeepSeek-V4.1-Flash-1214/Q2_K-Fast/"
             "DeepSeek-V4.1-Flash-1214-GSQ-RCO-Q2_K-Fast-00001-of-00007.gguf")
HOST_MIB = 94 * 1024
PORT = 8080
COMMAND = [
    ROOT / "bin/llama-server", "-m", MODEL, "--alias", "DeepSeek-V4.1-Flash-1214",
    "--host", "127.0.0.1", "--port", str(PORT), "-np", "1", "--jinja",
    "-c", "262144", "-b", "4096", "-ub", "1024", "--cache-ram", "2048", "-ctxcp", "4", "--min-checkpoint-depth", "16384",
    "-dev", "ROCm0,CUDA0", "-ts", "96,4", "-ngl", "99",
    # Overrides use first-match order. Place the CUDA layers before the CPU expert fallback.
    "-ot", r"blk\.(37|38|39)\.ffn_.*_exps=CUDA0,output.weight=ROCm0",
    "-cmoe", "-lm", "none", "-lzm", "on", "-fa", "on", "-t", "8", "-tb", "16",
    "--moe-cache-mib", "14720", "--moe-cache-host-mib", str(HOST_MIB),
    "--no-warmup", "-fit", "off",
]


def memory():
    fields = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemAvailable", "SwapTotal", "SwapFree"):
            fields[key] = int(value.split()[0]) // 1024
    return fields["MemAvailable"], fields["SwapTotal"], fields["SwapFree"]


def ready():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=0.25) as response:
            return response.status == 200
    except OSError:
        return False


def main():
    if not MODEL.is_file():
        raise SystemExit(f"Missing model {MODEL}")
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", PORT))

    vram, = (p for p in Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")
             if (p.parent / "vendor").read_text().strip() == "0x1002")
    cuda_free = int(subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
    ]))
    amd_used = int(vram.read_text()) // 2**20
    if cuda_free < 14500 or amd_used > 2800:
        raise SystemExit(f"GPU memory check failed. AMD uses {amd_used} MiB (limit 2800), "
                         f"CUDA has {cuda_free} MiB free (need 14500)")

    # Pinned experts cannot be reclaimed. Keep room for the desktop and stop only our own server.
    available, total, initial = memory()
    if available < HOST_MIB + 14 * 1024 or (total and initial < 300):
        raise SystemExit(f"Insufficient RAM or swap headroom ({available} MiB available, {initial} MiB swap free)")
    env = dict(os.environ, LLAMA_DSV41_OPTANE="1", LLAMA_MOE_CACHE_DIRECT_IO="1",
               LLAMA_MOE_CACHE_PRELOAD=str(ROOT / "experts.txt"),
               LD_LIBRARY_PATH=os.pathsep.join(filter(None, (str(ROOT / "bin"), os.getenv("LD_LIBRARY_PATH")))))
    notify = env.pop("NOTIFY_SOCKET")
    if notify.startswith("@"):
        notify = "\0" + notify[1:]
    with subprocess.Popen(COMMAND, env=env) as server:
        # KillMode=mixed sends SIGTERM to the supervisor. Wait for the server to release its buffers.
        signal.signal(signal.SIGTERM, lambda *_: server.terminate())
        try:
            while server.poll() is None:
                available, total, free = memory()
                used = int(vram.read_text()) // 2**20
                if used > 31000 or available < 12 * 1024 or (total and (free < 300 or (notify and initial - free > 40))):
                    raise SystemExit(f"Memory guard stopped server. AMD {used} MiB, RAM available {available} MiB, "
                                     f"swap free {free} MiB (started at {initial} MiB)")
                if notify and ready():
                    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                        sock.sendto(b"READY=1", notify)
                    notify = None
                time.sleep(0.25)
        finally:
            if server.poll() is None:
                server.kill()
        return server.returncode


if __name__ == "__main__":
    raise SystemExit(main())
