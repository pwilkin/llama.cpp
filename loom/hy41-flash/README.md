# Hy4.1-flash Loom card (Strix Halo)

A Loom port of Hy4.1-flash for gfx1151 with 128 GB. It is work in progress: this build has not passed the release gates yet.

| | `loom/hy41-flash` | `loom/hy4-flash` |
|---|---|---|
| Weights | `AngelSlim/Hy4.1-flash-GGUF`, `Hy4.1-flash-SPARK-4Bit.gguf` | `AngelSlim/Hy4-flash-GGUF`, `Hy4-flash-SPARK-4Bit-Fast.gguf` |
| Experts | NVFP4 | NVFP4 |
| Other matrices of the trunk | Q8_0 | NVFP4 |
| MTP block | Q8_0 | Q8_0 |
| Weights in GPU memory | 88.7 GiB | 86.0 GiB |
| Context / KV pool | 32768 / 40960 | 65536 / 73728 |

`loom/hy4-flash` is the package the port was developed with, and serves as the baseline. Hy4.1 has no `SPARK-4Bit-Fast` file yet, so its card was regenerated for the layout of `SPARK-4Bit`.

The engram table (62.7 GiB, Q8_0) stays on disk, and its rows are read on demand. `parameter/*-engram-map.gguf` holds the token map, which the GGUF only has as metadata. `unit-scales.gguf` is for llama.cpp only: it requires a `.scale` tensor for every NVFP4 weight, and the SPARK files have none.

`loom-fetch` downloads the weights from the origin in `model.json`, so do not commit them. `devlab.env` holds the settings of the DevLab run.

```sh
gh workflow run loom-card.yml -R pwilkin/llama.cpp --ref loom/hy41-flash -f run=card
gh workflow run loom-card.yml -R pwilkin/llama.cpp --ref loom/hy41-flash -f run=card -f card=loom/hy4-flash
```

`run=card+llama` also builds llama.cpp from this branch, runs it on the same GGUF, and compares the replies.

Kernel tests: `test/run.sh` runs if it is executable (`$LOOM_BIN` holds the SDK tools). Otherwise every `test/*.loom` runs through `loom-test --device=amdgpu`.
