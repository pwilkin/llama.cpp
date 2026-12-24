# Hy4.1-flash Loom card

Put the card here: `model.json` (with `model.json.lock`), `program/`, the tokenizer, and optionally `test/`. `loom-fetch` downloads the weights from the origin that `model.json` names, so do not commit them.

Kernel tests: `test/run.sh` runs if it is executable (`$LOOM_BIN` holds the SDK tools). Otherwise every `test/*.loom` runs through `loom-test --device=amdgpu`.

Weights origin for the 4-bit build:

```json
"origins": {
  "checkpoint": {
    "kind": "hf",
    "repository": "AngelSlim/Hy4.1-flash-GGUF",
    "revision": "68a67da720ac2fe79f950a713855cbf538ee4915"
  }
}
```

`Hy4.1-flash-SPARK-4Bit.gguf` is 162.5 GB. Its experts are NVFP4 in 41 of 42 layers (Q8_0 in the other). `per_layer_token_embd` is 67 GB of that, so a 128 GB machine must read this table from disk on demand.

The DevLab Strix Halo runner has 124 GiB of RAM and a 100 GiB GTT limit. Without the table, SPARK-4Bit needs 88.7 GiB, which leaves about 11 GiB for the KV cache and scratch buffers. Q4_K_M needs 97.8 GiB, which leaves about 2 GiB.

Run it on a DevLab Strix Halo:

```sh
gh workflow run loom-card.yml -R pwilkin/llama.cpp --ref loom/hy41-flash -f run=card
```

`run=card+llama` also builds llama.cpp from this branch, runs it on the same GGUF, and compares the replies.
