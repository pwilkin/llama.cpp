# Hy4.1-flash Loom card

Put the card here: `model.json` (with `model.json.lock`), `program/`, the tokenizer, and optionally `test/`. `loom-fetch` downloads the weights from the origin that `model.json` names, so do not commit them.

Kernel tests: `test/run.sh` runs if it is executable (`$LOOM_BIN` holds the SDK tools). Otherwise every `test/*.loom` runs through `loom-test --device=amdgpu`.

Weights origin:

```json
"origins": {
  "checkpoint": {
    "kind": "hf",
    "repository": "AngelSlim/Hy4.1-flash-GGUF",
    "revision": "68a67da720ac2fe79f950a713855cbf538ee4915"
  }
}
```

The card uses `Hy4.1-flash-Q4_K_M` (two shards, 168.3 GB). The second shard is only `per_layer_token_embd` (63.4 GB), and a 128 GB machine must read this table from disk on demand.

The DevLab Strix Halo runner has 124 GiB of RAM and a 100 GiB GTT limit. The first shard needs 97.8 GiB, and 7.0 GiB of that is the MTP layer (`blk.42`, BF16). Without MTP the weights need 90.8 GiB, which leaves about 9 GiB for the KV cache and scratch buffers.

Run it on a DevLab Strix Halo:

```sh
gh workflow run loom-card.yml -R pwilkin/llama.cpp --ref loom/hy41-flash -f run=card
```

`run=card+llama` also builds llama.cpp from this branch, runs it on the same GGUF, and compares the replies.
