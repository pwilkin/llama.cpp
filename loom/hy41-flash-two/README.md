# Hy4.1-flash SPARK-4Bit with two drafters, Loom card for Strix Halo

This card uses the same target as `loom/hy41-flash`. The checkpoint's MTP block drafts by default.
When the last two tokens also occur earlier in the text, DFly2.1 drafts the next block.
The GPU chooses the drafter before each round with `g_draft_match` and `g_draft_pick`.

Both drafters share a Q4_0 copy of the output head. Loom builds the copy at load time
and keeps 208,797,696 extra bytes for it. The verifier uses the original Q8_0 head.

## DevLab checks

- `steady` runs the original two-drafter card (`stock`) and this card (`two`) in both orders.
  The original uses a six-token match and the Q8_0 head for drafting.
  The `mtp` and `dfly` variants each use one drafter.
- `gates` checks this card against llama.cpp. The reference loads the SPARK unit scales
  from `../hy41-flash/unit-scales.gguf`. Keep that sibling card in the checkout.
- `devlab.env` gives Loom a 110 GB memory budget for a 32,768-token context.
