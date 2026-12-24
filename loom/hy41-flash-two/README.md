# Hy4.1-flash SPARK-4Bit with two drafters, Loom card for Strix Halo

The same target as `loom/hy41-flash`. The checkpoint's MTP block drafts by default. When the last 6 tokens already occur earlier in the
text, its DFly2.1 block drafter takes over, because it accepts more drafts in replies that repeat text. The device decides this before every
round of drafts (`g_draft_match`, `g_draft_pick`), so the server needs no change. Greedy output does not depend on the drafter.

- `variants/mtp` and `variants/dfly` are the same build with one drafter, for comparison.
- `prepare.sh` and `dfly_gguf.py` are the ones of `loom/hy41-flash-dfly`.
- It needs about 1 GB more memory than `loom/hy41-flash`.
