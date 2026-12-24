# Hy4.1-flash SPARK-4Bit with DFly2.1 drafting, Loom card for Strix Halo

The same target as `loom/hy41-flash`, but drafts come from the checkpoint's own DFly2.1 block drafter instead of its MTP block.
One pass over a block of `draft_depth` rows proposes every draft. The drafter has no cache of its own: each of its 5 layers attends the cache
of a target layer (25, 29, 33, 37, 41), at the positions that layer's indexer selected. Greedy output does not depend on the drafter.

- `prepare.sh` makes the drafter's parameter file (0.9 GB, Q8_0) from `tencent/Hy4.1-flash-INT4`. The file in the lock is the one `dfly_gguf.py` writes.
- The drafter's `lm_head` is the target's head rounded to FP8, so the card reads the target's.
