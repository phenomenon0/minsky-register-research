---
zoom_level: 2
parent: "[[Share the start of eight drafts]]"
prerequisites:
  - "[[Fit drafts into unused cache slots]]"
children:
  - "[[Why moving text differs from deleting it]]"
sources:
  - turn
takeaway: "Two readers can look at differently shifted passages without rewriting the saved keys."
epistemic_tier: "LIVE RTX 3090"
---

# Turn the query and leave the keys still

Suppose two sibling readers reuse the same cached passage, but one places that passage 24 tokens later in its draft and the other places it 96 tokens later. Rewriting the saved keys in place for the first reader would corrupt the coordinates seen by the second.

![[Turn the query and leave the keys still.svg]]

*Counter-rotating each reader's incoming query by its negative position shift reproduces the exact rotary attention score of physically shifted keys while writing zero bytes to the saved key slab.*

Rotary position embeddings act as planar rotations whose dot product depends only on the angle difference between query and key. Instead of rotating every cached key vector forward by +24 or +96 positions in memory, `host/llb_kv_view.h` and `host/llb_gemma4_join_hogwild.h` rotate each incoming query vector backward by -24 or -96 before taking the inner product. The saved key slab never moves, so two views with different shifts can read the same memory concurrently.

In the live RTX 3090 verification harness (`ef188c83:tests/test_gemma4_join_hogwild.c`, `compute-sanitizer` 0 errors), two concurrent shifted views (+24 and +96) attended over 1,572,864 B of seeded non-zero Gemma-4 layer-0 keys using 2,952 B of view-descriptor scratch and 0 B of extra key/value storage. All 1,572,864 key bytes stayed bit-identical after execution, and the maximum output difference against physically rebased reference keys was 2.421439 × 10⁻⁸ (compared with errors of 7.331 × 10⁻² and 5.123 × 10⁻² when the query counter-rotation was omitted).

Two strict limits prevent overclaiming this measurement. First, the 10.240 µs median runtime in the receipt timed two-view flash decoding on a single layer excluding final reduction, whereas the 55.296 µs physical rebase benchmark rewrote three 64-token fragments (192 tokens) across 25 sliding-window layers; because those timers enclose different work, their ratio does not measure an end-to-end join speedup. Second, counter-rotating a query is exact only when an entire contiguous span shifts rigidly. Deleting tokens inside an earlier passage alters causal interactions already baked into later hidden states, which a pure coordinate rotation cannot erase.

## Evidence

- [Live inverse query rotation RTX 3090 receipt](../../receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json) and [Round 4 scope audit](../../astra_reviews/round4_final_signoff.md#L253) — engine `ef188c83:tests/test_gemma4_join_hogwild.c` (lines 1314–1463), `ef188c83:host/llb_gemma4_join_hogwild.h` (lines 579–607), and `8cc5f3bc:host/llb_kv_view.h`.

## Zoom in

- [[Why moving text differs from deleting it]]

> **Up** · [[Share the start of eight drafts]]
> **Prerequisites** · [[Fit drafts into unused cache slots]]
> **Built From** · [[Why moving text differs from deleting it]]
> **Next** · [[Check that a probe leaves the draft intact]]
