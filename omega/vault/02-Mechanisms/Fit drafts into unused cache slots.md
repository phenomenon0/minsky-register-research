---
zoom_level: 2
parent: "[[Share the start of eight drafts]]"
prerequisites:
  - "[[Share the start of eight drafts]]"
children: []
sources:
  - batch
  - smoke
takeaway: "Eight short drafts fit in the spare half of an existing circular buffer."
epistemic_tier: "LIVE RTX 3090"
---

# Fit drafts into unused cache slots

Can one prompt feed eight parallel 64-token drafts without allocating a second key/value cache? Duplicating the base 545,259,520 B flat cache per branch would multiply memory cost before a single draft token is verified.

![[Fit drafts into unused cache slots.svg]]

*A 2,048-slot circular sliding-window buffer with a 1,024-token active window leaves 1,024 spare slots, letting eight 64-token drafts run in place with zero added key/value bytes while the shared prefix stays untouched.*

In Gemma-4 26B-A4B, each sliding-window layer allocates a circular ring of 2,048 positions, yet attention reads only the latest 1,024 positions. Subtracting 1,024 active positions from 2,048 allocated positions leaves 1,024 unused slack slots. Eight sibling drafts of length 64 consume 8 × 64 = 512 slots, or half of that spare semicircle, while eight drafts of length 128 fill all 1,024 spare slots.

The address map in `host/llb_gemma4_suffix_batch.h` keeps every shared prompt position below the branch root at its original index, and places step *s* of lane *i* at offset *s* + *i* × 64 beyond the root (wrapped modulo 2,048 on sliding-window rings and indexed linearly on folded global layers). Every lane applies rotary embeddings at the true logical position rather than its physical storage slot, and masks attention strictly to the shared prefix plus its own 64-slot slice. On an RTX 3090 (`compute-sanitizer` 0 errors), this layout added 0 B of key/value memory, used 8,582,488 B of non-cache scratch, matched serial decoding across 12 differential cases (420 steps, 0.0 maximum logit drift), isolated sibling token and non-finite state corruption at 0.0 drift, and promoted winning lanes across the 2,047 to 2,048 wrap boundary with 48 of 48 exact continuation steps (`g4_suffix_promote_lane`, 57.529 µs median for lane 7).

Two boundaries govern this packing. Total suffix tokens cannot exceed the 1,024-slot slack budget or push the global index past the 12,288-token context ceiling. Separately, while standalone promotion passed, the initial integrated session smoke run (`--smoke-batch` at `793ba6ce`) confirmed 0 B added cache, 1,075,200 B five-row copy size, and 0.0 abort drift, yet recorded `ok=false` with zero promoted lanes after a periodic prompt stopped all eight lanes together at step 5.

## Evidence

- [Suffix batching RTX 3090 receipt](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) and [Round 4 paired audit](../../astra_reviews/round4_final_signoff.md#L109) — engine `2607ad63:host/llb_gemma4_suffix_batch.h` and `2607ad63:tests/gemma4_suffix_batch.c` (lines 79–105, 1325–1337).
- [Integrated session smoke receipt](../../receipts/c6-silicon/unit2c-smoke/unit2c_smoke_batch_rtx3090_receipt.json) — engine `793ba6ce:tests/gemma4_minsky_session.c` (lines 1887–2250).

> **Up** · [[Share the start of eight drafts]]
> **Prerequisites** · [[Share the start of eight drafts]]
> **Built From** · [[Share the start of eight drafts]]
> **Next** · [[Turn the query and leave the keys still]]
