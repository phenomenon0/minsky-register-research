---
zoom_level: 1
parent: "[[Atlas]]"
prerequisites:
  - "[[Atlas]]"
children:
  - "[[Replay only the accepted steps]]"
sources:
  - save
takeaway: "Qwen can test seven tokens while keeping the original memory intact."
epistemic_tier: "LIVE RTX 3090"
---

# Keep a safe way back

What does speculative undo cost when every token overwrites a dense recurrent memory matrix in place instead of appending a new row to an attention cache? In `Qwen3.5-9B`, 24 Gated DeltaNet layers maintain a 48.000 MiB recurrent state (50,331,648 B), so rejecting part of a seven-token draft requires either saving bulky full-matrix snapshots ahead of time or keeping the base matrix untouched until acceptance is known.

![[Keep a safe way back.svg]]

*Instead of holding six extra 48.0 MiB snapshot copies (288.0 MiB), deferred replay leaves the 48.0 MiB base state `S0` read-only and stores a 3.96 MiB seven-step update log plus an 8.25 MiB convolution coil (12.21 MiB total recovery storage).*

## Worked example

Maintaining a snapshot ring for a seven-token draft (`M = 7`) allocates six additional 48.000 MiB recurrent copies beyond the committed base state `S0`, consuming 301,989,888 B (288.000 MiB). Deferred recurrent commit (`host/llb_qwen_gdn_deferred.cuh` at `2a7bbdf4`) evolves provisional values in registers while keeping `S0` read-only in global memory and writing a compact per-step update log of `7 x 592,896 B = 4,150,272 B` (3.958 MiB, a 72.76x reduction for the recurrent log alone). Counting the companion 8,650,752 B (8.250 MiB) short-convolution recovery buffer (`round4_final_signoff.md`), complete deferred recovery storage totals 12,801,024 B (12.208 MiB) while the 48.000 MiB `S0` matrix remains allocated, a 23.59x reduction against the 288.000 MiB snapshot ring. On RTX 3090 (`Qwen3.5-9B-Q8_0.gguf`), primitive-level verification plus accepted-prefix commit measured a pooled latency ratio of 0.4399 (2.27x faster, 90% confidence interval 0.4357 to 0.4436) against snapshot-ring writes and 0.6417 (1.56x faster) against full-backup replay, with 8 of 8 GPU and 17 of 17 CPU prefix lengths matching bit-for-bit.

## Where it breaks

Two scope boundaries govern these figures. First, the 2.27x speedup measures the isolated `GDN` verify-and-commit kernel pair across acceptance lengths `r in {1, 4, 7}`, not full end-to-end model decoding throughput. Second, the archived live GPU receipt (`w3_gdn_deferred_rtx3090_receipt.json`) recorded pooled point estimates and confidence intervals without saving the 135 individual `cudaEventElapsedTime` block timings (3 regimes x 15 blocks x 3 arms) required to replay its bootstrap intervals offline.

## Evidence

- RTX 3090 and CPU deferred-commit receipts and storage audit: [`w3_gdn_deferred_rtx3090_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json), [`w3_gdn_deferred_cpu_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md) (`2a7bbdf4:host/llb_qwen_gdn_deferred.cuh`, `tests/test_qwen_gdn_unroll.c`)

## Zoom in

- [[Replay only the accepted steps]]

> **Up** · [[Atlas]]
> **Prerequisites** · [[Atlas]]
> **Built From** · [[Replay only the accepted steps]]
> **Next** · [[Replay only the accepted steps]]
