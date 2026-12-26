---
zoom_level: 1
parent: "[[Atlas]]"
prerequisites:
  - "[[Atlas]]"
children:
  - "[[Fit drafts into unused cache slots]]"
  - "[[Turn the query and leave the keys still]]"
  - "[[Spend more bits on recent tokens]]"
  - "[[Check that a probe leaves the draft intact]]"
sources:
  - batch
takeaway: "Running eight drafts together raised the total number of tokens produced each second."
epistemic_tier: "LIVE RTX 3090"
---

# Share the start of eight drafts

If one shared prompt branches into eight candidate continuations on a single GPU, will those eight drafts finish eight times sooner than running them one after another? Single-stream decoding is bottlenecked by streaming model weights from memory once per token, so sharing one weight pass across eight branches raises total token throughput while unioning more active mixture-of-experts slices than a single branch reads alone.

![[Share the start of eight drafts.svg]]

*One bound 4,096-token prompt slab passes once per step through the central model weight roller and fans into eight 64-token draft ribbons, raising aggregate output from 138.5 to 490.2 tokens per second without allocating extra key-value memory.*

## Worked example

On an RTX 3090 running `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (15.92 GiB) at a 4,096-token shared prefix (`w1_suffix_batch_receipt.json`, seven measured rounds of 64 steps), single-branch serial decoding (`B = 1`) emitted 64 tokens in 462.09 ms median, or 138.501 tokens/s, activating 8.0 experts per layer. Launching eight distinct suffix lanes together through `G4SuffixBatch` (`host/llb_gemma4_suffix_batch.h`) emitted 512 total tokens (8 x 64) in 1,044.42 ms median: 490.223 aggregate tokens/s, or 61.28 tokens/s per branch. The paired median aggregate throughput ratio is 3.539x (90% confidence interval 3.536x to 3.545x; 3.288x at 8,192 context, where aggregate throughput reached 423.579 tokens/s against 128.716 tokens/s serial). The batch kernel added 0 B of key-value cache allocation beyond the existing 545,259,520 B flat cache and used 8,582,488 B of activation scratch.

## Where it breaks

Batching does not accelerate a single draft in isolation: running one lane (`B = 1`) through the suffix-batch path ran at 0.988x of native serial speed (136.84 tokens/s). Across eight diverse drafts at 4,096 context, active unique experts per Mixture-of-Experts layer rose from 8.0 to 27.43 out of 128 (byte-weighted occupancy 21.51% versus 6.25%, roughly 3.44x expert memory traffic), climbing to 33.52 out of 128 (26.26%, roughly 4.20x) at 8,192 context. Finally, 490.223 aggregate tokens/s measures raw batched token generation on fixed 64-step bursts, not wall-clock time to a verified task solution, and preliminary fast-mode agreement covered 30 of 32 matched positions pending the full 2,304-position `v2core.py` quality battery.

## Evidence

- Live RTX 3090 suffix-batch benchmark and audit: [`w1_suffix_batch_receipt.json`](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md) (`2607ad63:tests/gemma4_suffix_batch.c`, `host/llb_gemma4_suffix_batch.h`)

## Zoom in

- [[Fit drafts into unused cache slots]]
- [[Turn the query and leave the keys still]]
- [[Spend more bits on recent tokens]]
- [[Check that a probe leaves the draft intact]]

> **Up** · [[Atlas]]
> **Prerequisites** · [[Atlas]]
> **Built From** · [[Fit drafts into unused cache slots]]
> **Next** · [[Fit drafts into unused cache slots]]
