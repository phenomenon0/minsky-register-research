---
zoom_level: 2
parent: "[[Share the start of eight drafts]]"
prerequisites:
  - "[[Fit drafts into unused cache slots]]"
children: []
sources:
  - tree
takeaway: "After a trial read, all eight continuations produced the same next sixteen tokens as their controls."
epistemic_tier: "LIVE RTX 3090"
---

# Check that a probe leaves the draft intact

Before committing to a speculative draft tree, a fast probe reads eight two-token candidate branches in parallel. Two subtle failures can ruin that check: a truncation bug can feed the exact same token to all eight branches, or the probe itself can dirty cached state needed by later decoding.

![[Check that a probe leaves the draft intact.svg]]

*Extending the suffix buffer by one token restores 28 distinct branch pairs, and running the zero-write probe across all eight lanes leaves every 16-token continuation identical to its unprobed single-lane control.*

An earlier harness revision (`8cc5f3bc:tests/gemma4_retree_bench.c`, line 1397) tokenized the strings `" 1"` through `" 8"` into a one-token cap. Because the tokenizer splits each string into a leading space token (236743) followed by a digit token, all eight lanes received token 236743 alone, collapsing 28 branch pairs to zero distinct inputs. Raising the suffix buffer to two tokens (`793ba6ce`) kept both the space and digit tokens on every lane, producing 8 two-token suffixes with 28 of 28 distinct token pairs and 28 of 28 distinct initial hidden vectors.

On an RTX 3090 (`compute-sanitizer` 0 errors), the repaired ten-point isolation audit probed all eight lanes (4.81 ms median probe latency in the full benchmark, 4.41 ms in exact-only mode) with 0 B of extra key-value cache allocation, 0 B written to the persistent target cache, and 0.0 maximum sibling-corruption drift. Decoding 16 subsequent greedy tokens per lane matched eight independent unprobed single-lane controls on all 8 × 16 = 128 continuation token IDs and all 8 terminal hidden states, alongside 512 of 512 exact greedy matches across code, math, JSON, and prose prompts.

The companion 7-round throughput receipt draws an equally clear performance boundary. While single-token decoding ran at 133.36 tok/s and four-token linear drafting (`linear_k4`) reached 239.30 tok/s, fixed trees slowed to 206.94–224.89 tok/s and adaptive tree gating (`retree_adaptive`) reached 240.89 tok/s (1.0015× paired ratio against `linear_k4`, 90% confidence interval 0.9965 to 1.0068). Adaptive probing prevented fixed-tree regressions rather than outperforming linear drafting, and the receipt JSON omits commit and GPU strings inside its serialized fields.

## Evidence

- [RTX 3090 exact DualGate receipt](../../receipts/c6-silicon/w2-3-retree/w2_3_retree_exact_rtx3090_receipt.json), [RTX 3090 7-round throughput receipt](../../receipts/c6-silicon/w2-3-retree/w2_3_retree_bench_rtx3090_receipt.json), [original CPU receipt](../../receipts/w2-retree-dualgate/w2_retree_cpu_receipt.json), and [Round 4 suffix blocker](../../astra_reviews/round4_final_signoff.md#L60) — engine `8cc5f3bc:tests/gemma4_retree_bench.c` (line 1397) and `793ba6ce:tests/gemma4_retree_bench.c` (lines 1454–1486, 1711–1745).

> **Up** · [[Share the start of eight drafts]]
> **Prerequisites** · [[Fit drafts into unused cache slots]]
> **Built From** · [[Fit drafts into unused cache slots]]
> **Next** · [[Spend more bits on recent tokens]]
