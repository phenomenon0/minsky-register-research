---
zoom_level: 4
parent: "[[Can the best answers fit the budget]]"
prerequisites:
  - "[[Can the best answers fit the budget]]"
children: []
sources:
  - flat
  - smoke
takeaway: "In a small live test the flat solver reached its length limit before completing any proposal."
epistemic_tier: "LIVE RTX 3090"
---

# When every flat proposal hit the limit

A fast decoding kernel and a sound verifier still depend on one bridge: within a 128-token step ceiling, does the live model actually finish formatting an edit command ending with `END` so the checker has something to test?

![[When every flat proposal hit the limit.svg]]

*Across three live diagnostic tasks on Gemma-4 26B, every serial 128-token turn truncated at the length limit before emitting a terminator, and only one of 96 parallel attempts reached the checker.*

The first live three-task mini-canary on an RTX 3090 (`sort_n8` starting at 28 comparators, `median_n9` at 36, and `extrema_n10` at 45, each capped at 4,096 physical decode rows under `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`) exposed a stark formatting bottleneck before any search ratchet could engage. In the serial baseline (`arm0_flat`, 32 rounds of 128 tokens per task), all 32 attempts on `sort_n8`, all 32 on `median_n9`, and all 32 on `extrema_n10`—96 of 96 total attempts—terminated with `finish=length` and `parse_ok=false`, yielding zero parsed networks, zero counterexamples, and zero improvements across 12,288 generated tokens.

In the matched parallel best-of-eight run (`arm1_bon`, 4 bursts of 8 lanes by 128 steps = 4,096 physical rows per task, 96 attempts total), parallel sampling stopped early enough to record 9,712 useful tokens and 2,576 padding rows across 87 distinct trajectories. Yet 95 of those 96 attempts still failed to parse; the sole syntactically complete proposal (`sort_n8` round 2, lane 6, `finish=stop_seq`, 28 comparators) failed 0-1 verification on binary input mask 1. Separately, the first integrated `--smoke-batch` run on a 16-token periodic prompt locked all eight lanes onto identical five-token induction loops (`ok=false`, zero promoted lanes).

Three caveats bound this observation. First, the diagnostic receipts omitted raw failed transcripts from `attempts`, so whether the model spent its 128-token window on prose preamble or malformed edits requires a retained transcript to confirm. Second, hidden C11 grades were skipped (`MINI_CANARY_NOT_FINAL_GATE`). Third, these diagnostics motivate testing longer per-round horizons or stricter prompt framing rather than claiming a final solver ranking.

## Evidence

- `flat` · [raw_t_arm0_flat.json](../../receipts/c6-arena/mini-canary/raw_t_arm0_flat.json), [raw_t_arm1_bon.json](../../receipts/c6-arena/mini-canary/raw_t_arm1_bon.json), [burst_c6_2b.log](../../receipts/c6-arena/mini-canary/burst_c6_2b.log) (`7535edf8`: `omega/c6_arena/run.py` lines 537–548 and 779–783)
- `smoke` · [unit2c_smoke_batch_rtx3090_receipt.json](../../receipts/c6-silicon/unit2c-smoke/unit2c_smoke_batch_rtx3090_receipt.json) (`793ba6ce`: `tests/gemma4_minsky_session.c` lines 1887–2250)

> **Up** · [[Can the best answers fit the budget]]
> **Prerequisites** · [[Can the best answers fit the budget]]
> **Built From** · [[Compare solvers on equal budgets]]
> **Next** · [[When starting from scratch won]]
