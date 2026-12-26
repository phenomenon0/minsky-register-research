---
zoom_level: 2
parent: "[[Get different drafts from one prompt]]"
prerequisites:
  - "[[Get different drafts from one prompt]]"
children:
  - "[[How a reminder can guide a choice]]"
  - "[[Can the best answers fit the budget]]"
sources:
  - arena
  - replay
takeaway: "A fair comparison counts rejected work and needs a verified answer under the same budget."
epistemic_tier: "ARMED-GPU"
---

# Compare solvers on equal budgets

If an eight-lane batch discards seven failed proposals and promotes one winning edit that stopped at token 79 out of 128, did that search round spend 79 tokens or 1,024? Counting only surviving tokens hides both the seven rejected siblings and the 49 padded rows executed before step 128, granting a parallel solver nearly thirteen times more unbilled GPU work than a sequential baseline.

![[Compare solvers on equal budgets.svg]]

*All eight parallel lanes, including seven rejected drafts and 49 padded tail slots after a 79-token winner, mesh into the 4,096-row physical odometer alongside a separate 24.0-second wall-clock stopwatch.*

## Worked example

In the frozen 20-task comparator-network arena (`2026-12-26-c6-power-arena.md`, `7535edf8:omega/c6_arena/run.py`), every step of an eight-lane batch (`B = 8`) charges all eight physical rows to `LlbWorkMeter` before kernel launch (`llb_work_charge_tokens`), with zero refunds on batch abort or early per-lane `\nEND` termination. A full 128-step burst charges 8 x 128 = 1,024 physical decode rows, so four full bursts exhaust Campaign T's 4,096-row task cap. Because silicon batching (3.54x throughput) trades extra rows for lower wall time, Campaign W independently caps total elapsed monotonic time at 24.000 seconds per task, enclosing prompt prefill, matched `T = 0.7` sampling across all three arms, eight-worker Knuth 0-1 checking, and durable `LlbOmegaTx` commit. Earning `PASS_POWER` requires `Arm 2` (full Minsky-Omega) to beat both `Arm 0` (flat `B = 1`) and `Arm 1` (naive `B = 8` Best-of-N) under both budgets (>= +2/20 net solves, one-sided McNemar `p < 0.0125`, and >= +5.0% comparator reduction) plus disjoint hidden `uint16_t` `gcc -O3` and `clang-21` sanitizer checks.

## Where it breaks

Historical offline forensics (`offline_forensic_replay.json`) show why strict live budgets are mandatory: retrospective selection over archived `TB20` trajectories moved solves from 6 of 20 to 7 of 20 without live workspace savings, while selective pure continuation tied flat AIME at 14 of 30 with +15.23% extra wall time. Furthermore, across 20 paired tasks with zero losses, clearing one-sided McNemar `p < 0.0125` requires at least 7 exclusive wins (`p = 0.0078125`), and full 20-task dual-budget GPU execution remains pending. Separately, formal Lean 4 proof authoring for the runtime headers was cut by via negativa (`via_negativa_c6_lean_dropped` in `c6_arena_build_receipt.json`) after an independent audit confirmed the existing 536-theorem Lean library did not cover the runtime headers, focusing compute on executable silicon and arena checks instead.

## Evidence

- Frozen dual-budget arena preregistration, build receipt, and wire stamp: [`2026-12-26-c6-power-arena.md`](../../prereg/2026-12-26-c6-power-arena.md), [`c6_arena_build_receipt.json`](../../receipts/c6-arena/c6_arena_build_receipt.json), [`c6_round2e_micro_stamp.md`](../../astra_reviews/c6_round2e_micro_stamp.md) (`7535edf8:omega/c6_arena/run.py`), [`judge_quality.py`](../../c6_silicon/judge_quality.py)
- Offline cognition replay baseline: [`offline_forensic_replay.json`](../../receipts/w1-cognition/offline_forensic_replay.json), [`OFFLINE_FORENSIC_SUMMARY.md`](../../receipts/w1-cognition/OFFLINE_FORENSIC_SUMMARY.md) (`c28f959:omega/w1_cognition/minsky_cognition.py`)

## Zoom in

- [[How a reminder can guide a choice]]
- [[Can the best answers fit the budget]]

> **Up** · [[Get different drafts from one prompt]]
> **Prerequisites** · [[Get different drafts from one prompt]]
> **Built From** · [[Can the best answers fit the budget]]
> **Next** · [[How a reminder can guide a choice]]
