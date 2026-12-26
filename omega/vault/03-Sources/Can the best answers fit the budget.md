---
zoom_level: 3
parent: "[[Compare solvers on equal budgets]]"
prerequisites:
  - "[[Compare solvers on equal budgets]]"
children:
  - "[[When every flat proposal hit the limit]]"
  - "[[When starting from scratch won]]"
sources:
  - fair
  - arena
  - replay
takeaway: "Combining the best answers from two runs can require more work than a single run can afford."
epistemic_tier: "THEORY-SOURCE"
---

# Can the best answers fit the budget

Suppose a flat reasoning baseline solves 14 of 30 math problems and a tool-assisted branching run solves 4 additional problems that the flat baseline missed. Can you quote 18 of 30 as the score of a better budget-matched strategy?

![[Can the best answers fit the budget.svg]]

*Pooling the winning answers from two separate strategies silently adds their token reels together, pushing physical work past the single-run stop pin.*

Recomputing the exact token ledger across all 30 AIME 2025 problems exposes the hidden cost. Each problem carried a single-policy ceiling of 6,144 generated tokens, giving an aggregate cohort budget of $30 \times 6,144 = 184,320$ generated tokens. Even when the flat run and the Python-assisted run share their identical first attempt (30 of 30 exact text match), executing both paths to capture their 18-of-30 union consumes 241,002 generated tokens, an overrun of 56,682 tokens or 30.75 percent more generation work than any single run was allowed to spend. Worse, all 4 Python rescues occurred on items where the flat run exited early on a wrong two-of-two agreement (840, 746, 112, and 459), meaning a cheap disagreement trigger would never have invoked the second path on those items.

A fair evaluation therefore freezes two rules before any live comparison begins. First, every launched physical decode row counts toward the budget—in the 20-task comparator-network arena, $8 \text{ lanes} \times 128 \text{ steps} = 1,024$ physical rows per full burst against a 4,096-row ceiling, or 24.000 seconds of post-warmup wall time, with zero refunds for padded slots or aborted batches. Second, any claim of algorithmic progress must also face a strong non-neural or fresh-search baseline on the same tasks.

When those rules are enforced on real runs, both failure modes appear immediately: a solver can exhaust its entire physical allowance without finishing one valid edit, or lose outright to a clean search starting from scratch.

## Zoom in

- [[When every flat proposal hit the limit]]
- [[When starting from scratch won]]

## Evidence

- `fair` · [AUTORESEARCH_LEDGER.md](../../AUTORESEARCH_LEDGER.md#L12) (lines 12–21 baseline corrections), [round4_final_signoff.md](../../astra_reviews/round4_final_signoff.md#L382)
- `arena` · [2026-12-26-c6-power-arena.md](../../prereg/2026-12-26-c6-power-arena.md), [c6_arena_build_receipt.json](../../receipts/c6-arena/c6_arena_build_receipt.json) (`7535edf8`: `omega/c6_arena/run.py`)
- `replay` · [offline_forensic_replay.json](../../receipts/w1-cognition/offline_forensic_replay.json), [OFFLINE_FORENSIC_SUMMARY.md](../../receipts/w1-cognition/OFFLINE_FORENSIC_SUMMARY.md)

> **Up** · [[Compare solvers on equal budgets]]
> **Prerequisites** · [[Compare solvers on equal budgets]]
> **Built From** · [[Compare solvers on equal budgets]]
> **Next** · [[When every flat proposal hit the limit]]
