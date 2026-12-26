---
zoom_level: 3
parent: "[[Compare solvers on equal budgets]]"
prerequisites:
  - "[[Compare solvers on equal budgets]]"
children:
  - "[[When a fresh start throws away good work]]"
sources:
  - mind
  - steer
takeaway: "A reminder can guide a decision before it happens while a correction arrives after the choice."
epistemic_tier: "THEORY-SOURCE"
---

# How a reminder can guide a choice

When a model repeats the same flawed tactic across parallel retries, you can either wait for the draft to fail and rewind it, or nudge its internal routing before it commits to the first wrong step. What distinguishes an early internal reminder from an external post-hoc correction?

![[How a reminder can guide a choice.svg]]

*A pre-decision bias across intermediate routing layers diverts a trajectory before tokens are emitted, whereas an external rollback erases tokens only after physical decode work has already been spent.*

In Marvin Minsky's 1979 K-lines memo (AIM-516) and his later discussion of suppressors and censors, a useful memory does not replay an entire past episode verbatim. Instead, it activates an intermediate level-band: specific enough to steer active specialist agencies away from a known trap, yet abstract enough to leave low-level execution intact. The runtime maps this principle onto a 61,440-byte router bias bank (`G4AgencyBank`, 7,680 bytes per lane across eight lanes) applied selectively to middle mixture-of-experts layers 6 through 24 across 128 experts, leaving layers 0 through 5 and 25 through 29 untouched so token grammar and final readout remain stable.

On an RTX 3090 running Gemma-4 26B, compiling a zero-sum repulsive bias from a failed lane's router logits at step 4 shifted the initial output logit margin by 2.140024 and flipped 18 of 32 generated tokens on an open prompt without triggering any CUDA graph resets, whereas a tiny control bias flipped 0 of 32 tokens.

Two boundaries govern this result. First, the local archive contains a mislabeled AIM-430 file holding an unrelated conference panel, so level-band claims trace strictly to AIM-516 (1979) and *The Society of Mind* (1986). Second, flipping 18 of 32 tokens proves that the mid-layer operator changes the trajectory cleanly; whether avoiding a prior route produces a verified solution faster than resetting context must be tested separately.

## Zoom in

- [[When a fresh start throws away good work]]

## Evidence

- `mind` · [classics_minsky_feynman_math.md](../../dossiers/classics_minsky_feynman_math.md#L33) (§§1.1–1.3 AIM-516 level-bands & censors; AIM-430 mislabeling note), [frontier_arxiv_twitter.md](../../dossiers/frontier_arxiv_twitter.md#L76) (§3)
- `steer` · [w1_suffix_batch_receipt.json](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) (`2607ad63`: `llb_gemma4_suffix_batch.h` lines 363–466; `gemma4_suffix_batch.c` lines 827–859)

> **Up** · [[Compare solvers on equal budgets]]
> **Prerequisites** · [[Compare solvers on equal budgets]]
> **Built From** · [[Get different drafts from one prompt]]
> **Next** · [[When a fresh start throws away good work]]
