---
zoom_level: 3
parent: "[[Replay only the accepted steps]]"
prerequisites:
  - "[[Replay only the accepted steps]]"
children:
  - "[[Why the team stopped reversing updates]]"
sources:
  - history
  - inverse
  - save
takeaway: "Keeping a starting state and its changes trades storage for replay work."
epistemic_tier: "THEORY-SOURCE"
---

# What a checkpoint must remember

When a model tests speculative tokens and rejects part of the draft, what is the smallest record that still restores the exact earlier state? An append-only cache loses nothing when extended, so rewinding a write pointer suffices. A recurrent matrix update overwrites old values in place, forcing a choice between algebraic inversion and forward replay from a saved anchor.

![[What a checkpoint must remember.svg]]

*A contractive step (decay 0.000328) magnifies backward division noise roughly 3,049-fold, whereas keeping the starting anchor pebble `S0` and replaying compact forward step slips restores any accepted prefix.*

## Worked example

Reversible pebbling (Bennett 1973, 1989) and binomial checkpointing (Griewank 2000) show how spaced anchors bound forward recomputation, while Landauer's framing asks what a non-bijective step erases. On Qwen3.5-9B (24 Gated DeltaNet layers, 768 value heads), each step contracts its 128 × 128 state matrix by decay `alpha` plus a rank-1 projection.

Auditing all 768 heads in Qwen3.5-9B found minimum baseline decay `alpha0` = 0.000328. Inverting one step divides by `alpha0`, multiplying rounding error by 1 / 0.000328 ≈ 3,048.78 (roughly 3,049×); across four unguarded steps, backward inversion reached 4.26 × 10^10 max absolute error. That is floating-point conditioning arithmetic, not a thermodynamic measurement. Keeping the 48.00 MiB (50,331,648 B) `S0` anchor untouched and logging seven step deltas (7 × 592,896 B = 4,150,272 B, or 3.958 MiB) plus 8,650,752 B (8.250 MiB) of convolution state totals 12,801,024 B (12.208 MiB) — 23.59 times smaller than six extra 48.00 MiB snapshots (288.00 MiB) while replaying accepted prefixes bit-exactly.

## Where it breaks

The 72.76× figure compares the 3.958 MiB recurrent log alone against 288.00 MiB; including convolution recovery gives 23.59×, and the base 48.00 MiB `S0` matrix stays allocated. Million-token trajectories would require spaced binomial pebbles (17 pebbles covering 1,140 blocks at 3 max replays), an analytical schedule rather than an executed million-token run.

## Evidence

- Checkpointing and conditioning theory: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§§2.1–2.2)
- Conditioning audit and deferred storage receipts: [`w2_gdn_unroll_cpu_receipt.json`](../../receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json), [`w3_gdn_deferred_cpu_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json), and [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md)

## Zoom in

- [[Why the team stopped reversing updates]]

> **Up** · [[Replay only the accepted steps]]
> **Prerequisites** · [[Replay only the accepted steps]]
> **Built From** · [[Replay only the accepted steps]]
> **Next** · [[Why the team stopped reversing updates]]
