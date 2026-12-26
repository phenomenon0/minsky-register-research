---
zoom_level: 2
parent: "[[Keep a safe way back]]"
prerequisites:
  - "[[Keep a safe way back]]"
children:
  - "[[What a checkpoint must remember]]"
sources:
  - save
takeaway: "Recording each small update lets the engine rebuild exactly the part of the draft it accepts."
epistemic_tier: "LIVE RTX 3090"
---

# Replay only the accepted steps

In Qwen3.5-9B Gated DeltaNet, recurrent layers maintain a 48 MiB state matrix instead of an append-only token cache. If speculative verification tests seven draft tokens by overwriting that matrix in place and only four tokens are accepted, rolling back requires keeping six extra 48 MiB snapshots (288.000 MiB).

![[Replay only the accepted steps.svg]]

*Evolving provisional recurrent state in GPU registers while logging compact per-token updates leaves the 48 MiB base matrix untouched until commit, cutting total recovery storage from 288.000 MiB to 12.208 MiB.*

The deferred-commit kernel in `2a7bbdf4:host/llb_qwen_gdn_deferred.cuh` separates verification from mutation. During the seven-token verification pass, threads load the locked 48 MiB base state once, evolve provisional state strictly in registers (zero register spills across all compiled `sm_86` kernels), and write one 592,896 B rank-1 update tuple per step. When four of seven tokens are accepted, the commit kernel replays only steps one through four into the base matrix; when zero tokens are accepted, no commit writes occur and the original 48 MiB matrix remains bit-identical.

Full memory accounting must include every recovery buffer, not just the recurrent log. Seven recurrent log steps occupy 7 × 592,896 B = 4,150,272 B (3.958 MiB), which is 72.76× smaller than six 48 MiB snapshots (301,989,888 B). Restoring the short causal convolution state adds 8,650,752 B (8.250 MiB), bringing complete deferred recovery storage to 12,801,024 B (12.208 MiB), or 23.59× less than the 288.000 MiB snapshot ring while the 48 MiB base matrix stays allocated. Across 17 of 17 CPU acceptance prefixes (0 FP32 byte differences) and 8 of 8 RTX 3090 prefixes (`compute-sanitizer` 0 memory errors), committed states matched serial execution exactly, and single-bit corruption controls were rejected.

Two scope limits apply to the timing numbers. On RTX 3090, the pooled kernel time ratio against the snapshot-ring floor was 0.4399 (2.27× faster, 90% confidence interval 0.4357 to 0.4436; 0.6417 against full-matrix backup-and-replay), but this benchmark timed standalone recurrent verification-plus-commit blocks rather than end-to-end model generation, and the retained receipt omitted the 135 raw per-block timing observations needed to recompute its bootstrap interval independently.

## Evidence

- [RTX 3090 deferred commit receipt](../../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json), [CPU exactness and byte-budget receipt](../../receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json), and [Round 4 storage audit](../../astra_reviews/round4_final_signoff.md#L187) — engine `2a7bbdf4:host/llb_qwen_gdn_deferred.cuh` and `2a7bbdf4:tests/test_qwen_gdn_unroll.c` (lines 1155–1190).

## Zoom in

- [[What a checkpoint must remember]]

> **Up** · [[Keep a safe way back]]
> **Prerequisites** · [[Keep a safe way back]]
> **Built From** · [[What a checkpoint must remember]]
> **Next** · [[What a checkpoint must remember]]
