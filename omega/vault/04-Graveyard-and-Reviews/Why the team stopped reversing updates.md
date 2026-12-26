---
zoom_level: 4
parent: "[[What a checkpoint must remember]]"
prerequisites:
  - "[[What a checkpoint must remember]]"
children: []
sources:
  - inverse
  - save
takeaway: "A sound check for unstable reversal remained useful after forward replay became the default."
epistemic_tier: "DEMOTED-KILLED"
---

# Why the team stopped reversing updates

A gated delta-rule recurrent state updates each step by decaying its previous matrix by $\alpha_t$ and adding a rank-one outer product. When four speculative tokens are rejected, why not run that equation backward in place instead of keeping an untouched starting state?

![[Why the team stopped reversing updates.svg]]

*Dividing by a near-zero decay gate magnifies rounding error catastrophically; a certified condition-number clutch catches the blow-up, but forward replay from a read-only anchor is both simpler and faster.*

Auditing all 768 real value heads across 24 recurrent layers of `Qwen3.5-9B-Q8_0.gguf` revealed how aggressive those forget gates become: the minimum baseline decay factor $\alpha_0$ drops to 0.000328, with 7 heads below 0.1 at rest and 61 heads below 0.1 under active input. Reversing a single step divides by $\alpha_t$, multiplying FP32 rounding noise by roughly $1 / 0.000328 \approx 3,049$. Across just four unguarded backward steps (`L=4`), finite reconstruction error exploded to $4.26 \times 10^{10}$.

To make backward unrolling safe, the team built a selective Sherman-Morrison unroller guarded by an FP64 Gerschgorin and Householder QR upper bound that spills fast-decaying heads to an anchor snapshot. Across 468 CPU checks, that guard caught an adversarial three-key counterexample, certifying an amplification bound of 1000.00008859 against the true 1000.00008853, while capping the selective 96-head spill pool at 19.55 MiB (20,496,384 B, 14.73 times smaller than a six-slot FP32 snapshot ring).

Yet the forward deferred-commit design eliminated reversal entirely. Leaving the starting state `S0` read-only in HBM while logging seven steps of compact update inputs (4,150,272 bytes of recurrent log plus 8,650,752 bytes of convolution recovery, 12.208 MiB total versus 288.000 MiB for six snapshots) reproduced every accepted prefix bit-identically (0 byte differences across 8 of 8 GPU prefixes) and ran 2.27 times faster than the snapshot ring on an RTX 3090. Backward unrolling was retired as the default runtime path and kept strictly as an audited mathematical comparator.

## Evidence

- `inverse` · [w2_gdn_unroll_cpu_receipt.json](../../receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json) (`aef18b27`: `host/llb_qwen_gdn_unroll.h`)
- `save` · [w3_gdn_deferred_rtx3090_receipt.json](../../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json), [w3_gdn_deferred_cpu_receipt.json](../../receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json) (`2a7bbdf4`: `host/llb_qwen_gdn_deferred.cuh`; `test_qwen_gdn_unroll.c` lines 1155–1190)

> **Up** · [[What a checkpoint must remember]]
> **Prerequisites** · [[What a checkpoint must remember]]
> **Built From** · [[Replay only the accepted steps]]
> **Next** · [[Atlas]]
