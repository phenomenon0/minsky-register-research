---
zoom_level: 1
parent: "[[Minsky-Omega Architecture Atlas]]"
prerequisites:
  - "[[Minsky-Omega Architecture Atlas]]"
children:
  - "[[Zero-VRAM SWA Ring-Buffer Packing]]"
  - "[[Inverse-Query RoPE Rotation]]"
  - "[[Two-Tier Hybrid KV Quantization]]"
  - "[[Read-Only DualGate Probing and Adaptive ReTree]]"
sources:
  - batch
  - frontier
takeaway: "Batched shared-prefix MoE decoding amortizes shared dense weights across B = 8 branches for a 3.539x RTX 3090 speedup, bounded ultimately by top-8-of-128 expert unioning."
epistemic_tier: "LIVE RTX 3090"
---

# Shared-Prefix Batched MoE Decoding

Autoregressive decoding of a single reasoning trajectory (`B = 1`) operates deep in the memory-bandwidth-bound regime of modern GPUs. For `Gemma-4 26B-A4B` quantized to `Q4_K_XL` (17,090,276,672 B total weights), generating one token performs roughly $2 \times 4\text{B}$ active FLOPs while streaming multi-gigabyte weight slabs across GDDR6X (936 GB/s peak on an RTX 3090), yielding an arithmetic intensity near 1–2 FLOP/byte against a hardware ridge point above 30 FLOP/byte. Running eight independent branches sequentially pays that full weight read eight times and multiplies the 545,259,520 B flat key-value cache unless both dense weights and prefix KV memory are shared across lanes.

![[Shared-Prefix Batched MoE Decoding.svg]]

*Byte-level roofline decomposition of Gemma-4 26B-A4B at ctx = 4,096: shared dense trunk (1.795 GB) and LM head (0.784 GB) amortize 1/8 per token across B = 8 lanes, while top-8/128 MoE expert unioning expands active expert traffic 3.43x (8.0 to 27.43 unique experts), yielding 490.223 vs 138.501 tok/s.*

## Mechanism & Formal Model

Decomposing the quantized weight footprint of `Gemma-4 26B-A4B` (`w1_suffix_batch_receipt.json`) exposes the exact scaling law of batched sparse-MoE decoding:

- **Shared dense trunk (attention projections, norms, shared FFN):** $W_{\text{shared}} = 1,795,354,744\text{ B}$ (1.672 GiB), read once per batched step regardless of batch width $B$.
- **Output projection (`lm_head`):** $W_{\text{lm}} = 784,334,848\text{ B}$ (0.730 GiB), amortized across all $B$ logits per step.
- **Sparse MoE pool (128 experts across 30 layers, top-$k = 8$ per token):** $W_{\text{exp}} = 14,498,660,352\text{ B}$ (13.503 GiB). At $B = 1$, each layer activates exactly $u(1) = 8$ experts (6.25% occupancy, $0.906\text{ GB}$ expert reads per step).

When $B$ diverse trajectories decode simultaneously, each lane routes to a different subset of 8 experts. Letting $u(B) = \mathbb{E}[|\bigcup_{i=1}^{B} E_i|] \le \min(128, 8B)$ denote the expected active expert union per layer, the per-step HBM weight traffic scales as:

$$M_{\text{step}}(B) = W_{\text{shared}} + W_{\text{lm}} + \frac{u(B)}{128}\,W_{\text{exp}} + M_{\text{KV,shared}}(L_{\text{ctx}}) + B \cdot M_{\text{KV,suffix}}(D)$$

Because $W_{\text{shared}} + W_{\text{lm}} = 2.580\text{ GB}$ and the 4,096-token shared KV prefix are read only once per batched step, aggregate throughput $\Theta(B) \propto B / T_{\text{step}}(B)$ rises sharply until the sublinear-to-linear growth of $u(B)$ dominates. Under independent uniform routing over 128 experts, the coupon-collector upper bound gives $u(8) \le 128(1 - (120/128)^8) = 51.6$ experts; in real language trajectories sharing a common prompt, correlated routing keeps $u(8)$ dramatically lower (27.43 at `ctx = 4,096`, 33.52 at `ctx = 8,192`).

To turn that roofline gain into an actual multi-branch agent substrate without VRAM explosion or destructive KV copies, Minsky-Omega composes four orthogonal silicon mechanisms underneath this pillar:

1. [[Zero-VRAM SWA Ring-Buffer Packing]] (`G4SuffixBatch`) packs all $B = 8$ suffix lanes into the unused 1,024-slot half of Gemma-4's 2,048-slot circular sliding-window ring (`0 B` added KV).
2. [[Inverse-Query RoPE Rotation]] (`LlbKvView`) shifts reused context fragments by counter-rotating queries $q' = R(-\Delta)q$ in registers without rewriting cached keys.
3. [[Two-Tier Hybrid KV Quantization]] pairs `H-Q8_0+1b QJL` on the sensitive 1,024-token SWA window with `TQ-3.5` (2,240 B/tok) on folded global layers.
4. [[Read-Only DualGate Probing and Adaptive ReTree]] probes 8 two-token candidate branches in 4.41–4.81 ms with zero persistent KV writes to guard against speculative tree regressions.

## Empirical Measurements & Receipts

All measurements come from live RTX 3090 (`sm_86`) execution of `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`2607ad63:tests/gemma4_suffix_batch.c`, 7 measured rounds × 64 steps, `compute-sanitizer --tool memcheck`: 0 errors):

| Arm (`w1_suffix_batch_receipt.json`) | Context | $B$ | Median Wall (ms) | Agg. tok/s | Speedup vs Serial (CI90) | Mean Unique Experts $u(B)$ | Expert Occupancy |
|---|---|---|---|---|---|---|---|
| `ctrl_a_serial_b1_ctx4096` | 4,096 | 1 | 462.09 | 138.501 | 1.000× | 8.00 | 6.25% |
| `ctrl_b_suffix_b1_ctx4096` | 4,096 | 1 | 467.69 | 136.843 | 0.988× [0.988, 0.989] | 8.00 | 6.25% |
| `treat_c_suffix_b4_div_ctx4096` | 4,096 | 4 | 742.07 | 344.981 | 2.490× [2.489, 2.495] | 22.22 | 17.39% |
| `treat_d_suffix_b8_ident_ctx4096` | 4,096 | 8 | 950.33 | 538.760 | 3.890× [3.888, 3.900] | 8.00 | 6.25% |
| `treat_d_suffix_b8_div_ctx4096` | 4,096 | 8 | 1,044.42 | 490.223 | 3.539× [3.536, 3.545] | 27.43 | 21.51% |
| `treat_d_suffix_b8_div_ctx512` | 512 | 8 | 982.75 | 520.987 | 3.408× [3.407, 3.413] | 37.80 | 29.58% |
| `treat_d_suffix_b8_div_ctx8192` | 8,192 | 8 | 1,208.75 | 423.579 | 3.288× [3.286, 3.290] | 33.52 | 26.26% |

Comparing `treat_d_suffix_b8_ident_ctx4096` (950.33 ms, $u = 8.0$) directly against `treat_d_suffix_b8_div_ctx4096` (1,044.42 ms, $u = 27.43$) isolates the exact MoE expert-unioning overhead: tripling active experts (+2.21 GB/step) adds 94.09 ms (+9.9% wall time) across 64 steps, confirming that dense trunk and shared KV bandwidth still dominate at `ctx = 4,096`. Total added KV allocation is 0 B beyond the 545,259,520 B flat cache, using 8,582,488 B of activation scratch. Differential exact-mode verification matched serial decoding across 12/12 cases (420 steps, `0.000e+00` max absolute logit drift) with 0.0 sibling-poison drift.

## Failure Boundaries & Scope Limits

Single-stream latency does not improve: per-branch throughput drops from 138.501 to 61.28 tok/s at `B = 8`, and routing `B = 1` through the suffix kernel incurs a 1.18% overhead (136.843 tok/s, 0.988×). As context grows from 4,096 to 8,192 tokens, shared KV attention bandwidth eats into the dense-weight amortization margin, compressing speedup from 3.539× to 3.288×. In fast-math mode, the initial 32-position check matched 30 of 32 greedy tokens (max logit diff `8.27`), motivating the frozen 2,304-position `v2core.py` quality battery (`2026-12-26-c6-silicon-v2core.md`). On live RTX 3090 (`w1a_v2core_rtx3090_receipt.json`), `W1-A` passed all four quality gates (`T1`, `KL`, `NLL`, `FLIP`: `2,304/2,304` native-vs-full top-1 matches, `0.0` fresh-process repeat logit drift, `agree_C = 87.847%` vs `agree_F = 88.021%`, `D_pt = -0.1736` pt, `mcnemar p = 0.1055`, `kl_ratio = 1.0151`, `nll_excess = -0.01638`, `calibration_gate_pass = true`), while proving bounded fast-kernel parity rather than bit-identical fast-mode logits.

## Primary Sources & Evidence

- Live RTX 3090 suffix-batch telemetry: [`w1_suffix_batch_receipt.json`](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) (`2607ad63:host/llb_gemma4_suffix_batch.h`, `tests/gemma4_suffix_batch.c`)
- Paired statistical audit & frozen 2,304-position RTX 3090 quality receipt: [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md), [`2026-12-26-c6-silicon-v2core.md`](../../prereg/2026-12-26-c6-silicon-v2core.md), [`w1a_v2core_rtx3090_receipt.json`](../../receipts/c6-silicon/w1a-v2core/w1a_v2core_rtx3090_receipt.json)

## Zoom in

- [[Zero-VRAM SWA Ring-Buffer Packing]]
- [[Inverse-Query RoPE Rotation]]
- [[Two-Tier Hybrid KV Quantization]]
- [[Read-Only DualGate Probing and Adaptive ReTree]]

> **Up** · [[Minsky-Omega Architecture Atlas]]
> **Prerequisites** · [[Minsky-Omega Architecture Atlas]]
> **Built From** · [[Zero-VRAM SWA Ring-Buffer Packing]]
> **Next** · [[Zero-VRAM SWA Ring-Buffer Packing]]
