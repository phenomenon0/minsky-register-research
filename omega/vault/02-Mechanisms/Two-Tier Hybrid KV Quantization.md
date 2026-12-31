---
zoom_level: 2
parent: "[[Shared-Prefix Batched MoE Decoding]]"
prerequisites:
  - "[[Shared-Prefix Batched MoE Decoding]]"
children: []
sources:
  - codec
takeaway: "Separating active 1,024-token SWA keys (9.75 bpw H-Q8_0 + orthogonal 1-bit QJL) from folded 512-dim global history (3.50 bpw RoPE-factored Beta(63.5,63.5) TurboQuant-3.5) eliminates MoE router flips (0/120 vs 92/120) while cutting global KV to 2,240 B/tok (4.57x vs folded FP16)."
epistemic_tier: "LIVE RTX 3090"
---

# Two-Tier Hybrid KV Quantization

Compressing the KV cache of a hybrid SWA/global MoE transformer (`Gemma-4 26B-A4B`: `25` SWA layers at $d_h = 256$, $n_{\text{kv}} = 8$, $W = 1{,}024$; `5` folded $K = V$ global layers at $d_h = 512$, $n_{\text{kv}} = 2$, 64 rotary pairs; top-8-of-128 MoE routing) exposes two numerical cliffs. First, sub-4-bit quantization on the active 1,024-token SWA window injects residual noise that flips `92/120` synthetic top-8 expert gates. Second, a monolithic Walsh-Hadamard transform $H_{512}$ suppressing $25\times$ outliers (`amax/rms = 25.0`) on folded global $K = V$ heads fails to commute with partial 64-pair NeoX RoPE ($R_{\theta} H_{512} \neq H_{512} R_{\theta}$), causing a `0.863970` inner-product error on position-free keys.

![[Two-Tier Hybrid KV Quantization.svg]]

*Tier 1 protects active SWA MoE routing with 156-byte `LlbBlockHQ8Qjl128` packets (9.75 bits/dim, two-stage orthogonal 128-bit QJL), while Tier 2 factors 512-dim folded global heads into one 56-byte RoPE block and three 56-byte zero-FWHT unrotated `LlbBlockTQ35_128` packets (2,240 B/tok).*

## Mechanism & Formal Model

`host/llb_gemma4_qjl.h` partitions KV precision across the model's two attention horizons while enforcing strict unbiasedness $\mathbb{E}[\widehat{\langle q, k \rangle}] = \langle q, k \rangle$ via finite-dimensional spherical Quantized Johnson-Lindenstrauss (`QJL`, Zandieh et al.) residual correction:

### 1. Tier 1 Active SWA: `H-Q8_0` + 2-Stage Orthogonal 1-Bit QJL (`9.75 bpw`)

Each 256-dim SWA vector splits into two 128-dim blocks pre-rotated by $\Pi_1 = \frac{1}{\sqrt{128}} H_{128} D_{\sigma_1}$ (`LlbQjlBasis128`, `48 B` deterministic Rademacher bitmasks, zero float basis matrices). Values use `LlbBlockHQ8_128` (`136 B` = `8.50 bpw`, matching `4 x 34 B` `Q8_0` via `uint16_t d_f16[4]` 32-element FP16 scales + `int8_t qs[128]`). Keys use `LlbBlockHQ8Qjl128` (`156 B` = `9.75 bpw`, `312 B` per 256-dim `LlbSwaKeyHQ8Qjl256`), appending `uint16_t gamma_r_f16` ($\|r\|_2$ of Stage-1 residual $r = \Pi_1 k - \hat{k}_{\text{HQ8}}$), `2 B` alignment pad, and `uint32_t qjl_signs[4]` (`128` 1-bit signs of $S r$). Rather than i.i.d. Gaussian projections (whose non-orthogonal rows suffer cross-coordinate variance), $S$ is a **two-stage orthogonal Rademacher-Hadamard transform**:

$$S = \left(\frac{1}{\sqrt{128}} H_{128} D_{\sigma_3}\right)\left(\frac{1}{\sqrt{128}} H_{128} D_{\sigma_2}\right) \in O(128), \qquad S^\top S = I_{128}$$

Because $S(r / \|r\|_2)$ is distributed uniformly on $S^{127}$ under randomized signed Hadamards, the exact finite-$d = 128$ first absolute spherical moment eliminates $O(1/d)$ asymptotic $\sqrt{\pi / 2}$ Stirling bias:

$$\mathbb{E}_{u \sim \mathrm{Unif}(S^{127})}[|u_1|] = \frac{2\,\Gamma(64)}{127\sqrt{\pi}\,\Gamma(63.5)} = 0.0706615727 \implies c_{\text{QJL}}(m, 128) = \frac{1}{m \cdot 0.0706615727}$$

giving `LLB_QJL_SCALE_M128 = 0.1105622150f` ($m = 128$) and estimator $\widehat{\langle q, k \rangle} = \langle \Pi_1 q, \hat{k}_{\text{HQ8}} \rangle + c_{\text{QJL}}(128, 128)\,\gamma_r \langle S\Pi_1 q, \operatorname{sign}(S r)\rangle$, evaluated on GPU via warp `popc(xor)` instructions over query-prepped `(q_hat, q_s)`. Across 25 SWA layers, 8 KV heads, and $W = 1{,}024$, total SWA cache drops from `200.000 MiB` FP16 to `114.0625 MiB` (`312 B` K + `272 B` V = `584 B/head`).

### 2. Tier 2 Folded Global `K=V`: RoPE-Factored Block `TurboQuant-3.5` (`3.5000 bpw`)

To preserve position-free storage on `Gemma-4`'s `5` folded global layers (`hd = 512`, where NeoX RoPE acts only on indices `[0..63]` paired with `[256..319]`), `LlbGlobalHeadTQ35_512` (`224 B/head`) factors the Hadamard operator into $H_{128}^{\text{rope}} \oplus H_{128}^{(0)} \oplus H_{128}^{(1)} \oplus H_{128}^{(2)}$:

- `blk_unrot[0..2]` (`3 x 56 B`): cover the `384` position-free coordinates (`[64..191]`, `[192..255] U [320..383]`, `[384..511]`). By Parseval's identity $\langle \Pi q, \Pi k \rangle = \langle q, k \rangle$, queries pre-rotate **once** before the KV loop and perform **zero** inverse FWHTs per historical token (`7.152557e-07` max factorization diff vs `0.863970` monolithic $H_{512}$ error).
- `blk_rope` (`56 B`): isolates the `128` rotary coordinates, dequantizing in registers via warp-shuffle inverse FWHT against adjoint-rotated $R_{-k_{\text{pos}}} q$.

Each `56 B` `LlbBlockTQ35_128` (`56 x 8 / 128 = 3.5000` bits/dim including headers) packs `scale_f16` (`2 B` RMS $\|x\|_2/\sqrt{128}$), `gamma_r_f16` (`2 B`), `uint32_t qjl_signs` (`4 B` strided 32-bit QJL sketch, `LLB_QJL_SCALE_M32 = 0.4422488602f`), and `uint32_t idx3b[12]` (`48 B`: two magnitude bitplanes + one sign bitplane) indexing exact finite-$d$ $\mathrm{Beta}(63.5, 63.5)$ 3-bit symmetric Lloyd-Max centroids $\{0.244425, 0.753330, 1.336599, 2.131471\}$ (thresholds $\{0.498878, 1.044965, 1.734035\}$, unit-variance MSE `0.0339659`). Across 5 global layers x 2 KV heads (`10` heads/tok), global KV requires **`2,240 B/tok` (`2.1875 KiB/tok`)**: a **`4.571x`** reduction from `10,240 B/tok` folded FP16 (`9.143x` vs `20,480 B/tok` unfolded dual FP16), fitting a `128K`-token global history in `280.000 MiB`.

## Empirical Measurements & Receipts

In `w2_qjl_cpu_receipt.json` (`27/27` checks) and `w2_qjl_rtx3090_receipt.json` (`27f44f70:tests/test_gemma4_qjl.c`, RTX 3090, `compute-sanitizer --tool memcheck` = `0 errors`):

1. **Unbiasedness Under 25x Channel Outliers (`10,000` seeds):** On SWA keys (`true IP = 5.719432`), `H-Q8_0 + 1b QJL` reduced `|mean_err|` `229.5x` below stock `Q8_0` (`4.957e-05` vs `1.138e-02`; `3.21x` lower RMSE `3.549e-03`). On Global `hd = 512` (`true IP = 13.650250` at `kpos = 1337`), `32b` QJL cut `TQ-3.5` bias `409.7x` (`1.345e-03` vs `5.511e-01` without QJL), while 2-stage orthogonal $S \in O(128)$ cut single-coordinate sparse-delta bias `62.0x` vs 1-stage Rademacher (`4.087e-03` vs `2.533e-01`).
2. **MoE Router Stability & Silicon Parity:** In the 120-decision MoE routing stress test, uniform active-SWA `TQ-3.5` triggered `92/120` top-8 expert flips (`step0_kl = 1.918e-1`), whereas two-tier `H-Q8_0 + 1b QJL` triggered **`0/120`** flips (`step0_kl = 2.684e-5`, `7,146x` below active-SWA `TQ-3.5`; SWA-only `H-Q8_0 + 1b QJL` measured `2.567e-5`, `144.8x` below unrotated `Q8_0` at `3.718e-3`). On RTX 3090 (`sm_86`), CPU-vs-GPU max abs diff measured `1.257285e-08` (SWA `W = 1,024`) and `1.0252e-05` (Global `TQ-3.5` `ctx = 4,096`, single-layer decode latency `341.668 us`).

## Failure Boundaries & Scope Limits

1. **Generated-Tensor Scope:** Both receipts test seeded synthetic outlier tensors (`27f44f70`) rather than a 30-layer GGUF `2,304`-position `v2core.py` battery; until 30-layer `V-KL`/`V-FLIP` signoff runs, `G4SuffixBatch` defaults to folded FP16 KV and keeps `llb_gemma4_qjl.h` as an opt-in long-context tier.
2. **3.5-Bit Per-Token Variance (`RMSE = 0.9361`):** While unbiased (`mean_err = 1.345e-03`), `TQ-3.5` relies on softmax averaging over long global histories and fails on short, high-weight recent SWA windows (`92/120` router flips).

## Primary Sources & Evidence

- Struct definitions, finite-$d$ $\mathrm{Beta}(63.5,63.5)$ centroids, and `sm_86` kernels: `27f44f70:host/llb_gemma4_qjl.h` (lines 60-188, 1030-1397) and `tests/test_gemma4_qjl.c`
- CPU unbiasedness/router ablation and RTX 3090 parity receipts: [`w2_qjl_cpu_receipt.json`](../../receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json), [`w2_qjl_rtx3090_receipt.json`](../../receipts/w2-turboquant-qjl/w2_qjl_rtx3090_receipt.json)
- Frontier literature grounding (`TurboQuant`, `QJL`, `PolarQuant`): [`frontier_arxiv_twitter.md`](../../dossiers/frontier_arxiv_twitter.md) (Section 1.3), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md)

> **Up** · [[Shared-Prefix Batched MoE Decoding]]
> **Prerequisites** · [[Shared-Prefix Batched MoE Decoding]]
> **Built From** · [[SO(2) RoPE Group Homomorphism vs Causal Entanglement]]
> **Next** · [[Falsification — Active-SWA TQ-3.5 and Manifold Compaction]]
