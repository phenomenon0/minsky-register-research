---
zoom_level: 2
parent: "[[Shared-Prefix Batched MoE Decoding]]"
prerequisites:
  - "[[Zero-VRAM SWA Ring-Buffer Packing]]"
children:
  - "[[SO(2) RoPE Group Homomorphism vs Causal Entanglement]]"
sources:
  - turn
takeaway: "Exploiting the SO(2) adjoint identity (R(-Delta) Q)^T K = Q^T (R(+Delta) K) inside SWA FlashDecode relocates parallel KV segments virtually in FP32 query registers with 0 B of HBM key writes, zero FP16 drift, and concurrent multi-view visibility."
epistemic_tier: "LIVE RTX 3090"
---

# Inverse-Query RoPE Rotation

Collaborative multi-branch inference (`JOIN` synthesis lanes and `Hogwild!` 16-token live shared-KV blackboards; `arXiv:2504.06261`, `APE` `arXiv:2502.05431`) generates sibling suffixes $B_0, \dots, B_{k-1}$ concurrently from a shared prefix $[0, p)$ so each token is encoded at generation position $j_{\text{gen}} \in [p, p + s_i)$, then exposes the concatenated virtual context $[0, p) \,\|\, B_0 \,\|\, \dots \,\|\, B_{k-1}$ without re-prefilling. In `Gemma-4 26B-A4B`, the `5` folded global layers (`hd = 512`, `fold_global_kv = 1`) store unrotated $V_t = \operatorname{RMSNorm}(h_t W_K)$ and apply 64-pair RoPE dynamically at read time (`0` FLOPs to relocate), whereas the `25` SWA layers (`hd = 256`, `n_kv = 8`) store pre-rotated FP16 keys `kv_k` (`100.0 KiB/tok` across 25 layers). Physically rebasing SWA keys in place reads and writes HBM (`37.5 MiB` traffic for 192 tokens; `200.0 MiB` for 1,024 tokens), accumulates IEEE-754 FP16 rounding error bounded by $(1 + \sqrt{2})u_{16} \approx 1.18 \times 10^{-3}$ per rotation, and prevents two concurrent workers from viewing the same physical key block at different logical offsets $\Delta_A \neq \Delta_B$.

![[Inverse-Query RoPE Rotation.svg]]

*Immutable FP16 SWA keys remain read-only in HBM at generation position `j_gen` while concurrent reader views counter-rotate their FP32 query vectors by `-24*theta` and `-96*theta` in registers via a 3 KiB shared-memory lookup table.*

## Mechanism & Formal Model

NeoX Rotary Position Embedding (`Su et al., 2021`) decomposes $\mathbb{R}^{256}$ into 128 orthogonal two-dimensional planes $(x_r, x_{r+128})$ for $r \in \{0, \dots, 127\}$ with inverse frequencies $\theta_r = 10000^{-2r/256}$. On each plane, $R(m\theta_r) \in SO(2)$ satisfies the group homomorphism $R((a + b)\theta_r) = R(a\theta_r)R(b\theta_r)$ and orthogonality $R(\phi)^\top = R(\phi)^{-1} = R(-\phi)$. Let a stored key $K_j = R(j_{\text{gen}}\theta)\tilde{k}_j$ reside at physical ring slot $\operatorname{phys}(j)$ and be mapped into a reader's virtual sequence at $j_{\text{virt}} = j_{\text{gen}} + \Delta_s$ ($\Delta_s \in \mathbb{Z}$), attended by a query $Q = R(q_{\text{virt}}\theta)\tilde{q}$ already rotated at $q_{\text{virt}}$. Moving the shift operator to the adjoint side eliminates every key mutation:

$$\langle Q,\; R(\Delta_s \theta) K_j \rangle = \sum_{r=0}^{127} Q_{(r)}^\top R(\Delta_s \theta_r) K_{j,(r)} = \sum_{r=0}^{127} \big(R(-\Delta_s \theta_r) Q_{(r)}\big)^\top K_{j,(r)} = \tilde{q}^\top R\big((q_{\text{virt}} - j_{\text{virt}})\theta\big)\tilde{k}_j$$

In `host/llb_kv_view.h:53-96`, virtualized KV addressing is decoupled from physical ring layout by a 408-byte `LlbExecPlan` (`320 B` `LlbKvView` + `88 B` `LlbFrontier`), where each of up to 16 non-contiguous segments carries a 16-byte `LlbKvSeg`:

```c
typedef struct {
  int32_t  log_start;   // virtual logical start [inclusive]
  int32_t  log_end;     // virtual logical end [exclusive]
  int32_t  phys_base;   // physical base slot in SWA ring / linear buffer
  uint16_t flags;       // LLB_KV_SEG_* bitflags (sink / parallel / private)
  int16_t  rope_delta;  // Delta_s = virt_start - gen_start for Inv-Q-Rot
} LlbKvSeg;             // 16 B exact
```

Inside `g4j_flash_decode_256_inv_qrot_b` (`host/llb_gemma4_join_hogwild.cuh:468`, `Grid(8, split_k, B)`, `Block(64)`), `kv_k` is typed `const u16* __restrict__`. Threads precompute $(\cos(-\Delta_s\theta_r), \sin(-\Delta_s\theta_r))$ for up to 3 distinct non-zero deltas into `3,072 B` (`3 KiB`) of shared memory. Each split-K warp rotates its register-resident FP32 query vector once per segment ($128$ planar pairs $\times 6\text{ FLOPs/pair} = 3 d_h = 768$ FP32 FLOPs, or $2 d_h = 512$ SASS FMA/MUL instructions), replacing $O(N_{\text{tok}} L_{\text{swa}} n_{\text{kv}} d_h)$ HBM key writes with $O(n_{\text{segs}} n_h d_h)$ register ops while optionally applying `APE` (`arXiv:2502.05431`) logit scaling ($\ell_{q,j} + \ln\alpha_{\text{sink}}$ for $j < p$; $T_a \ell_{q,j}$ on parallel spans).

## Empirical Measurements & Receipts

In `w3_inv_qrot_rtx3090_receipt.json` (`ef188c83:tests/test_gemma4_join_hogwild.c`, `compute-sanitizer --tool memcheck` = `0 errors`), `G4JoinRuntime` allocated `0 B` of extra KV memory and `2,952 B` of descriptor scratch (`2,560 B` for eight `320 B` `LlbKvView` tables plus rebase pointers). Two concurrent views (`B = 2`) read one physical layer-0 SWA key buffer (`1,572,864 B`) at asymmetric shifts $\Delta_A = +24$ and $\Delta_B = +96$:

1. **Key Immutability & Exactness:** Full `memcmp` across `1,572,864 B` of SWA keys confirmed `0 B` written (`inv_qrot_b2_multiview_keys_immutable = true`). Maximum absolute attention output difference against native shifted-position keys was `2.421439e-08` (versus `7.331e-02` and `5.123e-02` without counter-rotation).
2. **Latency & Workload Scope (`round4_final_signoff.md` L253):** Two-view SWA FlashDecode ran in `10.240 us` median per layer (excluding split-K reduction), whereas 25-layer HBM key-rebasing measured `9.216 us` (`16`-token `Hogwild!` block), `55.296 us` (`192`-token `JOIN`), and `273.408 us` (`1,024`-token SWA ring). Because `10.240 us` times a 1-layer two-view read and `55.296 us` times a 25-layer HBM rewrite, their raw quotient is never reported as an end-to-end speedup.

## Failure Boundaries & Scope Limits

1. **Rigid Translation vs Interior Token Excision:** Adjoint query counter-rotation is algebraically exact for shared-prefix relocation and causally independent sibling blocks (`[0, p) || B_0 || B_1`), where no token in $B_1$ ever attended to $B_0$ during generation. It is *not* exact for post-hoc interior deletion (`[A, B, C] -> [A, C]`): even after shifting $C$'s positions by $-|B|$, $C$'s deeper-layer keys and values retain causal value-mixing from deleted span $B$ ($h_C(A, B, C) \neq h_C(A, C)$).
2. **Parallel Attention-Sink Dilution:** Concatenating $k \ge 4$ parallel branches without re-prefill increases total key mass and dilutes shared prefix `[0, p)` attention weights unless `ape_temp` and `ape_log_sink` are calibrated on held-out development prompts.
3. **Microbenchmark Coverage:** The `2.421439e-08` parity receipt exercises seeded non-zero layer-0 SWA inputs (`ef188c83`) rather than a multi-turn 30-layer end-to-end solver task.

## Primary Sources & Evidence

- Virtualized KV segment ABI and `408 B` `LlbExecPlan`: `8cc5f3bc:host/llb_kv_view.h` (lines 53-105)
- `g4j_flash_decode_256_inv_qrot_b` CUDA kernel: `ef188c83:host/llb_gemma4_join_hogwild.cuh` (lines 468-560) and `host/llb_gemma4_join_hogwild.h` (lines 390-420, 579-607)
- Live RTX 3090 multi-view parity receipt and scope audit: [`w3_inv_qrot_rtx3090_receipt.json`](../../receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md) (line 253)
- Literature grounding (`Hogwild!` `arXiv:2504.06261`, `APE` `arXiv:2502.05431`): [`frontier_arxiv_twitter.md`](../../dossiers/frontier_arxiv_twitter.md) (Sections 1.1-1.2), [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (Section 4.1)

## Zoom in

- [[SO(2) RoPE Group Homomorphism vs Causal Entanglement]]

> **Up** · [[Shared-Prefix Batched MoE Decoding]]
> **Prerequisites** · [[Zero-VRAM SWA Ring-Buffer Packing]]
> **Built From** · [[SO(2) RoPE Group Homomorphism vs Causal Entanglement]]
> **Next** · [[Read-Only DualGate Probing and Adaptive ReTree]]
