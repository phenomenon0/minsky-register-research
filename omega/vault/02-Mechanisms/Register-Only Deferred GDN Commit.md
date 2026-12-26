---
zoom_level: 2
parent: "[[Reversible Recurrent State and Deferred Commit]]"
prerequisites:
  - "[[Reversible Recurrent State and Deferred Commit]]"
children:
  - "[[Reversible Computing, Pebbling and Landauer Conditioning]]"
sources:
  - save
takeaway: "Evolving provisional Gated DeltaNet matrices in sm_86 registers (69 regs, 0 spills) over a read-only 48.000 MiB S0 slab cuts total speculative recovery storage 23.59x (12.208 MiB vs 288.000 MiB snapshot ring) and accelerates verify-plus-commit 2.27x on RTX 3090 with 0 FP32 byte drift."
epistemic_tier: "LIVE RTX 3090"
---

# Register-Only Deferred GDN Commit

In hybrid linear-attention models such as `Qwen3.5-9B`, `24` Gated DeltaNet (`GDN`) layers (`n_k = 16`, `n_v = 32`, $d_h = 128$) update a dense FP32 matrix $S_t^{(l,h)} \in \mathbb{R}^{128 \times 128}$ destructively each token, occupying $24 \times 32 \times 128^2 \times 4\text{ B} = 50{,}331{,}648\text{ B}$ (`48.000 MiB`). When speculative verification checks $M$ tokens ($M = 7$ or $8$) and accepts prefix $r \le M$, cursor rollback fails. Backward inversion $S_{t-1} = \alpha_t^{-1}(S_t - \delta_t k_t^\top)$ amplifies FP32 noise by $\alpha_t^{-1} \approx 3{,}049\times$ per step on `Qwen3.5-9B` eraser heads (`alpha_0 = 0.000328`, reaching $4.26 \times 10^{10}$ error over 4 steps), whereas a snapshot ring (`S_ring`) writes $(M - 1) \times 48.000 = 288.000\text{ MiB}$ (`301,989,888 B` at $M = 7$) to HBM per verify pass even when $r = 0$.

![[Register-Only Deferred GDN Commit.svg]]

*`q4_gdn_deferred_verify_cuda` evolves 16 state elements per thread in `sm_86` registers (69 regs, 0 spills) over read-only 48.00 MiB `S0`, streaming a 3.96 MiB rank-1 log alongside 8.25 MiB conv4 recovery before `q4_gdn_deferred_commit_cuda` replays strictly `t < r` in 580 B SMEM.*

## Mechanism & Formal Model

For layer $l \in [0, 24)$ and value head $h_v \in [0, 32)$ (sharing key head $h_k = h_v \bmod 16$), each Gated DeltaNet transition decays the matrix by scalar gate $\alpha_t \in (0, 1]$ and applies a rank-1 delta rule update:

$$S_t' = \alpha_t S_{t-1}, \qquad \delta_t = \beta_t \big(v_t - S_t' k_t\big) \in \mathbb{R}^{128}, \qquad S_t = S_t' + \delta_t k_t^\top, \qquad o_t = \frac{1}{\sqrt{128}}\Big(S_t' q_t + \delta_t (k_t^\top q_t)\Big)$$

Observe that once the post-contraction error vector $\delta_t \in \mathbb{R}^{128}$ is computed during speculative verification, advancing $S_{t-1} \mapsto S_t$ is a pure rank-1 outer product parameterized completely by $(k_t, \delta_t, \alpha_t)$ with **zero matrix-vector re-contraction**. `host/llb_qwen_gdn_deferred.cuh` exploits this decomposition in a two-phase register/SMEM pipeline (`LlbGdnDeferredLog`, `host/llb_qwen_gdn_deferred.h:48-56`):

1. **Phase 1 — Register-Resident Speculative Verify (`q4_gdn_deferred_verify_cuda`, `llb_qwen_gdn_deferred.cuh:24-99`):** Launches `Grid(32, 8, 24)` (`6,144` CTAs) with `Block(128)` (`16` matrix rows $j$ per CTA x `8` warp-sublanes `s8 = tid & 7`). Each thread loads `float4 s4[4]` (`16` FP32 matrix elements = `64 B`) **once** from `const float* __restrict__ S0` (`0 B` speculative writes to `S0`). Across $t = 0 \dots M - 1$, threads compute $S_t' k_t$, $S_t' q_t$, and $k_t^\top q_t$ via 3-step `__shfl_xor_sync(0xffffffffu, ..., m)` reductions ($m = 4, 2, 1$), update `s4[0..3]` in registers (`69` `sm_86` registers/thread, `0 B` stack, `0` spill loads/stores), emit `out_seq`, and stream `(k_log, delta_log, alpha_log)` to HBM:

$$\text{log\_bytes/tok} = 24 \times \Big(\underbrace{16 \times 128 \times 4}_{k_t\text{ (8,192 B)}} + \underbrace{32 \times 128 \times 4}_{\delta_t\text{ (16,384 B)}} + \underbrace{32 \times 4}_{\alpha_t\text{ (128 B)}}\Big) = 592{,}896\text{ B/tok}$$

2. **Complete Storage Accounting (`round4_final_signoff.md` L187, `llb_qwen_gdn_deferred.h:36-46`):** At $M = 7$, the recurrent rank-1 log totals $7 \times 592{,}896 = 4{,}150{,}272\text{ B}$ (`3.958 MiB`, a `72.76x` reduction against `288.000 MiB` `S_ring` for the recurrent log alone). Including the companion short-convolution (`conv4`) recovery buffers (`3,145,728 B` `conv_backup` + `5,505,024 B` `pre_conv_window` = `8,650,752 B` = `8.250 MiB`), complete deferred recovery storage equals **`12,801,024 B` (`12.208 MiB`)** (`14,180,352 B` = `13.523 MiB` at $M = 8$) while the `48.000 MiB` `S0` matrix stays allocated: a **`23.59x`** total recovery storage reduction (`60.208 MiB` vs `336.000 MiB` allocated VRAM, while cutting per-burst full-accept HBM read/write traffic from `384.000 MiB` to `171.747 MiB`, `-55.27%`).
3. **Phase 2 — Bit-Exact IEEE-754 Prefix Commit (`q4_gdn_deferred_commit_cuda`, `llb_qwen_gdn_deferred.cuh:103-144`):** If $r = 0$, the kernel returns immediately (`0 B` HBM traffic). For $1 \le r \le M$, each CTA stages `sk_sh[128]` (`512 B`), `sd_sh[16]` (`64 B`), and `sa_sh` (`4 B` = `580 B` total shared memory, `40` registers/thread, `0` spills) across $0 \le t < r$ and updates `s4[i]` using explicit round-to-nearest-even intrinsics `q4d_fma4_rn(delta, k4s, q4d_mul4_rn(s4, dec))` (`__fmul_rn` + `__fmaf_rn`, matched to CPU `-ffp-contract=off`), writing `S0` **once** at loop exit with **`0` FP32 byte differences** against eager step-by-step execution.

## Empirical Measurements & Receipts

Verified in `w3_gdn_deferred_cpu_receipt.json` (`59/59` CPU checks under Clang-21/GCC-15 `-ffp-contract=off` + ASan/UBSan, `17/17` bit-exact prefixes, `0` FP32 byte diffs, `4/4` negative controls incl. `Hamming == 1` sign-bit corruption, `7/7` `sm_86` zero-spill kernels) and live on RTX 3090 in `w3_gdn_deferred_rtx3090_receipt.json` (`2a7bbdf4:tests/test_qwen_gdn_unroll.c`, `Qwen3.5-9B-Q8_0.gguf`, `compute-sanitizer --tool memcheck` = `0 errors`, `8/8` GPU bit-exact prefixes, `7/7` verify outputs):

| Acceptance Regime ($M = 7$) | Ratio vs `Floor A` (`S_ring` 288 MiB) | `CI90` vs `S_ring` | Ratio vs `Floor B` (`S0` Backup + Replay) | `CI90` vs Backup |
|---|---:|---|---:|---|
| $r = 1$ (early reject) | 0.3975 (`2.52x` faster) | `[0.3913, 0.4030]` | 0.4859 (`2.06x` faster) | `[0.4801, 0.4896]` |
| $r = 4$ (mid-draft accept) | 0.4066 (`2.46x` faster) | `[0.3969, 0.4154]` | 0.4940 (`2.02x` faster) | `[0.4882, 0.4998]` |
| $r = 7$ (full accept worst case) | 0.5155 (`1.94x` faster) | `[0.5108, 0.5187]` | 0.9450 (`1.06x` faster) | `[0.9328, 0.9555]` |
| **Equal-Weight Pooled (`Gate C`)** | **0.4399 (`2.27x` faster)** | **`[0.4357, 0.4436]`** | **0.6417 (`1.56x` faster)** | **`[0.6370, 0.6460]`** |

Both pooled upper bounds cleared the frozen `Gate C` `PASS_SPEED` threshold (`<= 0.95` pooled UB, `<= 1.05` per-regime UB).

## Failure Boundaries & Scope Limits

1. **Primitive Kernel Scope:** `Gate C` times the isolated 24-layer `GDN` verify-and-commit pair (`q_seq`/`out_seq` matched across arms) rather than end-to-end `Qwen3.5-9B` decoding where attention, SwiGLU, and LM-head kernels dilute wall-clock share.
2. **Raw Sample Export Closed (`135` Timings):** While `w3_gdn_deferred_rtx3090_receipt.json` omitted raw block timings, Ceiling 6.0 Unit 2B-2 ([`w3_pi_gdn_raw135_rtx3090_receipt.json`](../../receipts/c6-silicon/w3-pi-gdn/w3_pi_gdn_raw135_rtx3090_receipt.json), `compute-sanitizer --tool memcheck`: `0 errors`) exported all `135` counterbalanced `cudaEventElapsedTime` microsecond timings (`pooled_vs_ring = 0.44404`, `2.252x`, CI90 `[0.43973, 0.44797]`; `pooled_vs_bak = 0.64794`, `1.543x`, CI90 `[0.64317, 0.65308]`), and `omega/c6_silicon/replay_gdn.py` reproduced every bootstrap CI bit-identically (`mismatches: []`, `ok: true`).
3. **External Ownership Binding:** `LlbGdnDeferredLog` omits `branch_id`, requiring `LlbOmegaTx` (`282288d2`) `TxSeal` binding in multi-worker commits.

## Primary Sources & Evidence

- `sm_86` register-resident verify and 580 B SMEM commit kernels: `2a7bbdf4:host/llb_qwen_gdn_deferred.cuh` (lines 24-146) and `host/llb_qwen_gdn_deferred.h` (lines 28-95)
- CPU exactness/zero-spill and RTX 3090 `Gate C` receipts: [`w3_gdn_deferred_cpu_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json), [`w3_gdn_deferred_rtx3090_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json), [`w3_pi_gdn_raw135_rtx3090_receipt.json`](../../receipts/c6-silicon/w3-pi-gdn/w3_pi_gdn_raw135_rtx3090_receipt.json), [`2026-12-26-w3-gdn-deferred.md`](../../prereg/2026-12-26-w3-gdn-deferred.md)
- Storage audit and raw-sample replay specification: [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md) (line 187), [`c6_round1_socratic_architecture.md`](../../astra_reviews/c6_round1_socratic_architecture.md) (Section 10)

## Zoom in

- [[Reversible Computing, Pebbling and Landauer Conditioning]]

> **Up** · [[Reversible Recurrent State and Deferred Commit]]
> **Prerequisites** · [[Reversible Recurrent State and Deferred Commit]]
> **Built From** · [[Reversible Computing, Pebbling and Landauer Conditioning]]
> **Next** · [[Reversible Computing, Pebbling and Landauer Conditioning]]
