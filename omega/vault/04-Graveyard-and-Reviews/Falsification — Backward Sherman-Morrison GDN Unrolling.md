---
zoom_level: 4
parent: "[[Reversible Computing, Pebbling and Landauer Conditioning]]"
prerequisites:
  - "[[Reversible Computing, Pebbling and Landauer Conditioning]]"
children: []
sources:
  - w2-gdn-unroll
  - w3-gdn-deferred
  - astra-round2
takeaway: "Even after closing directional key-subspace instability with a certified FP64 QR condition guard, backward Sherman-Morrison GDN unrolling requires 19.55–61.55 MiB and complex spill fallback, whereas read-only S0 deferred forward replay achieves bit-exact rollback in 12.21 MiB."
epistemic_tier: "DEMOTED-KILLED"
---

# Falsification — Backward Sherman-Morrison GDN Unrolling

Applying the algebraic Sherman-Morrison matrix inverse to undo speculative Gated DeltaNet (GDN) updates in place promises zero-snapshot rollback: mutate the live `48.000 MiB` recurrent state $S_t$ forward during $L$ draft steps, record only the rank-1 vectors $(\mathbf{k}_t, \mathbf{v}_t, \alpha_t, \beta_t)$, and run the inverse recurrence backward from $S_{t+L}$ to $S_{t+r}$ when the last $L - r$ speculative tokens are rejected. On real `Qwen3.5-9B` weights (`24` GDN layers × `32` value heads = `768` heads), this design failed twice—first numerically through catastrophic floating-point amplification, and then architecturally by Via Negativa once compared against keeping $S_0$ read-only until acceptance is decided.

![[Falsification — Backward Sherman-Morrison GDN Unrolling.svg]]

*Fast-decay Qwen3.5-9B heads (alpha_0 = 0.000328) and coherent key subspaces drive unguarded 4-step backward unrolling to 4.26e10 error, while even the 19.55–61.55 MiB QR-guarded hybrid loses strictly to 12.21 MiB bit-exact forward replay.*

## Mechanism & Formal Model

### 1. Two Sources of Backward Ill-Conditioning in IEEE-754 Binary32

Inverting the forward GDN step $S_t = \alpha_t S_{t-1}(I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top$ across $L$ steps maps $S_t \mapsto S_{t-1}$ via:

$$S_{t-1} = \frac{1}{\alpha_t}\left(S_t - \beta_t \mathbf{v}_t \mathbf{k}_t^\top\right)\left(I + \frac{\beta_t}{1 - \beta_t \|\mathbf{k}_t\|_2^2}\mathbf{k}_t \mathbf{k}_t^\top\right), \qquad M_{[1..L]}^{-1} = \prod_{j=1}^{L} \alpha_j^{-1}\left(I - \beta_j \mathbf{k}_j \mathbf{k}_j^\top\right)^{-1}$$

Two distinct mechanisms blow up the operator norm $\|M_{[1..L]}^{-1}\|_2$ in binary32:

1. **Scalar gate erasure ($\alpha_t \to 0$):** Auditing all `768` GDN heads in `Qwen3.5-9B-Q8_0.gguf` (`w2_gdn_unroll_cpu_receipt.json`) revealed `ssm_a` parameters down to `-76.995735` and minimum baseline decay `alpha0_p0 = 0.000328` (`7` heads with $\alpha_0 < 0.1$ at zero input, `61` heads $< 0.1$ at `+2.0` pre-softplus activation). Four consecutive steps near $\alpha \approx 3.28 \times 10^{-4}$ amplify $2^{-24}$ mantissa rounding by $\alpha^{-4} \approx 8.6 \times 10^{13}$, producing a measured finite max error of `4.260950e+10` at $L = 4$.
2. **Non-normal key-subspace coupling ($\beta_t \|\mathbf{k}_t\|_2^2 \to 1$):** Even when $\alpha_t = 1$ and every single-step factor $\|M_j^{-1}\|_2$ appears moderate, non-commuting rank-1 Householder-like factors over partially aligned keys $\mathcal{K} = \operatorname{span}\{\mathbf{k}_1, \dots, \mathbf{k}_L\}$ multiply non-normally (`40.99×–54.01×` extra adjacent-coherence gain caught in Astra Round 1B; alternating near-orthogonal sequences reach $\kappa(M_{[1..7]}^{-1}) = 178,972.034$). Certifying safety required an exact $L \times L$ Gram-matrix FP64 modified Gram-Schmidt QR + Gerschgorin upper bound (`llb_qwen_gdn_unroll.h:678-724`), tight to eight decimal places (`1000.00008859 >= 1000.00008853` on 3-key boundary fixtures) to spill any head exceeding $\kappa > 10^3$ into an FP32 eraser cache.

### 2. The Via Negativa Inversion (Astra Round 2 Governing Law)

In Astra Round 2 (`round2_ceiling4_socratic.md`), comparing the fully hardened backward unroller against first-principles transaction design exposed an unnecessary assumption: backward unrolling exists only because speculation was allowed to overwrite authoritative $S_0$ before acceptance was known. Enforcing the law *"Speculation cannot mutate authoritative state until its acceptance condition has been established"* replaces backward division with `Register-Only Deferred GDN Commit` (`llb_qwen_gdn_deferred.h`): hold $S_0$ (`48.000 MiB`) read-only, accumulate speculative states in `sm_86` registers (`0 B` spills) while logging forward rank-1 innovations $\boldsymbol{\delta}_m$ (`3.958 MiB` @ $M = 7$) plus `8.250 MiB` convolution state, and replay only the `0..r-1` accepted prefix forward into $S_0$.

## Empirical Measurements & Receipts

Head-to-head comparison across `w2_gdn_unroll_cpu_receipt.json` (`468/468` CPU checks) and `w3_gdn_deferred_rtx3090_receipt.json` (`2a7bbdf4`, RTX 3090 `sm_86`) demonstrates strict dominance on every engineering axis:

| Rollback Architecture (`Qwen3.5-9B`, $M = 7..8$) | Auxiliary Memory | Worst-Case Spill Fallback | Numerical Drift vs Exact Forward | Conditioning / Division Risk | Status |
|---|---|---|---|---|---|
| 6-slot FP32 Snapshot Ring (`M = 7`) | `288.000 MiB` | None (`288.000 MiB` fixed) | `0.0` (bit-exact) | None | Baseline (`1.000×` speed) |
| Naive Backward Sherman-Morrison (`L = 4`) | `2.273 MiB` (`2,383,872 B`; `4.898 MiB` w/ 42 spills) | Unbounded error | **`4.260950e+10` max abs err** | Explodes on `alpha0 = 0.000328` | **`DEMOTED-KILLED`** |
| QR-Guarded Selective Hybrid (`96`-head cap) | `19.547 MiB` (`20.50 MB`) | **`61.547 MiB`** (`>96` high-$\beta$ heads) | `2.31e-5` ($L=7$) / `4.28e-5` ($L=8$) | Requires FP64 $L \le 8$ QR guard | **`DEMOTED-KILLED` (default)** |
| **Register-Deferred Forward Commit (`M = 7`)** | **`12.208 MiB`** (`23.59×` cut) | **None (`12.208 MiB` invariant)** | **`0.0` (`8/8` GPU, `17/17` CPU bit-exact)** | **Zero division ($\alpha_t \in [0, 1]$)** | **SHIPPED (`2.273×` speed)** |

When `492` of `768` heads simultaneously enter the high-$\beta$ regime (`up_to_max = 0.9999964`), the `96`-head selective spill cap overflows and falls back to copying a full `48.000 MiB` `S0` anchor (`64,536,576 B` = `61.547 MiB` total)—consuming `5.04×` more auxiliary memory than deferred forward commit while doing strictly more work.

## Failure Boundaries & Scope Limits

1. **Surviving analytical artifact:** `llb_qwen_gdn_unroll.h` (`468/468` checks) remains in the repository strictly as a verified conditioning oracle and negative-result proof of Landauer erasure bounds; it is never invoked on live speculative or transactional commit paths (`llb_omega_tx.h` exclusively binds forward `LlbGdnDeferredLog`).
2. **Horizon boundary:** Forward rank-1 innovation replay scales linearly as `592,896 B/tok` (`+ 768 KiB/tok` pre-conv sequence), making it optimal for speculative horizons $M \le 16$ and handing off cleanly to Griewank binomial checkpoint pebbles at thousand-token agent horizons ([[Reversible Computing, Pebbling and Landauer Conditioning]]).

## Primary Sources & Evidence

- Backward unrolling & 768-head GGUF conditioning receipt: [`w2_gdn_unroll_cpu_receipt.json`](../../receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json) and [`SUMMARY.md`](../../receipts/w2-gdn-unroll/SUMMARY.md)
- Adversarial key-subspace & Via Negativa inversion audits: [`round1b_w1b_w24_audit.md`](../../astra_reviews/round1b_w1b_w24_audit.md) and [`round2_ceiling4_socratic.md`](../../astra_reviews/round2_ceiling4_socratic.md)
- Replacement RTX 3090 deferred-commit receipt: [`w3_gdn_deferred_rtx3090_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json)

> **Up** · [[Reversible Computing, Pebbling and Landauer Conditioning]]
> **Prerequisites** · [[Reversible Computing, Pebbling and Landauer Conditioning]]
> **Built From** · [[Register-Only Deferred GDN Commit]]
> **Next** · [[Minsky-Omega Architecture Atlas]]
