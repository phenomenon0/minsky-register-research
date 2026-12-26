---
zoom_level: 3
parent: "[[Register-Only Deferred GDN Commit]]"
prerequisites:
  - "[[Register-Only Deferred GDN Commit]]"
children:
  - "[[Falsification — Backward Sherman-Morrison GDN Unrolling]]"
sources:
  - classics
  - gdn-deferred
  - gdn-unroll
takeaway: "Landauer phase-space contraction makes backward Gated DeltaNet inversion exponentially ill-conditioned on fast-decay heads, making read-only S0 forward innovation replay and Griewank binomial pebbling strictly superior to algebraic unrolling."
epistemic_tier: "THEORY-SOURCE"
---

# Reversible Computing, Pebbling and Landauer Conditioning

Rolling back an autoregressive transformer cache requires only decrementing a write cursor because append-only key-value tables never overwrite historical rows. Hybrid linear-recurrent models such as Qwen3.5-9B (`24` Gated DeltaNet layers interleaved with `8` attention layers) violate this bijectivity: every speculative token mutates a `48.000 MiB` FP32 recurrent matrix state $S_t$ and a `3.000 MiB` `conv1d` delay line in place. Restoring an earlier state after speculative rejection forces a choice among three classical mechanisms from the physics of computation: algebraic inverse unrolling (Landauer 1961), ring-buffer snapshot duplication, or read-only anchor preservation paired with logarithmic checkpoint pebbling (Bennett 1973, 1989; Griewank & Walther 2000).

![[Reversible Computing, Pebbling and Landauer Conditioning.svg]]

*Jacobian contraction across dissipative GDN steps amplifies floating-point rounding noise exponentially in reverse, whereas deferred forward innovation logs and binomial checkpoint pebbles bound recovery error to zero without linear VRAM blowup.*

## Mechanism & Formal Model

In Qwen3.5-9B (`24` GDN layers, `n_k_heads = 16`, `n_v_heads = 32`, `head_dim = 128`, total `768` value heads), each head evolves its $128 \times 128$ state matrix $S_t \in \mathbb{R}^{128 \times 128}$ via a contractive rank-1 Householder-like affine transition:

$$S_t = \alpha_t S_{t-1}\left(I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top = S_{t-1} M_t + \boldsymbol{\delta}_t \mathbf{k}_t^\top, \qquad \alpha_t \in (0, 1],\; \beta_t \in (0, 2)$$

where $M_t = \alpha_t(I - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ has exact determinant $\det(M_t) = \alpha_t^{128}(1 - \beta_t \|\mathbf{k}_t\|_2^2)$. By Landauer's principle of logical irreversibility (Landauer 1961; Feynman 1982), although $M_t$ admits an algebraic Sherman-Morrison inverse whenever $\alpha_t > 0$ and $\beta_t \|\mathbf{k}_t\|_2^2 \neq 1$, dissipative phase-space contraction erases $\Delta H_t = -\log_2|\det(M_t)| = -128\log_2\alpha_t - \log_2|1 - \beta_t\|\mathbf{k}_t\|_2^2|$ bits of floating-point dynamic range per head per step. Reversing $L$ steps multiplies IEEE-754 binary32 rounding noise ($\varepsilon_{\text{mach}} = 2^{-24}$) by the inverse operator condition product:

$$\kappa(L) = \left\|\left(\prod_{j=1}^{L} M_j\right)^{-1}\right\|_2 \le \prod_{j=1}^{L} \frac{1}{\alpha_j} \max\!\left(1,\; \frac{1}{|1 - \beta_j \|\mathbf{k}_j\|_2^2|}\right)$$

To eliminate backward conditioning blowup entirely during $M$-token speculative bursts (`M = 7`), Ceiling 5.0 Primitive I (`host/llb_qwen_gdn_deferred.h:36-55`) enforces a strict read-only anchor law: speculative verification holds $S_0$ (`50,331,648 B = 48.000 MiB`) immutable in HBM, advances recurrent state purely inside `sm_86` warp registers (`0 B` stack, `0 B` spills), and appends compact forward innovation tuples to `LlbGdnDeferredLog`:

1. **Per-step innovation log (`592,896 B/tok`):** `k_log` (`24 × 16 × 128 × 4 = 196,608 B`) + `delta_log` (`24 × 32 × 128 × 4 = 393,216 B`) + `alpha_log` (`24 × 32 × 4 = 3,072 B`), totaling `4,150,272 B` (`3.958 MiB`) across `M = 7` steps (`72.76×` smaller than a 6-slot `288.000 MiB` snapshot ring).
2. **Full causal recovery footprint (`12,801,024 B = 12.208 MiB`):** Adding `conv_backup_bytes` (`3,145,728 B = 3.000 MiB`) and `pre_conv_seq_bytes` (`7 × 24 × 8,192 × 4 = 5,505,024 B = 5.250 MiB`, totaling `8.250 MiB` of `conv1d` recovery state per `llb_qwen_gdn_deferred.h:74` and `w3_gdn_deferred_cpu_receipt.json`) yields a `23.59×` total auxiliary VRAM cut versus the `288.000 MiB` snapshot ring while reducing full-accept HBM traffic from `384.0 MiB` to `171.747 MiB` (`-55.27%`).

For long-horizon arbitrary rollback across $N = T_{\text{tok}} / \Delta$ macro-blocks ($\Delta = 1,024$ tokens), Bennett's recursive $k$-ary pebbling (Bennett 1989) uses $S = (k-1)\log_k N + 1$ pebbles in $W = N^{\log_k(2k-1)}$ steps, while Griewank's Revolve binomial schedule (Griewank & Walther 2000) achieves the exact information-theoretic optimum for forward-only replay with $s$ pebbles (`14.25 MiB` `HYBRID_Q8` GDN state each) and at most $r$ block recomputations:

$$N_{\max}(s, r) = \binom{s + r}{s}, \qquad \tau_{\text{next}} = \tau_{\text{cur}} + \binom{s + r - 1}{s - 1}$$

At $s = 17, r = 3$, $\binom{20}{17} = 1,140$ blocks (`1,167,360` tokens) require only `242.25 MiB` VRAM (`1.0%` of an RTX 3090, `67.1×` below `15.86 GiB` linear checkpointing across all `1,140` blocks).

## Empirical Measurements & Receipts

Direct weight inspection of `/mnt/storage/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf` (`768` heads, `w2_gdn_unroll_cpu_receipt.json`) and live RTX 3090 `W3-PI` kernel execution (`2a7bbdf4`, `w3_gdn_deferred_rtx3090_receipt.json`) confirm the conditioning cliff and forward-replay advantage:

| Regime / Mechanism | Auxiliary Recovery Footprint | Precision / Parity vs Oracle | Latency Ratio vs `288 MiB` Ring (CI90) |
|---|---:|---|---|
| Naive unguarded Sherman-Morrison (`L = 4`, real $\alpha_0 = 3.28 \times 10^{-4}$) | `2.273 MiB` (`2,383,872 B`) log | `4.260950e+10` max abs error (catastrophic) | — |
| Certified FP64 Gerschgorin+QR selective hybrid (`L = 8`, `96`-head spill cap) | `19.547 MiB` (`20,496,384 B`) | `4.284084e-05` max abs error (`83` heads spilled) | CPU reference (`468/468` checks) |
| `Q8_0` full-snapshot compression | `114.000 MiB` (8-slot ring) | `7.915628e-02` max abs error (`5.36e-03` rel Frob) | — |
| **Register-Only Deferred GDN Commit (`M = 7`, `r = 1` accept)** | **`12.208 MiB` (`12,801,024 B`)** | **`8/8` GPU & `17/17` CPU bit-exact (`0.0` diff)** | **`0.3975` (`[0.3913, 0.4030]`, `2.52×` faster)** |
| **Register-Only Deferred GDN Commit (`M = 7`, `r = 4` accept)** | **`12.208 MiB` (`12,801,024 B`)** | **`8/8` GPU & `17/17` CPU bit-exact (`0.0` diff)** | **`0.4066` (`[0.3969, 0.4154]`, `2.46×` faster)** |
| **Register-Only Deferred GDN Commit (`M = 7`, pooled `r ∈ {1,4,7}`)** | **`12.208 MiB` (`12,801,024 B`)** | **`0` non-finite, `0` sanitizer memcheck errors** | **`0.4399` (`[0.4357, 0.4436]`, `2.27×` faster)** |

## Failure Boundaries & Scope Limits

1. **Isolated kernel vs full-model scope:** The `0.4399` (`2.27×`) RTX 3090 latency ratio measures the 24-layer GDN recurrent verification + commit block kernel against the 6-snapshot HBM ring baseline (`0.6417` vs full backup replay); end-to-end Qwen3.5-9B token throughput depends on the amortized draft acceptance rate $r/M$, where $r = 7$ full acceptance narrows the ratio against backup replay to `0.9450` (`[0.9328, 0.9555]`).
2. **Raw timing array gap & Lean formal gap:** The Wave 3 receipt `w3_gdn_deferred_rtx3090_receipt.json` serialized bootstrap CI90 summaries without the 135 raw per-trial GPU timestamps (remediated in `C6-SILICON` Unit 2B-2 `test_qwen_gdn_unroll.c --gpu-receipt-json`). Per `lean_coverage_review.md` §2 and §5.3, `GDNRecurrence.lean` models integer distributivity and 1-off snapshot indexing rather than IEEE-754 binary32 rounded `LlbGdnDeferredLog` prefix replay.
3. **Binomial pebbling horizon:** The Griewank $\binom{s+r}{s}$ schedule above is an exact information-theoretic schedule derived from measured `14.25 MiB` `HYBRID_Q8` GDN pebble footprints; full 1M-token live Qwen execution remains unrun in this campaign.

## Primary Sources & Evidence

- Landauer (1961), Bennett (1973, 1989), Griewank & Walther (2000) derivations: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§2.1–§2.2, Theorem 2.1)
- Live RTX 3090 Deferred GDN Commit receipt: [`w3_gdn_deferred_rtx3090_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json) (`2a7bbdf4:host/llb_qwen_gdn_deferred.h`)
- Real Qwen3.5-9B 768-head $\alpha_0$ audit & Sherman-Morrison guard receipt: [`w2_gdn_unroll_cpu_receipt.json`](../../receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json)
- Formal coverage audit: [`lean_coverage_review.md`](../../astra_reviews/lean_coverage_review.md) (§2, §5.3)

## Zoom in

- [[Falsification — Backward Sherman-Morrison GDN Unrolling]]

> **Up** · [[Register-Only Deferred GDN Commit]]
> **Prerequisites** · [[Register-Only Deferred GDN Commit]]
> **Built From** · [[Register-Only Deferred GDN Commit]]
> **Next** · [[Falsification — Backward Sherman-Morrison GDN Unrolling]]
