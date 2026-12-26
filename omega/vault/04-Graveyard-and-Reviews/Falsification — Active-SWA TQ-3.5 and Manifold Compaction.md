---
zoom_level: 4
parent: "[[SO(2) RoPE Group Homomorphism vs Causal Entanglement]]"
prerequisites:
  - "[[SO(2) RoPE Group Homomorphism vs Causal Entanglement]]"
  - "[[Two-Tier Hybrid KV Quantization]]"
children: []
sources:
  - w2-qjl
  - w2-attention-matching
takeaway: "Sub-4-bit TQ-3.5 quantization on the active SWA window triggers 92/120 MoE router expert flips, and 16x closed-form K=V manifold compaction retains 1.6905 nats of logit KL divergence, demoting both from lossless runtime defaults to opt-in lossy codecs."
epistemic_tier: "DEMOTED-KILLED"
---

# Falsification — Active-SWA TQ-3.5 and Manifold Compaction

Aggressive KV-cache compression methods frequently appear lossless on smooth perplexity averages while silently corrupting discrete sparse Mixture-of-Experts (MoE) routing decisions and downstream next-token argmax choices. In `Gemma-4 26B-A4B` (`30` layers, `128` routed experts, top-$k = 8$ active per layer, `25` local SWA layers with `W = 1,024`, `5` folded Global `K=V` layers with `hd = 512`), two aggressive compression candidates were tested for default online deployment: (1) forcing `3.5`-bit `TurboQuant-3.5` (`TQ-3.5`, PolarQuant + 1-bit Quantized Johnson-Lindenstrauss sign sketch) onto the active `W = 1,024` SWA window, and (2) collapsing committed `1,024`-token Global `K=V` spans into $m \in \{16, 32, 64\}$ anchor slots via closed-form `K=V`-manifold Attention Matching (`COMMIT_COMPACT`). Both failed lossless equivalence gates and were permanently demoted from default inference paths.

![[Falsification — Active-SWA TQ-3.5 and Manifold Compaction.svg]]

*Forcing TQ-3.5 onto the active 1,024-token SWA window flips 92 of 120 MoE top-8 expert slots (versus 0/120 for H-Q8_0+1b QJL), while 64-anchor K=V manifold compaction retains 1.6905 nats of live Gemma-4 logit KL divergence.*

## Mechanism & Formal Model

### 1. Why Active-SWA `TQ-3.5` Corrupts Sparse Top-8 MoE Routing

In Gemma-4 Global layers (`hd = 512`, `full_rope_p64_only = 1`), `384` of `512` dimensions carry zero rotary phase, allowing a block-factored Fast Walsh-Hadamard Transform (FWHT, $H_{128}$ blocks; `llb_gemma4_qjl.h:266-411`) to smooth `25×` channel outliers with `7.152557e-7` factorization drift (whereas a monolithic $H_{512}$ fails to commute with partial RoPE at `0.86397` error). Compressing those folded Global pages to `TQ-3.5` (`2,240 B/tok` = `2.1875 KiB/tok`, a `4.571×` cut vs `10,240 B` folded FP16 and `9.143×` vs `20,480 B` dual FP16, fitting `128K` tokens in `280.000 MiB`) introduces inner-product standard deviation $\sigma_{\text{ip}} \approx 0.533\text{–}0.936$, which is diluted across thousands of distant Global context tokens.

By contrast, the `25` local SWA layers dominate immediate syntactic and algebraic token transitions, and the top-8/9 MoE router margin in mid-band layers averages only `m_route = 0.076` logits (`w1_suffix_batch_receipt.json`). Perturbing active SWA attention outputs by $\Delta \mathbf{o}_\ell$ shifts pre-softmax router logits by $W_{\text{gate}} \Delta \mathbf{o}_\ell$; whenever $\|W_{\text{gate}} \Delta \mathbf{o}_\ell\|_\infty > m_{\text{route}}(\ell)/2 \approx 0.038$, discrete expert selection bifurcates and cascades across subsequent layers. Pairing Walsh-Hadamard `H-Q8_0` with a 1-bit QJL residual sign sketch (`114.0625 MiB` for `W = 1,024` vs `200.000 MiB` FP16) shrinks inner-product RMSE `185×` relative to `TQ-3.5` (`2.881e-3` vs `5.329e-1` on `25×` outlier benchmarks), keeping perturbations strictly below the MoE router margin.

### 2. Closed-Form `K=V`-Manifold `COMMIT_COMPACT` Partition Residual

Standard unconstrained Attention Matching (`arXiv:2602.16284`, `Treatment C`) fits separate synthetic keys and values, breaking Gemma-4's `K_cached = c_l R_pos(V_cached)` identity ($c_\ell \approx 0.0623$, verified to `0.00e+00` tensor diff on `Gemma4ForCausalLM`) and doubling storage to `2,050 B/slot`. `COMMIT_COMPACT` (`Treatment B`, `test_kv_manifold_compact.py`) preserves the folded `K=V` manifold (`1,026 B/slot`) by selecting $m$ medoid anchors $\{v_{j_1}, \dots, v_{j_m}\}$ and solving for non-negative FP16 log-mass weights $\beta_r = \ln w_r$ (`+2 B/slot`) via Jensen-corrected Hadamard-Gram NNLS followed by 4-step Log-Sum-Exp Gauss-Newton refinement:

$$\hat{\mathbf{o}}(\mathbf{q}) = \frac{\sum_{r=1}^m \exp\!\big(\langle \mathbf{q}, c_\ell R_{p_r}\mathbf{v}_{j_r}\rangle + \beta_r\big)\mathbf{v}_{j_r}}{Z_{\text{outside}}(\mathbf{q}) + \sum_{r=1}^m \exp\!\big(\langle \mathbf{q}, c_\ell R_{p_r}\mathbf{v}_{j_r}\rangle + \beta_r\big)}$$

While $\beta_r$ repairs the partition-function collapse of $\beta = 0$ token eviction (`H2O`), rank-$m$ projection of an $n = 1,024$-token span with $m \ll n$ still incurs an irreducible subspace approximation floor whenever downstream queries probe directions orthogonal to the $m$ retained anchors.

## Empirical Measurements & Receipts

Both failure boundaries were quantified in deterministic CPU and RTX 3090 experiments (`w2_qjl_cpu_receipt.json`, `w2_qjl_rtx3090_receipt.json` @ `27f44f70`, and `w2_am_cpu_receipt.json` @ `03cbd4f4`):

| Compression Configuration | Footprint (`W=1,024` / Global) | Router Flips (`120` slots) | Step-0 / Live Logit KL | Greedy / Top-1 Match | Disposition |
|---|---|---|---|---|---|
| `H-Q8_0 + 1b QJL` SWA + `TQ-3.5` Global | `114.0625 MiB` + `2.1875 KiB/tok` | `0 / 120` (`0.00%`) | `2.684e-5` (`2.567e-5` SWA-only; `5.89e-3` max TF) | `16 / 16` (`100.0%`) | **KEPT** (two-tier codec) |
| Unrotated `Q8_0` SWA + FP16 Global | `106.250 MiB` + `10.000 KiB/tok` | `17 / 120` (`14.17%`) | `3.718e-3` (`138.5×` vs two-tier; `144.8×` vs SWA-only) | `16 / 16` | Demoted vs `H-Q8_0+QJL` |
| **Forced `TQ-3.5` on Active SWA** | `43.750 MiB` + `2.1875 KiB/tok` | **`92 / 120` (`76.67%`)** | **`1.918e-1` (`7,146×` vs two-tier; `7,470×` vs SWA-only)** | **`3 / 16` (`18.8%`)** | **`DEMOTED-KILLED`** |
| **`COMMIT_COMPACT` (`B @ m=32`, `31.94×`)** | `32.06 KiB` / KV head (`1,024 -> 32`) | MoE `23 / 32` match | **`2.3537` nats** (`Suite 2` live toy; `16/16` clues) | **`24 / 32` (`75.0%`)** | **`DEMOTED-KILLED` (default)** |
| **`COMMIT_COMPACT` (`B @ m=64`, `15.97×`)** | `64.12 KiB` / KV head (`1,024 -> 64`) | MoE `24 / 32` match | **`1.6905` nats** (`Suite 2`; `Suite 1` `|dlogZ| = 0.543`) | **`24 / 32` (`75.0%`)** | **`DEMOTED-KILLED` (default)** |

On live `Gemma4ForCausalLM` (`Suite 2`), `COMMIT_COMPACT` outperformed iso-byte decoupled `AM` at `16 KiB` (`16/16` vs `7/16` clues) and `32.1 KiB` (`KL 2.3537` vs `3.3853`), yet `1.6905` nats of logit divergence and `25%` top-1 token disagreement at `m = 64` violate near-lossless continuation invariance.

## Failure Boundaries & Scope Limits

1. **Synthetic tensor scope of `W2-2` router benchmark:** The `120`-slot MoE router-flip table and RTX 3090 `compute-sanitizer` kernel check (`1.257e-8` SWA / `1.025e-5` Global CPU-GPU max diff at `341.668 µs`) ran on controlled `25×`-outlier synthetic tensors rather than a `2,304`-position natural-corpus `v2core.py` probability-margin sweep.
2. **Surviving role:** `TQ-3.5` remains confined strictly to evicted Global pages (`> W = 1,024`), and `COMMIT_COMPACT` is archived purely as an optional extreme-budget associative-memory codec rather than a transactional `COMMIT` default.

## Primary Sources & Evidence

- Active-SWA `TQ-3.5` & `H-Q8_0+1b QJL` receipts: [`w2_qjl_cpu_receipt.json`](../../receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json), [`w2_qjl_rtx3090_receipt.json`](../../receipts/w2-turboquant-qjl/w2_qjl_rtx3090_receipt.json), and [`SUMMARY_RTX3090.md`](../../receipts/w2-turboquant-qjl/SUMMARY_RTX3090.md) (`27f44f70:host/llb_gemma4_qjl.h`)
- `K=V`-Manifold `COMMIT_COMPACT` receipts: [`w2_am_cpu_receipt.json`](../../receipts/w2-attention-matching/w2_am_cpu_receipt.json) and [`SUMMARY.md`](../../receipts/w2-attention-matching/SUMMARY.md)

> **Up** · [[SO(2) RoPE Group Homomorphism vs Causal Entanglement]]
> **Prerequisites** · [[SO(2) RoPE Group Homomorphism vs Causal Entanglement]], [[Two-Tier Hybrid KV Quantization]]
> **Built From** · [[Two-Tier Hybrid KV Quantization]]
> **Next** · [[Reversible Recurrent State and Deferred Commit]]
