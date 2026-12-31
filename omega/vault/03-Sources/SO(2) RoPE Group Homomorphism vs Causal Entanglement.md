---
zoom_level: 3
parent: "[[Inverse-Query RoPE Rotation]]"
prerequisites:
  - "[[Inverse-Query RoPE Rotation]]"
children:
  - "[[Falsification — Active-SWA TQ-3.5 and Manifold Compaction]]"
sources:
  - classics
  - inv-qrot
  - lean-audit
takeaway: "Rigid block translation commutes with NeoX rotary attention via the Abelian Lie group SO(2)^(d_rot/2), whereas interior span deletion breaks multi-layer causal value conditioning and cannot be repaired by key rotation alone."
epistemic_tier: "THEORY-SOURCE"
---

# SO(2) RoPE Group Homomorphism vs Causal Entanglement

Relocating a cached key-value segment across logical token indices appears superficially identical to deleting an interior dead-end span and shifting the trailing suffix leftward. On transformer silicon, those two operations inhabit disjoint algebraic regimes. Rigid position rebasing of an independent sibling branch acts purely on positional phase angles through an orthogonal Lie group homomorphism, whereas interior span excision removes causal attention mass already integrated into downstream value projections across thirty residual layers. Confusing positional index invariance with causal activation independence corrupts multi-layer hidden states while leaving per-layer rotary inner products algebraically valid.

![[SO(2) RoPE Group Homomorphism vs Causal Entanglement.svg]]

*Planar SO(2) counter-rotation of the query vector preserves exact relative-angle inner products against immutable SWA keys, while excising an interior span leaves stale cross-token attention residuals baked into downstream value vectors.*

## Mechanism & Formal Model

In Gemma-4 26B-A4B (`L = 30`, 25 sliding-window attention layers with window $W = 1,024$ and head dimension $d_{\text{swa}} = 256$, interleaved 5:1 with 5 global folded `K=V` layers with $d_{\text{glob}} = 512$), NeoX Rotary Position Embedding (Su et al. 2024; `g4_rope_neox_apply` in `llb_gemma4.cuh:953-968`) partitions the rotated subspace into $d_{\text{rot}}/2$ independent two-dimensional planes $(x_p, x_{p + d_{\text{rot}}/2})$ with inverse frequencies $\theta_p = b^{-2p/d_{\text{rot}}}$ ($b = 10^4$ on SWA with $d_{\text{rot}} = 256$; $b = 10^6$ on global layers with `full_rope_p64_only = 1`, rotating only $128/512 = 25\%$ of dimensions). Each plane carries a representation of the one-parameter Abelian group $SO(2)$:

$$R_m^{(p)} = \begin{pmatrix} \cos(m\theta_p) & -\sin(m\theta_p) \\ \sin(m\theta_p) & \cos(m\theta_p) \end{pmatrix}, \qquad R_{a+b}^{(p)} = R_a^{(p)} R_b^{(p)}, \qquad \left(R_a^{(p)}\right)^\top = R_{-a}^{(p)}$$

When a key generated at physical position $n_{\text{gen}}$ is viewed at virtual logical position $n_{\text{virt}} = n_{\text{gen}} + \Delta$ by a query at virtual position $m$, group orthogonality transfers the phase shift $\Delta = n_{\text{virt}} - n_{\text{gen}}$ from the stored key buffer onto the transient query register:

$$\left\langle R_m \mathbf{q},\; R_{n_{\text{gen}} + \Delta} \mathbf{k} \right\rangle = \mathbf{q}^\top R_m^\top R_\Delta R_{n_{\text{gen}}} \mathbf{k} = \left\langle R_{m - \Delta} \mathbf{q},\; R_{n_{\text{gen}}} \mathbf{k} \right\rangle = \mathbf{q}^\top R_{n_{\text{virt}} - m} \mathbf{k}$$

This identity powers two distinct physical paths in `host/llb_kv_view.h:58-92` and `host/llb_gemma4_join_hogwild.h:153-215`:

1. **Global Folded `K=V` Layers (`5/30` layers, `10,240 B/tok`):** `g4_impl_qkv_norm_rope_kv_folded` stores unrotated normalized vectors $\hat{\mathbf{v}}_s = \operatorname{RMSNorm}(\mathbf{k}_s^{\text{raw}})$ in FP16 (`kv_k` is absent), applying $R_{\text{kpos}}$ on the fly during `g4_flash_decode_512_folded_paged_dpos`. Position rebasing requires `0` FLOPs, `0 B` HBM writes, and `0.0` rounding drift.
2. **SWA Layers (`25/30` layers, `200 KiB/tok`):** `kv_k` stores baked FP16 $\tilde{\mathbf{k}}_{n_{\text{gen}}} = \operatorname{fl}_{16}(R_{n_{\text{gen}}} \mathbf{k}^{\text{raw}})$ while `kv_v` remains unrotated. In `LlbKvView` (`sizeof(LlbKvView) == 320` bytes, containing 16 `LlbKvSeg` descriptors of `16 B` each: `{int32_t log_start, log_end, phys_base; uint16_t flags; int16_t rope_delta}`), setting `LLB_KV_VIEW_INV_QROT` (`1u << 6`) applies $R_{-\text{rope\_delta}}$ to the register-resident query per segment while leaving the entire `1,572,864 B` (`1.50 MiB`, 384-slot Layer-0 test slice) SWA key buffer read-only. In-place key rebasing (`g4j_swa_rope_rebase_k_batched`) instead multiplies $\tilde{\mathbf{k}}$ by $R_\Delta$ in FP16, incurring worst-case relative rounding error bounded by $(1 + \sqrt{2})u_{16} \approx 1.18 \times 10^{-3}$ ($u_{16} = 2^{-11}$).

By contrast, excising an interior span $E = [a, b)$ from a causal sequence $P \| E \| S \to P \| S$ alters the conditioning prefix of every suffix token $t \in S$. Even after exact positional rebasing $\Delta = -(b - a)$, the cached suffix hidden states $\mathbf{h}_t^{(\ell)}$ retain causal dependence on $E$ proportional to the historical attention mass $\alpha_s^{(\ell)}(E) = \sum_{j \in E} A_{s,j}^{(\ell)}$ compounded through downstream Lipschitz layer gains $\Lambda_\ell$:

$$\left\|\mathbf{h}_t^{\text{excised}} - \mathbf{h}_t^{\text{re-prefill}}\right\|_2 \le \left(\prod_{\ell=1}^{L} \Lambda_\ell\right) \cdot \left(\max_{s \in S,\; \ell} \alpha_s^{(\ell)}(E)\right) \cdot 2\|\mathbf{v}\|_\infty$$

## Empirical Measurements & Receipts

Live RTX 3090 verification on `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`ef188c83`, `compute-sanitizer --tool memcheck` `0` errors) isolates read-only inverse-query rotation against in-place SWA key rebasing and unrotated negative controls:

| Operation / Diagnostic (`RTX 3090`, `sm_86`, `n_swa = 25`) | Extra KV Bytes | Scratch Bytes | Median Latency | Numerical Drift / Verification Outcome |
|---|---:|---:|---:|---|
| Flat `LlbKvView` vs baseline runtime parity | `0 B` | `320 B` | — | Exact single-step greedy token match (`ref = 100 == view = 100`) |
| `Inv-Q-Rot` (`B = 2` multi-view, non-zero $\mathbf{q}$, $\Delta \in \{24, 96\}$) | `0 B` | `2,952 B` | `10.240 µs/layer` | `2.421439e-08` max abs error; `1,572,864 B` keys bit-identical |
| Unrotated $\Delta = 0$ negative control (`B = 2` multi-view) | `0 B` | `2,952 B` | — | `(7.331e-02, 5.123e-02)` error (confirms non-trivial phase sensitivity) |
| Hogwild 16-token in-place SWA key rebase (`25` layers) | `0 B` | `12 B` | `9.216 µs` | FP16 in-place `kv_k` mutation (`1.5625 MiB` K-only) |
| Parallel `JOIN` $3 \times 64$ (`192`-token) SWA key rebase | `0 B` | `36 B` | `55.296 µs` | FP16 in-place `kv_k` mutation (`18.75 MiB` K-only) |
| Full-window `1,024`-token SWA key rebase (`25` layers) | `0 B` | `12 B` | `273.408 µs` | `100.0 MiB` K-only (`200.0 MiB` read+write, `767 GB/s` decimal / `714 GiB/s` binary) |

Note the workload scope boundary: `10.240 µs` measures single-layer `B = 2` kernel execution excluding cross-segment reduction, whereas `55.296 µs` and `273.408 µs` span all 25 SWA layers.

## Failure Boundaries & Scope Limits

Three mathematical and verification boundaries constrain `SO(2)` rebasing:

1. **Causal entanglement under interior deletion:** For parallel sibling `JOIN` ($P \| B_1$ and $P \| B_2 \mapsto P \| B_1 \| B_2$), neither sibling ever attended to an excised span ($\alpha^{\text{excised}} \equiv 0$), making `JOIN` a sound parallel-context representation. For sequential interior deletion $P \| E \| S \to P \| S$, SWA attention mass $\alpha^{\text{SWA}}_t(E)$ vanishes only once $b \le T - W$ across a single layer (and $5W = 5,120$ tokens across 5 stacked SWA layers), while the 5 global layers retain non-zero coupling whenever $\alpha^{\text{glob}}_s(E) > 0$, requiring short-suffix re-prefill or `Portal` masking (`portal_mask[4]`) prior to suffix generation.
2. **RoPE non-commutation with monolithic Hadamard transforms:** Because $H_{512} R_m \neq R_m H_{512}$, applying a monolithic 512-dimensional Walsh-Hadamard transform before on-the-fly global RoPE induces `8.639695e-01` inner-product error (`w2_qjl_cpu_receipt.json`), forcing block-factored quantization to separate the `128` rotated dimensions from the `384` unrotated dimensions (`7.152557e-07` max diff).
3. **Formal proof gap:** Per `lean_coverage_review.md` §4, `Multimodal.lean` proves abstract 2D dot-product rotation invariance (`mrope_rot_pair_dot`), but `llb_gemma4_join_hogwild.h` currently has `ZERO` end-to-end Lean 4 theorems covering multi-segment `LlbKvView` resolution or asynchronous GPU publication barriers.

## Primary Sources & Evidence

- Mathematical derivation & perturbation bounds: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§4.1, Theorems 4.1–4.2; Su et al. 2024 RoFormer)
- Live RTX 3090 inverse-query rotation receipt: [`w3_inv_qrot_rtx3090_receipt.json`](../../receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json) (`ef188c83:host/llb_kv_view.h`, `host/llb_gemma4_join_hogwild.h`)
- RoPE-Hadamard non-commutation receipt: [`w2_qjl_cpu_receipt.json`](../../receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json)
- Formal verification boundary: [`lean_coverage_review.md`](../../astra_reviews/lean_coverage_review.md) (§2, §4)

## Zoom in

- [[Falsification — Active-SWA TQ-3.5 and Manifold Compaction]]

> **Up** · [[Inverse-Query RoPE Rotation]]
> **Prerequisites** · [[Inverse-Query RoPE Rotation]]
> **Built From** · [[Inverse-Query RoPE Rotation]]
> **Next** · [[Read-Only DualGate Probing and Adaptive ReTree]]
