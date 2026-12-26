# W2-2 Receipt Summary — Unbiased `H-Q8_0+1b QJL` & Block-Structured `TurboQuant-3.5`

- **Branch:** `exp/omega-w2-turboquant-qjl` (worktree `/home/omen/worktrees/eureka-minsky-omega-qjl`, branched off `a78db5ace51900e49a0262b2911a5396ec8c9751`)
- **JSON Receipt:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json` (`sha256: 998041495ff025f8f379099023e6685400a6c3c22f4302c8d6b49107c8603dca`)
- **GPU Calls Executed:** `0` (`test_gemma4_qjl_cuda --gpu-bench` compiled with `nvcc -O3 -arch=sm_86`, `0 B` stack frame and `0 B` register spills across all 3 kernels, armed for RTX 3090 verification)

## 1. Committed Source & Scratch Binary SHA-256 Digests

| Artifact | Path | SHA-256 |
|---|---|---|
| Header (C11 + CUDA `sm_86`) | `host/llb_gemma4_qjl.h` | `8c34617aeb23ce18b795674ee58e40079ed46f14457d7af04b1f3c630dad35ae` |
| Verification & Benchmark Suite | `tests/test_gemma4_qjl.c` | `9e892c54c831db81bc8fc00c78d314a811a4b96e1627f6d46f39db418bd73469` |
| Clang-21 `-O2 -Werror` Binary | `/tmp/minsky-omega-build/w2-turboquant-qjl/test_gemma4_qjl_clang` | `1c96069f0892e6b5168bd9b5e78093bb4179205a431381ea357359aefa3ac367` |
| GCC-15 `-O2 -Werror` Binary | `/tmp/minsky-omega-build/w2-turboquant-qjl/test_gemma4_qjl_gcc` | `62cc32cf9c13dd204512b18e12c0f165ce251ab41151ae0d8e4623506c99ddc3` |
| Clang-21 ASan+UBSan+LSan Binary | `/tmp/minsky-omega-build/w2-turboquant-qjl/test_gemma4_qjl_asan` | `d8717b18f5f7851ceac1198e5e9a0728adcd2803c60a0a8091592cf21af2dde4` |
| NVCC 13.1 `sm_86` Armed Binary | `/tmp/minsky-omega-build/w2-turboquant-qjl/test_gemma4_qjl_cuda` | `94f81825b45b0f61f98717823c5896e200c1b9103fc6b2cad7574d1fba0d3ad6` |

## 2. Key Mathematical & Hardware Findings

1. **Exact Gemma-4 26B-A4B Memory Geometry (`_Static_assert` Verified):**
   - **`Block-Structured TurboQuant-3.5` (`LlbGlobalHeadTQ35_512 = 224 B/head`):** `4 × 56 B` blocks (`2 B` FP16 RMS scale + `2 B` FP16 `gamma_r` + `4 B` 32-bit 1-bit QJL sketch + `48 B` `128 × 3-bit` analytic $\operatorname{Beta}(63.5, 63.5)$ Lloyd-Max centroids). Across Gemma-4 26B's `5` Global layers × `2` KV heads (`10` heads/tok): **exact `2,240 B/tok = 2.1875 KiB/tok` (`2.19 KiB/tok`) = `9.1429×` smaller than `20.000 KiB/tok` stock dual-FP16** (`4.5714×` smaller than `10.000 KiB/tok` folded FP16; **`280.00 MiB` at `128K` context**).
   - **`H-Q8_0 + 1-bit QJL` (`LlbSwaKeyHQ8Qjl256 = 312 B/head` K + `LlbSwaVecHQ8_256 = 272 B/head` V):** `114.063 MiB` across all `25` SWA layers at `W = 1024` (vs `200.000 MiB` FP16), using `128`-wide FWHT to destroy `25×` channel outliers + `4` sub-block-32 FP16 scales so white-noise granularity matches `Q8_0` (`136 B/128d`) with zero penalty.
2. **RoPE-vs-Hadamard Block Factorization (`0` Inner-Loop FWHTs on `384/512` Dims):**
   - Partitioning Global `hd=512` into `blk_rope` (`128` interleaved NeoX RoPE dims `[0..63] ∪ [256..319]`) and `blk_unrot[0..2]` (`3 × H_128` on `[64..191]`, `[192..255] ∪ [320..383]`, `[384..511]`) matches full per-token unpack + NeoX RoPE to **`7.153e-7`** max diff with **`0` inner-loop inverse FWHTs on `75%` of dims**, while monolithic $H_{512}$ fails to commute with NeoX RoPE (`err = 0.864`).
3. **2-Stage Orthogonal Rademacher-Hadamard QJL + Exact Finite-$d$ Spherical Constant:**
   - Using $S_{\text{orth}} = (H_{128} D_{\sigma_3}/\sqrt{128})(H_{128} D_{\sigma_2}/\sqrt{128}) \in O(128)$ (`48 B` zero-float basis) cancels cross-subspace variance (`2.45×` lower std than non-orthogonal Gaussian-diagonal JL, cutting single-pair RMSE strictly below `H-Q8_0`), and exact spherical scale $c_{\text{QJL}}(m, 128) = \frac{127\sqrt{\pi}\Gamma(63.5)}{2 m \Gamma(64)}$ (`0.110562215f` @ `m=128`, `0.442248860f` @ `m=32`) removes finite-$d$ Stirling bias (`1-sparse` delta bias `0.0041` vs `0.2533` for 1-stage Rademacher).
   - **10,000-Seed Fixed-Key Unbiasedness (`peak/bg_rms = 25.00×`):** `H-Q8_0+1b QJL` slashes bias `115×` below `H-Q8_0` (`4.957e-5` vs `5.706e-3`) and `230×` below `Q8_0` (`1.138e-2`) while cutting RMSE (`3.549e-3` vs `5.706e-3` `H-Q8_0` and `1.138e-2` `Q8_0`). On Global `hd=512` (`kpos=1337`), `TQ-3.5` QJL cuts 3-bit Lloyd-Max MMSE shrinkage bias **`410×`** (`5.511e-1 -> 1.345e-3`).
   - **10,000-Pair Varied `25×` Outlier Ensemble:** `H-Q8_0+1b QJL` cuts SWA RMSE **`6.59×`** vs `Q8_0` (`2.881e-3` vs `1.899e-2`, `rel_rmse = 6.360e-4`) and mean bias **`13.2×`** (`2.226e-5` vs `2.948e-4`).
4. **120-Slot (`30`-Layer × `4` Steps) `128`-Expert Top-8 MoE Router-Flip & Greedy AR Benchmark:**
   - `Q8_0_SWA_unrotated`: `17/120` flips (`14.2%`), `step0_kl = 3.718e-3`, `max_kl = 2.476e-2`.
   - `H-Q8_0_SWA_no_QJL`: `3/120` flips (`2.5%`), `step0_kl = 3.919e-3`, `AR = 8/16`.
   - **`H-Q8_0+1b_QJL_SWA`:** **`0/120` flips (`0.0%`)**, **`step0_kl = 2.567e-5` (`144.8×` lower than `Q8_0`, `152.7×` lower than `H-Q8_0` without QJL)**, **`16/16` exact greedy AR**.
   - **`FP16_SWA + TQ-3.5_Global` (`2.19 KiB/tok`):** `4/120` flips (`0` on step 0), **`step0_kl = 1.757e-6`**, **`16/16` exact greedy AR**.
   - **`Full Hybrid (H-Q8_0+1b_QJL SWA + TQ-3.5 Global)`:** **`0/120` flips (`0.0%`)**, **`step0_kl = 2.684e-5`**, **`16/16` exact greedy AR**.
   - *Honest Via Negativa Ablation (`TQ-3.5` forced onto active SWA):* `92/120` flips (`step0_kl = 1.918e-1`, `AR = 3/16`), confirming `H-Q8_0+1b QJL` is required on active SWA while `TQ-3.5` compresses long-context Global KV `9.14×`.
5. **NVCC 13.1 `sm_86` `ptxas` Audit:**
   - `llb_cu_pack_swa256_hq8_qjl_k`: `37` regs, **`0 B` stack, `0 B` spills**.
   - `llb_cu_flash_decode_swa256_hq8_qjl_k`: `72` regs, **`0 B` stack, `0 B` spills**.
   - `llb_cu_flash_decode_folded512_tq35_k`: `128` regs, **`0 B` stack, `0 B` spills**.

## SUMMARY

`W2-2` (`host/llb_gemma4_qjl.h` + `tests/test_gemma4_qjl.c`) passes **`27/27`** checks (`0` warnings, `0` ASan/UBSan/LSan errors, `0 B` CUDA stack/register spills, `0` GPU calls executed): `H-Q8_0 + 1-bit QJL` eliminates SWA MoE router flips (`17/120 -> 0/120`, `144.8×` step-0 KL reduction to `2.567e-5`, `16/16` greedy AR), and `Block-Structured TurboQuant-3.5` compresses Gemma-4 folded Global KV `9.1429×` vs dual-FP16 to **`2.1875 KiB/tok` (`280.00 MiB` @ 128K)** with `0` inner-loop FWHTs on `384/512` dims, `410×` MMSE bias reduction, `0/120` hybrid flips (`step0_kl = 2.684e-5`), and `16/16` greedy AR.
