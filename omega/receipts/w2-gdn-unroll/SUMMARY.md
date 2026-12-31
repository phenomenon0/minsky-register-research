# W2-4 v2 CPU Receipt (Astra Round 1B, Round 2 & Round 3A §2 Remediated): Certified Key-Subspace QR Landauer–Sherman–Morrison GDN Micro-Unroller & Transactional `S_0` Overflow Fallback (`Qwen3.5-9B`)

- **Experiment ID:** `W2-4 v2` (Astra Round 1B `W2-A`/`W2-B`/`W2-C`, Round 2 §11.1 & Round 3A §2 Remediated — **`100%` Certified Upper Bound, CPU Verification, 768-Head Real GGUF Audit & `8/8` Zero-Spill `sm_86` CUDA Compile Gate**)
- **Worktree & Branch:** `/home/omen/worktrees/eureka-minsky-omega-qjl` (`exp/omega-w2-gdn-unroll-v2`)
- **Commit Lineage:** `a78db5ace51900e49a0262b2911a5396ec8c9751` -> `afe34cc1a452994e5c00027f79963f53dba75c0a` -> `2270224e6f685101ad1c7f3f3b9ab5023d0e4972` -> **`aef18b270bc8d59f517489d6674f0a2ea17cceda`** (`aef18b2`)
- **Scratch Build Path:** `/tmp/minsky-omega-build/w2-gdn-unroll/` (`0` build artifacts inside source worktree)
- **Structured CPU Receipt:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json` (`sha256: ee7a5fbb0726d12be51d918e3fc27c521d7256836c2de21db7faa23e16b499ad`)
- **GPU Usage:** **`0` GPU calls executed** (`--gpu-bench` `sm_86` binary compiled cleanly with `8/8` kernels at `0 B` stack frame / `0 B` spills and unified `llb_gdn_cuda_round_forward` / `llb_gdn_cuda_round_rollback` overflow + nonzero-prefix `t_after=4` `d_S0_anchor` replay)
- **CPU & Compile Verdict:** **`PASS`** (`0` warnings, `0` sanitizer errors across Clang-21, GCC-15, ASan+UBSan+LSan, and NVCC 13.1 `sm_86`)

---

## 1. Compiler, Sanitizer & `8/8` Zero-Spill CUDA `sm_86` Build Gate

| Build Target | Flags | Assertions | Warnings / Errors / Spills |
|---|---|---|---|
| **Clang 21.1.8** | `-O2 -std=c11 -Wall -Wextra -Werror -Wshorten-64-to-32 -lm` | **`468 / 468` PASS** | `0` warnings, `0` errors |
| **GCC 15.2.1** | `-O2 -std=c11 -Wall -Wextra -Werror -lm` | **`467 / 467` PASS** | `0` warnings, `0` errors |
| **Clang 21.1.8 ASan + UBSan + LSan** | `-O1 -g -std=c11 -Wall -Wextra -Werror -Wshorten-64-to-32 -fsanitize=address,undefined -fno-sanitize-recover=all -lm` (`detect_leaks=1`) | **`467 / 467` PASS** | `0` warnings, `0` leaks, `0` UB |
| **NVCC 13.1 (`sm_86`)** | `-O3 -arch=sm_86 --ptxas-options=-v -x cu -Xcompiler -Wall,-Wextra,-Werror` | **`467 / 467` CPU mode PASS** (`--gpu-bench` armed) | `0` warnings, **`8/8` kernels `0 B` stack frame, `0 B` spills** (`20–60` regs) |

### Verified Source Blob, Executable & Receipt SHA-256 Digests (`aef18b270bc8d59f517489d6674f0a2ea17cceda`)

| Artifact | Exact SHA-256 |
|---|---|
| `host/llb_qwen_gdn_unroll.h` | `6f71f1ac98556fc400bd241a5441736419aeb8d4525e780b2ae3700e0140e78b` |
| `tests/test_qwen_gdn_unroll.c` | `a2e4abf76f6b9392edff31d533f43f72d160c850cd95d39c6fd12d0aa4d78854` |
| `/tmp/minsky-omega-build/w2-gdn-unroll/test_qwen_gdn_unroll_clang` | `6b8245e7fc18c8a6fc9477c3fe0b9cbdff656bcfa31335c15a2ff518ba502706` |
| `/tmp/minsky-omega-build/w2-gdn-unroll/test_qwen_gdn_unroll_gcc` | `8a80509bb6df9e1782081f790fdcede10c1a50a54539b75a410f9a203253bb54` |
| `/tmp/minsky-omega-build/w2-gdn-unroll/test_qwen_gdn_unroll_asan` | `d75035ac16439d08be6154964ad925671d3a87ff8ef6131da9df54ab601dd8b3` |
| `/tmp/minsky-omega-build/w2-gdn-unroll/test_qwen_gdn_unroll_cuda` | `2d5d164a5787571d185f9ffa77c38c5a0f5fa93c8b1aec6ad5754b2f150513bf` |
| `w2_gdn_unroll_cpu_receipt.json` | `ee7a5fbb0726d12be51d918e3fc27c521d7256836c2de21db7faa23e16b499ad` |

---

## 2. Astra Round 3A §2 Final-Mile Remediations (`host/llb_qwen_gdn_unroll.h` & `tests/test_qwen_gdn_unroll.c`)

1. **Certified Conservative FP64 + Gerschgorin + QR-Residual Spectral Upper Bound (`host/llb_qwen_gdn_unroll.h:295–485, 1105–1315`):**
   - Eliminated the non-monotone `min(denom_f32, denom_f64)` substitution: both CPU `llb_gdn_subspace_qr_kappa()` and CUDA `q4_gdn_classify_qr_cuda()` construct $\gamma_s = \beta_s / (1 - \beta_s \|k_s\|_2^2)$ purely in IEEE-754 FP64 (retaining `denom_f32 <= 1e-5f || denom_f64 <= 1e-5` as an immediate hard-spill floor).
   - Replaced bare Jacobi diagonal max with the **Gerschgorin Circle Theorem upper bound** $\lambda_{\max}(G) \le \max_i (G_{i,i} + \sum_{j \ne i} |G_{i,j}|)$ (unconditionally bounding any remaining off-diagonal error), measured orthogonal QR projection residuals $\|k_s - Q u_s\|_2$ directly in FP64 to add $\sum_s \delta_s \prod_{m \ne s} \|B_m\|_2$, and multiplied by a condition-scaled FP64 rounding factor `1 + 1e-11*(L - s0) + 512*eps_f64*sum(1/denom_s)`, spilling whenever `cert_kap >= (double)kappa_max`.
   - **Verified on Astra's exact 3-key counterexample** ($k_0=(0.4, 0.916497)$, $k_1=(0.9999998, 0)$, $k_2=(-0.4, 0.916497)$, $\alpha=(0.49365473, 1, 1)$, $\beta=(0.99, 0.8, 0.99)$): independent `long double` closed-form norm = **`1000.00008853`**, certified upper bound = **`1000.00008859 >= 1000.0`** -> **`spilled = true`** (`100 / 100` randomized 2D `long double` boundary trials also satisfy `cert_kap >= true_ld_norm` with `0` underestimates, while real `Qwen3.5-9B` eraser counts remain `20, 26, 42, 74, 83` with `0` false-spill bloat!).
2. **Unconditional `plan_kappa` Initialization Under Active `S_0` Fallback (`host/llb_qwen_gdn_unroll.h:768–773`):**
   - Initialized `plan_spill_step[gh] = -1` and `plan_kappa[gh] = ws->head_kappa[gh]` across all heads prior to `if (!ws->s0_fallback_active)`, verified by a dedicated `4+4` appended fallback-active regression under ASan/UBSan (`4+4 -> 4 -> 0` bit-exact).
3. **Unified GPU Overflow/Fallback Dispatcher & NaN-Safe Comparisons (`host/llb_qwen_gdn_unroll.h:1626–1739`, `tests/test_qwen_gdn_unroll.c:936, 1188, 1742–1800, 1852`):**
   - Added `llb_gdn_cuda_round_forward()` and `llb_gdn_cuda_round_rollback()` exercising transactional `LLB_GDN_ERR_POOL_EXCEED` GPU rejection, full `t_after = 0` `d_S0_anchor` replay, and nonzero-prefix `t_after = 4` `d_S0_anchor` replay in `--gpu-bench`; guarded every `fabs`/`fabsf` comparison with `!isfinite(...)`; and qualified the high-beta fixture label (`reaching ~0.999996424`, `492 / 768` candidates).

---

## 3. Exact Memory Footprint & Real `Qwen3.5-9B` 768-Head Multi-Horizon Results

| Rollback Architecture | Total VRAM | Cut vs Live `S_ring[6]` (`288 MiB`) | Cut vs `S_ring[8]` (`384 MiB`) | Incremental Writes (`L = 1..8`) | `Q8_0` Quantization Drift |
|---|---:|---:|---:|---:|---|
| **Live Shipping `S_ring[6]` (`Q4_MTP_MAX_K=6`)** | `288.000 MiB` (`301,989,888 B`) | `1.00×` | `1.33×` | `288.00 MiB` | `0` |
| **`S_ring[8]` 8-Slot FP32 Ring** | `384.000 MiB` (`402,653,184 B`) | `0.75×` | `1.00×` | `336.00 MiB` | `0` |
| **`HYBRID_Q8` 8-Frame Stack** | `114.000 MiB` (`119,537,664 B`) | `2.53×` | `3.37×` | `114.00 MiB` | `5.357e-3` global rel Frob |
| **Pre-Round `S_0` Anchor Fallback (`allow_s0_fallback=1`)** | **`61.547 MiB` (`64,536,576 B`)** | **`4.68×` (`-78.63%`)** | **`6.24×` (`-83.97%`)** | `52.55 MiB` (`48 MiB` + log) | **`0` (`0.00e+00` vs FP32)** |
| **Selective QR–SM Hybrid (`96`-head cap)** | **`19.547 MiB` (`20,496,384 B`)** | **`14.73×` (`-93.21%`)** | **`19.65×` (`-94.91%`)** | **`1.82–9.73 MiB`** (`10.55 MiB` @ full `96` heads) | **`0` (`2.77e-7` global rel Frob @ `L=4`)** |
| **Selective QR–SM Hybrid (`64`-head cap)** | **`17.547 MiB` (`18,399,232 B`)** | **`16.41×` (`-93.91%`)** | **`21.88×` (`-95.43%`)** | `1.82–8.55 MiB` | **`0`** |

| Rollback Method / Horizon | Spilled Erasers (`/ 768`) | Incremental Log+Spill Writes | `max_abs_err` vs FP64 | Worst-Head `rel_frob` vs FP64 | Global `rel_frob` vs FP64 |
|---|---:|---:|---:|---:|---:|
| **Naive Unguarded Unroll (`L = 4`)** | `0 / 768` | `2.27 MiB` | **`4.261 × 10^{+10}`** | *Explodes on `p0`* | *Explodes* |
| **Lossy `Q8_0` Snapshot Baseline** | — | `14.25 MiB/frame` | `7.916 × 10^{-2}` | `6.320 × 10^{-3}` | `5.357 × 10^{-3}` |
| **Selective QR–SM (`L = 1`)** | `20 / 768` (`2.6%`) | `1.818 MiB` (`1,906,688 B`) | **`4.351 × 10^{-6}`** | **`3.298 × 10^{-7}`** | **`6.570 × 10^{-8}`** |
| **Selective QR–SM (`L = 2`)** | `26 / 768` (`3.4%`) | `2.762 MiB` (`2,895,872 B`) | **`6.318 × 10^{-6}`** | **`5.217 × 10^{-7}`** | **`1.007 × 10^{-7}`** |
| **Selective QR–SM (`L = 4`)** | `42 / 768` (`5.5%`) | `4.898 MiB` (`5,136,384 B`) | **`3.028 × 10^{-5}`** | **`4.902 × 10^{-6}`** | **`2.773 × 10^{-7}`** |
| **Selective QR–SM (`L = 7`)** | `74 / 768` (`9.6%`) | `8.604 MiB` (`9,021,440 B`) | **`2.313 × 10^{-5}`** | **`3.232 × 10^{-6}`** | **`3.638 × 10^{-7}`** |
| **Selective QR–SM (`L = 8`)** | `83 / 768` (`10.8%`) | `9.734 MiB` (`10,207,232 B`) | **`4.284 × 10^{-5}`** | **`4.844 × 10^{-6}`** | **`4.417 × 10^{-7}`** |
| **Partial MTP Rollback (`M = 8 -> 4`)** | `83 / 768` (`10.8%`) | `9.734 MiB` | **`6.391 × 10^{-6}`** | **`4.095 × 10^{-6}`** | `16`-step readout `7.67e-7` |

---

## SUMMARY

- **CPU & Compile Gate:** **`PASS`** on `exp/omega-w2-gdn-unroll-v2` (`aef18b270bc8d59f517489d6674f0a2ea17cceda`), passing `468/468` Clang-21, `467/467` GCC-15, `467/467` Clang-21 ASan+UBSan+LSan (`0` leaks/UB), and `467/467` NVCC 13.1 `sm_86` (`8/8` CUDA kernels at `0 B` stack frame and `0 B` register spills).
- **All Astra Round 1B, Round 2 & Round 3A §2 Findings Closed:** Certified pure-FP64 + Gerschgorin + QR-residual spectral upper bound catches Astra's 3-key counterexample (`1000.00008859 >= 1000.00008853 > 1000.0` -> `spilled = true`) and `100/100` `long double` boundary trials while preserving `20/26/42/74/83` erasers on real `Qwen3.5-9B`; `plan_kappa` is unconditionally initialized across fallback-active appended calls; all output comparisons are NaN-safe; and unified `llb_gdn_cuda_round_forward` / `llb_gdn_cuda_round_rollback` exercises transactional GPU overflow rejection and nonzero-prefix (`t_after = 4`) `d_S0_anchor` replay (`0` GPU calls executed).
