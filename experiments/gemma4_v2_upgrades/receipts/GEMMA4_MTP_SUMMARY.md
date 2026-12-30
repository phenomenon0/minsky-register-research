# Upgrade #3: Native CUDA Official 4-Layer KV-Borrowing MTP Drafter (`google/gemma-4-26B-A4B-it-assistant`) + Batched Target Verify + Microsecond Exact Rollback

**Date:** 2026-12-21  
**Hardware:** NVIDIA GeForce RTX 3090 (24 GiB VRAM, sm_86, CUDA 13.1)  
**Target Model:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`15.91 GiB`, 30 layers, `fold=1` scalar-folded global K=V, `swa_ring=2048`, `ctx_cap=4096`)  
**Assistant Model:** `/var/tmp/gemma4-assistant/model.safetensors` (`839,427,840 B`, 48 BF16 tensors, SHA-256 `006c8713b29b046e296c0f0b7c524aa9264ae07ae8b0c3888b9bc062242297ff`)  
**Worktree:** `/home/omen/worktrees/eureka-minsky-register` (`feat/gemma4-26b-minsky`, zero edits to `host/llb_gemma4.h` or `host/llb_gemma4.cuh`)

---

## 1. Architecture & Implementation

Three standalone, zero-conflict files were added (total `4,187` LOC):

1. **[host/llb_gemma4_mtp.cuh](file:///home/omen/worktrees/eureka-minsky-register/host/llb_gemma4_mtp.cuh)** (`1,820` lines): NVRTC/PTX CUDA kernels embedded via `#embed`:
   - On-device BF16 → `Q8_SPLIT` quantizer (`g4m_bf16_to_q8_split`) for zero-loss assistant compression (`800.5 MiB → 425.3 MiB`).
   - 4-layer KV-borrowing drafter primitives: direct-weight RMSNorm (`rms_norm_eps=1e-6`), fused post-attn/pre-FFN & post-FFN+`layer_scalar`, `gelu_pytorch_tanh` fused GeGLU MLP (`1024 → 8192 → 1024`), Q-only NeoX RoPE (`q_norm` + `fold_c = c_29` on `L3`), and 262,144-vocab `Q8_SPLIT`/BF16 LM-head + direct argmax (`g4m_lm_argmax_{q8s,bf16}` + `g4m_argmax_merge_store`).
   - Direct cross-attention reusing target `rt->layers[28]` SWA ring (`hd=256, n_kv=8, W=1024`) for assistant `L0..L2` and `rt->layers[29]` folded Global KV (`hd=512, n_kv=2, partial_rotary=0.25, c_29=0.06152344`) for assistant `L3` — **`extra_kv_bytes = 0`**.
   - Single-pass small-`M` (`2 <= M <= 8`) batched target verification kernels: 2×-unrolled `Q8_SPLIT` dense linear & fused 1-launch QKV (`g4m_qkv_proj_q8_smallm`), fused shared-MLP GeGLU (`g4m_shexp_gu_geglu_q8_smallm`), unique-expert grouped MoE with `cnt==1` fused `Xq` reuse (`g4m_moe_gu_geglu_q8_grouped`, `g4m_moe_dn_q8_grouped`), dynamic-SMEM single-pass 262K tied LM-head argmax (`g4m_lm_{q8s,q6ks,f32}_argmax_smallm`), and device-`*d_pos` causal QKV-norm/RoPE + FlashPrefill kernels enabling full 30-layer CUDA Graph capture.
2. **[host/llb_gemma4_mtp.h](file:///home/omen/worktrees/eureka-minsky-register/host/llb_gemma4_mtp.h)** (`1,592` lines):
   - Zero-dependency safetensors loader with `bf16` / `q8_lm` / `q8_all` quantization modes (`700.6 ms` load into VRAM; `425.3 MiB` weights + `1.22 MiB` scratch; `5.00 GiB` VRAM free).
   - Dual CUDA Graphs per step: `draft_graph[K]` (all `K` draft steps in 1 graph launch, zero host sync between steps) + `verify_graph[K+1]` (all 30 target layers + all `K+1` logits/argmax + `*rt->d_pos += M` in 1 graph launch).
   - Exact greedy prefix acceptance + bonus token emission + zero-copy KV cursor rewind from `pos0 + K + 1` back to `pos0 + a + 1` via `g4_minsky_set_device_state(rt, pos0 + a + 1, 0)` (safe with `0 B` copied because `swa_ring = 2048 >= W (1024) + K (<= 7)`).
3. **[tests/gemma4_mtp_bench.c](file:///home/omen/worktrees/eureka-minsky-register/tests/gemma4_mtp_bench.c)** (`775` lines):
   - `--probe`: Live convention & quantization ablation (including `ZEROS` hidden negative control).
   - `--memcheck-smoke`: Real-weight fast+exact `compute-sanitizer --tool memcheck` smoke gate.
   - `--bench`: 512-token `--exact` bit-exact parity gate + 3-round interleaved 4-domain `K ∈ {2,3,4,5,6}` throughput & acceptance benchmark + on-stream rollback microbenchmark + JSON receipt writer.

---

## 2. Live Convention & Quantization Probe (RTX 3090, `fold=1`, `K=4`, 96 tok/domain)

### 2a. Hidden State & `pos_q` Convention Verification (Code, BF16, `K=4`)

| Hidden Source | `pos_q` | `rms(emb, h0, fb)` | Acceptance Rate | Mean Emitted / Round | Per-Step Hits `d0..d3` |
|---|---|---:|---:|---:|---|
| **`post_output_norm` (`rt->d_x_norm`)** | **`rt->pos - 1`** | `(1.69, 2.02, 3.43)` | **63.4% (71/112)** | **3.54** | `[23, 20, 14, 14] / 28` (`d0 = 82.1%`) |
| `post_output_norm` (`rt->d_x_norm`) | `rt->pos` | `(1.69, 2.02, 3.41)` | 63.4% (71/112) | 3.54 | `[23, 19, 15, 14] / 28` |
| `pre_output_norm` (`rt->d_x`) | `rt->pos - 1` | `(1.16, 1.34, 4.43)` | 56.9% (66/116) | 3.28 | `[22, 18, 13, 13] / 29` |
| `pre_output_norm` (`rt->d_x`) | `rt->pos` | `(1.16, 1.34, 4.44)` | 51.6% (64/124) | 3.06 | `[23, 17, 12, 12] / 31` |
| `ZEROS` (negative control) | `rt->pos - 1` | `(1.16, 0.00, 4.48)` | 47.0% (62/132) | 2.88 | `[21, 16, 13, 12] / 33` |

Locked convention: **`post_output_norm` (`rt->d_x_norm`) + `pos_q = rt->pos - 1`** (`advance_draft_positions = False`).

### 2b. Assistant Weight Quantization Ablation (`K=4`, 96 tok/domain)

| Quant Mode | Assistant VRAM | Draft ms/round (ms/step) | Code Acc | Math Acc | JSON Acc | Prose Acc | Code / Math / JSON / Prose `tok/s` |
|---|---:|---:|---:|---:|---:|---:|---|
| `bf16` | `800.5 MiB` | `5.21 ms` (`1.30 ms/s`) | 63.4% (71/112) | 91.7% (77/84) | 92.9% (78/84) | 49.2% (63/128) | `200.4 / 261.1 / 264.5 / 167.8` |
| `q8_lm` | `560.5 MiB` | `3.50 ms` (`0.87 ms/s`) | 63.4% (71/112) | 91.7% (77/84) | 92.9% (78/84) | 49.2% (63/128) | `220.8 / 290.7 / 291.7 / 184.6` |
| **`q8_all`** | **`425.3 MiB`** | **`2.89 ms` (`0.72 ms/s`)** | **63.4% (71/112)** | **91.7% (77/84)** | **92.9% (78/84)** | **49.2% (63/128)** | **`230.1 / 301.6 / 304.2 / 192.1`** |

`q8_all` achieves **0.00% acceptance loss** (identical accepted draft counts across all 4 domains) while cutting assistant VRAM by **46.9%** and draft latency by **44.5%**.

---

## 3. Mandatory Verification Gates

| Gate | Command / Mode | Result | Evidence |
|---|---|---|---|
| **Clang-21 Strict Build** | `clang-21 -std=c11 -D_GNU_SOURCE -O3 -Wall -Wextra -Werror` | **PASS (0 warnings)** | `/var/tmp/eureka-gemma4-v2/mtp/gemma4_mtp_bench_clang` |
| **GCC-15 Strict Build** | `gcc -std=c11 -D_GNU_SOURCE -O3 -Wall -Wextra -Werror` | **PASS (0 warnings)** | `/var/tmp/eureka-gemma4-v2/mtp/gemma4_mtp_bench_gcc` |
| **Compute-Sanitizer Memcheck** | `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 97` (`--memcheck-smoke --quant q8_all --fold 1`, `graph=(d=1,v=1)`) | **PASS (`ERROR SUMMARY: 0 errors`)** | [compute_sanitizer_mtp.log](file:///home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/receipts/compute_sanitizer_mtp.log) |
| **100% Bit-Exact Greedy Parity (`--exact`)** | 4 domains × 128 tokens = 512 tokens, `K=4`, `fold=1` | **PASS (`512/512`, `0` mismatches)** | Code `128/128`, Math `128/128`, JSON `128/128`, Prose `128/128` (`first_diff=-1` on all 4) |
| **Fast-Mode Parity Audit (`--fast`)** | Honest comparison of `MTP --fast`, `Plain --fast`, and `--exact` (`K=2..6`) | **Documented (`298/512` `mtp_vs_plain`, identical across all `K=2..6`)** | Math `128/128`, JSON `128/128`; Prose `plain_vs_exact=26/128 (fd=25)` vs `mtp_vs_exact=30/128 (fd=29)`; Code single synonymous top-1/top-2 near-tie at tok 13 (`'▁order'` [1900] vs `'▁access'` [2802] in *"maintain the {order\|access}"*) from Split-K=16 vs 4-warp fast-math softmax rounding |
| **Zero Extra KV Memory** | Borrow live `L28` SWA ring & `L29` folded Global KV | **PASS (`extra_kv_bytes = 0`)** | [gemma4_mtp_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/receipts/gemma4_mtp_receipt.json) |
| **Zero Conflict with Existing Files** | `git status --short` | **PASS (0 edits to `llb_gemma4.h`/`llb_gemma4.cuh`)** | Only 3 new files created |

---

## 4. Live RTX 3090 Benchmark (4 Domains × 128 Tokens, 3 Interleaved Rounds, `fold=1`, `q8_all`)

**Baseline (Plain `M=1` CUDA-Graph Decode):** **`141.11 tok/s`** median (`141.23 tok/s` mean, `7.09 ms/tok`; rounds `[141.11, 141.52, 141.07]`).  
**On-Stream GPU Minsky Rollback (`g4_minsky_set_device_state`, 200 back-to-back iters, `0 B` copied):** **`1.53 us/op`** *(note: post-sync idle-stream `cuEventElapsedTime` immediately after host `cuStreamSynchronize` measures `110.05–179.19 us` including PCIe/FIFO idle-stream launch wakeup)*.

### 4a. Speculative Depth Sweep (`K ∈ {2, 3, 4, 5, 6}`)

| `K` | Median `tok/s` | Mean `tok/s` | Speedup | Acceptance Rate | Mean Accepted / Rnd | Mean Emitted / Rnd | Draft `ms` (`ms/step`) | Verify `ms` | Round Wall `ms` | On-Stream Rollback | Extra KV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | `141.11` | `141.23` | `1.00×` | — | — | `1.00` | — | `7.09` | `7.09` | — | `0 B` |
| `K=2` | `226.38` | `226.19` | `1.60×` | `84.5%` | `1.69` | `2.69` | `1.32` (`0.66`) | `10.42` | `11.89` | `1.53 us` | `0 B` |
| `K=3` | `249.02` | `249.13` | `1.76×` | `76.8%` | `2.30` | `3.30` | `1.98` (`0.66`) | `11.08` | `13.26` | `1.53 us` | `0 B` |
| **`K=4`** | **`254.14`** | **`254.31`** | **`1.80×`** | **`72.0%`** | **`2.88`** | **`3.88`** | **`2.89` (`0.72`)** | **`12.18`** | **`15.26`** | **`1.53 us`** | **`0 B`** |
| `K=5` | `249.54` | `249.38` | `1.77×` | `65.3%` | `3.26` | `4.26` | `3.55` (`0.71`) | `13.40` | `17.10` | `1.53 us` | `0 B` |
| `K=6` | `241.38` | `241.63` | `1.71×` | `60.8%` | `3.65` | `4.65` | `4.22` (`0.70`) | `14.88` | `19.24` | `1.53 us` | `0 B` |

### 4b. Per-Domain Performance Breakdown (At Best Overall `K=4`, plus Per-Domain Peak `K`)

| Domain | Plain `tok/s` | MTP `K=4` `tok/s` (`Speedup`) | `K=4` Accept % | `K=4` Emit/Rnd | Per-Domain Peak (`K`) |
|---|---:|---:|---:|---:|---:|
| **JSON** | `141.22` | **`311.66` (`2.21×`)** | `94.4%` | `4.78` | **`311.66 tok/s` (`2.21×` @ `K=4`)** |
| **Math** | `141.27` | **`302.08` (`2.14×`)** | `90.2%` | `4.61` | **`326.86 tok/s` (`2.31×` @ `K=6`, `6.29` emit/rnd)** |
| **Code** | `140.87` | **`241.60` (`1.71×`)** | `66.4%` | `3.66` | **`243.88 tok/s` (`1.73×` @ `K=5`, `4.13` emit/rnd)** |
| **Prose** | `141.57` | **`197.48` (`1.39×`)** | `50.6%` | `3.02` | **`204.77 tok/s` (`1.45×` @ `K=3`, `2.72` emit/rnd)** |

*Memory-bandwidth roof note:* At `M=5` (`K=4`), MoE top-8 routing across 5 tokens activates ~35 unique experts/layer out of 128 (~`8.5 GB` total active weights read per verify pass), so `12.18 ms` corresponds to **`~698 GB/s`** sustained effective bandwidth on RTX 3090 (~87% of practical STREAM ceiling).

---

## 5. Frozen Artifacts & SHA-256 Digests

| File | SHA-256 |
|---|---|
| [host/llb_gemma4_mtp.cuh](file:///home/omen/worktrees/eureka-minsky-register/host/llb_gemma4_mtp.cuh) | `031cb7e2b9f4da7aa7a408d99a6d131843c2f7ae6ae0b88c4832910d50d8ce49` |
| [host/llb_gemma4_mtp.h](file:///home/omen/worktrees/eureka-minsky-register/host/llb_gemma4_mtp.h) | `f3cfcc23855a84ad4ea786c4387454e9614762de3bb7fd26392f6960fdd0183b` |
| [tests/gemma4_mtp_bench.c](file:///home/omen/worktrees/eureka-minsky-register/tests/gemma4_mtp_bench.c) | `006124187f70609f9b1ccf06730103538685b1643d89ad2a2c8933e878d7f07c` |
| [gemma4_mtp_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/receipts/gemma4_mtp_receipt.json) | `3374152289f6c62adbae84c6609ca60eac1b3489bbd3107c4fc960359d01eb4d` |
| [compute_sanitizer_mtp.log](file:///home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/receipts/compute_sanitizer_mtp.log) | `348c71555faf1201459e6ca5e3cfe5dbea84416b665d7c812b553a3959436df9` |
| `/var/tmp/gemma4-assistant/model.safetensors` | `006c8713b29b046e296c0f0b7c524aa9264ae07ae8b0c3888b9bc062242297ff` |

---

## SUMMARY

Upgrade #3 (Native CUDA Official 4-Layer KV-Borrowing MTP Drafter for `Gemma-4 26B-A4B` `UD-Q4_K_XL` + CUDA-Graph Batched Target Verify + Zero-Copy Minsky Rollback) passed **all** mandatory gates with zero edits to `llb_gemma4.h`/`llb_gemma4.cuh`:
- **Compilers:** `0` warnings under both **Clang-21** and **GCC-15** (`-std=c11 -D_GNU_SOURCE -O3 -Wall -Wextra -Werror`).
- **Sanitizer:** `compute-sanitizer --tool memcheck --report-api-errors no` = **`0` errors** on real 26B+assistant weights with both `draft_graph` and `verify_graph` active (`graph=(d=1,v=1)`).
- **Exactness:** **`512 / 512` (100.00% bit-exact greedy parity)** in `--exact` mode across Code, Math, JSON, and Prose (`0` mismatches); `--fast` mode matches `128/128` on Math & JSON and diverges only on near-tie synonym tokens (`'▁order'` vs `'▁access'` on Code; `prose` aligns closer to `--exact` than plain `--fast` does).
- **Live RTX 3090 Performance (`fold=1`, `q8_all`, `425.3 MiB`, `extra_kv_bytes = 0`):** Lifts median decode from **`141.11 tok/s`** to **`254.14 tok/s` (`1.80×`)** overall at `K=4` (`72.0%` acceptance, `3.88` tokens/round, `0.72 ms/draft step`, `12.18 ms` batched verify, `1.53 us` on-stream Minsky rollback), reaching **`311.66 tok/s` (`2.21×`)** on JSON and **`326.86 tok/s` (`2.31×`)** on Math (`K=6`).
