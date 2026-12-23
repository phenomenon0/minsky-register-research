# Minsky × Gemma 4 — First-Principles Backbone Audit, Physics Proof & Frontier Architecture Specification

> **Author:** `@gemma-architect` (Minsky × Gemma 4 Backbone & Systems Architect)  
> **Date:** 2026-12-18 (**Rev 2 — Incorporates Socratic Pass 1 + Live HF Safetensors `23/23` `k_norm` Binary Audit + Live RTX 3090 CUDA MoE Rollback Proof**)  
> **Scope:** Complete first-principles audit of our `Qwen3.5-9B` Minsky arc, ground-truth architectural & silicon audit of ALL five `Gemma 4` models (`E2B`, `E4B`, `12B Unified`, `26B-A4B MoE`, `31B Dense`), exact apples-to-apples memory/rollback/LoRA/NVMe physics, co-primary ranked backbone verdict across deployment roles, and concrete Frontier Minsky × Gemma 4 innovations.  
> **Evidence Discipline:** Every number below is computed directly from official HuggingFace `config.json` / safetensors metadata (including HTTP-Range binary tensor audits), verified local GGUF headers, Eureka CUDA/Vulkan kernels, and saved JSON receipts. Measured silicon metrics and analytical extrapolations are explicitly separated.

---

## 1. First-Principles Audit of the `Qwen3.5-9B` Minsky Arc

### 1.1 Conceptual Foundation (Three Primitives, Four Axes)
Our design doctrine ([FIRST_PRINCIPLES_DECOMPOSITION.md](file:///home/omen/minsky-register-research/docs/FIRST_PRINCIPLES_DECOMPOSITION.md), [FUTURE_PLANS.md](file:///home/omen/minsky-register-research/docs/FUTURE_PLANS.md)) cleanly separates three Marvin Minsky primitives that monolithic LLMs collapse onto one flat append-only tape:

1. **Exact Control & Addressing Spine (Direct — Minsky 1961):** Small `int64` register bank (`INC`/`DECJZ`/budgets/handles) outside softmax attention to lift finite-depth circuits out of counting, nesting, and termination collapse.
2. **Scoped Working Frames & Rollback (Proxy — Minsky 1974):** `PUSH` / `POP` / `COMMIT` / `LOAD` separating *reversible continuous working state* from *external hash-bound evidence* (TMS) and *monotonic external side-effects* (files, PIDs, APIs).
3. **Locality-Aligned Multi-Timescale Specialization (Proxy — Minsky 1986):** An always-hot compact Executive Core in GPU VRAM paired with read-only frame-scoped specialist adapters on NVMe (`0 B` SSD writes, `<5%` load overhead amortized over multi-second frames), dispatched via continuous latent-trajectory **K-Lines**.

### 1.2 Complete Receipt-by-Receipt Evidence Audit (`Qwen3.5-9B` & `Qwen3.5-4B` Controls)

| Stage / Experiment | Receipt / Source | Verified Quantitative Findings | Strategic Engineering Lesson |
|---|---|---|---|
| **Silicon Scaling Probe (RTX 3090 `Q4_K_M`)** | [medium_9b_scaling_receipt.json](file:///home/omen/worktrees/eureka-minsky-register/receipts/minsky-register/medium_9b_scaling_receipt.json), [probe_qwen35_9b.py](file:///home/omen/minsky-register-research/benchmarks/probe_qwen35_9b.py) | `5.46 GiB` GGUF (`32L`: `24` GDN + `8` Full Attn, `d=4096`, `4` KV heads, `hd=256`). Live `llb-engine`: **`124.27 tok/s`** `tg128` (`727.6 GB/s` = `77.7%` 3090 BW), `3,459 tok/s` `pp512`. KV = **`32.0 KiB/tok` F16** (`17.0 KiB/tok` Q8_0). GDN snapshot = `51.00 MiB` FP32 → `25.50 MiB` FP16 → **`14.25 MiB` Q8_0** (`72.06%` savings, `L_x = 456` toks F16). Live RTX 3090 `cuMemAlloc` (`ctx=16K`, `16.00 GiB` free): **`1,093` slab / `973` per-slot** `VRAM-Q8_0` frames (vs `3` flat `128K` F16); `0.2249 ms` push+pop (`4,446 switches/s`), `2.64 ms` PCIe host-Q8_0, `0` memcheck/ASan errors. | Dense hybrid `9B` beats `35B-A3B` by `11–12×` in warm VRAM slots on 24 GiB silicon; per-slot `2 MiB` CUDA VMM alignment taxes `14.25 → 16.00 MiB` (`+12.28%`), recovered by contiguous slab pools. |
| **Gate 0 BF16 Rollback Parity (`A100-40GB`)** | [gate0_qwen__qwen3.5-9b_bfloat16.json](file:///home/omen/minsky-register-research/experiments/layer12_dense_rlvr/receipts/gate0_qwen__qwen3.5-9b_bfloat16.json), [minsky_cache.py](file:///home/omen/minsky-register-research/experiments/layer12_dense_rlvr/minsky_cache.py) | **`32/32` greedy TF & AR match** across all 18 cases (dense 127, sparse 2113, depth-4 nested, 4 cycles). **HOWEVER:** `OVERALL_GATE0_PASS = False` under strict thresholds! Even `fmt="exact"` (`49.5 MiB`) shows non-zero `step0_kl = 0.000406–0.001803`, `tf_max_kl = 0.0174`, and `segment_logprob_parity` `max_abs_lp_diff = 0.0601` due to BF16 chunk-vs-step GDN recurrence non-associativity. Pure `Q8_0` (`14.25 MiB`) degrades to `step0_kl = 0.0141`, `tf_max_kl = 0.1149`, forcing **`HYBRID_Q8`** (`17.062 MiB`, first 6 GDN layers pinned FP16) to reach `step0_kl = 0.00034–0.00064`. | **Structural weakness of SSM/GDN hybrids:** destructive `51 MiB` FP32 state requires lossy quantization (`14.25–17.06 MiB`) AND exhibits non-zero chunk-vs-step recurrence drift (`max_abs_lp_diff = 0.06–0.14` in Gate 0, `1.05` in GRPO). |
| **Layer 2a Native Control (SFT + Segment-Tree GRPO)** | [layer2a_v3_full_receipt.json](file:///home/omen/minsky-register-research/experiments/layer12_dense_rlvr/receipts/layer2a_v3_full_receipt.json) | `96` GRPO steps (`53` updated / `43` zero-var, `0` NaNs, `max_rollout_vs_train_lp_diff = 1.0502`). `Q2 repo_fold`: **`100%`** at `2,376` peak KV vs flat-cap `0%` (`100%` trunc). `Q2 selective_load`: **`100%`** at `2,567` KV vs flat-unbounded `9,982` KV (`3.89×` reduction). `Q2 multipage`: **`60%`** vs `0%` flat SFT (`2,816` vs `9,333` KV), though wall time rose `29.3s → 75.2s`. `Q1 OOD 4×`: **`40%`** (`0%` trunc) vs `20%` flat (`60%` trunc). `BFCL parallel`: **`100%`** vs `10%` flat. | Native `<PUSH>/<POP>/<LOAD>/<REG>` RLVR genuinely beats flat context-capped CoT and eliminates truncation, but Python step-by-step rollouts carry wall-time overhead and GDN causes `1.05` rollout-vs-train logprob drift. |
| **Layer 2b NVMe Macro-MoE (`N=4` Specialists)** | [layer2b_full_n4_receipt.json](file:///home/omen/minsky-register-research/experiments/layer2b_nvme_experts/receipts/layer2b_full_n4_receipt.json) | `1,664`-tok cap: `E_stem` `31→35/40` (`7/3` rescues/losses), `AIME24` `3→7/30` (`4/0`), `BFCL parallel` `6→35/40` (`31/2`), `LCB` **`27→19/40` (`1/9` regression!)**. End-to-end NVMe (`n=28`): `100%` routing, `89.29%` acc, **`236.14 ms` median cold NVMe load (`2.94 GB/s`)**, `16.62 GB` read, **`0 B` SSD writes**. | Read-only NVMe macro-experts work with zero SSD wear, but specialist adoption must be **selective** (Stock beats `E_code` on coding) and cap-hit rescues must be disentangled from true capability gains. |
| **Linear LoRA vs Parallel SwiGLU Side-Brain A/B (`4B`, 3090)** | [ab_3090_receipt.json](file:///home/omen/minsky-register-research/experiments/swiglu_vs_lora_ab/receipts/ab_3090_receipt.json), [merge_and_chunk_4b_3090_receipt.json](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/merge_and_chunk_4b_3090_receipt.json) | Param-matched (`r=64` LoRA `129.86M` / `259.8 MB` vs `r=512` SwiGLU `125.91M` / `251.8 MB`): unseen entity recall (`sdk_direct`) = **`95.0%` (38/40) Linear LoRA vs `0.0%` BF16 / `2.5%` (1/40) FP32-master SwiGLU**; `math500` `62.5%` vs `57.5%`; `stem_after_sdk` `66.7%` vs `23.3%`. Frame-entry merge `W += BA`: `113.82 ms` merge / `132.70 ms` unmerge, restores **`39.80 tok/s` (`95.31%` of `41.76` stock)** vs `20.43` unmerged (`1.95×` faster), `128/128` exact match vs unmerged — **CRITICAL CATCH:** `stock_exact_restore_match = false` (BF16 `W+BA-BA` rounding drift!). Chunked `74`-tok delta prefill after `POP` = `92.72 ms` (`29.28×` faster than `2,734.5 ms` fresh retry). | **Linear LoRA + `W += BA` frame-entry merge** is the decisive empirical winner for post-trained specialists today (`95%` vs `2.5%`), provided base weights stay **immutable** (never repeatedly `W += BA; W -= BA` in BF16 without exact base restoration!). |
| **Layer 2c Crown Step 0 (Bug-Fixed `GPQA-198` + Controls)** | [modal_step0_paired_receipt.json](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_step0_paired_receipt.json) | `GPQA-Diamond (n=198)` visible-final-only: Stock `33.33%` (`7,533` toks, `40.4%` visible) → Stock+RF `39.90%` (`100%` visible) → `E_stem_think` **`68.69%` p@1** (**`+28.79 pp` vs Stock+RF**, `63/6` rescues/losses, `2,234` avg toks = **`5,321` toks saved**, `74.75%` maj@6, **`89.90%` oracle@6**). `MMLU-Pro STEM (n=60)`: Stock `68.33%` → RF `73.33%` → `E_stem_think` **`86.67%` (`8/0` rescues/losses!)**; permuted options `61.67% → 83.33%` (`14/1`, `1,389` toks). `MATH-500 (n=50)`: Stock `30%` → RF `68%` = `E_math_think` `68%` (`5/5` complementary!). `LCB40` hidden tests: **Stock RET@4 `82.5%`** beats `E_code` `67.5%` (`0/6`). `2-spec handoff (E_math→E_code, n=30)`: `0.0% → 46.67%` (`14/0`). | Thinking-concision LoRA saves `~4.5K–5.3K` tokens/question while adding `+28.79 pp` real capability on GPQA; reserved finish rescues `+38 pp` on MATH-500 alone; Stock+RET@4 beats `E_code` on coding — confirming **routed complementarity** over monolithic adaptation. |
| **AA v5.0.2 Step 1 Diagnostic, Step 3 Blind Gate & Frozen Router Proof** | [modal_step1_diagnostic_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_step1_diagnostic_receipt.json), [modal_step3_train_and_gate_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_step3_train_and_gate_receipt.json), [modal_frozen_router_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_frozen_router_receipt.json), [astra_codex_critique.md](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/astra_codex_critique.md), [Minsky 9B for Artificial Analysis.md](file:///home/omen/reports/Minsky%209B%20for%20Artificial%20Analysis.md) | **Step 1 (`n=38` dev):** `19` p@1 pass, `0` missing visible final, **`13` valid candidate discarded in k=4**, `6` zero valid (`oracle@4 = 84.21%`). Omniscience sweep (`10C/N + 5(P+A)/(N-C)`): `tau=95` lifts `7.1937 → 7.5844` pts (`36%` acc, `79.69%` non-hallucination; exact marginal utility breakeven at this operating point is **`p > 47.86%`**). **Step 3 (`E_exec_recover r=64`, Blind `n=48`):** Arm 1 (Stock+RF+retry) `60.71%` (`4,882` toks) → Arm 2 (`E_exec_recover` flat) **`71.43%` (`+10.71 pp`**, 90% CI `[-0.89, +22.32]`, `3,515` toks, `9/5`) → Arm 3 ("Minsky") **`60.71%` (`-10.71 pp` vs Arm 2**, `2/8`, `4,429` toks). Retention of unrouted `E_exec_recover`: MMLU-STEM `-15.0 pp`, LCB40 `-17.5 pp`. **Frozen Router (`modal_frozen_router_receipt.json`, `734` train / `586` held-out):** Block 28 cosine sub-prototypes already hit **`99.32%`** overall (`100%` STEM/Exec/LCB, `98.67%` Omni, `100%` perm invariance) while `minsky_vector_graph_runtime.py` still had lexical hashing wired in production! | **Three decisive flaws exposed by Astra critique:** (1) production runtime still wired to lexical hashing despite `99.32%` frozen-hidden-state proof, (2) Arm 3 *simulated* rollback via reprompting (`15/19` retries dropped code!) instead of physical KV restore + persistent artifact handles, (3) permanent adapter merge causes `-15 to -17.5 pp` forgetting — proving per-frame routing & isolation is non-negotiable. |

### 1.3 What `Qwen3.5-9B` Teaches Us About Ideal Minsky Backbone Requirements
From the receipts above, the ideal next-generation Minsky Executive Core must optimize **six physical axes simultaneously**:
1. **Lossless, Fast Physical Rollback:** Eliminate Qwen3.5's `51 MiB` FP32 GDN matrix, `Q8_0` quantization noise (`tf_max_kl = 0.115`), `HYBRID_Q8` early-layer pinning, and chunk-vs-step GRPO logprob drift (`1.05`).
2. **Ultra-Compact Global KV per Token:** Beat `Qwen3.5-9B`'s `32.0 KiB/tok` F16 (`17.0 KiB/tok` Q8_0) so long-horizon multi-turn terminal/code/document trajectories (`32K–256K`) stay tiny.
3. **High Out-of-the-Box Reasoning Floor (`GPQA`, `AIME`, `LCB`, `HLE`):** Raise the `zero_valid_candidate` ceiling that capped `Qwen3.5-9B` (`33–40%` stock GPQA@8K, `5.2%`-tier HLE) so Minsky's verifier/rollback loop has strong raw derivations to rescue.
4. **Native Multimodality (Especially Vision for `HLE-Diamond` `272/1000` images, `GDP.pdf`, `Briefcase` visual QA; plus Audio for local workstation):** Preserving vision inside the exact same trunk avoids `2.72+` automatic lost AA v5.0.2 points.
5. **Clean Dense (or Router-Safe) `W += BA` Frame-Merge Geometry:** Fast `150–500 MB` read-only NVMe specialist LoRAs without exploding to multi-gigabyte all-expert MoE deltas or triggering top-k router cliffs.
6. **Single-GPU Training & Deployment Fit:** Fits BF16 LoRA/RLVR cleanly on `1× 80 GiB H100/A100` AND fits Q4/Q5 local workstation deployment on `1× 24 GiB RTX 3090` with generous warm-frame headroom.

---

## 2. Complete Ground-Truth Audit of All Five `Gemma 4` Models

### 2.1 Exact HuggingFace `config.json` & Safetensors Specification Matrix
All five models are **Apache 2.0, ungated (`gated=False`)** on HuggingFace under `google/gemma-4-*`, with official **QAT Q4_0 GGUF** (or `w4a16-ct` for 31B) and official **KV-shared MTP drafter (`-assistant`)** checkpoints.

| Parameter / Property | `Gemma 4 E2B` | `Gemma 4 E4B` | `Gemma 4 12B Unified` | `Gemma 4 26B-A4B MoE` | `Gemma 4 31B Dense` | *Ref: `Qwen3.5-9B`* |
|---|---|---|---|---|---|---|
| **HF Repo (`-it`)** | `google/gemma-4-E2B-it` | `google/gemma-4-E4B-it` | `google/gemma-4-12B-it` | `google/gemma-4-26B-A4B-it` | `google/gemma-4-31B-it` | `Qwen/Qwen3.5-9B` |
| **Architecture Class** | `Gemma4ForConditionalGeneration` | `Gemma4ForConditionalGeneration` | `Gemma4UnifiedForConditionalGeneration` | `Gemma4ForConditionalGeneration` | `Gemma4ForConditionalGeneration` | `Qwen3_5ForConditionalGeneration` |
| **Total Params (HF BF16)** | `5.123B` (`2.3B` eff. w/o PLE) | `7.996B` (`4.5B` eff. w/o PLE) | **`11.960B`** (all active) | `25.806B` (`25.2B` text, **`3.8B` active**) | `31.273B` (`30.7B` text) | `~9.0B` (text) |
| **BF16 Weight Size** | `9.54 GiB` | `14.89 GiB` | **`22.28 GiB`** | `48.07 GiB` | `58.25 GiB` | `16.76 GiB` |
| **Official QAT Q4_0 / W4** | `3.12 GiB` (`+0.92` mmproj) | `4.80 GiB` (`+0.92` mmproj) | **`6.50 GiB` (`+0.16` mmproj!)** | `13.45 GiB` (`+1.11` mmproj) *(Local Q5_K_M: `17.99 GiB`)* | `21.67 GiB` (`w4a16-ct`) | `5.46 GiB` (`Q4_K_M`) |
| **Modalities & Encoders** | Text+Vision (`~150M`)+Audio (`~300M`) | Text+Vision (`~150M`)+Audio (`~300M`) | **Text+Vision+Audio (ENCODER-FREE!)** | Text+Vision (`~550M` ViT), **No Audio** | Text+Vision (`~550M` ViT), **No Audio** | Text+Vision (`ViT`), No Audio |
| **Hidden / FFN (`H` / `I`)** | `1536` / `6144` (`2×` on shared) | `2560` / `10240` | **`3840` / `15360`** | `2816` / `2112` shared + `128×704` (`k=8`) | `5376` / `21504` | `4096` / `12288` |
| **Total Layers (`SWA : Full`)** | `35` (`28 : 7`, 4:1) | `42` (`35 : 7`, 5:1) | **`48` (`40 : 8`, 5:1)** | `30` (`25 : 5`, 5:1) | `60` (`50 : 10`, 5:1) | `32` (`24` GDN : `8` Full, 3:1) |
| **`num_kv_shared_layers`** | `20` (`L15..34` borrow `L13,L14`) | `18` (`L24..41` borrow `L22,L23`) | `0` | `0` | `0` | `0` |
| **Unique KV Layers (`SWA / Full`)** | `12` SWA / `3` Full | `20` SWA / `4` Full | **`40` SWA / `8` Full** | `25` SWA / `5` Full | `50` SWA / `10` Full | `24` GDN / `8` Full |
| **`n_q` / `n_kv_swa` / `n_kv_full`** | `8` / `1` / `1` | `8` / `2` / `2` | **`16` / `8` / `1`** | `16` / `8` / `2` | `32` / `16` / `4` | `16` / `—` / `4` |
| **`hd_swa` / `hd_full`** | `256` / `512` | `256` / `512` | `256` / `512` | `256` / `512` | `256` / `512` | `—` / `256` |
| **`sliding_window` (`W_swa`)** | `512` | `512` | `1024` | `1024` | `1024` | N/A (GDN) |
| **`attention_k_eq_v` (Global)** | `false` | `false` | **`true`** | **`true`** | **`true`** | `false` |
| **PLE (`d_ple` × `V=262K`)** | `256` (`2.35B` PLE lookup) | `256` (`2.82B` PLE lookup) | `0` | `0` | `0` | `0` |
| **Max Context / RoPE** | `128K` (`10K` SWA / `1M` p-RoPE `0.25`) | `128K` (`10K` / `1M` p-RoPE `0.25`) | **`256K`** (`10K` / `1M` p-RoPE `0.25`) | **`256K`** (`10K` / `1M` p-RoPE `0.25`) | **`256K`** (`10K` / `1M` p-RoPE `0.25`) | `262K` |
| **`final_logit_softcapping`** | `30.0` (`tied vocab 262,144`) | `30.0` (`tied vocab 262,144`) | `30.0` (`tied vocab 262,144`) | `30.0` (`tied vocab 262,144`) | `30.0` (`tied vocab 262,144`) | None (`248,320`) |
| **Official MTP Drafter (`-assistant`)** | `78.0M` (`4L`, `kv_shared=4`) | `78.8M` (`4L`, `kv_shared=4`) | **`422.9M`** (`4L`, `kv_shared=4`, `2048` centroids) | `419.7M` (`qat-unquantized-assistant`) | `469.5M` (`4L`, `kv_shared=4`, `2048` centroids) | None |

### 2.2 Local Assets & Existing Eureka Runtime Inventory
Verified directly on this machine (`/home/omen` and `/mnt/storage`):
- **Local Weights & Configs:**
  - `/mnt/storage/Models/google_gemma-4-26B-A4B-it-Q5_K_M.gguf` (`19,319,196,608 B` = `17.9924 GiB`, exact GGUF v3 verified) + `/mnt/storage/Models/mmproj-google_gemma-4-26B-A4B-it-f16.gguf` (`1.1111 GiB`).
  - Cached HF configs/tokenizers (no safetensors weights downloaded yet): `/home/omen/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it/` and `/home/omen/.cache/huggingface/hub/models--google--gemma-4-E4B-it/`.
- **Existing Native Eureka Gemma 4 Runtime** (`/home/omen/worktrees/eureka-minsky-register/`, commits `902a99c`, `a83b9cd`, `35aa69e`, `37327f0`):
  - **CUDA:** [llb_gemma4.h](file:///home/omen/worktrees/eureka-minsky-register/host/llb_gemma4.h), [llb_gemma4.cuh](file:///home/omen/worktrees/eureka-minsky-register/host/llb_gemma4.cuh), [llb_gemma4_fmt.h](file:///home/omen/worktrees/eureka-minsky-register/host/llb_gemma4_fmt.h) — 44 zero-spill CUDA/PTX kernels (`sm_75..sm_120`), device-step `*d_pos` CUDA Graph B=1 decode, Ampere INT8 IMMA grouped-MoE prefill, lossless BP3 LM head.
  - **Cross-Platform:** [llb_gemma4_vulkan.c](file:///home/omen/worktrees/eureka-minsky-register/backends/vulkan/llb_gemma4_vulkan.c), [llb_gemma4_metal.metal](file:///home/omen/worktrees/eureka-minsky-register/backends/metal/llb_gemma4_metal.metal), [llb_gemma4.wgsl](file:///home/omen/worktrees/eureka-minsky-register/backends/webgpu/llb_gemma4.wgsl).
  - **Measured RTX 3090 Silicon Speed (`google_gemma-4-26B-A4B-it-Q5_K_M.gguf`):** **`177.80 tok/s`** `tg128@16` (`1.21×` faster than `llama.cpp`, **`1.43×` faster than `Qwen3.5-9B` Q4_K_M's `124.27 tok/s`!**), **`160.39–167.5 tok/s`** `tg128@512`, **`5,256–5,685 tok/s`** `pp512`, `3.46 GiB` VRAM free (`Q5_K_M`), `68/68` prose & `96/96` code bit-exact, `0` compute-sanitizer/ASan/UBSan errors!
  - **Implementation Scope Note:** Current `host/llb_gemma4*.h` targets `26B-A4B` MoE (`G4_MAX_LAYERS=64`, MoE + shared MLP path, `is_swa` hardcoded 5:1 ring `kv_cap_mask = cap - 1`, dual `kv_k`+`kv_v` buffers). Extending it to **Dense 12B/31B** (skipping routed MoE block, parameterizing `n_kv_full=1/4` and fused `K=V` single-buffer FlashDecode + Paged-SWA-CoW) reuses ~80% of the verified CUDA/Vulkan kernel base.

### 2.3 Benchmark & Artificial Analysis Standing (Strict v4 vs v5.0.2 Separation)

> [!WARNING]
> **Critical Index-Version Hygiene:** Artificial Analysis launched **Intelligence Index v5** on Oct 27, 2026 (now **v5.0.2**), shifting 60% weight to hard private agentic/execution/science/omniscience suites. **NEVER conflate AA v4.0 scores** (`Qwen3.5-27B = 42`, `Gemma 4 31B = 39`, `Qwen3.5-9B = 32`, `Gemma 4 26B-A4B = 31`, `Gemma 4 E4B = 19`) **with AA v5.0.2 scores** (`Kimi K3.1 Pro = 47`, `DeepSeek V4.1 Flash = 41`, `Qwen4-35B-A3B = 25`, `Qwen3.8-27B = 20`)!

| Benchmark / Suite | `Gemma 4 E2B` | `Gemma 4 E4B` | `Gemma 4 12B Unified` | `Gemma 4 26B-A4B` | `Gemma 4 31B Dense` | *Ref: `Qwen3.5-9B` (Local Receipts)* |
|---|---:|---:|---:|---:|---:|---:|
| **GPQA Diamond** *(Google official / local)* | `43.4%` | `58.6%` | **`78.8%`** | **`82.3%`** | **`84.3%`** | `33.3%` stock / `39.9%` RF / `68.7%` `E_stem` *(8K cap)* |
| **MMLU-Pro** | `60.0%` | `69.4%` | **`77.2%`** | `82.6%` | `85.2%` | `68.3%` stock / `73.3%` RF / `86.7%` `E_stem` *(STEM-60)* |
| **AIME 2026 (no tools)** | `37.5%` | `42.5%` | **`77.5%`** | **`88.3%`** | **`89.2%`** | — *(AIME25 10% @2.5K)* |
| **LiveCodeBench v6** | `44.0%` | `52.0%` | **`72.0%`** | `77.1%` | `80.0%` | `47.5%` p@1 / `82.5%` RET@4 *(LCB40 8K)* |
| **Codeforces Elo** | `633` | `940` | `1659` | `1718` | **`2150`** | — |
| **Tau2 (tool-use avg)** | `24.5%` | `42.2%` | **`69.0%`** | `68.2%` | **`76.9%`** | — |
| **HLE (no tools / w/ search)** | `—` | `—` | `5.2%` / `—` | `8.7%` / `17.2%` | **`19.5%` / `26.5%`** | — *(v5.0.2 Qwen3.8-27B = `15.3%`, 35B = `11.1%`)* |
| **MMMU-Pro (Vision)** | `44.2%` | `52.6%` | **`69.1%`** | `73.8%` | **`76.9%`** | — |
| **MATH-Vision** | `52.4%` | `59.5%` | **`79.7%`** | `82.4%` | **`85.6%`** | — |
| **OmniDocBench 1.5** *(edit dist ↓)* | `0.290` | `0.181` | `0.164` | `0.149` | **`0.131`** | — |
| **Audio: CoVoST ↑ / FLEURS ↓** | `33.5` / `0.09` | `35.5` / `0.08` | **`38.5` / `0.069`** | None | None | None |
| **MRCR v2 128K (8-needle)** | `19.1%` | `25.4%` | `43.4%` | `44.1%` | **`66.4%`** | — |
| **AA Index v4.0 (Historical)** | — | `19` | — | `31` | `39` | `32` *(Qwen3.5-27B = 42)* |
| **AA v5.0.2 Agentic Sub-Tests** *(Stock, web-verified)* | — | — | `v5=3` (CritPt `2.5%`, HLE `5.2%`, Omni `-52.3` / `15.7%` acc) | TB4.1 `0%` (Hard `13.6%`), CritPt `6.0%`, HLE `6.2%`, Omni `-52` (`18.4%`) | TB4.1 `0%` (Hard `36.4%`), CritPt `4.0%`, HLE `7.2%`, Omni `-48.5` (`19.9%` acc / `14.5%` non-halluc) | Unlisted *(Qwen3.8-27B = 20, Qwen4-35B = 25, Kimi K3.1 = 47)* |

**Massive Strategic Takeaway from the Benchmark Table:**
Stock Gemma 4 models exhibit an **extreme bimodal split**:
- **Raw Intelligence & Multimodality:** Already **far stronger than stock `Qwen3.5-9B`** — even `Gemma 4 12B Unified` (`78.8%` GPQA, `77.5%` AIME26, `72.0%` LCBv6, `69.1%` MMMU-Pro, `69.0%` Tau2) beats our **post-trained** `Qwen3.5-9B + E_stem_think` (`68.7%` GPQA) out of the box!
- **AA v5.0.2 Execution & Calibration Collapse:** Stock Gemma 4 collapses on `Terminal-Bench 4.1 (0%)`, `CritPt v2 Hard (2.5–6%)`, and `Omniscience non-hallucination (14.5%)` — **the exact 50% of AA v5.0.2 (`35%` execution + `15%` Omniscience) where our Minsky `E_exec_recover` + `Paged-SWA-CoW` rollback + isolated `τ`-calibration delivers its biggest verified leverage!**

---

## 3. Exact Apples-to-Apples Minsky Physics (`Gemma 4` vs `Qwen3.5-9B`)

### 3.1 Exact Algebraic & Binary-Tensor Discovery: Universal Scalar `k_norm` Full-Head Folding (`23/23` Global Layers Verified!)
Inspecting [llb_gemma4.cuh#L944-L978](file:///home/omen/worktrees/eureka-minsky-register/host/llb_gemma4.cuh#L944-L978) and directly reading every global `k_norm.weight` (`d=512`) tensor from official HuggingFace BF16 safetensors via HTTP Range requests (and Astra's independent local GGUF v3 audit, SHA-256 `967c035f...`) proves a **universal structural law across ALL THREE `attention_k_eq_v = true` Gemma 4 checkpoints (`12B`, `26B-A4B`, `31B`)**:
- Because `wv` is omitted, $v_{\text{raw}} \equiv k_{\text{raw}} = x W_K$.
- The cached value vector is unweighted RMSNorm (no RoPE), and the key vector applies learnable $D_w = \operatorname{diag}(w_K)$ followed by proportional NeoX RoPE (`partial_rotary_factor = 0.25`, rotating **exact NeoX index pairs `[0,64) ∪ [256,320)`**, NOT contiguous `[:128]`!):
  $$V_{\text{cached}} = \frac{k_{\text{raw}}}{\sqrt{\frac{1}{d}\sum_{i=1}^d k_{\text{raw},i}^2 + \epsilon}}, \qquad K_{\text{pos}} = R_{\text{pos}}\, D_w\, V_{\text{cached}}$$
- **Direct Binary Proof (`23/23` Global Layers Across `12B`, `26B-A4B`, `31B`):** Every single global `k_norm.weight` tensor is **strictly channel-constant ($D_w = c_\ell I$, `uniq = 1`, `std = 0.0`, `max_rot_pair_diff = 0.0`, `peak/rms = 1.000`)**:
  - **`google/gemma-4-12B-it`** (`model.safetensors`, 8/8 global layers): `L5=0.060547, L11=0.061768, L17=0.060547, L23=0.063965, L29=0.065430, L35=0.062500, L41=0.063965, L47=0.061523` (`max = 0.065430`).
  - **`google/gemma-4-26B-A4B-it`** (HF BF16 & local Q5_K_M GGUF, 5/5 global layers): `L5=0.062256, L11=0.060059, L17=0.063477, L23=0.063477, L29=0.061523` (`max = 0.063477`).
  - **`google/gemma-4-31B-it`** (HF BF16, 10/10 global layers): `L5=0.061523, L11=0.060303, L17=0.060547, L23=0.064453, L29=0.062500, L35=0.065430, L41=0.064941, L47=0.063477, L53=0.062988, L59=0.060059` (`max = 0.065430`).
- **Consequence (Stronger Than Per-Key Reconstruction!):** Because $D_w = c_\ell I$ **commutes with $R_{\text{pos}}$ on ALL 512 dimensions**, we fold $c_\ell$ onto `Q` **once per query head**:
  $$q_p^\top R_t D_w v = (c_\ell q_p)^\top R_t v$$
  Eliminating ALL per-key `w_K` multiplies inside the FlashDecoding inner loop, guaranteeing **zero channel-outlier amplification** (Astra synthetic probe: `2.67e-15` FP64 score error, `4.28e-8` FP16 KL, `2.85e-5` Q8 KL), and cutting global KV storage by an **exact `2.0×`**! We enforce a **4-mode load-time gated `K=V` contract** (Mode 0 Dual ref, Mode 1 Single-V general `w_K`, Mode 2 Single-V validated scalar fold $c_\ell q_p$, Mode 3 Mixed per-layer fallback) verifying `uniq == 1` & finiteness at load time.

### 3.2 Exact Per-Token Global KV & Bounded SWA Ring Formulas

For any Gemma 4 model with unique (non-KV-shared) layers $N_{\text{swa}}, N_{\text{full}}$:
- **Global KV per token (FP16):**
  $$B_{\text{glob,F16}}^{\text{dual}} = N_{\text{full}} \cdot 2 \cdot n_{\text{kv,full}} \cdot d_{\text{full}} \cdot 2, \qquad B_{\text{glob,F16}}^{\text{fused}} = N_{\text{full}} \cdot (1 \text{ if } K{=}V \text{ else } 2) \cdot n_{\text{kv,full}} \cdot d_{\text{full}} \cdot 2$$
- **SWA KV per token & full ring (`W_swa` tokens, FP16 — note `attention_k_eq_v` is `false` on SWA layers!):**
  $$B_{\text{swa,F16}}^{\text{tok}} = N_{\text{swa}} \cdot 2 \cdot n_{\text{kv,swa}} \cdot d_{\text{swa}} \cdot 2, \qquad S_{\text{ring,F16}} = W_{\text{swa}} \cdot B_{\text{swa,F16}}^{\text{tok}}$$
- **Block-32 `Q8_0` (`34 B / 32 elems = 1.0625 B/elem`):** multiplies every FP16 KV / SWA size by **`17/32 = 0.53125×` (`46.875%` reduction)**.
- **Independent Agent Memory at Context $L$:**
  $$M_{\text{agent}}(L) = \min(L, W_{\text{swa}}) \cdot B_{\text{swa}}^{\text{tok}} + L \cdot B_{\text{glob}}$$
- **Shared-Prefix Post-`POP` Branch Delta (diverging by $D < W_{\text{swa}}$ tokens, e.g., $D=64$ `<minsky_ret>`):**
  $$M_{\text{branch}}(D) = D \cdot \left(B_{\text{swa}}^{\text{tok}} + B_{\text{glob}}\right) \quad \text{(vs. Qwen3.5's } S_{\text{GDN}} + D \cdot B_{\text{glob}} \text{!)}$$

| Model | Unique Layers (`SWA`/`Full`) | Global KV F16 Dual / **Fused `K=V`** (`KiB/tok`) | Global KV Q8_0 **Fused** (`KiB/tok`) | SWA Per-Tok F16 (`KiB/tok`) | Full SWA Ring (or GDN) F16 / **Q8_0** (`MiB`) | Shared `D=64` Delta F16 / **Q8_0** (`MiB`) | Indep. `4K` Agent F16 Dual / **Fused** (`MiB`) | Indep. `128K` Agent F16 Dual / **Fused** (`MiB`) | Indep. `128K` Q8_0 **Fused** (`MiB`) | Beats `Qwen3.5-9B` F16 at $L >$ (Dual / **Fused**) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Gemma 4 E2B`** | `12` / `3` *(20 shared)* | `6.00` / `6.00` | `3.19` | `12.0` | `6.00` / **`3.19`** | `1.12` / **`0.60`** | `30.0` / `30.0` | `774` / `774` | **`411`** | **Always** (`L ≥ 1`) |
| **`Gemma 4 E4B`** | `20` / `4` *(18 shared)* | `16.00` / `16.00` | `8.50` | `40.0` | `20.00` / **`10.625`** | `3.50` / **`1.86`** | `84.0` / `84.0` | `2,068` / `2,068` | **`1,099`** | **`368` toks** |
| **`Gemma 4 12B`** | `40` / `8` | `16.00` / **`8.00`** | **`4.25`** | `320.0` | `320.00` / **`170.00`** | `20.50` / **`10.89`** | `384.0` / `352.0` | `2,368` / **`1,344`** | **`714`** | `19,568` / **`13,045` toks** |
| **`Gemma 4 26B-A4B`** | `25` / `5` | `20.00` / **`10.00`** | **`5.31`** | `200.0` | `200.00` / **`106.25`** | `13.12` / **`6.97`** | `280.0` / `240.0` | `2,760` / **`1,480`** | **`786`** | `15,851` / **`8,646` toks** |
| **`Gemma 4 31B`** | `50` / `10` | `80.00` / **`40.00`** | **`21.25`** | `800.0` | `800.00` / **`425.00`** | `52.50` / **`27.89`** | `1,120.0` / `960.0` | `11,040` / **`5,920`** | **`3,145`** | Never vs 9B *(beats 27B @ `L > 32,341`)* |
| *`Qwen3.5-9B` (Ref)* | `24` GDN / `8` Full | `32.00` | `17.00` | `0` (GDN) | `25.50` / **`14.25`** *(FP32 `51.0`)* | `27.50` / **`15.31`** | `142.25` *(Q8 GDN)* | `4,110` | `2,190` | Baseline |
| *`Qwen3.5-27B` (Ref)* | `48` GDN / `16` Full | `64.00` | `34.00` | `0` (GDN) | `75.75` / **`42.00`** *(FP32 `151.5`)* | `79.75` / **`44.12`** | `298.00` *(Q8 GDN)* | `8,234` | `4,394` | Reference 27B |
| *`Qwen4-35B-A3B` (Ref)* | `30` GDN / `10` Full | `26.25` *(incl. QSA)* | `16.88` | `0` (GDN) | `32.38` / **`18.32`** *(FP32 `64.3`)* | `34.02` / **`19.37`** | `123.32` *(Q8 GDN)* | `3,378` | `2,178` | Reference 35B MoE |

### 3.3 Explicit Live-State Rollback Law & Crucial Kernel/Crossover Corrections (Rev 2)

> [!IMPORTANT]
> **Central Architectural Discovery:** Treating Gemma 4's SWA ring (`200–800 MiB` FP16) like Qwen3.5's GDN state (`14.25 MiB` Q8_0) by copying the full ring on `PUSH` is a **catastrophic anti-pattern** (`11.9×` worse per snapshot on 12B!). Because Gemma 4's historical KV entries are immutable mathematical objects, rollback physics is governed by the **exact count of distinct live historical entries** across persistent `FrameRoot` page tables:

1. **Regime 1 — Active Speculative Search & Nested Rollback (`PUSH → junk → POP`):**
   - **Zero-Copy Persistent `FrameRoot` + Branch-Relative Extents:** At `PUSH`, `B_payload_copied = 0` (swap persistent `FrameRoot` pointers + scalar metadata; retire discarded child roots asynchronously via deferred reclamation queue with GPU completion events). Active transient working set for a depth-$d$ nested chain with child lengths $J_i$:
     $$M_{\text{chain}} = s\!\left[W + \sum_{i=1}^{d}\min(J_i, W)\right] + g\!\left(L + \sum_{i=1}^{d} J_i\right) + M_{\text{overhead}}$$
     *(Concrete depth-$4$ stress test at `PUSH(1500)`, $J_i = 1200$ fused F16: **`1,649 MiB` on `12B`**, **`1,062 MiB` on `26B-A4B`**, `198 MiB` on `E4B`, `4,246 MiB` on `31B` — parent SWA pages stay physically live until popped, or asynchronously compressed to Q8 cold hibernation! Note: `@minsky-builder`'s live RTX 3090 CUDA probe proved `26B-A4B` MoE Q8_0 SWA rollback amplifies KL to **`1.26e-2` BF16 / `1.15e-2` FP32 (`1/16` AR)** vs dense 12B `9.01e-4` / `1.77e-4` — confirming lossless native-precision CoW is mandatory for MoE active rollback!)*
   - **Three Hard Kernel & HF Invariants Caught in Pass 1:**
     - **Nested HF Double-Crop Failure:** HF `DynamicSlidingWindowLayer` keeps `W-1` tokens; calling `crop(-1200)` twice (`1500→2700→3900→POP→POP`) wipes outer SWA history to **`0` entries**. Production Gate 0 MUST hold persistent parent tensor/page references + restore `cumulative_length` atomically.
     - **Unaligned Partial-Page Doubling (`saved_pos = 1500`):** Naive `P=64` aligned CoW doubles `D=64` deltas (`20.5 → 41.0 MiB` on 12B). Fix: **branch-relative extents** `(abs_start, len, phys_page, phys_off)` with **`16`-token subpages packed into `64`-token superpages** (plus global CoW whenever simultaneous siblings diverge).
     - **Eureka Saturated SWA Batched-Prefill Overwrite (`llb_gemma4.h:1059-1112`) & 12B Global Q-Head Tiling:** Writing a batch of `M` tokens into a size-`W` ring before attention corrupts `M-1` historical slots (`63` slots / `2,016` Q-K refs at `M=64`; `511` / `130,816` at `M=512`). Fix: keep **`W - 1 + M`** addressable positions live during attention (immutable parent pages + scratch append; retire expired pages post-attention; interim non-paged ring quick-fix: `kv_cap = 2048`). For `12B` global decode (`16/1 = 16` Q-heads/group vs Eureka's 8-warp kernel), tile into `2 × 8` query heads per KV group!
2. **Regime 2 — Shared-Prefix Warm Investigation Trees (Budgeted `<minsky_ret>` `D ≤ 64`):**
   - Exact shared-prefix crossover vs `Qwen3.5-9B` (`Q8_0` GDN + `Q8_0` KV): Gemma 4 stays smaller up to **`D = 154` tokens on `26B-A4B`** and **`D = 92` tokens on `12B`**! Keeping `<minsky_ret>` compact (`D ≤ 64` tokens: artifact handle, hash, diagnostic category, next action; full logs behind `LOAD`) keeps `26B-A4B` (`6.97 MiB`) and `12B` (`10.89 MiB`) strictly smaller than `Qwen3.5-9B` (`15.31 MiB`).
3. **Regime 3 — Independent Long-Context Agents & Exact Two-Sided Crossovers:**
   - Exact low-context / high-context intersections vs `Qwen3.5-9B` (F16 Gemma vs F16 Qwen KV + Q8 GDN): **`12B` wins for `L < 49` AND `L > 13,045`** (`L > 12,509` all-Q8); **`26B-A4B` wins for `L < 82` AND `L > 8,646`** (`L > 8,061` all-Q8); **`E4B` wins for ALL `L ≥ 1`** (at `512` toks, `28.0 MiB` vs `30.25 MiB` Qwen).
   - **Exact `26B-A4B` vs `12B` Crossover (Fused F16):** $320 + \frac{8L}{1024} = 200 + \frac{10L}{1024} \implies \mathbf{L = 61,440\text{ tokens}}$! Below `60 Ki` tokens, `26B-A4B` uses less per-agent KV than `12B`; above `60 Ki` tokens, `12B`'s single global KV head wins.

### 3.4 Single-GPU Capacity Matrix (`24 GiB RTX 3090` & `80 GiB H100/A100`)
*Clean dedicated GPU budget assumptions matching `probe_qwen35_9b.py` conventions: RTX 3090 = `22,400 MiB` allocatable after CUDA ctx/workspace/512 MiB reserve minus weights & 1 active 16K F16 context; H100/A100-80GB = `77,824 MiB` allocatable after CUDA ctx/workspace/1 GiB reserve minus weights & 1 active 16K F16 context. All counts below are **ANALYTICAL** (except `Qwen3.5-9B` RTX 3090 measured `1,093` slab / `973` per-slot at desktop-shared `16.00 GiB` free).*

| Model & Precision (`KV Mode`) | Free VRAM (`GiB`) | Shared `D=64` Warm Branches (`F16` / **`Q8_0`**) | Full-Ring / GDN Diverged (`F16` / **`Q8_0`**) | Indep. `4K` Agents (`F16`) | Indep. `16K` Agents (`F16`) | Indep. `128K` Agents (`F16` / **`Q8_0`**) |
|---|---:|---:|---:|---:|---:|---:|
| **RTX 3090 (24 GiB) — QAT Q4_0 / Q4_K_M** | | | | | | |
| `Qwen3.5-9B (Q4_K_M)` *(Ref)* | `15.86` | `590` / `1,060` | `636` / **`1,139`** *(meas: `1,093`)* | `114` | `30` | `3` / `7` |
| `Gemma 4 E2B (Q4_0, dual)` | `18.66` | `16,981` / **`31,964`** | `3,183` / `5,993` | `636` | `187` | `24` / `46` |
| `Gemma 4 E4B (Q4_0, dual)` | `16.80` | `4,916` / **`9,254`** | `860` / **`1,619`** | `204` | `62` | `8` / `15` |
| **`Gemma 4 12B (Q4_0, fused K=V)`** | **`14.94`** | `746` / **`1,404`** | `47` / `89` | `43` | **`34`** | **`11` / `21`** |
| `Gemma 4 12B (Q4_0, dual KV)` | `14.82` | `722` / `1,359` | `47` / `89` | `39` | `26` | `6` / `12` |
| **`Gemma 4 26B-A4B (Q4_0, fused K=V)`** | **`8.08`** | `630` / **`1,185`** | `41` / `77` | `34` | `22` | `5` / `10` |
| `Gemma 4 31B (W4A16-CT)` | `-1.20` | *OOM on 24 GiB w/ 16K ctx* | — | — | — | — |
| **H100 / A100 (80 GiB) — Full BF16 (Training + Serving)** | | | | | | |
| `Qwen3.5-9B (BF16)` *(Ref)* | `58.69` | `2,185` / `3,924` | `2,356` / `4,217` | `422` | `114` | `14` / `27` |
| `Qwen3.5-27B (BF16)` *(Ref)* | `24.56` | `315` / `570` | `332` / `598` | `84` | `23` | `3` / `5` |
| `Gemma 4 E4B (BF16, dual)` | `60.84` | `17,799` / **`33,504`** | `3,114` / `5,863` | `741` | `225` | `30` / `56` |
| **`Gemma 4 12B (BF16, fused K=V)`** | **`53.29`** | `2,661` / **`5,010`** | `170` / `320` | `155` | **`121`** | **`40` / `76`** |
| `Gemma 4 26B-A4B (BF16, fused K=V)` | `27.58` | `2,151` / `4,050` | `141` / `265` | `117` | `78` | `19` / `35` |
| `Gemma 4 31B (BF16, fused K=V)` | `16.34` | `318` / `600` | `20` / `39` | `17` | `11` | `2` / `5` |
| **`Gemma 4 31B (W4A16-CT, fused K=V)`** | **`52.93`** | `1,032` / **`1,943`** | `67` / `127` | `56` | `37` | `9` / `17` |

*(Note: Adding `mmproj` on RTX 3090 subtracts only `0.16 GiB` on encoder-free `12B`, vs `1.11 GiB` on `26B-A4B` and `0.92 GiB` on `E4B`!)*

### 3.5 LoRA `W += BA` Frame-Merge & Read-Only NVMe Swap Physics (`r=64` BF16)
Computed directly from exact per-layer projection shapes (accounting for omitted `v_proj` on `K=V` global layers, omitted `k_proj`/`v_proj` on KV-shared layers, and E2B's `2×` MLP on shared layers):

| Model & LoRA Scope (`r=64`, BF16) | Trainable Params | Adapter Size (`MB`, dec.) | Gen5 / Gen4 / Local Cold (`14`/`6`/`2.94 GB/s`) | Adapted Base Matrices | Materialized BF16 Merge `≥4mn` (`300` / `1,200 GB/s`) | Structural Assessment |
|---|---:|---:|---:|---:|---:|---|
| *`Qwen3.5-9B` (archived `r=64`)* | `173.0M` | `346.0 MB` | `24.7 / 57.7 / 117.7 ms` | `~6.9B` | `92.0 / 23.0 ms` | Clean dense merge (`95.3%` stock speed) |
| **`Gemma 4 E4B` (KV-Neutral Suffix `L24..41`!)** | **`55.6M`** | **`111.3 MB`** | **`7.9 / 18.5 / 37.9 ms`** | `~1.9B` | **`25.3 / 6.3 ms`** | **Zero donor-KV recompute! (`0.0` logit diff vs full rerun!)** |
| **`Gemma 4 E4B` (Full Attn + MLP)** | `139.5M` | `279.1 MB` | `19.9 / 46.5 / 94.9 ms` | `~4.4B` | `58.7 / 14.7 ms` | Fast; PLE tables stay frozen & untouched |
| **`Gemma 4 12B` (All Attn + Dense MLP)** | **`262.3M`** | **`524.6 MB`** | **`37.5 / 87.4 / 178.4 ms`** | `10.90B` (`20.30 GiB`) | **`145.3 / 36.3 ms`** (`43.6 GB` RW) | **Dense RLVR leader** (`r=32` = `262 MB`; use low-rank epilogue for rapid interleaving, materialized merge for long batches) |
| **`Gemma 4 26B-A4B` (Shared MLP + Attn + `7,680 B` Router Bias)** | **`74.3M`** | **`148.7 MB` (+`7.7 KB`)** | **`10.6 / 24.8 / 50.6 ms`** | **`1.645B` (`53.55%` of active!)** | **`21.9 / 5.48 ms`** (`6.58 GB` RW — **`6.6×` faster than 12B!**) | **Co-Primary Execution Challenger:** controls `53.55%` of active per-token Attn+FFN + steers 128 frozen experts via bounded pre-softmax `b_f` (`2‖δz‖∞ < z_(8)-z_(9)`)! |
| `Gemma 4 26B-A4B` (ALL 128 Experts, fused gate-up / split) | `1,978M` / `2,670M` | `3.955` / `5.339 GB` | `282 / 659 / 1,345 ms` *(fused)* | `24.48B` | `326 / 81.6 ms` | Upper-bound experimental arm only; breaks rapid frame swapping |
| **`Gemma 4 31B` (All Attn + Dense MLP)** | `489.7M` | `979.4 MB` | `70.0 / 163.2 / 333.1 ms` | `29.29B` (`54.55 GiB`) | `390.5 / 97.6 ms` (`117.2 GB` RW) | H100 dense ceiling (`r=32` = `490 MB`; low-rank epilogue preferred for rapid switches) |

**Key Rev 2 Correction on MoE (`26B-A4B`) vs. Dense (`12B`):**
- Counting against **active per-token Attn+FFN weights** (`1.645B` shared + `1.427B` active routed = `3.072B`), `26B-A4B`'s `148.7 MB` shared-path LoRA controls **`53.55%` of active per-token projection capacity** AND merges **`6.6×` faster in HBM** (`6.58 GB` RW = `5.48 ms` @ `1,200 GB/s` vs `43.60 GB` RW = `36.3 ms` on `12B`)!
- Adding a **`7,680 B`** (`30 × 128 × 2` BF16) zero-mean bounded pre-softmax frame router bias $b_f = \alpha_f \tanh(u_f) - \overline{u}$ (trained with full-128-way KL regularizer $\lambda_r D_{KL}(p_{\text{base}}\|p_f)$ and stability invariant $2\|\delta z\|_\infty < z_{(8)} - z_{(9)}$) turns `26B-A4B` into a **genuine co-primary Macro-MoE contender** for control/execution recovery — while Dense `12B` retains the lead on dense multimodal RLVR, new parametric knowledge injection (`sdk_direct`), audio, and `>60K` context!

---

## 4. Revised Co-Primary Backbone Verdict (Rev 2 — Post-Pass 1 Convergence)

### Co-Primary #1A — Best Native CUDA/Execution Rollback & `<60K` Fast Specialist Challenger: **`google/gemma-4-26B-A4B-it`**
- **Promoted to Co-Primary on Four Hard Silicon & Physics Proofs:**
  1. **Already Running on Local Silicon Today:** `/mnt/storage/Models/google_gemma-4-26B-A4B-it-Q5_K_M.gguf` runs at **`177.80 tok/s` `tg128@16`** (`1.43×` faster than `Qwen3.5-9B`), `5,256–5,685 tok/s` `pp512` in Eureka's 44-kernel CUDA/Vulkan/Metal/WebGPU runtime (`host/llb_gemma4.h`).
  2. **Stronger Raw Reasoning & Lower KV Up to `61,440` Tokens:** `82.3%` GPQA, `88.3%` AIME 2026 (`+10.8 pp` over 12B), `77.1%` LCBv6, `73.8%` MMMU-Pro; smaller SWA (`200 MiB` vs `320 MiB`), wider shared-branch advantage (`D ≤ 154` vs `92` tokens over Qwen3.5-9B), and `1,062 MiB` vs `1,649 MiB` depth-4 nested working set.
  3. **Verified Scalar Global `k_norm` (`max = 0.063477`, `uniq = 1`) + `6.6×` Faster Specialist Merge:** `148.7 MB` Shared-Attn+MLP LoRA controls **`53.55%`** of active per-token Attn+FFN weights (`6.58 GB` RW = `5.48 ms` @ `1,200 GB/s`) + **`7,680 B`** bounded pre-softmax frame router bias $b_f$ steers all 128 frozen experts cleanly.
- **Role in Sequencing:** **First native CUDA `Paged-SWA-CoW` + scalar-folded `K=V` implementation**, plus the matched **6-arm + `sdk_direct` execution challenger** against `12B`.

### Co-Primary #1B — Best 1:1 Dense Successor to `Qwen3.5-9B`, Multimodal RLVR & `>60K` Long-Context Leader: **`google/gemma-4-12B-it` (12B Unified Encoder-Free)**
- **Why it Co-Leads for Dense RLVR, Unified Multimodality & Long Context:**
  1. **Dense Gradient Cleanliness & `53.3 GiB` H100 BF16 Headroom:** `22.28 GiB` BF16 (trains `~2×` faster than `26B-A4B`'s `48.07 GiB` on 1× H100 with zero MoE router complexity) and `6.66 GiB` Q4_0+mmproj on RTX 3090 (`14.94 GiB` free). Strong raw baseline: `78.8%` GPQA, `77.5%` AIME26, `72.0%` LCBv6, `69.0%` Tau2, `69.1%` MMMU-Pro, **plus native Audio (`CoVoST 38.5 / FLEURS 0.069`)**.
  2. **Best `>60K` Global KV in Class (Scalar-Folded `k_norm` Verified `8/8` Layers!):** **`8.0 KiB/tok` F16 (`4.25 KiB/tok` Q8_0)** beats `26B-A4B` above `L = 61,440` and beats `Qwen3.5-9B` by `3.06×` at `128K` (`1,344 MiB` vs `4,110 MiB`).
  3. **Encoder-Free Unified Residual Stream:** Raw `48×48` vision patches + `640`-sample audio frames enter Layer 0 in one shared `d=3840` space — ideal for modality-separated `FrozenDirectionalEncoder` K-Lines, unified multimodal LoRA, and high-capacity new-knowledge memorization (`262.3M` params at `r=64` vs `74.3M` on 26B shared).
- **Decisive Arbitrator (Matched 6-Arm Trial):** Lock a head-to-head trial on identical data/tokens/GPU-hours comparing `26B-A4B` Arms A–E (`Stock`, `Attn`, `Shared+Attn`, `+7,680 B router bias`, `+low-rank router`, plus param-matched `Arm C+` `r=224` on `sdk_direct`) against `12B` dense `r=64` (Arm F) on both **execution recovery (`E_exec_recover`)** AND **new knowledge injection (`sdk_direct`)** — letting **verified successful tasks per GPU-second** pick the production winner!

### Rank #3 — Best Frontier Trophy 2 Ceiling (Within Gemma 4): **`google/gemma-4-31B-it` Dense** *(with Honest `47+` Boundary)*
- **Why it is the Gemma 4 Ceiling:** Highest raw dense reasoning & knowledge (`84.3%` GPQA, `89.2%` AIME 2026, `80.0%` LCBv6, `2150` Codeforces, `76.9%` Tau2, `76.9%` MMMU-Pro, `66.4%` MRCR-128K, and **`19.5%` HLE no-tools / `26.5%` w/ search** — `3.75×` higher than 12B!), clean dense `W += BA` (`490 MB` at `r=32`, `979 MB` at `r=64`), and official `469.5M` KV-shared MTP drafter.
- **Honest First-Principles Assessment on `47+` AA v5.0.2:**
  - On `1× 80 GiB H100` (W4A16-CT `21.67 GiB` + `Paged-SWA-CoW` + Fused `K=V` + Minsky `E_exec_recover` + calibrated Omniscience + Diamond-Fork verification), **`Gemma 4 31B` + Minsky has a realistic path to `32–42` AA v5.0.2** — decisively beating `Qwen3.8-27B (20)` and `Qwen4-35B-A3B (25)` and challenging `DeepSeek-V4.1-Flash (41)`.
  - **HOWEVER, beating `Kimi K3.1 Pro (47)` on a `31B` trunk alone faces a hard parametric-knowledge ceiling** on the `25%` no-tool pillars (`Omniscience accuracy` `19.9%` vs Kimi `48.9%` = `-2.9 pts`, `HLE-Diamond` `7.2–19.5%` vs Kimi `37.3%` = `-1.8 to -3.0 pts`, `GDP.pdf` vs Kimi `31.4%`). Reaching **`47+` Trophy 2** requires **porting the verified Minsky × Gemma 4 architecture** onto either (a) a frontier-scale open MoE trunk (`DeepSeek-V4.1-Flash` / `Kimi-K3.1-Pro`) or (b) scaling `31B` with a deep library of read-only NVMe Macro-MoE domain/factual side-brains plus multi-branch discriminative verification.

### Specialist Roles for `E4B` & `E2B`
- **`Gemma 4 E4B` (`4.80 GiB` Q4_0, `18` KV-shared layers, `20 MiB` FP16 / `10.625 MiB` Q8_0 ring):** **Best Local Gate 0 & Massive-Swarm Hibernation Testbed** (`1,619` full-ring / `9,254` `D=64` warm branches on RTX 3090; already has local HF config cached; validates `num_kv_shared_layers` + PLE + audio/vision rollback physics cheaply before H100 bursts).
- **`Gemma 4 E2B` (`3.12 GiB` Q4_0, `20` KV-shared layers, `3.19 MiB` Q8_0 ring):** Edge/laptop ultra-fast CI smoke-test companion (`31,964` `D=64` branches on 3090), not a frontier reasoning trunk (`43.4%` GPQA).

---

## 5. Eight Concrete Frontier Minsky × Gemma 4 Innovations (Rev 2 — Unified with Pass 1 Breakthroughs)

### Innovation 1 — Persistent `FrameRoot` `Paged-SWA-CoW` + Scalar-Folded Single-Buffer `K=V`
- **Mechanism:** Branch-relative extents (`16`-tok subpages in `64`-tok superpages) with persistent `FrameRoot` handles (zero-copy `PUSH`/`POP`, deferred GPU-event page reclamation, `W - 1 + M` live attention span for batched prefill & MTP verification, explicit `open_bidirectional_span == False` vision checkpoint gate). On all 23 verified global layers (`12B`, `26B-A4B`, `31B`), fold scalar `c_ℓ` onto `Q` once per head and rotate only NeoX pairs `[0,64) ∪ [256,320)` under a 4-mode load-time gated contract.

### Innovation 2 — Modality-Separated Unified `FrozenDirectionalEncoder` K-Lines (`99.32%` Proven Baseline)
- **Mechanism:** Replace lexical hashing with frozen residual hooks (sweep `12B`: `24/30/36/42`; `26B`: `15/18/22/24/27`; `E4B`: `21/23/24/31/36/40`, asserting `hidden.shape[1] == input_token_count` to guard against HF `logits_to_keep=1` slicing before shared layers!). Pool **separately by modality** (`v = norm([α_T m̄_T, α_Q h̄_last_text, α_V m̄_V, α_A m̄_A, m_presence])`) so 280 vision tokens never drown out a 40-token text instruction (`87.5%` dilution fix!), fail-closed on SHA-256 manifest mismatch.

### Innovation 3 — KV-Shared MTP Drafter (`-assistant`) + `5.55 MB` Co-Adapted Shim & Adaptive `K`
- **Mechanism:** Pair `12B`/`26B`/`31B` with Google's 4-layer KV-shared (`0 B` extra KV; note `use_ordered_embeddings=false`, so centroid pruning is inactive) MTP drafters, enforcing committed-boundary synchronization (unverified draft tokens never execute tools/registers/`POP`), exact softcap-aware verification (`softcap=30.0` target vs `null` assistant), adaptive `K ∈ {0,1,2,4,6}`, and a **`5.546 MB` rank-16 BF16 assistant shim** (`5.112 MB` 4L Q/O+MLP + `0.434 MB` bridge) bundled inside the NVMe specialist pack.

### Innovation 4 — KV-Neutral Specialist Suffixes (E4B `L24..41` `111.3 MB` + Generalized 4L Borrowing Heads on `12B/26B/31B`!)
- **Mechanism (Pass 1 Breakthrough B1 + Architect Extension):** On `E4B`, layers `24..41` (`42.9%` of depth) borrow KV exclusively from donors `L22/L23` — switching a **`111.28 MB` `r=64` borrower-only specialist** reproduces full-rerun specialist logits to **`0.0` diff** with **zero donor-KV recomputation**! **Architect Extension to Flagship Models:** Because Google's `-assistant` architecture already proves a `4`-layer `num_kv_shared_layers=4` borrowing head wired onto `12B` (`L46/47`), `26B` (`L28/29`), and `31B` (`L58/59`), we can deploy **KV-neutral 4-layer borrowing verifier/arbitration heads** on ALL flagship Gemma 4 trunks — running multiple specialist evaluations over one shared prefix with zero prefix recompute!

### Innovation 5 — Transactional Artifact Recovery + Leave-One-Out Counterfactual Sibling Credit (Pass 1 Breakthrough B2)
- **Mechanism:** Fix `TMSEvidenceGraph.commit_return()` (stage artifact hash updates and invalidate stale descendants *before* checking dependency activity, enforce `verified(v) ⇒ ∧_u (active(u) ∧ verified(u))`). Train recovery policies over `{STOP, POLL, LOAD, PATCH, RECALCULATE, RETRY}` using leave-one-out sibling advantage $A_i = U(s, a_i) - \frac{1}{K-1}\sum_{j\ne i} U(s, a_j)$ on action spans only — paired with unified behavior log-probabilities (`top_p=1` or explicit support tracking) and trajectory-level GRPO normalization.

### Innovation 6 — Evidence-Sensitive Candidate Arbitration + Exact Marginal-Utility Omniscience (Pass 1 Breakthrough B3)
- **Mechanism:** Score competing branches via controlled evidence ablation $I_e(a) = \log p(a|x,e) - \log p(a|x,\tilde{e})$ (separating diagram/table-grounded derivations on `HLE-Diamond`/`GDP.pdf`/`Briefcase` from correlated hallucinations). On `AA-Omniscience v1.1`, replace ad-hoc textual `CONFIDENCE=95` with calibrated correctness probability gated by the exact marginal-utility law $p > \frac{5/D}{10/N + 5(F-1)/[D(D-1)]}$ (**`47.86%`** at Step 1's operating point) under a preregistered recall floor.

### Innovation 7 — Drift-Free Immutable-Base `W += BA` & Generation-Tagged KV Provenance
- **Mechanism:** Fixes `stock_exact_restore_match = false` by keeping $W_0$ strictly immutable: active H100 workspace $W_e = \mathrm{cast}_{BF16}(\mathrm{float}(W_0) + \frac{\alpha}{r} B_e A_e)$ for long homogeneous batches (`5.48 ms` on 26B shared vs `36.3 ms` on 12B dense @ `1,200 GB/s`), fused low-rank epilogues for rapid interleaving and Q4/Q5 CUDA/Vulkan decode (`y = GEMV_{Q4/Q5}(W_0, x) + \frac{\alpha}{r} B(Ax)`), and explicit frame KV provenance fingerprints (`base_sha, adapter_schedule, router_epoch, cache_fmt, mm_history`).

### Innovation 8 — Zero-Copy Two-Tier Pre-Question Counterfactual Forks
- **Mechanism:** Maintain **Tier-1 (Early, Pre-Question)** and **Tier-2 (Late, Post-Question)** `FrameRoot` pointers simultaneously at `0 B` copy cost, enabling distinct framing methods (*constructive proof* vs *counterexample* vs *numerical check*) without recurrent framing lock-in.

---

## 6. Five Sharpest Open Engineering & Physics Questions for Socratic Pass 1 (`@astra-critic`)

1. **Paged-SWA-CoW vs. HF `transformers` Cache Internals & RoPE Rewind:** In `transformers >= 5.5/5.10`, how does `Gemma4`'s `HybridCache` / `DynamicCache` actually index `sliding_attention` layers once `pos > sliding_window` (`1024`)? Does HF's sliding layer overwrite in-place ring slots or shift/slice `[..., -W:, :]`? If it shifts/slices, what is the exact memory-vs-correctness invariant needed so `PUSH` at `pos=1500` → `junk=1200` → `POP` restores both the exact `1024` SWA tokens `[476..1500)` AND exact `cache_position` for proportional RoPE (`partial_rotary_factor=0.25`, `theta=1e6`) on global layers vs default RoPE (`theta=1e4`) on SWA layers?
2. **Fused Single-Buffer `K=V` Numerical Parity & FlashAttention Kernel Trade-Off:** Caching only `V = RMSNorm_unweighted(k_raw)` and reconstructing `K = RoPE_0.25(w_K ⊙ V)` on read halves global KV bytes (`16 → 8 KiB/tok` on 12B), but does quantizing `V` to FP16/Q8_0 *before* multiplying by `w_K` (which may have large channel-wise outlier weights in Gemma 4!) amplify attention logit error compared to quantizing post-`w_K` `K`? Should we verify `max(|w_K|)` per layer on real Gemma 4 weights before committing to single-buffer `K=V`?
3. **Encoder-Free Vision/Audio Bidirectional Attention Mask Interaction with Minsky `PUSH`/`POP`:** Notice `use_bidirectional_attention = "vision"` in `12B`, `26B-A4B`, and `31B` `config.json`! Vision tokens inside `<boi>...<eoi>` use **bidirectional** attention masks during prefill, whereas text tokens are causal. What happens if a `PUSH` occurs *after* an image (safe, as long as image stays in prefix) vs *inside* a multi-image tool loop where an inspection screenshot (`Briefcase` rendered `.xlsx`/`.docx` page) is viewed inside a child frame and then `POP`ped? Does `Gemma4UnifiedForConditionalGeneration` leak any position/mask state across `POP`ped bidirectional vision blocks?
4. **MTP Drafter (`gemma-4-12B-it-assistant`) Stability Under `W += BA` Specialists & `final_logit_softcapping=30.0`:** Google's `12B-it-assistant` has `num_kv_shared_layers=4` (borrowing backbone KV) and `final_logit_softcapping=null` (while the target backbone applies `softcap=30.0`). When we merge a thinking-concision or execution-recovery LoRA (`E_stem_think` / `E_exec_recover`) into the backbone, does the frozen `423M` assistant retain high speculative acceptance (or suffer catastrophic acceptance collapse on new `<minsky_push>/<minsky_pop>` control tags), and is a tiny co-trained rank-16 MTP shim worth it vs pure backbone decode?
5. **`Gemma 4 12B Unified` vs `Gemma 4 26B-A4B MoE` vs `Gemma 4 31B Dense` Sequencing for AA v5.0.2:** Given that `26B-A4B` already runs at `177.8 tok/s` in Eureka CUDA today while `12B Unified` has superior dense LoRA geometry (`524 MB` vs `5.34 GB` all-experts), native audio, `8 KiB/tok` fused global KV, and `53.3 GiB` H100 BF16 headroom — should we execute **Gate 0/1 & Layer 2 execution training on `12B Unified` first** (using `E4B` locally for fast RTX 3090 KV-sharing/SWA smoke tests) and reserve `31B Dense` (H100 W4A16/BF16) for Trophy 2 scale-up, OR is there a compelling sparse-MoE adapter recipe that makes `26B-A4B` strictly dominate `12B` despite the 128-expert router?

---

## SUMMARY

- **Audit of `Qwen3.5-9B` Arc:** Verified across 10 receipts that `Qwen3.5-9B` proved Minsky's core thesis (`1,093` slab RTX 3090 frames, `124.3 tok/s`, `0 B` SSD write NVMe Macro-MoE, `95% vs 2.5%` Linear LoRA dominance over SwiGLU, `+28.79 pp` GPQA-198 with `5,321` tokens saved via `E_stem_think`, `+10.71 pp` Blind48 lift from `E_exec_recover` flat, and `99.32%` frozen Block-28 cosine routing), while exposing destructive `51 MiB` FP32 GDN state, `32 KiB/tok` F16 KV, Arm 3's fake reprompt rollback, and BF16 `W += BA; W -= BA` restore drift.
- **Exact `Gemma 4` Physics Breakthrough (Rev 2 Verified):** All five Gemma 4 models have immutable historical KV entries (zero destructive recurrent state). Persistent `FrameRoot` `Paged-SWA-CoW` with branch-relative `16/64`-tok extents and `W-1+M` batched prefill safety achieves `0 B` copy at `PUSH` and exact nested rollback (confirmed mandatory for MoE by `@minsky-builder`'s live RTX 3090 CUDA proof showing `26B-A4B` Q8_0 SWA rollback spikes KL to `1.26e-2` vs `9.01e-4` dense 12B). Direct HTTP-Range binary audits of HF safetensors proved **all `23/23` global `k_norm.weight` tensors across `12B` (`8/8`), `26B-A4B` (`5/5`), and `31B` (`10/10`) are channel-constant ($D_w = c_\ell I$, `max ≤ 0.06543`, `uniq = 1`)** — enabling full-head scalar folding onto `Q` across all 512 dims (rotating NeoX `[0,64) ∪ [256,320)`) for an exact `2.0×` global KV cut (`8.0 KiB/tok` on 12B, `10.0 KiB/tok` on 26B-A4B) with zero channel-outlier amplification.
- **Co-Primary Ranked Verdict (Post-Socratic Pass 1):**
  1. **Co-Primary #1A (First Native CUDA Rollback + `<60K` Fast Execution Challenger):** **`google/gemma-4-26B-A4B-it`** — already running at `177.80 tok/s` in Eureka CUDA, `82.3%` GPQA / `88.3%` AIME26, lower per-agent KV than `12B` up to `L = 61,440` (`D ≤ 154` shared-branch advantage over Qwen3.5-9B), **`148.7 MB` Shared-Attn+MLP LoRA covering `53.55%` of active per-token Attn+FFN (`6.6×` faster materialized merge than 12B)** + **`7,680 B` bounded pre-softmax frame router bias**.
  2. **Co-Primary #1B (Dense Multimodal RLVR + `>60K` Long-Context + Audio Leader):** **`google/gemma-4-12B-it` (12B Unified Encoder-Free)** — `6.66 GiB` Q4_0+mmproj, `22.28 GiB` BF16 (`53.3 GiB` H100 free), `78.8%` GPQA / `77.5%` AIME26 / `72.0%` LCBv6 + native audio, `8.0 KiB/tok` scalar-folded global KV (`3.06×` smaller than Qwen3.5-9B at 128K), unified multimodal `FrozenDirectionalEncoder` K-Lines, and `262.3M` dense LoRA capacity.
  3. **Frontier Dense Ceiling (`Trophy 2`):** **`google/gemma-4-31B-it` Dense** (`84.3%` GPQA, `19.5%` HLE no-tools; `32–42` AA v5.0.2 target with Minsky on 1× H100, with honest parametric-knowledge boundary vs Kimi 47).
  4. **Local CI & KV-Neutral Suffix Companion:** **`Gemma 4 E4B`** (`18` KV-shared layers, `10.625 MiB` Q8_0 ring, `111.28 MB` KV-neutral `L24..41` specialist suffix with `0.0` diff vs full rerun — generalizable to 4L KV-borrowing heads on `12B/26B/31B`!).
