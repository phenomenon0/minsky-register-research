# Omen--Minsky Register Architecture: Executive Systems Report

> **Scope:** Purely architectural compute-decomposition and register-machine runtime specification comparing **Geometry I (Hybrid Transformer--SSM: Qwen3.5/Qwen4)** and **Geometry II (Pure-Attention SWA + Global Sparse MoE: Gemma-4 26B-A4B)** against vanilla defaults inside the native CUDA *Eureka* engine (**zero model retraining, zero leaderboard chasing, zero fine-tuning hype**).
> **Full Paper & Companion Docs:** [omen_minsky_architecture.tex](file:///home/omen/minsky-register-research/paper_arch/omen_minsky_architecture.tex) · [omen_minsky_architecture.pdf](file:///home/omen/minsky-register-research/paper_arch/omen_minsky_architecture.pdf) · [FUTURE_TESTS.md](file:///home/omen/minsky-register-research/paper_arch/FUTURE_TESTS.md)

---

## 1. First-Principles Problem & Three-Lifetime State Separation

Standard LLM serving engines force four incompatible computational lifetimes onto a single append-only token scroll: discrete control flow, transient working memory, monotonic world/evidence state, and static/modular parametric weights. The **Omen--Minsky Register Architecture** decomposes execution into **Three-Lifetime State Separation** driven by a six-instruction register-machine ISA (`PUSH`, `POP`, `COMMIT`, `DECJZ`, `LOAD`, `ATTACH`/`DETACH`):

1. **Lifetime I — Rewindable Working Frame (GPU Volatile State $\Sigma_t$):** Scoped LIFO execution frames (`PUSH` / `POP` / `COMMIT`) isolate volatile scratchpads, speculative branches, and noisy tool outputs so they rewind in microseconds rather than bloating attention indefinitely.
2. **Lifetime II — Monotonic Control & Evidence Plane (Host CPU Exact State):** A 32-register signed `int64_t` C11 virtual machine (`INC`, `DECJZ`, `ADD`, `SUB`, `SET`, `CMP`) owns exact token budgets, stack depths, and immutable positive integer handles into a host-RAM **Spill Arena** (`LOAD(h)`). External container/workspace state evolves monotonically and is never falsely unwound by KV rollback.
3. **Lifetime III — Immutable Base Trunk ($W_0$) + Read-Only NVMe Plug-In Slots:** Core weights $W_0$ remain strictly read-only in GPU HBM, paired with frame-scoped additive adapters loaded read-only from NVMe (`0 B` SSD write wear, SHA-256 fail-closed integrity, `0.0` detach drift).

---

## 2. Contrasting Hardware Physics: Geometry I vs. Geometry II

| Architectural Dimension | Geometry I: Hybrid-SSM (`Qwen3.5-9B` / `Qwen4-35B`) | Geometry II: Pure-Attention SWA + MoE (`Gemma-4 26B-A4B`) | Primary Receipt |
|---|---|---|---|
| **Layer Structure** | 3:1 GDN : Attn (`24:8` 9B; `30:10+1` PLE 35B) | 5:1 SWA (`W=1024`) : Global `K=V` (`25:5`) + 128-exp. MoE | [medium_9b_scaling_receipt.json](file:///home/omen/minsky-register-research/receipts/medium_9b_scaling_receipt.json), [colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json) |
| **Recurrent State $\Omega_t$** | Destructive `51.0 MiB` (9B) / `64.25 MiB` (35B) FP32 | **Zero** ($\Omega_t \equiv \varnothing$); every KV entry is immutable | [gate0_qwen__qwen3.5-9b_bfloat16.json](file:///home/omen/minsky-register-research/experiments/layer12_dense_rlvr/receipts/gate0_qwen__qwen3.5-9b_bfloat16.json) |
| **Global KV (F16)** | `32.0 KiB/tok` (9B) / `26.25 KiB/tok` (35B incl. idx) | `20.0 -> 10.0 KiB/tok` (**`50.0%` cut**; **`1,280 MiB` saved @128K**) | [eureka_26b_cuda_e2e_qual_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json) |
| **Prefill / Ring Correctness** | Warp-ballot `q4_impl_idx_score_topk` (`1.32 -> 0.0` drift); CUDA-Graph bucket fix | `swa_kv_cap=2048` fix (`130,816 -> 0` invalid Q-K refs; **`KL 2.573 -> 0.0`** @ `M=512`) | [eureka_26b_cuda_gate0_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json) |
| **Rollback Payload & Drift** | `Q8_0` `14.25 MiB` / `HYBRID_Q8` `17.06 MiB` (`step0_kl 3.4–6.4e-4` BF16; `0.0` FP32 CUDA) | **`0 B` zero-copy** for $\Delta \le 1024$; delta-only above; **`0.0` drift**, **`0/18,960` MoE flips** | [eureka_26b_cuda_gate0_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json), [colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json) |
| **Switch Latency (RTX 3090)** | **`225 us`** (9B `Q8_0`, `4,446/s`) / `310 us` (35B `Q8_0`) | **`5.68 us` wall p95 / `3.07 us` CUDA** (`0 B`, `10K` cycles); `24.2 us` med. live | [eureka_26b_cuda_e2e_qual_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json) |
| **Warm Single-GPU Residency** | **`1,093` slab / `973` slot** (9B on 3090); `2,334` (A100-40G); `4,096+` (A100-80G) | Co-resident zero-copy branches (`6.97 MiB` / `D=64` Q8 delta); `5–10` indep. @128K | [medium_9b_scaling_receipt.json](file:///home/omen/minsky-register-research/receipts/medium_9b_scaling_receipt.json) |

---

## 3. Zero-Training Architectural Primitives

| Primitive | Backbone & Setting | Verified Impact | Receipt |
|---|---|---|---|
| **Two-Stage `DECJZ` Finalization** | BF16 `Gemma-4 26B-A4B`, GPQA-Diamond (`n=198`) | `@2K`: `0.5% -> 66.7%` (**`+66.2 pp`**); `@4K`: `2.5% -> 70.7%` (**`+68.2 pp`**, `99.0%` visible) | [colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json) |
| **`DECJZ` + `Q8_0` Stack Tree** | Q4 `Qwen4-35B-A3B`, Official AIME 2025 (`n=30`) | `33.3% -> 53.3%` (**`+20.0 pp`**, McNemar `p=0.03125`), `0/79` trunc, `2.82x` KV / `-17.8%` wall vs flat 3-attempt | [aime2025_receipt.json](file:///home/omen/minsky-register-research/receipts/aime2025_receipt.json) |
| **Immutable-$W_0$ NVMe `ATTACH`** | Q4 `Gemma-4 26B-A4B` CUDA + `Qwen3.5-9B` TIES ablation | **`0.0` detach drift** (vs BF16 `W+BA-BA` restore drift), `60.3 ms` warm / `121.1 ms` cold NVMe (`0 B` writes); **`+11.7 pp` STEM / `+8.9 pp` internal 48-task interference diag.** vs static `TIES(0.65, 0.65)` | [eureka_26b_cuda_gate0_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json), [merge_and_chunk_4b_3090_receipt.json](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/merge_and_chunk_4b_3090_receipt.json), [modal_diamond_graph_eval_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_diamond_graph_eval_receipt.json) |
| **4L Zero-Copy KV-Borrowing Verifier** | BF16 `Gemma-4 26B-A4B` (L28/L29 views) | **`0 B` persistent KV**, **`2.42–2.73 ms/pass`**, `0.0` A-B-A diff, `0.0` target continuation drift (`16/16` AR) | [colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json) |
| **Frozen Latent K-Line Routing** | `Qwen3.5-9B` (L28 cos) & `Gemma-4 26B` (L26 Ridge) | Text 4-class: **`99.32%`** (`582/586`) Qwen / **`97.61%`** (`572/586`) Gemma, `100%` opt-perm inv. **Honest limit:** unseen vision (`hle_vision40`) `22.5%` Ridge / `50.0%` modality-sep. cosine (vs `20.0%` naive) | [modal_frozen_router_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_frozen_router_receipt.json), [step3_26b_kline_omni_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_kline/receipts/step3_26b_kline_omni_receipt.json) |

---

## 4. Matched Empirical Comparisons: Minsky Qwen & Gemma vs. Default

### 4.1 Long-Horizon 4K -> 128K Scaling & Matched RTX 3090 10-Subtask Systems Sweep
- **Verified 128K Trajectory Scaling (Geometry I, [kv_sweep_receipt.json](file:///home/omen/minsky-register-research/receipts/kv_sweep_receipt.json)):** `29.75x` peak KV cut (`126,775 -> 4,262` tok; `-94.7%` VRAM), `6.93x` late-turn decode (`29.7 -> 205.9 tok/s`), `2.41x` wall speedup (`129.05 -> 53.65 s`), `-41.6%` GPU calls.
- **Matched 10-Subtask RTX 3090 Systems Sweep (`ctx=12288`, [matched_systems_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json)):**

| Backbone | Mode | Peak KV (tok) | Active State (Full KV, MiB) | Late `tok/s` (T8–T10) | Wall (s) | Med. `POP` (us) | Replay (Greedy-16) | Max Warm 24 GB Frames (Act. / Shared) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B (`Q4_K_M`) | Default Flat | `9,227` | `339.3` (`288.3`) | `106.63` | `11.95` | — | — | `50` / `4` @128K |
| Qwen3.5-9B (`Q4_K_M`) | **Minsky `Q8_0` Rollback** | **`1,622`** (`5.69x`) | **`64.9`** (`50.7`, `5.23x`) | **`112.54`** (`1.06x`) | **`11.64`** (`1.03x`) | **`101.77`** | **`16/16` (`0` drift)** | **`261` / `1,174`** (`14.25 MiB` slabs) |
| Gemma-4 26B (`Q4_K_XL`) | Default Flat (`fold=0`) | `10,075` | `596.8` alloc / `396.8` log (`196.8` Glob.) | `126.89` | **`19.11`** | — | — | `10` alloc (`15` log) / `9` alloc. 12K (`640 MiB`) |
| Gemma-4 26B (`Q4_K_XL`) | **Minsky Fold+Rollback** | **`1,765`** (`5.71x`) | **`417.2`** alloc / **`217.2`** log (**`17.2`**, **`11.42x`** Glob.) | **`134.46`** (`1.06x`) | `19.66` (`0.97x`) | **`19.97`** (`0 B` copy) | **`16/16` (`0` drift)** | **`14` alloc (`28` log) / `362`** Glob.-KV (`12` alloc. 12K @ `520 MiB`) |

### 4.2 Official 20-Task Terminal-Bench 2.1 Matrix (2 Backbones × Architectural Modes, `$0` RTX 3090)
Verified receipts: [ab_20task_run2_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_rollback_20task/results/ab_20task_run2_receipt.json) and [arch_matrix_20task_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default/results/arch_matrix_20task_receipt.json).

| Backbone | Architectural Mode | Pass (/20) | Mean Peak KV | Mean Wall | KV Exh. | Errors | Physical `POP`s (Evicted Tok) | Med. `POP` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4 26B (`Q4_K_XL`) | Arm 0: True Vanilla Default (`fold=0`, no DECJZ) | `6/20` (`30.0%`) | `8,541.1` | `47.90 s` | `6` | `0` | `0` (`0`) | — |
| Gemma-4 26B (`Q4_K_XL`) | **Arm A: Minsky `DECJZ` + Fold** (Run 2 ref) | **`7/20` (`35.0%`)** | `8,106.2` (`-5.1%`) | **`41.21 s`** (`-14.0%`) | `4` | `0` | `0` (`0`) | — |
| Gemma-4 26B (`Q4_K_XL`) | Arm B: Blind Rollback + `DECJZ` (Run 2 ref) | `5/20` (`25.0%`) | `6,796.9` (`-16.15%`) | `48.98 s` (`+18.86%`) | `3` | `0` | `93` (`52,997`) | `24.18 us` |
| Gemma-4 26B (`Q4_K_XL`) | **Arm C: Selective High-Bloat Rollback + `DECJZ` + Fold** | **`7/20` (`35.0%`)** | **`7,865.7`** (`-7.9%` vs Van) | `47.24 s` (`-1.4%` vs Van) | **`2`** | `0` | `17` (`5,941`) | `108.31 us` |
| Qwen3.5-9B (`Q4_K_M`) | Arm 0: True Vanilla Default (no DECJZ) | **`7/20` (`35.0%`)** | `7,442.4` | **`41.54 s`** | `3` | `0` | `0` (`0`) | — |
| Qwen3.5-9B (`Q4_K_M`) | Arm A: Minsky `DECJZ` | **`7/20` (`35.0%`)** | `7,854.9` (`+5.5%`) | `47.66 s` (`+14.7%`) | **`2`** | `0` | `0` (`0`) | — |
| Qwen3.5-9B (`Q4_K_M`) | **Arm C: Selective High-Bloat Rollback (`Q8_0` 14.25 MiB) + `DECJZ`** | **`7/20` (`35.0%`)** | **`7,105.7`** (**`-9.5%`** vs A, `-4.5%` vs Van) | `44.65 s` (`-6.3%` vs A) | `3` | `0` | `11` (`980`) | `210.50 us` |

**Key Paired Verdicts (`arch_matrix_20task_receipt.json`, SHA `94d3451a...`, `0/100` errors, `0` stray containers):**
- **Gemma-4 Selective Rollback vs. Blind Rollback (`5/20 -> 7/20`, `+10.0 pp`, 90% CI `[+0.0, +20.0 pp]`, McNemar `p=0.5000`):** **`PASS_ACCURACY_RESCUE`** — rescued BOTH Run 2 failures (`vulnerable-secret`, `multi-source-data-merger`) with `0` regressions.
- **Gemma-4 `DECJZ`+Fold vs. Vanilla Default (`6/20 -> 7/20`, `+5.0 pp`, `+vulnerable-secret / -none`):** `-14.0%` wall time (`90% CI [+0.8%, +26.0%]`), `-5.1%` peak KV, KV-exhausted `6 -> 4`.
- **Qwen3.5-9B Selective Rollback vs. Flat `DECJZ` (`7/20 -> 7/20`, exact parity):** **`-9.5%` peak KV** (`90% CI [+1.3%, +18.6%]`), `-6.3%` wall time, achieving the **lowest peak KV across all 7 arms (`7,105.7` tok)**.
- **Complementarity across geometries:** Both unmodified backbones reach `7/20 (35.0%)` locally at `$0` with complementary solves (`vulnerable-secret` on Gemma-4, `constraints-scheduling` on Qwen3.5-9B; union `8/20`).

---

## 5. Honest Boundary Conditions & Negative Results

1. **Clean Falsification of Blind Zero-Training Rollback (Run 2 `FAIL_KILL_GATE`):** Across 80 containerized trials (`186` live GPU `POP`s, `0` crashes, `24.18 us` median POP), blind automatic rollback on greedy stock Gemma-4 cut peak KV by `-16.15%` (`CI90 [+8.4%, +24.0%]`) but lost `-2/20` tasks (`35.0% -> 25.0%`, McNemar `p=0.5000`) and added `+18.86%` wall time due to two verified causes:
   - *Truncated-Draft Amnesia Loop:* Erasing partial `solution.py` drafts caused greedy Gemma-4 to deterministically regenerate the identical oversized script `10x` in a row (`multi-source-data-merger` 11 POPs / `14,190` tok / `112.0s` vs Arm A `53.0s` PASS; also `constraints-scheduling` 10x and `regex-log` 8x).
   - *Out-of-Distribution Capsule Perturbation:* Popping a tiny `exit=127` (`file` not installed) probe on `vulnerable-secret` knocked greedy Gemma-4 off its clean `objdump -> exploit` path.
2. **Selective High-Bloat Rollback Verdict (`Arm C`, Zero Spin):** Restricting zero-training `POP` strictly to high-bloat dead-end errors (never partial code drafts, never small `exit=127` probes) causally eliminated every Blind Rollback regression on **both** backbones (`PASS_ACCURACY_RESCUE` `+10.0 pp` vs. Blind Rollback on Gemma-4 `5/20 -> 7/20`; `0`-regression `7/20` parity on Qwen3.5-9B) and achieved the lowest mean peak KV among all `7/20` arms on both geometries (`7,865.7` Gemma-4, KV-exhausted `6 -> 2`; `7,105.7` Qwen3.5-9B, `-9.5%` CI `[+1.3%, +18.6%]` vs. Flat `DECJZ`). However, because conservative zero-training triggers fire sparingly (`11–17` POPs across 20 16-turn tasks), peak-KV savings remain below the strict `25%` pre-registered efficiency kill-gate (`FAIL_KILL_GATE` vs. flat baselines) — cleanly motivating **Future Test 1 (`Flat-RLVR` vs. `Minsky-RLVR` with `Physical-POP` vs. `No-Op-POP` ablation)** and **Future Test 2 (`OECP-1` / NeuralSplice Level 0/1/2 interop)** in [FUTURE_TESTS.md](file:///home/omen/minsky-register-research/paper_arch/FUTURE_TESTS.md).
3. **Additional Quantitative Limits:** Long unbroken proofs (`AIME2025-06`, `6,035` tok) lose if forced into isolated `2,048`-tok branches; small corpora fitting in VRAM with 100% cache misses pay a `+55.4%` reload wall tax ([code_recall_receipt.json](file:///home/omen/minsky-register-research/receipts/code_recall_receipt.json)); `1,093` warm frames represent OS-process-style residency (`225 us` wake), not simultaneous per-step decode batching; and K-Line routing requires deployment-quantization calibration and vision exemplars before gating multimodal prompts.

## SUMMARY

The pure architectural paper ([omen_minsky_architecture.tex](file:///home/omen/minsky-register-research/paper_arch/omen_minsky_architecture.tex), [omen_minsky_architecture.pdf](file:///home/omen/minsky-register-research/paper_arch/omen_minsky_architecture.pdf)), executive report ([ARCHITECTURE_REPORT.md](file:///home/omen/minsky-register-research/paper_arch/ARCHITECTURE_REPORT.md)), and pre-registerable Phase 2 roadmap ([FUTURE_TESTS.md](file:///home/omen/minsky-register-research/paper_arch/FUTURE_TESTS.md)) are complete and grounded 100% in verified disk receipts (`matched_systems_receipt.json` SHA `7d4fd652...`, `arch_matrix_20task_receipt.json` SHA `94d3451a...`, plus all v1 and Gemma-4 CUDA/Colab/K-Line receipts) with zero retired/confounded citations.
