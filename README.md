# OMEN Minsky Register Runtime

**Gradient-free serving, `Paged-SWA-CoW` KV rollback, and 4-layer KV-borrowing MTP on unmodified `Gemma-4 26B-A4B` and `Qwen3.5 / Qwen4` — built & red-teamed with Gemini 4 Neon (`0` retraining, `$0` cloud spend).**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

We used Gemini 4 Neon to inspect unmodified **Gemma-4 26B-A4B** and **Qwen3.5-9B / Qwen4-35B** down to their KV rings, Gated DeltaNet recurrent states, and MoE routers—and wired live microsecond cache rollback (`PUSH`/`POP`/`COMMIT`), `Paged-SWA-CoW` `FrameRoot` page tables, official 4-layer KV-borrowing MTP speculation, and exact CPU token-budget control (`DECJZ`) into our native CUDA *Eureka* engine ([`eureka-engine/tree/feat/gemma4-26b-minsky`](https://github.com/phenomenon0/eureka-engine/tree/feat/gemma4-26b-minsky)).

On a single **RTX 3090 (24 GB)** with unmodified **`Gemma-4 26B-A4B (UD-Q4_K_XL)`** (normal `llama.cpp`/Ollama speed: `90–145 tok/s`):
- **4-Layer KV-Borrowing Official MTP (`google/gemma-4-26B-A4B-it-assistant`, `0 B` extra KV):** **`254.1 tok/s` overall (`1.80×`)** — **`311.7 tok/s` JSON (`2.21×`)**, **`302.1–326.9 tok/s` Math (`2.14×–2.31×`)**, **`241.6–243.9 tok/s` Code (`1.71×–1.73×`)**, **`512/512` bit-exact `--exact` parity**, **`1.53 us/op`** on-stream rollback, **`0` `compute-sanitizer` errors** ([`gemma4_mtp_receipt.json`](receipts/cross_geometry/gemma4_v2_upgrades/gemma4_mtp_receipt.json), [`GEMMA4_MTP_SUMMARY.md`](receipts/cross_geometry/gemma4_v2_upgrades/GEMMA4_MTP_SUMMARY.md)).
- **`Paged-SWA-CoW` (`FrameRoot`, `16`-tok pages) + `50%` Scalar-Folded Global `K=V` (`5/5` constant-scalar `k_norm`):** Jumps live `cuMemAlloc` warm branches on one 3090 from `8–11` → **`420` lossless F16 (`3.07 us` GPU switch) / `781` cold `Q8_0`** (`0` OOM, `0.000e+00` drift across depth-4 nested `PUSH`/`POP` & unaligned sibling CoW forks, `0/18,960` MoE flips, `0` sanitizer errors). At **`128K`**, cuts peak KV `pos` **`23.68×`** (`131,072 → 5,536`), KV VRAM **`12.10×`** (`2,961 → 245 MiB`), holds late decode at **`114.6 tok/s`** (`1.84×` vs flat `f0` / `3.05×` vs flat `f1`), and finishes **`1.40×` faster wall time** ([`paged_swa_128k_receipt.json`](receipts/cross_geometry/gemma4_v2_upgrades/paged_swa_128k_receipt.json), [`PAGED_SWA_SUMMARY.md`](receipts/cross_geometry/gemma4_v2_upgrades/PAGED_SWA_SUMMARY.md)).
- **Zero-Training `DECJZ` Control & Honest Agentic Boundary:** `DECJZ` lifts BF16 Gemma-4 GPQA@4K **`2.5% → 70.7%`** (`6/20 → 7/20`, `-14.0%` wall on Dockerized Terminal-Bench 2.1) and Qwen4-35B AIME 2025 **`33.3% → 53.3%`**. On 20 Dockerized Terminal-Bench containers (`0/100` errors), blindly rolling back failed edits hurts stock greedy agents (`7/20 → 5/20` amnesia loops), while selectively popping high-bloat turns recovers `7/20` with `3×` fewer KV exhaustions.

*Femi Adeniran · OmenWorks · Eureka Native Inference Engine*

**[CUDA Engine Branch (`feat/gemma4-26b-minsky`)](https://github.com/phenomenon0/eureka-engine/tree/feat/gemma4-26b-minsky)** · **[20p Architectural Paper (PDF)](paper_arch/omen_minsky_architecture.pdf)** · **[9p ELI15 Dual-Socratic Digest (PDF)](paper_arch/omen_minsky_digest_eli15.pdf)** · **[Gemma-4 MTP Summary](receipts/cross_geometry/gemma4_v2_upgrades/GEMMA4_MTP_SUMMARY.md)** · **[Paged-SWA-CoW 128K Summary](receipts/cross_geometry/gemma4_v2_upgrades/PAGED_SWA_SUMMARY.md)** · **[5-Sec Zero-GPU Tests](#quickstart-zero-gpu-required--verifies-in-5-seconds)**

<p align="center">
  <img src="assets/gemma4_vs_qwen35_physics.png" alt="Geometry I Blended-Smoothie Memory (Qwen3.5/Qwen4) vs Geometry II Index-Card Sticky Notes (Gemma-4 26B-A4B)" width="94%">
</p>

<details>
<summary><b>System Architecture Diagram: Three-Lifetime State Separation (Click to expand)</b></summary>
<p align="center">
  <img src="assets/three_lifetime_architecture.png" alt="OMEN Minsky Three-Lifetime State Separation Architecture" width="92%">
</p>
</details>

---

## Start Reading (Pick Your Depth)

| Document | Format | Best For |
|---|---|---|
| **[Cross-Geometry Architectural Paper (20 pp)](paper_arch/omen_minsky_architecture.pdf)** ([TeX](paper_arch/omen_minsky_architecture.tex)) | Formal Systems Paper | Full ISA, 3 formal propositions, Gemma-4 vs. Qwen3.5 CUDA physics, 7-arm Terminal-Bench 2.1 matrix, 6-objection Dual-Socratic stress test, `OECP-1` contrast |
| **[ELI15 + Dual-Socratic Illustrated Digest (9 pp)](paper_arch/omen_minsky_digest_eli15.pdf)** ([Markdown](paper_arch/ARCHITECTURE_DIGEST_ELI15.md) · [TeX](paper_arch/omen_minsky_digest_eli15.tex)) | Ground-Up Primer | First-principles mental models (Whiteboard vs. Call Stack, Smoothie vs. Sticky-Note memory), 8-question Architect vs. Skeptic dialogue, 5-step Mastery Ladder |
| **[Executive Systems Report](paper_arch/ARCHITECTURE_REPORT.md)** & **[Phase 2 Future Tests](paper_arch/FUTURE_TESTS.md)** | Concise Engineering Docs | Quick cross-backbone tables + pre-registerable Phase 2 specs (`Flat-RLVR` vs. `Minsky-RLVR` causal ablation & `OECP-1`/NeuralSplice interop) |
| **[v1 Hybrid-SSM Paper (18 pp)](paper/minsky_register_runtime.pdf)** ([Blog](blog/minsky_register_blog.md)) | Original v1 Release | Qwen3.5/Qwen4 128K sweep, official AIME 2025, Codebase Recall, and 5-GPU `cuMemAlloc` cloud matrix (`T4`, `L4`, `RTX 3090`, `A100-40G/80G`) |

---

## What Autonomous Inspection Revealed on Gemma-4 26B-A4B vs. Qwen3.5-9B (Zero Training)

Standard serving engines collapse discrete control flow, transient working memory, monotonic world/disk state, and parametric weights onto one append-only token tape with no `free()`. Wiring the **same six-instruction register-machine ISA** (`PUSH`, `POP`, `COMMIT`, `DECJZ`, `LOAD`, `ATTACH`) into our native CUDA *Eureka* engine across two maximally opposite open-weight geometries exposed sharply different hardware laws:

### 1. Gemma-4 26B-A4B (Geometry II: 25 SWA + 5 Global `K=V` + 128-Expert MoE) — Zero Retraining

| Gradient-Free Discovery / Primitive | Verified Result on Unmodified `Gemma-4 26B-A4B` | Raw Receipt |
|---|---|---|
| **Global-Layer `k_norm` Invariant → `50%` Scalar-Folded `K=V`** | All `5/5` global `k_norm` weights (`23/23` across 12B/26B/31B) are strictly constant scalars (`std = 0.0`). Folding `c_l` into queries and deleting the global `K` buffer saves **`50.0%` global KV (`1,280 MiB` @128K)**; verified across `2,400` positions × `6` domains (`0` reads of `0x7e00` NaN-poisoned `K`, FP64 err `≤ 3.91e-14`, Verdict Gates v2 `PASS`). | [`eureka_26b_cuda_e2e_qual_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_e2e_qual_receipt.json) |
| **`swa_kv_cap=2048` Zero-Copy SWA Ring Fix** | Caught live `M=512` batched-prefill ring overwrite corrupting `130,816` in-window Q–K references (**`KL = 2.573 → 0.0`**). Doubling the ring to `C=2048` (`400 MiB` alloc / `200 MiB` logical `W=1024`) eliminates overwrite errors and opens a free **`1,024`-token `0 B` physical rollback zone** (`507.2 us` full `200 MiB` restore beyond `1,024`). | [`eureka_26b_cuda_gate0_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_gate0_receipt.json), [`session_stress_12288_receipt.json`](receipts/cross_geometry/gemma4_minsky/session_stress_12288_receipt.json) |
| **Bit-Exact `5.68 us` MoE Rollback (`0/18,960` Router Flips)** | Over `10,000` resident cycles (`0 B` copied): **`5.68 us` p95 wall / `3.07 us` CUDA-event** (`19.97 us` live median `POP`), **`0.0` drift**, **`0/18,960` MoE router flips** (`0/15,360` TF + `0/3,600` AR). *(Conversely, lossy `Q8_0` SWA quantization triggers MoE routing cliffs: `KL = 1.26e-2`, `1/16` AR replay.)* | [`eureka_26b_cuda_e2e_qual_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_e2e_qual_receipt.json), [`colab_g4_26b_fullweight_step4a_receipt.json`](receipts/cross_geometry/gemma4_26b_colab/colab_g4_26b_fullweight_step4a_receipt.json) |
| **Two-Stage `DECJZ` Reserved Finalization** | Exact CPU token stopwatch prevents `<channel|>` thinking truncation with zero retraining: BF16 **GPQA-Diamond (`n=198`)** jumps `@2K`: `0.5% → 66.7%` (**`+66.2 pp`**); `@4K`: `2.5% → 70.7%` (**`+68.2 pp`**, `99.0%` visible finals). | [`colab_g4_26b_fullweight_step4a_receipt.json`](receipts/cross_geometry/gemma4_26b_colab/colab_g4_26b_fullweight_step4a_receipt.json) |
| **4-Layer Zero-Copy KV-Borrowing Verifier** | Read-only 4-layer verifier head borrows live `L28` (SWA) & `L29` (Global) KV tensor views: **`0 B` persistent KV**, **`2.42–2.73 ms/pass`**, `0.0` `A→B→A` diff, `0.0` target continuation drift (`16/16` AR). | [`colab_g4_26b_fullweight_step4a_receipt.json`](receipts/cross_geometry/gemma4_26b_colab/colab_g4_26b_fullweight_step4a_receipt.json) |
| **Immutable-$W_0$ Frame-Scoped NVMe Adapters & L26 K-Line** | Streams `148.68 MB` `r=64` LoRA + `7,680 B` router bias read-only from NVMe (`60.3 ms` warm / `121.1 ms` cold, **`0 B` SSD writes**, SHA-256 fail-closed, **`0.0` detach drift** vs. BF16 `W+BA-BA` rounding drift). Frozen L26 Ridge routing hits **`97.61%`** (`572/586`, `100%` opt-perm inv.) on text; candid unseen-vision limit (`22.5%` Ridge / `50.0%` modality-separated cosine on `hle_vision40`). | [`eureka_26b_cuda_gate0_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_gate0_receipt.json), [`step3_26b_kline_omni_receipt.json`](receipts/cross_geometry/gemma4_26b_kline/step3_26b_kline_omni_receipt.json) |

---

### 2. Matched RTX 3090 Systems-Physics Sweep (`10` Scoped Subtasks, `ctx=12288`)

Raw receipt: [`matched_systems_receipt.json`](receipts/cross_geometry/systems_bench/matched_systems_receipt.json) · [`SUMMARY.md`](receipts/cross_geometry/systems_bench/SUMMARY.md) (`0` `compute-sanitizer` memcheck errors on both CUDA session binaries).

| Backbone | Mode | Peak KV `pos` | Active State (Full/Global KV) | Late `tok/s` (T8–T10) | Wall (s) | Med. `POP` | Replay (Greedy-16) | 24 GB RTX 3090 Warm Residency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-9B** (`Q4_K_M`) | Default Flat | `9,227` | `339.3 MiB` (`288.3`) | `106.63` | `11.95` | — | — | `4` flat 128K / `39` flat 12K |
| **Qwen3.5-9B** (`Q4_K_M`) | **Minsky `Q8_0` (`14.25 MiB`) + `POP`** | **`1,622`** (`5.69×`) | **`64.9 MiB`** (`50.7`, `5.23×`) | **`112.54`** (`1.06×`) | **`11.64`** (`1.03×`) | **`101.77 us`** | **`16/16`** (`Q8_0` & `FP32`) | **`1,174` shared-KV warm frames** (`261` active peak) |
| **Gemma-4 26B** (`Q4_K_XL`) | Default Flat (`fold=0`) | `10,075` | `596.8` alloc / `396.8` log (`196.8` Glob.) | `126.89` | **`19.11`** | — | — | `9` alloc / `14` log 12K |
| **Gemma-4 26B** (`Q4_K_XL`) | **Minsky `fold=1` + `POP`** | **`1,765`** (`5.71×`) | **`417.2`** alloc / **`217.2`** log (**`17.2`**, **`11.42×`** Glob.) | **`134.46`** (`1.06×`) | `19.66` (`0.97×`) | **`19.97 us`** (`0 B` copy) | **`16/16`** (`0.0` drift) | `12` alloc / `19` log 12K · **`362`** Glob.-KV frames |

---

### 3. Official 20-Task Dockerized `Terminal-Bench 2.1` Matrix (7 Arms, Zero Training, `0/100` Errors)

Raw receipts: [`arch_matrix_20task_receipt.json`](receipts/cross_geometry/tb20_vs_default/arch_matrix_20task_receipt.json) · [`REPORT.md`](receipts/cross_geometry/tb20_vs_default/REPORT.md) · [`ab_20task_run2_receipt.json`](receipts/cross_geometry/gemma4_rollback_20task/ab_20task_run2_receipt.json).

| Backbone | Architectural Mode | Pass | Mean Peak KV | Mean Wall (s) | KV-Exh | Errs | Physical `POP`s (Evicted KV, Med.) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Gemma-4 26B** (`Q4_K_XL`) | Arm 0: True Vanilla Default (`fold=0`, no `DECJZ`) | `6/20` (`30.0%`) | `8,541.1` | `47.90` | `6` | `0` | `0` |
| **Gemma-4 26B** (`Q4_K_XL`) | **Arm A: Minsky `DECJZ` + Fold** *(Run 2)* | **`7/20` (`35.0%`)** | `8,106.2` | **`41.21`** (`-14.0%`) | `4` | `0` | `0` |
| **Gemma-4 26B** (`Q4_K_XL`) | Arm B: Blind Auto-Rollback *(Run 2 neg. control)* | `5/20` (`25.0%`) | `6,796.9` | `48.98` | `3` | `0` | `93` (`52,997` tok, `24.2 us`) |
| **Gemma-4 26B** (`Q4_K_XL`) | **Arm C: Selective High-Bloat Rollback + `DECJZ` + Fold** | **`7/20` (`35.0%`)** | **`7,865.7`** (`-7.9%`) | `47.24` | **`2`** (`3×` fewer) | `0` | `17` (`5,941` tok, `108.3 us`) |
| **Qwen3.5-9B** (`Q4_K_M`) | Arm 0: True Vanilla Default | **`7/20` (`35.0%`)** | `7,442.4` | **`41.54`** | `3` | `0` | `0` |
| **Qwen3.5-9B** (`Q4_K_M`) | **Arm A: Minsky `DECJZ`** | **`7/20` (`35.0%`)** | `7,854.9` | `47.66` | **`2`** | `0` | `0` |
| **Qwen3.5-9B** (`Q4_K_M`) | **Arm C: Selective High-Bloat Rollback (`Q8_0`) + `DECJZ`** | **`7/20` (`35.0%`)** | **`7,105.7`** *(lowest of all 7)* | `44.65` | `3` | `0` | `11` (`980` tok, `210.5 us`) |

**Key Engineering Law Proven Empirically (Zero Spin):**
- **Blind error-undo hurts stock greedy agents (`FAIL_KILL_GATE`, `7/20 → 5/20`):** Erasing partial failed code drafts induces *truncated-draft amnesia* loops (`10×` identical retries on `multi-source-data-merger`), while popping benign `exit=127` probes perturbs greedy trajectories (`vulnerable-secret`).
- **Selective high-bloat garbage collection rescues BOTH losses (`PASS_ACCURACY_RESCUE`, `5/20 → 7/20`, `0` regressions):** Cutting Gemma-4 KV-exhaustions `6 → 2` and delivering the lowest Mean Peak KV among all `7/20` arms on both geometries (`7,865.7` Gemma-4; `7,105.7` Qwen3.5, `-9.5%` vs. Flat `DECJZ`, `90% CI [+1.3%, +18.6%]`), while honestly staying below the aggressive `25%` zero-training efficiency kill-gate — establishing directly why explicit harness frames unlock `5.7×–11.4×` today and [Future Test 1](paper_arch/FUTURE_TESTS.md) tests learned `Minsky-RLVR` next.

---

### 4. v1 Hybrid-SSM Scaling Receipts (`Qwen3.5` / `Qwen4` Across 5 GPUs)

Frozen pre-registration SHA-256: `1e62ad0c890acb9ffc5dc7ef1d17cfc7b92b18cbe6ef24bf57f19a96eb9532aa` ([`receipts/PREREG.md`](receipts/PREREG.md)).

| Benchmark / Gate | Hardware & Model | Baseline (Flat) | Minsky Register Runtime | Key Delta | Raw Receipt |
|---|---|---:|---:|---|---|
| **128K Long-Horizon Sweep** *(5-round AB/BA)* | RTX 3090 · `Qwen4-35B-A3B` | `126,775` KV (`3,249.9 MiB`), `29.7 tok/s` late | **`4,262` KV (`173.5 MiB`), `205.9 tok/s` late** | **`29.75×` KV cut** (`-94.7%` VRAM), **`2.41×`** wall, **`6.93×`** late `tok/s` | [`receipts/kv_sweep_receipt.json`](receipts/kv_sweep_receipt.json) |
| **Official AIME 2025** *(30 problems, 194 traj.)* | RTX 3090 · `Qwen4-35B-A3B` | A1: `10/30` (`18/30` trunc)<br>A2: `15/30` (`53/85` trunc, `6,357` KV, `883.6 s`) | **B: `16/30` (`0/79` trunc, `2,256` KV, `726.2 s`)** | **`+20.0 pp` vs A1** (McNemar `p=0.03125`), **`2.82×` KV**, **`-17.8%` wall** | [`receipts/aime2025_receipt.json`](receipts/aime2025_receipt.json) |
| **Multi-File Codebase Recall** *(12 cross-file Qs)* | RTX 3090 · `Qwen4-35B-A3B` | `12/12`, `17,364` KV, `111` calls, `6.97 s` | **`12/12`, `7,336` peak / `369` resting KV, `75` calls** | **`47.06×` resting KV cut**, `-32.4%` calls *(honest `+55.4%` wall across 12 reloads)* | [`receipts/code_recall_receipt.json`](receipts/code_recall_receipt.json) |
| **Live `cuMemAlloc` Concurrency (`Q8_0`)** | T4 / L4 / RTX 3090 / A100-40G / A100-80G | Flat-128K: `2`–`22` sessions | **`789` (T4) · `1,093` (3090 9B) · `2,334` (A100-40G) · `4,096+` (A100-80G)** | **`147×–394×`** VRAM-resident warm branches (`0.20–0.73 ms` wake) | [`receipts/cloud_matrix/`](receipts/cloud_matrix/), [`receipts/medium_9b_scaling_receipt.json`](receipts/medium_9b_scaling_receipt.json) |

---

## Quickstart (Zero GPU Required — Verifies in 5 Seconds)

All standalone C11 register-VM primitives, jump-forward planners, sanitizer checks, and HuggingFace dataset verifiers run on any Linux machine with GCC or Clang and Python 3:

```bash
# 1. Build & run all 4,403 standalone C11 register-VM & jump-forward unit checks
make test

# 2. Run Clang AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (0 leaks)
make sanitize

# 3. Verify HuggingFace JSONL dataset schemas, benchmark scores & SHA-256 sums
make verify-dataset
```

---

## Repository Structure

| Path | Description |
|---|---|
| [`paper_arch/`](paper_arch/) | **Cross-Geometry Architectural Suite:** 20-page formal paper (`omen_minsky_architecture.{tex,pdf}`), 9-page ELI15 + Dual-Socratic Primer (`omen_minsky_digest_eli15.{tex,pdf}` + `ARCHITECTURE_DIGEST_ELI15.md`), `ARCHITECTURE_REPORT.md`, and `FUTURE_TESTS.md`. |
| [`include/`](include/) & [`tests/`](tests/) | Zero-dependency C11 headers (`llb_minsky_reg.h`, `llb_minsky_jump.h`, `llb_minsky_sys1.h`) + `4,403` unit/sanitizer checks (`test_minsky_reg.c`, `test_minsky_jump.c`, `test_minsky_http.py`). |
| [`receipts/`](receipts/) | Complete frozen raw JSON/log receipts: v1 multi-GPU & AIME/Code-Recall receipts (`receipts/`) + new Gemma-4 26B & Qwen3.5-9B cross-geometry receipts (`receipts/cross_geometry/`). |
| [`hf_dataset/`](hf_dataset/) & [`scripts/`](scripts/) | Deterministic HuggingFace dataset package (`OmenWorks/minsky-register-trajectories`, `SHA256SUMS.txt`, `export_hf_dataset.py`, `verify_hf_dataset.py`). |
| [`benchmarks/`](benchmarks/) | Evaluation harnesses for AIME 2025, Codebase Recall, and silicon memory probing. |
| [`paper/`](paper/) & [`blog/`](blog/) | Preserved v1 formal paper (`minsky_register_runtime.{tex,pdf}`) and standalone interactive HTML technical blog. |
| [`assets/`](assets/) | Publication-resolution PNG diagrams rendered directly from the TikZ source figures. |

---

## Citation

```bibtex
@misc{adeniran2026minskyarch,
  title  = {The Omen--Minsky Register Architecture: Three-Lifetime State Separation, Formal Control-Plane ISA, and Cross-Geometry Runtime Physics for LLM Agents},
  author = {Adeniran, Femi},
  year   = {2026},
  note   = {OmenWorks / Eureka Engine. Standalone C11 runtime, cross-geometry Gemma-4 \& Qwen3.5 CUDA verification receipts, and ELI15 Dual-Socratic digest.},
  url    = {https://github.com/phenomenon0/minsky-register-research}
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
