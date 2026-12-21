<div align="center">

# OMEN Minsky Register Runtime

**Gradient-free CUDA serving, `Paged-SWA-CoW` KV rollback, and 4-layer KV-borrowing MTP<br>on unmodified `Gemma-4 26B-A4B` & `Qwen3.5 / Qwen4`.**

*Zero retraining · `$0` cloud spend · Single RTX 3090 · Built with Gemini 4 Neon*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
&nbsp;·&nbsp;
**[CUDA Engine Branch](https://github.com/phenomenon0/eureka-engine/tree/feat/gemma4-26b-minsky)**
&nbsp;·&nbsp;
**[20p Paper (PDF)](paper_arch/omen_minsky_architecture.pdf)**
&nbsp;·&nbsp;
**[9p ELI15 Digest (PDF)](paper_arch/omen_minsky_digest_eli15.pdf)**
&nbsp;·&nbsp;
**[Quickstart](#quickstart)**

</div>

<p align="center">
  <img src="assets/gemma4_vs_qwen35_physics.png" alt="Geometry I Blended-Smoothie Memory (Qwen3.5/Qwen4) vs Geometry II Index-Card Sticky Notes (Gemma-4 26B-A4B)" width="92%">
</p>

---

## Highest-Level Facts (`Gemma-4 26B-A4B`, Single RTX 3090)

*Baseline on one RTX 3090 (`llama.cpp` / Ollama): `90–145 tok/s`, `8–11` flat 12K sessions.*

### 1. `254–327 tok/s` Speculation with `0 B` Extra KV
> Google's official 4-layer `-assistant` drafter wired directly into Gemma-4's live `L28`/`L29` KV cache with CUDA-Graph batched verify.

- **Speed (`q8_all`, `425 MiB`):** **`254.1 tok/s`** avg (`1.80×`) — **`311.7`** JSON, **`326.9`** Math, **`243.9`** Code.
- **Correctness:** **`512/512`** bit-exact (`--exact`), **`1.53 µs`** rollback, **`0`** `compute-sanitizer` errors.
- **Details:** [MTP Summary](receipts/cross_geometry/gemma4_v2_upgrades/GEMMA4_MTP_SUMMARY.md) · [Raw JSON](receipts/cross_geometry/gemma4_v2_upgrades/gemma4_mtp_receipt.json)

### 2. `420–781` Warm Branches & `12.1×` Less KV at `128K`
> `16`-token `Paged-SWA-CoW` page tables, `50%` scalar-folded global `K=V` (`5/5` constant `k_norm`), and a fix for a live `M=512` SWA ring overwrite (`KL 2.57 → 0.0`).

- **Concurrency (`cuMemAlloc`):** **`420` lossless F16** (`3.07 µs` GPU switch) / **`781` cold `Q8_0`** warm branches on one 3090.
- **`128K` Scaling:** **`245 MiB`** KV (`12.1×` less), **`114.6 tok/s`** late decode (`1.84×–3.05×`), **`1.40×`** faster wall.
- **Bit-Exactness:** `0.0` drift across nested `PUSH`/`POP` & sibling forks, **`0/18,960`** MoE router flips, **`0`** sanitizer errors.
- **Details:** [Paged-SWA Summary](receipts/cross_geometry/gemma4_v2_upgrades/PAGED_SWA_SUMMARY.md) · [Raw JSON](receipts/cross_geometry/gemma4_v2_upgrades/paged_swa_128k_receipt.json)

### 3. Exact Control (`DECJZ`) & Honest Agentic Limits
> Six control-plane instructions (`PUSH`, `POP`, `COMMIT`, `DECJZ`, `LOAD`, `ATTACH`) separate scratchpad KV, disk state, and budgets with zero weight training.

- **Stopping Cutoffs:** Lifts BF16 Gemma-4 GPQA@4K **`2.5% → 70.7%`**, Qwen4 AIME **`33.3% → 53.3%`**, and Terminal-Bench 2.1 **`6/20 → 7/20`** (`-14%` wall).
- **Honest Limit (`TB-2.1`, `n=20`, `0/100` errs):** Blindly rolling back failed edits **hurts** stock greedy agents (`5/20` *amnesia loops*).
- **Selective Rescue:** Popping only high-bloat turns recovers **`7/20`** with **`3×` fewer KV crashes** (`6 → 2`), motivating Phase 2 [`Minsky-RLVR`](paper_arch/FUTURE_TESTS.md).

---

## Quickstart

Zero GPU required — verifies `4,403` C11 checks, Clang ASan/UBSan/LSan, and SHA-256 dataset receipts in 5 seconds:

```bash
make test            # 4,403 C11 register-VM & jump-forward checks (-Wall -Wextra -Werror)
make sanitize        # Clang ASan + UBSan + LSan (0 leaks)
make verify-dataset  # HuggingFace JSONL schemas, scores & SHA-256 checksums
```

---

## Start Reading

- **20-Page Paper:** [`omen_minsky_architecture.pdf`](paper_arch/omen_minsky_architecture.pdf) ([TeX](paper_arch/omen_minsky_architecture.tex)) — ISA, formal proofs, Gemma-4 vs. Qwen3.5 physics, 7-arm TB-2.1, Dual-Socratic audit.
- **9-Page ELI15 Primer:** [`omen_minsky_digest_eli15.pdf`](paper_arch/omen_minsky_digest_eli15.pdf) ([Markdown](paper_arch/ARCHITECTURE_DIGEST_ELI15.md)) — ground-up mental models and Architect vs. Skeptic Q&A.
- **Native CUDA Branch:** [`phenomenon0/eureka-engine` (`feat/gemma4-26b-minsky`)](https://github.com/phenomenon0/eureka-engine/tree/feat/gemma4-26b-minsky) — `llb_gemma4_paged.h`, `llb_gemma4_mtp.{cuh,h}`, `llb_gemma4.{cuh,h}`.
- **Further Docs:** [Executive Report](paper_arch/ARCHITECTURE_REPORT.md) · [Phase 2 Future Tests](paper_arch/FUTURE_TESTS.md) · [v1 Hybrid-SSM Paper (18 pp)](paper/minsky_register_runtime.pdf)

<details>
<summary><b>Architecture Diagram — Three-Lifetime State Separation</b></summary>
<p align="center">
  <img src="assets/three_lifetime_architecture.png" alt="OMEN Minsky Three-Lifetime State Separation Architecture" width="92%">
</p>
</details>

---

## Benchmarks & Raw Receipts

Click any section below to inspect the full tables and frozen verification logs.

<details>
<summary><b>1 · Gemma-4 26B MTP Speculation — 254.1 avg / 311.7 JSON / 326.9 Math tok/s</b></summary>

Receipt: [`gemma4_mtp_receipt.json`](receipts/cross_geometry/gemma4_v2_upgrades/gemma4_mtp_receipt.json) · [`GEMMA4_MTP_SUMMARY.md`](receipts/cross_geometry/gemma4_v2_upgrades/GEMMA4_MTP_SUMMARY.md) · [`compute_sanitizer_mtp.log`](receipts/cross_geometry/gemma4_v2_upgrades/compute_sanitizer_mtp.log)

| Domain (`K=4` / Peak `K`) | Plain `M=1` | MTP Throughput | Speedup | Acceptance & Parity |
|---|---:|---:|---:|---|
| **Overall (`K=4`)** | `141.1 tok/s` | **`254.1 tok/s`** | **`1.80×`** | `72.0%` acc · `3.88` tok/rnd · `1.53 µs` rollback |
| **JSON (`K=4`)** | `141.1 tok/s` | **`311.7 tok/s`** | **`2.21×`** | `94.4%` acc · `4.78` tok/rnd |
| **Math (`K=4` / `K=6`)** | `141.1 tok/s` | **`302.1` / `326.9 tok/s`** | **`2.14×` / `2.31×`** | `6.29` tok/rnd @ `K=6` |
| **Code (`K=4` / `K=5`)** | `141.1 tok/s` | **`241.6` / `243.9 tok/s`** | **`1.71×` / `1.73×`** | `512/512` bit-exact (`--exact`) across all 4 domains |
| **Prose (`K=4` / `K=3`)** | `141.1 tok/s` | **`197.5` / `204.8 tok/s`** | **`1.39×` / `1.45×`** | `0` `compute-sanitizer` memcheck errors |

</details>

<details>
<summary><b>2 · Gemma-4 26B Paged-SWA-CoW — 420 F16 / 781 Q8 Warm Branches & 128K Sweep</b></summary>

Receipt: [`paged_swa_128k_receipt.json`](receipts/cross_geometry/gemma4_v2_upgrades/paged_swa_128k_receipt.json) · [`PAGED_SWA_SUMMARY.md`](receipts/cross_geometry/gemma4_v2_upgrades/PAGED_SWA_SUMMARY.md) · [`compute_sanitizer_paged.log`](receipts/cross_geometry/gemma4_v2_upgrades/compute_sanitizer_paged.log)

| Metric | Flat Baseline (`f0` / `f1`) | `Paged-SWA-CoW` Minsky | Delta |
|---|---:|---:|---|
| **Warm Branches (`6,005 MiB` free)** | `8` (`f0`) / `11` (`f1`) | **`420`** lossless F16 / **`781`** cold `Q8_0` | **`38.2×–97.6×`** (`3.07 µs` switch, `0` OOM) |
| **`64K` (KV / Late `tok/s` / Wall)** | `1,681 MiB` / `83.0` / `107.0 s` | **`225 MiB` / `118.9` / `90.0 s`** | **`7.47×`** KV · **`1.43×`** decode · **`1.19×`** wall |
| **`128K` (KV / Late `tok/s` / Wall)** | `2,961 MiB` / `62.1` / `252.8 s` | **`245 MiB` / `114.6` / `181.2 s`** | **`12.10×`** KV · **`1.84×`** (`3.05×` vs `f1`) · **`1.40×`** wall |
| **Parity & Sanitizer** | — | `0.000e+00` diff · `0.0` KL · `0` leaks | Depth-4 `PUSH`/`POP` + unaligned forks + `0` memcheck errs |

</details>

<details>
<summary><b>3 · Gemma-4 26B Hardware Discoveries — Constant k_norm, M=512 Ring Fix, MoE & NVMe LoRA</b></summary>

| Discovery / Primitive | Verified Result (`Gemma-4 26B-A4B`) | Receipt |
|---|---|---|
| **50% Global `K=V` Folding** | `5/5` global `k_norm` (`23/23` across 12B/26B/31B) are constant scalars (`std=0.0`). Saves `1,280 MiB` @128K; `0` NaN reads, FP64 err `≤ 3.91e-14`. | [`e2e_qual_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_e2e_qual_receipt.json) |
| **`M=512` SWA Ring Bug Fix** | Fixed live batched-prefill ring overwrite (`KL 2.573 → 0.0`). `swa_kv_cap=2048` adds a free `1,024`-tok zero-copy rollback zone. | [`gate0_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_gate0_receipt.json) |
| **Bit-Exact MoE Rollback** | `5.68 µs` p95 wall / `3.07 µs` GPU over `10,000` cycles, **`0/18,960` MoE flips**, `0.0` drift. *(Lossy `Q8_0` SWA triggers MoE cliffs: `KL 1.26e-2`.)* | [`e2e_qual_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_e2e_qual_receipt.json) |
| **Immutable-$W_0$ NVMe LoRA & L26 K-Line** | Streams `148.7 MB` `r=64` LoRA read-only (`60.3 ms` warm, `0 B` SSD writes, `0.0` detach drift). Frozen L26 Ridge hits `97.6%` text *(vision limit: `22.5%` / `50.0%` cosine)*. | [`kline_omni_receipt.json`](receipts/cross_geometry/gemma4_26b_kline/step3_26b_kline_omni_receipt.json) |

</details>

<details>
<summary><b>4 · Matched RTX 3090 Systems Sweep — Qwen3.5-9B vs. Gemma-4 26B (10 Subtasks, ctx=12288)</b></summary>

Receipt: [`matched_systems_receipt.json`](receipts/cross_geometry/systems_bench/matched_systems_receipt.json) · [`SUMMARY.md`](receipts/cross_geometry/systems_bench/SUMMARY.md)

| Backbone | Mode | Peak `pos` | Active State (Global/Full KV) | Late `tok/s` | Med. `POP` | Replay |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3.5-9B** (`Q4_K_M`) | Default Flat | `9,227` | `339.3 MiB` (`288.3`) | `106.6` | — | — |
| **Qwen3.5-9B** (`Q4_K_M`) | **Minsky `Q8_0` + `POP`** | **`1,622`** (`5.69×`) | **`64.9 MiB`** (`50.7`, `5.23×`) | **`112.5`** | **`101.8 µs`** | **`16/16`** |
| **Gemma-4 26B** (`Q4_K_XL`) | Default Flat (`fold=0`) | `10,075` | `596.8` alloc / `396.8` log (`196.8`) | `126.9` | — | — |
| **Gemma-4 26B** (`Q4_K_XL`) | **Minsky `fold=1` + `POP`** | **`1,765`** (`5.71×`) | **`417.2`** alloc / **`217.2`** log (**`17.2`**, `11.42×`) | **`134.5`** | **`20.0 µs`** | **`16/16`** |

</details>

<details>
<summary><b>5 · Dockerized Terminal-Bench 2.1 (n=20) — 7 Arms, 2 Backbones, 0/100 Errors</b></summary>

Receipts: [`arch_matrix_20task_receipt.json`](receipts/cross_geometry/tb20_vs_default/arch_matrix_20task_receipt.json) · [`REPORT.md`](receipts/cross_geometry/tb20_vs_default/REPORT.md) · [`ab_20task_run2_receipt.json`](receipts/cross_geometry/gemma4_rollback_20task/ab_20task_run2_receipt.json)

| Backbone | Mode | Pass | Mean Peak KV | Wall (s) | KV-Exh | Physical `POP`s |
|---|---|---:|---:|---:|---:|---|
| **Gemma-4 26B** | Arm 0: Vanilla Default (`fold=0`) | `6/20` | `8,541` | `47.90` | `6` | `0` |
| **Gemma-4 26B** | **Arm A: Minsky `DECJZ` + Fold** | **`7/20`** | `8,106` | **`41.21`** (`-14%`) | `4` | `0` |
| **Gemma-4 26B** | Arm B: Blind Auto-Rollback *(neg. control)* | `5/20` | `6,797` | `48.98` | `3` | `93` (`24.2 µs` med.) |
| **Gemma-4 26B** | **Arm C: Selective Bloat Rollback + `DECJZ`** | **`7/20`** | **`7,866`** | `47.24` | **`2`** (`3×` cut) | `17` (`108.3 µs` med.) |
| **Qwen3.5-9B** | Arm 0: Vanilla Default | `7/20` | `7,442` | **`41.54`** | `3` | `0` |
| **Qwen3.5-9B** | Arm A: Minsky `DECJZ` | `7/20` | `7,855` | `47.66` | `2` | `0` |
| **Qwen3.5-9B** | **Arm C: Selective Bloat Rollback (`Q8_0`)** | **`7/20`** | **`7,106`** *(lowest)* | `44.65` | `3` | `11` (`210.5 µs` med.) |

</details>

<details>
<summary><b>6 · v1 Hybrid-SSM Multi-GPU Matrix — Qwen4-35B & Qwen3.5-9B (T4 / L4 / 3090 / A100)</b></summary>

Frozen pre-registration SHA-256: `1e62ad0c890acb9f...` ([`receipts/PREREG.md`](receipts/PREREG.md))

| Benchmark | Hardware & Model | Flat Baseline | Minsky Runtime | Key Delta | Receipt |
|---|---|---:|---:|---|---|
| **128K Sweep** *(5× AB/BA)* | RTX 3090 · `Qwen4-35B` | `126,775` KV (`3.25 GiB`), `29.7 tok/s` | **`4,262` KV (`174 MiB`), `205.9 tok/s`** | **`29.75×`** KV · **`2.41×`** wall · **`6.93×`** decode | [`kv_sweep_receipt.json`](receipts/kv_sweep_receipt.json) |
| **AIME 2025** *(n=30, 194 traj.)* | RTX 3090 · `Qwen4-35B` | A1 `10/30` · A2 `15/30` (`6,357` KV) | **B `16/30` (`0` trunc, `2,256` KV)** | **`+20 pp`** vs A1 (`p=0.031`) · **`2.82×`** KV · **`-17.8%`** wall | [`aime2025_receipt.json`](receipts/aime2025_receipt.json) |
| **Code Recall** *(12 cross-file)* | RTX 3090 · `Qwen4-35B` | `12/12`, `17,364` KV, `111` calls | **`12/12`, `369` resting KV, `75` calls** | **`47.06×`** resting KV *(honest `+55%` reload wall)* | [`code_recall_receipt.json`](receipts/code_recall_receipt.json) |
| **5-GPU `cuMemAlloc` (`Q8_0`)** | T4 / L4 / 3090 / A100 | `2–22` flat 128K sessions | **`789` (T4) · `1,093` (3090) · `4,096+` (A100-80G)** | **`147×–394×`** warm branches (`0.20–0.73 ms` wake) | [`cloud_matrix/`](receipts/cloud_matrix/) |

</details>

<details>
<summary><b>7 · Repository Map & BibTeX Citation</b></summary>

| Path | Contents |
|---|---|
| [`paper_arch/`](paper_arch/) | 20p formal paper, 9p ELI15 Dual-Socratic digest, `ARCHITECTURE_REPORT.md`, `FUTURE_TESTS.md` |
| [`include/`](include/) · [`tests/`](tests/) | Zero-dependency C11 headers (`llb_minsky_{reg,jump,sys1}.h`) + `4,403` ASan/UBSan checks |
| [`receipts/`](receipts/) | Frozen JSON receipts, `compute-sanitizer` logs, and pre-registration hashes |
| [`hf_dataset/`](hf_dataset/) · [`scripts/`](scripts/) | Deterministic HuggingFace dataset export + `SHA256SUMS.txt` verifier |
| [`benchmarks/`](benchmarks/) · [`paper/`](paper/) · [`blog/`](blog/) | Evaluation harnesses, v1 formal paper (`18 pp`), and interactive HTML blog |

```bibtex
@misc{adeniran2026minskyarch,
  title  = {The Omen--Minsky Register Architecture: Three-Lifetime State Separation, Formal Control-Plane ISA, and Cross-Geometry Runtime Physics for LLM Agents},
  author = {Adeniran, Femi},
  year   = {2026},
  note   = {OmenWorks / Eureka Engine. Standalone C11 runtime, cross-geometry Gemma-4 \& Qwen3.5 CUDA verification receipts, and ELI15 Dual-Socratic digest.},
  url    = {https://github.com/phenomenon0/minsky-register-research}
}
```

</details>

---

*Femi Adeniran · OmenWorks · [Apache License 2.0](LICENSE)*
