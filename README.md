<div align="center">

# The Omen Runtime

**Minsky Register Memory + Omega Parallel & Crash-Proof Execution —<br>faster decoding, 12×–30× less memory at 128K, 1,000+ warm agents, and atomic parallel branching on unmodified `Gemma-4 26B` & `Qwen4-35B`.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
&nbsp;·&nbsp;
**[Omega Execution Layer](omega/README.md)**
&nbsp;·&nbsp;
**[24-Task Showdown (Report #4)](omega/receipts/c7-code/full-24task-v22/REPORT.md)**
&nbsp;·&nbsp;
**[Live Web Paper](https://phenomenon0.github.io/minsky-register-paper/)**
&nbsp;·&nbsp;
**[Overview Paper](paper_overview/omen_minsky_explainer.md)**
&nbsp;·&nbsp;
**[HF Receipts](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts)**
&nbsp;·&nbsp;
**[Call Stack Paper](paper_callstack/minsky_call_stack.md)**
&nbsp;·&nbsp;
**[Experiments Archive](experiments/README.md)**
&nbsp;·&nbsp;
**[CUDA Engine (`main`)](https://github.com/phenomenon0/eureka-engine/blob/main/docs/OMEN_RUNTIME.md)**
&nbsp;·&nbsp;
**[20p Paper (PDF)](paper_arch/omen_minsky_architecture.pdf)**
&nbsp;·&nbsp;
**[9p ELI15 Guide (PDF)](paper_arch/omen_minsky_digest_eli15.pdf)**
&nbsp;·&nbsp;
**[Quickstart](#quickstart-5-seconds-zero-gpu)**

</div>

<p align="center">
  <img src="assets/minsky_overview.png" alt="The Omen Runtime Single RTX 3090 Overview: Speed, 128K Memory, Warm Branches, GPQA and AIME 2025" width="100%">
</p>

---

## What Is The Omen Runtime?

**The Omen Runtime** unifies two zero-retraining runtime layers on top of unmodified open-weight models (`Gemma-4 26B`, `Qwen4-35B`, `Qwen3.5`):

1. **Minsky Register Layer (Warm Memory & Call-Stack Rollback):** Gives models working-memory hygiene—a **rewritable whiteboard** that wipes finished scratchpads from VRAM in microseconds, a **filing cabinet** in host RAM (`12/12` codebase recall at `47×` less resting VRAM), a **hard CPU stopwatch** that prevents mid-thought cutoffs (`2.5% → 70.7%` on GPQA@4K; `10/30 → 16/30` on AIME 2025), and compact paged/`Q8_0` hibernation that packs **`420` lossless / `781` Q8 warm branches** (`Gemma-4 26B`) or **`1,093` warm branches** (`Qwen3.5`) onto a single 24 GB RTX 3090.
2. **Omega Execution Layer (Parallel Speculative Branching & Crash-Proof Transactions):** Extends single-lane rollback into **4-lane parallel decoding (`187.5 tok/s`, `0` CUDA graph resets)** using fixed **`800 MiB`** per-lane circular SWA rings (eliminating the `6.25 GiB` OOM wall for long edits), **512-token mid-flight resumable checkpoints**, **early-exit promotion** while siblings are still running, a **live loop-retirement brake**, and **crash-proof 6-seal `LlbOmegaTx` + `LlbWorldStm` two-phase commits** that lock real multi-file disk edits and `232 B` cryptographic test witnesses directly to GPU KV state (`335/335` kill-signal crash tests, `46/46` live CAS-verified commits).

Because models store memory differently — full attention is a **numbered binder** (instant tail rewind), hybrid recurrent models like Qwen are a **chalkboard** (snapshot the chalk before branching), and Gemma-4's sliding window is a stack of **immutable sticky notes** — the runtime adapts to each architecture automatically. Just as important, we proved where it *doesn't* help: blindly wiping failed edits gives an untrained greedy coding agent amnesia (`7/20 → 5/20` retry loops on Terminal-Bench 2.1), whereas dropping only bloated turns preserves **`7/20`** with **`3×` fewer memory crashes**. Use The Omen Runtime to clear finished scratchpads, keep hundreds of waiting agents warm, run crash-proof parallel verified searches, and enforce hard token clocks — never to erase the error trail an agent still needs to learn from.

---

## 1. Speed on One RTX 3090 (`Gemma-4 26B`, Zero Retraining)

| Setup | Speed | vs. Standard |
|---|---:|---:|
| Ollama / `llama.cpp` *(typical RTX 3090 baseline)* | `90 – 145 tok/s` | `1.0×` |
| Our Plain CUDA Baseline *(1 token/step)* | `141 tok/s` | `1.0×` |
| **OMEN Minsky — Code** | **`244 tok/s`** | **`1.73×`** |
| **OMEN Minsky — Average (all tasks)** | **`254 tok/s`** | **`1.80×`** |
| **OMEN Minsky — JSON** | **`312 tok/s`** | **`2.21×`** |
| **OMEN Minsky — Math** | **`327 tok/s`** | **`2.31×`** |

*Exact same greedy output tokens (`512/512` bit-exact in `--exact` mode), `0 B` extra KV cache, `0` CUDA sanitizer errors.*

---

## 2. Long Context & Memory at `128K` (Single RTX 3090)

| Model & Metric | Standard Flat | **OMEN Minsky** | Gain |
|---|---:|---:|---:|
| **Gemma-4 26B** — KV memory at `128K` | `2,961 MiB` | **`245 MiB`** | **`12.1×` less memory** |
| **Gemma-4 26B** — Speed at `128K` | `62 tok/s` (`38` folded) | **`115 tok/s`** | **`1.8× – 3.1×` faster** |
| **Gemma-4 26B** — Total run time at `128K` | `253 s` | **`181 s`** | **`1.40×` faster** |
| **Gemma-4 26B** — Warm branches in 24 GB | `8 – 11` | **`420` F16 / `781` Q8** | **`38× – 98×` more** |
| **Qwen4-35B** — KV memory at `128K` | `3,250 MiB` | **`174 MiB`** | **`18.7×` less** (`29.8×` tokens) |
| **Qwen4-35B** — Speed at `128K` | `30 tok/s` | **`206 tok/s`** | **`6.9×` faster** (`2.41×` wall) |

---

## 3. Accuracy Without Retraining (Stopping Cutoffs)

| Benchmark (Zero Retraining) | Standard Default | **OMEN Minsky** | Gain |
|---|---:|---:|---|
| **GPQA-Diamond @ 4K** *(Gemma-4 26B BF16)* | `2.5%` | **`70.7%`** | **`+68.2 pp`** |
| **AIME 2025** *(Qwen4-35B, `n=30`)* | `10 / 30` (`33.3%`) | **`16 / 30` (`53.3%`)** | **`+20.0 pp`** (`2.8×` less KV) |
| **Terminal-Bench 2.1** *(Gemma-4 26B, Docker)* | `6 / 20` (`47.9 s`) | **`7 / 20` (`41.2 s`)** | **`+1` solve, `-14%` faster** |
| **Codebase Recall** *(Qwen4-35B, 12 cross-file)* | `12 / 12` (`17,364` KV) | **`12 / 12` (`369` resting)** | **`47×` less resting KV** |

> **Honest limit (Terminal-Bench 2.1, `n=20`):** Blindly erasing failed edits hurts untrained greedy agents (`7/20 → 5/20`, retry loops). Only dropping bloated turns keeps **`7/20`** with **`3×` fewer memory crashes** (`6 → 2`).

---

## 4. Parallel Branching & Crash-Proof Transactions (Omega Execution Layer, V2.2)

Full overview, preregistration (`Amendment A3`), and Astra `CLEAR_FOR_A3` audit trail: **[`omega/README.md`](omega/README.md)** · **[Report #4 (`full-24task-v22`)](omega/receipts/c7-code/full-24task-v22/REPORT.md)** · **[RTX 3090 Silicon Cert](omega/receipts/v22-resumable/v22_rtx3090_cert_full.json)**

| Frozen 24-Task C11/Python Showdown (`Gemma-4 26B`, 1× RTX 3090) | Serial (`arm0_flat_v22`) | Best-of-4 (`arm1_bon_v22`) | **Omen Omega V2.2 (`arm2_omega_v22`)** |
|---|---:|---:|---:|
| **Campaign T (`24,576` rows/task)** — Public / Full Solves | `13/24` · `10/24` (`10/18` unseen) | `12/24` · `9/24` (`9/18` unseen) | **`14/24` · `10/24` (`10/18` unseen)** |
| **Campaign T** — Wall Time & Tokens/Solve | `3,423.6 s` · `30,682` tok/sol | `2,039.7 s` · `41,958` tok/sol | **`2,245.4 s` (`1.52×` vs Flat) · `34,181` (`0.815×` vs BoN)** |
| **Campaign W (`150.0 s`/task)** — Public / Full Solves | `12/24` · `9/24` (`9/18` unseen) | `12/24` · `9/24` (`9/18` unseen) | **`14/24` · `10/24` (`10/18` unseen)** |
| **Campaign W** — Total Wall Time & Sec/Solve (Unseen 18) | `2,077.0 s` (`161.8 s/sol`) | `2,186.8 s` (`174.3 s/sol`) | **`1,991.8 s` fastest (`136.0 s/sol`)** |
| **Silicon & Transactional Safety (`144` live trials, `4h 06m`)** | — | — | **`187.5 tok/s` (`B=4`), `800 MiB` SWA, `0` graph resets, `335/335` crash tests, `46/46` CAS-verified 2PC commits** |

> **Honest Verdict Gates v2 classification:** **`UNRESOLVED`** across both full-24 and strictly unexposed-18 cohorts (`+0` to `+1` net solves with `0` losses, `16%–22%` lower cost/solve, statistically `-18.5%` to `-21.8%` tokens/solve vs Best-of-4 in T; short of the strict `+3` net-solve `PASS_POWER` or `<= 0.75` CI90 `PASS_EFFICIENCY` thresholds due to Round-1 `B=4` latency on 1-shot-easy tasks and unmodified 26B base-model limits on the hardest tasks).

---

## Quickstart (5 Seconds, Zero GPU)

Verify `4,403` Minsky C11 tests, `31` Omega statistical/cryptographic judge controls, Clang ASan/UBSan/LSan memory safety, and SHA-256 dataset receipts locally:

```bash
make test                                  # 4,403 C11 register-VM & jump-forward checks (-Wall -Wextra -Werror)
make sanitize                              # Clang ASan + UBSan + LSan (0 leaks)
make verify-dataset                        # HuggingFace JSONL schemas, scores & SHA-256 checksums
python3 omega/c7_code_arena/judge_code.py --self-test  # 31 cryptographic & Verdict Gates v2 controls
```

---

## Go Deeper (Papers & CUDA Code)

- **Interactive Web Paper:** [`phenomenon0.github.io/minsky-register-paper`](https://phenomenon0.github.io/minsky-register-paper/) — plain-English call-stack walkthrough with interactive schematics.
- **20-Page Paper:** [`omen_minsky_architecture.pdf`](paper_arch/omen_minsky_architecture.pdf) ([TeX](paper_arch/omen_minsky_architecture.tex)) — full ISA, proofs, Gemma-4 vs. Qwen3.5 physics, 7-arm TB-2.1, Dual-Socratic audit.
- **9-Page ELI15 Guide:** [`omen_minsky_digest_eli15.pdf`](paper_arch/omen_minsky_digest_eli15.pdf) ([Markdown](paper_arch/ARCHITECTURE_DIGEST_ELI15.md)) — ground-up mental models and Architect vs. Skeptic Q&A.
- **Native CUDA Kernels (`main`):** [`phenomenon0/eureka-engine`](https://github.com/phenomenon0/eureka-engine) ([`docs/OMEN_RUNTIME.md`](https://github.com/phenomenon0/eureka-engine/blob/main/docs/OMEN_RUNTIME.md) · [omenworks.dev/eureka-engine](https://omenworks.dev/eureka-engine/)) — `llb_gemma4_paged.h`, `llb_gemma4_mtp.{cuh,h}`, `llb_gemma4_suffix_batch.h`, `llb_omega_tx.h`, `llb_oecp2.h`.
- **Omega Execution Layer & Vault:** [`omega/README.md`](omega/README.md) · [Report #4 (`full-24task-v22`)](omega/receipts/c7-code/full-24task-v22/REPORT.md) · [Mechanism Vault](omega/vault/) · [Astra Audits (`CLEAR_FOR_A3`)](omega/astra_reviews/)
- **More:** [Executive Report](paper_arch/ARCHITECTURE_REPORT.md) · [Phase 2 Future Tests](paper_arch/FUTURE_TESTS.md) · [v1 Paper (18 pp)](paper/minsky_register_runtime.pdf)

---

## Detailed Benchmarks, Diagrams & Raw Receipts

Click any section below to dig into the full hardware numbers, technical diagrams, and frozen logs.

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
<summary><b>3 · Gemma-4 26B Counterfactual Search — AIME 2025 (n=30) & Terminal-Bench 2.1 (n=20)</b></summary>

Reports & frozen receipts: [`AIME_REPORT.md`](receipts/cross_geometry/gemma4_v2_upgrades/counterfactual_search/AIME_REPORT.md) · [`TB20_REPORT.md`](receipts/cross_geometry/gemma4_v2_upgrades/counterfactual_search/TB20_REPORT.md) · [`PREREG_COUNTERFACTUAL.md`](receipts/cross_geometry/gemma4_v2_upgrades/counterfactual_search/PREREG_COUNTERFACTUAL.md) · [`aime2025_gemma4_counterfactual_receipt.json`](receipts/cross_geometry/gemma4_v2_upgrades/counterfactual_search/aime2025_gemma4_counterfactual_receipt.json) · [`tb20_gemma4_counterfactual_receipt.json`](receipts/cross_geometry/gemma4_v2_upgrades/counterfactual_search/tb20_gemma4_counterfactual_receipt.json)

### Suite A — Official AIME 2025 (`n=30`, Stock `Gemma-4 26B Q4_K_XL`, `30/30` Zero-Drift Canary, `81` GPU POPs @ `130.9 µs`)

| Arm | Tools | Pass | Mean Peak KV | Verdict / Key Signal |
|---|---|---:|---:|---|
| Arm 0 — Vanilla (`≤2048`) | `0` | `0/30` (`0.0%`) | `2,237` | `100%` cutoff death without `DECJZ` |
| Arm 1 — Single `DECJZ` | `0` | **`7/30` (`23.3%`)** | `2,176` | **`PASS`** (`+23.3 pp`, `p=0.0156`) |
| Arm 2 — Flat 3-Attempt (`≤6144`) | `0` | **`14/30` (`46.7%`)** | `4,955` | Best 0-tool score, `19/30` anchored early exits |
| Arm 3A — Minsky Counterfactual | `0` | `12/30` (`40.0%`) | **`2,370` (`-52.2%`)** | **`PASS`** vs Arm 0/1; **`FAIL`** vs Arm 2 (`-2` on `#08, #17`) |
| Arm 3B — Minsky + 5s Python *(separate row)* | Python | `12/30` (`40.0%`) | `2,378` (`-52.0%`) | Broke anchoring (`9/30` vs `19/30`); **`5/5` (`100%`) Python precision** solving **4 unique hard problems (`#21, #22, #24, #27`)** |

### Suite B — Official Terminal-Bench 2.1 (`n=20`, `0/40` Errors, `19` GPU POPs @ `354.2 µs`)

| Arm | Pass | Mean Peak KV | Mean Wall | KV Exhaustions |
|---|---:|---:|---:|---:|
| Arm A2 — Flat Extended (`28t`) | **`7/20`** | `9,987` | `60.9 s` | `11` |
| Arm D — Minsky Counterfactual (`16+12=28t`) | `6/20` *(oracle `7/20`)* | **`9,302`** (`-6.9%`) | `96.2 s` | **`4` (`-63.6%`)** |

*Honest conclusion:* Zero-training prompt-only branching hits `FAIL_KILL_GATE` against flat multi-turn on stock Gemma-4 (`12` vs `14` AIME; `6` vs `7` TB-2.1) while cutting Peak KV `-52.2%` / KV exhaustion `-63.6%` and breaking confirmation-bias anchoring (`19/30 → 9/30`). Pairing Tier-1 branching with executable verifiers (`5/5` precision) or Phase 2 `Minsky-RLVR` is the frontier accuracy lever.

</details>

<details>
<summary><b>4 · Gemma-4 26B Hardware Discoveries — Constant k_norm, M=512 Ring Fix, MoE & NVMe LoRA</b></summary>

| Discovery / Primitive | Verified Result (`Gemma-4 26B-A4B`) | Receipt |
|---|---|---|
| **50% Global `K=V` Folding** | `5/5` global `k_norm` (`23/23` across 12B/26B/31B) are constant scalars (`std=0.0`). Saves `1,280 MiB` @128K; `0` NaN reads, FP64 err `≤ 3.91e-14`. | [`e2e_qual_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_e2e_qual_receipt.json) |
| **`M=512` SWA Ring Bug Fix** | Fixed live batched-prefill ring overwrite (`KL 2.573 → 0.0`). `swa_kv_cap=2048` adds a free `1,024`-tok zero-copy rollback zone. | [`gate0_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_gate0_receipt.json) |
| **Bit-Exact MoE Rollback** | `5.68 µs` p95 wall / `3.07 µs` GPU over `10,000` cycles, **`0/18,960` MoE flips**, `0.0` drift. *(Lossy `Q8_0` SWA triggers MoE cliffs: `KL 1.26e-2`.)* | [`e2e_qual_receipt.json`](receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_e2e_qual_receipt.json) |
| **Immutable-$W_0$ NVMe LoRA & L26 K-Line** | Streams `148.7 MB` `r=64` LoRA read-only (`60.3 ms` warm, `0 B` SSD writes, `0.0` detach drift). Frozen L26 Ridge hits `97.6%` text *(vision limit: `22.5%` / `50.0%` cosine)*. | [`kline_omni_receipt.json`](receipts/cross_geometry/gemma4_26b_kline/step3_26b_kline_omni_receipt.json) |

</details>

<details>
<summary><b>5 · Matched RTX 3090 Systems Sweep — Qwen3.5-9B vs. Gemma-4 26B (10 Subtasks, ctx=12288)</b></summary>

Receipt: [`matched_systems_receipt.json`](receipts/cross_geometry/systems_bench/matched_systems_receipt.json) · [`SUMMARY.md`](receipts/cross_geometry/systems_bench/SUMMARY.md)

| Backbone | Mode | Peak `pos` | Active State (Global/Full KV) | Late `tok/s` | Med. `POP` | Replay |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3.5-9B** (`Q4_K_M`) | Default Flat | `9,227` | `339.3 MiB` (`288.3`) | `106.6` | — | — |
| **Qwen3.5-9B** (`Q4_K_M`) | **Minsky `Q8_0` + `POP`** | **`1,622`** (`5.69×`) | **`64.9 MiB`** (`50.7`, `5.23×`) | **`112.5`** | **`101.8 µs`** | **`16/16`** |
| **Gemma-4 26B** (`Q4_K_XL`) | Default Flat (`fold=0`) | `10,075` | `596.8` alloc / `396.8` log (`196.8`) | `126.9` | — | — |
| **Gemma-4 26B** (`Q4_K_XL`) | **Minsky `fold=1` + `POP`** | **`1,765`** (`5.71×`) | **`417.2`** alloc / **`217.2`** log (**`17.2`**, `11.42×`) | **`134.5`** | **`20.0 µs`** | **`16/16`** |

</details>

<details>
<summary><b>6 · Dockerized Terminal-Bench 2.1 (n=20) — 7 Arms, 2 Backbones, 0/100 Errors</b></summary>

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
<summary><b>7 · v1 Hybrid-SSM Multi-GPU Matrix — Qwen4-35B & Qwen3.5-9B (T4 / L4 / 3090 / A100)</b></summary>

Frozen pre-registration SHA-256: `1e62ad0c890acb9f...` ([`receipts/PREREG.md`](receipts/PREREG.md))

| Benchmark | Hardware & Model | Flat Baseline | Minsky Runtime | Key Delta | Receipt |
|---|---|---:|---:|---|---|
| **128K Sweep** *(5× AB/BA)* | RTX 3090 · `Qwen4-35B` | `126,775` KV (`3.25 GiB`), `29.7 tok/s` | **`4,262` KV (`174 MiB`), `205.9 tok/s`** | **`29.75×`** KV · **`2.41×`** wall · **`6.93×`** decode | [`kv_sweep_receipt.json`](receipts/kv_sweep_receipt.json) |
| **AIME 2025** *(n=30, 194 traj.)* | RTX 3090 · `Qwen4-35B` | A1 `10/30` · A2 `15/30` (`6,357` KV) | **B `16/30` (`0` trunc, `2,256` KV)** | **`+20 pp`** vs A1 (`p=0.031`) · **`2.82×`** KV · **`-17.8%`** wall | [`aime2025_receipt.json`](receipts/aime2025_receipt.json) |
| **Code Recall** *(12 cross-file)* | RTX 3090 · `Qwen4-35B` | `12/12`, `17,364` KV, `111` calls | **`12/12`, `369` resting KV, `75` calls** | **`47.06×`** resting KV *(honest `+55%` reload wall)* | [`code_recall_receipt.json`](receipts/code_recall_receipt.json) |
| **5-GPU `cuMemAlloc` (`Q8_0`)** | T4 / L4 / 3090 / A100 | `2–22` flat 128K sessions | **`789` (T4) · `1,093` (3090) · `4,096+` (A100-80G)** | **`147×–394×`** warm branches (`0.20–0.73 ms` wake) | [`cloud_matrix/`](receipts/cloud_matrix/) |

</details>

<details>
<summary><b>8 · Technical Diagrams (Three-Lifetime Architecture & Cross-Geometry Physics)</b></summary>

<p align="center">
  <img src="assets/three_lifetime_architecture.png" alt="OMEN Minsky Three-Lifetime State Separation Architecture" width="96%">
</p>
<p align="center">
  <img src="assets/gemma4_vs_qwen35_physics.png" alt="Geometry I Blended-Smoothie Memory (Qwen3.5/Qwen4) vs Geometry II Index-Card Sticky Notes (Gemma-4 26B-A4B)" width="96%">
</p>

</details>

<details>
<summary><b>9 · Repository Map & BibTeX Citation</b></summary>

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

*Femi Adeniran · [OmenWorks](https://omenworks.dev/) · [Apache License 2.0](LICENSE)*
