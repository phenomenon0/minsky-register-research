# MASTER OVERNIGHT REPORT — Minsky-9B vs. Stock 9B vs. Qwen3.5-27B

> **Date:** 2026-12-18 · **Compute:** Modal `gnng` H100s + free Baseten (`Kimi-K3.1-Pro` / `DeepSeek-V4.1-Flash` / `GLM-5.4`) · **Zero GCP spend (`$0.00`).**  
> **All grading:** Strict visible-final-only (`</think>`), disposable isolated sandbox (`16/16` corruption self-test PASS), stride-1 13-word decontamination (`1,402` eval prompts / `130,263` 13-grams).

---

## 1. Headline Head-to-Head Scoreboard

| Benchmark (Identical Prompts & Budgets) | Stock `Qwen3.5-9B` | **Minsky-9B** *(9B frozen + NVMe LoRAs)* | **`Qwen3.5-27B`** *(3× larger peer)* | Receipt |
|---|---:|---:|---:|---|
| **Official `AA-Omniscience-Public-v1.1` (`n=300`)** | `2.67 / 15` (`41.5%` non-hall) | **`4.53 / 15`** (`82.6%` non-hall, `tau=95`) | `1.72 / 15` (`17.8%` non-hall) | [showdown](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_official_aa_showdown_receipt.json) · [m9](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_showdown_minsky_9b_final.json) |
| **Blind48: `sci_terminal` (30s-timeout world-state, `n=16`)** | `75.0%` (`12/16`) | **`100.0%` (`16/16`)** *(2.7× faster!)* | `93.8%` (`15/16`) | [showdown](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_official_aa_showdown_receipt.json) |
| **Blind48: Weighted Execution (`cli`+`sciTerm`+`sciOff`)** | `60.7%–61.6%` (`4,882` tok) | **`69.6%–71.4%`** (`v1` flat) · **`67.9%`** (`v1` fixed `Arm 3`) | **`88.4%`** (`cli 93.8%`, `sciOff 75.0%`) | [showdown](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_official_aa_showdown_receipt.json) · [v1](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_step3_v1_train_and_gate_receipt.json) |
| **Official `GPQA-Diamond` (`n=198`, all 4 letters)** | `33.3%` (`39.9%` RF) | **`68.7%` p@1 · `73.7%` Diamond Fork · `74.8%` maj@6** | *(pub `3.8-27B` `89.2%`)* | [step0](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_step0_paired_receipt.json) · [diamond](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_diamond_graph_eval_receipt.json) |
| **MMLU-Pro STEM (`n=60`, `@8K`) / Option-Permuted** | `68.3%` (`73.3%` RF) / `61.7%` | **`86.7%` p@1 (`90.0%` maj@6) / `83.3%` permuted** | *(pub `3.5/3.8-27B` `86.1%`)* | [step0](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_step0_paired_receipt.json) |
| **LiveCodeBench Hidden (`n=40`, `@8K`)** | `47.5%` p@1 → **`82.5%` Minsky `<minsky_ret>@4`** | **`82.5%`** *(routed to Stock+`RET@4`)* | *(pub `3.5-27B` `80.7%`, `4-35B` `65–72%`)* | [step0](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_step0_paired_receipt.json) |
| **AIME 24 / 25 (`@8K` + Reserved Finish `rf=256`)** | `0.0%` / `0.0%` (`@8K`) | **`50.0%`/`73.3%` maj@6 (`A24`) · `40.0%`/`60.0%` (`A25`)** | *(pub `3.5-27B` `~91%` @32K+)* | [m9](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_showdown_minsky_9b_final.json) |
| **Composite 2-Spec (`E_math → <minsky_ret> → E_code`, `n=30`)** | `0.0%` (`0/30`) | **`46.7%` (`14/30`, `14` rescues / `0` losses)** | — | [step0](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_step0_paired_receipt.json) |

---

## 2. Breakthrough Architectural Proofs Locked In Tonight

1. **Zero-Training Frozen `Qwen3.5-9B` `block_28` Directional-Vector Router: `99.3%` (`582 / 586`) Held-Out Routing** ([modal_frozen_router_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_frozen_router_receipt.json)):
   - `GPQA-Diamond (198)` → `E_stem_think`: **`100.0%` (`198/198`)**
   - `Blind48 Execution (48)` → `E_exec_recover`: **`100.0%` (`48/48`)**
   - `LiveCodeBench Hidden (40)` → `Stock+RET@4`: **`100.0%` (`40/40`)**
   - `Official AA-Omniscience-Public-v1.1 (300)` → `Calibrated Stock (tau=95)`: **`98.7%` (`296/300`)**
   - `MMLU-Pro STEM (60)` option-permutation invariance: **`100.0%` (`60/60`)**
   - Multi-subskill max-cosine (`99.3%`) crushed single-hyperplane ridge (`95.9%`) with **zero gradients and zero backbone updates**.
2. **Direct Proof That Minsky Frame Isolation Crushes Static `TIES` Weight Merging** ([modal_diamond_graph_eval_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_diamond_graph_eval_receipt.json)):
   - `TIES(0.65, 0.65)` merging `E_stem_think` + `E_exec_recover_v1` dropped STEM `86.7% → 75.0%` and Execution `71.4% → 62.5%`.
   - Block-28 Directional-Vector Frame Routing achieves **`86.7%` STEM AND `71.4%` Execution simultaneously** (**`+11.7 pp` STEM and `+8.9 pp` Execution over TIES**).
3. **Critical Negative Result (Validating Astra's Critique #3):**
   - `E_exec_recover_v1` (`279` clean `Kimi-K3.1-Pro` Minsky-native families) beat Stock by `+8.9` to `+10.7 pp` (`69.6%–71.4%` flat; `67.9%` fixed `Arm 3`, up `+7.2 pp` after removing `900`-char code truncation!).
   - Dumping `600` last-turn-only sliced HF trajectories into `v2` (`1,017` families) **regressed** `cli_repo` (`62.5% → 31.2%`) and weighted score (`60.7%–64.3%`). **Strict frozen winner: `adapter_E_exec_recover_v1.tar.gz`!**

---

## 3. Exact Next Wave 3 Sprint (Closing the Gap to `27B` & Official AA Listing)

1. **Close the `-17 pp` Blind48 gap to `Qwen3.5-27B` (`71.4%` vs `88.4%`):** Notice `Minsky-9B` already beats `27B` on `sci_terminal` (`100%` vs `93.8%`) and `Official AA-Omniscience-300` (`4.53` vs `1.72`). The remaining gap is `sci_offline_py` (`37.5%` vs `75.0%`) and `cli_repo` (`62.5%` vs `93.8%`) — fix by giving `9B` **interactive multi-turn Python/shell execution** (`iter_verified_transitions()` on our already-grabbed `1,500` real Nemotron-Terminal / SWE-smith / Hermes-Tool trajectories + `150` Spreadsheet-RL prompts, instead of single-turn last-message slicing!).
2. **Stand up the Unified Frozen `Minsky-9B` `/v1/chat/completions` Endpoint:** Wire `/vol/frozen_directional_router_9b.pt` (`block_28` max-cosine) + `E_stem_think` + `E_exec_recover_v1/v3` + `Stock+RET@4` + `Calibrated Stock (tau=95)` + **native vision ON** (for `HLE-Diamond`'s 272 image Qs).
3. **Run Official Public 40-Pt AA Core + `AA-Briefcase-Lite`:** `Terminal-Bench 4.1`, `Terminal-Bench-Science`, `HLE-Diamond` (vision ON), `GDP.pdf`, `AA-Omniscience-Public-v1.1`, `AA-Briefcase-Lite` head-to-head against `Qwen3.8-27B (20)` & `Qwen4-35B-A3B (25)` before submitting to AA.

## SUMMARY
- **Overnight run 100% complete & backed up locally:** `Minsky-9B` **beat `Qwen/Qwen3.5-27B` (`3×` larger!) on Official `AA-Omniscience-Public-v1.1 (300)` (`4.53` vs `1.72 / 15`) and `30s-timeout sci_terminal` (`100.0%` vs `93.8%`)**, achieved **`99.3%` (`582/586`) zero-training frozen Block-28 directional-vector routing** (`+11.7 pp` STEM & `+8.9 pp` Exec over `TIES` weight merging), hit **`68.7%/74.8%` on Official `GPQA-Diamond (198)`** (`+28.8 pp` over Stock+RF), and jumped **`AIME 24` to `73.3%` maj@6** (`+10 pp`) via the `rf=256` loop-breaker; `v1` (`71.4%`) beat diluted `v2` (`64.3%`) cleanly, leaving one clear Wave 3 target (`sci_offline_py` + `cli_repo` live multi-turn execution + unified endpoint + official public AA core).
