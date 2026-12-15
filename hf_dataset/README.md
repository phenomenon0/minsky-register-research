---
pretty_name: Minsky Register Runtime Trajectories & Multi-Hardware Matrix
license: apache-2.0
language:
  - en
task_categories:
  - question-answering
  - text-generation
size_categories:
  - n<1K
tags:
  - llm-inference
  - hybrid-ssm
  - gated-deltanet
  - aime-2025
  - kv-cache
  - call-stack
  - structured-generation
  - benchmarking
configs:
  - config_name: aime2025
    default: true
    data_files:
      - split: test
        path: data/aime2025_trajectories.jsonl
  - config_name: code_recall
    data_files:
      - split: test
        path: data/code_recall_trajectories.jsonl
  - config_name: hardware_matrix
    data_files:
      - split: test
        path: data/hardware_matrix.jsonl
---

# Minsky Register Runtime — Trajectories & Multi-Hardware Verification Dataset

This dataset accompanies the **Minsky Register Runtime** research release (Eureka Engine / OmenWorks), archiving complete raw reasoning trajectories, codebase spill-recall evaluations, and multi-hardware silicon capacity & switch-latency receipts for **LIFO call-stack execution (`PUSH`/`POP`)**, **`Q8_0`/`FP16` Gated DeltaNet recurrent state compression**, **Host-RAM Spill-on-Pop recovery**, and **32-register counter-guarded jump-forward decoding (`DECJZ`)** on hybrid Transformer–SSM models (`Qwen3.5` and `Qwen4`).

Every row in this package is generated deterministically (`scripts/export_hf_dataset.py`) directly from frozen, raw JSON and log receipts under `receipts/` with zero manual transcription.

## Quickstart (`datasets`)

```python
from datasets import load_dataset

# 1. All 194 full AIME 2025 trajectories across Arms A1, A2, and B
aime = load_dataset("phenomenon0/minsky-register-trajectories", "aime2025", split="test")
print(len(aime), aime[0]["problem_id"], aime[0]["arm"], aime[0]["arm_final_correct"])

# 2. All 24 multi-file Codebase Recall trajectories (Flat Arm A vs Folded+Spill Arm B)
recall = load_dataset("phenomenon0/minsky-register-trajectories", "code_recall", split="test")
print(len(recall), sum(r["correct"] for r in recall))

# 3. 46-row Hardware x Model verification matrix (34 measured + 12 analytical)
hw = load_dataset("phenomenon0/minsky-register-trajectories", "hardware_matrix", split="test")
measured_gpus = [r for r in hw if r["evidence_type"] == "measured" and r["device_type"] == "gpu"]
print(len(measured_gpus))
```

---

## Dataset Configurations & Summary Metrics

### 1. `aime2025` (`data/aime2025_trajectories.jsonl` — 194 rows)

Complete 3-arm controlled evaluation on all **30 official AIME 2025 problems** using `Qwen4-35B-A3B-UD-IQ4_XS` (`40/40` layers VRAM, `ctx=16384`, `kv=f16`, `Q8_0` stack frames = `18.32 MiB/frame`, greedy `T=0.0`, `budget_B=2048`, `total_budget=6144`) on an NVIDIA GeForce RTX 3090 (24 GiB). Determinism canary: `30/30` verbatim match between `A1` and `A2` attempt 1.

| Arm | Rows | Accuracy | Exact McNemar vs A1 | Truncated in `<think>` | `DECJZ` Wrap-Ups | Early Exits | Median Peak KV | Total Wall Time | Total `PUSH+POP` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `A1_single_shot` | 30 | `10/30` (33.3%) | baseline | `18/30` (60.0%) | 0 | 0 | 2,206 tok | 246.56 s | 0.00 ms |
| `B1` *(Branch 1 of Arm B)* | *(30)* | `15/30` (50.0%) | `+16.7 pp` (`p=0.0625`) | `0/30` (0.0%) | — | — | — | — | — |
| `A2_flat_multi_attempt` | 85 | `15/30` (50.0%) | `+16.7 pp` | `53/85` (62.4%) | 0 | `5/30` | 6,357 tok | 883.57 s | 0.00 ms |
| **`B_minsky_stack_decjz`** | **79** | **`16/30` (53.3%)** | **`+20.0 pp` (`p=0.03125`)** | **`0/79` (0.0%)** | **68** | **`11/30`** | **2,256 tok (`2.82×` cut)** | **726.21 s (`-17.81%`)** | **25.03 ms** |

### 2. `code_recall` (`data/code_recall_trajectories.jsonl` — 24 rows)

Controlled 12-question retrieval & cross-file reasoning benchmark over 8 real C/CUDA engine source headers (`Qwen4-35B-A3B-UD-IQ4_XS`, `ctx=24576`, `T=0.0`, structured JSON output).

| Arm | Rows | Accuracy | Valid JSON | Peak KV Tokens | Post-Fold Resting KV | Total GPU Calls | Total Wall Time | Spill Loads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_flat_full_context` | 12 | `12/12` (100%) | `12/12` | 17,364 | N/A | 111 | 6,965.85 ms | 0 |
| `B_minsky_folded_spill_d2` | 12 | `12/12` (100%) | `12/12` | 7,336 (`2.37×` cut) | **369 (`47.06×` cut)** | **75 (`-32.43%`)** | 10,821.72 ms (`-35.63%` speedup)* | 12 |

*\*Honest reload tradeoff: forcing 12 cold spill reloads across a small 8-file corpus incurs re-prefill overhead (`+55.4%` wall time), while cutting resting KV by `47.06×` and GPU decode calls by `32.43%`. Question `Q05` additionally verifies spill causality (`pre-load` wrong → `post-load` exact match `llb_gm_allows`).*

### 3. `hardware_matrix` (`data/hardware_matrix.jsonl` — 46 rows)

Normalized hardware × model verification matrix covering **34 live measured configurations** and **12 closed-form analytical projections** (`evidence_type`: `"measured"` vs `"analytical"`):

- **Measured GPUs (5 architectures):** NVIDIA Tesla T4 (`sm_7.5`, 16 GB), NVIDIA GeForce RTX 3090 (`sm_8.6`, 24 GB), NVIDIA L4 (`sm_8.9`, 24 GB), NVIDIA A100-SXM4-40GB (`sm_8.0`, 40 GB), NVIDIA A100-SXM4-80GB (`sm_8.0`, 80 GB).
- **Measured CPUs (4 targets):** AMD Ryzen 7 7700X (AVX-512), Intel Xeon @ 2.20 GHz (8C AVX2), Intel Xeon @ 2.20 GHz (12C AVX-512), AMD EPYC 7B12 (8C AVX2).
- **Verified Models (5 real GGUF architectures):** `Qwen3.5-4B-Q4_K_M`, `Qwen3.5-9B-Q4_K_M`, `Qwen3.5-27B-Q4_K_M`, `Qwen3.5-35B-A3B-Q4_K_M`, `Qwen4-35B-A3B` (`UD-IQ4_XS` & `UD-IQ2_M`).
- **Analytical Projections (explicitly tagged `"analytical"`):** RTX 3090 (4B/27B), 80 GiB H100/A100-class, and 128 GiB Unified-Memory (DGX Spark / Apple Silicon) capacity ceilings derived from verified GGUF header geometry.

---

## Schema Reference

### `aime2025` Columns

| Column | Type | Description |
|---|---|---|
| `trajectory_id` | `string` | Unique identifier (`{problem_id}__{arm_code}__{attempt_idx}`) |
| `problem_id` | `string` | Official problem index (`AIME2025-01` .. `AIME2025-30`) |
| `arm` | `string` | `A1_single_shot`, `A2_flat_multi_attempt`, or `B_minsky_stack_decjz` |
| `attempt_idx` | `int64` | 1-indexed attempt or branch number (`1`, `2`, `3`) |
| `problem_text` | `string` | Verbatim AIME 2025 problem statement |
| `gold_answer` | `int64` | Ground-truth integer answer (`0`–`999`) |
| `extracted_answer` | `int64` (nullable) | Extracted integer answer for this trajectory, or `null` |
| `attempt_correct` | `bool` | Whether `extracted_answer == gold_answer` on this attempt/branch |
| `arm_final_pred` | `int64` (nullable) | Final voted prediction for `(problem_id, arm)` |
| `arm_final_correct` | `bool` | Whether `arm_final_pred == gold_answer` |
| `truncated` | `bool` | Whether trajectory was truncated inside `<think>` (`not closed_think`) |
| `finish_reason` | `string` | Stop reason: `stop`, `length`, or `budget_wrapup` |
| `closed_think` | `bool` | Whether `</think>` was cleanly closed |
| `decjz_wrapup_triggered` | `bool` | Whether the `DECJZ` counter forced deterministic wrap-up |
| `early_exit` | `bool` | Whether the arm exited early after 2-branch consensus |
| `vote_rule` | `string` | Decision rule applied for `(problem_id, arm)` |
| `extract_source` | `string` | Extraction path (`boxed`, `fallback`, `none`, etc.) |
| `prompt_tokens` | `int64` | Newly prefilled tokens for this attempt/branch |
| `context_start_tokens` | `int64` | Active KV sequence position entering decode |
| `gen_tokens` | `int64` | Total tokens emitted in this trajectory |
| `forced_tokens` | `int64` | Deterministically injected wrap-up tokens (`0` GPU decode calls) |
| `gpu_calls` | `int64` | Forward decode GPU calls executed |
| `peak_kv_tokens` | `int64` | Ending/peak KV position reached by this trajectory |
| `arm_peak_kv_tokens` | `int64` | Peak KV position across all attempts/branches of `(problem_id, arm)` |
| `wall_ms` | `float64` | Decode wall time for this trajectory (ms) |
| `arm_wall_ms` | `float64` | Total wall time for `(problem_id, arm)` (ms) |
| `push_ms` | `float64` | Minsky stack `PUSH` snapshot time (ms; `0.0` for A1/A2) |
| `pop_ms` | `float64` | Minsky stack `POP` restore + spill time (ms; `0.0` for A1/A2) |
| `spill_handle` | `int64` (nullable) | Host-RAM spill handle returned on `POP` (Arm B only) |
| `model` | `string` | Model name (`Qwen4-35B-A3B`) |
| `quant` | `string` | Quantization (`UD-IQ4_XS`) |
| `hardware` | `string` | GPU hardware string |
| `raw_transcript` | `string` | Complete unmodified model output text |

### `code_recall` Columns

| Column | Type | Description |
|---|---|---|
| `question_id` | `string` | Question ID (`Q01` .. `Q12`) |
| `arm` | `string` | `A_flat_full_context` or `B_minsky_folded_spill_d2` |
| `phase` | `string` | `live_scan`, `spill_single`, or `spill_cross_file` |
| `question_text` | `string` | Exact question prompt |
| `target_file` | `string` | Target source header(s) (comma-separated for cross-file queries) |
| `target_files` | `list<string>` | List of target header paths |
| `required_spill_load` | `bool` | Whether a `/v1/minsky/spill/load` call was executed |
| `spill_handle` | `string` (nullable) | Spill handle(s) loaded (comma-separated string, or `null`) |
| `spill_handles_loaded` | `list<int64>` | List of integer spill handles loaded |
| `gold_answer` | `string` | Ground-truth answer string |
| `extracted_answer` | `string` | Extracted JSON `answer` field |
| `valid_json` | `bool` | Whether output passed strict JSON parsing |
| `correct` | `bool` | Exact match against accepted gold answers |
| `peak_kv_tokens` | `int64` | KV position at end of this question |
| `arm_peak_kv_tokens` | `int64` | Peak KV position across the entire arm |
| `post_fold_kv_tokens` | `int64` (nullable) | Resting KV tokens after folding (`369` for Arm B, `null` for Arm A) |
| `wall_ms` | `float64` | Per-question wall time (ms) |
| `arm_wall_ms` | `float64` | Total arm wall time (ms) |
| `gen_tokens` | `int64` | Tokens emitted |
| `forced_tokens` | `int64` | Jump-forward forced JSON schema tokens (`0` GPU calls) |
| `gpu_calls` | `int64` | GPU forward decode calls executed |
| `model` / `quant` / `hardware` | `string` | Evaluation model, quant, and GPU |
| `raw_response` | `string` | Complete raw JSON response text |

### `hardware_matrix` Columns

| Column | Type | Description |
|---|---|---|
| `hardware` | `string` | GPU or CPU target name |
| `device_type` | `string` | `gpu` or `cpu` |
| `arch` | `string` | CUDA SM (`sm_75`, `sm_80`, `sm_86`, `sm_89`) or CPU SIMD / analytical tag |
| `model` | `string` | GGUF model & quantization label |
| `ctx_cap` | `int64` (nullable) | Configured active KV context cap |
| `evidence_type` | `string` | `measured` (live hardware execution) or `analytical` (closed-form model) |
| `free_vram_gib` | `float64` (nullable) | Free VRAM post-weight-load (GiB) |
| `flat_128k` | `int64` (nullable) | Max concurrent Flat-128K `F16` KV agents |
| `vram_fp32_slot` / `vram_fp32_slab` | `int64` (nullable) | Max VRAM-resident FP32 GDN snapshots (per-slot `cuMemAlloc` vs contiguous slab) |
| `vram_q8_0_slot` / `vram_q8_0_slab` | `int64` (nullable) | Max VRAM-resident `Q8_0` GDN snapshots (per-slot `cuMemAlloc` vs contiguous slab) |
| `active_4k_f16_q8_0` / `active_4k_q8_q8_0` | `int64` (nullable) | Max simultaneous dedicated-4K-KV (`F16` / `Q8`) + `Q8_0` GDN agents |
| `switch_fp32_ms` / `switch_q8_0_ms` | `float64` (nullable) | Median VRAM `PUSH+POP` round-trip latency (ms) |
| `host_q8_0_ms` | `float64` (nullable) | Median Host-RAM `Q8_0` round-trip latency (GPU↔Host or CPU-only, ms) |
| `oracle_diff_bytes` | `int64` (nullable) | Bit-exact diff bytes vs CPU reference oracle (`0` = exact match) |
| `memcheck_errors` | `int64` (nullable) | `compute-sanitizer --tool memcheck` error count (`0` = clean) |
| `source_receipt` | `string` | Exact path to the archived raw JSON or log receipt |
| `notes` | `string` | Additional hardware caveats, speeds, or pass/timeout notes |

---

## Provenance, Pre-Registration & Ethical Notes

- **Pre-Registration Integrity:** Experimental hypotheses, thresholds, paired interleaving schedules, and evaluation extractors were frozen prior to GPU runs (`receipts/PREREG.md`, SHA-256 `1e62ad0c890acb9ffc5dc7ef1d17cfc7b92b18cbe6ef24bf57f19a96eb9532aa`).
- **Eval-Only Hygiene:** The 30 AIME 2025 problems (`receipts/aime2025_problems.json`, internal `dataset_sha256` `9d3360ed5cde280192cbd7666e2c740478a59371a80e098d247b7f29445b85c7`, file SHA-256 `e5e868c19621db6fe09c1c68b77679a55b858e218108422f7402718394d7eadf`) were treated as strictly eval-only (no prompt tuning, training, or model selection on answers).
- **Independent Verification:** All 194 AIME transcripts and 24 Code Recall transcripts were independently re-graded (`0` extractor bugs); all dataset files are checksummed in `SHA256SUMS.txt`.
- **Ethical & Safety Notes:** This dataset contains only mathematical competition problem transcripts, open-source C/CUDA header inspection Q&A, and hardware performance telemetry. No personally identifiable information (PII), private user data, or credentials are present.

## Citation

```bibtex
@misc{adeniran2026minsky,
  title  = {The Minsky Register Runtime: Call-Stack Rollback, Compressed Recurrent Snapshots, and Deterministic Counter-Guarded Decoding for Hybrid Transformer--SSM Inference},
  author = {Adeniran, Femi},
  year   = {2026},
  note   = {OmenWorks / Eureka Engine. Standalone code, receipts, and trajectory dataset.},
  url    = {https://github.com/phenomenon0/minsky-register-research}
}
```
