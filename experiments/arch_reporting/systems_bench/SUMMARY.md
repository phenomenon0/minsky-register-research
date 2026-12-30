# Matched RTX 3090 Systems-Physics Benchmark: Default Flat vs Minsky Scoped Frames

- **Generated (UTC):** `2026-12-20T20:47:22.028840+00:00`
- **GPU:** `NVIDIA GeForce RTX 3090` (`24121.19 MiB`)
- **Workload:** Identical 10-subtask long-horizon diagnostic sequence inside `ctx=12288` (`96` decode tokens/subtask; `10,075` logical tokens on Gemma-4 / `9,227` on Qwen3.5; Minsky `POP`s each transient subtask frame and commits only a structured return capsule averaging `76.1` tokens on Gemma-4 / `69.4` tokens on Qwen3.5).
- **Snapshot Format Note (Qwen3.5-9B):** Measured in uniform **`Q8_0`** (`14.25 MiB` = `14,942,208 B` = `24 × [544 KiB Q8_0 GDN S + 64 KiB FP16 Conv b]`), matching v1's `Q8_0` CUDA slab; distinct from BF16 Gate-0 `HYBRID_Q8` (`17.062 MiB`, first 6 GDN layers pinned FP16).
- **SWA Ring Note (Gemma-4 26B):** Logical sliding window `W=1024` occupies `200.00 MiB` (`25 × 1024 × 8 × 256 × 2 × 2 B`), while the live CUDA zero-copy rollback ring (`swa_kv_cap=2048`) allocates **`400.00 MiB`**; both logical (`W=1024`) and allocated (`C=2048`) figures are reported explicitly below.
- **Receipt JSON:** [`matched_systems_receipt.json`](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json)
- **Qwen3.5-9B Compute-Sanitizer Log:** [`compute_sanitizer_qwen35_session.log`](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/compute_sanitizer_qwen35_session.log)
- **Cross-Referenced Receipts:**
  - Gemma-4 26B CUDA E2E Qualification: [`eureka_26b_cuda_e2e_qual_receipt.json`](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json)
  - v1 128K Context Cap Sweep: [`context_cap_sweep_v3_128k_receipt.json`](file:///home/omen/minsky-register-research/experiments/layer12_dense_rlvr/receipts/context_cap_sweep_v3_128k_receipt.json)

## 1. Matched Side-by-Side RTX 3090 Comparison (10 Subtasks, `ctx=12288`)

| Metric | Gemma-4 26B Default Flat (`fold=0`) | Gemma-4 26B Minsky (`fold=1` + POP) | Qwen3.5-9B Default Flat | Qwen3.5-9B Minsky (`Q8_0` 14.25 MiB + POP) |
| :--- | ---: | ---: | ---: | ---: |
| **Architecture** | 25 SWA + 5 Global (MoE Q4_K_XL) | 25 SWA + 5 Global Folded (`K=V`) | 24 GDN + 8 Full (Dense Q4_K_M) | 24 GDN (`Q8_0` S + `FP16` Conv, `14.25 MiB`) + 8 Full (`0 B` KV copy) |
| **Total Logical Tokens** | 10,075 | 10,021 | 9,227 | 9,191 |
| **Peak Physical KV `pos`** | **10,075** | **1,765** (5.71x smaller) | **9,227** | **1,622** (5.69x smaller) |
| **Final Physical KV `pos`** | 10,075 | 839 | 9,227 | 773 |
| **Active Full/Global KV @ Peak (MiB)** | 196.78 MiB | **17.24 MiB** (11.42x) | 288.34 MiB | **50.69 MiB** (5.69x) |
| **Total Active State @ Peak (MiB)** | 596.78 alloc (`C=2048`) / 396.78 log (`W=1024`) | 417.24 alloc / 217.24 log | 339.34 MiB | **64.94 MiB** (5.23x) |
| **Early Decode `tok/s` (Subtasks 1–3)** | 136.74 | 133.07 | 111.11 | 112.77 |
| **Late-Stage Decode `tok/s` (Subtasks 8–10)** | 126.89 | **134.46** (1.06x) | 106.63 | **112.54** (1.06x) |
| **Total End-to-End Wall Time (s)** | 19.11 s | **19.66 s** (0.97x; incl. 761 capsule prefill toks) | 11.95 s | **11.64 s** (1.03x; incl. 694 capsule prefill toks) |
| **Median `PUSH` Latency (µs)** | — | 22.62 µs (p95 220.94) | — | 132.79 µs (p95 362.42) |
| **Median `POP` Latency (µs)** | — | **19.97 µs** (p95 218.87) | — | **101.77 µs** (p95 107.34) |
| **Rollback Fidelity (Greedy-16 Replay)** | — | **16/16** (`0.0` drift) | — | **16/16** (`Q8_0`), **16/16** (`FP32` bit-exact) |
| **Live RTX 3090 Free VRAM (MiB)** | 5606.12 MiB | 5733.38 MiB | 16622.19 MiB | 16742.25 MiB |

## 2. Concurrent Warm-Frame Capacity on 24 GB RTX 3090 (Live `cuMemGetInfo` Grounded)

| Capacity Regime | Gemma-4 26B (`Q4_K_XL`, `~6.25 GiB` KV pool) — Allocated `C=2048` / Logical `W=1024` | Qwen3.5-9B (`Q4_K_M`, `~16.9 GiB` KV+GDN pool) |
| :--- | ---: | ---: |
| **Flat `128K` Full Sessions** | **2** (`2,960 MiB` alloc) / **2** (`2,760 MiB` log) | **4** (`4,147 MiB`/session) |
| **Flat `ctx=12288` Sessions** | **9** (`640 MiB` alloc) / **14** (`440 MiB` log) | **39** (`435 MiB`/session) |
| **Minsky Folded `ctx=12288` / `128K` Sessions** | **12** (`520 MiB`) / **3** (`1,680 MiB`) alloc; **19** (`320 MiB`) / **4** (`1,480 MiB`) log | — |
| **Flat Active-Peak-Pos Frames** | **10** (`596.8 MiB` alloc) / **15** (`396.8 MiB` log) | **50** (`339.3 MiB`) |
| **Minsky Scoped Active-Peak-Pos Frames** | **14** (`417.2 MiB` alloc) / **28** (`217.2 MiB` log) | **261** (`64.9 MiB`) |
| **Minsky Shared-Prefix Warm Frames** | **362** from pool / **332** after 1 active session (Global-KV-only @ `17.2 MiB`, assuming transient SWA ring) | **1,174** (`14.25 MiB` `Q8_0` GDN+FP16-Conv slabs + shared prefix KV; `328` in FP32) |

## SUMMARY

- **Gemma-4 26B-A4B (`Q4_K_XL`, RTX 3090):** Over 10 sequential scoped subtasks inside `ctx=12288`, Minsky Folded+Rollback cut peak physical KV `pos` from **10,075** to **1,765** (**5.71x** smaller), shrank active Global KV by **11.42x** (196.78 → 17.24 MiB), improved late-stage decode throughput (subtasks 8–10) from **126.89** to **134.46 tok/s** (**1.06x**), and achieved **19.97 µs** median `POP` with **16/16** (`0.0`-drift) replay (allocated `C=2048` SWA ring = `400 MiB` → `640/520 MiB` at `ctx=12288` fitting `9/12` sessions; logical `W=1024` = `200 MiB` → `440/320 MiB` fitting `14/19` sessions).
- **Qwen3.5-9B (`Q4_K_M`, RTX 3090):** On the exact same 10-subtask workload, Minsky `Q8_0` (`14.25 MiB`/frame = `Q8_0` GDN $S$ + `FP16` Conv $b$, `0 B` Full-Attn KV copy) cut peak physical KV `pos` from **9,227** to **1,622** (**5.69x** smaller), cut active KV+GDN footprint by **5.23x** (339.34 → 64.94 MiB), raised late-stage decode throughput (subtasks 8–10) from **106.63** to **112.54 tok/s** (**1.06x**), and achieved **101.77 µs** median `POP` with **16/16** (`Q8_0`) and **16/16** (`FP32` bit-exact) replay while fitting **1,174** concurrent `Q8_0` warm frames in live RTX 3090 headroom (vs **4** flat 128K sessions).
