# The Minsky Register Runtime

**Call-Stack Rollback, Compressed Recurrent Snapshots, and Deterministic Counter-Guarded Decoding for Hybrid Transformer–SSM Inference**

*Femi Adeniran · OmenWorks · Eureka Engine*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

---

## Overview

Long-horizon reasoning and multi-branch agent workflows exhaust GPU memory when executed on a flat, append-only KV cache. On hybrid Transformer–SSM architectures (such as **Qwen3.5** and **Qwen4**, which interleave linear-time Gated DeltaNet recurrent layers with full-attention layers), naive suffix truncation invalidates recurrent state unless the recurrent state is checkpointed alongside the KV sequence pointer.

The **Minsky Register Runtime** adds four lightweight, zero-dependency systems primitives to hybrid LLM inference:

1. **LIFO Call-Stack Rollback (`PUSH`/`POP`):** Suffix-only KV rollback preserves exact RoPE positional invariance while checkpointing Gated DeltaNet (`S_t`, `conv`) recurrent states for bit-exact continuation (`0.0` max abs logit diff under FP32).
2. **`Q8_0` & `FP16` Compressed Recurrent Snapshots:** Block-32 `Q8_0` quantization compresses GDN frames by `3.51×–3.61×` (`18.32 MiB` on `Qwen4-35B-A3B`, `14.25 MiB` on `Qwen3.5-9B`, `42.00 MiB` on `Qwen3.5-27B`) and **accelerates** VRAM switching by `1.83×–2.25×` on memory-bandwidth-bound GPUs (`0.200–0.313 ms` per round-trip), enabling hundreds to thousands of VRAM-resident instant-switch branches per GPU.
3. **Host-RAM Spill-on-Pop Recovery:** Popped scratch branches are archived losslessly to a Host-RAM arena under exact integer handles stored in registers, allowing on-demand recall (`LOAD`) without keeping dead branches in active VRAM KV.
4. **32-Register Deterministic Control Plane & Counter-Guarded Jump-Forward (`DECJZ`):** Integer counters (`INC`, `DECJZ`, `ADD`, `SUB`, `CMP`, `EMIT_INT`) enforce exact token budgets (preventing `<think>` truncation deaths via deterministic wrap-up) and force schema boilerplate in `0` GPU decode calls.

---

## Headline Empirical Results

Every number below is extracted directly from the frozen raw receipts under [`receipts/`](receipts/) (pre-registration SHA-256: `1e62ad0c890acb9ffc5dc7ef1d17cfc7b92b18cbe6ef24bf57f19a96eb9532aa`).

| Benchmark / Verification Gate | Hardware & Model | Baseline (Flat) | Minsky Register Runtime | Key Delta | Raw Receipt |
|---|---|---:|---:|---|---|
| **128K Long-Horizon Sweep** *(5-round AB/BA, `f16` KV)* | RTX 3090 · `Qwen4-35B-A3B` (`UD-IQ2_M`) | `126,775` KV (`3,249.9 MiB`), `29.7 tok/s` late | **`4,262` KV (`173.5 MiB`), `205.9 tok/s` late** | **`29.75×` KV cut** (`-94.7%` VRAM), **`2.41×`** (`+140.57%`) wall, **`6.93×`** late `tok/s`, `-41.59%` GPU calls | [`receipts/kv_sweep_receipt.json`](receipts/kv_sweep_receipt.json) |
| **Official AIME 2025** *(30 problems, 194 trajectories, `T=0`)* | RTX 3090 · `Qwen4-35B-A3B` (`UD-IQ4_XS`) | A1: `10/30` (`18/30` trunc)<br>A2: `15/30` (`53/85` trunc, `6,357` KV, `883.6 s`) | **B: `16/30` (`0/79` trunc, `2,256` KV, `726.2 s`)** | **`+20.0 pp` vs A1** (McNemar `p=0.03125`), **`2.82×` KV cut**, **`-17.81%` wall**, `25.03 ms` total push+pop | [`receipts/aime2025_receipt.json`](receipts/aime2025_receipt.json) |
| **Multi-File Codebase Recall** *(12 cross-file questions)* | RTX 3090 · `Qwen4-35B-A3B` (`UD-IQ4_XS`) | `12/12`, `17,364` KV, `111` calls, `6.97 s` | **`12/12`, `7,336` peak / `369` resting KV, `75` calls** | **`47.06×` resting KV cut**, `-32.43%` GPU calls, `Q05` spill causality proved *(honest `+55.4%` wall across 12 forced reloads)* | [`receipts/code_recall_receipt.json`](receipts/code_recall_receipt.json) |
| **Live `cuMemAlloc` Concurrency (`Q8_0`)** *(0 OOM, 0 diff bytes)* | **Tesla T4 (16 GB)** · `Qwen3.5-4B` / `9B`<br>**RTX 3090 (24 GB)** · `Qwen3.5-9B` / `Qwen4-35B`<br>**A100-40GB** · `Qwen3.5-4B` / `9B` / `27B` / `Qwen4-35B`<br>**A100-80GB** · `Qwen3.5-4B/9B` / `27B` / `35B-A3B` / `Qwen4-35B` | Flat-128K:<br>`2` / `2`<br>`3` / `0–2`<br>`8` / `8` / `2` / `5`<br>`18` / `7` / `22` / `17`* | **`VRAM-Q8_0` (Slot / Slab) & Switch:**<br>`703/789` (`0.728 ms`) · `520/584` (`0.733 ms`)<br>`973/1,093` (`0.225 ms`) · `85/99` (`0.310 ms`)<br>`2,262/2,540` (`0.206 ms`) · `2,079/2,334` · `522/522` · `958/1,045` (`0.252 ms`)<br>`4,096+` (`0.200 ms`) · `1,491` (`0.539 ms`) · `3,240` (`0.245 ms`) · `2,993` | **`147×–394×`** VRAM-resident branches vs Flat-128K; `14–254` dedicated-4K-KV (`F16`) / up to `440` (`Q8`) active agents | [`receipts/cloud_matrix/`](receipts/cloud_matrix/), [`receipts/medium_9b_scaling_receipt.json`](receipts/medium_9b_scaling_receipt.json) |
| **Standalone C11 Runtime & Sanitizers** *(Zero GPU required)* | Ryzen 7 7700X, Xeon AVX2/AVX-512, EPYC 7B12 | — | **`3,203 + 1,200 = 4,403/4,403` PASS** | `0` warnings (`-Wall -Wextra -Werror`), `0` ASan/UBSan/Valgrind leaks, `0` `compute-sanitizer` memcheck errors across 5 GPUs | [`include/`](include/), [`tests/`](tests/) |

*\*`17` is the closed-form analytical Flat-128K baseline on `59.05 GiB` free VRAM (`medium_9b_scaling_receipt.json`); live A100-80GB probe measured `2,993` live `Q8_0` slots and passed `--minsky-test-d1 --exact` (`rc=0`).*

---

## Quickstart (Zero GPU Required)

All C11 runtime primitives, unit tests, sanitizer gates, and HuggingFace dataset verifiers run out of the box on any Linux machine with GCC or Clang and Python 3:

```bash
# 1. Build & run all 4,403 standalone C11 register-VM & jump-forward unit checks
make test

# 2. Run Clang AddressSanitizer + UndefinedBehaviorSanitizer with leak detection
make sanitize

# 3. Verify HuggingFace JSONL dataset schemas, exact benchmark scores & SHA-256 sums
make verify-dataset

# 4. (Optional) Regenerate hf_dataset/data/*.jsonl deterministically from receipts/
make export-dataset && make verify-dataset
```

Build artifacts default to `/tmp/minsky-research-build` (`BUILD_DIR=/tmp/minsky-research-build`) so the source tree stays clean.

---

## Repository Structure

| Path | Description |
|---|---|
| [`include/`](include/) | Standalone, zero-dependency C11 headers: `llb_minsky_reg.h` (32-register VM, LIFO metadata stack, Host-RAM spill arena), `llb_minsky_jump.h` (counter-guarded jump-forward & `DECJZ` wrap-up planner), `llb_minsky_sys1.h` (system/runtime integration header). |
| [`tests/`](tests/) | `test_minsky_reg.c` (`3,203` checks), `test_minsky_jump.c` (`1,200` checks), and `test_minsky_http.py` (`T1–T9` native `/v1/minsky/*` HTTP API & isolation test suite). |
| [`benchmarks/`](benchmarks/) | Evaluation harnesses for official AIME 2025 (`eval_aime2025.py`), multi-file Codebase Recall (`eval_code_recall.py`), and `Qwen3.5-9B` / cross-scale CUDA silicon probing (`probe_qwen35_9b.py`). |
| [`hf_dataset/`](hf_dataset/) | **HuggingFace-ready dataset package** (`phenomenon0/minsky-register-trajectories`): `README.md` Dataset Card with YAML frontmatter, `SHA256SUMS.txt`, and 3 verified JSONL splits (`aime2025_trajectories.jsonl`, `code_recall_trajectories.jsonl`, `hardware_matrix.jsonl`). |
| [`scripts/`](scripts/) | Deterministic dataset exporter (`export_hf_dataset.py`) and independent schema/metric/checksum verifier (`verify_hf_dataset.py`). |
| [`receipts/`](receipts/) | Complete frozen raw JSON/log receipts, `PREREG.md` + `PREREG.sha256`, `VERIFICATION_REPORT.md`, `LEDGER.md`, and `cloud_matrix/` (Tesla T4, L4, A100-40GB, A100-80GB, Xeon AVX2/AVX-512, EPYC 7B12). |
| [`blog/`](blog/) | Readable plain-English technical blog (`blog/minsky_register_blog.md` & standalone interactive `blog/index.html` with 8 zero-spaghetti SVG schematics). |
| [`paper/`](paper/) | Formal academic paper (`minsky_register_runtime.tex`, compiled `minsky_register_runtime.pdf`, and Markdown mirror `MINSKY_REGISTER_PAPER_FORMAL.md`). |
| [`PUBLISH_CHECKLIST.md`](PUBLISH_CHECKLIST.md) | Staged release runbook for GitHub, HuggingFace Hub, and arXiv *(draft-first — run only after final owner sign-off)*. |

---

## Honest Scope & Boundaries

- **Residency vs. Simultaneous Active Batching:** `VRAM-Q8_0` slot/slab counts (`99` on RTX 3090 35B, `1,093` on RTX 3090 9B, `2,334` on A100-40GB 9B, `4,096+` on A100-80GB) measure **VRAM-resident instant-switch branches** (`0.20–0.73 ms` context switch), not simultaneous per-step batched decode. Simultaneous active-KV counts (`14`–`440` dedicated-4K-KV agents) are reported side by side in every table and in `hardware_matrix.jsonl`.
- **Short-Context Crossover:** FP32 snapshots (`64.25 MiB` on `Qwen4-35B`) break even against flat `f16` KV at `~2.5K–4.1K` tokens; `Q8_0` lowers the crossover to `~456` tokens on `Qwen3.5-9B` and `~715` tokens on `Qwen4-35B`.
- **LIFO Discipline & Reload Tradeoff:** Suffix-only rollback requires LIFO scoping; workloads that fold a small corpus and immediately trigger frequent cold spill reloads pay re-prefill latency (`+55.4%` wall in Code Recall across 12 forced reloads) in exchange for `47.06×` lower resting KV.
- **MoE `Q8_0` Sensitivity & Portability:** `Q8_0` preserves `32/32` greedy tokens on `Qwen4-35B` but exhibits elevated logit KL on dense-prefix MoE routing (`step0_kl = 2.59e-3`), and Turing `sm_7.5` GPUs use scalar `cvt.rn.f16.f32` fallback for snapshot pack/unpack while full `Qwen4` fused inference kernels target `sm_80+`.

---

## Citation

```bibtex
@misc{adeniran2026minsky,
  title  = {The Minsky Register Runtime: Call-Stack Memory, Compressed Recurrent Snapshots, and Counter-Guarded Jump-Forward Decoding for Hybrid LLM Agents},
  author = {Adeniran, Femi},
  year   = {2026},
  note   = {OmenWorks / Eureka Engine. Standalone C11 runtime, archived verification receipts, and trajectory dataset.},
  url    = {https://github.com/phenomenon0/minsky-register-research}
}
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
