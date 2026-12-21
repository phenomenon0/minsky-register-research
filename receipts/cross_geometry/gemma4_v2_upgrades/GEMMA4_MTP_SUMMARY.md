# Gemma-4 26B-A4B Upgrade #3: 4-Layer KV-Borrowing MTP Drafter

**Google's official `gemma-4-26B-A4B-it-assistant` wired natively into CUDA with `0 B` extra KV, CUDA-Graph batched verify, and `1.53 µs` rollback.**

---

## Highest-Level Facts (Single RTX 3090, `fold=1`, `q8_all`)

### 1. Throughput (`1.80×–2.31×` over `141.1 tok/s` Plain `M=1`)
> Quantizing assistant weights to `q8_all` (`425.3 MiB`) cuts draft latency `44.5%` with `0.00%` acceptance loss vs `800.5 MiB` BF16.

- **Overall (`K=4`):** **`254.1 tok/s`** (`1.80×`, `72.0%` accept, `3.88` tok/round).
- **Per-Domain Peaks:** **`326.9 tok/s`** Math (`K=6`), **`311.7 tok/s`** JSON (`K=4`), **`243.9 tok/s`** Code (`K=5`), **`204.8 tok/s`** Prose (`K=3`).

### 2. Zero Extra KV & `1.53 µs` Rollback
> Assistant `L0–L2` attend directly into live target `L28` SWA ring; `L3` attends into live target `L29` folded Global KV.

- **Extra KV VRAM:** **`0 B`**.
- **CUDA Graphs:** `draft_graph[K]` (`0.72 ms/step`) + `verify_graph[K+1]` (`12.18 ms`, `~698 GB/s` RTX 3090 bandwidth).
- **Rollback:** `g4_minsky_set_device_state` rewinds rejected tokens in **`1.53 µs/op`** (`0 B` copied).

### 3. Parity, Safety & Source Code
- **Bit-Exact (`--exact`):** **`512/512`** across Code, Math, JSON, Prose (`0` mismatches, `0` `compute-sanitizer` errors).
- **Honest `--fast` Note:** `128/128` Math & JSON; `1` synonymous near-tie on Code (`' order'` vs `' access'`); Prose tracks `--exact` (`30/128`) slightly closer than plain `--fast` (`26/128`).
- **Standalone CUDA Files (`0` edits to `llb_gemma4.{h,cuh}`):** [`llb_gemma4_mtp.cuh`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/host/llb_gemma4_mtp.cuh) · [`llb_gemma4_mtp.h`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/host/llb_gemma4_mtp.h) · [`gemma4_mtp_bench.c`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/tests/gemma4_mtp_bench.c)
- **Raw Receipts:** [`gemma4_mtp_receipt.json`](gemma4_mtp_receipt.json) · [`compute_sanitizer_mtp.log`](compute_sanitizer_mtp.log)

---

## Benchmarks & Verification Details

<details>
<summary><b>1 · Per-Domain Throughput & Speculative Depth Sweep (3 Interleaved Rounds)</b></summary>

### Per-Domain Breakdown (`K=4` Best Overall + Per-Domain Peak `K`)

| Domain | Plain `M=1` | MTP `K=4` (`Speedup`) | `K=4` Acc | `K=4` Emit/Rnd | Per-Domain Peak (`K`) |
|---|---:|---:|---:|---:|---:|
| **JSON** | `141.22` | **`311.66` (`2.21×`)** | `94.4%` | `4.78` | **`311.66 tok/s` (`2.21×` @ `K=4`)** |
| **Math** | `141.27` | **`302.08` (`2.14×`)** | `90.2%` | `4.61` | **`326.86 tok/s` (`2.31×` @ `K=6`, `6.29` emit/rnd)** |
| **Code** | `140.87` | **`241.60` (`1.71×`)** | `66.4%` | `3.66` | **`243.88 tok/s` (`1.73×` @ `K=5`, `4.13` emit/rnd)** |
| **Prose** | `141.57` | **`197.48` (`1.39×`)** | `50.6%` | `3.02` | **`204.77 tok/s` (`1.45×` @ `K=3`, `2.72` emit/rnd)** |

### Speculative Depth Sweep (`K ∈ {2, 3, 4, 5, 6}`)

| `K` | Median `tok/s` | Speedup | Acc % | Emit/Rnd | Draft `ms` | Verify `ms` | Round `ms` | Rollback |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain | `141.11` | `1.00×` | — | `1.00` | — | `7.09` | `7.09` | — |
| `K=2` | `226.38` | `1.60×` | `84.5%` | `2.69` | `1.32` | `10.42` | `11.89` | `1.53 µs` |
| `K=3` | `249.02` | `1.76×` | `76.8%` | `3.30` | `1.98` | `11.08` | `13.26` | `1.53 µs` |
| **`K=4`** | **`254.14`** | **`1.80×`** | **`72.0%`** | **`3.88`** | **`2.89`** | **`12.18`** | **`15.26`** | **`1.53 µs`** |
| `K=5` | `249.54` | `1.77×` | `65.3%` | `4.26` | `3.55` | `13.40` | `17.10` | `1.53 µs` |
| `K=6` | `241.38` | `1.71×` | `60.8%` | `4.65` | `4.22` | `14.88` | `19.24` | `1.53 µs` |

</details>

<details>
<summary><b>2 · Convention Probe & Quantization Ablation (BF16 vs q8_lm vs q8_all)</b></summary>

Locked convention: **`post_output_norm` (`rt->d_x_norm`) + `pos_q = rt->pos - 1`** (`advance_draft_positions = False`).

| Hidden Source | `pos_q` | Acceptance Rate | Mean Emitted / Rnd |
|---|---|---:|---:|
| **`post_output_norm`** | **`rt->pos - 1`** | **63.4% (71/112)** | **3.54** |
| `post_output_norm` | `rt->pos` | 63.4% (71/112) | 3.54 |
| `pre_output_norm` | `rt->pos - 1` | 56.9% (66/116) | 3.28 |
| `pre_output_norm` | `rt->pos` | 51.6% (64/124) | 3.06 |
| `ZEROS` (neg. control) | `rt->pos - 1` | 47.0% (62/132) | 2.88 |

| Quant Mode | VRAM | Draft `ms` (`ms/step`) | Code / Math / JSON / Prose Acc | Code / Math / JSON / Prose `tok/s` |
|---|---:|---:|---|---|
| `bf16` | `800.5 MiB` | `5.21` (`1.30`) | `63.4 / 91.7 / 92.9 / 49.2%` | `200.4 / 261.1 / 264.5 / 167.8` |
| `q8_lm` | `560.5 MiB` | `3.50` (`0.87`) | `63.4 / 91.7 / 92.9 / 49.2%` | `220.8 / 290.7 / 291.7 / 184.6` |
| **`q8_all`** | **`425.3 MiB`** | **`2.89` (`0.72`)** | **`63.4 / 91.7 / 92.9 / 49.2%`** | **`230.1 / 301.6 / 304.2 / 192.1`** |

</details>

<details>
<summary><b>3 · Verification Gates & Frozen SHA-256 Digests</b></summary>

| Gate | Scope | Result |
|---|---|---|
| **Clang-21 & GCC-15** | `-std=c11 -D_GNU_SOURCE -O3 -Wall -Wextra -Werror` | **PASS (`0` warnings)** |
| **Compute-Sanitizer** | `compute-sanitizer --tool memcheck`, `graph=(d=1,v=1)` | **PASS (`0` errors)** |
| **Exact Parity** | `4` domains × `128` tokens (`--exact`, `K=4`, `fold=1`) | **PASS (`512/512`, `0` mismatches)** |
| **Zero Extra KV** | Shared target `L28` + `L29` KV views | **PASS (`extra_kv_bytes = 0`)** |

| Artifact | SHA-256 |
|---|---|
| [`host/llb_gemma4_mtp.cuh`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/host/llb_gemma4_mtp.cuh) | `031cb7e2b9f4da7aa7a408d99a6d131843c2f7ae6ae0b88c4832910d50d8ce49` |
| [`host/llb_gemma4_mtp.h`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/host/llb_gemma4_mtp.h) | `f3cfcc23855a84ad4ea786c4387454e9614762de3bb7fd26392f6960fdd0183b` |
| [`tests/gemma4_mtp_bench.c`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/tests/gemma4_mtp_bench.c) | `006124187f70609f9b1ccf06730103538685b1643d89ad2a2c8933e878d7f07c` |
| [`gemma4_mtp_receipt.json`](gemma4_mtp_receipt.json) | `3374152289f6c62adbae84c6609ca60eac1b3489bbd3107c4fc960359d01eb4d` |
| [`compute_sanitizer_mtp.log`](compute_sanitizer_mtp.log) | `348c71555faf1201459e6ca5e3cfe5dbea84416b665d7c812b553a3959436df9` |
| `google/gemma-4-26B-A4B-it-assistant` (`model.safetensors`) | `006c8713b29b046e296c0f0b7c524aa9264ae07ae8b0c3888b9bc062242297ff` |

</details>
