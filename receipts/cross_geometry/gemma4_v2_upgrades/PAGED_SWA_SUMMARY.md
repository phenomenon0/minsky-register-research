# Gemma-4 26B-A4B Upgrade #1: `Paged-SWA-CoW` + `128K` Scaling

**Persistent 16-token `FrameRoot` page tables, zero-copy CUDA-Graph branch switching, and cold `Q8_0` compaction on unmodified `Gemma-4 26B-A4B (UD-Q4_K_XL)`.**

---

## Highest-Level Facts (Single RTX 3090, `0` OOM)

### 1. `420` Lossless F16 / `781` Cold `Q8_0` Warm Branches
> Packs 16-token subpages into 64-token coalesced superpages with refcounted Copy-on-Write (`13.125 MiB` F16 or `6.973 MiB` `Q8_0` per `D=64` branch).

- **Concurrency (`cuMemAlloc`, `6,005 MiB` free):** Jumps from `8–11` flat 12K sessions → **`420` F16 (`38×–52×`)** / **`781` `Q8_0` (`71×–98×`)**.
- **Zero-Copy Graph Switch:** **`3.07 µs` GPU p50** (`7.11 µs` wall) with `0 B` KV copied and no CUDA-Graph re-capture.

### 2. `128K` Scaling (`12.1×` Less KV, `1.40×` Faster Wall)
> Expired `W=1024` SWA pages retire via `CUevent`, holding total active VRAM flat at `18.72 GiB` across `4K → 128K`.

- **KV Footprint:** **`245 MiB`** vs `2,961 MiB` flat `f0` (**`12.10×`** less) and **`5,536`** peak `pos` vs `131,072` (**`23.68×`** smaller).
- **Throughput & Wall:** **`114.6 tok/s`** late decode (`1.84×` vs `f0`, `3.05×` vs `f1`); **`181.2 s`** wall vs `252.8 s` (`1.40×` faster).

### 3. Bit-Exactness, Safety & Source Code
- **Zero Drift:** `0.000e+00` max-abs diff across `M=1..512`, depth-4 nested `PUSH`/`POP`, and unaligned `saved_pos=1500` sibling forks (`16/16` AR, `0` leaked pages).
- **Zero Errors:** `0` Clang-21/GCC-15/Analyzer/`cppcheck` warnings, `0 B` spill across `16/16` new kernels, **`0`** `compute-sanitizer` memcheck errors.
- **CUDA Engine:** [`llb_gemma4_paged.h`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/host/llb_gemma4_paged.h) · [`gemma4_paged_bench.c`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/tests/gemma4_paged_bench.c) · [`llb_gemma4.{h,cuh}`](https://github.com/phenomenon0/eureka-engine/tree/feat/gemma4-26b-minsky/host)
- **Raw Receipts:** [`paged_swa_128k_receipt.json`](paged_swa_128k_receipt.json) · [`compute_sanitizer_paged.log`](compute_sanitizer_paged.log)

---

## Benchmarks & Verification Details

<details>
<summary><b>1 · Live RTX 3090 cuMemAlloc Concurrency Probe (6,005 MiB Free, 0 OOM)</b></summary>

| Configuration | Footprint | Live Count | vs 12K Flat (`f1` / `f0`) | Measured Latency / Parity |
|---|---:|---:|---:|---|
| Flat `12K` (`fold=0`, `C=2048` + 12K glob) | `640.0 MiB` | `8` | `0.73×` / `1.00×` | Baseline dual-KV session |
| Flat `12K` (`fold=1`, `C=2048` + 12K glob) | `520.0 MiB` | `11` | `1.00×` / `1.38×` | Baseline folded session |
| **`Paged-SWA-CoW` `D=64` Lossless F16** | **`13.125 MiB`** | **`420`** | **`38.2×` / `52.5×`** | **`3.07 µs` GPU / `7.11 µs` wall** (`10k` switches) |
| **`Paged-SWA-CoW` `D=64` Cold `Q8_0`** | **`6.973 MiB`** | **`781`** | **`71.0×` / `97.6×`** | **`108.5 µs`** pack+unpack RT (`0/0` oracle diffs) |

</details>

<details>
<summary><b>2 · Live 4K → 128K Interleaved AB/BA Scaling Sweep (R=5 for 4K..64K, R=3 for 128K)</b></summary>

| Horizon (`R`) | Arm | Peak `pos` | KV VRAM | Active VRAM | Late `tok/s` (p50 ± IQR) | Wall `s` (p50 ± IQR) |
|---|---|---:|---:|---:|---:|---:|
| **`4K`** (`5`) | Flat `f0` / `f1` | `4,096` | `481` / `441 MiB` | `18,616` / `18,566` | `125.0` / `121.0` | `5.91` / `5.92` |
| | **Minsky Paged+POP** | **`1,568`** | **`125 MiB`** | `18,777` | `122.5 ± 0.5` | `5.99 ± 0.01` |
| **`16K`** (`5`) | Flat `f0` / `f1` | `16,384` | `721` / `561 MiB` | `18,836` / `18,666` | `114.9` / `99.4` | `23.39` / `23.47` |
| | **Minsky Paged+POP** | **`1,952`** | **`203 MiB`** | `18,757` | **`121.3 ± 0.4`** | **`22.65 ± 0.04`** |
| **`32K`** (`5`) | Flat `f0` / `f1` | `32,768` | `1,041` / `721 MiB` | `19,162` / `18,804` | `101.3` / `80.3` | `48.81` / `49.05` |
| | **Minsky Paged+POP** | **`2,464`** | **`215 MiB`** | `18,777` | **`119.9 ± 0.3`** | **`45.01 ± 0.01`** |
| **`64K`** (`5`) | Flat `f0` / `f1` | `65,536` | `1,681` / `1,041 MiB` | `19,816` / `19,166` | `83.0` / `58.7` | `106.99` / `107.41` |
| | **Minsky Paged+POP** | **`3,488`** | **`225 MiB`** | `18,777` | **`118.9 ± 0.7`** | **`90.02 ± 0.11`** |
| **`128K`** (`3`) | Flat `f0` / `f1` | `131,072` | `2,961` / `1,681 MiB` | `21,127` / `19,822` | `62.1` / `37.6` | `252.76` / `253.57` |
| | **Minsky Paged+POP** | **`5,536`** | **`245 MiB`** | **`18,723`** | **`114.6 ± 0.3`** | **`181.20 ± 6.06`** |

*`100%` output validity, `100%` cross-round determinism, `0` OOM across all arms.*

</details>

<details>
<summary><b>3 · All 11 Verification Gates & SHA-256 Digests</b></summary>

| Gate | Result |
|---|---|
| **Clang-21 / GCC-15 / Analyzer / `cppcheck`** | **PASS — `0` warnings** (`-Wall -Wextra -Werror`) |
| **Register Spill (`nvcc --ptxas-options=-v`)** | **PASS — `16/16` new kernels = `0 B` stack / `0 B` spill** |
| **CUDA `compute-sanitizer --tool memcheck`** | **PASS — `ERROR SUMMARY: 0 errors`** (`pos=1041`, `q8_diffs=0/0`) |
| **Prefill `M=1,7,16,64,512` & Decode past `W=1024`** | **PASS — `0.000e+00` max-abs diff**, `0.0` KL |
| **Depth-4 Nested `PUSH(1500) → 6300 → POP×4`** | **PASS — `0.000e+00` diff**, `0` leaked pages, `0 B` copied |
| **Unaligned `1500` Sibling CoW Forks + AR Replay** | **PASS — `0.000e+00`** on `forkA`/`forkB`/`parent`, `16/16` AR |
| **Cold `Q8_0` IEEE-754 CPU Oracle** | **PASS — `0 / 7,311,360 B` pack, `0 / 13,762,560 B` unpack diffs** |

| Artifact | SHA-256 |
|---|---|
| [`host/llb_gemma4_paged.h`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/host/llb_gemma4_paged.h) | `957d6fce35f4d231285d2d958e7355e01018aa04e8ef2eaed41c1703642d18af` |
| [`tests/gemma4_paged_bench.c`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/tests/gemma4_paged_bench.c) | `d766cf6ce71f1a4c10f4fd2a01948d1bdaa73e0a1b9c7aa9254d3d06053d0b6a` |
| [`host/llb_gemma4.h`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/host/llb_gemma4.h) | `e51eebc7ade64aa9c3af5758f300b9ce22ce301b5e59b90f9a957d4b71415210` |
| [`host/llb_gemma4.cuh`](https://github.com/phenomenon0/eureka-engine/blob/feat/gemma4-26b-minsky/host/llb_gemma4.cuh) | `b6e88c2025ea1c87a3c63c03e00c5dee8cc382326d870a71d8274106e1941451` |
| [`paged_swa_128k_receipt.json`](paged_swa_128k_receipt.json) | `307b7e39b07ac3b64b81e583b3aa24d76814b842de15e6c526b386780f0fd64b` |
| [`compute_sanitizer_paged.log`](compute_sanitizer_paged.log) | `9a56cf338811aa71f61689d52d6a795ca3f5b117c59a9114f6d88e1a0c96ebe6` |

</details>
