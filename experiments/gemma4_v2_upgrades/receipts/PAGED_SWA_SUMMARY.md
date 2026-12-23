# Gemma-4 26B-A4B Upgrade #1: Persistent `FrameRoot` `Paged-SWA-CoW` + RTX 3090 Concurrency Probe + `4K -> 128K` Paired Scaling Sweep

- **Model:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`15.91 GiB` VRAM weights, `30` layers = `25` SWA + `5` scalar-folded Global `K=V`, `d_model=2816`, `vocab=262144`, `128` experts top-`8`)
- **Hardware:** NVIDIA GeForce RTX 3090 (`24,121.19 MiB` driver-visible total VRAM; `6,005.25 MiB` free after model + scratch with `skip_flat_kv=1`, `fold=1`, `bp3=0`)
- **Frozen JSON Receipt:** `/home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/receipts/paged_swa_128k_receipt.json`
- **CUDA Sanitizer Log:** `/home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/receipts/compute_sanitizer_paged.log`
- **Source Files (`/home/omen/worktrees/eureka-minsky-register`):**
  - `host/llb_gemma4_paged.h` — Persistent `FrameRoot` page-table allocator, `16`-tok subpage / `64`-tok coalesced superpage extent manager, refcounted CoW, GPU-event deferred reclamation, cold `Q8_0` compaction & IEEE-754 CPU oracle
  - `tests/gemma4_paged_bench.c` — Full correctness parity harness + `compute-sanitizer` smoke + live `cuMemAlloc` concurrency probe + `4K -> 128K` interleaved AB/BA (`ABC/CBA`) scaling benchmark
  - `host/llb_gemma4.h` & `host/llb_gemma4.cuh` — Backward-compatible paged KV dispatch (`G4PagedHook`), 16 zero-spill CUDA kernels (paged SWA/Global write/decode/prefill, Ampere TensorCore scalar-folded Global FlashPrefill `g4_flash_prefill_folded_tc_512[_paged]`, 1-warp zero-copy frame switch, vectorized `uint4` CoW page copy, bit-exact IEEE-754 `Q8_0` pack/unpack)

---

## 1. Architecture & Block Geometry

- **Page Granularity:** `G4_PAGE_TOK = 16` tokens per subpage packed into `64`-token (`4`-subpage) coalesced superpages (eliminates unaligned `saved_pos=1500` partial-page doubling).
  - **SWA `16`-tok page (`25` layers × `2` K+V × `8` kv-heads × `256` dim × `2 B`):** `3,276,800 B` = **`3.125 MiB`**.
  - **Global folded `16`-tok page (`fold=1`, `5` layers × `1` V-only × `2` kv-heads × `512` dim × `2 B`):** `163,840 B` = **`160 KiB`** (`10 KiB/tok`).
  - **`D=64` shared-prefix warm branch (`4` SWA + `4` Global pages):** **`13.125 MiB` lossless F16** or **`6.972656 MiB` (`7,311,360 B`) cold `Q8_0`**.
- **Zero-VMM-Waste GPU Slabs:** SWA slabs = `16` pages (`50.0 MiB` = exact `25 × 2 MiB`); Global slabs = `64` pages (`10.0 MiB` = exact `5 × 2 MiB`); single contiguous GPU page-table arena (`d_pt_arena`) eliminates per-frame 2 MiB CUDA VMM rounding overhead.
- **CUDA-Graph-Compatible Zero-Copy Switching:** Paged B=1 decode kernels read `*d_active_swa_pt_ptr`, `*d_active_glob_pt_ptr`, and `*d_pos` through fixed device pointer slots; `g4_paged_set_active_frame` swaps frames in 1 warp (`0 B` KV copied) without re-capturing CUDA Graphs.
- **SWA Window Expiration (`W=1024`):** `128`-entry SWA logical page ring (`2,048` addressable tokens > `W - 1 + M = 1,535`) preserves `0` overwrite aliasing during `M=512` prefill and retires expired `refcount==0` pages via GPU completion events (`CUevent`) so SWA VRAM stays flat at `200 MiB` (`64` pages) steady-state even at `128K`.

---

## 2. Verification Gates (ALL PASSED)

| Gate | Tool / Scope | Result |
|---|---|---|
| **Compile Gate (Clang-21)** | `clang-21 -O2 -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror` | **PASS — `0` warnings** (+ `test_gemma4_minsky_cuda.c` compat `0` warnings) |
| **Compile Gate (GCC-15)** | `gcc -O2 -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror` | **PASS — `0` warnings** (+ `test_gemma4_minsky_cuda.c` compat `0` warnings) |
| **Static Analysis** | Clang-21 Static Analyzer (`--analyze`) + `cppcheck` | **PASS — `0` warnings** |
| **Register Spill Check** | `nvcc -O3 -arch=sm_86 --ptxas-options=-v` (exact + `--use_fast_math`) | **PASS — `16/16` new kernels = `0 B` stack, `0 B` spill stores/loads** |
| **CUDA Sanitizer Gate** | `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 97` on real `Gemma-4 26B-A4B Q4_K_XL` | **PASS — `ERROR SUMMARY: 0 errors`** (`pos=1041`, `swa_live=65`, `glob_live=66`, `q8_diffs=0/0`) |
| **Parity: Prefill `M=1..512`** | Exact (`M=1, 7, 16, 64, 512`) & Fast-Math TC (`M=512`) vs Flat `C=2048` | **PASS — `0.000e+00` max-abs logit diff**, `0.0` KL, `100%` top-1 |
| **Parity: Decode past `W=1024`** | `pos=1020 -> 1039` (`use_dpos=1` + SWA expiration) vs Flat `C=2048` | **PASS — `0.000e+00` max-abs**, `0.0` KL, `swa_live=64` |
| **Parity: Depth-4 Nested `PUSH/POP`** | `PUSH(1500) -> junk(1200) x 4 (pos=6300) -> POP x 4 (pos=1500)` | **PASS — `0.000e+00` max-abs**, `0 B` copied on PUSH/POP, **`0` leaked SWA/Global pages** |
| **Parity: Unaligned `1500` Sibling Forks** | `forkA(D=64)` vs `forkB(D=64)` (`1500 % 16 = 12`), destroy `forkB`, verify `forkA` & `parent` | **PASS — `0.000e+00` max-abs** on `forkA`, `forkB`, and `parent`; exact `2` CoW tail copies/fork (`3,440,640 B` = 1 SWA + 1 Global page) |
| **Parity: Greedy AR Replay** | `16` steps post-`POP` under B=1 CUDA Graph (`graph_ready=1`) | **PASS — `16/16` exact match (`0` drift)** |
| **Parity: Cold `Q8_0` CPU Oracle** | GPU `pack`/`unpack` on real `D=64` branch KV vs exact IEEE-754 CPU oracle | **PASS — `0 / 7,311,360 B` pack diffs, `0 / 13,762,560 B` unpack diffs** |

---

## 3. Live RTX 3090 `cuMemAlloc` Warm-Branch Concurrency Probe

Measured with `Gemma-4 26B-A4B Q4_K_XL` (`15.91 GiB`) loaded in VRAM (`fold=1`, `6,005.25 MiB` free VRAM, `256.0 MiB` reserve target, **`0` OOM**):

| Configuration | Per-Unit Footprint | Live `cuMemAlloc` Count | Multiplier vs 12K Flat (`f1` / `f0`) | Measured Latency / Verification |
|---|---:|---:|---:|---|
| Flat `400 MiB` `C=2048` SWA-only ring | `400.00 MiB` | `14` | — | Baseline SWA ring only |
| Flat `12K` session (`fold=1`, `C=2048` + 12K global) | `520.00 MiB` | `11` | `1.00×` / `1.38×` | Baseline folded 12K session |
| Flat `12K` session (`fold=0`, `C=2048` + 12K global) | `640.00 MiB` | `8` | `0.73×` / `1.00×` | Baseline dual-KV 12K session |
| **`Paged-SWA-CoW` `D=64` Lossless F16 Warm Branches** | **`13.125 MiB`** | **`420`** *(alloc `5,734.5 MiB`, free `269.25 MiB`)* | **`38.2×` / `52.5×`** | Switch p50: **`3.07 us` GPU** (IQR `0.16 us`), **`7.11 us` wall** (IQR `0.29 us`), `10,000` switches; post-switch CUDA Graph decode **PASS** |
| **`Paged-SWA-CoW` `D=64` Cold `Q8_0` Warm Branches** | **`6.973 MiB`** | **`781`** *(alloc `5,445.6 MiB`, free `255.25 MiB`)* | **`71.0×` / `97.6×`** | Pack p50 **`65.54 us`**, Unpack p50 **`43.01 us`**, Round-trip p50 **`108.54 us`** (IQR `0.26 us`); **`0/0` bit diffs** vs CPU oracle |

*(Note: For the Cold `Q8_0` tail top-off, the final single-branch `6.973 MiB` allocation rounded up to `8 MiB` under CUDA 2 MiB VMM granularity, landing at `255.25 MiB` free vs `256.0 MiB` target with `0` OOM.)*

---

## 4. Live `4K -> 128K` Interleaved AB/BA (`ABC/CBA`) Scaling Sweep

Multi-turn document/repository folding workload (`512` base prompt + `n_mid` turns of `992` doc + `32` note + final `480` doc + `32` late B=1 CUDA-Graph decode = exact logical horizon `L ∈ {4096, 16384, 32768, 65536, 131072}`). Interleaved symmetric ordering (`ABC` on even rounds, `CBA` on odd rounds): **`R = 5` rounds** for `4K..64K`, **`R = 3` rounds** for `128K`. All runs achieved **`100.0%` output validity** and **`100%` cross-round token determinism**; `0` OOM across all arms (`Flat fold=0` reached `21,126.88 MiB` total active VRAM at `128K`, leaving `~2.99 GiB` on RTX 3090).

| Horizon (`R`) | Arm | Peak KV `pos` | KV VRAM (`MiB`) | Active VRAM (`MiB`) | Early Decode `tok/s` (p50 ± IQR) | Late Decode `tok/s` (p50 ± IQR) | Wall Time `s` (p50 ± IQR) | Sync `PUSH` / `POP` p50 (`us`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`4K`** (`5`) | Flat `fold=0` | `4,096` | `481.25` | `18,616.0` | `127.55` ± `0.58` | `125.01` ± `0.34` | `5.91` ± `0.01` | — |
| | Flat `fold=1` | `4,096` | `440.62` | `18,565.8` | `125.64` ± `0.23` | `121.02` ± `0.95` | `5.92` ± `0.02` | — |
| | **Minsky Paged+POP** | **`1,568`** | **`124.73`** | `18,776.6` | `120.76` ± `0.72` | `122.47` ± `0.51` | `5.99` ± `0.01` | `205.6` / `186.6` |
| **`16K`** (`5`) | Flat `fold=0` | `16,384` | `721.25` | `18,835.8` | `127.81` ± `0.40` | `114.93` ± `0.47` | `23.39` ± `0.01` | — |
| | Flat `fold=1` | `16,384` | `560.62` | `18,665.8` | `125.63` ± `0.17` | `99.40` ± `0.68` | `23.47` ± `0.03` | — |
| | **Minsky Paged+POP** | **`1,952`** | **`203.48`** | `18,756.6` | `121.11` ± `0.71` | **`121.33`** ± `0.37` | **`22.65`** ± `0.04` | `183.4` / `194.1` |
| **`32K`** (`5`) | Flat `fold=0` | `32,768` | `1,041.25` | `19,162.3` | `127.49` ± `0.57` | `101.30` ± `0.42` | `48.81` ± `0.16` | — |
| | Flat `fold=1` | `32,768` | `720.62` | `18,803.7` | `125.26` ± `0.15` | `80.28` ± `0.16` | `49.05` ± `0.03` | — |
| | **Minsky Paged+POP** | **`2,464`** | **`214.73`** | `18,777.4` | `121.09` ± `0.14` | **`119.87`** ± `0.32` | **`45.01`** ± `0.01` | `180.6` / `193.0` |
| **`64K`** (`5`) | Flat `fold=0` | `65,536` | `1,681.25` | `19,815.6` | `127.30` ± `0.52` | `82.97` ± `0.21` | `106.99` ± `0.08` | — |
| | Flat `fold=1` | `65,536` | `1,040.62` | `19,165.6` | `125.76` ± `0.45` | `58.74` ± `0.16` | `107.41` ± `0.07` | — |
| | **Minsky Paged+POP** | **`3,488`** | **`224.73`** | `18,776.5` | `120.79` ± `0.20` | **`118.87`** ± `0.72` | **`90.02`** ± `0.11` | `184.2` / `197.5` |
| **`128K`** (`3`) | Flat `fold=0` | `131,072` | `2,961.25` | `21,126.9` | `127.31` ± `0.50` | `62.14` ± `0.59` | `252.76` ± `0.68` | — |
| | Flat `fold=1` | `131,072` | `1,680.62` | `19,822.1` | `124.64` ± `2.32` | `37.57` ± `1.73` | `253.57` ± `10.26` | — |
| | **Minsky Paged+POP** | **`5,536`** | **`244.73`** | **`18,722.6`** | `121.12` ± `5.46` | **`114.58`** ± `0.31` | **`181.20`** ± `6.06` | `182.3` / `195.9` |

*Note on `PUSH`/`POP` timing:* Inside the scaling loop, `push_us`/`pop_us` (`~182/196 us` p50, `36.5/26.1 us` min) includes a host `cuStreamSynchronize()` draining the trailing GPU prefill/decode kernel immediately preceding each boundary; isolated zero-copy GPU `FrameRoot` switch latency measured over `10,000` live switches is **`3.07 us` GPU p50 / `7.11 us` host wall p50**.

### Key Quantitative Wins at `128K` (`131,072` Logical Tokens)
- **Peak KV position:** `5,536` vs `131,072` (**`23.68×` reduction**).
- **Live KV VRAM:** `244.73 MiB` vs `2,961.25 MiB` (`Flat fold=0`, **`12.10×` reduction**) and `1,680.62 MiB` (`Flat fold=1`, **`6.87×` reduction**); total active VRAM stays flat at **`18,722.6 MiB`** across `4K..128K` (`-2,404.3 MiB` vs Flat `fold=0`!).
- **Late-stage B=1 decode throughput:** **`114.58 tok/s`** vs `62.14 tok/s` (`Flat fold=0`, **`1.84×` faster**) and `37.57 tok/s` (`Flat fold=1`, **`3.05×` faster** — completely eliminating `fold=1`'s on-the-fly RoPE recompute slowdown at long context!).
- **End-to-end episode wall time:** **`181.20 s`** vs `252.76 s` (`Flat fold=0`, **`1.39×` faster**, `-71.56 s`) and `253.57 s` (`Flat fold=1`, **`1.40×` faster**, `-72.37 s`).

---

## 5. Provenance & SHA-256 Digest Table

| Artifact / Source | SHA-256 |
|---|---|
| `/home/omen/worktrees/eureka-minsky-register/host/llb_gemma4_paged.h` | `957d6fce35f4d231285d2d958e7355e01018aa04e8ef2eaed41c1703642d18af` |
| `/home/omen/worktrees/eureka-minsky-register/tests/gemma4_paged_bench.c` | `d766cf6ce71f1a4c10f4fd2a01948d1bdaa73e0a1b9c7aa9254d3d06053d0b6a` |
| `/home/omen/worktrees/eureka-minsky-register/host/llb_gemma4.h` | `e51eebc7ade64aa9c3af5758f300b9ce22ce301b5e59b90f9a957d4b71415210` |
| `/home/omen/worktrees/eureka-minsky-register/host/llb_gemma4.cuh` | `b6e88c2025ea1c87a3c63c03e00c5dee8cc382326d870a71d8274106e1941451` |
| `/home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/receipts/paged_swa_128k_receipt.json` | `307b7e39b07ac3b64b81e583b3aa24d76814b842de15e6c526b386780f0fd64b` |
| `/home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/receipts/compute_sanitizer_paged.log` | `9a56cf338811aa71f61689d52d6a795ca3f5b117c59a9114f6d88e1a0c96ebe6` |
| `/var/tmp/eureka-gemma4-v2/paged/gemma4_paged_bench_clang` | `abaf84e7b7eaef2008188c9d0c4041e3cbe34a792e6018db8f9946eeef6f30fc` |
| `/var/tmp/eureka-gemma4-v2/paged/gemma4_paged_bench_gcc` | `3cad8db426f2ab27bd242716b23ee1ae8d32129b771412020435dae03562767a` |

## SUMMARY
Upgrade #1 (`Paged-SWA-CoW` with persistent `FrameRoot` page tables, `16`-tok subpages / `64`-tok coalesced superpages, refcounted CoW, GPU-event deferred reclamation, scalar-folded `K=V` TensorCore prefill, and cold `Q8_0` compaction) is implemented and verified on real `Gemma-4 26B-A4B Q4_K_XL` on RTX 3090 with `0` Clang-21/GCC-15/Analyzer/`cppcheck` warnings, `0 B` register spills across `16/16` new kernels, **`0` `compute-sanitizer --tool memcheck` errors**, **`0.000e+00` bit-exact logit parity** (`16/16` AR, `0` leaked pages, `0/0` `Q8_0` CPU oracle diffs), **`420` live lossless F16 warm branches (`3.07 us` GPU / `7.11 us` wall switch)** & **`781` cold `Q8_0` warm branches (`108.54 us` round-trip)** vs `11` (`fold=1`) / `8` (`fold=0`) flat 12K sessions, and at `128K` logical tokens achieves **`23.68×` smaller peak KV position (`5,536` vs `131,072`)**, **`12.10×` less KV VRAM vs `fold=0` (`244.73` vs `2,961.25 MiB`)**, **`1.84×–3.05×` faster late decode (`114.58` vs `62.14` / `37.57 tok/s`)**, and **`1.39×–1.40×` faster total wall time (`181.20s` vs `252.76s` / `253.57s`)**.
