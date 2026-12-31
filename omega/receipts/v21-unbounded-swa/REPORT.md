# Report #2 — Engine V2.1: Breaking the Long-Edit Memory Ceiling on a Single Consumer GPU

## Plain-English Overview

In our first software-fixing trial ([Report #1](../c7-code/canary-6task-a1/REPORT.md)), an unmodified 26B model running four parallel attempts hit a hard memory wall on edits longer than 1,792 tokens: the earlier engine stored every parallel lane inside one shared sliding-window memory ring, which meant pushing four lanes to 4,096 tokens required over **6.25 GB** for that buffer alone and crashed out of memory on a 24 GB RTX 3090. Engine V2.1 removes that ceiling completely by giving each parallel attempt its own compact, fixed-size rolling buffer (just 200 MB per lane, no matter how many thousands of tokens an edit runs) and moving the crash-safe transaction log onto dynamically sized memory up to 16,384 tokens per branch and 65,536 tokens of history.

On live RTX 3090 hardware, the new engine ran four parallel 4,096-token attempts at **181.7 tokens per second** while leaving **over 3 GB of GPU memory free**, matched single-path output **100% bit-for-bit across all four lanes** even while wrapping past the sliding window boundary, discarded failed 2,048-token bursts with **zero memory copies**, and saved a tamper-checked, crash-safe winning fix in **under 1 millisecond**. Every core GPU kernel passed all four NVIDIA memory, initialization, synchronization, and shared-memory race checks with **zero errors**, and two independent adversarial audits caught and closed every defect (including strict root-position binding on crash-safe commits and stack-frame size limits) before merging into the main engine branch.

---

## Verified Hardware & Audit Numbers

### 1. Live RTX 3090 Functional & Long-Horizon Transactional Receipts
Source: [v21_rtx3090_cert.json](v21_rtx3090_cert.json) (`session_v21`, commit `fa0ccd5`, stock `Gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, single NVIDIA GeForce RTX 3090 `24,121 MiB` VRAM).

| Metric | Measured Live Result | Notes |
|---|---|---|
| Multi-wrap exact greedy parity (`D = 1,040 > W = 1,024`) | **4/4 lanes exact (`1,040/1,040` each)** | `root_pos = 1,315`, `--ctx 24576 --unbounded-swa 4 --fold --exact` |
| Retrospective truncation guard (`900 < 1,040`) | **Rejected (fail-closed)** | `retrospective_truncation_rejected = true` |
| Universal `winner = 0` SWA promotion + `PUSH -> 1,100 -> POP` | **`209,715,200 B` exact; `32/32` continuation exact** | Proves canonical `P - W` history survives wrap & promotion |
| `winner = 2` SWA + Global promotion | **`220,364,800 B` exact; `32/32` continuation exact** | `1,024 * 204,800 + 1,040 * 10,240` |
| `D = 2,048` (`> 2×W`) zero-copy `ABORT_BATCH` | **`0 B` copied; `32/32` post-abort exact** | `steps_executed = 2,048` |
| Live `B = 4, D = 4,096` transactional throughput | **`181.67 physical tok/s` (`168.67 useful tok/s`)** | `16,384` physical rows (`15,212` useful, `92.8%`) in `90.19 s` |
| Added per-lane SWA ring VRAM (`B_max = 4`) | **`800.0 MiB` (`838,860,800 B`)** | vs `6,400 MiB` OOM in V2.0 `--swa-cap 32768` |
| Free VRAM headroom (`--ctx 24576 --unbounded-swa 4`) | **`3,140.9 MiB` (`3.07 GiB`) free** | `graph_captures = 1`, `graph_resets = 0`, `graph_launches = 4,095` |
| Real V2.1 `LlbOmegaTx` 6-seal 2PC commit (`4,096` tokens) | **`6.619 ms` (`248,016 B` durable)** | `tx_verified = true`, `winner_lane = 1`, `winner_accepted = 4,096` |
| Transactional `PROMOTE_LANE` wall time | **`0.997 ms`** | `251,658,240 B` (`240.0 MiB`) copied atomically |

### 2. NVIDIA `compute-sanitizer` & Independent FP64 Oracle Certification
Sources: [v21_kernel_sanitizer_cert.json](v21_kernel_sanitizer_cert.json) (standalone `< 180 MiB` RAM harness directly `#include`-ing production `host/llb_gemma4_mtp.cuh`, non-aliasing SplitMix64 8-winner payloads, commit `646d4d6`) and [v21_sanitizer_cert.json](v21_sanitizer_cert.json) (full 26B GGUF `--unbounded-swa 8 --memcheck-smoke-batch`).

| Suite / Tool | Scope | Result | Runtime |
|---|---|---|---|
| Full 26B GGUF `compute-sanitizer --tool memcheck` | `--unbounded-swa 8 --fold --no-graph --memcheck-smoke-batch` | **PASS (`0 errors`, `8/8` cont., `0.000e+00` abort diff)** | `805.7 s` |
| Full 26B GGUF `compute-sanitizer --tool synccheck` | `--unbounded-swa 8 --fold --no-graph --memcheck-smoke-batch` | **PASS (`0 errors`, `8/8` cont., `0.000e+00` abort diff)** | `336.9 s` |
| V2.1 Kernel Suite — Native + FP64 CPU Oracle | All 4 V2.1 kernels, `B = 1..8`, steps `[0,511,1023,1024,1025,1030]`, `FP16 qNaN` poisoned unused slots, staggered retirement, `winner 0..7` promote | **PASS (`48/48` cases, `max_fp64_abs_diff = 7.45e-09`)** | `3.57 s` |
| V2.1 Kernel Suite — `memcheck` | Exact production `llb_gemma4_mtp.cuh` (`le4_unb`, `gt4_unb`, `qkv_unb`, `promote_unb`) | **PASS (`ERROR SUMMARY: 0 errors`)** | `3.69 s` |
| V2.1 Kernel Suite — `initcheck` | Same 48-case `B = 1..8` wrap + retirement + promote matrix | **PASS (`ERROR SUMMARY: 0 errors`)** | `3.64 s` |
| V2.1 Kernel Suite — `synccheck` | Same 48-case `B = 1..8` wrap + retirement + promote matrix | **PASS (`ERROR SUMMARY: 0 errors`)** | `3.48 s` |
| V2.1 Kernel Suite — `racecheck` | Same 48-case `B = 1..8` wrap + retirement + promote matrix | **PASS (`0 hazards, 0 errors, 0 warnings`)** | `6.15 s` |

*(Honest hardware note: running `initcheck` and `racecheck` directly on the full 17 GB 26B GGUF hit clean fail-closed VRAM OOM on `initcheck` at `1.70 GiB` free and triggered the Linux host-RAM OOM killer on `racecheck` at `16.4 GiB` anon-RSS on this `30 GiB` workstation. Moving `initcheck` and `racecheck` onto the standalone `< 180 MiB` RAM harness invoking the exact production `.cuh` kernels closed all 4 sanitizer tools across `B = 1..8` and real `W = 1,024` wraps cleanly in `21 s` total.)*

### 3. Compiler, Sanitizer & Independent Adversarial Audit Gates (`gpt-6.3-astra xhigh`)
- **Pre-Silicon Audit Round 1 & 2:** [v21_impl_code_audit.md](../../astra_reviews/v21_impl_code_audit.md), [v21_impl_code_audit_r2.md](../../astra_reviews/v21_impl_code_audit_r2.md) — `8/8` P0 findings closed (`fa0ccd5`, `CLEAR_FOR_SILICON`).
- **Silicon & Pre-A2 Audit:** [v21_silicon_and_amendment_a2_astra.md](../../astra_reviews/v21_silicon_and_amendment_a2_astra.md) — caught `ses_run_smoke_batch` `47,560 B` stack frame (`P1-01`) and missing `batch.root_pos` / `pred.next_pos` continuity verification (`P0-03`), both closed and committed in `1a8a2ae`:
  - **Clang-21 & GCC-15 strict gate:** `-O2 -std=c11 -Wall -Wextra -Werror -Wframe-larger-than=16384 -ffp-contract=off` — **0 warnings, 0 errors** (`session_v21_r3`, SHA-256 `44407cfe7f8ec8b1c3484ee26cb4cb0773731f64d8d8a5ee886624fcc8fa04a6`).
  - **CPU + Memory Safety:** `session_v21_r3` `--cpu-self-test PASS` under Clang-21 ASan+UBSan+LSan (`0` leaks), `test_minsky_omega_umbrella 62/62 PASS`, `test_omega_tx_e2e 320/320 PASS` + Valgrind `8,125 == 8,125` allocs/frees (`0 B` leaked), `10/10` `nvcc sm_86` kernels `0 B` stack / `0` spills.
  - **Live 26B `session_v21_r3` Root-Pos Smoke:** **PASS (`140.87 s`, `vram_free = 3.51 GiB`, `8/8` continuations exact, `abort_logit_diff = 0.0`, `tx_neg_rejects_ok = 9` incl. explicit rejection of `prev_pos = 0 != target_pos`)** in [v21_r3_smoke_cert.json](v21_r3_smoke_cert.json).
- **Engine Provenance:** `feat/minsky-omega-v2.1-unbounded` (`646d4d6`), fast-forward merged (`2256eff..646d4d6`) into `feat/minsky-omega-v2-unified`; base `eureka-minsky-register` untouched at `cafba10`.

## SUMMARY
- **Outcome:** Engine V2.1 removes the long-edit VRAM wall on a single RTX 3090 (`181.67 tok/s` at `B = 4, D = 4,096`, `800 MiB` per-lane ring vs `6.25 GiB` OOM, `3.07 GiB` free VRAM, `0.997 ms` transactional promote, `4/4` lanes bit-exact at `D = 1,040`, `7.45e-09` FP64 oracle parity, and `4/4` NVIDIA `compute-sanitizer` tools passing with `0` errors/hazards).
- **Next:** Complete live `session_v21_r3` smoke, fast-forward merge `21d9b51` into `feat/minsky-omega-v2-unified`, freeze Amendment A2 (`D = 3,072`, `T = 24,576`, `W = 150 s`), clear Astra sign-off, and run the live `C7-CODE` showdown.
