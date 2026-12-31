# Wave 3 Ceiling 5.0 Primitive I — Deferred GDN Recurrent State Commitment (Round 3B Remediated)

- **Branch / Commit:** `exp/omega-w3-gdn-deferred-commit` @ `2a7bbdf4` (parent `82d2f95f`) in `/home/omen/worktrees/eureka-minsky-omega-dist`
- **Frozen Preregistration:** `/home/omen/worktrees/minsky-omega-lab/omega/prereg/2026-12-26-w3-gdn-deferred.md` (`sha256: c787127920ebed865d1acc3f9e25388bf6a4a9774004e2f165fac1f2e8ec9e3a`)
- **Receipt JSON:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json`
- **GPU Execution:** `false` (strict CPU + static/compiler + `NVCC sm_86` `7/7` zero-spill binary verification; `/tmp/minsky-omega-build/w3-gdn-deferred/test_qwen_gdn_deferred_cuda` atomically replaced for queued RTX 3090 burst)

## Astra Round 3B §4 Closures

1. **Live CUDA `NULL`-Log Guard + Dedicated 1-Step Scratch Buffers:** Guarded `delta_log`, `alpha_log`, and `k_log` writes against `nullptr` inside `q4_gdn_deferred_verify_cuda` AND allocated/passed dedicated 1-step device scratch buffers (`d_kl_one`, `d_dl_one`, `d_all_one`) in the GPU Gate A 1-step `out_seq[r]` parity loop (`tests/test_qwen_gdn_unroll.c`), eliminating the live CUDA illegal-memory-access crash.
2. **Symmetric Verify Query/Output Workload Across All 3 Gate C Arms:** Extended `q4_gdn_ring_verify_floor_a_cuda` (`__launch_bounds__(128, 6)`, `78` regs, `0 B` spill) to accept optional `(q_seq, out_seq)` (cross-checked bit-exact against `q4_gdn_deferred_verify_cuda` in GPU Gate A) so every `M=7` verify launch across Treatment, Floor A, and Floor B executes identical `(d_q, d_out)` query/output work while post-accept commit / `r`-step state replay touches state only.
3. **Zero-Initialized Regime Stats & Full Verdict Band Fidelity:** Zero-initialized `ra/alo/ahi/rb/blo/bhi` and explicitly distinguished `PASS_SPEED`, `KEEP_MEMORY`, `UNRESOLVED`, and `KILL` under `boot_ok && gpu_gate_a_ok`.

## Key Verification Results

| Gate | Verdict | Evidence / Numbers |
|---|---|---|
| **Gate A (Bit-Exact FP32 Replay)** | **PASS** | `17/17` prefixes (`r ∈ {0..7}` @ `M=7`, `r ∈ {0..8}` @ `M=8`) = **`0` FP32 byte diffs (`memcmp == 0`)** across all `768` real `Qwen3.5-9B` heads + `128` forced fast-decay erasers (incl. `alpha = 0.000328`) + alternating orthogonal keys (`e1, e2, sqrt(0.999)`) + collinear keys; `0` pre-commit `S0` mutations; `0` non-finite; `4/4` negative controls caught (`59/59` deferred checks PASS) |
| **Gate B (Memory & HBM Accounting)** | **PASS** | `592,896 B/tok`; `M=7`: `3.958 MiB` (`4,150,272 B`) recurrent log, `12.208 MiB` total recovery (`<= 13 MiB`, **`72.76×` vs `288 MiB` `S_ring`**, modeled HBM `171.75` vs `384.00 MiB = -55.27%`); `M=8`: `4.523 MiB` (`4,743,168 B`), `13.523 MiB` total (`<= 14 MiB`) |
| **Gate C (Armed GPU Bench & Zero-Spill)** | **ARMED / 0-SPILL** | `NVCC 13.1 sm_86`: **`3/3` deferred (`7/7` total) kernels = `0 B` stack, `0` spill stores, `0` spill loads** (`q4_gdn_deferred_verify_cuda`: `69` regs; `q4_gdn_deferred_commit_cuda`: `40` regs, **`580 B` smem**; `q4_gdn_ring_verify_floor_a_cuda`: `78` regs); symmetric `(d_q, d_out)` verify timing across all 3 arms |
| **Compilers & Sanitizers** | **PASS** | Clang-21 (`-O2 -std=c11 -ffp-contract=off -Wshorten-64-to-32 -Werror`), GCC-15 (`-O2 -std=c11 -ffp-contract=off -Werror`), Clang-21 `ASan+UBSan+LSan` (`0` leaks / `0` UB), `git diff --check` clean |

## SUMMARY

All three Astra Round 3B §4 items on `W3-PI` (`exp/omega-w3-gdn-deferred-commit` @ `2a7bbdf4`) are closed, verified (`59/59` CPU checks PASS across Clang-21, GCC-15, and `ASan+UBSan+LSan`; `7/7` `sm_86` kernels at `0 B` stack / `0` spills), and atomically installed at `/tmp/minsky-omega-build/w3-gdn-deferred/test_qwen_gdn_deferred_cuda` (`sha256: 35aa6ddd67b263d11639e3b3b9bae437575f9a7b1e6f5c45ca7b154a51a742a0`) ahead of the queued RTX 3090 burst with zero GPU calls executed.

## Live RTX 3090 `sm_86` Silicon Verification (`2a7bbdf4`, Dual House Locks)

- **Receipt:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json` (`sha256: a9904eff5a26`, binary `sha256: 35aa6ddd...`)
- **`compute-sanitizer --tool memcheck`:** **`ERROR SUMMARY: 0 errors`**
- **Live GPU Gate A (`PASS`):** `8/8` prefixes (`r ∈ {0..7}`) & `7/7` `out_seq` steps **BIT-EXACT (`0` FP32 byte diffs, `memcmp == 0`)**, `2/2` GPU negative controls caught (wrong `r` + 1-bit XOR flip), `0` non-finite!
- **Live GPU Gate C (`PASS_SPEED`, 15 alternating paired blocks, 4,000-resample CI90 seed `20261016`, symmetric `d_q`/`d_out`):**
  - `r = 1`: vs Floor A (`S_ring`): **`0.398 [0.391, 0.403]`** (`2.51×` faster) | vs Floor B (`S0` bak+replay): **`0.486 [0.480, 0.490]`** (`2.06×` faster)
  - `r = 4`: vs Floor A (`S_ring`): **`0.407 [0.397, 0.415]`** (`2.46×` faster) | vs Floor B (`S0` bak+replay): **`0.494 [0.488, 0.500]`** (`2.02×` faster)
  - `r = 7`: vs Floor A (`S_ring`): **`0.515 [0.511, 0.519]`** (`1.94×` faster) | vs Floor B (`S0` bak+replay): **`0.945 [0.933, 0.955]`** (`1.06×` faster)
  - **Equal-Weight Pooled CI90:** vs Floor A: **`0.440 [0.436, 0.444]` (`2.27×` faster + `72.76×` less recurrent VRAM)** | vs Floor B: **`0.642 [0.637, 0.646]` (`1.56×` faster + `0 B` second `48 MiB` copy)** -> **`PASS_SPEED` (`rc = 0`)**!
