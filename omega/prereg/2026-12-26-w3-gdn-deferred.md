# Preregistration: W3-1 Ceiling 5.0 Primitive I — Deferred GDN Recurrent State Commitment

- **Date:** 2026-12-26 (frozen BEFORE execution)
- **Branch / Base:** `exp/omega-w3-gdn-deferred-commit` off `afe34cc1a452994e5c00027f79963f53dba75c0a`
- **Target Model Geometry:** Qwen3.5-9B GDN (`24` GDN layers × `32` V heads × `16` K heads × `hd=128`, live `S0 = 48.00 MiB` FP32)
- **Primary / Stress Speculative Windows:** `M=7` (`Q4_MTP_MAX_K=6`, principal `r ∈ {1, 4, 7}`, all `r ∈ {0..7}` verified); `M=8` stress (`r ∈ {0..8}`)
- **FP32 Arithmetic Contract:** Identical same-order IEEE-754 round-to-nearest-even `__fmul_rn` + `__fmaf_rn` across verify and commit (`-ffp-contract=off` on CPU, explicit `__fmul_rn`/`__fmaf_rn` on CUDA).

## Comparators & Treatments
1. **Reference:** Same-order FP32 forward recurrence + FP64 oracle on identical rounded inputs.
2. **Floor A:** Existing FP32 snapshot ring (`S_ring[M-1]` = `288 MiB` @ `M=7`, `336 MiB` @ `M=8`).
3. **Floor B:** Pre-round `48 MiB` `S0` backup + accepted-prefix forward replay.
4. **Treatment (Deferred Commit):** Suppress speculative `S0` writes during verify; log rounded `(k_t, alpha_t, delta_t)` (`592,896 B/tok`); materialize accepted prefix `0..r-1` into `S0` once (`0 B` write at `r=0`).
5. **Negative Controls:** (i) 1-bit perturbed innovation in `delta_log`, (ii) wrong `r`, (iii) stale `epoch`, (iv) out-of-range `r > M`.

## Frozen Verdict Gates
- **Gate A (Exact Structural Correctness — Output-Neutral):** `0` FP32 byte diff (`memcmp == 0`) vs same-order FP32 reference across all 768 real `Qwen3.5-9B` heads, `alpha=0.000328` erasers, alternating orthogonal keys (`e1, e2`, `sqrt(0.999)`), `>= 97` forced fast-decay heads, and all `r ∈ {0..M}`; `0` pre-commit `S0` mutation; identical `out_seq`; `0` non-finite values; `100%` negative-control detection. Any discrepancy = **KILL**.
- **Gate B (Memory):** Recurrent log `<= 592,896 * M` (`<= 4,150,272 B` = `3.958 MiB` @ `M=7`; `<= 4,743,168 B` = `4.523 MiB` @ `M=8`); total incremental GDN recovery incl. `3.00 MiB` conv backup + `5.25 MiB` pre-conv sequence **`<= 13.00 MiB`** @ `M=7` (`<= 14.00 MiB` @ `M=8`); `0 B` second `48 MiB` `S` copy.
- **Gate C (RTX 3090 Hardware Throughput):** 15 paired alternating blocks per principal `r ∈ {1, 4, 7}` (`M=7`), 4,000-resample paired block bootstrap (`seed = 20261016`, percentile CI90) of $R_{X,r} = T_{\text{deferred},r} / T_{X,r}$ ($X \in \{\text{Floor A}, \text{Floor B}\}$):
  - **PASS (speed):** Equal-weight pooled CI90 UB `<= 0.95` vs both controls & max principal CI90 UB `<= 1.05`.
  - **KEEP (memory only):** Gate A+B PASS & pooled CI90 UB `<= 1.01` vs faster control.
  - **KILL (latency):** Pooled point ratio `> 1.05` vs faster control or any principal regime `> 1.10`.
- **Gate D (Receipt):** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/w3_gdn_deferred_{cpu_,}receipt.json` with exact source/binary SHA-256s, compiler/sanitizer/NVCC `0`-spill logs, and dual GPU lock compliance (`flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock`).
