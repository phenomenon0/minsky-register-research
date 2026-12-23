# Pre-Registration Amendment 2 — Decisive 5-Arm (A/B/C/D/E) Protocol & Engineering Review Hardening

- **Amended Date:** 2026-12-17 (prior to ANY Layer 2c GPU run — `0 CU` spent!)
- **Parent Docs:** `PREREG_LAYER2C.md`, `PREREG_LAYER2C_AMENDMENT_1.md`, `Minsky-Architecture-Critique.docx`

## Concrete Upgrades Frozen Before Cloud GPU Launch
1. **Decisive 5-Arm Hidden-Test Coding Protocol (`A / B / C / D / E`):**
   - **Arm A (`single`):** Base single attempt (`K=1`, greedy).
   - **Arm B (`flat_cached`):** Base retry (`K=4`) retaining **FULL** un-truncated failed attempt history in KV (removes prior `txt[-3500:]` cap), using the exact same unified `_decode_from_live_cache` decoder & seeded sampler!
   - **Arm C (`clean_fresh`):** Base clean retry (`K=4`) discarding failed attempt + injecting 1-line `<minsky_ret>` diagnostic via **fresh full prefill** → isolates clean-retry reasoning value (`C vs B`).
   - **Arm D (`clean_rollback`):** Base clean retry (`K=4`) with **IDENTICAL retry input token IDs as Arm C**, restored via `HYBRID_Q8` checkpoint (`restore_cache`) → isolates rollback time/memory savings (`D vs C`), strictly counting `fallback_full_prefill_count` and NEVER crediting `base_prefill_toks_saved` on fallbacks.
   - **Arm E (`specialist_rollback`):** Arm D + trained `E_code_think` LoRA → isolates specialist lift (`E vs D`).
   - **Paired Long-Prefix `C vs D` Benchmark (`lcb_long_cd`):** Tests `Arm C` vs `Arm D` on `~6K–8K`-token repository-context-prefixed tasks where re-prefill latency dominates!
2. **Gate 0 4-Path Split-Prefill Numerical Control (`gate0_split_prefill_control.py`):**
   - Compares `Fused Prefill` vs `Split Prefill [no rollback, no compression]` vs `Native Exact Rollback` vs `HYBRID_Q8 Rollback` on `Qwen/Qwen3.5-9B` so chunking float noise is cleanly separated from rollback and Q8 compression drift.
3. **Strict C/Python `DECJZ` Parity (`minsky_isa.py`):**
   - `op="dec"` now matches `include/llb_minsky_reg.h:llb_minsky_decjz` identically at `val = 1` (`1 -> 0, z=0`), `val = 0` (`0 -> 0, z=1`), and `val = -1` (`-1 -> -1, z=1`).
4. **Strict 3-Way Math Self-Check Status (`verify_math_self_check_sandbox`):**
   - Explicitly separates `PASSED_SELF_CHECK`, `FAILED_SELF_CHECK`, and `UNCHECKED_NO_SCRIPT` (`UNCHECKED_NO_SCRIPT` NEVER passes as verified!).
5. **LoRA Confirmed as Specialist Baseline (`ab_3090_receipt.json`):**
   - Local RTX 3090 parameter-matched A/B (`Qwen3.5-4B`) proved `LoRA (r=64)` beats random-init `ParallelSwiGLUSideBrain (r=512)` on both Math (`62.5%` vs `57.5%`) and unseen zero-prompt API recall (`95.0%` vs `2.5%`). Layer 2c remains pure `r=64` LoRA (`346 MB` BF16).
