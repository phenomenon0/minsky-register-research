# Pre-Registration Amendment 1 — Layer 2c Anti-Cheat & True-Rollback Protocol

- **Amended Date:** 2026-12-17 (prior to ANY Layer 2c GPU run — `0 CU` spent!)
- **Reason for Amendment:** Socratic pre-launch audit caught 6 scientific & engineering flaws in initial Layer 2c prebuild (`PREREG_LAYER2C.md`). All 6 are fixed and frozen below BEFORE allocating any Layer 2c GPU.

## Strict Anti-Cheat & Honesty Invariants (Non-Negotiable)
1. **LiveCodeBench Public-vs-Hidden Private Test Separation:**
   - Every `livecodebench_lite_eval` problem (`120/120`) carries strictly unseen hidden `private_test_cases` decoded from `lcb_test.jsonl` (1–15 hidden cases per problem covering edge cases and large stress inputs).
   - Inside `run_minsky_verified_backtrack` AND `run_flat_retry_baseline`, attempts `1..K` may execute **ONLY `public_test_cases`** (the 1–4 sample tests visible in the problem statement).
   - Official `pass@1`, `Minsky Backtrack@K`, and `Flat Retry@K` scores are graded **STRICTLY on BOTH `public_test_cases` AND hidden `private_test_cases`** (`verify_lcb_official_hidden`), reporting `public_only_rate` alongside `private_hidden_pass` so sample-test overfitting is impossible to hide.
2. **100% Gold-Free Math Self-Check Backtrack (`AIME 24/25`, `MATH-500`):**
   - `verify_math_self_check_sandbox` NEVER receives `item["gold"]`. It executes ONLY the model's own Python/SymPy `assert` verification script in an isolated 3s sandbox. Gold is checked strictly AFTER final commit.
3. **TRUE `HYBRID_Q8` Rollback Verification (Zero Fake Rollbacks):**
   - Both coding and math backtrack prefills the invariant base prompt prefix ONCE, snapshots `clean_snap = snapshot_cache(..., fmt="hybrid_q8")`, and on EVERY retry PHYSICALLY calls `restore_cache(live_cache, clean_snap, device=device)`, asserting `get_cache_seq_len(live_cache) == clean_snap.saved_pos`, logging exact `clean_snap.total_bytes` and `restore_ms_total`, and feeding ONLY compact `<minsky_ret>` `delta_ids`.
4. **Honest Metric Labeling & Stock Truncation Fairness:**
   - `maj@K` (clipped-branch pruned self-consistency) is explicitly named `maj@K` (NEVER mislabeled as Minsky-only) and ALWAYS compared at the exact same `K` and `max_new_tokens` between Stock `Qwen3.5-9B` and Specialist.
   - `eval_crown_suite.py --stock-fair-8k` runs an unclipped `8,192`-token Stock `Qwen3.5-9B` reference on `AIME 2024` alongside `4,096`-token budgets, reporting `eos_rate` and `avg_toks` for every arm.
5. **Fixed Training Integrity (`train_crown_thinking.py`):**
   - Strict RLVR contrast gate: `should_skip_rlvr_group` skips BOTH `acc <= 0.0` AND `acc >= 1.0` (eliminating `acc == 1.0` length-collapse updates).
   - Difficulty-balanced SFT selection (`min_seq_len=900..4096`, random-sampled — NO shortest-trace easy-problem bias).
   - `E_stem_think` forced to **pure MC-verified RLVR (`skip_sft=True`)** directly from Stock `Qwen3.5-9B` (avoiding essay-format OpenThoughts SFT contamination).
   - Verified `0` 13-gram problem-body overlaps across all training sets vs held-out `MATH-500`, `AIME 24/25`, `LiveCodeBench`, `MMLU-Pro STEM`, and `BFCL v3`.
6. **Gated Compute Discipline (`Gate 2c-1` First):**
   - Prefer Colab `G4` (RTX PRO 6000 96GB @ `12.35 CU/hr`, fallback `H100`).
   - Run 60s decode speed check (`causal-conv1d` / `torch.compile`) BEFORE training.
   - Execute **Gate 2c-1** (`E_code_think` + TRUE `HYBRID_Q8` Backtrack vs Flat Retry on hidden `private_test_cases`, plus `E_stem_think` pure MC RLVR on `MMLU-Pro STEM`, then `E_math_think` on `AIME 24/25`) with hard kill/continue gates before expanding.
