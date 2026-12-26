# Pre-Registration Amendment v2: Wave 1 (`W1-C`) — Post-Astra Round 1A Pre-GPU Remediation

- **Pre-Registration ID:** `2026-12-26-w1-cognition-v2` (amends `2026-12-26-w1-cognition`, `sha256: 70896a447b209449a68f60fb09e79274ffe7ef92bd94c74af4e82762562e8ec4`)
- **Date Frozen (UTC):** `2026-12-26` (**strictly prior to any live Wave 1 GPU execution**; zero live GPU trials have been run)
- **Branch:** `exp/omega-w1-cognition-bench` (`/home/omen/worktrees/minsky-omega-lab`)
- **Backbone & Decoding:** Stock `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`temp = 0.0` greedy, **ZERO fine-tuning / ZERO LoRA / ZERO item-ID-specific rules**), `ctx_cap = 12288`, `fold_global_kv = 1`.
- **Threshold Invariance:** All numerical accuracy and cost pass/kill thresholds from v1 (`>= +2/30` or McNemar `p <= 0.10`; `>= 25.0%` CI90 LB reduction with `<= +5.0%` wall safeguard and `> +15.0%` wall kill; `<= 6,144` gen tok/item; TB4 `>= 20.0%` wall cut & `0` lost baseline passes) remain **100% unchanged**.

---

## 1. Summary of Pre-GPU Protocol & Accounting Amendments (Astra Round 1A `C1–C7`)

1. **Full `2,048`-Token Branch Allowance in `W1B` (`C1` Fix — No `1,536`/`512`-Think Squeeze):**
   - Replaces v1's shortened `1,536`/`1,024` branch split with uniform **`2,048`-token branch budgets (`<= 6,144` total generated tokens/item, max 3 branches executed)**:
     - Run `B1` (`budget = 2,048`, `rf_toks = 256`) after Tier-1 `PUSH(slot=0)` at system checkpoint (`pos = 48`). Persist `continuation_decision` to `.decisions.jsonl` **before** Branch 2 begins.
     - **Case 1 (`a1 is None` — unresolved `B1`):** `COMMIT(slot=0)` (retain `B1` continuation) and execute matched flat follow-up `Attempt 2` (`<= 2,048`, `rf_toks = 256`) and, if unresolved or disagreeing, `Attempt 3` (`<= min(2,048, 6,144 - used_gen)`, `rf_toks = 256`). Zero Python invoked on unresolved `B1`.
     - **Case 2 (`a1 is not None` — admissible `0..999` banked):** Checked `POP(slot=0)` to `pos = 48` (verifying `pos`, `next_token`, `depth`), `PUSH(slot=0)`, and execute isolated pre-question counterfactual `B2` (`budget = 2,048`, `rf_toks = 256`), followed by checked `POP(slot=0)`:
       - **Subcase 2a (`a2 == a1`):** Early exit at `<= 4,096` tokens (`INDEPENDENT_CONSENSUS`).
       - **Subcase 2b (`a2 is None` — only one valid candidate):** Both `W1A` and `W1B` execute pure discriminative adjudicator `B3A` (`budget = min(2,048, 6,144 - used_gen)`, `rf_toks = 256`). Python is never invoked when only one branch produced a candidate.
       - **Subcase 2c (`a2 is not None and a2 != a1` — two competing valid `0..999` candidates):**
         - **`W1A_SelectiveCont_Pure` (0-tool):** Executes pure discriminative adjudicator `B3A` (`budget = min(2,048, 6,144 - used_gen)`, `rf_toks = 256`).
         - **`W1B_SelectiveCont_BelnapCert` (tool-augmented, separate row):** Executes a full-budget (`budget = min(2,048, 6,144 - used_gen)`, `think = 1,280`, `code_rf = 768`, zero `#` comments) AST-validated Python verification branch `B3B_py`, followed by checked `POP(slot=0)`.

2. **Strict Executable Certificate Grammar, Determinism & Provenance (`§2.5` Fix):**
   - Output parser accepts **only** complete exact integer lines (`re.fullmatch(r"\s*ANSWER\s*=\s*([0-9]{1,3})\s*", ln)` preferred, or final non-empty stdout line matching `re.fullmatch(r"[0-9]{1,3}", ln)`). Substring/float outputs such as `ANSWER=610.5`, `-5`, or `1007` are strictly rejected as `EXEC_ERROR`.
   - Every AST-valid script is executed **twice** in fresh isolated directories (`RLIMIT_CPU = 3s` each, `RLIMIT_FSIZE = 0`, forbidden I/O/network modules blocked); non-identical outputs or non-zero exit codes classify as `EXEC_ERROR` (`Feynman amplitude = 0.0`, zero refutation power).
   - If `B3B_py` encounters `EXEC_ERROR` and emits no valid post-thought prose `\boxed{}` answer, `(a1, a2)` remains an incomparable `SINGLE_ASSERTION` tie and **preserves incumbent `a1`**. Every receipt records actual generated branch tokens, separate `prose_candidates` vs `executed_python_answer`, and a `certificate_override_ledger`.

3. **Strict Cohort, Canary, Restoration & Binary-Compatibility Gates (`C2` & `C3` Fixes):**
   - `evaluate_aime_gate()` returns `MOCK_DRY_RUN_ONLY` on mock sessions, `SMOKE_CANARY_NOT_FINAL_GATE` on `--canary-ids` runs, and `IN_PROGRESS_INCOMPLETE_COHORT` whenever `len(unique_official_ids) != 30`. Final `PASS_*` verdicts require all `30` unique official items, `0` base or treatment `> 6,144` budget overruns, `100%` checked `POP` `(pos, next_token, depth)` restorations, `30/30` shared-`B1` canary consistency, no drop in oracle coverage (`treat_oracle >= base_oracle` for efficiency parity), and unrounded CI comparisons.
   - Timing-based efficiency claims forbid mixing `--skip-flat` across mismatched `session_bin_sha256` binaries.
   - Receipts record `logical_resident_pos`, `logical_peak_pos`, `live_kv_peak_bytes`, `reserved_kv_alloc_bytes` (`520.0 MiB`), `physical_lazy_saved_bytes` (accounting for lazy SWA eviction copies on both `POP` and `COMMIT`), `physical_restored_bytes`, `controller_prefill_tokens`, and `native_total_prefill_tokens` (including forced `rf_suffix` tokens).

4. **Honest Missing-Evidence TB20 Offline Replay & Corrected 5-Tier Workspace Hierarchy (`C4` & `C7` Fixes):**
   - Offline forensic replay preserves missing historical `disk_summary` fields as `WorkspaceState.UNKNOWN` (zero `changed_paths=present` synthesis), separating strict observed replay (`D2` `6/20 -> 7/20`, `D1_strict` `0%` offline savings due to `33/39` unrecorded workspace diffs) from explicitly labeled hypothetical `max_turns` upper-bound cost decomposition.
   - Workspace support hierarchy strictly enforces:
     $$\text{Tier 4 (`selfcheck_passed` + `CHANGED`)} > \text{Tier 3 (clean `<done/>` + `CHANGED`)} > \text{Tier 2 (clean exit + `CHANGED`)} > \text{Tier 1 (degraded/unfinished `CHANGED`)} > \text{Tier 0 (`CLEAN`/`UNKNOWN`)},$$
     with incumbent `branch1` winning all equal-tier ties.

5. **TB4 Historical Controller Parity, Real Continuation Restoration & Fail-Closed Cleanup (`C5` & `C6` Fixes):**
   - `run_w1_tb4_smoke.py` reuses the exact historical `SYSTEM_PROMPT`, `format_initial_user_prompt`, `SELFCHECK_PROMPT`, `COUNTERFACTUAL_BRANCH2_DIRECTIVE`, `detect_execution_failure`, `extract_crisp_diagnosis`, `clip_observation`, `max_recon_turns = 2` read-only checkpoint advancement, and `1,280`-token (`512 + 768`) self-check ceiling.
   - Each branch seals a real continuation+workspace digest (`STATS` `(pos, next_token)` + suffix segment log + `sha256(disk_summary)` + resolved Podman image ID). If `branch1` wins after `branch2` ran, the runner rewinds via checked `POP(slot=0)` to `tier1_pos`, replays `branch1`'s sealed suffix segments, and verifies `STATS` `(pos, next_token)` matches `branch1`'s sealed continuation before issuing `workspace_matches_continuation = True`.
   - `podman ps -a` enumeration failure is fail-closed (`cleanup_verified = False`, blocks `PASS`), and live smoke `PASS_SMOKE_INTEGRATION_AND_COST` requires exact 4-task cohort `("fix-git", "prove-plus-comm", "cobol-modernization", "overfull-hbox")`, `>= 2/4` passes (`0` lost baseline passes), `>= 20.0%` wall reduction (`<= 232.832 s` total wall), `0` runtime/verifier errors, and `0` stray containers.
