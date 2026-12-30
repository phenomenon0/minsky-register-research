# Pre-Registration: Path 1 Domain-Native Diverse Verifier Arena (`C7-CODE`)

| Provenance Field | Frozen Value |
|---|---|
| Pre-Registration ID | `2026-12-27-c7-code-arena` |
| Date Frozen (UTC) | `2026-12-27` (strictly prior to any live `C7-CODE` GPU model trial) |
| Unified Engine Commit | `feat/minsky-omega-v2-unified` @ `841f968` (`eureka-minsky-omega`; base `eureka-minsky-register` untouched @ `cafba10`) |
| Unified Session Binary SHA-256 | `e9ce5c23549bb9b9bba5f80460e146b9da4ff08693d94a568ea0eadc24bc5574` (`/tmp/minsky-omega-build/v2-unified/session_v2_unified`) |
| Unified C11 2PC Bridge SHA-256 | `890fcd941a5e71a84fd79a8b9c65fe6f5c702256377ab62dadd8936e1890cf0d` (`libllb_c7_tx_e6ea679e7476.so`) |
| Target Model (Zero Training) | `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`17,090,276,672 B`; SHA-256 `87121467dee16160e5678be823187079784ccda8f20d3ad2f77a77739581a148`) |
| Frozen 24-Task Manifest SHA-256 | `f7ee99b39922be32aa6f167635a582bc0ddddab616cb3c3640498f32322738ce` |
| Disjoint Hidden Suite SHA-256 | `b9a8b83c1ff9c0770f9a134acd10fd72ab67577bbe1af5cae586ede9835905a7` |
| Target Hardware | Single NVIDIA GeForce RTX 3090 (`sm_86`, 24 GiB VRAM) + AMD Ryzen 7 7700X |

---

## 1. Objective and Zero-Trial Commitment

This experiment tests Path 1 of the Minsky-Omega v2 roadmap: whether the unified Minsky-Omega inference and transactional execution stack (`G4SuffixBatch`, `G4AgencyBank`, repulsive MoE router censors, `LlbWorldStm`, `LlbOmegaTx`, and `232 B` `OECP-2` code-test witnesses) raises real software engineering solve rates on stock, untrained `Gemma-4 26B-A4B-it` under matched compute and wall-clock budgets.

Zero live GPU inference calls have been run on any `C7-CODE` task at the moment this document is frozen. All 24 starter repositories, reference fixes, public test drivers, disjoint hidden test drivers, patch-grammar rules, three-arm configurations, dual compute budgets, and Verdict Gates v2 classification thresholds are locked below before execution.

---

## 2. Diverse 24-Task Benchmark Suite (6 Engineering Domains)

The suite contains 24 self-contained C11 and Python engineering tasks spanning six distinct domains (4 tasks per domain). Every task includes a buggy starter workspace, a hidden reference fix verified solely during offline self-test (`test_c7_code_arena_e2e.py`), a public test harness providing structured failure diagnostics during search, and a strictly disjoint hidden test suite executed offline (`--grade-only`) after search finishes.

| Domain | Tasks (Canary Marked `*`) | Language | Core Bug & Verification Surface |
|---|---|---|---|
| `c11_mem` | `c11_mem_tlv_parser`*, `c11_mem_utf8_validate`, `c11_mem_ringbuf`, `c11_mem_arena_alloc` | C11 | Integer overflow, heap OOB, UTF-8 overlong/surrogate rejection, wrap-around, power-of-2 alignment under ASan/UBSan |
| `c11_algo` | `c11_algo_robin_hood_ht`*, `c11_algo_segtree_lazy`, `c11_algo_kmp_multi`, `c11_algo_spsc_queue` | C11 | Backward-shift deletion, lazy range propagation, `O(N+M)` KMP vs quadratic timeout, `uint32_t` wrap-around queue |
| `py_algo` | `py_algo_regex_nfa`*, `py_algo_interval_set`, `py_algo_expr_eval`, `py_algo_topo_dag` | Python | Linear-time Thompson NFA (no ReDoS), half-open interval algebra, Pratt precedence & unary/right-assoc, Kahn topo sort |
| `py_proto` | `py_proto_http_chunked`*, `py_proto_cron_next`, `py_proto_semver_range`, `py_proto_csv_stream` | Python | Byte-at-a-time HTTP/1.1 chunked state machine, century leap-year cron, SemVer 2.0 prerelease/tilde/caret, RFC 4180 CSV |
| `num_bit` | `num_bit_f16_rtne`*, `num_bit_shewchuk_stats`, `num_bit_crc32c_gf2`, `num_bit_bigint_modexp` | C11 & Python | IEEE-754 binary16 round-to-nearest-even subnormals, exact Shewchuk summation, GF(2) CRC32C combine, 64-bit `mulmod`/`invmod` |
| `multi_file` | `multi_c11_kv_wal`*, `multi_py_mvcc_txn`, `multi_c11_http_router`, `multi_py_build_dag` | C11 & Python | Cross-file coupled WAL/KV checksums, MVCC snapshot/write-skew locks, HTTP trie memory/specificity, build DAG critical path |

Offline pre-GPU verification (`test_c7_code_arena_e2e.py`) confirmed 24/24 starter workspaces compile or parse cleanly (`0` warnings) and fail public tests, and 24/24 reference fixes pass 100% of public and disjoint hidden tests (`gcc -O3 -Wall -Wextra -Werror` and `clang-21 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all` on all C11 tasks; `python3 -I -B` on all Python tasks).

---

## 3. Patch Grammar, C11 Execution, and Anti-Gaming Controls

1. **Bounded Surgical Patch Grammar:** All arms emit identical `FILE <relpath>` + `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` (or `FULL_FILE <relpath> ... <<<<<<< END_FILE`) blocks terminated by `\nEND`. The parser fails closed on truncated outputs, path traversal, edits to non-starter or test files, ambiguous search matches (`count != 1`), trailing prose, and no-op edits.
2. **In-Search Public Verifier:** Candidate patches run in isolated `/tmp` directories (`clang-21` ASan/UBSan for C11; `python3 -I -B` for Python). Search maximizes `public_passed` and stops early as soon as `public_passed == public_test_count` (verified zero errors).
3. **Offline Disjoint Hidden Grader:** Hidden test files are never loaded or referenced during GPU search. Phase-2 hidden grading runs `gcc -O3 -Wall -Wextra -Werror` and `clang-21` ASan/UBSan on every C11 final workspace and `python3 -I -B` on every Python final workspace. A task is scored `solved = True` if and only if BOTH public and hidden suites pass 100% (both compilers for C11).
4. **Serial Control Fairness Fix:** `format_feedback_turn` tracks whether the previous serial turn ended on `<turn|>` (`finish == "stop"`) and never emits a duplicate `<turn|><turn|>` delimiter, preventing the premature serial EOS truncation observed in `C6-ARENA`.

---

## 4. Three-Arm Design, Calibration Canary, and Dual Matched Budgets

All arms share `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, `ctx_cap = 12,288`, `--fold`, `T = 0.7`, identical prompt wording, identical patch parser, and identical public verifier:

1. **Arm 0 (`arm0_flat`, `B = 1`, `D = 256`):** Serial single-lane iterative refinement with monotonic workspace ratcheting and structured test-failure feedback.
2. **Arm 1 (`arm1_bon`, `B = 4`, `D = 256`):** Parallel Best-of-4 independent proposals from the starter workspace (`alpha = 0.0`, no agency bank, no repulsive censors, no cross-round workspace ratchet).
3. **Arm 2 (`arm2_omega`, `B = 4`, `D = 256`):** Unified Minsky-Omega stack with `G4SuffixBatch`, `G4AgencyBank` (`hadamard`, `alpha = 0.35`, `seed = 0x51600727`), repulsive MoE router censors (`eta = 4.0`, `max_abs = 2.0`, `capture_rlog_step = 4`), monotonic workspace ratcheting, real C11 `232 B` `OECP-2` code-test witnesses (`C7EvidenceStore`), and real multi-file C11 `LlbWorldStm` + `LlbOmegaTx` 2PC commits verified on `PROMOTE_LANE` by `session_v2_unified --transactional`.

### 4.1 Two-Stage Execution & Horizon Amendment Rule

1. **Stage 1 (6-Task Diverse Calibration Canary — `CANARY_DIAGNOSTIC` only):** Run the 6 canary tasks (1 per domain) across all 3 arms under Campaign T (`4,096` physical decode rows/task) and Campaign W (`30.0 s`/task) to measure base coding solve rate, patch-syntax error rate, and truncation rate.
2. **Pre-Declared Horizon Switch Rule:** If Stage-1 canary truncation (`finish == "length"`) exceeds 15% across arms on `D = 256`, the full 24-task showdown switches uniformly across all 3 arms to `D = 512` (`arm0_flat_d512: B=1, D=512`; `arm1_bon_b2: B=2, D=512`; `arm2_omega_b2: B=2, D=512`, keeping `B * D = 1,024` within SWA slack at `0 B` added KV) via a dated SHA-256 amendment before any non-canary task runs.
3. **Stage 2 (Full 24-Task Dual-Campaign Showdown):** Evaluated strictly by `omega/c7_code_arena/judge_code.py` under Verdict Gates v2 (`B = 4,000` paired bootstrap resamples, `seed = 20261016`, task-level and 6-domain cluster CI90, exact 1-sided/2-sided McNemar, hidden-grounded gain `G_i`, and right-censored effort ratios).

---

## 5. Verdict Gates v2 Classification Criteria (Full 24-Task Stage 2)

- **`PASS_POWER`:** In BOTH Campaign T (`4,096` physical rows/task) and Campaign W (`30.0 s`/task), `arm2_omega` achieves strictly positive paired solve-rate or hidden-grounded gain superiority (`CI90` lower bound `> 0`) against BOTH `arm0_flat` and `arm1_bon`, with zero structural or meter-reconciliation errors and zero regression on hidden pass integrity.
- **`PASS_EFFICIENCY`:** Solve rate is non-inferior (`CI90` lower bound `>= -0.05`, no significant loss) while right-censored effort or cohort cost-per-solve drops by at least 25% (`ratio CI90` upper bound `<= 0.75`) in both campaigns.
- **`PASS_SILICON_ONLY`:** `arm2_omega` beats `arm0_flat` on wall-clock Campaign W via batch throughput but does not separate from `arm1_bon` or `arm0_flat` on equal-row Campaign T.
- **`UNRESOLVED`:** Near-tie or single-task flip noise (`CI90` straddles zero without catastrophic regression).
- **`KILL_POLICY`:** `arm2_omega` regresses significantly below `arm0_flat` or `arm1_bon` (`CI90` upper bound `< 0`).
- **`INVALID`:** Any provenance, manifest/hidden hash, STATS meter reconciliation, C11 dual-compiler hidden check, `232 B` witness, or `LlbOmegaTx` artifact verification failure.

---

## 6. Amendment A1 (`2026-12-27T03:45:00Z` — Calibrated `D = 1,792` Horizon & Budget Scaling)

- **Base Preregistration SHA-256:** `250a92a4fa12a0007450b1f2e08f694cdb3f40c67d1dc2948730c33e5adce1e2`
- **Triggering Calibration Evidence (`0` scored multi-arm runs completed):**
  1. Initial `arm0_flat` Campaign T canary run at `D = 256` hit **`96/96` (`100.0%`) truncation (`finish == "length"`)**, exceeding the preregistered `15%` horizon-switch trigger in Section 4.1.
  2. Follow-up 3-task `D = 1,024` diagnostic probe (`task-1643`) confirmed stock `Gemma-4 26B` one-shot solved `c11_mem_tlv_parser` (`PASS 6/6` under `clang-21` ASan/UBSan in `834` tokens), while `py_proto_http_chunked` and `num_bit_f16_rtne` emitted valid `SEARCH/REPLACE` patches truncated ~15 lines short at `1,024` tokens (~1,200–1,400 tokens needed).
- **Uniform Pre-Scored Amendment (Applied Identically Across All 3 Arms):**
  1. **Horizon & SWA Geometry:** All three arms switch uniformly to **`D = 1,792`** using `--swa-cap 8192` (`C - W = 7,168` suffix slots; `arm0_flat_d1792: B=1, D=1792`; `arm1_bon_d1792: B=4, D=1792`; `arm2_omega_d1792: B=4, D=1792`; `B * D = 7,168 <= 7,168`; `LLB_OMEGA_TX_MAX_TOKENS = 2048u`).
  2. **Matched Dual Budgets:** Scaled to accommodate multiple complete `1,792`-token rounds across all 3 arms:
     - **Campaign T:** `16,384` physical decode rows per task (reconciled against server `STATS`).
     - **Campaign W:** `60.0 s` end-to-end monotonic wall-clock per task.
  3. **Prompt Grammar Parity:** Prompt instructions list both `SEARCH/REPLACE` and `FULL_FILE` formats identically across all 3 arms (still zero task hints, zero hidden test exposure, identical fail-closed parser).

---

## 7. Amendment A2 (`2026-12-30T05:30:00Z` — Certified Engine V2.1 `D = 3,072` & Astra Forensic Closure)

- **Prior Preregistration + A1 SHA-256:** `10594d93655c0a321630bbf6adec4230f8a357fbc6c94b7a4a2ee719935600a0`
- **Triggering Diagnostic Evidence (`0` full 24-task trials run; A1 6-task calibration canary `CANARY_DIAGNOSTIC` only):**
  1. Independent forensic audit ([c7_code_canary_forensic_astra.md](../astra_reviews/c7_code_canary_forensic_astra.md)) proved `144/169` (`85.2%`) Campaign T A1 canary attempts never reached the public verifier: `46` rejected by the `FILE:` colon mismatch (`=== FILE: <name> ===` vs `FILE <name>`), `97` truncated at `D = 1,792` (including `31` shortened `< 1,024`-token final rounds; exact BPE tokenization showed `py_algo_regex_nfa` requires `2,212` `FULL_FILE` / `3,138` `SEARCH/REPLACE` tokens and `num_bit_f16_rtne` requires `1,103` / `1,943` tokens), and `12/13` repulsive censors misfired on syntax/truncation errors instead of verified test failures.
  2. Engine V2.1 (`feat/minsky-omega-v2.1-unbounded` @ `646d4d6`, fast-forward merged onto `feat/minsky-omega-v2-unified`; base `eureka-minsky-register` untouched @ `cafba10`) replaces the V2.0 shared SWA ring with `O(B × W)` per-lane circular SWA rings (`800 MiB` at `B_max = 4` vs `6.25 GiB` OOM) and heap-backed `16k`/`64k` `LlbOmegaTx`, certified live on RTX 3090 up to `B = 4, D = 4,096` (`181.67 tok/s`, `0.997 ms` promote, `3.07 GiB` free VRAM, `4/4` lanes bit-exact at `D = 1,040`, `4/4` NVIDIA `compute-sanitizer` tools clean with `0` errors/hazards; [Report #2](../receipts/v21-unbounded-swa/REPORT.md)).
  3. Second independent pre-A2 audit ([v21_silicon_and_amendment_a2_astra.md](../astra_reviews/v21_silicon_and_amendment_a2_astra.md)) caught and required closure of `P0-01..P0-07` before launch: strict `batch.root_pos` & predecessor position binding in `session_v21_r3` and `run_code_arena.py`, `branch_token_cap` (`16,384`) vs `history_token_cap` (`65,536`) separation, `judge_code.py` serial-control detection (`arm0_flat_d3072`), reconciled verdict thresholds, strict pre-commit Campaign W deadline discipline, mandatory `STATS` + seed + commit-file validation, and physical hidden-test isolation (`build_public_tasks()` during live GPU search with `--skip-hidden-grade`, followed by offline `--grade-only`).
- **Frozen Amendment A2 Provenance & Geometry (Applied Identically Across All Arms):**
  - **Engine Commit:** `646d4d6` (`feat/minsky-omega-v2-unified`, base `eureka-minsky-register` untouched @ `cafba10`)
  - **Pinned Session Binary SHA-256:** `44407cfe7f8ec8b1c3484ee26cb4cb0773731f64d8d8a5ee886624fcc8fa04a6` (`session_v21_r3`, Clang-21 `-O2 -std=c11 -Wall -Wextra -Werror -Wframe-larger-than=16384 -ffp-contract=off`)
  - **Pinned V2.1 C11 Bridge SHA-256:** `ee3b9564b25b56dce317911ae12f18f3792241ddb75b50113a316c6e35aa58e9` (`branch_token_cap = 16,384`, `history_token_cap = 65,536`)
  - **Engine Flags:** `--gguf /mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf --ctx 24576 --unbounded-swa 4 --fold` (`--transactional` on Omega & ablation arms), `T = 0.7`, `seed = 20261227`.
  - **Primary Matched Trio (`D = 3,072`):**
    1. `arm0_flat_d3072` (`B = 1, D = 3,072`, serial iterative refinement + monotonic ratchet + structured failure feedback)
    2. `arm1_bon_d3072` (`B = 4, D = 3,072`, parallel Best-of-4 independent proposals, `alpha = 0.0`, cached starter verify, no ratchet)
    3. `arm2_omega_d3072` (`B = 4, D = 3,072`, `G4SuffixBatch`, `G4AgencyBank` Hadamard `alpha = 0.35`, `seed = 0x51600727`, verified-assertion-failure-only repulsive censors `eta = 4.0, max_abs = 2.0, capture_rlog_step = 4`, monotonic ratchet, C11 `232 B` OECP-2 witnesses, and root-position-bound multi-file `LlbWorldStm` + `LlbOmegaTx` 6-seal 2PC durable workspace + token-tape commits verified on `PROMOTE_LANE`)
  - **Registered Matched-Seed Ablations (`D = 3,072`):** `a2_r_d3072` (`alpha = 0.0`, repulsion off) and `a2_h_d3072` (`alpha = 0.35`, repulsion off) for isolating ratchet/2PC vs Hadamard vs repulsion.
  - **Matched Dual Budgets:**
    - **Campaign T:** `24,576` physical decode rows per task (`8` full `3,072`-token proposals on Flat; `2` full `4 × 3,072` rounds = `8` full proposals on BoN/Omega; identical `1,024`-token minimum remainder guard; strict `STATS` reconciliation).
    - **Campaign W:** `150.0 s` end-to-end monotonic wall-clock per task (strict pre-generation, pre-verification, and pre-commit deadline checks; zero post-deadline durable commits; discarded post-deadline work logged explicitly).
  - **Reconciled Executable Verdict Rules (`judge_code.py` aligned 1:1 with Section 5):**
    - `PASS_POWER`: In BOTH Campaign T and Campaign W, `arm2_omega_d3072` achieves `strong_solve` (`wins - losses >= 3`, paired `CI90_lo > 0`, 1-sided exact McNemar `p <= 0.05`) AND `strong_gain` (`delta_gain CI90_lo >= 0.05`) against BOTH `arm0_flat_d3072` and `arm1_bon_d3072`, with zero integrity/meter errors.
    - `PASS_EFFICIENCY`: Non-inferior quality (`delta_solve CI90_lo >= -0.05`, `delta_gain CI90_lo >= -0.05`, `vg4 CI90_lo >= 0.95`) AND `>= 25%` cost/effort reduction (`ratio CI90_hi <= 0.75`: cohort cost-per-solve in T, right-censored effort in W) vs BOTH controls in BOTH campaigns.
    - `PASS_SILICON_ONLY`: In Campaign W, `arm2_omega_d3072` achieves strong solve or non-inferior `<= 0.75` efficiency superiority over `arm0_flat_d3072` without separating from `arm1_bon_d3072` on solve, gain, or non-inferior `<= 0.75` efficiency.
    - `KILL_POLICY`: Significant solve regression (`losses - wins >= 3`, `CI90_hi < 0`, 2-sided McNemar `p <= 0.05`), gain regression (`CI90_hi <= -0.05`), VG4 point kill, or cost/latency blowup (`CI90_lo > 1.15` on W vs any control, or on T vs matched-batch `B = 4` control or when losing solves vs serial `B = 1`, when `wins <= losses` and not achieving `strong_solve` or `strong_gain`).
    - **Cohort Reporting Discipline:** The 6-task calibration canary remains strictly `CANARY_DIAGNOSTIC`; the Stage-2 24-task showdown reports BOTH the complete 24-task cohort AND the strictly unexposed 18-task held-out subset separately.

---

## 8. Amendment A3 (`2026-12-30T08:36:00Z` — Certified Engine V2.2 Resumable 512-Step Chunks, Unbiased `α = 0.0`, Compact Grammar, Negative Memory Ledger & Dual-Cohort Gate)

- **Prior Preregistration + A2 SHA-256:** `6b37ca7cb0f78002dd94be886e842645134e85de62f7e59cf629e5e589407103`
- **Triggering Diagnostic Evidence (`0` full 24-task trials run; A2 6-task calibration canary `CANARY_DIAGNOSTIC` only; [Report #3](../receipts/c7-code/canary-6task-a2/REPORT.md)):**
  1. The pre-registered `α = 0.0` ablation (`a2_r_d3072`) causally proved that Hadamard router perturbation (`α = 0.35`) degraded syntax/compile hygiene and slowed search: turning `α` to `0.0` cut Campaign T wall time by `107.6 s` (`632.8 s -> 525.2 s`, `182.7 tok/s`, `2.07×` faster than Flat's `1,084.8 s`), tripled compile cleanliness (`6 -> 2` compile errors), restored `3/6` public passes, and outperformed Flat in Campaign W (`0.5056` vs `0.4333` hidden-grounded gain at `182.2 tok/s`).
  2. Two Socratic architecture passes with `gpt-6.3-astra xhigh` ([Pass 1](../astra_reviews/socratic_pass1_v22_architecture_astra.md), [Pass 2](../astra_reviews/socratic_pass2_v22_convergence_astra.md)) diagnosed the three remaining bottlenecks preventing Omega from separating over Best-of-4: (a) synchronous `3,072`-step monolithic decoding trapped fast solving lanes behind slow/looping siblings (`~22 s` stalls) and exceeded Campaign W chunk headroom; (b) unconstrained `SEARCH/REPLACE` prose/comments inflated token lengths on `<= 220`-line single-file tasks; and (c) multi-round feedback lacked structured cross-round anti-repetition memory and coverage-diverse exploration.
  3. **Engine V2.2 (`2b579a3` on `feat/minsky-omega-v2-unified`; base `eureka-minsky-register` untouched @ `cafba10`)** implemented 512-step resumable `GENERATE_BATCH` / `CONTINUE_BATCH` streaming, deterministic `loop_retire` (6 consecutive non-blank protocol-marker lines or `4 × 32`-token exact cycle), early `PROMOTE_LANE` of verified passing lanes while siblings remain active, and deadline-aware crash-safe `llb_omega_tx_publish_with_deadline()`. Certified live on RTX 3090 ([v22_rtx3090_cert_full.json](../receipts/v22-resumable/v22_rtx3090_cert_full.json)): `B = 4 / 2 / 1` split vs uninterrupted across SWA wrap (`D = 1,040 > W = 1,024`) 100% lane-ID & `32/32` continuation bit-exact, `early_promote_while_yielded_32exact: true`, `transactional_early_promote_verified: true`, `transactional_early_promote_32exact: true`, `final_graph_resets: 0`, `335/335` Btrfs `SIGKILL` + deadline recovery tests, `296/296` ASan/UBSan/LSan tests, Valgrind `0` errors / `0 B` lost, `4/4` NVIDIA `compute-sanitizer` tools clean.
  4. Independent Pre-A3 audits ([audit](../astra_reviews/v22_pre_a3_audit_astra.md), [recheck 1](../astra_reviews/v22_pre_a3_recheck_astra.md), [recheck 2](../astra_reviews/v22_pre_a3_recheck2_astra.md), [final clearance](../astra_reviews/v22_pre_a3_clear_astra.md)) stamped **`CLEAR_FOR_A3`** (`5/5` blockers closed, `31/31` judge controls, `9/9` E2E tests, `16/16` archived A2 CAS chains verified).
- **Frozen Amendment A3 Provenance & Geometry (Applied Strictly Prior to Any V2.2 GPU Run):**
  - **Engine Commit:** `2b579a39aeeefb336b4c7aeae507845ca08a16ae` (`feat/minsky-omega-v2-unified`; base `eureka-minsky-register` untouched @ `cafba109ff045e963f2bfca802760bb9b5cffa78`)
  - **Pinned Session Binary SHA-256:** `d72b786d4351b293b6b53081dd06e6471f173ec3494fceb61007b90eeafbdefc` (`session_v22_unified`, Clang-21 `-O2 -std=c11 -Wall -Wextra -Werror -Wframe-larger-than=16384 -ffp-contract=off`)
  - **Pinned V2.2 C11 Bridge SHA-256:** `8447d447a97a92055fcc723a9c8370f3536c684d2038f6f33a1a4e49c33f89ed` (`libllb_c7_tx_c48b46dc9348.so`, `llb_c7_omega_tx_commit_files_ex` deadline-aware 2PC)
  - **Physically Isolated Public Projection SHA-256:** `ea47042bbf82229b12bdf93961600fef8721ac9cb90c5d314b7a92701eccff61` (`omega/c7_code_arena/public_tasks_projection.json`, `0` private task module imports during live search; `MANIFEST_SHA256 = f7ee99b39922be32aa6f167635a582bc0ddddab616cb3c3640498f32322738ce`, `HIDDEN_SHA256 = b9a8b83c1ff9c0770f9a134acd10fd72ab67577bbe1af5cae586ede9835905a7`)
  - **Engine Flags:** `--gguf /mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf --ctx 24576 --unbounded-swa 4 --fold` (`--transactional` on Omega & ablation arms), `T = 0.7`, `seed = 20261227`.
  - **Uniform V2.2 Upgrades Shared Identically Across All 3 Primary Arms (`D = 3,072`, `α = 0.0`, Repulsion Off):**
    - Starter-determined compact patch grammar (`FULL_FILE` for single-file tasks `<= 220` starter lines: `12` tasks; `SEARCH/REPLACE` otherwise: `12` tasks; no explanatory code comments; strict parser enforcement of `allowed_format`).
    - 512-step resumable `GENERATE_BATCH` / `CONTINUE_BATCH` streaming with `loop_retire = True`, immediate verified full-pass early exit, and post-prefill Campaign W chunk reserves calibrated on non-arena silicon (`B = 1: 6.5 s` [`5.286 s` measured @ `96.86 tok/s`]; `B = 2: 9.0 s` [`7.691 s` measured @ `133.14 tok/s`]; `B = 4: 12.5 s` [`10.924 s` measured @ `187.48 tok/s`]).
    - Mandatory `--skip-hidden-grade` during live GPU search, followed by separate offline `--grade-only` disjoint hidden evaluation (`gcc -O3` + `clang-21` ASan/UBSan for C11; `python3 -I -B` for Python).
  - **Primary Matched Trio (`V2.2`):**
    1. `arm0_flat_v22` (`B = 1, D = 3,072`, 512-step resumable single-lane iterative refinement + monotonic ratchet + structured failure feedback)
    2. `arm1_bon_v22` (`B = 4, D = 3,072`, 512-step resumable parallel Best-of-4 independent proposals from starter workspace, verified full-pass early exit, no ratchet)
    3. `arm2_omega_v22` (`B = 4, D = 3,072`, `4 -> 2 -> 2` adaptive width, 512-step resumable streaming + early verified promote, `OmegaNegativeLedger` structured anti-repetition memory `<= 960 chars`, 1 Pareto-incomparable alternate branch ranked after global incumbent update with task-level cap `pareto_alt_revisits < 1`, real C11 `232 B` OECP-2 witnesses, and deadline-aware crash-safe `LlbWorldStm` + `LlbOmegaTx` 2PC commits cryptographically verified end-to-end via `OMCM0002 -> OMRD0001 -> witness_232b.bin -> workspace_cid`)
  - **Registered V2.2 Diagnostic Ablations:** `a2_w4_v22` (fixed `B = 4`, adaptive width off) and `a2_nl_v22` (adaptive width on, Negative Memory Ledger & Pareto alternate off).
  - **Matched Dual Budgets:** Campaign T = `24,576` physical decode rows/task; Campaign W = `150.0 s` monotonic wall-clock/task (zero late durable commits permitted: `publish_mono_ns <= dir_fsync_mono_ns <= promote_ack_mono_ns <= task_deadline_mono_ns`).
  - **Dual-Cohort Generalization Gate (`--require-unexposed-cohort`):**
    - Stage 1 runs the 6-task V2.2 canary strictly as a `CANARY_DIAGNOSTIC` operational & integrity check (`0` tuning against canary solve outcomes permitted after A3 freeze).
    - Stage 2 runs the full 24-task dual-campaign showdown (`T` and `W`) and requires the Verdict Gates v2 classification predicate to hold on **BOTH** the full 24-task cohort **AND** the strictly unexposed 18-task held-out cohort (`judge_code.py --verify-tx-files --require-unexposed-cohort --expected-projection-sha256 ea47042bbf82229b12bdf93961600fef8721ac9cb90c5d314b7a92701eccff61`).
