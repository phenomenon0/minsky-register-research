# Pre-Registration: Ceiling 6.0 Verified Comparator-Network Power Research Arena (`C6-ARENA`)

| Provenance Field | Frozen Value |
|---|---|
| Pre-Registration ID | `2026-12-26-c6-power-arena` |
| Date Frozen (UTC) | `2026-12-26` (strictly prior to any scored `C6-ARENA` model execution) |
| Author | `scout-frontier` |
| Architectural Authority | `omega/astra_reviews/c6_round1_socratic_architecture.md` (`sha256: b1ab990fefcba4af801ba70d44b87a28cdcfe774ed0a0ce87540e16d1615178a`), Sections 13 to 19 |
| Frozen 20-Task Manifest SHA-256 | `3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83` (64-hex digest verified independently on CPU) |
| Target Model | `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (17,090,276,672 B; full-file SHA-256 `87121467dee16160e5678be823187079784ccda8f20d3ad2f77a77739581a148`) |
| Hidden Non-Binary Suite SHA-256 | `020d58e3a4da6cb74349213ce2e655b3a2660f2bbbf9f34dfc4f7a0115b7293b` (`4,108` disjoint non-binary `uint16_t` vectors/task, `82,160` total) |
| Amendment A1 (Pre-GPU Repulsive & Wire Freeze) | Appended `2026-12-26T17:35:00Z` (`0` model trials run; freezes `capture_rlog_step = 4`, failed-lane selection rule, hidden-suite SHA-256, and commit-before-promote order over base `sha256: 99b99155b815321cd76ee97c5e3be5bd7ea147e91dd3c10ea50f07597a3a7edb`) |
| Amendment A2 (Uniform `D = 256` Horizon & Syntax Spec) | Appended `2026-12-27T01:02:00Z` (`0` scored 20-task trials run; motivated by `DEV_SMOKE_ONLY` mini-canary `D = 128` truncation; sets uniform `D = 256` [`B = 1` serial, `B = 4` parallel = `1,024` SWA slack] and identical zero-hint grammar example across all 3 arms over A1 `sha256: f61a493d54665ee43c40acc00bb5bcbabe723d48bcad9f9d6fb41d84a9ece392`) |
| Target Hardware | Single NVIDIA GeForce RTX 3090 (`sm_86`, 24 GiB VRAM) + AMD Ryzen 7 7700X (8 verification workers) |

---

## 1. Scope, Zero-Trial Freeze, and Task Manifest Commitment

Zero model inference trials have been executed on any comparator-network task when this preregistration is frozen. All 20 task specifications, binary solve targets, proposal limits, public and hidden oracles, three-arm configurations, dual compute budgets, and Verdict Gates v2 superiority thresholds are fixed below prior to model execution.

### 1.1 Canonical 20-Task Manifest (`3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83`)

The task suite crosses five wire widths `n in {8, 9, 10, 11, 12}` with four ascending zero-based rank specifications (`sort`, `low3`, `median`, `extrema`). Every task starts from odd-even transposition sort with `n` alternating adjacent-comparison passes starting at `(0,1),(2,3),...`, yielding initial comparator cost `C_0(n) = n * (n - 1) / 2`.

Canonical manifest serialization uses UTF-8 with one LF-terminated row per task, ordered by ascending width `8..12` and within each width by `sort`, `low3`, `median`, `extrema`:

```text
family|width|comma-separated-output-ranks|network|target
```

Each compare-exchange `(i, j)` with `0 <= i < j < n` is encoded as two lowercase hexadecimal wire digits without separators. `scout-frontier` independently generated all 20 rows on CPU and verified exact agreement with Astra Section 14's 64-character SHA-256 digest `3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83` (board summary `#94` omitted six interior hex characters `e6f9b8`; the 64-character digest above is authoritative). The task loader (`omega/c6_arena/tasks.py`) must recompute and assert this exact SHA-256 before launching any trial.

### 1.2 Frozen Binary Solve Thresholds and Non-Model Algorithmic Baseline Disclosure

Binary solve targets `T_i` apply integer-floored comparator reductions of at least 15% (`sort`), 25% (`low3`), 30% (`median`), and 40% (`extrema`) relative to `C_0(n)`. Both Astra (Section 14) and `scout-frontier` independently verified 20-of-20 target feasibility via exhaustive Knuth 0-1 bit-parallel checking across all `2^n` binary inputs. Deterministic non-model baselines used padded Batcher odd-even merge sort with backward dependency pruning, plus direct min/max or Pohl `floor(3n/2) - 2` pairwise extrema tournaments:

| Width `n` | Start `C_0(n)` | `sort` Target `T_i` (Batcher Ref) | `low3` Target `T_i` (Pruned Batcher Ref) | `median` Target `T_i` (Pruned Batcher Ref) | `extrema` Target `T_i` (Astra / Tournament Ref) |
|---:|---:|---:|---:|---:|---:|
| 8 | 28 | `<= 23` (19) | `<= 21` (15) | `<= 19` (17) | `<= 16` (13 / 10) |
| 9 | 36 | `<= 30` (28 / 26) | `<= 27` (22 / 20) | `<= 25` (24 / 22) | `<= 21` (15 / 12) |
| 10 | 45 | `<= 38` (32 / 31) | `<= 33` (24 / 25) | `<= 31` (27) | `<= 27` (17 / 13) |
| 11 | 55 | `<= 46` (38 / 37) | `<= 41` (28) | `<= 38` (32 / 31) | `<= 33` (19 / 15) |
| 12 | 66 | `<= 56` (42 / 41) | `<= 49` (30 / 31) | `<= 46` (35) | `<= 39` (21 / 16) |

Mandatory disclosure rule: all deterministic non-model constructions above are strictly withheld from model prompts and reported alongside the three model arms as a fourth non-model algorithmic control. Clearing `T_i` demonstrates superior model-guided search under matched compute budgets; any claim of algorithmic discovery beyond classical constructions requires beating the deterministic reference counts above (reported separately as percentage beating deterministic construction).

---

## 2. Proposal Grammar, Dual Oracles, `232 B` Witness Schema, and Ratchet Law

### 2.1 Bounded Proposal Grammar

Models emit bounded network-edit programs terminated by `\nEND` (using half-open comparator indices `[a, b)` applied sequentially to the current incumbent, or `FULL` replacement):

1. Allowed commands: `DELETE a b`, `REPLACE a b <hexpairs>`, `INSERT idx <hexpairs>`, or `FULL <hexpairs>`, followed by `END`.
2. Hard limits: at most 8 edit commands per proposal; at most 96 comparators after application; wire indices strictly `0 <= i < j < n`; zero execution of model-authored C or shell code.
3. Error isolation: malformed syntax, out-of-range indices, or length violations reject the candidate without mutating the incumbent and classify strictly as `LLB_EV_EXEC_ERROR` (zero mathematical refutation power).
4. Pre-campaign token-length check: measure tokenized proposal lengths on disjoint development widths (`n in {6, 7}`). Primary parallel runs use `B = 8`, `D = 128`. Any uniform switch to `B = 4`, `D = 256` for a predefined task class must be appended as a hashed amendment before the first scored model call.

### 2.2 Public Knuth 0-1 Bit-Parallel Oracle and `232 B` Proof Witnesses

1. Public verification (`omega/c6_arena/network_oracle.py`): evaluates all `2^n <= 4,096` binary inputs bit-parallel (`low = left & right`, `high = left | right`) against precomputed rank threshold truth tables. If every required rank matches on all `2^n` inputs, the oracle records comparator count `C`, dependency depth, and trusted canonical C11 emission. Otherwise it emits the first deterministic failing binary input mask together with expected and observed output masks.
2. `llb_proof_dag.h` 232-byte witness extension (`168 B` envelope + `48 B` body + `16 B` seal = `232 B`):
   - `LLB_CHK_NETWORK_CORRECT = 4u` and `LLB_CHK_NETWORK_COUNTEREXAMPLE = 5u`.
   - `48 B` body layout: `32 B` canonical candidate CID, `2 B` binary input mask, `2 B` expected output mask, `2 B` observed output mask, `2 B` required rank mask, `2 B` comparator count, `2 B` dependency depth, and `4 B` schema flags. Receivers resolve the candidate object by CID and independently rerun the oracle or reproduce the failing input.

### 2.3 Disjoint Hidden C11 Implementation-Fidelity Oracle

Before any model call executes, `omega/c6_arena/export_c11.py` freezes and SHA-256 hashes a disjoint hidden test suite per task (inaccessible throughout search and excluding all binary vectors):

1. Deterministic `uint16_t` non-binary boundary vectors (all-equal, duplicate-heavy, strictly ascending, strictly reversed, `0`/`65535` extremes, and alternating patterns) plus `4,096` seeded random non-binary `uint16_t` vectors per task.
2. Post-campaign evaluation compiles the frozen incumbent history via the trusted C11 emitter under both `gcc 15.2.1 -O3` and `clang-21 -fsanitize=address,undefined -fno-sanitize-recover=all`, checking every output rank against an independent scalar order-statistic reference and reconstructing comparator cost from the canonical network.
3. Integrity rule: never substitute a backup candidate if a final incumbent fails hidden evaluation. Any disagreement between the public Knuth 0-1 checker and compiled hidden C11 execution classifies the run as `INVALID` (implementation-integrity failure).

### 2.4 Monotonic Ratchet and Single-Winner `LlbOmegaTx` Publication

Incumbent cost evolves strictly monotonically across rounds `t`:

`C_{t+1} = min(C_t, min_{j in V_t} C_{t,j})`

where `V_t` is the set of independently verified valid proposals in round `t`. Only strictly lower comparator count (`C_{t,j} < C_t`) replaces the incumbent (tie-breaking among simultaneous round winners by dependency depth, then canonical candidate CID; equal-comparator depth improvements are logged without neutral-cost incumbent cycling). Winning rounds revalidate candidate and parent epoch, prepare and publish one `LlbOmegaTx` transaction (`C6-TX` zero-pointer `publish` + `g4_suffix_promote_prefix`), and advance from the committed neural continuation. Failed rounds abort the suffix batch, retain checked counterexamples in the task-scoped `LlbEvidenceStore` partition, update the repulsive censor policy, and charge the full launched physical batch work. Splicing edits across two sibling branches without a fresh proposal and verification round is forbidden.

---

## 3. Three-Arm Experimental Design and Dual Matched Budgets

### 3.1 Common Frozen Configuration

All three primary arms share `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, `ctx_cap = 12,288`, flat folded global KV, zero fine-tuning or LoRA, identical candidate grammar and public oracle, and 8 CPU verification workers. All arms apply identical deterministic context-renewal rules on context exhaustion (charging all renewal prefills) and **matched primary sampling temperature `T = 0.7`**. Matching `T = 0.7` prevents full-vocabulary logit-projection overhead from confounding search quality; pure greedy `T = 0.0` AgencyBank is evaluated separately in Ablation `A2-G`.

1. **Arm 0 (Flat Sequential Refinement, `B = 1`, `T = 0.7`):** Single-lane session receiving task specification, current best verified incumbent, public verification result, and bounded recent failure feedback; preserves the best verified incumbent across turns.
2. **Arm 1 (Naive Parallel Best-of-N, `B = 8`, `D = 128`, `T = 0.7`):** Stock routing (`alpha = 0.0`) with 8 independent deterministic RNG streams keyed by `(task, trial, generation, proposal, lane)`. Proposes edits from the unchanged initial task and starting network `C_0(n)` without cross-generation incumbent conditioning or counterexample sharing; scores the best verified network discovered across the budget.
3. **Arm 2 (Full Minsky-Omega Ceiling 6.0, `B = 8`, `D = 128`, `T = 0.7`):** Lane 0 runs unbiased (`alpha = 0.0`) while Lanes 1..7 load the orthogonal `AIM-516` `G4AgencyBank` (`seed = 0x51600128`, `alpha = 0.35`, layers `6..24`, `mu = 15`, `sigma = 4`). Failed generations record checked counterexamples in C11 `LlbEvidenceStore` (`LLB_CHK_NETWORK_COUNTEREXAMPLE`), check `LlbProofDag` obligations, and compile repulsive router-censor updates (`eta = 4.0`, `max_abs = 2.0`) at preregistered round boundaries; strictly improved winners commit atomically through `LlbOmegaTx` and `g4_suffix_promote_prefix`.

### 3.2 Two Independently Matched Budget Campaigns

All 20 tasks execute under two separate budget campaigns (model warmed and binaries compiled before scored timing begins; cold-start reported separately):

1. **Campaign T (Matched Physical Generated Work):** `4,096` physical decode rows per task across all three arms. Every `B = 8` step charges `8` physical rows (`1,024` rows for a full `D = 128` burst) regardless of early per-lane `END`/EOS stops or batch aborts; only unlaunched steps after global task termination remain unspent.
2. **Campaign W (Matched Elapsed Wall-Clock Time):** `24.000 s` monotonic wall-clock time per task across all three arms, enclosing task prefill, GPU sampling/sync, CPU verification, `WorldSTM` staging, censor/policy compilation, feedback formatting, `LlbOmegaTx` prepare/publish, and any context-renewal prefills. Only verified incumbents whose `LlbOmegaTx` commit (or Arm 0/1 verified recording) finishes at or before `24.000 s` count toward `S_i` and `G_i`; unfinished in-flight batches are discarded while their consumed work stays recorded.

---

## 4. Verdict Gates v2 Outcomes, Survivor-Bias Rules, and Decision Table

### 4.1 Primary Outcomes and Paired Resampling (`B = 4,000`, `seed = 20261016`)

For task `i in {0..19}` with initial cost `C_{0,i}`, target `T_i`, and final hidden-oracle-verified incumbent cost `C_i`:

1. Binary solve indicator: `S_i = 1` if complete verification passes and `C_i <= T_i`, else `0`.
2. Normalized comparator reduction: `G_i = (C_{0,i} - C_i) / C_{0,i}` (`G_i = 0` if no valid improvement beat `C_{0,i}`).
3. Paired differences for comparator `A in {0, 1}`: `Delta_S(2, A) = mean(S_{2,i} - S_{A,i})` and `Delta_G(2, A) = mean(G_{2,i} - G_{A,i})`, evaluated via 4,000 paired task-index bootstrap resamples (`seed = 20261016`, 5th/95th percentile `CI90`) plus a width-cluster bootstrap sensitivity interval over the 5 width groups.
4. Directional solve superiority: let `w` be tasks solved by Arm 2 and failed by Arm `A`, and `l` be tasks solved by Arm `A` and failed by Arm 2. Compute exact one-sided McNemar `p = P[Bin(w + l, 0.5) >= w]` and print two-sided McNemar alongside for historical comparability.
5. Survivor-bias-free efficiency metrics: unsolved tasks are right-censored at `4,096` physical rows (Campaign T) and `24.000 s` (Campaign W) for restricted mean work/time to threshold. Cohort efficiency is `tokens_per_solve = (sum_{i=0}^{19} charged_rows_i) / (sum_{i=0}^{19} S_i)` and `wall_per_solve = (sum_{i=0}^{19} elapsed_s_i) / (sum_{i=0}^{19} S_i)` (reported as `inf` / undefined, never `0`, if an arm achieves zero solves).

### 4.2 Frozen Verdict Gates v2 Classification Table

| Criterion | `PASS_POWER` Requirement (vs BOTH Arm 0 and Arm 1, BOTH Campaigns T & W) | `KILL_POLICY` / `INVALID` Trigger |
|---|---|---|
| Structural & Hidden Integrity | `100%` `LlbOmegaTx`, proof, work-meter, and hidden C11 (`gcc -O3` + `clang-21` ASan/UBSan) checks pass (`0` public/hidden mismatches) | Any accepted invalid network, cross-branch splice, hidden-oracle mismatch (`INVALID`), or budget overrun |
| Verified Solve Superiority | Net `Delta_S >= +2/20` (`+0.10`), paired `CI90_lo(Delta_S) > 0`, and exact 1-sided McNemar `p < 0.0125` | Paired `CI90_hi(Delta_S) < 0` with significant reverse loss |
| Normalized Cost Gain | Paired `CI90_lo(Delta_G) >= +0.05` (`+5.0` percentage points of `C_0` saved) | Paired `CI90_hi(Delta_G) <= -0.05` |
| Quality Preservation (`V-G4`) | Paired relative score `CI90_lo >= -1.0%` against each nonzero baseline | Point relative score outside `-1.0%` tolerance without superiority |
| Time & Token Efficiency | `CI90_hi(time_to_solve_ratio) <= 0.90` (W) and `CI90_hi(tokens_per_solve_ratio) <= 0.90` (T) | Point ratio `> 1.15` without verified quality gain |

Overall campaign classification follows Section 18.5 strictly:
1. `PASS_POWER`: structural integrity holds and Arm 2 satisfies Solve Superiority and Normalized Cost Gain against both Arm 0 and Arm 1 across Campaigns T and W.
2. `PASS_SEARCH_EFFICIENCY`: structural integrity holds, quality preservation (`V-G4 >= -1.0%`) holds against both controls, and efficiency upper bounds (`<= 0.90`) pass without meeting full `PASS_POWER` solve counts.
3. `PASS_SILICON_ONLY`: parallel execution beats Arm 0 (`Flat B=1`) without establishing a structured-search advantage over Arm 1 (`Naive Parallel B=8`).
4. `UNRESOLVED`: structurally valid experiment with inconclusive paired confidence intervals.
5. `KILL_POLICY` or `INVALID`: triggered by any right-column failure above.

Statistical-power disclosure (Astra Section 18.6): on 20 tasks with zero losses (`l = 0`), exact one-sided McNemar `p < 0.0125` requires at least `w = 7` exclusive wins (`p = 0.0078125`; `w = 6` yields `0.015625`). Even at a true 30% zero-loss win probability, `P[Bin(20, 0.30) >= 7] = 39.2%`; hence `N = 20` is a high-effect discovery test, and moderate positive effects landing in `UNRESOLVED` require a separately preregistered expanded task cohort rather than post-hoc threshold relaxation.

---

## 5. Ordered Post-Primary Causal Ablations and Anti-Gaming Rules

After the three primary arms complete all 20 tasks under Campaigns T and W, execute six causal ablations in fixed order. Run `A2-R` (ratchet + feedback retained, `G4AgencyBank` disabled), `A2-H` (`AIM-516` Hadamard bank retained, repulsive censor disabled), and `A2-G` (pure `T = 0.0` greedy `G4AgencyBank`). Follow with `A2-E` (incumbent ratchet retained, historical counterexample propagation omitted), `A2-T` (transient in-memory state control isolating durable `LlbOmegaTx` wall cost), and `A2-B4` (`B = 4`, `D = 256` under identical physical budgets). Every arm and ablation must log distinct token trajectories, distinct canonical networks, distinct verified networks, verified improvements per 1,024 charged rows, repeated failure rate, counterexamples reused, transaction/verification wall fractions, and final hidden-verified comparator cost.

All 12 anti-gaming invariants in Astra Section 16 bind unconditionally. Zero tuning after viewing scored outputs, zero task-specific prompts or seeds, zero hidden-oracle feedback during search, and zero task exclusions or early stops are permitted. Any parameter change triggered by pre-campaign development checks requires a dated SHA-256 amendment prior to execution.

---

## 6. Amendment A1: Pre-GPU Repulsive Checkpoint, Failed-Lane Selection, and Hidden-Suite Binding (`2026-12-26T17:35:00Z`)

This amendment is appended strictly prior to any `C6-ARENA` GPU or model execution (`0` model trials have run on `--mini-canary` or the 20-task suite). It supersedes base preregistration digest `99b99155b815321cd76ee97c5e3be5bd7ea147e91dd3c10ea50f07597a3a7edb` solely by pinning operational parameters and artifact digests from Astra Round 2B (`omega/astra_reviews/c6_round2b_pregpu_signoff.md` Sections 4 and 5). Zero changes are made to the 20 tasks, solve targets, budgets, or Verdict Gates v2 thresholds:

1. **Frozen Hidden Non-Binary Suite Digest:** The pre-generated disjoint hidden `uint16_t` test suite (`4,108` non-binary vectors per task, `82,160` vectors across 20 tasks, zero binary vectors) is pinned to SHA-256 `020d58e3a4da6cb74349213ce2e655b3a2660f2bbbf9f34dfc4f7a0115b7293b`. Both `run.py` and `judge.py` enforce this digest programmatically.
2. **Frozen Router-Logit Capture Checkpoint (`CAPTURE_RLOG_STEP = 4`):** On every parallel batch arm with `use_repulsive == True` and requested burst depth `cur_D > 1`, `GENERATE_BATCH` passes 0-indexed `capture_rlog_step = min(4, cur_D - 1)`, and `SET_AGENCY_BANK("repulsive")` validates both `batch_id` and matching stored `capture_step`.
3. **Deterministic Failed-Lane Selection Rule (`first_repulsive_lane`):** Repulsive bias compilation executes only on batch rounds where zero valid Knuth 0-1 proposals passed (`best_round is None`). Unbiased reference Lane `0` (`base_lane = 0`) must have decoded past `cap_step` (`accepted_length[0] > cap_step`). Candidate failure lanes are steered lanes `lane in {1, ..., B - 1}` that parsed cleanly (`parse_ok == True`, excluding `LLB_EV_EXEC_ERROR`), failed the Knuth 0-1 oracle (`oracle.ok == False`), and decoded past `cap_step` (`accepted_length[lane] > cap_step`). When multiple steered lanes qualify, `first_repulsive_lane` selects the **lowest lane index** in `{1, ..., B - 1}` and updates `policy_id = first_repulsive_lane` with `base_lane = 0`, `eta = 4.0`, `max_abs = 2.0`, and `lane_policies = [-1, 1, 2, ..., B - 1]`.
4. **Authoritative Commit-Before-Promote Order:** On strictly improving Arm 2 rounds (`c_cost < len(incumbent)`), the authoritative C11 `LlbOmegaTx` transaction commits durably to disk first and retains durable commit artifacts on disk. `PROMOTE_LANE` then authenticates against `{tx_dir, tx_id = commit_cid_hex}` and verifies `accepted_prefix == w_len` before evaluating Campaign W's `24.000 s` post-commit deadline.

---

## 7. Amendment A2: Uniform `D = 256` Edit Horizon (`B = 4` Parallel) and Unambiguous Syntax Contract (`2026-12-27T01:02:00Z`)

This amendment is appended strictly prior to any scored 20-task `C6-ARENA` execution (`0` scored 20-task trials run; triggered by the `DEV_SMOKE_ONLY` 3-task mini-canary receipt `omega/receipts/c6-arena/mini-canary/SUMMARY.md`, where `D = 128` bursts combined with an underspecified grammar prompt caused `0/153` parsed serial attempts on `Arm 0`, `3/224` on `Arm 1`, and `0` parses on `extrema_n10` across all arms). Zero changes are made to the 20 tasks, binary solve targets, budgets (`4,096` rows / `24.000 s`), public/hidden oracles, or Verdict Gates v2 thresholds:

1. **Uniform `D = 256` Proposal Horizon (`0 B` Added KV):** Following Section 2.1 Item 4, all primary arms and causal ablations move uniformly to `D = 256` tokens per proposal:
   - `arm0_flat`: `B = 1`, `D = 256`, `T = 0.7`.
   - `arm1_bon`: `B = 4`, `D = 256`, `T = 0.7` (`B * D = 1,024 <= C - W = 1,024` SWA ring slack; `0 B` added KV; `1,024` physical rows/burst).
   - `arm2_omega` and ablations `a2_r`, `a2_h`, `a2_g`, `a2_e`, `a2_t`: `B = 4`, `D = 256` (Lane `0` unbiased; Lanes `1..3` orthogonal `G4AgencyBank` policies at `alpha = 0.35`).
   - Legacy `B = 8`, `D = 128` width is preserved as comparison ablation `a2_b8` (replacing `a2_b4`).
2. **Uniform Zero-Hint Grammar Specification (Identical Across All Arms):** Both `format_gemma4_initial_prompt` and `format_gemma4_feedback_turn` state the exact 0-based comparator-index slice syntax (`[a, b)`), lowercase hex wire-pair encoding (`ij` with `0 <= i < j < width`), prohibition of prose or markdown fences, and one generic 2-line syntax example (`DELETE 0 2` / `REPLACE 4 6 0213` / `END`) containing zero algorithmic or Batcher hints.

---

## SUMMARY

This preregistration freezes the Ceiling 6.0 `C6-ARENA` comparator-network optimization experiment prior to any model call. It binds the 20-task canonical manifest (`sha256: 3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83`), independently Knuth-0-1-verified Batcher and tournament non-model baselines, bounded edit grammar, and microsecond bit-parallel public oracle (`232 B` `LLB_CHK_NETWORK_CORRECT` and `LLB_CHK_NETWORK_COUNTEREXAMPLE`). Finally, it locks the disjoint hidden `uint16_t` `gcc -O3` plus `clang-21` ASan/UBSan grader, matched-`T=0.7` three-arm comparison (`Arm 0 Flat B=1`, `Arm 1 Naive B=8`, `Arm 2 Full Minsky-Omega`), dual matched budgets (`4,096` physical rows and `24.000 s` wall/task), Verdict Gates v2 `PASS_POWER` criteria, and 6 ordered causal ablations.
