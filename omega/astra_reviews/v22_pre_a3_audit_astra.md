# HOLD_FIX_FIRST

**Do not freeze A3 or launch the live canary yet.** I found reproducible scoring, deadline, and search-policy defects that the existing positive and negative controls miss.

I inspected engine `2b579a3` and the lab working-tree delta against `55ad71a`, including the untracked public projection.

## P0 — Verdict integrity

| Finding | Exact location | Minimal fix |
|---|---|---|
| **Flat is incorrectly classified as a matched-batch control.** V2.2 Flat uses `B=1, serial_generate=False`. A synthetic equal-quality, zero-flip comparison with a 1.20× T cost ratio incorrectly triggered `KILL_POLICY`. | `judge_code.py:66–75,719–728` · `run_code_arena.py:127–128` | Determine control width from the registered arm geometry. Preserve the B=1 cost-kill exemption under A2 §7. |
| **Campaign W transaction validation fails open.** I reproduced acceptance of missing records, missing deadlines, late directory fsync, late promotion acknowledgement, mismatched commit CID, and another task’s valid commit file, including with `verify_tx_files=True`. | `judge_code.py:527–569` · `run_code_arena.py:1178–1219` | Require exact record/file/commit counts, strict timestamps, CID and epoch correspondence, task/workspace binding, and ordered publication ≤ fsync ≤ acknowledgement ≤ deadline. Invalidate late durable transactions explicitly. |
| **Dual-cohort classification loses valid efficiency passes.** Both cohorts passed efficiency in both campaigns, but full-24 also passed power. The strict classifier returned `UNRESOLVED`. Conversely, an exposed-only silicon advantage survived the strict cohort flag. | `judge_code.py:977–1004` | Combine the underlying power and efficiency predicates across both cohorts before assigning verdict priority. Require both cohorts for any claimed strict-cohort pass. |
| **A3 provenance and physical isolation remain unenforced.** Live search can omit `--skip-hidden-grade`. The projection hash is recorded but never validated by the judge. Changing the title, timeout and compiler source list leaves the canonical manifest unchanged. | `run_code_arena.py:1445–1460,1505–1521` · `tasks_all.py:110–150` · `schema.py:50–66` · `judge_code.py:306–335` | Require separate search and grading processes for live V2.2. Pin the complete projection digest and registered configuration. Exclude private modules and prior grading artifacts from the search filesystem view. |

## P1 — Execution and methodology

| Finding | Exact location | Minimal fix |
|---|---|---|
| **Stale W reserve after prefill.** A synthetic 150-second Flat run admitted another chunk at 145 seconds despite its 6.5-second reserve. It finished at 150.277 seconds and discarded 512 rows. | `run_code_arena.py:800–804,903–904,940–943` | Recheck the width-specific reserve immediately before `GENERATE_BATCH`, after prefill and transaction rebinding. Record effective reserves in receipts. |
| **Pareto policy can revisit twice or lose an eligible alternate.** Both outcomes reproduced with simulated lane results. Ranking occurs against the old incumbent, and replacing the alternate resets its visited flag. | `run_code_arena.py:248–280,807–816,1092–1093,1220–1226` | Select the alternate after establishing the new incumbent. Enforce the one-revisit limit with a task-level counter. |
| **Invalid verifier results can earn progress.** A simulated sanitizer failure following a full summary advanced both Flat and BoN from 2/6 to 6/6 with `progress_frac=1.0`. Inconsistent exit statuses can retain coverage masks. | `verifier.py:142–187,245–267,305–315` · `run_code_arena.py:1101–1107,1140,1152` | Require consistent summary, denominator, count bounds and exit status. Clear invalid coverage and exclude failed execution results from ratcheting. |
| **Resumable wire validation accepts incompatible responses.** A requested 512-step burst accepted a legacy 1,024-step response. A continuation with negative delta padding also passed validation. | `omega/c6_arena/run.py:241–271,333–346` · `run_code_arena.py:945–947,991–993` | Require V2.2 cursor, completion and delta fields for chunked requests. Enforce nonnegative deltas, requested burst bounds and cumulative differences. |
| **Immediate EOS can terminate an entire Flat task.** A zero-length first response aborts the search despite remaining budget, yielding a receipt the judge rejects. | `run_code_arena.py:948–950` · `judge_code.py:452–454` | Distinguish empty completion from budget exhaustion. Apply a bounded, symmetric retry policy. |
| **Single-campaign judge CLI crashes.** Reproduced `TypeError: evaluate_campaign() got an unexpected keyword argument 'require_unexposed_cohort'`. | `judge_code.py:817–832,1439–1451` | Remove the unsupported keyword from the single-campaign call and add CLI regression coverage. |

All C7 filenames above are relative to `omega/c7_code_arena/`.

## Engine closures and silicon

| Check | Result |
|---|---|
| Long temporary-root rejection | **Confirmed.** Existing engine test binary rejected the 493-byte root with exit status 1. Preflight and `mkdtemp` are present at `tests/test_omega_tx_e2e.c:2743–2747`. |
| Immediate child-path returns | **Partial.** The newly guarded suites return immediately. Suite 2, the crash-matrix golden paths and suite 4 still use non-returning `TX_CHECK` guards at lines `1164`, `1750`, `1779`, `2212`. The root-length guard prevents the original oversized-root reproduction. |
| Pre-decision temporary-file cleanup | **Confirmed by inspection.** `host/llb_omega_tx.h:3382–3402,3413–3422,3617–3621` centralizes checked unlink and closes each descriptor once per execution path. |
| Split-generation parity and calibration | **Receipt confirmed.** Both session binaries match the certified SHA-256. The recorded B4/B2/B1 parity, zero graph resets, step-24 loop retirement and calibration medians match your figures. |

**One remaining silicon certification blocker:** [v22_rtx3090_cert.json:55](file:///var/tmp/minsky-omega-build/v22-resumable/v22_rtx3090_cert.json#L55) contains `early_promote_while_yielded_32exact: false`.

The certification harness conditionally skips that test at `certify_v22_silicon.py:217–237`, launches without `--transactional` at line `317`, and still emits `ok: true` at line `329`.

Require a deterministic staggered-completion fixture, successful transactional early promotion, explicit 32-token continuation lengths, and exact continuation comparison before certification passes.

## Independent verification

- **19/19** judge self-test controls passed.
- **24/24** public records matched the stripped canonical tasks, with zero private task imports during projection loading and the expected 12/12 grammar split.
- **24/24** instrumented drivers passed syntax checks. All 22 Python starter/reference public fixtures preserved execution status and counts with valid masks.
- A simulated early-exit batch reconciled **4,096 physical = 2,772 useful + 1,324 padding** rows. Pre-publication expiry correctly discarded the work without credit.
- Both repository diff checks and strict Clang syntax checks passed.

The additional controls ran in memory against the inspected source and existing [A2 receipts](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/c7-code/canary-6task-a2/). Automatic approval failed for scratch-directory creation, so I could independently rerun only three read-only arena unit tests, all passing. I did not rerun the complete eight-test suite or GPU certification. No repository files were modified.

## SUMMARY

**`HOLD_FIX_FIRST`**

The engine’s principal cleanup closures hold, and the recorded split-generation results are encouraging. The scoring defects alone block A3. Fix the verdict and transaction checks, close the execution-policy gaps, certify transactional early promotion, then freeze the corrected stack before running the six-task diagnostic.