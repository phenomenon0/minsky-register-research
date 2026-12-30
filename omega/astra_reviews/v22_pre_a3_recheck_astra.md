# HOLD_FIX_FIRST

The delta against `55ad71a` fixes the original reproductions, but additional negative controls exposed **two remaining P0 gaps, two P1 gaps, and one certification gap**.

## Closure matrix

| Finding | Verdict | Independent verification |
|---|---|---|
| P0-1 Flat classification | PASS | 1.20× T cost correctly returns `UNRESOLVED`. |
| P0-2 Transaction integrity | **PARTIAL** | Late timestamps and cross-task swaps rejected. Null records and workspace mismatches accepted. |
| P0-3 Dual cohorts | PASS | Mixed POWER+EFF correctly preserves efficiency. Exposed-only silicon win blocked. |
| P0-4 Provenance/isolation | **PARTIAL** | Separate grading enforced. Projection and registered geometry remain insufficiently enforced. |
| P1-1 Chunk reserves | PASS | Simulated late prefills prevented generation. |
| P1-2 Pareto alternate | PASS | Correct post-improvement ranking and exactly one revisit. |
| P1-3 Verifier integrity | **PARTIAL** | Sanitizer regression fixed. Crashed Python execution can still earn progress. |
| P1-4 Resumable wire | **PARTIAL** | Required fields, burst bounds and cumulative accounting pass. Zero-progress continuation accepted. |
| P1-5 Immediate EOS | PASS | Three retries recover across all three arms. Exhaustion stops immediately. |
| P1-6 Single CLI | PASS | Both flag combinations execute successfully. |
| Silicon certification | **PARTIAL** | Transactional continuation equality remains unchecked. |

## Remaining blockers

**P0-2 — [judge_code.py:571–632](file:///home/omen/worktrees/minsky-omega-lab/omega/c7_code_arena/judge_code.py#L571)**

With `verify_tx_files=True`, adapted A2 receipts and real V2.2 commit artifacts, I reproduced acceptance of:

- `tx_commit_records=[None]`
- Missing workspace CID or mismatched history commit CID.
- Same-task commit substitution with a different workspace (`0041de8e…` versus `ddacb1cb…`).

Require a non-null record per commit, mandatory history correspondence, witness-backed workspace binding and final-incumbent consistency.

**P0-4 — [judge_code.py:326–332](file:///home/omen/worktrees/minsky-omega-lab/omega/c7_code_arena/judge_code.py#L326)**

Mixed projection hashes across campaigns still earned `PASS_POWER` without an explicit pin. Changing only Flat’s reported width from 1 to 4 flipped `UNRESOLVED` into `KILL_POLICY`. Live canaries also accepted missing projection hashes.

Require the frozen projection and registered arm configuration. Physical filesystem isolation remains uncertified.

**P1-3 — [verifier.py:315–333](file:///home/omen/worktrees/minsky-omega-lab/omega/c7_code_arena/verifier.py#L315)**

Simulated Python exit `-11` following `PASS 3/6` retained mask `0x7` and advanced Flat and BoN from 2/6 to 3/6, earning `0.25` progress. Require the driver's defined failure exit status for partial credit.

**P1-4 — [run.py:272–290](file:///home/omen/worktrees/minsky-omega-lab/omega/c6_arena/run.py#L272)**

A yielded continuation with zero deltas repeatedly requested cursor 512 without consuming rows. I stopped the simulation after six identical requests. Reject yielded responses without forward progress.

**Silicon — [certify_v22_silicon.py:313–325](file:///var/tmp/minsky-omega-build/v22-resumable/certify_v22_silicon.py#L313)**

The transactional test checks length only. A simulated response differing on **31/32 continuation IDs** still passed. Compare against the uninterrupted reference for the same winning lane.

The [available receipt](file:///var/tmp/minsky-omega-build/v22-resumable/v22_rtx3090_cert.json#L55) still records `early_promote_while_yielded_32exact: false` as of 02:14 CST. I did not interfere with the GPU run.

## Independent verification

- Judge self-test **24/24 PASS**.
- Public projection **24/24** canonical matches, zero private imports.
- All 24 instrumented drivers passed syntax checks. All 22 Python starter/reference fixtures preserved results.
- Both saved A2 campaigns passed revalidation against their original bridge pin.
- Strict Clang syntax and `git diff --check` passed.

Automatic approval failed twice for the scratch-writing E2E suite. I independently ran three unchanged read-only C7 tests and the ninth test with temporary-directory creation mocked. Your complete 9/9 result remains independently unconfirmed.

## SUMMARY

**`HOLD_FIX_FIRST`** — Six findings fully closed. Four require further corrections, alongside transactional continuation parity. A fresh silicon receipt alone cannot clear A3.

No repository files modified.