# ASTRA ROUND 1C — `NEEDS-FIX`

**Hold the GPU allocation.** Revision `e264951` resolves the branch-budget squeeze and native RPC field compatibility, but independent CPU checks reproduced several false-PASS conditions.

All **9/9 unit tests passed**, including the 25-pair workspace truth table. I redirected filesystem writes to memory and ran additional CPU-only edge cases. No files were modified, GPU accessed, or Podman containers launched.

## Remaining blockers

All Python paths below are relative to `omega/w1_cognition/`.

### 1. C2 — Incomplete cohorts and incompatible resumes can pass

`run_w1_aime_live.py:723–735,755–758,773–798`
`minsky_cognition.py:1236–1261`

| Independent CPU probe | Actual result |
|---|---|
| Two items with `official_total=2` | `PASS_ACCURACY_RESCUE` |
| 30 unofficial unique IDs | `PASS_ACCURACY_RESCUE` |
| Changed model SHA, identical file size | Resume accepted |
| Changed `skip_flat` or timing comparability | Resume accepted |

The runner derives `official_total` from the supplied dataset and checks model size alone. Switching `skip_flat` during resume can admit historically incomparable timing into a fresh comparison.

**Fix:** Pin the official 30-ID set and dataset content digest. Hash the model and enforce resume compatibility for `skip_flat`, timing provenance and configuration.

The Arm1 canary itself is valid. Historical `run_aime2025_counterfactual.py:814–869` explicitly defines Arm1 as Flat attempt 1. I confirmed historical text and prediction equality on 30/30 items.

### 2. P1 — Invalid executable evidence can receive Tier 4

`minsky_cognition.py:700,764–799`
`run_w1_aime_live.py:583–602,714–718`

Two actual CPU certificate executions incorrectly produced verified support:

| Script | Incorrect result |
|---|---|
| `import random; print(random.random()); print("ANSWER=610")` | Deterministic, answer 610 |
| `print("x"*1989); print("ANSWER=610.5")` | Verified answer 610 |

The implementation compares extracted integers instead of complete stdout. It also truncates stdout before parsing, converting a malformed float into an admissible integer.

The override ledger separately compares against the B1/B2 incumbent, omitting the executed W1A adjudicator. A failed certificate with prose fallback can consequently register `changed_by_certificate=True`.

**Fix:** Compare complete stdout from both executions before truncating receipt excerpts. Reject oversized output explicitly. Record the actual W1A winner separately and distinguish certificate overrides from prose fallback.

### 3. C3 — Cross-arm peak contamination and incorrect lazy-save accounting

`run_w1_aime_live.py:330,685–706,718`
`minsky_cognition.py:1058–1062`
`run_w1_tb4_smoke.py:734–748,1019`
`run_offline_forensic_replay.py:419–424`

A scripted disagreement with generated lengths `[450,500,2048,400]` reproduced:

| W1B metric | Correct | Recorded |
|---|---:|---:|
| Logical peak position | 583 | 2,131 |
| Lazy bytes saved | 0 | 9,830,400 |

Native `peak_kv_pos` is session-global and survives POP. W1B inherits W1A’s B3A peak. The fallback then invents saved bytes despite native zero restoration.

TB4 also omits lazy copies incurred before recon checkpoint advancement. Offline W1A uses the entire retained continuation peak to estimate pre-COMMIT traffic, overstating AIME-08 and AIME-17.

**Fix:** Use frame-local end positions, preserve native zero-byte POP results, and accumulate every COMMIT before replacing its checkpoint. Recalculated offline W1A savings are **549.414 MiB**, versus the recorded 562.5 MiB in `offline_forensic_replay.json:1180`.

### 4. C4 — D2 still imputes missing workspace evidence

`run_offline_forensic_replay.py:119–138,191–194`

D1 correctly preserves missing observations. D2 converts **all 33 missing summaries** into synthetic `CHANGED` evidence.

Historical `experiments/gemma4_v2_upgrades/counterfactual_search/run_tb20_counterfactual.py:160–199` does not establish that both workspaces changed from the recorded selection reason.

**Fix:** Run observed D2 directly on strict workspace states. My independent replay changed four selections while preserving **7/20**, including `git-leak-recovery`. The imputation is unnecessary.

### 5. C5–C6 — TB4 controller and continuation parity remain incomplete

`run_w1_tb4_smoke.py:503,575,763–771,1006,1030–1047`

- **Controller drift:** Historical B2 uses `stall_fail_limit=0` at `run_tb20_counterfactual.py:851`. The new runner uses `4`, permitting premature termination and artificial wall savings.
- **Continuation replay:** Generated text is re-tokenized through `PREFILL`. A simulated tokenization difference produced a restored position of 571 against sealed position 574. The identity guard correctly rejected it.
- **Seal completeness:** The branch seal omits the suffix transcript digest and resolved image identity.

**Fix:** Restore historical B2 stopping behavior. Request native `return_ids=true` and replay exact generated IDs with forced suffix tokens inserted at their original boundary. Native support exists at `gemma4_minsky_session.c:226–255,316,424–430,502–505`. Bind the suffix and image digests into each seal.

### 6. TB4 — Verifier failures and rounded wall times can pass

`run_w1_tb4_smoke.py:1034,1082–1090,1164–1178`

Independent in-memory gate simulations reproduced:

| Condition | Actual verdict |
|---|---|
| Verifier timeout, return code 124, missing reward | `PASS_SMOKE_INTEGRATION_AND_COST` |
| Actual wall 232.846 s, rounded aggregate 232.83 s | `PASS_SMOKE_INTEGRATION_AND_COST` |
| Actual wall exactly 232.832 s, rounded aggregate 232.84 s | `FAIL_SMOKE_GATE` |

`experiments/gemma4_rollback_20task/container_sandbox.py:262–271` returns `verifier_timed_out`, `verifier_rc` and `reward_raw`. The gate checks only `error`.

**Fix:** Validate complete verifier status, retain unrounded elapsed times through comparison, enforce the frozen 232.832-second ceiling directly, and reject nonstandard controller configurations from official PASS eligibility.

## SUMMARY

| Verification | Round 1C result |
|---|---|
| V2 preregistration and both checksum sidecars | **PASS** — `38cc719e…ffea9a1` |
| Unit suite | **9/9 PASS** with in-memory filesystem adaptation |
| Offline AIME audit | **PASS** — 6/7 preserved, 9/12 broken, 4/4 rescues, AIME-30 documented |
| Offline trajectory hashes and strict D1 | **PASS** — 20/20 hashes, 33/39 unknown, 0.00% savings |
| C1 four-way dispatch | **PASS** — 4,096 early exit, 6,144 maximum per arm, 1,280+768 Python |
| P1 parser and non-refutation | **PARTIAL** — ordinary edge cases pass, determinism and provenance fail |
| C2 cohort and resume | **FAIL** |
| C3 native POP schema | **PASS** — all seven call sites checked, native fields compatible |
| C3 physical accounting | **FAIL** — cross-arm peak and lazy-save errors |
| C4 observed D2 | **FAIL** — synthetic evidence remains |
| C5 historical controller | **PARTIAL** — prompts, classifier, recon and self-check pass, B2 stopping differs |
| C6 continuation and smoke gate | **FAIL** — replay fidelity, verifier and timing defects |
| C7 workspace hierarchy | **25/25 PASS**, incumbent wins ties |
| Podman cleanup failure handling | **PASS** under simulated enumeration errors |
| **GPU allocation** | **NEEDS-FIX — HOLD** |