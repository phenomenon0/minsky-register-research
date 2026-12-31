# HOLD_FIX_FIRST

**4/5 blockers closed.** P0-2 still permits a mismatched incumbent history despite successful CAS verification.

## Closure matrix

| Blocker | Verdict | Independent verification |
|---|---|---|
| P0-2 · Transaction integrity | **PARTIAL** | Null records, malformed workspace CIDs, final-workspace mismatches and the original `0041de8e…` versus `ddacb1cb…` substitution rejected. History correspondence remains incomplete. Both saved A2 campaigns reproduced their original verdicts and summaries against bridge `ee3b9564…`. |
| P0-4 · Provenance and geometry | **PASS** | Mixed T/W and intra-arm projections, missing live projections and spoofed Flat `B=4` rejected. Frozen projection `ea47042b…` automatically pinned. Promotion acknowledgment clock aligned. |
| P1-3 · Verifier integrity | **PASS** | Simulated exit `-11` after `PASS 3/6` returned `(0, False, None)` for C11, sanitized C11 and Python. Valid partial credit preserved. |
| P1-4 · Resumable wire | **PASS** | Zero-progress yields and yields at or beyond D rejected for B=1 and B=4. Valid continuations accepted. |
| Silicon certification | **PASS** | All requested [receipt fields](omega/receipts/v22-resumable/v22_rtx3090_cert_full.json) confirmed, including zero graph resets. Same-lane reference equality enforced. Simulated 1/32 and 31/32 continuation mismatches both rejected. |

## Remaining blocker

**P0-2 — [judge_code.py:633–750](omega/c7_code_arena/judge_code.py#L633)**

With `verify_tx_files=True`, real V2.2 commit artifacts and adapted A2 receipts, I independently reproduced:

| History control | T | W |
|---|---|---|
| Incorrect final history commit CID | `INVALID` | `INVALID` |
| Same incorrect CID, with the correct commit/workspace pair placed on round zero | `CANARY_DIAGNOSTIC` | `CANARY_DIAGNOSTIC` |

The judge builds an unordered history lookup that includes the starter entry. Consequently, an incorrect final improvement commit CID can pass validation. The legacy `incumbent_history` fallback also permits omission of `incumbent_history_summary`.

Require the V2.2 summary explicitly and match each transaction to its corresponding improvement entry, excluding round zero.

## SUMMARY

**`HOLD_FIX_FIRST`** — One residual history-correspondence defect remains. All other requested checks passed, including the independent **29/29** judge self-test and verification of **16/16** archived A2 transaction chains.

The silicon assessment used the saved certification and simulated assertion controls. No GPU rerun or repository modifications were performed.