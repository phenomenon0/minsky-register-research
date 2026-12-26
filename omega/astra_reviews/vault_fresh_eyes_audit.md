# Fresh-Eyes Reader Comprehension & Receipt-Parity Audit (`omega/vault/`)

- **Date:** 2026-12-26
- **Auditor:** Isolated read-only `research` subagent (`06ce7232-e35b-4453-8732-9f7c1156e90f`, zero conversation history)
- **Initial Verdict:** `NEEDS-FIXES` (8/8 Reader Comprehension PASS; 5 receipt-parity mismatches + 3 coverage gaps + minor style/heading nits)
- **Post-Remediation Verdict:** `PASS` (all 16 edits applied across 16 files; `vault_atlas.html` rebuilt; 25/25 `audit_publication.py --register paper` PASS; 0 graph/link errors; 0 CDP SVG/DOM failures at Desktop `1440×900` Paper/Dark and Mobile `390×844` Paper)

## Reader Comprehension Test (8/8 PASS Strictly From the 25 Notes)

1. **Why can eight drafts occupy spare cache positions?** — PASS (`02-Mechanisms/Fit drafts into unused cache slots.md`)
2. **Why can moving a query preserve attention while deleting earlier text changes the result?** — PASS (`02-Mechanisms/Turn the query and leave the keys still.md`, `03-Sources/Why moving text differs from deleting it.md`)
3. **Why does 3.958 MiB of log require 12.208 MiB of total recovery storage?** — PASS (`01-Pillars/Keep a safe way back.md`, `02-Mechanisms/Replay only the accepted steps.md`, `03-Sources/What a checkpoint must remember.md`)
4. **What can a receiving worker establish from a 232 B witness?** — PASS (`02-Mechanisms/Send a checked result to another worker.md`, `03-Sources/How to combine conflicting reports.md`)
5. **How does the coordinator prevent a losing worker's log from entering a winning transaction?** — PASS (`01-Pillars/Publish changes from one worker.md`, `02-Mechanisms/Recover a decision after a crash.md`)
6. **What happens when a process dies after publication but before directory synchronization?** — PASS (`02-Mechanisms/Recover a decision after a crash.md`)
7. **Why do eight distinct drafts provide insufficient evidence of eight useful solutions?** — PASS (`01-Pillars/Get different drafts from one prompt.md`, `02-Mechanisms/Compare solvers on equal budgets.md`, `04-Graveyard-and-Reviews/When every flat proposal hit the limit.md`)
8. **What did the live mini-canary actually demonstrate?** — PASS (`00-Home/Atlas.md`, `01-Pillars/Get different drafts from one prompt.md`, `04-Graveyard-and-Reviews/When every flat proposal hit the limit.md`)

## Remediations Applied & Verified

1. `01-Pillars/Get different drafts from one prompt.md`: aligned `treat_d_agency_a035_ctx4096` telemetry strictly to `w1_suffix_batch_receipt.json` (`token_div_step8 = 0.0000`, `token_div_step32 = 0.6027`, `token_div_step64 = 0.7651`, `27.56` mean active unique experts, `0.259 ms` `LlbMonitor` step overhead).
2. `01-Pillars/Share the start of eight drafts.md`: aligned `treat_d_suffix_b8_div_ctx4096` CI90 to `3.536x to 3.545x`, `B = 1` suffix-batch to `136.84 tokens/s`, and separated `ctx = 4,096` (`27.43` unique experts, `21.51%`, ~`3.44x`) from `ctx = 8,192` (`33.52`, `26.26%`, ~`4.20x`).
3. `04-Graveyard-and-Reviews/When compression changes predictions.md`: named unrotated `Q8_0` baseline for `144.8x` step-0 divergence drop; separated `16 of 16` vs `7 of 16` (iso-byte decoupled AM at `m = 8`) from H2O (`16 of 16` at `m = 16`) and recency-sink (`2 of 16`) on the 6-layer CPU Gemma-4 test model; standardized `114.063 MiB`.
4. `04-Graveyard-and-Reviews/Why the team stopped reversing updates.md`: corrected `"96-step memory to 20.50 MB"` to `"selective 96-head spill pool at 19.55 MiB (20,496,384 B, 14.73 times smaller than a six-slot FP32 snapshot ring)"`.
5. `02-Mechanisms/Spend more bits on recent tokens.md`: corrected `128,000` tokens to `131,072` tokens (`128 Ki`) matching exact `280.000 MiB` at `2,240 B/tok`.
6. Added explicit Via Negativa `C6-LEAN` cut note in `02-Mechanisms/Compare solvers on equal budgets.md`, `14/14 sm_86 0 B spills` in `Publish changes from one worker.md` & `Recover a decision after a crash.md`, and `0 B extra key-value cache allocation` in `Check that a probe leaves the draft intact.md`.
7. Removed `Assertion:` caption prefixes across 5 mechanism notes, fixed 2 `### Zoom in` headings to `## Zoom in`, removed raw status/internal codes from prose, replaced `"underscoring"` with `"showing"`, standardized `793ba6ce`, removed plain-number backticks across 5 notes, fixed `"Stop at 4 / 7"` stroke clearance in `Replay only the accepted steps.svg`, and fixed `h2` spacing (`12px`) and `overflow-wrap: anywhere` in `vault_atlas.html`.
