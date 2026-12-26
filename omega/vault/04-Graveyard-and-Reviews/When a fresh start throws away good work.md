---
zoom_level: 4
parent: "[[How a reminder can guide a choice]]"
prerequisites:
  - "[[How a reminder can guide a choice]]"
children: []
sources:
  - replay
takeaway: "Starting over broke some wrong agreements but also discarded useful reasoning."
epistemic_tier: "DEMOTED-KILLED"
---

# When a fresh start throws away good work

When an initial reasoning pass stalls or looks uncertain, rewinding the cache back to the raw prompt gives the next branch a clean slate uncontaminated by an early mistake. What do you lose when every retry tears out the previous draft?

![[When a fresh start throws away good work.svg]]

*Unconditional rewind breaks false early consensus on some problems, but destroys valid intermediate algebra that a continuing pass needed to finish within budget.*

Forensic replay across all 30 AIME 2025 problems separated what physical cache rewind (`POP` back to token position 48) helped from what it harmed. On the positive side, isolated rewind broke 9 of 12 (75.00 percent) wrong early-exit agreements from the flat baseline, including all 4 problems later rescued by Python verification (items 21, 22, 24, and 27), while preserving 6 of 7 (85.71 percent) true early-exit solves (on item 30, branch two shifted from 240 to 189 before pure branch three recovered 240).

On the negative side, unconditional rewind in the earlier branching policy discarded valid partial derivations on items 08 and 17. Both problems had succeeded in under 1,800 tokens per attempt when the flat baseline kept its intermediate context across turns, dropping unconditional rewind from 14 of 30 down to 12 of 30. Restoring selective continuation without external verification tools recovered items 08 and 17 to tie the flat baseline at 14 of 30, and cut logical peak position by 31.35 percent, yet spent 15.23 percent more wall-clock time, breaching the preregistered 15.0 percent efficiency kill gate. Similarly, on 20 Terminal-Bench tasks, a naive tie-break rule that preferred a fresh second branch over an incumbent answer lost a solved task, whereas evidence-gated selection recovered `git-leak-recovery` (6 of 20 to 7 of 20) on observed logs while 33 of 39 historical branches lacked workspace diff summaries (`UNKNOWN`).

Tool-free rewind was therefore retired as a default policy: resetting state without an external verifier or incumbent ratchet adds wall time without net accuracy gain.

## Evidence

- `replay` · [offline_forensic_replay.json](../../receipts/w1-cognition/offline_forensic_replay.json), [OFFLINE_FORENSIC_SUMMARY.md](../../receipts/w1-cognition/OFFLINE_FORENSIC_SUMMARY.md) (`c28f959`: `omega/w1_cognition/run_offline_forensic_replay.py`; `omega/w1_cognition/minsky_cognition.py` lines 899 and 942)

> **Up** · [[How a reminder can guide a choice]]
> **Prerequisites** · [[How a reminder can guide a choice]]
> **Built From** · [[Compare solvers on equal budgets]]
> **Next** · [[Can the best answers fit the budget]]
