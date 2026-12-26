# Wave 1 (`W1-C` v2) — Honest Zero-Imputation Offline Forensic Replay & Causal Audit

- **Timestamp (UTC):** `2026-12-26T08:51:08Z`
- **Amended Frozen Pre-Reg:** `omega/prereg/2026-12-26-w1-cognition-v2.md` (`sha256: 38cc719e4a3b0dce37b51a4d21dce18ca5bf0484e66a2d1fcfa5e85e3ffea9a1`)
- **Astra Round 1A Remediations Verified:** Zero missing-evidence `disk_summary` imputation (`33/39` missing branches preserved as `UNKNOWN`), all `20` TB20 trajectories hashed, dynamic `6/7` (`85.71%`) true early-exit preservation reporting (`AIME2025-30` documented), dynamic SWA copy sums + native `rf_suffix` prefill reconciliation, and zero unbudgeted `18/30` extrapolation claims.

## 1. Suite B — Terminal-Bench 2.1 (`D2` Observed Selection vs. `D1` Strict Observed vs. Hypothetical Upper Bound)

- **Historical Trajectory Workspace-Diff Coverage:** `6/39` executed branch traces logged `disk_summary` (`33/39` omitted it in trajectory JSON, including all `13` `B1 max_turns` traces).

| Subset | `Arm A (16t)` | `D0 (Recorded)` | `D2 (Observed Sel-Only)` | `D1 Strict (Missing=UNKNOWN)` | *Hypothetical `max_turns` Upper Bound (Requires Live Diff)* |
|---|---:|---:|---:|---|---|
| **All 20 Tasks (`n=20`)** | `7/20` | `6/20` (`19` B2, `1924.33s`) | **`7/20`** (+`git-leak-recovery`) | `6/20` (`19` B2, `+0.00%` wall) | *Up to `-13` B2 runs, `-59950` tok, `-32.25%` wall* |
| **4-Task Smoke (`n=4`)** | `2/4` | `2/4` (`4` B2, `291.04s`) | **`2/4`** | `2/4` (`4` B2, `+0.00%` wall) | *Up to `-3` B2 runs, `-9687` tok, `-37.26%` wall (live gate `<=232.83s`)* |

## 2. Suite A — Official AIME 2025 (`n=30`) Deterministic `W1A` Replay & De-Anchoring Audit

- **Shared `B1` Canary (`Arm2 Att1 == Arm3A B1`):** `30/30` exact text; native `rf_suffix` forced prefill tokens reconciled (`+420` Flat, `+480` Arm3A).
- **Paired `W1A_SelectiveCont_Pure` (`14/30`) vs `Arm2_Flat` (`14/30`, Primary Comparator):** `0` net accuracy delta, logical peak pos `-31.35%` (reduction CI90 `[+23.98%, +39.14%]`, LB `< 25.0%`), wall `+15.23%` (`> +15.0%`) -> **`FAIL_KILL_GATE`** (descriptive rescue vs `Arm3A`: `12/30 -> 14/30`, +`AIME2025-08, 17`).
- **Exact Physical-`POP` De-Anchoring Numbers:** Isolated `POP` broke **`9/12` (`75.00%`)** wrong Flat early-exit consensuses — including **`4/4` (`100.0%`)** historical Python rescues (`['AIME2025-21', 'AIME2025-22', 'AIME2025-24', 'AIME2025-27']`) — while preserving **`6/7` (`85.71%`)** true Flat early-exit solves (`AIME2025-30` shifted `B2` `240 -> 189` and was recovered by pure `B3A=240`, whereas `3B` Python printed no valid integer).

## SUMMARY

1. **TB20 Honest Separation:** `D2` selection-only rescue of `git-leak-recovery` (`6/20 -> 7/20`) is verified from observed receipt evidence; `D1` strict offline savings are `0.0%` because `33/39` historical traces omitted `disk_summary` (`UNKNOWN`), cleanly motivating live `run_w1_tb4_smoke.py` (`<= 232.832 s` target).
2. **AIME Honest Baseline & Live `W1B` Motivation:** `W1A` (`0`-tool) recovers `AIME2025-08, 17` (`14/30`) but fails the efficiency/wall gate vs `Flat` (`FAIL_KILL_GATE`). Full-`2,048`-budget `W1B` (`2048 + 2048 + 2048 <= 6,144` tok/item, invoking `1,280+768` comment-free AST+determinism-checked Python strictly on competing valid `a1 != a2` pairs) requires live RTX 3090 measurement.
