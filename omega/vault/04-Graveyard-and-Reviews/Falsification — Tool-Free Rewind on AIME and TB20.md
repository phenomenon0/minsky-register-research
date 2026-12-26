---
zoom_level: 4
parent: "[[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]"
prerequisites:
  - "[[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]"
children: []
sources:
  - aime-report
  - tb20-report
  - w1-cognition
takeaway: "Physical KV rollback successfully breaks 9/12 false early-exit consensuses, yet sequential unsteered rewind without batched throughput or checked external verification loses or ties against compute-matched flat execution on both AIME 2025 and Terminal-Bench 2.1."
epistemic_tier: "DEMOTED-KILLED"
---

# Falsification — Tool-Free Rewind on AIME and TB20

Treating `PUSH`/`POP` KV-cache rollback as a standalone reasoning upgrade assumes that erasing failed context suffices to beat a flat multi-attempt baseline under the same token cap. Two preregistered December 21 campaigns on stock `Gemma-4 26B-A4B` (`Q4_K_XL`, `temp = 0.0`, `ctx_cap = 12,288`) and a zero-imputation Wave 1 forensic replay (`W1-C`) falsified that hypothesis. Physical KV rewind genuinely breaks self-anchoring on wrong answers, yet sequential tool-free rewind fails preregistered Verdict Gates v2 kill criteria on both official AIME 2025 (`n = 30`) and official Terminal-Bench 2.1 (`n = 20`).

![[Falsification — Tool-Free Rewind on AIME and TB20.svg]]

*Physical KV POP breaks 9 of 12 false early-exit consensuses on AIME 2025, yet rigid 2,048-token truncation, crashed tool overrides, sequential +133.5% TB20 wall penalties, and tie-breaker discards cause unsteered sequential rewind to fail matched-budget kill gates.*

## Mechanism & Formal Model

Forensic decomposition across all 30 AIME 2025 trajectories (`AIME_REPORT.md`) and 20 rootless Podman Terminal-Bench 2.1 tasks (`TB20_REPORT.md`, `OFFLINE_FORENSIC_SUMMARY.md`) isolated four distinct mechanical failure modes in naive sequential branching:

1. **Symmetric budget fragmentation vs deep derivations:** Under a total ceiling $B_{\text{tot}} = 6,144$ tokens, `Arm 3A` partitioned budget into three rigid `2,048`-token branches (`PUSH` at prompt position `48`, `POP` after each branch). On deep single-chain derivations requiring $> 2,048$ uninterrupted tokens (`AIME2025-08` solving at `5,818` KV tokens and `AIME2025-17` at `5,879` KV tokens in `Arm 2 Flat`), rigid `2,048`-token cutoffs truncated every branch before completion (`14/30 -> 12/30`, `-6.7 pp`).
2. **Physical de-anchoring vs zero-tool tie ceiling:** In `Arm 2 Flat`, keeping prior attempts in context anchored Attempt 2 onto Attempt 1's exact wrong integer on `12` problems (`840, 746, 112, 459`, etc.), triggering premature two-of-two consensus exit. Physical `POP` to position `48` broke **`9/12` (`75.00%`)** of those false consensuses—including **`4/4` (`100.0%`)** of the problems later rescued by Python—while preserving **`6/7` (`85.71%`)** true early exits (`AIME2025-30` drifted `240 -> 189` on Branch 2 before recovering `240` on Branch 3). However, without an external verifier, breaking a wrong consensus `[840, 840]` into `[840, 761, 840]` still failed to identify the true answer `610`. Selectively continuing unfinished branches (`W1A_SelectiveCont_Pure`) recovered `AIME2025-08` and `17` (`14/30`), tying `Flat` (`0` net solve delta) while incurring `+15.23%` wall time (`> +15.0%` limit, `FAIL_KILL_GATE`).
3. **Unquarantined tool crashes (`LLB_EV_EXEC_ERROR` conflation):** `Arm 3B` invoked a 5-second Python adjudicator on `21` branch disagreements. On `4` items (`AIME2025-21, 22, 24, 27`), clean Python execution (`exit = 0`) rescued `610, 907, 113, 735`. On `4` other items (`AIME2025-15, 16, 20, 25`), Python exited nonzero or printed no integer (`nonzero_exit_1` / `no_valid_aime_int_in_stdout`) and suppressed valid symbolic solves (`106, 237, 149, 19`), canceling all four gains (`12/30` net, `McNemar p = 1.0000`, `FAIL_KILL_GATE`).
4. **Sequential wall blowup, blind tie-breaking & workspace non-isolation:** On `TB20`, running `16 + 12 = 28` turns sequentially across two branches (`Arm D`) inflated mean wall time by **`+133.5%`** vs `Arm A` (`96.22 s` vs `41.21 s`) and **`+58.0%`** vs `Arm A2 Flat-28t` (`60.90 s`), while heuristic `tie_prefer_b2` discarded a passing `branch1` on `git-leak-recovery` (`7/20 -> 6/20`, `FAIL_KILL_GATE`).

## Empirical Measurements & Receipts

| Suite & Comparison | Baseline Solve / Wall | Treatment Solve / Wall | Peak KV Delta | Decisive Cause & Gate Verdict |
|---|---|---|---|---|
| AIME `Arm 3A` (3×2048 POP) vs `Arm 2 Flat` | `14/30` (`37.51 s`, `4,954.7` KV) | `12/30` (`43.17 s`, `2,369.5` KV) | `-52.2%` | Lost `AIME-08, 17` to `2,048` cap (`+15.1%` wall) -> **`FAIL_KILL_GATE`** |
| AIME `Arm 3B` (+5s Python) vs `Arm 2 Flat` | `14/30` (`37.51 s`) | `12/30` (`43.54 s`) | `-52.0%` | `+4` Python rescues canceled by `-4` script crashes -> **`FAIL_KILL_GATE`** |
| AIME `W1A` Selective Pure vs `Arm 2 Flat` | `14/30` | `14/30` (`+15.23%` wall) | `-31.35%` (CI90 LB `23.98%`) | Rescued `08, 17`, `0` net gain over `Flat`, wall `>15%` -> **`FAIL_KILL_GATE`** |
| TB20 `Arm D` (16+12t POP) vs `Arm A` (16t) | `7/20` (`41.21 s`, `91,077` tok) | `6/20` (`96.22 s`, `186,650` tok) | `+14.8%` | `+133.5%` sequential wall; `tie_prefer_b2` lost `git-leak-recovery` -> **`FAIL_KILL_GATE`** |

In the `W1-C` zero-imputation `TB20` audit (`OFFLINE_FORENSIC_SUMMARY.md`), observed selection (`D2`) verified the `6/20 -> 7/20` `git-leak-recovery` recovery, whereas `33/39` historical branch JSONs omitted `disk_summary` (preserved strictly as `UNKNOWN`, yielding `0.00%` proven `D1` offline wall savings rather than imputed speedups).

## Failure Boundaries & Scope Limits

1. **Why this falsification shaped Minsky-Omega v1 & Ceiling 6.0:** Every architectural primitive in Minsky-Omega directly addresses one of these four measured failure causes: `G4SuffixBatch` (`3.539×` `B = 8` throughput) replaces sequential `+133.5%` branching; `LLB_EV_EXEC_ERROR` quarantine in `LlbEvidenceStore` prevents tool crashes from erasing valid candidates; `LlbWorldStm` isolates filesystem mutations across branches; and `G4AgencyBank` replaces greedy duplicate retries.
2. **Unresolved live proof:** While each corrective mechanism is individually verified on silicon or Linux, proving net end-to-end solve superiority under matched `4,096`-row and `24.000 s` budgets remains gated on full `C6-ARENA` execution.

## Primary Sources & Evidence

- Official AIME 2025 30-problem receipt: [`AIME_REPORT.md`](../../../experiments/gemma4_v2_upgrades/counterfactual_search/AIME_REPORT.md)
- Official Terminal-Bench 2.1 20-task receipt: [`TB20_REPORT.md`](../../../experiments/gemma4_v2_upgrades/counterfactual_search/TB20_REPORT.md)
- Zero-imputation `W1-C` forensic replay & preregistration: [`OFFLINE_FORENSIC_SUMMARY.md`](../../receipts/w1-cognition/OFFLINE_FORENSIC_SUMMARY.md) and [`offline_forensic_replay.json`](../../receipts/w1-cognition/offline_forensic_replay.json)

> **Up** · [[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]
> **Prerequisites** · [[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]
> **Built From** · [[Dual-Budget Metering and Knuth 0-1 Arena]]
> **Next** · [[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]
