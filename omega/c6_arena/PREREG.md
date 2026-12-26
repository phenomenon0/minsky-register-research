# C6-ARENA Frozen Preregistration Commitment (Verified Comparator-Network Synthesis)

**Date:** 2026-12-26 (Frozen BEFORE any scored live GPU call)  
**Owner:** `scholar-classics` (aligned with Astra Round 1 §§13–19 & Verdict Gates v2)

## 1. Frozen Cryptographic Commitments
- **Authoritative Pre-Registration Amendment A1 (`omega/prereg/2026-12-26-c6-power-arena.md`):** `f61a493d54665ee43c40acc00bb5bcbabe723d48bcad9f9d6fb41d84a9ece392` (supersedes base `99b99155...`)
- **20-Task Canonical Manifest SHA-256 (`omega/c6_arena/tasks.py`):**  
  `3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83`
- **Disjoint Hidden Non-Binary 16-Bit Grader Suite SHA-256 (`omega/c6_arena/export_c11.py`, seed `2026122600`, `4,108` vectors/task):**  
  `020d58e3a4da6cb74349213ce2e655b3a2660f2bbbf9f34dfc4f7a0115b7293b`
- **Diagnostic Modes (strictly non-final):** `--mini-canary` (`sort_n8`, `median_n9`, `extrema_n10`, tagged `"MINI_CANARY_NOT_FINAL_GATE": true`) and `--dev-smoke` (`n ∈ {6, 7}`, tagged `"DEV_SMOKE_ONLY": true`).
- **Candidate Network CID Domain:** `llb.c6_arena.net.v1` (`<width>|<hex_pairs>`, FIPS 180-4 SHA-256 via `llb_cid_from_domain`)
- **232 B OECP-2 Checked Witness Kinds (`llb_proof_dag.h`):**
  - `LLB_CHK_NETWORK_CORRECT = 4u` (`llb.chk.network_correct.v1` -> `LLB_EV_VERIFIED_SUPPORT`)
  - `LLB_CHK_NETWORK_COUNTEREXAMPLE = 5u` (`llb.chk.network_counterexample.v1` -> `LLB_EV_MATH_REFUTATION`)
- **Model Commitment (Live Runs):** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`17,090,276,672 B`, metadata SHA-256 `87121467dee16160e5678be823187079784ccda8f20d3ad2f77a77739581a148`), ctx `12,288`, flat folded global KV, primary `T=0.7`.

## 2. Frozen 20-Task Thresholds & Non-Model Algorithmic Control
Widths `n ∈ {8,9,10,11,12}` × families `{sort (-15%), low3 (-25%), median (-30%), extrema (-40%)}` starting from odd-even transposition (`n(n-1)/2` comparators):

| `n` | Start `C_0` | `sort <=` (Batcher) | `low3 <=` (Batcher) | `median <=` (Batcher) | `extrema <=` (Direct) |
|---:|---:|---:|---:|---:|---:|
| 8 | 28 | 23 (19) | 21 (15) | 19 (17) | 16 (10) |
| 9 | 36 | 30 (28) | 27 (22) | 25 (24) | 21 (12) |
| 10 | 45 | 38 (32) | 33 (24) | 31 (27) | 27 (13) |
| 11 | 55 | 46 (38) | 41 (28) | 38 (32) | 33 (15) |
| 12 | 66 | 56 (42) | 49 (30) | 46 (35) | 39 (16) |

Batcher/direct constructions are strictly excluded from all model prompts and reported independently.

## 3. Grammar, Arms, Budgets & Anti-Gaming Rules
- **Bounded Grammar:** `DELETE a b`, `REPLACE a b <hex>`, `INSERT pos <hex>`, `FULL <hex>`, terminated by `END`; `<= 8` commands/proposal, `<= 96` comparators, strictly `0 <= i < j < n`. Malformed -> `LLB_EV_EXEC_ERROR` (non-refuting). No raw C11 model text executed.
- **Primary Arms:** `arm0_flat` (`B=1, D=128, T=0.7`, serial `GENERATE`, ratchet + feedback), `arm1_bon` (`B=8, D=128, T=0.7`, stock parallel BoN), `arm2_omega` (`B=8, D=128, T=0.7`, AIM-516 `alpha=0.35`, `seed=0x51600128`, repulsive censor at frozen `capture_rlog_step = min(4, cur_D - 1)` selecting first active failed lane `l in 1..B-1` when both `lane 0` and `lane l` ran past `capture_rlog_step` + C11 `232 B` witnesses + strict comparator ratchet via durable `LlbOmegaTx` committed prior to `PROMOTE_LANE(tx_id, tx_dir, tx_epoch)`).
- **Ablations:** `a2_r`, `a2_h`, `a2_g` (`T=0.0`), `a2_e`, `a2_t`, `a2_b4` (`B=4, D=256`).
- **Matched Budgets:** **Campaign T** = `4,096` launched physical decode rows/task (`B * steps_executed = useful_tokens + padding_rows`; active padding and aborted launches are never refunded, while unlaunched steps after all lanes stop are not charged); **Campaign W** = `24.000 s` monotonic wall/task (after warm session startup; commit acknowledgement must finish by `24.000 s`).
- **Hidden Grading:** Strictly post-campaign after all search finishes: disjoint non-binary 16-bit vectors (`gcc -O3 -Werror` + `clang-21 -fsanitize=address,undefined -fno-sanitize-recover=all -Werror`) over every retained incumbent in history. Missing hidden results or any public-vs-hidden disagreement -> `INVALID`.

## 4. Frozen Verdict Gates v2 Rules (`judge.py`)
- `4,000` paired bootstrap resamples (`SplitMix64`, seed `20261016`, task-level + 5-width cluster sensitivity for both `ΔS` and `ΔG`), exact 1-sided & 2-sided McNemar, survivor-bias-free right-censored restricted means (`4,096` rows / `24.0 s`), and cohort efficiency ratios (`sum(physical_rows)/sum(solves)` for T, `sum(wall_sec)/sum(solves)` for W; `inf` if 0 solves).
- **Strong Solve:** net wins `>= 2/20`, `CI90_lo(ΔS) > 0`, 1-sided McNemar `p < 0.0125`.
- **Strong Gain:** `CI90_lo(ΔG) >= 0.05`.
- **Quality Preservation (`V-G4`):** paired relative score `CI90_lo >= -1.0%` (`>= 0.99`) against each nonzero baseline; point regression `< 0.99` without superiority -> `KILL_POLICY`.
- **Strong Efficiency:** `CI90_hi(tokens_per_solve_ratio) <= 0.90` (T) and `CI90_hi(time_to_solve_ratio) <= 0.90` (W).
- **Verdicts:** `PASS_POWER` (requires BOTH Campaign T and Campaign W, all 20 unique tasks, verified hidden results, zero mock/dev flags), `PASS_SEARCH_EFFICIENCY`, `PASS_SILICON_ONLY`, `UNRESOLVED`, `KILL_POLICY`, `INVALID`.
- **Mock Tagging:** `--mock-session` runs strictly emit `"mock_dry_run_only": true` and NEVER qualify for live architectural claims.

## SUMMARY
All 20 comparator-network tasks (`3c4eda73...`), disjoint hidden C11 vectors (`020d58e3...`), C11 `232 B` network checkers, physical budgets, and Verdict Gates v2 thresholds are cryptographically frozen prior to GPU execution.
