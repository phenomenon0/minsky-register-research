---
zoom_level: 2
parent: "[[Orthogonal MoE Steering and Budgeted Search]]"
prerequisites:
  - "[[Orthogonal MoE Steering and Budgeted Search]]"
children:
  - "[[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]"
  - "[[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]"
sources:
  - arena
  - replay
  - flat
takeaway: "C6-ARENA enforces zero-refund physical decode-row and 24-second post-commit wall budgets across 20 comparator-network tasks verified by bit-parallel Knuth 0-1 and disjoint hidden C11 order-statistic grading."
epistemic_tier: "ARMED-GPU"
---

# Dual-Budget Metering and Knuth 0-1 Arena

Multi-branch LLM search evaluations routinely manufacture illusory wins through three accounting leaks: billing only accepted winner tokens while hiding discarded sibling rollouts, comparing post-hoc oracle unions that exceed a single run's token budget (as in the earlier 18/30 AIME union requiring `241,002` tokens against a `184,320` cap), or grading self-authored regex outputs without an independent implementation-fidelity oracle. Evaluating whether structured transactional agency (`Arm 2`) genuinely outperforms flat sequential refinement (`Arm 0`) and naive parallel Best-of-$N$ (`Arm 1`) requires matched physical work, matched wall-clock deadlines, exhaustive public verification, and a disjoint post-search compiled C11 test suite.

![[Dual-Budget Metering and Knuth 0-1 Arena.svg]]

*Dual-budget physical row and post-commit wall-clock metering in `C6-ARENA`, showing bit-parallel Knuth 0-1 verification, `232 B` C11 evidence ingestion, commit-before-`PROMOTE_LANE` ordering, and disjoint hidden `uint16_t` C11 grading.*

## Mechanism & Formal Model

Frozen prior to model execution in `2026-12-26-c6-power-arena.md` (Amendment A1 `sha256: f61a493d54665ee4...`), `C6-ARENA` (`omega/c6_arena/run.py`) evaluates 20 comparator-network synthesis tasks (`manifest sha256: 3c4eda73f741c69c...`) crossing five wire widths $n \in \{8, 9, 10, 11, 12\}$ with four rank specifications (`sort`, `low3`, `median`, `extrema`). Every task begins from odd-even transposition sort of initial comparator count $C_0(n) = n(n - 1)/2 \in \{28, 36, 45, 55, 66\}$ with binary solve thresholds $T_i$ requiring integer-floored comparator reductions of at least 15% (`sort`), 25% (`low3`), 30% (`median`), and 40% (`extrema`), benchmarked alongside withheld deterministic Batcher odd-even merge and Pohl $\lfloor 3n/2 \rfloor - 2$ tournament references.

Models propose bounded network-edit programs (`DELETE a b`, `REPLACE a b <hex>`, `INSERT pos <hex>`, `FULL <hex>`, $\le 8$ commands, $\le 96$ comparators, terminated by `END`) at matched temperature $T = 0.7$ over Gemma-4 26B (`ctx_cap = 12,288`, folded global KV). By Knuth's Zero-One Principle (TAOCP Vol. 3 §5.3.4), an oblivious comparator network selects monotonic order statistics over arbitrary inputs iff it succeeds on all $2^n$ binary inputs $\{0, 1\}^n$. For $n \le 12$ ($2^n \le 4{,}096$), packing 64 binary vectors per 64-bit word evaluates every compare-exchange $(i, j)$ via `low = w[i] & w[j]` and `high = w[i] | w[j]` across 8 CPU threads. Syntax errors isolate as `LLB_EV_EXEC_ERROR`, whereas checked proposals emit `232 B` `OECP-2` witnesses (`LLB_CHK_NETWORK_CORRECT = 4`, `LLB_CHK_NETWORK_COUNTEREXAMPLE = 5`) into a persistent task-scoped C11 `LlbEvidenceStore` (`libllb_evidence_3f7fdeb3c377.so`, `sha256: 6956079e3599...`).

Under `Arm 2`, incumbent cost follows a strict ratchet $C_{t+1} = \min(C_t, \min_{j \in V_t} C_{t,j})$: only strictly smaller verified networks ($C_{t,j} < C_t$) commit a `1,360 B` `OMCM0002` record via [[Zero-Pointer POSIX 2PC and Crash Recovery]] *before* `PROMOTE_LANE` verifies `rec.tape_cid == llb_tx_compute_tape_cid(rec.prev_pos, acc, lane_ids)`. On all-failing rounds, `first_repulsive_lane` selects the lowest steered lane $\ell \in \{1,\dots,7\}$ with `parse_ok == True`, `oracle.ok == False`, and `accepted_length` $> 4$ (`CAPTURE_RLOG_STEP = 4`), updating its router censor (`eta = 4.0`, `max_abs = 2.0`, Shewchuk exact BF16 zero-sum). Post-search `--grade-only` compiles every incumbent under `gcc 15.2.1 -O3` and `clang-21 -fsanitize=address,undefined` against `4,108` disjoint non-binary `uint16_t` vectors per task (`82,160` total, `sha256: 020d58e3a4da6cb7...`); any public-vs-hidden disagreement classifies the run as `INVALID`.

All three arms execute under two zero-refund budgets reconciled against C session `STATS`. **Campaign T** caps each task at `4,096` physical decode rows ($\text{physical\_decode\_rows} = \text{useful\_tokens} + \text{padding\_rows}$, charging `8 × 128 = 1,024` rows per full burst regardless of early `END` stops or aborts). **Campaign W** caps each task at `24.000 s` monotonic wall time measured at post-commit completion. Under Verdict Gates v2 (`B = 4,000` paired bootstrap, `seed = 20261016`), `PASS_POWER` requires `100%` structural/hidden integrity, $\Delta S \ge +2/20$, $\text{CI90}_{\text{lo}}(\Delta S) > 0$, exact one-sided McNemar $p < 0.0125$ ($w \ge 7$ zero-loss wins: $2^{-7} = 0.0078125$), and $\text{CI90}_{\text{lo}}(\Delta G) \ge +0.05$ against *both* `Arm 0` and `Arm 1` across Campaigns T and W.

## Empirical Measurements & Receipts

Pre-GPU certification (`c6_arena_build_receipt.json` v6, `7535edf8`; `c6_round2e_micro_stamp.md`) passed `35/35` C11 network-witness ASan checks (`1,856/1,856` 1-bit tamper rejections), `16/16` Python-C11 parity tests, `8/8` E2E tests (including `23.999 s` vs. `24.001 s` deadline split), **164/164 JSONL wire negative controls**, `9/9` `--grade-only` provenance controls, and `35/35` `judge.py` controls. Live RTX 3090 3-task Campaign T mini-canary telemetry (`sort_n8`, `median_n9`, `extrema_n10` at $D = 128$, `MINI_CANARY_NOT_FINAL_GATE`) recorded:

| Live Mini-Canary Arm (`4,096` rows/task) | Wall Time / Task | Parsed Proposals | C11 `232 B` Witnesses | Verify / 2PC Wall (`sort_n8`) | Cost Improvements |
|---|---|---:|---:|---:|---:|
| **`arm0_flat` (`B = 1`)** | `41.27–42.99 s` | `0 / 96` (`96` length-hit) | `0` | `11.05 ms` / `0.02 ms` | `0` |
| **`arm1_bon` (`B = 8`, $\alpha = 0$)** | `17.92–22.52 s` (`1.83–2.40×` per task; `2.05×` agg.) | `1 / 96` (`input_mask = 1` refuted) | `0` | `3.75 ms` / `0.71 ms` | `0` |
| **`arm2_omega` (`B = 8`, steered + 2PC)** | `22.42–25.95 s` | `14 / 104` (`14/40` on `sort_n8`) | `14` (`n_atoms = 16`, `b718df1e...`) | `4.11 ms` / `1.39 ms` (`0.024%`) | `0` |

## Failure Boundaries & Scope Limits

1. **128-token formatting horizon bottleneck:** Under `<|channel>thought\n<channel|>` prompting at $D = 128$, Gemma-4 26B exhausts most 128-token budgets before emitting `END` (`0/96` parsed on `Arm 0`, `1/96` on `Arm 1`, `14/104` on `Arm 2`), and offline TB20 replay (`6/20 -> 7/20` in `offline_forensic_replay.json`) remains a retrospective selection replay rather than live generation.
2. **Full 20-task Campaign T & W status:** The 3-task mini-canary intentionally leaves `hidden_ok = null` and carries `MINI_CANARY_NOT_FINAL_GATE`; decisive 20-task Campaign T, Campaign W, hidden C11 grading, and causal ablations (`A2-R`, `A2-H`, `A2-G`, `A2-E`, `A2-T`, `A2-B4`, notably $B = 4, D = 256$) remain pending live GPU execution.
3. **Statistical power floor at $N = 20$:** Because exact one-sided McNemar $p < 0.0125$ requires $\ge 7$ zero-loss exclusive wins ($P[\operatorname{Bin}(20, 0.30) \ge 7] = 39.2\%$), moderate positive search gains will land in `UNRESOLVED` without a separately preregistered larger cohort.

## Primary Sources & Evidence

- **Classical foundations:** D. E. Knuth, *The Art of Computer Programming, Vol. 3: Sorting and Searching* (§5.3.4, Zero-One Principle, 1973); K. E. Batcher, *Sorting Networks and Their Applications* (AFIPS 1968); I. Pohl, *A Sorting Problem and Its Complexity* (CACM 1972).
- **Preregistration, reviews & receipts:** [`2026-12-26-c6-power-arena.md`](../../prereg/2026-12-26-c6-power-arena.md), [`c6_arena_build_receipt.json`](../../receipts/c6-arena/c6_arena_build_receipt.json), [`c6_round2e_micro_stamp.md`](../../astra_reviews/c6_round2e_micro_stamp.md), [`offline_forensic_replay.json`](../../receipts/w1-cognition/offline_forensic_replay.json), and live mini-canary receipts [`raw_t_arm0_flat.json`](../../receipts/c6-arena/mini-canary/raw_t_arm0_flat.json), [`raw_t_arm1_bon.json`](../../receipts/c6-arena/mini-canary/raw_t_arm1_bon.json), [`raw_t_arm2_omega.json`](../../receipts/c6-arena/mini-canary/raw_t_arm2_omega.json).

## Zoom in

- [[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]
- [[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]

> **Up** · [[Orthogonal MoE Steering and Budgeted Search]]
>
> **Prerequisites** · [[Orthogonal MoE Steering and Budgeted Search]]
>
> **Built From** · [[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]
>
> **Next** · [[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]
