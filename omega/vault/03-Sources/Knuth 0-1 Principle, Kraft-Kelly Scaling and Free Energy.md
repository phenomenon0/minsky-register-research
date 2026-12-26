---
zoom_level: 3
parent: "[[Dual-Budget Metering and Knuth 0-1 Arena]]"
prerequisites:
  - "[[Dual-Budget Metering and Knuth 0-1 Arena]]"
children:
  - "[[Diagnostic — 128-Token Formatting Horizon in C6-ARENA]]"
  - "[[Falsification — Bidirectional Fresh Control vs Learned Library]]"
sources:
  - classics
  - c6-arena-prereg
  - aime-report
takeaway: "Exhaustive O(C·2^n) bit-parallel evaluation under Knuth's 0-1 Principle eliminates heuristic verifier noise, while Kraft water-filling, correlated Kelly scaling, and non-refundable physical row metering forbid post-hoc oracle-union budget inflation."
epistemic_tier: "THEORY-SOURCE"
---

# Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy

Multi-branch LLM search papers routinely confound architectural search gains with unbilled compute inflation and noisy heuristic self-judges. In the December 21 AIME 2025 experiment (`AIME_REPORT.md`), pooling the post-hoc oracle union across `Arm 2` (`137,565` generated tokens, `14/30`) and `Arm 3B` (`162,853` generated tokens, `12/30`) reached `18/30` (`60.0%`), but constructing that union consumed `241,002` distinct branch tokens against a `30 × 6,144 = 184,320`-token single-policy ceiling (`+56,682` tokens, `+30.75%` budget overrun). Meanwhile, symmetric `2,048/2,048/2,048` branch caps starved deep derivations (`AIME2025-08, 17`), and unverified Python script crashes (`nonzero_exit_1`) overwrote four valid symbolic consensuses (`AIME2025-15, 16, 20, 25`).

![[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy.svg]]

*Bit-parallel Knuth 0-1 network verification and Helmholtz free-energy amplitude gating separate infinite-energy execution errors from verified improvements under strict dual physical-row and wall-clock budgets.*

## Mechanism & Formal Model

Four mathematical principles govern Minsky-Omega's search allocation, verification oracle, and statistical adjudication (`classics_minsky_feynman_math.md` §2.3, §4.3; `2026-12-26-c6-power-arena.md` §§1–4):

1. **Knuth's Zero-One Principle (TAOCP Vol. 3, §5.3.4, Theorem Z):** Any oblivious comparator network $N = \langle (i_1, j_1), \dots, (i_C, j_C) \rangle$ over $n$ wires computes a monotonically non-decreasing function of its inputs because $\min(f(x), f(y)) = f(\min(x, y))$ and $\max(f(x), f(y)) = f(\max(x, y))$ for every monotone threshold map $f(z) = \mathbf{1}_{z \ge \tau}$. Therefore, $N$ correctly extracts any target set of order-statistic ranks $R \subseteq \{0, \dots, n-1\}$ (`sort`, `low3`, `median`, `extrema`) over *all* real or `uint16_t` inputs $D^n$ if and only if it succeeds on all $2^n$ binary vectors $\{0, 1\}^n$. For $n \in \{8, \dots, 12\}$ ($2^n \le 4,096 = 64 \times 64$-bit machine words), bit-parallel evaluation replaces branchy comparisons with two bitwise instructions per comparator:

$$(w_{i}',\; w_{j}') \leftarrow (w_i \mathbin{\&} w_j,\; w_i \mathbin{|} w_j), \qquad T_{\text{verify}}(C, n) = O\!\left(C \cdot \lceil 2^n / 64 \rceil\right) \approx 4.2\text{–}20.1\text{ µs}$$

`host/llb_proof_dag.h:393-394,2033-2050` encapsulates the result in a `232 B` `OECP-2` witness (`48 B` body: `32 B` candidate CID + `2 B` binary input mask + `2 B` expected mask + `2 B` observed mask + `2 B` rank mask + `2 B` comparator count $C$ + `2 B` depth + `4 B` flags) checked by `LLB_CHK_NETWORK_CORRECT (4u)` or `LLB_CHK_NETWORK_COUNTEREXAMPLE (5u)`.
2. **Kraft Water-Filling & Correlated Kelly Effective Branch Count (Kraft 1949; Kelly 1956):** Maximizing $\sum_{i=1}^K p_i(1 - e^{-\lambda_i b_i})$ subject to $\sum_{i=1}^K b_i \le B_{\text{tot}}$ yields asymmetric water-filling allocations $b_i^* = [\lambda_i^{-1}\ln(p_i\lambda_i/\nu)]_+$, forbidding rigid equal splits once probe telemetry estimates survival hazard. Under pairwise inter-branch error correlation $\rho \in [0, 1]$, the effective number of independent search lanes obeys:

$$K_{\text{eff}}(K, \rho) = \frac{K}{1 + (K - 1)\rho}$$

As $\rho \to 1$ (unsteered duplicates), $K_{\text{eff}} \to 1$ while physical row cost scales by $K\times$, proving mathematically why orthogonal K-line decorrelation ($\rho \to 0$) and shared-prefix GDDR6X weight amortization (`3.539×` aggregate tok/s at `B = 8`) are jointly required.
3. **Helmholtz Free-Energy Adjudication:** Assigning trajectory $\tau_i$ energy $F(\tau_i) = E_{\text{NLL}}(\tau_i) + \lambda_{\text{ver}}E_{\text{ver}}(\tau_i) + \lambda_{\text{comp}}|\tau_i|/B_{\max} + \lambda_H \bar{H}_{\text{route}}(\tau_i)$ sets $E_{\text{ver}} = +\infty \implies A_i = e^{-F(\tau_i)/2T} \equiv 0$ on syntax/runtime crashes (`LLB_EV_EXEC_ERROR`), preventing dead scripts from zeroing valid consensus while giving exact zero verifier energy ($E_{\text{ver}} = 0$) only to independently checked witnesses.
4. **Non-Refundable Dual Budgets & Strong Fresh Baselines:** `C6-ARENA` charges every launched physical batch step $B \times \text{steps\_executed}$ regardless of early `END` stops or aborts across both Campaign T (`4,096` physical rows/task) and Campaign W (`24.000 s` wall/task), and withholds deterministic non-model baselines (padded Batcher odd-even merge sort + backward dependency pruning + Pohl $\lfloor 3n/2 \rfloor - 2$ extrema tournaments, solving `20/20` targets offline) as a fourth algorithmic control.

## Empirical Measurements & Receipts

| Verification / Historical Benchmark Quantity | Exact Verified Measurement | Artifact / Receipt |
|---|---|---|
| Historical AIME 2025 4 Python rescues (`21, 22, 24, 27`) | Broke wrong 2-of-2 consensuses `[840,840]->610`, `[746,746]->907`, `[112,112]->113`, `[459,459]->735` | `AIME_REPORT.md` (§3) |
| Historical AIME 2025 4 `Arm 3B` crash regressions (`15, 16, 20, 25`) | `nonzero_exit_1` / empty stdout overwrote valid `106, 237, 149, 19` (`12/30` net) | `AIME_REPORT.md` (§3) |
| Frozen `C6-ARENA` 20-task manifest (`n ∈ {8..12}` × 4 families) | SHA-256 `3c4eda73...`; start costs $C_0(n) \in \{28, 36, 45, 55, 66\}$; `20/20` Batcher/Pohl feasible | `2026-12-26-c6-power-arena.md` (§1.1–§1.2) |
| Disjoint hidden non-binary C11 grader (`gcc -O3` + `clang-21` ASan/UBSan) | `4,108` `uint16_t` vectors/task (`82,160` total, `0` binary), SHA-256 `020d58e3...` | `c6_arena_build_receipt.json` (`20440f85...`) |
| Exact 1-sided McNemar statistical power at $N = 20$ (`p < 0.0125`) | Zero-loss threshold requires $w \ge 7$ exclusive wins ($p = 0.0078125$; $w = 6 \Rightarrow 0.015625$) | `2026-12-26-c6-power-arena.md` (§4.2) |

## Failure Boundaries & Scope Limits

1. **Statistical power ceiling at $N = 20$:** Even if `Arm 2` achieves a true 30% zero-loss exclusive win rate per task, $\mathbb{P}[\operatorname{Bin}(20, 0.30) \ge 7] = 39.2\%$. Thus $N = 20$ is a high-effect discovery test; moderate positive gains landing in `UNRESOLVED` require a separately preregistered expanded cohort rather than post-hoc threshold relaxation.
2. **Model optimization vs classical algorithm discovery:** Clearing target $T_i$ (e.g., `sort_n8 <= 23` from $C_0(8) = 28$) measures matched-budget LLM search efficiency; beating Batcher's 19 comparators (or Green's 16-comparator optimal 8-sorter) is tracked separately and never conflated with beating unguided model baselines.
3. **128-token proposal horizon diagnostic:** Live RTX 3090 mini-canary execution (`raw_t_arm0_flat.json`, `raw_t_arm1_bon.json`, `raw_t_arm2_omega.json`) exposed a formatting truncation bottleneck at `D = 128` tokens prior to the full 20-task sweep ([[Diagnostic — 128-Token Formatting Horizon in C6-ARENA]]).

## Primary Sources & Evidence

- Knuth TAOCP Vol. 3 §5.3.4, Kraft/Kelly allocation, and Free-Energy equations: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§2.3, §4.3)
- Frozen `C6-ARENA` preregistration & Amendment A1 (`f61a493d...`): [`2026-12-26-c6-power-arena.md`](../../prereg/2026-12-26-c6-power-arena.md)
- Master C11 bridge & sanitizer build receipt (`7535edf8` / `282288d2`): [`c6_arena_build_receipt.json`](../../receipts/c6-arena/c6_arena_build_receipt.json)
- December 21 AIME 2025 per-problem baseline receipt: [`AIME_REPORT.md`](../../../experiments/gemma4_v2_upgrades/counterfactual_search/AIME_REPORT.md)

## Zoom in

- [[Diagnostic — 128-Token Formatting Horizon in C6-ARENA]]
- [[Falsification — Bidirectional Fresh Control vs Learned Library]]

> **Up** · [[Dual-Budget Metering and Knuth 0-1 Arena]]
> **Prerequisites** · [[Dual-Budget Metering and Knuth 0-1 Arena]]
> **Built From** · [[Dual-Budget Metering and Knuth 0-1 Arena]]
> **Next** · [[Diagnostic — 128-Token Formatting Horizon in C6-ARENA]]
