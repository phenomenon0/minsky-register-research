---
zoom_level: 4
parent: "[[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]"
prerequisites:
  - "[[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]"
children: []
sources:
  - arena
  - mini-canary
  - lean-audit
takeaway: "Running a 3-task RTX 3090 mini-canary before the 20-task sweep proved live C11 OECP-2 witness wiring (14 witnesses on sort_n8 at 0.018% verify wall) while catching a 128-token formatting horizon that caused 96/96 flat and 95/96 parallel parse failures."
epistemic_tier: "LIVE RTX 3090"
---

# Diagnostic — 128-Token Formatting Horizon in C6-ARENA

Before committing 40+ minutes of GPU compute to the full 20-task Knuth 0-1 comparator-network sweep, Ceiling 6.0 ran a three-task live RTX 3090 **mini-canary** (`sort_n8`, `median_n9`, `extrema_n10`, capped at 4,096 physical decode rows per task under Campaign T). That low-cost diagnostic immediately validated the entire live end-to-end stack—batched GPU generation, exact `LlbWorkMeter` row accounting, `libllb_evidence_3f7fdeb3c377.so` 232-byte witness verification, and `LlbOmegaTx` coordination—while exposing a hard 128-token prompt-formatting bottleneck across all three arms before committing full-benchmark compute.

![[Diagnostic — 128-Token Formatting Horizon in C6-ARENA.svg]]

*Live RTX 3090 Campaign T mini-canary across sort_n8, median_n9, and extrema_n10 (4,096 physical decode rows per task): arm0_flat hit 96/96 finish=length (0 parses); arm1_bon parsed 1/96 (refuted on mask 1); arm2_omega accepted 14 live 232 B OECP-2 witnesses on sort_n8 (verify 0.018% wall, tx 0.006% wall) while hitting the same 128-token formatting ceiling (0 improvements).*

## Mechanism & Formal Model

In `omega/c6_arena/run.py` (`7535edf8`) and `omega/c6_arena/network_oracle.py`, each proposal burst caps per-lane generation at 128 tokens and expects a terse structured edit block terminated by `\nEND` (`DELETE a b`, `REPLACE a b <hex>`, `INSERT pos <hex>`, or `FULL <hex>`). Because `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` is an instruction-tuned chat model trained to narrate chain-of-thought prose before emitting code or structured outputs, a 128-token per-proposal budget acts as a **hard syntax truncation cliff**:

- Under serial `arm0_flat` (`B = 1`, 32 proposals × 128 tokens = 4,096 rows/task), the model spends all 128 tokens writing explanatory prose without reaching `\nEND`, triggering `finish=length` and `parse_ok=false`.
- Under parallel `arm1_bon` (`B = 8`, 4 bursts × 1,024 physical rows = 4,096 rows/task) and full `arm2_omega` (`B = 8` + Hadamard steering + 232 B C11 witness bridge + `LlbOmegaTx`), divergent trajectories occasionally emit `\nEND` early—creating padding rows that are strictly charged to `LlbWorkMeter`—and produce a handful of parseable candidate networks, yet still run out of token horizon before expressing multi-comparator rewiring edits that strictly lower cost below the starting odd-even transposition sort baseline ($n(n-1)/2$: `start_cost = 28, 36, 45`).

Separately, during the same Ceiling 6.0 triage block, an independent coverage audit of formal verification (`lean_coverage_review.md`) established that while `/home/omen/effortless-eureka/lean` contains 24 clean files and 536 theorems (`0` `sorry`, `0` custom axioms, `0` `native_decide`), **0 of 13 Minsky-Omega C11/CUDA headers had end-to-end Lean 4 coverage** (7 partial, 6 zero). Applying **via negativa**, `C6-LEAN` was formally cut (`via_negativa_c6_lean_dropped: true` in `c6_arena_build_receipt.json`) rather than bolting shallow wrapper proofs onto live silicon work.

## Empirical Measurements & Receipts

All three Campaign T mini-canary arms completed live on RTX 3090 (`raw_t_arm0_flat.json`, `raw_t_arm1_bon.json`, `raw_t_arm2_omega.json`, `burst_c6_2b.log`, flagged `MINI_CANARY_NOT_FINAL_GATE: true`):

| Live RTX 3090 Arm (`T`, 3 tasks × 4,096 rows) | Proposals / Bursts | Parse Breakdown | Verified Networks / Witnesses | Wall Time / Overhead (`sort_n8`) | Net Improvements |
|---|---|---|---|---|---|
| `arm0_flat` (`B = 1`) | 96 proposals (12,288 tok) | **96/96 `finish=length`** (0 parsed) | 0 verified | 0 parses across all 3 tasks | 0 / 3 |
| `arm1_bon` (`B = 8`, unsteered `T = 0.7`) | 96 proposals (9,712 useful + 2,576 pad, 87 distinct traj.) | **95/96 failed parse** (60 unterminated, 35 malformed); 1 parsed (`sort_n8` R2 L6, cost 28) | 0 verified (sole parsed candidate refuted on mask 1) | — | 0 / 3 |
| `arm2_omega` (`B = 8` + `OECP-2` + `LlbOmegaTx`) | 12,288 physical rows (`2,667 / 3,476 / 3,829` useful + `1,429 / 620 / 267` pad; `21 / 31 / 28` distinct traj.) | 26 / 32 / 32 `exec_errors` across the 3 tasks | **`sort_n8`: 1 distinct verified (cost 28), 14 live 232 B `OECP-2` witnesses accepted** (`store_cid: b718df1e...`) | `22.42 s` total; **`verify = 4.11 ms` (0.018%)**, **`tx = 1.39 ms` (0.006%)**, `meter = 4,096 == 4,096` | 0 / 3 (`gain = 0.0`) |

Two concrete findings follow from `raw_t_arm2_omega.json`:
1. **Systems overhead is effectively zero on real silicon:** Across a 22.42-second live RTX 3090 search on `sort_n8`, running the bit-parallel Knuth 0-1 verifier plus C11 `libllb_evidence` witness sealing consumed **4.11 ms (0.018% of wall time)** and transactional coordination consumed **1.39 ms (0.006% of wall time)**, with exact `LlbWorkMeter` reconciliation (`4,096 physical == 4,096 meter_decode`, `657 prefill`, `5 rollbacks`).
2. **Prompt framing & burst horizon are the real bottleneck:** Before running the frozen 20-task Campaign T & W evaluation, the prompt needs a strict zero-prose few-shot edit template (or a 256-token burst cap under the same 4,096-row total task ceiling) so all three arms emit parseable comparator edits instead of truncated narration.

## Failure Boundaries & Scope Limits

The mini-canary explicitly skipped hidden `gcc -O3` / `clang-21` sanitizer grading (`hidden_ok: null`, `MINI_CANARY_NOT_FINAL_GATE: true`) and did not persist raw failed text transcripts inside the JSON receipts. Zero solver ranking claims may be drawn from this diagnostic run; its sole function was catching the 128-token formatting horizon and verifying zero-overhead live witness/meter integration prior to the 20-task benchmark.

## Primary Sources & Evidence

- Live RTX 3090 3-arm mini-canary receipts: [`raw_t_arm0_flat.json`](../../receipts/c6-arena/mini-canary/raw_t_arm0_flat.json), [`raw_t_arm1_bon.json`](../../receipts/c6-arena/mini-canary/raw_t_arm1_bon.json), [`raw_t_arm2_omega.json`](../../receipts/c6-arena/mini-canary/raw_t_arm2_omega.json), [`burst_c6_2b.log`](../../receipts/c6-arena/mini-canary/burst_c6_2b.log)
- Arena build receipt & `C6-LEAN` cut audit: [`c6_arena_build_receipt.json`](../../receipts/c6-arena/c6_arena_build_receipt.json), [`lean_coverage_review.md`](../../astra_reviews/lean_coverage_review.md)

> **Up** · [[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]
> **Prerequisites** · [[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]
> **Built From** · [[Dual-Budget Metering and Knuth 0-1 Arena]]
> **Next** · [[Falsification — Bidirectional Fresh Control vs Learned Library]]
