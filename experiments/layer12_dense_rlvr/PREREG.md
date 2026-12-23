# Pre-Registration — Layer 1 & Layer 2a Dense Minsky Register RLVR (`Qwen/Qwen3.5-9B`)

- **Frozen Date:** 2026-12-15 (prior to any cloud GPU execution)
- **Branch:** `feat/layer12-dense-rlvr` (`minsky-register-research`)
- **Primary Model:** `Qwen/Qwen3.5-9B` (BF16, 32L dense 3:1 hybrid: 24 Gated DeltaNet + 8 Full Attention, `d=4096`)
- **Hardware:** Modal `1× H200` (141 GB HBM3e, `public.ecr.aws/whitecircle/halo:hopper-1.3.0`) + Baseten `DeepSeek-V4.1-Flash-1017-Fast` for Stage-1 verified SFT trace augmentation.
- **Verdict Doctrine:** Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`) — thresholds frozen prior to runs; all drops carry exact numbers.

---

## Frozen 5-Op Existing-Vocab Minsky ISA

No embedding resizing or new special tokens:
1. `<minsky_push/>` or `<minsky_push budget="N"/>` — checkpoint KV cursor + GDN/conv state + callee-saved registers; `R[1]` (depth) increments.
2. `<minsky_pop>summary</minsky_pop>` — roll back KV cursor + GDN/conv state to `saved_pos`; archive evicted child token IDs into Host-RAM spill arena under monotonic `int64` handle `h` (`R[2] = h`); inject `\n<minsky_ret h="h">summary</minsky_ret>\n` at `saved_pos`.
3. `<minsky_commit/>` — drop top saved checkpoint (`0 ms`, `0 B`), promoting live child KV+GDN state into parent.
4. `<minsky_load h="H"/>` — push nested frame and recall spilled text for handle `H` as `\n<minsky_recalled h="H">...</minsky_recalled>\n`.
5. `<minsky_reg op="set|inc|dec|add|sub|get|cmp" r="K" v="V"/>` — execute exact overflow-checked `int64` register VM op in `0` GPU FLOPs; inject `\n<minsky_val r="K" z="0|1">VAL</minsky_val>\n`.

---

## Frozen Gate Thresholds & Kill Criteria

### Gate 0 — Layer 1 Dense `Qwen/Qwen3.5-9B` Silicon Parity (`~$1–$2`)
- **G0.1 (Lossless FP32/Native Rollback):** `max_abs_logit_diff <= 1e-4` in BF16 (`0.0` in deterministic FP32 math), `32/32` greedy AR match across `dense_127`, `sparse_2113`, `depth4_nested`, `cycles4`, and `COMMIT_IN_PLACE`.
- **G0.2 (Compressed `Q8_0` / `FP16` Dense Parity vs. MoE Cliff):** Measure `step0_kl`, `tf_max_kl`, `tf_min_cos`, and `32/32` AR match under `Q8_0` & `FP16` on Dense `Qwen3.5-9B`. Pass criterion: `Q8_0` achieves `32/32` greedy match across all 4 suites with `step0_kl < 1e-4` (or `HYBRID_Q8` pinning early 6 GDN layers meets the gate if uniform `Q8_0` exceeds `1e-4`).
- **G0.3 (Segment-Tree Rollout-vs.-Backprop Log-Prob Parity):** Across a multi-pop + commit + load trajectory, `max_abs_logprob_diff <= 2e-2` (BF16 numerical noise; `<1e-5` in FP32) between live stateful Minsky rollout log-probs and Segment-Tree forward-pass log-probs.
- **Kill Criterion:** Stop immediately if G0.1 or G0.3 fails (runtime or segment causality bug).

### Gate 1 — Stage-1 SFT + 30-Step Segment-Tree GRPO Smoke (`~$5–$8`)
- **G1.1 (Syntax & Compliance):** SFT LoRA (`r=32`, `alpha=64`) achieves `>= 95%` syntactically valid Minsky ops on held-out Q1/Q2/Q3 prompts without breaking base reasoning.
- **G1.2 (Online Segment-GRPO Health):** 30-step online Segment-GRPO smoke exhibits finite gradients (`0` NaN/Inf), `mean_kl < 0.15`, non-zero group advantage variance (`std > 0.05`), and non-degenerate op usage (`pop_rate > 0.15` on Q2, `reg_rate > 0.50` on Q1, `commit_rate > 0.10` on Q3).
- **Kill Criterion:** Stop before full RLVR if SFT compliance `< 90%` (switch to `Qwen3.5-9B-Base` or fix SFT mix) or if GRPO collapses to zero pops / blind garbage pops.

### Gate 2 (Goal G2) — Full Online Segment-GRPO + 3-Seed Head-to-Head Eval (`~$15–$25`)
Evaluated across 3 deterministic verifiable suites against (i) **Stock Flat `Qwen3.5-9B` (unbounded KV)** and (ii) **Stock Flat `Qwen3.5-9B` (matched working-KV cap)**:
- **Q1 (Direct Minsky Registers — Exact Counting / State Machine / Loop Tracking):** Train `N=10..40`, evaluate **OOD `N=80..200`** (`4×–5×` length). Pass: `>= 95%` exactness OOD and `>= +20 pp` over Stock Flat `9B`.
- **Q2 (Scoped Frames + Learned `<LOAD>` — Multi-File Dependency Recall under `4K` Working-KV Cap):** 16–32 files (`16K–48K` virtual tokens), zero external filename oracle. Pass: `>= 5×` lower peak active KV than unbounded flat, `>= +10 pp` over KV-capped flat, accuracy within `<= 2 pp` of (or beating) unbounded flat, and learned selective `<LOAD>` avoiding blind-reload wall regressions.
- **Q3 (`POP` vs. `COMMIT` Hard Multi-Step Math & Python):** Pass: `0%` truncation rate, `>= +3 pp` vs. compute-matched flat baseline (or equal accuracy at `>= 2×` lower peak KV), and `0` blind-pop regressions on long unbroken derivations (`<COMMIT>` active).

---

## Reward Function (Frozen — Correctness-Gated)
For trajectory $\tau$ on task $x$ with binary deterministic verifier $c(\tau) \in \{0, 1\}$:
- `R_total(tau) = 1.0 * c(tau) + c(tau) * (0.25 * kv_saving_ratio + 0.15 * clean_op_bonus - 0.05 * wasted_reloads) - 0.10 * syntax_errors`
- Efficiency bonuses are strictly gated by `c(tau)` so wrong answers never receive positive KV-compression reward.
