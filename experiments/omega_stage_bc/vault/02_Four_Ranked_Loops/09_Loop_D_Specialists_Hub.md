---
id: c7-l2-loop-d-hub
title: "Loop D: Economically and Causally Gated Specialists"
level: 2
parent: "[[05_Loops_Overview]]"
children:
  - "[[10_Specialist_From_Docs]]"
  - "[[11_Specialist_In_Time_JIT]]"
  - "[[12_Specialist_From_Verified_Traces]]"
  - "[[13_Compile_vs_Interpret_Law]]"
related:
  - "[[17_Effect_Matrix_KV_Provenance]]"
  - "[[20_Eight_Active_LOO_GC]]"
  - "[[27_Tutorial_2_Specialist_Decision_Tree]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[23_Lineage_Early_Neural_Nets]]"
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
things:
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "specs/c7_claims.json"
  - "dossiers/03_hardware_physics_and_substrate_ceiling.md"
epistemic_tag: UNRESOLVED-STAGE-BC
tags:
  - c7/level-2
  - c7/loop-d
  - c7/unresolved-stage-bc
---

# Loop D: Economically and Causally Gated Specialists

Auto-generated neural specialists are admitted only when expected reuse and survival beat keeping context in KV cache, and only under strict causal, retention, and garbage-collection gates.

**Zoom Navigation:** `Parent: [[05_Loops_Overview]]` · `Children: [[10_Specialist_From_Docs]], [[11_Specialist_In_Time_JIT]], [[12_Specialist_From_Verified_Traces]], [[13_Compile_vs_Interpret_Law]]` · `Related: [[17_Effect_Matrix_KV_Provenance]], [[20_Eight_Active_LOO_GC]], [[27_Tutorial_2_Specialist_Decision_Tree]]`.

```mermaid
flowchart LR
    HUB["Loop D: Conditional Specialists"] --> DOC["10 From Docs (T1-T2)"]
    HUB --> JIT["11 In-Time / JIT (T0-T2)"]
    HUB --> TRC["12 From Verified Traces (T3)"]
    HUB --> LAW["13 Compile-vs-Interpret Law (N_eff*D > H)"]
```

## Four Sub-Regimes and Mandatory Admission Gates

Loop D covers four extension kinds (`BORROWER`, `KV_PREFIX`, `LORA`, `POLICY`) across timescales `T0` (`us`) through `T3` (`min–hr`). Rather than treating weight compilation as a universal win, every candidate specialist must clear four gates:

1. **Economic Gate (`[[13_Compile_vs_Interpret_Law]]`):** Must satisfy `N_eff(N, m) * D > H` using exact `expm1/log1p` arithmetic and sign-aware conservative bounds (`R0..R8`).
2. **Causal & Provenance Gate (`[[17_Effect_Matrix_KV_Provenance]]`):** Exact model, quantization, tokenizer, and layout contract; zero hot `W += BA` trunk swaps in V1; read-only `4L` borrowers stay strictly outside causal boundaries.
3. **Anti-Forgetting & Canary Gate:** Independent held-out evaluation, `2,304`-position `v2core.py` retention pass (`np.random.default_rng(20261016)`), off-context canary, and zero authority mutations.
4. **Reversible Lifecycle (`[[20_Eight_Active_LOO_GC]]`):** Any specialist whose Welford leave-one-out upper confidence bound drops to `UCB(Delta_j) <= 0` transitions to `QUARANTINED` and restores the protected incumbent.

Empirical silicon measurements for Loop D remain explicitly tagged `UNRESOLVED-STAGE-BC` until Stage B0/B1 (RTX 3090) and Stage C (Free Colab Ultra, `$0` billed spend) execute under frozen preregistrations.

## Sources → Ideas → Mechanisms → Things

| Stage | Grounding |
|---|---|
| **Sources** | `[[22_Lineage_Early_Computation]]` (Futamura 1971), `[[23_Lineage_Early_Neural_Nets]]` (Fast Weights, ART, CLS), `[[24_Lineage_Frontier_Specialists_TTT]]`. |
| **Ideas** | Demote specialists from "magic ceiling" to a strictly metered, reversible fourth rung. |
| **Mechanisms** | Rules `R0..R8`, `3`-root frame policy, `v2core.py` retention gate, `8`-active Welford LOO GC. |
| **Things** | `specs/MINSKY_C7_MASTER_BLUEPRINT.md` (§2), `specs/c7_claims.json` (`b06c4ac6`), `dossiers/03_hardware_physics_and_substrate_ceiling.md`. |
