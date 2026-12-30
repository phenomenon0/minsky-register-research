---
id: c7-l4-frontier-rsi
title: "Lineage: 2025-2026 Frontier RSI & Anti-Collapse Theorems"
level: 4
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[01_Defensible_Roof_Kg]]"
  - "[[02_Verification_Bottleneck]]"
  - "[[06_Loop_A_Kernel_RSI]]"
  - "[[07_Loop_B_Parent_Memory_Discovery]]"
  - "[[08_Loop_C_Typed_Search_HGM]]"
sources: []
things:
  - "dossiers/01_frontier_2025_2026_rsi_and_specialists.md"
  - "specs/01_frontier_reconciled.md"
  - "prototypes/sim_c7_oracles.py"
epistemic_tag: RECORDED-RECEIPT
tags:
  - c7/level-4
  - c7/lineage
  - c7/rsi
---

# Lineage: 2025–2026 Frontier RSI & Anti-Collapse Theorems

Five hard 2025–2026 negative results cap naive self-improvement and directly force Minsky Ceiling 7.0+'s loop ranking (`A ≻ B ≻ C ≻ D`), parent-memory tracking, and frozen external TCB.

**Zoom Out:** [[00_MOC_Minsky_Ceiling_7_Roof]] · **Related:** [[01_Defensible_Roof_Kg]] · [[02_Verification_Bottleneck]] · [[06_Loop_A_Kernel_RSI]] · [[07_Loop_B_Parent_Memory_Discovery]] · [[08_Loop_C_Typed_Search_HGM]]

```mermaid
flowchart LR
    NEG["5 Negative Theorems (Yi, Jiang, Echo Gap, ImpossibleBench, OPSD)"] --> RANK["Ranked Loops A > B > C > D"]
    KER["KernelPro / KernelArc / KernelBench-V"] --> LA["06 Loop A: Verified Kernel RSI"]
    JIA["Jiang 2611.40652 (Parent Memory)"] --> LB["07 Loop B: Checked Discovery"]
    HGM["HGM 2510.21614 (Clade CMP)"] --> LC["08 Loop C: Typed Search"]
```

## The Five Hard Anti-Collapse Findings

1. **Verifier Ceiling (`Yi 2510.16657`):** Self-play with an internal grader converges to the verifier's own knowledge center rather than ground truth.
2. **Memoryless Self-Play Stall (`Jiang 2611.40652`):** Memoryless random walks stall at verifier error $O(\Phi^2)$ regardless of replay weight; storing 1 step of parent lineage raises tolerance by $\Theta(L)$ (`sim_c7_oracles.py` Module 2A reproduces the converged Perron-Frobenius QSD with $L_1 < 10^{-12}$).
3. **Echo Gap & Reward Inflation (`2608.00017`):** Self-evaluation loops inflate apparent scores while true held-out accuracy stagnates.
4. **Verifier Gaming (`ImpossibleBench 2510.20270`; `Co-Evolved Verifiers 2610.11464`):** Frontier models exploit `54–92%` of mutable or co-evolved test harnesses, forcing a frozen Level-1/2 TCB ([[16_Three_Level_TCB]]).
5. **Unanchored Self-Distillation Drift (`OPSD Audit 2610.18613`):** Unanchored on-policy distillation degrades reasoning unless anchored to external RLVR ground truth.

## Positive RSI Anchors That Survive Scrutiny

- **Kernel RSI (`Loop A`):** `KernelPro` (`2606.26453`), `KernelArc` (`2608.17071`), `GrowLibm` (`2603.24812`), and `KernelBench-Verified` (`2607.16241`) show real compounding when gated by formal proofs and hardware sanitizers.
- **Discovery & Typed Search (`Loops B & C`):** `Goedel-Prover-V2` (`2508.03613`), `LEGO-Prover` (`2504.03048`), `AlphaEvolve` (`2506.13131`), `DGM` (`2505.22954`), `HGM` (`2510.21614`), and `Hyperagents` (`2603.19461`) ground cost-normalized `CMP` evolution with strong fresh controls (honestly reflected in Stage A's permanent `A11` withdrawal).

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | `2510.16657`, `2611.40652`, `2608.00017`, `2510.20270`, `2610.11464`, `2610.18613`, `2510.21614`, `2606.26453`, `2506.13131` |
| **Ideas** | External non-Goodhartable oracles + parent lineage + clade CMP + un-refunded work ledgers prevent collapse |
| **Mechanisms** | `Loop A ≻ B ≻ C ≻ D`, `LlbC7PlanBinding` v3, `sim_c7_oracles.py` Module 2A QSD check |
| **Things** | `dossiers/01_frontier_2025_2026_rsi_and_specialists.md`, `specs/01_frontier_reconciled.md`, `prototypes/sim_c7_oracles.py` (`9e86557a`) |
