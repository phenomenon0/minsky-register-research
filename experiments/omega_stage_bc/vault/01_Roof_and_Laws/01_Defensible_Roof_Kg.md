---
id: c7-l1-roof-kg
title: "The Defensible Roof and Compounding Law (K_g)"
level: 1
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[02_Verification_Bottleneck]]"
  - "[[05_Loops_Overview]]"
  - "[[18_Atomic_Additive_Work_Ledger]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "specs/02_math_foundations_revised.md"
  - "prereg/2026-12-26-c7-rsi-roadmap.md"
epistemic_tag: MODELED-ANALYTICAL-OR-STYLIZED
tags:
  - c7/level-1
  - c7/law
---

# The Defensible Roof and Compounding Law (K_g)

Recursive self-improvement is defensible only when an inheriting system beats a matched-budget fresh control on independently verified outcomes per total un-refunded cost.

**Zoom Navigation:** `Parent: [[00_MOC_Minsky_Ceiling_7_Roof]]` · `Children: none` · `Related: [[02_Verification_Bottleneck]], [[05_Loops_Overview]], [[18_Atomic_Additive_Work_Ledger]]`.

```mermaid
flowchart LR
    P["Frozen Workload Distribution P"] --> I["Inheriting Campaign I (Carries Verified Artifacts)"]
    P --> R["Resetting Control R (Matched Budget, Fresh Start)"]
    I --> UI["U_g^I = Verified Outcomes / Complete Cost (0 Refunds)"]
    R --> UR["U_g^R = Verified Outcomes / Complete Cost (0 Refunds)"]
    UI --> KG["Compounding Ratio K_g = (U_g^I / U_0^I) / (U_g^R / U_0^R)"]
    UR --> KG
```

## Why Unbounded RSI Claims Fail

Claims of unbounded, non-Goodhartable, or indefinitely accelerating self-improvement collapse under formal and empirical scrutiny. A machine can look smarter simply by hiding failed branch compute, overfitting a weak self-grader, or burning more tokens than a clean baseline (`LEGO-Prover`, `2504.03048`).

The highest defensible roof is a bounded, transactional neural-symbolic computer that improves independently verified useful work per complete resource cost across generations on an explicitly specified workload distribution, while keeping a recoverable stronger-or-equivalent incumbent at every generation.

## The Primary Estimand

Over a frozen workload distribution $P$, aggregate productivity is:

$$U(S) = \frac{\sum_{x \in P} \text{independently\_accepted\_useful\_outcomes}(S, x)}{\sum_{x \in P} \text{complete\_resource\_cost}(S, x)}, \qquad K_g = \frac{U_g^I / U_0^I}{U_g^R / U_0^R}$$

Complete resource cost charges every discovery attempt, failed branch, rollback, compilation step, check, regression test, and deployment to the denominator with zero refunds (`[[18_Atomic_Additive_Work_Ledger]]`). Inheritance pays off only when $K_g > 1$ against a strong fresh control $R$—the exact discipline that led us to permanently withdraw synthetic discovery gate `A11` when a fresh bidirectional solver beat our bytecode fixture (`27,783` vs `449,535` units).

## Sources → Ideas → Mechanisms → Things

| Stage | Grounding |
|---|---|
| **Sources** | `[[22_Lineage_Early_Computation]]` (Levin 1973, Bennett Logical Depth 1988), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (`LEGO-Prover` `2504.03048`). |
| **Ideas** | Measure compounding strictly against a matched-budget resetting control with zero cost refunds and a protected incumbent. |
| **Mechanisms** | Estimand `U(S)`, ratio `K_g`, durable additive work ledger, and `protected_incumbent_cid`. |
| **Things** | `specs/MINSKY_C7_MASTER_BLUEPRINT.md` (§1), `specs/02_math_foundations_revised.md` (`065c494d`), `prereg/2026-12-26-c7-rsi-roadmap.md` (`54e487b2`). |
