---
id: c7-l2-loop-c-search
title: "Loop C: Typed Search and Scaffold Evolution (HGM CMP)"
level: 2
parent: "[[05_Loops_Overview]]"
children: []
related:
  - "[[16_Three_Level_TCB]]"
  - "[[17_Effect_Matrix_KV_Provenance]]"
  - "[[18_Atomic_Additive_Work_Ledger]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/llb_c7_extension.h"
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "prototypes/C7TransactionModel.lean"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-2
  - c7/loop-c
  - c7/search-evolution
---

# Loop C: Typed Search and Scaffold Evolution (HGM CMP)

Evolving typed search schedules by descendant clade metaproductivity inside a crash-safe sandbox avoids both greedy single-step traps and self-bricking edits.

**Zoom Navigation:** `Parent: [[05_Loops_Overview]]` · `Children: none` · `Related: [[16_Three_Level_TCB]], [[17_Effect_Matrix_KV_Provenance]], [[18_Atomic_Additive_Work_Ledger]]`.

```mermaid
flowchart TD
    INC["protected_incumbent_cid (Always Recoverable)"] --> PLAN["LlbC7PlanBinding v3 (PLAN Seal)"]
    PLAN --> CLADE["Descendant Branches (Cost-Normalized HGM CMP)"]
    CLADE -->|"CMP improves & TCB clean"| PROM["Promote New Plan CID (LlbOmegaTx)"]
    CLADE -->|"Timeout / Failure / Regression"| INC
```

## Mechanism and Failure Modes Solved

Two historical failures bound scaffold self-modification: Lenat & Brown (1984) proved untyped heuristic mutation collapses without a dense typed representation, and `HGM` (`2510.21614`) showed single-lineage self-editors like `SICA` brick themselves after `45%` of budget while greedy parent selection mis-ranks long-term evolvability.

Loop C restricts search evolution to versioned, typed `LlbC7PlanBinding` v3 artifacts (`LLB_EXT_POLICY`, strictly `CAUSAL` or `TERMINAL` — never `OBSERVE`):

- **Immutable Plan Binding:** Pins `attribution_horizon`, `branch_reserved_tokens`, `protected_incumbent_cid`, ordered kernel/method/policy references, and explicit causal boundaries before `llb_c7_tx_freeze_with_closure()`.
- **Cost-Normalized Clade Scoring:** Scores lineages under local `HGM` Clade-Metaproductivity (`CMP`) over horizon `H_attr`, splitting shared ancestor cost by `1/k`, charging all censored and failed branches to the denominator, and crediting only marginal delta over reused ancestors.
- **Hard Safety Invariant:** Zero writes to `AuthorityClosure(A_e)`; any timeout or failure falls back immediately to `protected_incumbent_cid`.

## Sources → Ideas → Mechanisms → Things

| Stage | Grounding |
|---|---|
| **Sources** | `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (`HGM` `2510.21614`, `DGM` `2505.22954`, `Hyperagents` `2603.19461`, `Live-SWE` `2511.13646`), `[[22_Lineage_Early_Computation]]` (Lenat & Brown 1984, Minsky Critic-Selector 2006). |
| **Ideas** | Evolve typed search schedules by descendant cost-normalized productivity while keeping an immutable fallback incumbent. |
| **Mechanisms** | `LLB_EXT_POLICY`, `LlbC7PlanBinding` v3, `protected_incumbent_cid`, `LlbWorldStm` CoW sandboxes. |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `specs/MINSKY_C7_MASTER_BLUEPRINT.md` (§2), `prototypes/C7TransactionModel.lean` (`ce2ad3f2`). |
