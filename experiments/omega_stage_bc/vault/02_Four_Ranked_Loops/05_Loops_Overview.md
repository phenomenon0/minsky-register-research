---
id: c7-l2-loops-overview
title: "The Four Ranked Compounding Loops"
level: 2
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children:
  - "[[06_Loop_A_Kernel_RSI]]"
  - "[[07_Loop_B_Parent_Memory_Discovery]]"
  - "[[08_Loop_C_Typed_Search_HGM]]"
  - "[[09_Loop_D_Specialists_Hub]]"
related:
  - "[[01_Defensible_Roof_Kg]]"
  - "[[03_Governing_Transactional_Law]]"
  - "[[14_LlbExtensionV1_112B]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "dossiers/03_hardware_physics_and_substrate_ceiling.md"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-2
  - c7/loops
---

# The Four Ranked Compounding Loops

Self-improvement loops are ranked strictly from hardest external oracle to most conditional weight specialization: Kernel RSI beats Discovery, Discovery beats Typed Search, and Typed Search beats Auto-Generated Specialists.

**Zoom Navigation:** `Parent: [[00_MOC_Minsky_Ceiling_7_Roof]]` · `Children: [[06_Loop_A_Kernel_RSI]], [[07_Loop_B_Parent_Memory_Discovery]], [[08_Loop_C_Typed_Search_HGM]], [[09_Loop_D_Specialists_Hub]]` · `Related: [[01_Defensible_Roof_Kg]], [[03_Governing_Transactional_Law]], [[14_LlbExtensionV1_112B]]`.

```mermaid
flowchart TD
    LA["Rank 1: Loop A — Verified Kernel/Compiler RSI (T4, Formal + Silicon)"]
    LB["Rank 2: Loop B — Parent-Memory Discovery & Checked Methods (T2-T3, C11/Lean)"]
    LC["Rank 3: Loop C — Typed Search & Scaffold Evolution (T2-T4, HGM CMP)"]
    LD["Rank 4: Loop D — Economically Gated Specialists (T0-T3, Doc/JIT/Traces)"]
    LA -->|"faster verified runtime"| LB
    LB -->|"checked reusable methods"| LC
    LC -->|"verified traces & schedules"| LD
```

## Why This Exact Ranking Matters

Every loop feeds the loop below it while relying on a strictly weaker verification oracle as you descend:

| Rank | Loop | Extension Kind | External Level-1 Oracle | Fallback on Failure |
|---:|---|---|---|---|
| **1** | `[[06_Loop_A_Kernel_RSI]]` | `LLB_EXT_KERNEL` (`EXECUTION`) | Lean `4.37.1` + SASS + `compute-sanitizer` + AB/BA silicon | `exec_dl_guarded` atomic revert |
| **2** | `[[07_Loop_B_Parent_Memory_Discovery]]` | `LLB_EXT_METHOD` (`OBSERVE`/`RECURRENT`) | Deterministic C11 checker / Lean `4.37.1` / ASan+UBSan | Immediate fresh search (`0` refunds) |
| **3** | `[[08_Loop_C_Typed_Search_HGM]]` | `LLB_EXT_POLICY` (`CAUSAL`/`TERMINAL`) | Frozen external eval under cost-normalized HGM `CMP` | Restore `protected_incumbent_cid` |
| **4** | `[[09_Loop_D_Specialists_Hub]]` | `BORROWER`, `KV_PREFIX`, `LORA`, `POLICY` | `R0..R8` + `2,304`-pos `v2core.py` + off-context canary | Quarantine via LOO GC, restore incumbent |

All four loops unify onto one `112 B` `LlbExtensionV1` descriptor (`[[14_LlbExtensionV1_112B]]`) and commit through the same six-seal `LlbOmegaTx` path (`[[15_Six_Seals_Single_Materializer]]`).

## Sources → Ideas → Mechanisms → Things

| Stage | Grounding |
|---|---|
| **Sources** | `[[22_Lineage_Early_Computation]]`, `[[24_Lineage_Frontier_Specialists_TTT]]`, `[[25_Lineage_Frontier_RSI_AntiCollapse]]`. |
| **Ideas** | Place formal/physical hardware improvement first and conditional neural weight compilation last. |
| **Mechanisms** | Four typed handoff contracts mapped across timescales `T0` (`us`) through `T4` (`hr`). |
| **Things** | `specs/MINSKY_C7_MASTER_BLUEPRINT.md` (§2), `dossiers/03_hardware_physics_and_substrate_ceiling.md` (§2.2). |
