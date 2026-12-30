---
id: c7-l3-work-ledger
title: "Atomic Additive Work Ledger"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
related:
  - "[[01_Defensible_Roof_Kg]]"
  - "[[07_Loop_B_Parent_Memory_Discovery]]"
  - "[[08_Loop_C_Typed_Search_HGM]]"
  - "[[15_Six_Seals_Single_Materializer]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/llb_c7_extension.h"
  - "prototypes/test_c7_stage_a.c"
  - "prototypes/stage_a_c11_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-3
  - c7/mechanism
  - c7/accounting
---

# Atomic Additive Work Ledger

If failed searches, aborted branches, or crashed processes vanish from the denominator, an optimization loop can manufacture fake speedups; the work ledger enforces exact additive accounting with zero refunds across rollovers, overflows, and `SIGKILL` crashes.

> **Zoom Out:** [[03_Governing_Transactional_Law]] · **Related:** [[01_Defensible_Roof_Kg]] · [[07_Loop_B_Parent_Memory_Discovery]] · [[08_Loop_C_Typed_Search_HGM]] · [[15_Six_Seals_Single_Materializer]]

## Additive Work and Crash Reconciliation Flow

```mermaid
flowchart LR
    ATT["Branch Attempt (committed=0 in Crash Journal)"] --> DEC{"Single Commit Decision"}
    DEC -->|"Pre-Decision SIGKILL"| ABT["Survives as Aborted (committed=0, 0 Refunds)"]
    DEC -->|"Post-Decision Survives"| CMT["Promoted in Committed CAS Ledger (committed=1)"]
    ABT --> REC["llb_c7_work_journal_reconcile()"]
    CMT --> REC
    REC --> NEXT["Carried Forward Monotonically Into Epoch N+1"]
```

## Exact Set-Union Semantics

The ledger enforces one invariant: $W(A \cup B) = \sum_{e \in \text{Unique}(A \cup B)} w(e)$ across five resource counters (`cpu_ns`, `gpu_tokens`, `tool_calls`, `bytes_written`, `flops_est`). Every work event carries a unique 32-byte `event_id` sorted in memory and persisted as chained 256-event CAS segments (`omega.work_seg.v1`) with a symmetric 4,096-segment cap (`1,048,576` events) in both writer and reader.

Four properties are verified live in Pass 4 (Gate A5):

1. **Zero lossy rollover & exact dedup:** Recording 257 unit events, merging into an empty ledger, and replaying event 0 stays at exact count `257` (`T14`), while replaying the same `event_id` with conflicting payload returns `LLB_C7_ERR_WORK_CONFLICT` (`T17`). A 1,050-event, 5-segment chain (`500` committed + `550` aborted) reloads bit-identically from cold disk CAS.
2. **Atomic overflow refusal:** Merging two unit events into a ledger at `UINT64_MAX - 1` stages into a temporary copy, returns `LLB_C7_ERR_OVERFLOW` (`-26`), and leaves the destination byte-identical (`memcmp == 0`).
3. **True pre-decision vs. post-decision crash classification:** Before `publish()`, the writer child appends its epoch-3 attempt to the durable work journal with `committed = 0`—never pre-marked committed. When `SIGKILL` strikes pre-decision (`fi = 0..4`), reconciliation classifies epoch-3 work as aborted (`1` committed, `1` aborted); when `SIGKILL` strikes post-decision (`fi = 5..11`), the surviving committed CAS ledger preserves `committed = 1` with identical resource metrics (`2` committed, `0` aborted).
4. **Mandatory prior-ledger check & durable carry-forward:** `llb_c7_install_live()` and `llb_c7_install_recovery()` accept `prev_work_cid_opt` and reject any non-superset replacement (`LLB_C7_ERR_WORK_CONFLICT`). Across all `24/24` fresh-`execv` crash recoveries, the recovered child asserts exact event IDs, split, and all five resource totals (`250 cpu_ns, 25 gpu_tokens, 3 tool_calls, 160 bytes, 2,500 flops`), then commits a follow-up epoch carrying all three events (`325 cpu_ns, 32 gpu_tokens`) verified across a second cold reopen.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (Levin 1973, Schmidhuber OOPS 2004), [[25_Lineage_Frontier_RSI_AntiCollapse]] (LEGO-Prover `2504.03048`) |
| **Ideas** | Un-refunded, idempotent, crash-reconciled cost accounting keeps the `K_g` denominator honest |
| **Mechanisms** | `LlbC7WorkLedger`, staged atomic `merge`, chained 256-event CAS segments, `llb_c7_work_journal_reconcile()` |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/test_c7_stage_a.c` (`e3ab5788`), `prototypes/stage_a_c11_receipt.json` (`d22daac0`) |
