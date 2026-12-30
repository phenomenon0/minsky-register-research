---
id: c7-l1-governing-law
title: "The Governing Transactional Law"
level: 1
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children:
  - "[[14_LlbExtensionV1_112B]]"
  - "[[15_Six_Seals_Single_Materializer]]"
  - "[[16_Three_Level_TCB]]"
  - "[[17_Effect_Matrix_KV_Provenance]]"
  - "[[18_Atomic_Additive_Work_Ledger]]"
  - "[[19_Lossless_Belnap_Compaction]]"
  - "[[20_Eight_Active_LOO_GC]]"
  - "[[21_Lean_437_Diff_Corpus]]"
related:
  - "[[02_Verification_Bottleneck]]"
  - "[[05_Loops_Overview]]"
  - "[[26_Tutorial_1_Transaction_Walkthrough]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
things:
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "specs/llb_c7_extension.h"
  - "prototypes/C7TransactionModel.lean"
  - "prototypes/stage_a_c11_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-1
  - c7/law
  - c7/transactional
---

# The Governing Transactional Law

No speculative proposal may alter authoritative execution or its own acceptance authority until an external oracle certifies its immutable descriptor closure before transaction freeze.

**Zoom Navigation:** `Parent: [[00_MOC_Minsky_Ceiling_7_Roof]]` · `Children: [[14_LlbExtensionV1_112B]], [[15_Six_Seals_Single_Materializer]], [[16_Three_Level_TCB]], [[17_Effect_Matrix_KV_Provenance]], [[18_Atomic_Additive_Work_Ledger]], [[19_Lossless_Belnap_Compaction]], [[20_Eight_Active_LOO_GC]], [[21_Lean_437_Diff_Corpus]]`.

```mermaid
stateDiagram-v2
    [*] --> Speculate: "Level-0 Proposal P (Isolated Sandbox)"
    Speculate --> Certify: "Level-1 Oracle Check (Writes ∩ Auth = empty)"
    Certify --> Freeze: "llb_c7_tx_freeze_with_closure() (6 Seals)"
    Certify --> Abort: "Reject (0 Authoritative Writes, Cost Charged)"
    Freeze --> Commit: "Level-2 LlbOmegaTx Single Atomic Commit"
    Commit --> Materialize: "Install_live == Install_recovery"
    Abort --> [*]
    Materialize --> [*]
```

## Lifting Ceiling 5.0 to Persistent Self-Modification

Minsky-Omega's Ceiling 5.0 law forbade token-branch speculation from mutating authoritative state before acceptance. Ceiling 7.0+ lifts that exact invariant to persistent self-modification via two mathematical equations:

$$\operatorname{Install}_{\text{live}}(A_e, D) \;\equiv\; \operatorname{Install}_{\text{recovery}}(A_e, D) \;\equiv\; \operatorname{Materialize}(A_e, D)$$

$$\operatorname{Writes}(P) \cap \operatorname{AuthorityClosure}(A_e) = \varnothing$$

Every kernel, method, search policy, or specialist enters the runtime as an immutable `112 B` `LlbExtensionV1` closure (`[[14_LlbExtensionV1_112B]]`) bound inseparably to `TX_FROZEN` via `llb_c7_tx_freeze_with_closure()` inside the existing six `LlbOmegaTx` seals (`[[15_Six_Seals_Single_Materializer]]`).

## Stage A Local Verification

Across Pass 4 (`B1–B6` closed locally; external Astra Round 4 pending quota reset), this law is checked by `1,438/1,438` tests across five pinned C11 scanners (`durable_id_ratio = 1.0440 [1.0341, 1.0540]`), `24/24` fresh-`execv` `tmpfs`+Btrfs crash recoveries, `44/44` audited Lean `4.37.1` declarations, and `22/22` (`264/264` fields) C11↔Lean differential parity (`[[21_Lean_437_Diff_Corpus]]`).

## Sources → Ideas → Mechanisms → Things

| Stage | Grounding |
|---|---|
| **Sources** | `[[22_Lineage_Early_Computation]]` (Von Neumann 1948/1966 Dual Use of Description, Tarski Stratification 1933). |
| **Ideas** | Unify live commit and crash recovery into one deterministic materializer while isolating mutable proposals from verification authority. |
| **Mechanisms** | Eight concrete Stage A mechanisms (`14` through `21`), anchored to `llb_c7_tx_freeze_with_closure()`. |
| **Things** | `specs/MINSKY_C7_MASTER_BLUEPRINT.md` (`0c652398`), `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/C7TransactionModel.lean` (`ce2ad3f2`), `prototypes/stage_a_c11_receipt.json` (`d22daac0`). |
