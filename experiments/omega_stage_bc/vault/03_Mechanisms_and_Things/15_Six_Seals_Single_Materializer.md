---
id: c7-l3-seals-materializer
title: "Six Seals and the Single Materializer"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
related:
  - "[[14_LlbExtensionV1_112B]]"
  - "[[16_Three_Level_TCB]]"
  - "[[18_Atomic_Additive_Work_Ledger]]"
  - "[[26_Tutorial_1_Transaction_Walkthrough]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
things:
  - "specs/llb_c7_extension.h"
  - "prototypes/test_c7_stage_a.c"
  - "prototypes/stage_a_c11_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-3
  - c7/mechanism
  - c7/transactions
---

# Six Seals and the Single Materializer

A self-modifying runtime must never split publication across a second sidecar commit or let live installation diverge from crash recovery; every extension closure binds before `freeze()` inside the six existing Minsky-Omega seals and installs through one deterministic function.

> **Zoom Out:** [[03_Governing_Transactional_Law]] · **Related:** [[14_LlbExtensionV1_112B]] · [[16_Three_Level_TCB]] · [[18_Atomic_Additive_Work_Ledger]] · [[26_Tutorial_1_Transaction_Walkthrough]]

## Single-Decision Binding and Materializer Identity

```mermaid
flowchart LR
    TX["Open LlbOmegaTx (Proof Witness + World Writes)"] --> FRZ["llb_c7_tx_freeze_with_closure()"]
    FRZ -->|"Transitive CAS + Real Write CIDs + Numeric Contract"| SEAL["Frozen 6 Seals (CONT PLAN KV GDN WORLD EVIDENCE)"]
    SEAL --> CMT["commits/<epoch>.commit (Atomic Publish)"]
    CMT -->|"Live Path"| MAT["llb_c7_materialize_from_coord()"]
    CMT -->|"SIGKILL -> Fresh execv Recovery"| MAT
    MAT --> EQ["memcmp(live_state, recovered_state) == 0"]
```

## How Pre-Freeze Closure Works

Early drafts risked two subtle failures: overloading `problem_cid` (breaking coexistence with `LlbProofDag` proof witnesses) and validating while the transaction remained `TX_OPEN` (allowing post-validation open writes before `freeze()`). Pass 4 eliminates both:

1. **Zero `problem_cid` collision:** `LlbC7PlanBinding` v3 binds `tx_id`, `branch_id`, `prev_commit_cid`, `plan_trace_cid` (covered by `LLB_TX_RES_PLAN`), and `coord->numeric_contract_cid`, staging `c7/plan_closure.bin` inside `WorldSTM` (covered by `LLB_TX_RES_WORLD`). One single transaction discharges a real 232-byte recurrence proof witness and installs four extensions (`METHOD`, `LORA`, causal `POLICY`, and pinned `KERNEL`) simultaneously.
2. **Inseparable freeze validation:** `llb_c7_tx_freeze_with_closure()` rejects pre-staged closures, checks every `tx->world.writes[]` path and real content digest CID, transitively resolves and domain-verifies every referenced CAS object (`spec_cid`, `evidence_cid`, `work_cid`, `work_receipt_cid`—returning `-16 ERR_MISSING_OBJECT` if any one is absent), stages `c7/plan_closure.bin`, immediately calls `llb_omega_tx_freeze()`, and verifies the resulting `TX_FROZEN` snapshot in lockstep. Post-freeze writes fail immediately, and `llb_c7_verify_frozen_tx_closure()` catches post-staging sneak writes.
3. **One materializer & fresh-process crash proof:** Both `llb_c7_install_live()` and `llb_c7_install_recovery()` delegate to `llb_c7_materialize_from_coord()`, passing the prior committed work ledger CID and real non-empty write CIDs. Across 24 real `fork()+SIGKILL` tests (`12` `tmpfs` + `12` Btrfs, covering 12/20 pinned fault hooks with in-hook reached markers `hook=<id>:reached:sig=9`), fresh `fork()+execv("--recover-child")` processes reproduce `memcmp == 0` parity, verify full post-decision state (`authority`, `extensions`, `work`, `evidence`, `world`, `EE`, `registry`, `KV`, `GDN`), and prove zero FD or `/dev/shm` leaks via fail-closed census helpers.

Warm matched-I/O identity publication overhead passes Gate A10 across all four timed builds (`Clang-21` `1.0440 [1.0341, 1.0540]`, `GCC-15` `1.0544 [1.0314, 1.0767]`, `ASan` `1.0324 [0.9872, 1.0756]`, `Valgrind` `1.0539 [1.0421, 1.0657]`, all `<= 1.10`). Durable zero-prefix `META_ONLY` commits remain rejected by pinned `llb_omega_tx.h:2446`, and recovery undo/redo fault hooks remain explicitly outside Stage A scope.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (von Neumann fixed controller `C`) |
| **Ideas** | One atomic commit decision and one shared materializer prevent split-brain installs and recovery drift |
| **Mechanisms** | `llb_c7_tx_freeze_with_closure()`, `llb_c7_verify_frozen_tx_closure()`, `llb_c7_materialize_from_coord()`, `24/24` fresh-`execv` SIGKILL matrix |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/test_c7_stage_a.c` (`e3ab5788`), `prototypes/stage_a_c11_receipt.json` (`d22daac0`) |
