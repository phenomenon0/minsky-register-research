---
id: c7-tutorial-1-tx-walkthrough
title: "Tutorial 1: Walk One Transaction End-to-End"
level: tutorial
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[03_Governing_Transactional_Law]]"
  - "[[14_LlbExtensionV1_112B]]"
  - "[[15_Six_Seals_Single_Materializer]]"
  - "[[18_Atomic_Additive_Work_Ledger]]"
  - "[[28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
things:
  - "specs/llb_c7_extension.h"
  - "prototypes/test_c7_stage_a.c"
  - "prototypes/stage_a_c11_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/tutorial
  - c7/transactions
  - c7/crash-recovery
---

# Tutorial 1: Walk One Transaction End-to-End

Follow one concrete self-modification transaction from Level-0 staging through inseparable freeze, atomic publication, `SIGKILL` interruption, and fresh-process crash recovery with durable work carry-forward.

> **Zoom Out:** [[00_MOC_Minsky_Ceiling_7_Roof]] · **Related:** [[03_Governing_Transactional_Law]] · [[14_LlbExtensionV1_112B]] · [[15_Six_Seals_Single_Materializer]] · [[18_Atomic_Additive_Work_Ledger]] · [[28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1]]

## End-to-End Sequence (Proposal → Freeze → SIGKILL → Recovery)

```mermaid
sequenceDiagram
    participant L0 as "Level-0 Writer Branch"
    participant CAS as "Immutable Disk CAS + Work Journal"
    participant TX as "LlbOmegaTx (6 Seals)"
    participant REC as "Fresh execv Recovery Process"

    L0->>CAS: "1. Persist payload, contract, lineage, EvalRecord, spec/ev/work blobs"
    L0->>CAS: "2. Append work attempt (committed=0) to durable work journal"
    L0->>TX: "3. tx_begin + stage_witness(232 B) + record_step + write_file"
    L0->>TX: "4. llb_c7_tx_freeze_with_closure() -> validate + stage closure + TX_FROZEN"
    L0->>TX: "5. tx_prepare + tx_publish (SIGKILL injected inside fault hook)"
    Note over TX,REC: "In-hook marker records hook=<id>:reached:sig=9"
    REC->>CAS: "6. Cold open CAS + llb_c7_install_recovery(prev_work_cid)"
    REC->>CAS: "7. Reconcile work journal (aborted if pre-decision, committed if post-decision)"
    REC->>TX: "8. Commit follow-up epoch carrying all prior + recovered work"
```

## Step-by-Step Walkthrough (Suite 5A & 5D in `test_c7_stage_a.c`)

1. **Stage immutable CAS closure:** `stage_valid_extension()` writes the payload, `184 B` contract, `272 B` lineage, `112 B` `LlbExtensionV1`, `136 B` `LlbC7EvalRecordV1`, `240 B` `LlbExtensionAttestationV1`, and all four referenced blobs (`spec_cid`, `evidence_cid`, `work_cid`, `work_receipt_cid`) into disk CAS. If any existing disk file was tampered with, `llb_c7_cas_put_with_cid()` fails closed (`-8 ERR_CID_MISMATCH`).
2. **Record uncommitted work first:** Before `publish()`, the writer appends its epoch-3 work attempt (`150 cpu_ns, 15 gpu_tokens, 2 tool_calls, 96 bytes, 1,500 flops`) to `work_jnl/` with `committed = 0`. It is *never* pre-marked committed.
3. **Open branch & stage work:** `llb_omega_tx_begin()` allocates a branch slot (keeping `problem_cid` strictly for `LlbProofDag` goals). The branch stages its checked 232-byte witness, seals `/dev/shm` GDN, records token steps, and writes `step2.txt` (`"ep3"`) to `WorldSTM`.
4. **Inseparable validate + freeze:** `llb_c7_tx_freeze_with_closure()` binds `tx_id`, `branch_id`, `prev_commit_cid`, `plan_trace_cid`, and `coord->numeric_contract_cid`, persists `LlbC7CommittedRegistry`, checks every `tx->world.writes[]` path and real content digest CID, resolves every transitive CAS object, stages `c7/plan_closure.bin`, immediately calls `llb_omega_tx_freeze()`, and verifies the `TX_FROZEN` snapshot. Any subsequent `llb_omega_tx_write_file()` fails immediately.
5. **Real `SIGKILL` inside the fault hook:** On each of 12 pinned fault points across `tmpfs` and Btrfs (`24` cases total), `c7_test_raise_with_marker()` writes `hook=<id>:reached:sig=9` directly inside the fault hook right before delivering `SIGKILL`.
6. **Fresh OS process recovery & carry-forward:** The parent spawns `fork()+execv("--recover-child")` with zero shared memory. The child opens cold CAS, calls `llb_c7_install_recovery()` passing the prior committed work ledger CID (`&exp.pre_st.work_ledger_cid`), confirms repeated recovery is bit-identical (`memcmp == 0`), reconciles `work_jnl/`:
   - **Pre-decision (`fi = 0..4`):** State matches epoch 2 bit-for-bit (`memcmp == 0`); work is `1 committed + 1 aborted` (`250 cpu_ns`).
   - **Post-decision (`fi = 5..11`):** Full epoch-3 state matches (`authority`, `extensions`, `work`, `evidence`, `step2.txt == "ep3"`, `EE`, `registry`, `KV`, `GDN`); work is `2 committed + 0 aborted` (`250 cpu_ns`).
   - **Carry-forward commit:** The recovered child commits epoch `N+1` adding a 3rd event (`75 cpu_ns, 7 gpu_tokens`), then cold-reopens again to prove all 3 events (`325 cpu_ns, 32 gpu_tokens`) survive durably.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (von Neumann fixed controller, Levin additive work) |
| **Ideas** | Binding closure before freeze and classifying crash work strictly by commit survival makes recovery deterministic |
| **Mechanisms** | `llb_c7_tx_freeze_with_closure()`, `llb_c7_install_recovery()`, `llb_c7_work_journal_reconcile()`, `24/24` fresh-`execv` SIGKILL tests |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/test_c7_stage_a.c` (`e3ab5788`), `prototypes/stage_a_c11_receipt.json` (`d22daac0`) |
