---
id: c7-l2-loop-b-discovery
title: "Loop B: Parent-Memory Discovery and Checked Method Reuse"
level: 2
parent: "[[05_Loops_Overview]]"
children: []
related:
  - "[[14_LlbExtensionV1_112B]]"
  - "[[18_Atomic_Additive_Work_Ledger]]"
  - "[[19_Lossless_Belnap_Compaction]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/llb_c7_extension.h"
  - "prototypes/test_c7_stage_a.c"
  - "prototypes/sim_c7_oracles.py"
  - "prototypes/stage_a_sim_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-2
  - c7/loop-b
  - c7/discovery
---

# Loop B: Parent-Memory Discovery and Checked Method Reuse

Storing one step of parent derivation lineage prevents local self-play from stalling, while checking every reused method against external oracles and strong fresh controls prevents fake library gains.

**Zoom Navigation:** `Parent: [[05_Loops_Overview]]` · `Children: none` · `Related: [[14_LlbExtensionV1_112B]], [[18_Atomic_Additive_Work_Ledger]], [[19_Lossless_Belnap_Compaction]]`.

```mermaid
flowchart LR
    PAR["Parent Node CID (LlbProofDag)"] -->|"push outward (Theta(L) error tolerance)"| CAND["Candidate Method Bytecode (CAS <= 2 GiB)"]
    CAND --> CHK["External Checker (C11 / Lean 4 / ASan)"]
    CHK -->|"LLB_CHK_OK"| MEM["Pinned LLB_EXT_METHOD + 232 B OECP-2 Witness"]
    CHK -->|"Mismatch / Fail"| FRESH["Immediate Fallback to Fresh Search (0 Refunds)"]
```

## Mechanism and Mathematical Grounding

Yilin Jiang (`2611.40652`) proved that memoryless local self-play curricula (`STP`, `R-Zero`, `AZR`) stall once training error exceeds `O(Phi^2)`, whereas recording just one step of parent memory and pushing proposals outward raises error tolerance by a factor of `Theta(L)`. Meanwhile, `LEGO-Prover` (`2504.03048`) showed that unverified lemma libraries can vanish against compute-matched baselines.

Loop B therefore packages discovered methods as `LLB_EXT_METHOD` (`OBSERVE` or `RECURRENT`, `<= 2 GiB`) decoded strictly from verified CAS bytes with zero compiled-in bypasses, carrying grounded parent CIDs, `(goal, world, premises, checker)`, a `232 B` `OECP-2` witness, and un-refunded work receipts.

## Honest Stage A Disclosure: `A11` Permanently Withdrawn

In Stage A, Astra's zero-library fresh bidirectional solver beat our synthetic `80 B` `C7MB` bytecode fixture (`27,783` vs `449,535` units, `16.18×`), and a fresh directed rewrite beat the Python `M2B` baseline (`1,136` vs `2,649`). Under frozen Prereg `R:45,65`, discovery-advantage gate **`A11` is permanently `WITHDRAWN_STRONG_FRESH_CONTROL`**. The `80 B` `C7MB` VM is retained strictly as verified execution plumbing, and empirical discovery advantage is deferred to Stages B and C.

## Sources → Ideas → Mechanisms → Things

| Stage | Grounding |
|---|---|
| **Sources** | `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (Jiang `2611.40652`, `LEGO-Prover` `2504.03048`, `Goedel-Prover-V2` `2508.03613`), `[[22_Lineage_Early_Computation]]` (Schmidhuber OOPS 2004). |
| **Ideas** | Track parent lineage to break the `O(Phi^2)` stall and enforce strong fresh-search controls on every reused method. |
| **Mechanisms** | `LLB_EXT_METHOD`, `80 B` `C7MB` CAS-decoded plumbing, `232 B` `OECP-2` witness, zero-refund fallback. |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/test_c7_stage_a.c` (`e3ab5788`), `prototypes/sim_c7_oracles.py` (`9e86557a`), `prototypes/stage_a_sim_receipt.json` (`eb53992d`). |
