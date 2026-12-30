---
id: c7-l3-effect-matrix
title: "7x6 Causal Effect Matrix and KV Provenance"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
related:
  - "[[14_LlbExtensionV1_112B]]"
  - "[[10_Specialist_From_Docs]]"
  - "[[11_Specialist_In_Time_JIT]]"
  - "[[21_Lean_437_Diff_Corpus]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
things:
  - "specs/c7_claims.json"
  - "specs/llb_c7_extension.h"
  - "prototypes/C7TransactionModel.lean"
  - "prototypes/stage_a_c11_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-3
  - c7/mechanism
  - c7/kv-provenance
---

# `7×6` Causal Effect Matrix and KV Provenance

Any weight or routing change upstream of a KV-writing layer can alter downstream residuals and invalidate cached keys and values, whereas read-only observers and terminal scorers must never leak into causal execution hashes.

> **Zoom Out:** [[03_Governing_Transactional_Law]] · **Related:** [[14_LlbExtensionV1_112B]] · [[10_Specialist_From_Docs]] · [[11_Specialist_In_Time_JIT]] · [[21_Lean_437_Diff_Corpus]]

## Authoritative `7×6` Effect Table

```text
Extension Kind      | Allowed Effects         | In exec_model_cid? | Causal Schedule?
--------------------+-------------------------+--------------------+-----------------
1 LLB_EXT_POLICY    | TERMINAL(2)* CAUSAL(3)  | No / Yes           | No / Yes
2 LLB_EXT_BORROWER  | OBSERVE(1) TERMINAL(2)  | No / No            | NEVER (0 B KV)
3 LLB_EXT_KV_PREFIX | TRUNK(5)                | Yes                | Epoch Boundary
4 LLB_EXT_LORA      | TRUNK(5)                | Yes                | Epoch Boundary
5 LLB_EXT_KERNEL    | EXECUTION(6) (<=64 MiB) | Yes                | PLAN Slot
6 LLB_EXT_CHECKER   | OBSERVE(1) (ADVISORY*)  | No                 | NEVER
7 LLB_EXT_METHOD    | OBSERVE(1) RECURRENT(4) | No / Yes           | No / Yes
(* TERMINAL policy requires LLB_EXT_FLAG_TERMINAL_ONLY; CHECKER requires ADVISORY_ONLY)
```

## Two Distinct Identity Hashes

Separating what affects token states from what is merely deployed solves a classic provenance tension. If adding a read-only telemetry observer changed the KV cache identity, every diagnostic hook would trigger a full KV invalidation. Conversely, if a causal policy or trunk LoRA failed to change the identity, branches would silently mix incompatible KV prefixes.

`llb_c7_extension.h` computes two distinct CIDs over every plan:

- **`exec_model_cid` (`omega.exec_model.v2`):** Filters out all state-neutral extensions and boundaries (`effect` in `{OBSERVE, TERMINAL}`) before hashing `base_model_cid`, `tokenizer_cid`, `numeric_contract_cid`, and the remaining causal/recurrent/trunk/execution items. Attaching a `BORROWER` or `OBSERVE` method leaves `exec_model_cid` bit-identical (`T02`).
- **`deployed_plan_cid` (`omega.deployed_plan.v1`):** Hashes `exec_model_cid` together with *every* deployed extension and attestation CID, so audits and rollbacks still distinguish which observers were active.

Both `llb_c7_plan_validate()` and `llb_c7_materialize_plan_core()` reject any `OBSERVE` or `TERMINAL` extension placed inside a causal schedule boundary (`LLB_C7_ERR_EFFECT_FORBIDDEN`, `T18`), require every boundary reference to belong to `plan.ext_cids[]`, and cap active `TRUNK` extensions at `<= 1` in V1. An exhaustive sweep over all 7 kinds, 6 effects, 32 flag combinations, and 6 payload-size boundaries yields **`8,064/8,064`** exact agreements across C11, Lean 4.37.1, and `specs/c7_claims.json` (`1,088` accepted combinations, `0` disagreements; Gate A7 PASS). Note the narrowed mathematical scope in `specs/02_math_foundations_revised.md`: changed selected expert mixture weights *can* alter downstream hidden states and KV caches (requiring KV-lineage protection), though degenerate identical expert outputs need not change activations.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (de Kleer ATMS 1986), [[24_Lineage_Frontier_Specialists_TTT]] (Gemma 4 folded KV provenance) |
| **Ideas** | Separate state-neutral observers from causal/trunk mutations so KV provenance stays exact without unnecessary flushes |
| **Mechanisms** | `7×6` validator (`8,064/8,064` parity), observer-filtered `exec_model_cid`, unfiltered `deployed_plan_cid`, causal boundary guard |
| **Things** | `specs/c7_claims.json` (`b06c4ac6`), `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/C7TransactionModel.lean` (`ce2ad3f2`), `specs/02_math_foundations_revised.md` (`065c494d`) |
