---
id: c7-l3-three-level-tcb
title: "Three-Level Trusted Computing Base"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
related:
  - "[[02_Verification_Bottleneck]]"
  - "[[15_Six_Seals_Single_Materializer]]"
  - "[[21_Lean_437_Diff_Corpus]]"
  - "[[08_Loop_C_Typed_Search_HGM]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/llb_c7_extension.h"
  - "prototypes/C7TransactionModel.lean"
  - "prototypes/test_c7_stage_a.c"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-3
  - c7/mechanism
  - c7/tcb
---

# Three-Level Trusted Computing Base

If a proposed improvement can edit its own checker, evaluation split, or commit rules, it can declare victory without solving the problem; separating mutable proposals from frozen verification and commit authority breaks that circularity structurally.

> **Zoom Out:** [[03_Governing_Transactional_Law]] · **Related:** [[02_Verification_Bottleneck]] · [[15_Six_Seals_Single_Materializer]] · [[21_Lean_437_Diff_Corpus]] · [[08_Loop_C_Typed_Search_HGM]]

## Authority Stratification

```mermaid
flowchart TD
    L2["Level 2 (Frozen): LlbOmegaTx Single Atomic Commit Law"]
    L1["Level 1 (Frozen): External Checkers + Grounded A_0 Registry + Holdout Specs"]
    L0["Level 0 (Mutable): Candidate Proposals P (Kernels, Methods, Policies, Specialists)"]
    L0 -->|"submits 112 B LlbExtensionV1 + WorldSTM writes"| L1
    L1 -->|"emits 136 B LlbC7EvalRecordV1 + 240 B Attestation"| L2
    L0 -. "Writes(P) ∩ AuthorityClosure(L1, L2) = EMPTY" .-> L1
```

## How Circularity Is Blocked in Code

Tarski stratification and Löb's obstacle dictate that no level may certify its own soundness. The C11 substrate encodes this separation into `LlbC7AuthorityRoot` (sealed with domain `omega.authority.v2`) and enforces four concrete checks before any transaction freezes:

1. **Disjoint write paths and content CIDs:** `llb_c7_check_tx_world_writes()` and `llb_c7_check_tcb_isolation()` inspect every entry in `tx->world.writes[]` against protected prefixes (`authority/`, `tcb/`, `checkers/`, `eval_holdout/`, `v2core.py`), reject non-canonical paths (`..`, leading `/`, `//`), and reject any write path or content digest colliding with protected authority CIDs or `trusted_checker_cids[]`.
2. **Isolated self-certification check:** Even if a candidate extension's CID were inserted into `trusted_checker_cids[]`, `llb_c7_check_tcb_isolation()` checks `att.checker_cid == ext_cid` (and `spec_cid`, `evidence_cid`, `evaluation_cid`, `authority_root`, `ext.payload`) *before* trusted-checker lookup, returning `LLB_C7_ERR_SELF_ATTEST` distinctly from `LLB_C7_ERR_UNTRUSTED_CHECKER`.
3. **Transitive evaluator correspondence:** `llb_c7_materialize_plan_core()` resolves `att.evaluation_cid` from CAS as a canonical 136-byte `LlbC7EvalRecordV1`, confirms `verdict == PASS` and field-for-field agreement with `att`, and transitively resolves and domain-verifies `att.spec_cid`, `att.evidence_cid`, `att.work_cid`, and `lin.work_receipt_cid` in CAS.
4. **Grounded parent ancestry:** `LlbC7CommittedRegistry` is persisted into CAS (`plan.registry_cid`) and reconstructed cold anchored to `authority.genesis_root` (`A_0`). Every parent must be committed at a strictly earlier step, rejecting uncommitted parents, self-cycles, and two-node topological ordering cycles (`LLB_C7_ERR_ANCESTRY_INVALID`). Advisory checkers (`LLB_EXT_CHECKER`) must set `LLB_EXT_FLAG_ADVISORY_ONLY` and can never enter causal boundaries or alter Level-1/2 authority.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (Gödel 1931, Tarski 1933, Löb 1955), [[25_Lineage_Frontier_RSI_AntiCollapse]] (`2510.20270`, `2610.11464`) |
| **Ideas** | Stratifying proposers, external verifiers, and commit law prevents reward hacking and self-attestation |
| **Mechanisms** | `LlbC7AuthorityRoot`, `LlbC7EvalRecordV1` (`136 B`), `LlbC7CommittedRegistry`, `llb_c7_check_tcb_isolation()` |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/C7TransactionModel.lean` (`ce2ad3f2`), `prototypes/test_c7_stage_a.c` (`e3ab5788`) |
