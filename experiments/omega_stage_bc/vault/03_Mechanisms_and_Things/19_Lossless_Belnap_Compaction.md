---
id: c7-l3-belnap-compaction
title: "Lossless Belnap Evidence Compaction"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
related:
  - "[[02_Verification_Bottleneck]]"
  - "[[07_Loop_B_Parent_Memory_Discovery]]"
  - "[[12_Specialist_From_Verified_Traces]]"
  - "[[21_Lean_437_Diff_Corpus]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/llb_c7_extension.h"
  - "prototypes/C7TransactionModel.lean"
  - "prototypes/test_c7_stage_a.c"
  - "prototypes/stage_a_c11_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-3
  - c7/mechanism
  - c7/evidence
---

# Lossless Belnap Evidence Compaction

Active runtime memory caps the evidence window at 64 claims, so older observations must compact to disk; naive eviction loses archived contradictions, lets replayed atoms double-count support, or lets invalidated premises survive compaction.

> **Zoom Out:** [[03_Governing_Transactional_Law]] · **Related:** [[02_Verification_Bottleneck]] · [[07_Loop_B_Parent_Memory_Discovery]] · [[12_Specialist_From_Verified_Traces]] · [[21_Lean_437_Diff_Corpus]]

## Active Window, Durable Archive, and DDB Invalidation

```mermaid
flowchart LR
    ACT["Active Window (<= 64 Claims, <= 256 Atoms)"] -->|"Compact Epoch"| UNI["Union Active + Archived Atoms for Retained Claims"]
    ARCH["Durable global_archive (archived_atoms[] + 56 B Claims)"] --> UNI
    UNI --> NEXT["Next Active Store (CONFLICTED Preserved)"]
    NOG["DDB Nogood Mask"] -->|"Clears Invalidated Premises"| NEXT
    NOG -->|"Rebuilds Live Counts, Keeps Historical Counts"| CKPT["208 B Checkpoint (CAS)"]
```

## Unified C11 and Lean Compaction Semantics

Evidence follows a four-valued Belnap join-semilattice (`UNKNOWN`, `SUPPORTED`, `REFUTED`, `CONFLICTED`) where execution errors never masquerade as mathematical refutations. Pass 4 unifies C11 (`llb_c7_ev_compact_epoch`) and Lean (`compactEvidenceByReq`) on every boundary condition (Gate A6):

1. **Archived-atom reconstruction (`T20`):** When a claim is retained across compaction, `next_active` ingests matching atoms from *both* `es->active.atoms[]` and durable `es->archived_atoms[]`. Evicting verified support (`witness=13`) on claim 1, recording a mathematical refutation (`witness=14`) on claim 1, and retaining claim 1 produces active truth **`CONFLICTED` with 2 active atoms** in both C11 and Lean.
2. **Pre-deduplication request cap (`T21` & `T16a/b`):** Raw `n_keep_live > 64` is rejected upfront *before* deduplication with `LLB_C7_ERR_CAPACITY`, leaving `es` untouched. Passing 65 duplicate requests for claim 1 (`T21`), 65 requests over 65 archived claims (`T16a`), or 65 requests over 1 claim (`T16b`) all refuse atomically in both languages.
3. **Eviction-safe dedup & DDB invalidation:** Replaying an evicted identical atom checks `archived_atoms[]`, keeping `support_events == 1` (`P0.4a`). Recording a DDB nogood clears live `has_support` and `checkpoint.n_supported` to `0` while preserving cumulative `historical_*_events` (`P0.4b`).
4. **Full three-object CAS persistence & zero-mutation overflow:** `llb_c7_ev_checkpoint_persist_cas()` writes `active_store`, `global_archive` (now serializing `first_epoch` in the 56-byte claim wire record so cold restore never resets `1 → 0`), and the 208-byte checkpoint; removing any object fails closed (`-16`). Checked `UINT32_MAX` overflow pre-checks run *before* any `realloc`, yielding exact `memcmp == 0` on `LLB_C7_ERR_OVERFLOW`.

A 1,000-epoch, 100,000-transition stress run tracks 2,047 global claims (`513` supported, `512` refuted, `510` conflicted) with `0` Belnap mismatches.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (Doyle JTMS 1979, de Kleer ATMS 1986), [[25_Lineage_Frontier_RSI_AntiCollapse]] (Echo Gap `2608.00017`) |
| **Ideas** | Bounded-memory compaction must preserve exact Belnap truth, nogood antichains, and replay idempotence |
| **Mechanisms** | `LlbC7EvidenceEpochStore`, `archived_atoms[]` union on retain, pre-dedup cap `> 64`, `56 B` claim wire with `first_epoch`, pre-realloc overflow check |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/C7TransactionModel.lean` (`ce2ad3f2`), `prototypes/test_c7_stage_a.c` (`e3ab5788`), `prototypes/stage_a_c11_receipt.json` (`d22daac0`) |
