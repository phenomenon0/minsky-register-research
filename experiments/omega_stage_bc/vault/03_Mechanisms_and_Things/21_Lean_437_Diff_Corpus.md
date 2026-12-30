---
id: c7-l3-lean-diff
title: "Lean 4.37.1 Formal Model and 22-Case Diff Corpus"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
related:
  - "[[16_Three_Level_TCB]]"
  - "[[17_Effect_Matrix_KV_Provenance]]"
  - "[[19_Lossless_Belnap_Compaction]]"
  - "[[28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "prototypes/C7TransactionModel.lean"
  - "prototypes/c7_diff_corpus.tsv"
  - "prototypes/stage_a_lean_diff.json"
  - "prototypes/stage_a_c11_diff.json"
  - "prototypes/stage_a_lean_receipt.json"
epistemic_tag: ABSTRACTLY-PROVED-LEAN
tags:
  - c7/level-3
  - c7/mechanism
  - c7/lean
---

# Lean 4.37.1 Formal Model and 22-Case Diff Corpus

An abstract formal proof can silently drift from production C11 unless both implementations execute the exact same external test corpus and match on every outcome field.

> **Zoom Out:** [[03_Governing_Transactional_Law]] · **Related:** [[16_Three_Level_TCB]] · [[17_Effect_Matrix_KV_Provenance]] · [[19_Lossless_Belnap_Compaction]] · [[28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1]]

## Shared-Corpus Differential Pipeline

```mermaid
flowchart LR
    TSV["prototypes/c7_diff_corpus.tsv (22 Scenarios, 20 Columns)"] --> C11["C11 Binary (test_c7_stage_a.c)"]
    TSV --> LEAN["Lean 4.37.1 Direct Runner (C7TransactionModel.lean)"]
    C11 --> J1["stage_a_c11_diff.json (22 Rows)"]
    LEAN --> J2["stage_a_lean_diff.json (22 Rows)"]
    J1 --> CMP["Field-by-Field Equality: 22/22 Rows, 264/264 Fields, 0 Diffs"]
    J2 --> CMP
```

## Formal Integrity and Executable Refinement

`prototypes/C7TransactionModel.lean` (`ce2ad3f2`) models content-addressed resolution, the `7×6` effect validator, observer CID invariance, single-materializer identity, additive work monoids, lossless Belnap compaction, and well-founded committed-parent ancestry grounded in genesis `A_0`.

- **Audited axiom integrity:** All **`44/44`** `#print axioms` declarations elaborate cleanly under Lean `4.37.1` (`1,566 ms`) with `0` `sorry`, `0` custom axioms, and `0` `Lean.ofReduceBool` or `Lean.trustCompiler` dependencies—strictly confined to `{propext, Classical.choice, Quot.sound}`. Classical information-theoretic theorems are cleanly separated from Lean-elaborated declarations in `specs/02_math_foundations_revised.md`.
- **Direct CLI runner & zero shortcuts:** Pass 4 removed hardcoded `T13` `"OK"` in Lean (deriving error codes dynamically from `validateProposal`) and added a top-level `main` so `lean --run C7TransactionModel.lean <tsv> <out_json>` executes directly without an external wrapper.
- **22/22 shared-corpus parity (`T01..T21`):** Pass 4 closed all C11↔Lean counterexamples: `T16a` uses valid witness IDs `ci % 64 < 64`, checks every setup RC, and asserts `es.archive_count == 65`; `T19` routes through real pinned seal validation (`llb_c7_validate_tx_plan_seal` -> `llb_tx_compute_seal` + `llb_tx_seal_matches`); `T13` stages exact `512 B` matching the TSV; and the two Astra Round 3 probes are now permanently in the shared corpus (`T20_evict_refute_retain_conflicted` → active `CONFLICTED` with 2 atoms; `T21_dup_65_req_same_claim_err_capacity` → upfront `ERR_CAPACITY`).

All **`22/22`** scenarios (**`264/264`** JSON fields, `242/242` outcome fields) match with **`0` mismatches** between Lean and all four C11 builds (`Clang-21`, `GCC-15`, `ASan+UBSan+LSan`, `Valgrind`). Note that Lean still abstracts the underlying disk/filesystem commit mechanics, so executable correspondence rests on this bounded 22-case differential corpus plus C11's `24/24` disk crash campaign.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (Rice 1953 witness checking), [[25_Lineage_Frontier_RSI_AntiCollapse]] (`Goedel-Prover-V2` `2508.03613`) |
| **Ideas** | Coupling zero-sorry Lean proofs with a shared runtime corpus catches subtle semantic divergences between spec and C11 |
| **Mechanisms** | `44/44` audited Lean `4.37.1` theorems, `22`-row `c7_diff_corpus.tsv`, direct `lean --run` + C11 TSV exporter |
| **Things** | `prototypes/C7TransactionModel.lean` (`ce2ad3f2`), `prototypes/c7_diff_corpus.tsv` (`a682fc15`), `prototypes/stage_a_lean_diff.json` (`4ac45367`), `prototypes/stage_a_c11_diff.json` (`c214f0e2`), `prototypes/stage_a_lean_receipt.json` (`cd3c0928`) |
