---
id: c7-l3-loo-gc
title: "Eight-Active Counterfactual LOO Garbage Collector"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
related:
  - "[[09_Loop_D_Specialists_Hub]]"
  - "[[11_Specialist_In_Time_JIT]]"
  - "[[12_Specialist_From_Verified_Traces]]"
  - "[[13_Compile_vs_Interpret_Law]]"
sources:
  - "[[23_Lineage_Early_Neural_Nets]]"
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
things:
  - "specs/llb_c7_extension.h"
  - "prototypes/sim_c7_oracles.py"
  - "prototypes/stage_a_sim_receipt.json"
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
epistemic_tag: MODELED-ANALYTICAL-OR-STYLIZED
tags:
  - c7/level-3
  - c7/mechanism
  - c7/gc
---

# Eight-Active Counterfactual LOO Garbage Collector

Unbounded specialist libraries degrade retrieval accuracy and overflow low-rank subspace capacity; the library manager caps active extensions at eight and reversibly quarantines any unpinned extension whose counterfactual utility upper bound drops to or below zero.

> **Zoom Out:** [[03_Governing_Transactional_Law]] · **Related:** [[09_Loop_D_Specialists_Hub]] · [[11_Specialist_In_Time_JIT]] · [[12_Specialist_From_Verified_Traces]] · [[13_Compile_vs_Interpret_Law]]

## Extension Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> Active: "Admit (active <= 8, LCB > 0, no duplicate)"
    Active --> Active: "Welford LOO UCB(Delta_j) > 0 or Pinned"
    Active --> Quarantined: "Unpinned & n_obs >= min_obs & UCB(Delta_j) <= 0"
    Quarantined --> Active: "Requalify (verified LCB > 0 & slot open)"
    Quarantined --> Historical: "Retire to Bounded FIFO HISTORICAL[256]"
    Historical --> Active: "Readmit (removes stale historical copy)"
```

## Mechanism, Pins, and Scope

Linear superposition of LoRA adapters saturates at $O(d/r)$ capacity, and the Minsky-Omega GPU substrate caps combined active LoRA rank at $R_{\text{tot}} \le 128$ (`<= 2` orthogonal full-trunk LoRAs alongside at most 8 active policies/extensions). `LlbC7ActiveLibrary` in `specs/llb_c7_extension.h` enforces three concrete safeguards:

1. **Atomic Welford statistics & Student-t bounds:** `llb_c7_lib_observe_loo()` updates running mean and $M_2$ over leave-one-out deltas $\Delta_j$ with finite bounds (`fabs(delta_j) <= 1e9`) and a `UINT32_MAX` saturation guard (`LLB_C7_ERR_OVERFLOW` with zero state mutation). `llb_c7_lib_compute_bounds()` uses a 30-entry one-sided Student-$t_{0.95,\text{df}}$ table for `df = 1..30` before switching to `1.6448536`.
2. **Committed-state pin derivation:** `llb_c7_lib_derive_pins()` marks `protected_incumbent_cid` (`LLB_C7_PIN_INCUMBENT`) and extensions referenced in active causal boundaries (`LLB_C7_PIN_ACTIVE_DEP`) so neither an incumbent nor an in-use causal dependency can be evicted. Pass 4 also cleans any stale `HISTORICAL` entry on readmission so one CID never inhabits `ACTIVE` and `HISTORICAL` simultaneously.
3. **Quarantine before archival:** `llb_c7_lib_gc_pass()` moves unpinned underperformers (`UCB <= 0`) to `QUARANTINED[64]` first—preserving reversible `llb_c7_lib_requalify()`—before retirement into the bounded `HISTORICAL[256]` ring (verified across 300 wraparound retirements in Suite 4).

**Scope caveat:** The C11 lifecycle mechanics are reproduced live (`1,438/1,438`), and the Python M3 sensitivity oracle confirms the `active <= 8` invariant across `96/96` matched frozen tapes (`6,534` evaluations), but caller-supplied LOO deltas and live-tx/audit-ancestry/checkpoint pin wiring remain stylized until Stage B/C silicon runs.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[23_Lineage_Early_Neural_Nets]] (Grossberg ART 1987, Kanerva SDM 1988, Smolensky TPR 1990), [[24_Lineage_Frontier_Specialists_TTT]] (`COLORS` `2612.17876`, `Dynamic Agent Skills` `2607.10113`) |
| **Ideas** | Bounded active sets with reversible quarantine prevent interference and retrieval bloat without erasing history |
| **Mechanisms** | `LlbC7ActiveLibrary`, atomic Welford + Student-$t_{0.95}$ LOO bounds, `llb_c7_lib_derive_pins()`, `QUARANTINED[64]` + `HISTORICAL[256]` FIFO ring |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/sim_c7_oracles.py` (`9e86557a`), `prototypes/stage_a_sim_receipt.json` (`eb53992d`), `specs/MINSKY_C7_MASTER_BLUEPRINT.md` (`0c652398`) |
