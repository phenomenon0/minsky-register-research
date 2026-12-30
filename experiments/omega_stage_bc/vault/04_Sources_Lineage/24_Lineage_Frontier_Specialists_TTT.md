---
id: c7-l4-frontier-spec
title: "Lineage: 2025-2026 Frontier Specialists & Test-Time Training"
level: 4
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[09_Loop_D_Specialists_Hub]]"
  - "[[10_Specialist_From_Docs]]"
  - "[[11_Specialist_In_Time_JIT]]"
  - "[[12_Specialist_From_Verified_Traces]]"
  - "[[13_Compile_vs_Interpret_Law]]"
sources: []
things:
  - "dossiers/01_frontier_2025_2026_rsi_and_specialists.md"
  - "specs/01_frontier_reconciled.md"
  - "specs/c7_claims.json"
epistemic_tag: RECORDED-RECEIPT
tags:
  - c7/level-4
  - c7/lineage
  - c7/frontier
---

# Lineage: 2025–2026 Frontier Specialists & Test-Time Training

Recent 2025–2026 papers prove that context-to-weight compilation is narrow and conditional: hypernets collide across documents, disposable single-problem TTT works when weights are discarded, and continual adapters require sparse orthogonal subspaces plus behavioral audits.

**Zoom Out:** [[00_MOC_Minsky_Ceiling_7_Roof]] · **Related:** [[09_Loop_D_Specialists_Hub]] · [[10_Specialist_From_Docs]] · [[11_Specialist_In_Time_JIT]] · [[12_Specialist_From_Verified_Traces]]

```mermaid
flowchart LR
    D2L["D2L / SHINE + Interference Audits"] --> DOC["10 From Docs (KV First, OCD Deferred)"]
    TTT["TTT-Discover + In-Place TTT"] --> JIT["11 In-Time / JIT (Disposable T2)"]
    COL["COLORS + Sleep + LoRA-to-Language"] --> TRC["12 Verified Traces (T3 Anchored)"]
```

## Key 2025–2026 Primary Literature Findings

1. **Document Compilation & Its Failure Modes:**
   - `Doc-to-LoRA` (`2602.15902`) and `SHINE` (`2602.06358`) show single-pass hypernetwork LoRA generation, while `D2L Analysis` (`2611.30825`) and `Latent Merger` (`2611.33048`) expose early-layer interference when stacking multiple document adapters.
   - `Cartridges` / `CAS` / `Cartridges++` (`2506.06266`, `2606.04557`, `2609.35621`) demonstrate prefix-cache distillation, showing distractor-mixed training is essential to prevent off-context triggers.
   - `OCD` (`2612.26372v1`) separates fitted-adapter accuracy (negative doc-free SQuAD and GSM8K deltas; `-3.6%` `4K B=1` decode) from random-weight throughput benchmarks (`+26.6–46.9%` at `B=64`), keeping it deferred post-V1.
2. **Test-Time Training & Rerouting:**
   - `TTT-Discover` (`2601.16175`), `LaCT` (`2505.23884`), `TTT-E2E` (`2512.23675`), and `In-Place TTT` (`2604.06169`) establish disposable test-time optimization where the verified solution—not the temporary weight delta—is retained.
   - `Rewiring Experts` (`2510.14853`) and `Self-Correction Blind Spot` (`2507.02778`) motivate microsecond router biases (`b_f`) paired with external verification.
3. **Continual Consolidation & Auditing:**
   - `COLORS` (`2612.17876`), `Sparse Memory` (`2510.15103`), and `Language Models Need Sleep` (`2606.03979`) motivate sparse orthogonal `T3` consolidation.
   - `From LoRA to Language` (`2611.09454`) provides an auxiliary behavioral-diff inspection check for compiled adapters before promotion.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | `2602.15902`, `2602.06358`, `2611.30825`, `2611.33048`, `2609.35621`, `2612.26372`, `2601.16175`, `2612.17876`, `2606.03979`, `2611.09454` |
| **Ideas** | Keep exact retrieval default, discard disposable TTT weights, and gate persistent adapters with `R0..R8` and behavioral audits |
| **Mechanisms** | Loop D `T0–T3` split (`10`, `11`, `12`) governed by `13_Compile_vs_Interpret_Law` |
| **Things** | `dossiers/01_frontier_2025_2026_rsi_and_specialists.md`, `specs/01_frontier_reconciled.md`, `specs/c7_claims.json` (`b06c4ac6`) |
