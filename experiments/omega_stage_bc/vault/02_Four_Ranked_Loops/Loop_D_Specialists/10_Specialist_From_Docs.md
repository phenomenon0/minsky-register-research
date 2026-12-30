---
id: c7-l3-spec-docs
title: "Specialists From Docs (T1-T2)"
level: 3
parent: "[[09_Loop_D_Specialists_Hub]]"
children: []
related:
  - "[[13_Compile_vs_Interpret_Law]]"
  - "[[17_Effect_Matrix_KV_Provenance]]"
  - "[[04_Twenty_Killed_Myths]]"
  - "[[27_Tutorial_2_Specialist_Decision_Tree]]"
sources:
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
things:
  - "specs/01_frontier_reconciled.md"
  - "specs/c7_claims.json"
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "dossiers/01_frontier_2025_2026_rsi_and_specialists.md"
epistemic_tag: RECORDED-RECEIPT
tags:
  - c7/level-3
  - c7/loop-d
  - c7/specialists
---

# Specialists From Docs (T1–T2)

Converting static documents or repositories into weights saves compute only when the corpus is reused heavily without changing, and naive multi-document LoRA stacking fails because early layers collide in weight space.

**Zoom Out:** [[09_Loop_D_Specialists_Hub]] · **Related:** [[13_Compile_vs_Interpret_Law]] · [[17_Effect_Matrix_KV_Provenance]] · [[27_Tutorial_2_Specialist_Decision_Tree]]

```mermaid
flowchart LR
    DOC["Static Document or Repo"] -->|"Exact Facts / Low Reuse"| KV["Folded Merkle-KV + Retrieval (R1)"]
    DOC -->|"High Reuse + Distractor-Mixed"| CART["Cartridges++ Prefix Cache (K-Line Gated)"]
    DOC -->|"Multi-Doc Hypernet Stack"| BLOCK["BANNED: Early-Layer Interference Wall"]
```

## Problem & Physical Boundary

Single-pass hypernetworks (`Doc-to-LoRA`, `SHINE`) promise instant document compilation, but independent 2026 audits (`2611.30825`, `2611.33048`) show that stacking multiple document LoRAs causes severe early-layer interference and loses verbatim exact-source recall. Likewise, primary Tables 3–4 of `OCD` (`2612.26372`) report negative document-free F1 deltas on unseen SQuAD (`0.252 → 0.200` on Gemma-2-2B; `0.204 → 0.181` on Mistral-7B), `-3.5 pp` on GSM8K at `r=256` (`-11.8 pp` at `r=128`, `-7.6 pp` on Qwen), and `-3.6%` slower `4K B=1` decode. Those accuracy measurements are separate from `OCD`'s random-weight throughput projections (`+26.6–46.9%` at `B=64`, projected `75.5–90.0%` GPU-time savings under assumed cache misses) and must never be combined into one headline.

## Mechanism in Minsky Ceiling 7.0+

1. **Default to Exact Retrieval (`R1`):** Any workload requiring verbatim identifiers, line numbers, or exact source quotes stays on folded Merkle-KV (`OECP-2`) with `LOAD` Spill Arena retrieval.
2. **Qualify Prefix Caches Separately:** High-reuse static corpora may compile to `LLB_EXT_KV_PREFIX` (`TRUNK` effect, epoch-boundary only) using distractor-mixed `Cartridges++` distillation (`2609.35621`), gated by Frozen K-Line routing so off-context prompts never activate it.
3. **Defer `OCD` & Ban Multi-Doc Stacking:** Selective `OCD` remains deferred post-V1 until Stage B1/B2 proves positive accuracy-matched economics under [[13_Compile_vs_Interpret_Law]].

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | [[24_Lineage_Frontier_Specialists_TTT]] (`2602.15902`, `2602.06358`, `2611.30825`, `2611.33048`, `2609.35621`, `2612.26372`) |
| **Ideas** | Multi-doc hypernet LoRAs interfere; exact-source tasks need retrieval (`R1`); accuracy and random-weight throughput must stay separate |
| **Mechanisms** | Folded Merkle-KV default; distractor-mixed `LLB_EXT_KV_PREFIX` (`TRUNK`); `R0..R8` admission gate |
| **Things** | `specs/01_frontier_reconciled.md`, `specs/c7_claims.json` (`ocd_2612_26372_reconciled`), `specs/MINSKY_C7_MASTER_BLUEPRINT.md` |
