---
id: c7-l3-spec-traces
title: "Specialists From Verified Traces (T3)"
level: 3
parent: "[[09_Loop_D_Specialists_Hub]]"
children: []
related:
  - "[[19_Lossless_Belnap_Compaction]]"
  - "[[20_Eight_Active_LOO_GC]]"
  - "[[13_Compile_vs_Interpret_Law]]"
sources:
  - "[[23_Lineage_Early_Neural_Nets]]"
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "specs/01_frontier_reconciled.md"
  - "prereg/2026-12-26-c7-rsi-roadmap.md"
epistemic_tag: UNRESOLVED-STAGE-BC
tags:
  - c7/level-3
  - c7/loop-d
  - c7/traces
  - c7/stage-bc
---

# Specialists From Verified Traces (T3)

Offline trace consolidation turns repeated verified solutions into durable adapters only when successes are paired with sibling refutations and real anchors, and only after passing general-capability and behavioral-diff gates.

**Zoom Out:** [[09_Loop_D_Specialists_Hub]] · **Related:** [[19_Lossless_Belnap_Compaction]] · [[20_Eight_Active_LOO_GC]] · [[13_Compile_vs_Interpret_Law]]

```mermaid
flowchart LR
    SUP["VERIFIED_SUPPORT Traces"] --> Q["Sleep Replay Queue (Excludes Eval-Only)"]
    REF["Sibling MATH_REFUTATION"] --> Q
    ANC["Immutable Real Anchors"] --> Q
    Q --> COLAB["Colab 80G HBM (RLVR-Anchored, $0 Spend)"]
    COLAB --> GATE["2,304-Pos v2core.py + LoRA-to-Language Audit"]
    GATE -->|"Pass"| TX["LlbOmegaTx Epoch Commit (<= 5 GB/day NVMe)"]
```

## Why Naive Trace Distillation Fails

Self-distilling raw model traces (`OPSD`/`SDPO`) without an external ground-truth anchor amplifies reward hacks and degrades off-distribution reasoning (`2610.18613`). Training on synthetic successes alone also erodes general fluency and leaks eval sets if contamination hygiene is loose.

## The `T3` Consolidation Pipeline (Stage C — `UNRESOLVED-STAGE-BC`)

1. **Prioritize Code Before Weights:** Repeated verified traces graduate first into deterministic `Loop A` kernels and `Loop B` executable methods; weight consolidation (`LLB_EXT_LORA`, `TRUNK` effect) runs only when [[13_Compile_vs_Interpret_Law]] clears `R0..R8`.
2. **Belnap-Anchored Replay Mix:** The sleep queue combines `VERIFIED_SUPPORT` traces, sibling `MATH_REFUTATION` counterexamples from [[19_Lossless_Belnap_Compaction]], and immutable real anchors—strictly excluding TDB/eval-only items.
3. **Colab 80G HBM + Hard Graduation Gates:** Training runs on free Google Colab Ultra (`colab --auth adc`, `$0.00` billed spend; `52,214 MiB` peak for 26B BF16 `r=32`, `27,798 MiB` for 12B BF16, `21,172 MiB` for Qwen9 BF16), returning compact artifacts (`<= 5 GB/day` local NVMe). Every graduated adapter must pass the `2,304`-position `v2core.py` retention gate (`np.random.default_rng(20261016)`), off-context canaries, and auxiliary `From LoRA to Language` (`2611.09454`) behavioral-diff inspection before committing.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | [[23_Lineage_Early_Neural_Nets]] (McClelland CLS 1995); [[24_Lineage_Frontier_Specialists_TTT]] (`2606.03979`, `2612.17876`, `2510.15103`, `2611.09454`, `2604.03128`); [[25_Lineage_Frontier_RSI_AntiCollapse]] (`2610.18613`) |
| **Ideas** | Interleaved wake-sleep consolidation needs external RLVR anchors, negative refutations, and behavioral-diff auditing |
| **Mechanisms** | Belnap-anchored `T3` queue, Colab 80G HBM training, `v2core.py` + off-context canary gate, `8`-active LOO GC |
| **Things** | `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`, `specs/01_frontier_reconciled.md`, `prereg/2026-12-26-c7-rsi-roadmap.md#3` |
