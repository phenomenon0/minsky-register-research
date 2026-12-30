---
id: c7-l4-early-nets
title: "Lineage: Early Neural Memory & Subspace Geometry (1943-2020)"
level: 4
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[11_Specialist_In_Time_JIT]]"
  - "[[12_Specialist_From_Verified_Traces]]"
  - "[[20_Eight_Active_LOO_GC]]"
  - "[[04_Twenty_Killed_Myths]]"
sources: []
things:
  - "dossiers/02_classics_early_computation_and_neural_gold.md"
  - "specs/02_math_foundations_revised.md"
epistemic_tag: RECORDED-RECEIPT
tags:
  - c7/level-4
  - c7/lineage
  - c7/neural-classics
---

# Lineage: Early Neural Memory & Subspace Geometry (1943–2020)

Classical neural memory theory explains why fast outer-product updates work for short-lived adaptation, why linear multi-LoRA stacking saturates quickly, and why routed specialist libraries scale exponentially better.

**Zoom Out:** [[00_MOC_Minsky_Ceiling_7_Roof]] · **Related:** [[11_Specialist_In_Time_JIT]] · [[12_Specialist_From_Verified_Traces]] · [[20_Eight_Active_LOO_GC]]

```mermaid
flowchart LR
    FW["Schmidhuber Fast Weights / Dynamic Links"] --> JIT["11 T0 b_f + T2 Disposable JIT"]
    SDM["Kanerva SDM / Cover / Hopfield"] --> RT["20 Frozen K-Line Routing + 8-Active Cap"]
    CLS["McClelland CLS / Smolensky TPR"] --> SLP["12 T3 Anchored Sleep Consolidation"]
```

## Three Classical Neural Results Used Directly in Ceiling 7.0+

1. **Fast Weights & Dynamic Links (`Hebb 1949`; `von der Malsburg 1981`; `Hinton & Plaut 1987`; `Schmidhuber 1991/1992`):** Outer-product fast weights unify linear attention, Gated DeltaNet (`GDN`), and test-time LoRA adaptation (`T0–T2` in [[11_Specialist_In_Time_JIT]]). Because fast weights decay or interfere rapidly, they must never overwrite slow trunk weights $W_0$ inline.
2. **Subspace Ceilings & Sparse Routing (`Cover 1965`; `Grossberg ART 1976/1987`; `Kanerva SDM 1988`; `Hopfield 1982`; `Ramsauer et al. 2020`):**
   - **Bilateral Orthogonality Ceiling:** Simultaneous zero-Gram-overlap `r=16` LoRA banks cap at `132` (26B input-only) vs `64` (26B global-K bilateral), `32` (12B global-K), and just `2` (Qwen9 narrow `32`-dim GDN projections)—killing naive multi-LoRA stacking in V1.
   - **Kanerva SDM Interior Optimum:** For $M$ hard locations and $T > 1$ patterns with $2M(T-1) > 1$, strict convexity gives $p^* = (2M(T-1))^{-1/3}$ (`SNR` `2.919 / 3.596 / 3.857` at $M = 1\text{K} / 16\text{K} / 64\text{K}$).
   - **Cover Homogeneous Separators:** $P_{\text{sep}}(2d, d) = 1/2$ for hyperplanes through the origin ($2(d+1)$ for affine), bounding linear routing capacity.
   - **ART Demoted to Proposal Filter:** Uncalibrated ART vigilance cannot guarantee non-regression; Ceiling 7.0+ replaces it with calibrated LCB routing and Welford leave-one-out GC ([[20_Eight_Active_LOO_GC]]).
3. **Complementary Learning Systems (`McClelland et al. 1995`; `Smolensky TPR 1990`):** Fast episodic buffers (Merkle-KV + `LlbProofDag`) must consolidate into slow neocortical weights (`T3` in [[12_Specialist_From_Verified_Traces]]) only via interleaved, real-anchored offline replay.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | Schmidhuber (1992), Grossberg (1987), Kanerva (1988), Cover (1965), McClelland et al. (1995), Ramsauer et al. (2020) |
| **Ideas** | Fast weights are transient; linear weight stacking hits `O(d/r)` bottlenecks; interleaved replay prevents catastrophic forgetting |
| **Mechanisms** | Epoch-boundary immutable `W_0`, `8`-active LOO GC cap, `T3` real-anchored sleep queue |
| **Things** | `dossiers/02_classics_early_computation_and_neural_gold.md`, `specs/02_math_foundations_revised.md#3.2,4.3,4.4` |
