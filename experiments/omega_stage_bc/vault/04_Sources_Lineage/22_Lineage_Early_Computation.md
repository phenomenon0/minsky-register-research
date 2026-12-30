---
id: c7-l4-early-comp
title: "Lineage: Early Computation & Formal Limits (1931-1993)"
level: 4
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[02_Verification_Bottleneck]]"
  - "[[03_Governing_Transactional_Law]]"
  - "[[13_Compile_vs_Interpret_Law]]"
  - "[[16_Three_Level_TCB]]"
  - "[[18_Atomic_Additive_Work_Ledger]]"
  - "[[19_Lossless_Belnap_Compaction]]"
sources: []
things:
  - "dossiers/02_classics_early_computation_and_neural_gold.md"
  - "specs/02_math_foundations_revised.md"
epistemic_tag: RECORDED-RECEIPT
tags:
  - c7/level-4
  - c7/lineage
  - c7/classics
---

# Lineage: Early Computation & Formal Limits (1931–1993)

Every structural invariant in Minsky Ceiling 7.0+—stratified trust, immutable descriptors, un-refunded work meters, and nogood antichains—descends directly from classical theorems of computation and cybernetics.

**Zoom Out:** [[00_MOC_Minsky_Ceiling_7_Roof]] · **Related:** [[02_Verification_Bottleneck]] · [[03_Governing_Transactional_Law]] · [[16_Three_Level_TCB]] · [[13_Compile_vs_Interpret_Law]]

```mermaid
flowchart LR
    FUT["Futamura 1971 / Jones 1993"] --> CVI["13 Compile-vs-Interpret Law"]
    VN["Von Neumann 1948 / Bennett 1973"] --> EXT["14 Immutable W_0 + 112 B Tape"]
    GL["Godel / Lob / Rice / Ashby"] --> TCB["16 Frozen Three-Level TCB"]
    LEV["Levin / OOPS / MDL / ATMS"] --> WRK["18 Work Ledger + 19 Belnap"]
```

## Four Classical Pillars Mapped to Ceiling 7.0+

1. **Partial Evaluation (`Futamura 1971`; `Jones, Gomard & Sestoft 1993`):** Exact semantics-preserving specializers define the 1st–3rd Futamura projections. Neural distillation is strictly an engineering analogy governed operationally by $N_{\text{eff}}(N, m) \cdot D > H$ ([[13_Compile_vs_Interpret_Law]]) and Rissanen's two-part MDL (`1978`; `290,401` traces for strict `26B r=16` raw-code win).
2. **Dual Use of Description (`Von Neumann 1948/1966`; `Bennett 1973`; `Landauer 1961`):** Separating frozen constructor $W_0$ from passive content-addressed tapes yields bit-exact abort preservation (`abort_preserves_root`) and historical recovery whenever durable objects are retained. Landauer's $k_B T \ln 2$ is an idealized quasi-static thermodynamic lower bound—never an equality with ML catastrophic forgetting.
3. **Stratification & Verification Limits (`Gödel 1931`; `Tarski 1933`; `Rice 1953`; `Löb 1955`; `Ashby 1956`; `Goodhart 1975`):** Rice precludes universal semantic deciders; Löb blocks unstratified self-trust; Ashby's corrected conditional-entropy bound $H(O) \ge H(D \mid R) = H(D) - I(D; R)$ (under $H(D \mid O, R)=0$) motivates maximizing external oracle mutual information inside [[16_Three_Level_TCB]].
4. **Search Cost & Belief Maintenance (`Levin 1973`; `Schmidhuber OOPS 2004`; `Doyle JTMS 1979`; `de Kleer ATMS 1986`; `Lenat & Brown 1984`; `Minsky 2006`):** Optimal universal search charges every failed attempt (`0` refunds → [[18_Atomic_Additive_Work_Ledger]]), and ATMS nogood antichains directly inspire [[19_Lossless_Belnap_Compaction]].

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | Futamura (1971), Von Neumann (1948/1966), Rice (1953), Löb (1955), Ashby (1956), Levin (1973), Rissanen (1978), de Kleer (1986) |
| **Ideas** | Classical impossibility and optimality bounds dictate architecture before any GPU runs |
| **Mechanisms** | `LlbExtensionV1`, Frozen 3-Level TCB, Additive Work Ledger, Belnap CvRDT, Compile-vs-Interpret gate |
| **Things** | `dossiers/02_classics_early_computation_and_neural_gold.md`, `specs/02_math_foundations_revised.md` (`065c494d`) |
