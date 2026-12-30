---
id: c7-tut-decision-tree
title: "Tutorial 2: Decision Tree — When to Compile a Specialist vs. Keep KV"
level: 3
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[13_Compile_vs_Interpret_Law]]"
  - "[[09_Loop_D_Specialists_Hub]]"
  - "[[10_Specialist_From_Docs]]"
  - "[[11_Specialist_In_Time_JIT]]"
  - "[[12_Specialist_From_Verified_Traces]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
things:
  - "prototypes/sim_c7_oracles.py"
  - "specs/c7_claims.json"
  - "prototypes/stage_a_sim_receipt.json"
epistemic_tag: MODELED-ANALYTICAL-OR-STYLIZED
tags:
  - c7/tutorial
  - c7/loop-d
  - c7/decision-tree
---

# Tutorial 2: Decision Tree — When to Compile a Specialist vs. Keep KV

Follow this eight-gate checklist (`R0–R8`) to decide in under two minutes whether a workload earns a compiled specialist or should stay on folded Merkle-KV.

**Zoom Out:** [[00_MOC_Minsky_Ceiling_7_Roof]] · **Related:** [[13_Compile_vs_Interpret_Law]] · [[09_Loop_D_Specialists_Hub]] · [[10_Specialist_From_Docs]]

```mermaid
flowchart TD
    S["Candidate Workload (Backbone, Context L, Horizon N, Churn m)"] --> R0["R0: Finite Domain & Output?"]
    R0 -->|"No (NaN / p0=1e-310)"| K0["REJECT (R0 Fail-Closed)"]
    R0 -->|"Yes"| R1["R1/R2: Exact Source Has Retrieval & Dep CIDs Valid?"]
    R1 -->|"No"| K1["KEEP KV (Merkle-KV + LOAD)"]
    R1 -->|"Yes"| R3["R3: Conservative N_eff(N,m)*D_lo > H_hi?"]
    R3 -->|"No (e.g. m >= 0.06 on 26B)"| K2["KEEP KV (Un-amortizable)"]
    R3 -->|"Yes"| R48["R4-R8: Measured Cost, VRAM Cap, Non-Dominated, Fallback, Verified p1?"]
    R48 -->|"No"| K3["REJECT (Fix Violation)"]
    R48 -->|"Yes"| ADM["ADMIT -> Route to T1 Prefix / T2 Disposable / T3 Colab"]
```

## Worked Examples on `c7_claims.json` v3.1.0 Numbers

1. **Case A — Active Coding Repo (`Gemma-4 26B`, `64 Ki` context, `m = 0.06`, `N = 200`):**
   - `T2` warm break-even is `H / D = 18.44` queries.
   - Because $m = 0.06$, $\sup_N N_{\text{eff}}(N, 0.06) = 1 / 0.06 = 16.67 < 18.44$.
   - **Verdict:** Fails `R3` for *every* finite $N$. Keep folded Merkle-KV (`R1` also mandates retrieval for exact code lines).
2. **Case B — Stable Procedural Manual (`Gemma-4 26B`, `64 Ki`, `m = 0.05`, `N = 60`):**
   - At $m = 0.05$, $\sup N_{\text{eff}} = 20.00 > 18.44$; minimum scheduled horizon is $N_{\text{sched,min}} = 50$ ($N_{\text{eff}}(49)=18.380 < 18.44 < 18.461=N_{\text{eff}}(50)$).
   - `N = 60` clears `R3`. Check `R5`: live 26B `r=32` QLoRA training (`20,722 MiB`) is prohibited on a live serving RTX 3090 (`4,789.625 MiB` free), so route compilation to **Colab 80G HBM** (`52,214 MiB` peak, `28,938 MiB` headroom) and commit the resulting artifact under `LlbOmegaTx`.
3. **Case C — Unverified Quality Hype or Extreme Input (`p1_claimed = 0.88 > p1_verified_lo = 0.74`, or `p0 = 1e-310`):**
   - `evaluate_8_astra_admission_rules()` rejects the unverified quality jump (`R8_UNVERIFIED_DELTA_P_CLAIM_REJECTED`) and rejects the non-finite overflow (`REJECT_R0_NONFINITE_OUTPUT`) deterministically (`37/37` checks PASS under `python3 -B` and `-B -O`).

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (Futamura 1971); [[24_Lineage_Frontier_Specialists_TTT]] (`2612.26372`, `2609.35621`) |
| **Ideas** | Turn compile-vs-interpret theory into a fail-closed runtime decision tree with zero credit for unverified gains |
| **Mechanisms** | `evaluate_8_astra_admission_rules()` (`R0..R8`) and `n_eff_mutation()` in `sim_c7_oracles.py` |
| **Things** | `prototypes/sim_c7_oracles.py` (`9e86557a`), `specs/c7_claims.json` (`b06c4ac6`), `prototypes/stage_a_sim_receipt.json` (`eb53992d`) |
