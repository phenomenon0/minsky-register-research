---
id: c7-l3-compile-vs-interpret
title: "Compile-vs-Interpret Law (N_eff * D > H)"
level: 3
parent: "[[09_Loop_D_Specialists_Hub]]"
children: []
related:
  - "[[27_Tutorial_2_Specialist_Decision_Tree]]"
  - "[[10_Specialist_From_Docs]]"
  - "[[01_Defensible_Roof_Kg]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
things:
  - "specs/c7_claims.json"
  - "specs/02_math_foundations_revised.md"
  - "prototypes/sim_c7_oracles.py"
  - "prototypes/stage_a_sim_receipt.json"
epistemic_tag: MODELED-ANALYTICAL-OR-STYLIZED
tags:
  - c7/level-3
  - c7/loop-d
  - c7/economics
---

# Compile-vs-Interpret Law ($N_{\text{eff}} \cdot D > H$)

Compiling context into a specialist lowers total cost per verified solved task only when churn-adjusted effective reuse times per-query savings exceeds the net setup hurdle under conservative intervals.

**Zoom Out:** [[09_Loop_D_Specialists_Hub]] · **Related:** [[27_Tutorial_2_Specialist_Decision_Tree]] · [[10_Specialist_From_Docs]] · [[01_Defensible_Roof_Kg]]

```text
  Net Setup Hurdle   H = C1 - C0 * (p1 / p0)
  Per-Query Margin   D = t0 * (p1 / p0) - t1
  Effective Reuse    N_eff(N, m) = -expm1(N * ln(1 - m)) / m   <=   1 / m

  Example (Gemma-4 26B r=32, 64 KiB dual-F16, T2 break-even H/D = 18.44):
    m = 0.06  -->  sup N_eff = 16.67 < 18.44  ==>  NEVER AMORTIZES (Keep KV!)
    m = 0.05  -->  sup N_eff = 20.00 > 18.44  ==>  Needs N_sched >= 50 queries
```

## Exact Operational Inequality & Numerical Safeguards

Formal Futamura projections (Jones et al. 1993) require exact semantics-preserving self-application; neural specialists are an engineering analogy governed strictly by complete resource cost. For baseline ($j=0$) vs. candidate ($j=1$) with setup cost $C_j$, per-query cost $t_j$, verified success probability $p_j \in (0,1]$, scheduled horizon $N \ge 1$, and per-request **invalidation probability** $m \in [0, 1)$, compilation strictly wins iff $N_{\text{eff}}(N, m) \cdot D > H$.

In `prototypes/sim_c7_oracles.py` (`37/37` checks PASS, `-B == -B -O` bit-identical):
1. **Zero Cancellation:** $N_{\text{eff}}$ uses `-expm1(N * log1p(-m)) / m` so tiny $m$ (`N=2, m=1e-20`) evaluates cleanly to `2.0` instead of `0.0`.
2. **Sign-Aware Intervals:** When $D_{\text{lo}} < 0$, the conservative lower bound multiplies by $N_{\text{eff}}^{\text{hi}}$ (most negative), never $N_{\text{eff}}^{\text{lo}}$.
3. **Fail-Closed Finiteness (`B6`):** Post-arithmetic `math.isfinite` rejects extreme finite inputs (e.g. `p0 = 1e-310 → inf`) with `REJECT_R0_NONFINITE_OUTPUT`.

## Verified Residency & Modeled Sensitivity Anchors (`c7_claims.json` v3.1.0)

| Backbone (`BF16 B/rank`) | `r=32` Payload | F16 Floor $L_{\text{mem}}$ | Modeled `r=32` Overhead | `64 Ki` T2 $H/D$ | 3090 `r=32` Train Peak | Colab 80G Peak |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma-4 26B** (`2,323,200`) | `74.34 MB` | `7,261 tok` | `1.276 ms` | `18.44` | `20,722 MiB` (Prohibited live) | `52,214 MiB` |
| **Gemma-4 12B** (`8,196,096`) | `262.28 MB` | `32,017 tok` | `2.238 ms` | `112.95` | `11,922 MiB` (Narrow T2) | `27,798 MiB` |
| **Qwen3.5-9B** (`5,409,792`) | `173.11 MB` | `5,284 tok` | `1.657 ms` | `23.42` | `9,821 MiB` (Narrow T2) | `21,172 MiB` |

*Stage B1 Empirical Resolution on RTX 3090 (`stage_bc/receipts/stage_b0_b1_rtx3090_receipt.json`, `80` paired AB/BA cells, `3,840` decode steps):*

- **Fixed Launch Floor Exposed:** Graphed `B=1` `ctx=512` `r ∈ {8, 16, 32, 64, 128}` adds `+1.074 / +1.125 / +1.144 / +1.238 / +1.233 ms/tok` (linear fit `1.101 ms + 0.00125 ms/rank`), refuting the earlier `0.70 ms` linear guess and confirming a `~1.10 ms` kernel launch/occupancy floor.
- **CUDA Graph Capture Win:** Stock `g4_suffix_step()` disabled CUDA Graph capture whenever `rt->lora != NULL`. Capturing `G4SuffixBatch + LoRA` saves `0.54–0.93 ms/step`, reaching **`0.9324× [0.9245, 0.9411]`** at `B=8, ctx=16384 folded` (`+1.797 ms/step` = `+0.225 ms/tok` amortized per stream, `PASS >= 0.90`).
- **NVMe + H2D Load (`G4LA`):** `r=16` (`37.17 MB`): `17.82 ms` (`H2D 3.23 ms`); `r=32` (`74.34 MB`): `33.52 ms` (`H2D 5.84 ms`); `r=64` (`148.68 MB`): `79.31 ms` (`H2D 11.16 ms`).
- **Empirical Break-Even (`stage_bc_master_summary.json`):** With measured `H = 90.12 s` real `r=32` LoRA training time and empirical RTX 3090 overhead (`1.144 ms/tok` at `B=1`, `0.225 ms/tok` amortized at `B=8 16Ki`), `64 Ki` context breaks even at `N_eff* = 7.46–7.61` queries (`admit` at both `m=0.01` and `m=0.06` over `N=200`), whereas `16 Ki` context breaks even at `N_eff* = 36.89–40.83` (`admit` at `m=0.01`, **reject** at `m=0.06` where `sup N_eff = 16.67`).

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (Futamura 1971, Jones et al. 1993, Rissanen MDL 1978); [[24_Lineage_Frontier_Specialists_TTT]] |
| **Ideas** | Break-even requires surviving invalidation rate $m$, beating exact-source KV residency, and passing conservative interval bounds |
| **Mechanisms** | `n_eff_mutation()` (`expm1/log1p`), `evaluate_8_astra_admission_rules()` (`R0..R8` + post-arithmetic finiteness guard) |
| **Things** | `specs/c7_claims.json` (`b06c4ac6`), `specs/02_math_foundations_revised.md#1`, `prototypes/sim_c7_oracles.py` (`9e86557a`), `prototypes/stage_a_sim_receipt.json` (`eb53992d`) |
