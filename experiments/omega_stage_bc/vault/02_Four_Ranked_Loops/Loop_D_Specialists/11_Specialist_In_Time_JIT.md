---
id: c7-l3-spec-jit
title: "Specialists In-Time / JIT (T0-T2)"
level: 3
parent: "[[09_Loop_D_Specialists_Hub]]"
children: []
related:
  - "[[17_Effect_Matrix_KV_Provenance]]"
  - "[[20_Eight_Active_LOO_GC]]"
  - "[[07_Loop_B_Parent_Memory_Discovery]]"
sources:
  - "[[23_Lineage_Early_Neural_Nets]]"
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
things:
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "specs/02_math_foundations_revised.md"
  - "dossiers/03_hardware_physics_and_substrate_ceiling.md"
epistemic_tag: RECORDED-RECEIPT
tags:
  - c7/level-3
  - c7/loop-d
  - c7/jit
---

# Specialists In-Time / JIT (T0–T2)

Fast test-time adaptation works best when split strictly by timescale and KV-neutrality, and when temporary problem-solving weights are discarded after banking the verified artifact they discovered.

**Zoom Out:** [[09_Loop_D_Specialists_Hub]] · **Related:** [[17_Effect_Matrix_KV_Provenance]] · [[20_Eight_Active_LOO_GC]] · [[07_Loop_B_Parent_Memory_Discovery]]

```mermaid
flowchart LR
    T0["T0 (us): G4AgencyBank b_f (61,472 B, CAUSAL)"]
    T1["T1 (ms): 4L KV-Borrowing Head (0.66-0.72 ms, 0 B KV)"]
    T2["T2 (s-min): Disposable TTT-Discover r=32 LoRA (Colab 80G)"]
    T2 -->|"Graduate Artifact Only"| ART["232 B Witness / Verified Kernel (Discard Weights)"]
```

## Three Isolated Timescales (`0 B` Hot NVMe Writes)

1. **`T0` Microsecond Steering (`G4AgencyBank` `b_f`):** A `61,472 B` (`7,680 B` active slice) pre-bias steers MoE routing with zero CUDA graph resets. It is strictly classified as `CAUSAL` (never `OBSERVE`) in [[17_Effect_Matrix_KV_Provenance]]: while $2\|\Delta z_{\ell,t}\|_\infty < g_{\ell,t}$ is a sufficient (not necessary) condition to preserve the top-8 expert index set, non-uniform perturbations on selected top-8 logits alter softmax mixture weights and can alter downstream hidden states and KV tensors.
2. **`T1` Millisecond Borrowing (`4L` Read-Only Head):** A `5,447,680 B` borrowing verifier reads donor KV state without mutating it (`0.66–0.72 ms/step` recorded on RTX 3090, `0 B` persistent KV, `OBSERVE`/`TERMINAL` effect). It is forbidden inside causal schedules and excluded from `exec_model_cid`.
3. **`T2` Disposable Discovery (`TTT-Discover` `2601.16175`):** Single-problem test-time RL (`r=32` LoRA) runs off the live 3090 serving trunk on Colab 80G HBM (`52,214 MiB` peak for 26B BF16). Once the external checker verifies a discovered kernel (`Loop A`) or method (`Loop B`), the verified artifact is committed inside `LlbOmegaTx` and the temporary `T2` weights are thrown away—zero forgetting, zero KV pollution.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Layer | Binding |
|---|---|
| **Sources** | [[23_Lineage_Early_Neural_Nets]] (Fast Weights 1992, Deblurring 1987); [[24_Lineage_Frontier_Specialists_TTT]] (`2601.16175`, `2604.06169`, `2510.14853`, `2507.02778`) |
| **Ideas** | Separate transient steering, read-only borrowing, and disposable test-time training by causal effect and memory lifetime |
| **Mechanisms** | `G4AgencyBank` `b_f` (`CAUSAL`), `4L` `LLB_EXT_BORROWER` (`OBSERVE`/`TERMINAL`), disposable `T2` discovery graduation |
| **Things** | `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`, `specs/02_math_foundations_revised.md#3.1`, `dossiers/03_hardware_physics_and_substrate_ceiling.md` |
