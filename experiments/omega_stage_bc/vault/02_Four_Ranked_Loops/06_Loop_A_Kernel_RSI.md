---
id: c7-l2-loop-a-kernel
title: "Loop A: Verified Kernel and Compiler RSI"
level: 2
parent: "[[05_Loops_Overview]]"
children: []
related:
  - "[[14_LlbExtensionV1_112B]]"
  - "[[15_Six_Seals_Single_Materializer]]"
  - "[[21_Lean_437_Diff_Corpus]]"
sources:
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/llb_c7_extension.h"
  - "prototypes/stage_a_c11_receipt.json"
  - "dossiers/03_hardware_physics_and_substrate_ceiling.md"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-2
  - c7/loop-a
  - c7/kernel-rsi
---

# Loop A: Verified Kernel and Compiler RSI

Optimizing compiled GPU and CPU kernels under formal Lean proofs, binary instruction audits, and hardware wall-clock timers is the cleanest non-Goodhartable self-improvement loop.

**Zoom Navigation:** `Parent: [[05_Loops_Overview]]` · `Children: none` · `Related: [[14_LlbExtensionV1_112B]], [[15_Six_Seals_Single_Materializer]], [[21_Lean_437_Diff_Corpus]]`.

```mermaid
flowchart LR
    IR["EE-KernelIR Candidate"] --> LEAN["Lean 4.37.1 + SASS / Address Audit"]
    LEAN --> SAN["compute-sanitizer + Paired AB/BA Silicon"]
    SAN --> TAB["ee.dispatch_table.v2 (<= 64 MiB/slot)"]
    TAB --> TX["LlbOmegaTx PLAN Seal (LLB_EXT_KERNEL)"]
    TX -->|"post_check fail"| RB["exec_dl_guarded Atomic Revert"]
```

## Why Loop A Ranks First

Unhardened kernel benchmarks produce fake speedups (`KernelBench-Verified`, `2607.16241`: frontier models drop from `1.43×` to `0.88×` once hidden distributions and TF32 baselines are enforced). Loop A eliminates reward hacking by binding every candidate kernel to non-neural formal and physical oracles:

- **Artifact Contract:** `LLB_EXT_KERNEL` (`EXECUTION` effect) exports a pinned `ee.dispatch_table.v2` bundle (`<= 64 MiB` per slot, `<= 64` entries, `<= 1 MiB` table) carrying target ISA, numeric contract CID, SHA-256, and the the verified kernel compiler Lean `4.37.1` proof-tree digest (`b462cdee...`, `247` audited declarations).
- **Level-1 Authority Gate:** `bundle_verify.py`, Lean `4.37.1` under audited standard axioms (`0` sorry, `0` custom axioms, `0` `ofReduceBool`), Stage B `compute-sanitizer` (`0` memcheck/racecheck errors), and paired AB/BA silicon confirmation.
- **Downstream Handoff & Fail-Closed Revert:** Loops B and C execute only qualified slots bound in `PLAN`. Any numeric-contract change forces a fresh `exec_model_cid`, and any runtime postcondition failure reverts atomically via `exec_dl_guarded`.

## Stage A Plumbing & Verified RTX 3090 Silicon Results

In Stage A Pass 4, the pinned EE bundle (`b462cdee...`) passed all `24/24` fresh-`execv` crash recoveries and `1,438/1,438` C11 checks. In Stage B (`stage_bc/receipts/loop_a_silicon_receipt.json`, SHA `77cfc81a`, `N = 48` paired AB/BA on RTX 3090 `sm_86`, `K = 3840, N = 15360`):

| Kernel | Batch `M` | Baseline Median | Loop A EE Median | Paired Speedup (`CI90`) | Numerical / Safety | Admission |
|---|---:|---:|---:|---:|---|---|
| **`ee_linear_q8_split`** | `1` | `135.06 us` | **`74.56 us`** | **`1.815× [1.802, 1.828]`** | `max_abs_err = 3.05e-5`, `memcheck = 0 err` | **PROMOTE** |
| **`ee_linear_q8_split`** | `8` | `1,066.13 us` | **`573.62 us`** | **`1.837× [1.827, 1.845]`** | `max_abs_err = 3.05e-5`, `memcheck = 0 err` | **PROMOTE** |
| **`ee_rmsnorm_q8`** | `1` | `7.66 us` | `11.04 us` | `0.732× [0.704, 0.767]` | `q8_byte_diffs = 0`, `memcheck = 0 err` | **REJECT (keep incumbent)** |
| **`ee_rmsnorm_q8`** | `8` | `7.95 us` | `11.26 us` | `0.708× [0.690, 0.726]` | `q8_byte_diffs = 0`, `memcheck = 0 err` | **REJECT (keep incumbent)** |

Injected postcondition fault rollback passed (`rollback_on_injected_fault_ok = true`), and the `130,172 B` SM86 kernel header committed through real C11 `112 B` `LlbExtensionV1` + `LlbOmegaTx` with fresh-`execv` recovery `memcmp == 0` (`stage_bc/receipts/loop_a_tx_commit_receipt.json`, `extension_cid: d17fc842...`).

## Sources → Ideas → Mechanisms → Things

| Stage | Grounding |
|---|---|
| **Sources** | `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (`KernelPro` `2606.26453`, `KernelArc` `2608.17071`, `GrowLibm` `2603.24812`, `KernelBench-Verified` `2607.16241`). |
| **Ideas** | Accelerate the physical runtime under formal and silicon proofs so every downstream loop gains verified speed. |
| **Mechanisms** | `LLB_EXT_KERNEL`, `ee.dispatch_table.v2`, `llb_ee_dispatch_v2.h` (`4e8a863a`), `exec_dl_guarded`. |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `prototypes/stage_a_c11_receipt.json` (`d22daac0`), `dossiers/03_hardware_physics_and_substrate_ceiling.md` (§1.5). |
