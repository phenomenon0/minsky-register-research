---
id: c7-tutorial-3-reproduce-stage-a
title: "Tutorial 3: Reproduce Stage A Locally and Prepare Stage B0/B1"
level: tutorial
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[21_Lean_437_Diff_Corpus]]"
  - "[[26_Tutorial_1_Transaction_Walkthrough]]"
  - "[[27_Tutorial_2_Specialist_Decision_Tree]]"
  - "[[01_Defensible_Roof_Kg]]"
sources:
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/c7_claims.json"
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "prereg/2026-12-26-c7-rsi-roadmap.md"
  - "prototypes/stage_a_c11_receipt.json"
  - "prototypes/stage_a_lean_receipt.json"
  - "prototypes/stage_a_sim_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/tutorial
  - c7/reproducibility
  - c7/stage-a
---

# Tutorial 3: Reproduce Stage A Locally and Prepare Stage B0/B1

Every Stage A structural claim runs CPU-only with zero GPU calls and zero GPU locks; follow these exact commands from `specs/c7_claims.json` (v3.1.0) to reproduce C11, Lean 4.37.1, Python oracles, and 22/22 differential parity before Stage B0/B1 silicon qualification begins.

> **Zoom Out:** [[00_MOC_Minsky_Ceiling_7_Roof]] · **Related:** [[21_Lean_437_Diff_Corpus]] · [[26_Tutorial_1_Transaction_Walkthrough]] · [[27_Tutorial_2_Specialist_Decision_Tree]] · [[01_Defensible_Roof_Kg]]

## Sequential Stage Gating (`Stage A → Stage B0/B1 → Stage B2 → Stage C`)

```mermaid
flowchart LR
    SA["Stage A: CPU + Lean (Pass 4: B1-B6 Closed Locally)"] --> EXT["External Astra Round 4 Sign-Off (Pending Codex Quota Reset)"]
    EXT --> PRB["Freeze Stage B Preregistration + Resolve v2core.py RNG"]
    PRB --> B01["Stage B0/B1: RTX 3090 Silicon (G4 LoRA, 4L Borrower, EE Kernels)"]
    B01 --> B2["Stage B2: Colab Ultra 80G HBM (T2/T3 Compilation)"]
    B2 --> SC["Stage C: Multi-Generation K_g vs Matched-Budget Resetting Control"]
```

## Copy-Pasteable Stage A Reproduction Commands (CPU-Only)

All commands assume the pinned `829267eb` archive at `/tmp/minsky-c7-build/pinned_829267eb/host` and the verified kernel compiler (`18455119`) at `<kernel_compiler_root>/c_src`.

```bash
ROOT=/home/omen/worktrees/minsky-omega-lab/omega/c7_rsi_roof
OUT=/tmp/minsky-c7-build/stage_a_p4_pinned
PIN=/tmp/minsky-c7-build/pinned_829267eb/host
EE=<kernel_compiler_root>/c_src
mkdir -p "$OUT" /tmp/minsky-c7-build/lean

# 1. Python Oracles (normal -B and optimized -B -O must be bit-identical: 37/37 PASS)
python3 -B "$ROOT/prototypes/sim_c7_oracles.py"
python3 -B -O "$ROOT/prototypes/sim_c7_oracles.py"

# 2. Lean 4.37.1 Formal Check (44/44 audited decls, 0 sorry, 0 ofReduceBool) + Direct 22-Case Diff
/home/omen/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean \
  -o /tmp/minsky-c7-build/lean/C7TransactionModel.olean "$ROOT/prototypes/C7TransactionModel.lean"
/home/omen/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean --run \
  "$ROOT/prototypes/C7TransactionModel.lean" "$ROOT/prototypes/c7_diff_corpus.tsv" \
  "$ROOT/prototypes/stage_a_lean_diff.json"

# 3. C11 Five Mandatory Scanners (1,438/1,438 checks PASS on all 4 builds; 0 cppcheck diagnostics)
clang-21 -std=c11 -O2 -Wall -Wextra -Werror -Wshorten-64-to-32 \
  -I"$PIN" -I"$EE" -I"$ROOT/specs" "$ROOT/prototypes/test_c7_stage_a.c" \
  -o "$OUT/test_c7_clang21" -lm -lpthread && \
  "$OUT/test_c7_clang21" --diff-out "$ROOT/prototypes/stage_a_c11_diff.json"

gcc -std=c11 -O2 -g -Wall -Wextra -Werror \
  -I"$PIN" -I"$EE" -I"$ROOT/specs" "$ROOT/prototypes/test_c7_stage_a.c" \
  -o "$OUT/test_c7_gcc15" -lm -lpthread && "$OUT/test_c7_gcc15"

clang-21 -std=c11 -O2 -g -Wall -Wextra -Werror -Wshorten-64-to-32 \
  -fsanitize=address,undefined -fno-sanitize-recover=all \
  -I"$PIN" -I"$EE" -I"$ROOT/specs" "$ROOT/prototypes/test_c7_stage_a.c" \
  -o "$OUT/test_c7_asan" -lm -lpthread && \
  ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  "$OUT/test_c7_asan"

valgrind --leak-check=full --show-leak-kinds=all --errors-for-leak-kinds=all \
  --error-exitcode=42 "$OUT/test_c7_gcc15"

cppcheck --enable=warning,style,performance,portability --std=c11 --max-configs=1 \
  --error-exitcode=1 --suppress="*:/tmp/*" --suppress="*:<kernel_compiler_root>/*" \
  -I"$PIN" -I"$EE" "$ROOT/prototypes/test_c7_stage_a.c"

# 4. Exact 22/22 (264/264 field) C11 <-> Lean Differential Parity
python3 -B -c "import json; a=json.load(open('$ROOT/prototypes/stage_a_c11_diff.json')); b=json.load(open('$ROOT/prototypes/stage_a_lean_diff.json')); assert a['scenarios']==b['scenarios'] and len(a['scenarios'])==22; print('DIFF_PARITY_OK', len(a['scenarios']))"
```

## Stage B0/B1, Loop A & Stage C Executed Results (`2026-12-26 / 2026-12-27`)

- **Stage B0/B1 (RTX 3090 `Gemma-4 26B-A4B Q4_K_XL`):** `stage_bc/receipts/stage_b0_b1_rtx3090_receipt.json` (`7f275d44`) — `80` paired AB/BA cells (`3,840` decode steps); `B1.1` identity PASS (`0` graph resets, min CI90 lo `0.9901`); `B1.2` zero-weight `r=32` neutrality PASS (`max_abs_diff = 0.000e+00`); `B1.4` `compute-sanitizer memcheck` PASS (`0` errors, `b1_memcheck_fixed.log`; full-26B `racecheck` exceeded 30 GiB host RAM); CUDA-graphed `B=8 r=32` at `16 Ki` folded hits **`0.9324× [0.9245, 0.9411]`** (`PASS >= 0.90`).
- **Loop A (RTX 3090 `the verified kernel compiler` SM86 + `LlbOmegaTx`):** `stage_bc/receipts/loop_a_silicon_receipt.json` (`77cfc81a`) — `ee_linear_q8_split` **`1.815×`** (`M=1`) / **`1.837×`** (`M=8`, `max_abs_err = 3.05e-5`, `0` `memcheck` errors, rollback PASS, real `112 B` `LlbOmegaTx` fresh-`execv` recovery PASS); `ee_rmsnorm_q8` (`0.732× / 0.708×`) rejected cleanly.
- **Stage C (`Qwen2.5-Coder-3B-Instruct` FP16 on Free Colab Ultra T4, `$0.00` spend):** `stage_bc/receipts/stage_c_colab_receipt.json` (`8e142413`) — **Honest `KILL`** (`K_3 = 0.411 [0.278, 0.590]`, `I-G2 9.0% < Arm R 11.7% < CE-1 17.2%`; `G3` `r=32` LoRA `7.8%` rejected by `v2core` `KL=FAIL, FLIP=FAIL, NO-FLOOR`, with `90.115s` training cost permanently charged on the zero-refund ledger; `G1_METHOD` & `G2_POLICY` sealed through C11 `LlbOmegaTx` `stage_c_tx_commits_receipt.json` `7672d0f4` with `live_eq_fresh_execv_recovery = true`). Master summary: `stage_bc/receipts/stage_bc_master_summary.json` (`0a95975c`).

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[25_Lineage_Frontier_RSI_AntiCollapse]] (preregistered anti-collapse discipline) |
| **Ideas** | Reproducible CPU/Lean verification and sequential stage gating prevent premature silicon claims |
| **Mechanisms** | 5 pinned C11 scanners, Lean `4.37.1` direct runner, `-B`/`-B -O` Python checks, `22/22` diff parity |
| **Things** | `specs/c7_claims.json` (`b06c4ac6`), `specs/MINSKY_C7_MASTER_BLUEPRINT.md` (`0c652398`), `prereg/2026-12-26-c7-rsi-roadmap.md` (`54e487b2`), `prototypes/stage_a_{c11,lean,sim}_receipt.json` |
