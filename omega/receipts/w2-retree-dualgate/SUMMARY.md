# W2-3 v2 Receipt Summary (Astra Round 2 Mission A Remediated): Cost-Aware Margin-Gated ReTree (`M <= 8` + `LIN4`/`LIN6` Escape) & Keyed DualGate 4L Censor

- **Branch / Commit:** `exp/omega-w2-retree-dualgate` @ **`22101eb1839af3a0bafa0d5f5c94c4f0050f2f49`** (`22101eb`, parent `3589fa4bc18444627ac8b160e0695c15318cb5c3`)
- **Worktree:** `/home/omen/worktrees/eureka-minsky-omega-mtp` (`host/llb_gemma4_mtp.{h,cuh}`, `tests/gemma4_mtp_bench.c`, and `host/llb_gemma4_retree.cuh` 100% unmodified)
- **GPU Executed:** `false` (strict zero-GPU compliance; all Astra Round 2 Mission A P0/P1 blockers closed and ready for RTX 3090 slot)
- **Receipt JSON:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-retree-dualgate/w2_retree_cpu_receipt.json`

## Astra Round 2 Mission A Remediations (`P0` & `P1` — All Closed)
1. **P0 Sibling Isolation (`tests/gemma4_retree_bench.c`):** Propagates `rt_verify_sibling_isolation_gpu()` return code explicitly in both `--memcheck-smoke` and `--exact-parity`/`--bench`, rejects non-finite logits/hidden values before diffing, tests **all 3 branching topologies (`TREE5_2`, `TREE6_1`, `TREE4_2_1`) across both corruption directions (`6` pairs)**, and verifies complete `2,816`-float post-norm hidden rows alongside winning token IDs.
2. **P0 `DualGate` Error Propagation & Direct `decode_16(S) == decode_16(probe(S))` Differential (`tests/gemma4_retree_bench.c`):** Replaced `rt_hash_kv_fnv1a` with fail-closed `rt_hash_full_target_state` returning separate `int` status + `uint64_t` hash (with failure-injection negative control), streaming **all 30 target KV layers + `11,264 B` `d_anchor_h` + `d_pos` + `d_frame_meta`** in `1 MiB` host chunks, failing `--bench` on any probe or hash error, and verifying direct `decode_16(S) == decode_16(probe(S))` continuation parity across **1 and 8 isolated DualGate lanes** without resetting between probe and decode.
3. **P0 Admission, Effective `kv_folded` & Pre-Draft Anchor Guards (`host/llb_gemma4_retree.h`):** Centralized `g4_retree_check_admission()` rejecting `paged.enabled`, nested `minsky_depth > 0`, missing flat `kv_v`/`kv_k` buffers, unverified 64-pair folded RoPE (`full_rope_p64_only`), and out-of-range `*io_anchor_tok` *before* drafting; unified `g4_retree_layer_is_folded()` across borrower, verifier, compactor table, and 30-layer fold-bitmask graph keys; added external `g4_retree_validate_desc()`, `packed_path` linear-fallback population, and `rem == 1` final-slot `d_anchor_h` refresh.
4. **P1 Cost-Aware `LIN4`/`LIN6` Escape Selector, Keyed Probe Identity & Alternating Benchmark (`host/llb_gemma4_retree.h`, `tests/gemma4_retree_bench.c`):**
   - Keyed `G4DualGateState` (`dg_lanes[0..7]`) by `(continuation_id, lane_id, pos, cue_hash)` requiring logical position advance `>= 1`, and moved all async `cuMemcpyHtoDAsync` inputs onto persistent runtime fields + device `d_cue_tok_ids` (`0` stack-pointer DMA hazards).
   - Added `G4_RT_TOPO_LIN6` (`M=7`) and cost-aware $\pi^*(x) = \arg\max_{j \in \{\text{LIN4}, \text{LIN6}, \text{TREE4\_2\_1}, \text{TREE5\_2}, \text{TREE6\_1}\}} [E_j(x) - \rho T_j]$ (with single-sync `g4_mtp_step` linear escape when linear dominates across margins, plus strict ordered-threshold validation).
   - Hardened `--bench`: rejects vacuous `n_gen < 2` (`exit 2`), separates `useful_tokens = n_gen - 1` from `overshoot_tokens`, drains stream work symmetrically, alternates/rotates execution order across all **7 modes** (`plain_b1`, `linear_k4`, `linear_k6`, `retree_tree4_2_1`, `retree_tree5_2`, `retree_tree6_1`, `retree_adaptive`), and computes 4,000-resample paired bootstrap `CI90`.

## Verification Gates (`10/10` PASS)
- **NVCC `sm_86` Zero-Spill:** `18/18` CUDA kernels at `0 B` stack frame, `0 B` spill stores, `0 B` spill loads (max `80` regs, max `20,544 B` smem).
- **Pure-C11 CPU Oracle (`83/83` PASS):** `28` canonical + `8` negative topology/validator checks (`LIN4`, `LIN6`, `TREE5_2`, `TREE6_1`, `TREE4_2_1`), `10,000` randomized linear + SWA ring-wrap compaction trials, **`1,218/1,218` full-width (`hd=256` SWA + 5 real `hd=512` `c_l` Global) tree-attention checks** (`max_diff = 1.490e-08`, **`756/756` wrong-position negative control caught**, `0.000e+00` `1e6` sibling K/V poison leakage), 50k equal-cost + RTX-3090 cost-aware Monte Carlo (`CostAware` escapes `-7.3%` forced-tree latency trap and shifts to `LIN6` on high-streak math), `10/10` keyed DualGate checks, and `9/9` admission-contract checks.
- **Compilers, Static Analysis & Sanitizers:** Clang-21 (`-Wall -Wextra -Werror -Wshorten-64-to-32`) `0` warnings, GCC-15 (`-Wall -Wextra -Werror`) `0` warnings, Clang-21 `ASan+UBSan+LSan` `0` errors / `0` leaks, Clang-21 & GCC-15 full CUDA+NVRTC builds `0` warnings, existing `tests/gemma4_mtp_bench.c` `0` warnings, Clang Static Analyzer `0` warnings, Valgrind `--leak-check=full` `0` errors / `0` leaks, Cppcheck `0` errors.

## Armed RTX 3090 Run Commands (Under Dual GPU Locks + Non-Zero Sanitizer Exit)
```bash
flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock \
  compute-sanitizer --tool memcheck --error-exitcode 97 \
  /tmp/minsky-omega-build/w2-retree-dualgate/gemma4_retree_bench_clang --memcheck-smoke

flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock \
  /tmp/minsky-omega-build/w2-retree-dualgate/gemma4_retree_bench_clang --bench --rounds 7 --gen-tokens 128 \
  --out-json /home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-retree-dualgate/w2_retree_rtx3090_receipt.json
```

## SUMMARY
W2-3 (`exp/omega-w2-retree-dualgate` @ `22101eb1839a`) closes all Astra Round 2 Mission A P0 and P1 findings and passes all 10 CPU/compiler/sanitizer/static-analysis/zero-spill gates (`83/83` CPU oracle checks incl. `1,218/1,218` full-width `hd=256/512` tree-attention parity & `756/756` negative controls, `18/18` zero-spill `sm_86` kernels, `0` warnings/errors/leaks), ready for immediate RTX 3090 verification under dual GPU locks.
