# W2-1 / W3-1 Receipt Summary: Universal `LlbKvView` + Zero-Prefill `JOIN` + `SO(2)` Rebase + `APE` + `Portal` + `Hogwild!`

- **Branch / Commit:** `exp/omega-w3-join-hogwild-kvview` @ `a66b2c06124f47ec79106b28522e93e846a3cdcc` (prereq Cowrie sync `8644684e4dca1af3d3c8628b64285a000ae08e7f`)
- **Worktree:** `/home/omen/worktrees/eureka-minsky-omega-join`
- **Descriptor Size:** `sizeof(LlbKvView) == 320 B` (`<= 320 B` compile-time `_Static_assert`), `0 B` extra KV allocated.
- **GPU Executed:** `false` (strict zero-GPU compliance; armed for RTX 3090 slot)
- **Receipt JSON:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-join-hogwild/w3_join_hogwild_cpu_receipt.json`

## Verification Gates (6/6 PASS)
- **NVCC `sm_86` Zero-Spill:** `8/8` CUDA kernels at `0 B` stack frame, `0 B` spill stores, `0 B` spill loads (max `64` regs, max `16384` B smem).
- **Pure-C11 CPU Oracle (`35/35` PASS):**
  - Universal 5-mode `LlbKvView` (Flat ring, Paged 16-tok table, `G4SuffixBatch` 8 lanes, `JOIN`, `Hogwild!`) + 6 negative validation checks PASS.
  - `JOIN` + SWA ring-wrap (`cap_mask=2047`) stress: `10000` randomized 2..4-branch trials PASS.
  - `SO(2)` SWA FP16 rebase (`2,000` normalized `hd=256` heads): max rel L2 error `3.704e-04` (`<= 1.18e-3`), SWA `JOIN` attention err `2.816e-05`; Global folded `K=V` (`hd=512`, `full_rope_p64_only`): **`0.000e+00` (`0` FLOPs, `0 B` moved)**.
  - `Portal` 1-bit non-LIFO masking under `±60,000` FP16 poison: token `0.000e+00`, 16-tok page `0.000e+00`, dead-branch segment `0.000e+00`.
  - Closed-form `APE`: identity `0.000e+00`; `K=4` sink mass `serial=0.878` → `naive=0.634` → `APE=0.941`; entropy `serial=1.912` → `naive=2.979` → `APE=1.779` nats.
  - `Hogwild!` 4-worker lockstep + staggered epoch-snapshot isolation: `12` immutable 16-tok blocks, `0` partial-block reads, `0` double-rotations, SWA err `1.598e-05`, Global folded err `0.000e+00`.
- **Compilers & Sanitizers:** Clang-21 (`-Wshorten-64-to-32 -Werror`) `0` warnings, GCC-15 (`-Werror`) `0` warnings (both CPU-only & full CUDA), `ASan+UBSan+LSan` `0` errors / `0` leaks, Clang Static Analyzer `0` warnings, Valgrind `0` errors / `0` leaks, Cppcheck `0` warnings / `0` errors.

## Armed RTX 3090 Run Command (Under Dual GPU Locks)
```bash
flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock \
  /tmp/minsky-omega-build/w3-join-hogwild/test_join_hogwild_bench_clang --gpu-bench \
  --out-json /home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-join-hogwild/w3_join_hogwild_rtx3090_receipt.json
```

## SUMMARY
W2-1/W3-1 (`LlbKvView` 320 B + Zero-Prefill `JOIN` + `SO(2)` SWA Rebase + `APE` + `Portal` + `Hogwild!`) is committed (`a66b2c06124f`), verified across all 6 strict CPU/compiler/sanitizer/zero-spill gates (`8/8` zero-spill `sm_86` kernels, `35/35` CPU oracle checks, `0` findings), and armed for immediate RTX 3090 execution.
