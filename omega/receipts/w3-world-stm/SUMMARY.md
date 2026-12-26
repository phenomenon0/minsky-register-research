# W3-2 Receipt Summary (Astra Round 3A §4B Remediated): Full-Stack Linux CoW Workspace STM (`RevGuard` CAS + Btrfs `FICLONE` + Anchored `O_NOFOLLOW` + Durable Undo Journal)

- **Branch / Commit:** `exp/omega-w3-world-stm` @ **`3f7eaa8ced1dde0bf13a7749483bd1f29cdfbef8`** (`3f7eaa8`, parent `1556c77ddb10c89022d946908d56f0ff92e7e87c`)
- **Worktree:** `/home/omen/worktrees/eureka-minsky-omega-qjl` (zero new worktrees created; strict disk hygiene)
- **Receipt JSON:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-world-stm/w3_world_stm_receipt.json`

## Astra Round 3A §4B Final-Mile Remediations (`79 / 79` Checks PASS)
1. **Blocker 1 — Reserved `.wstm` / `.wstm.*` Namespace (`host/llb_world_stm.h:198–228`):**
   - Explicitly reserved `.wstm` and any component beginning with `.wstm.` (including `.wstm.tmp.*`) at every path depth in `llb_wstm_safe_relpath()`, matching the exact internal exclusion predicate used by directory membership hashing, recursive Merkle hashing, and CoW directory cloning (`6 / 6` reserved path forms & every public STM API verified fail-closed, `0` invisible directory members).
2. **Blocker 2 — Complete Typed Entry Identity & Anchored `O_NOFOLLOW` Traversal (`host/llb_world_stm.h:277–336, 616–1055`):**
   - Upgraded read/write tracking to full typed `LlbWstmEntryId` `(entry_type [ABSENT/REGULAR/DIR/SYMLINK/OTHER], 12-bit mode & 07777, size, content_or_link_or_dir_sha256)` with anchored component-by-component `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` parent resolution.
   - Added CoW-safe `llb_wstm_chmod()` (breaks shared hardlinks via atomic temp+rename so `base_dir` and sibling branches never see pre-commit mode bleed, catching mode-only `RW_CONFLICT` and `WW_CONFLICT`), `llb_wstm_symlink()` (catching symlink-vs-absent and symlink-target `RW_CONFLICT`s), dual-endpoint `llb_wstm_rename()` (tracking both `src` and `dst`), symlink parent-traversal blocking across all APIs, and comprehensive staging verification (type, mode, size, digest, and expected absence on staged deletes).
3. **Blocker 3 — Durable Undo-Journal Atomic Multi-File Publication & Crash Recovery (`host/llb_world_stm.h:685–845, 1118–1334`):**
   - Before mutating `base_dir`, `llb_wstm_validate_and_commit()` records pre-images (`meta_dir/journal/undo_<i>`), newly planned parent directories, and `prev_state` into an atomic `journal.bin`, treating the final `world_state.bin` atomic rename (`epoch -> epoch + 1`) as the linearizable commit point.
   - Verified **`6 / 6` deterministic failure-injection points** on a 4-write heterogeneous transaction (overwrite+chmod, deep new-dir creation, deletion, symlink replacement, Merkle recomputation, and state persistence) AND **live OS `SIGKILL` mid-publication crash recovery** (`llb_wstm_recover()` / on-lock auto-recovery): `100%` restore `base_dir` bit-for-bit to the pre-commit Merkle root with zero leftover directories.

## Live Linux Measurements (50-File / 5.12 MiB C Repository, 0 GPU)
- **`tmpfs` Hardlink-CoW:** `fork` p50 = **`341.0 us`** (`p95=358.5 us`, `p99=429.3 us` — **`2,932×` faster** than 1 s container!), `write` p50 = `25.0 us`, `abort/POP` p50 = `231.1 us`, journaled SHA-256 Merkle `commit` p50 = `14,697.2 us`.
- **Btrfs `FICLONE` Reflink (`/var/tmp`, `0 B` physical data copy confirmed):** `fork` p50 = **`1,524.0 us`** (`p95=1,684.9 us` — **`656×` faster** than 1 s container!), `write` p50 = `84.5 us`, `abort/POP` p50 = `1,015.0 us`, journaled `commit` p50 = `15,928.7 us`.
- **4-Process `fork()` + `gcc` Society Patching:** `4 / 4` committed (`3` disjoint commutative merges), final merged repo builds & passes tests (`PASS`).
- **100-Episode Adversarial Multi-Process Torture:** **`100 / 100` PASS, `0` corrupted commits** (`20/20` disjoint 4-worker, `60/60` WW conflicts, `60/60` RW conflicts, `60/60` phantom directory conflicts, `20/20` live `SIGKILL` recoveries, `20/20` truncated staging rejections).
- **Compilers & Sanitizers:** Clang-21 (`79/79`, `-Wshorten-64-to-32 -Werror`, `0` warn), GCC-15 (`79/79`, `-Werror`, `0` warn), Clang-21 `ASan+UBSan+LSan` (`79/79`, `0` err / `0` leaks), Clang Static Analyzer (`0` warn), Cppcheck (`0` warn / `0` err), `0` stray temp dirs.

## SUMMARY
W3-2 (`host/llb_world_stm.h` + `tests/test_world_stm_society.c`) is committed at `3f7eaa8ced1dde0bf13a7749483bd1f29cdfbef8` on `exp/omega-w3-world-stm` with **100% of Astra Round 3A §4B blockers closed** (`79/79` checks PASS across Clang-21, GCC-15, ASan+UBSan+LSan, Clang Static Analyzer `0` warnings, Cppcheck `0` errors): `.wstm*` namespace reservation, anchored `O_NOFOLLOW` typed validation (mode-only `chmod`, symlink-vs-absent, dual-endpoint `rename`), and durable undo-journal atomic multi-file commits with `6/6` step-failure and live mid-publication `SIGKILL` bit-exact recovery.
