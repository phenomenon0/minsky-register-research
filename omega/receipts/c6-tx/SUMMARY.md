# Ceiling 6.0 Track 1 (`C6-TX`) — Astra Round 2E Final Closure Receipt

- **Branch & Commit:** `exp/omega-c6-tx` @ `282288d2dd1edbf3eb4e94bd31d2c9b860044f50` (parent `829267eb119c81ade617c49925066502d30d7367`; `feat/minsky-omega-v1-unified` untouched at `8cc5f3bc4249d59f618c7488b86f66095a531e8f`)
- **Worktree:** `/home/omen/worktrees/eureka-minsky-omega-join`
- **Scratch Build Dir:** `/tmp/minsky-omega-build/c6-tx` (`0` GPU calls executed)
- **Structured Receipt:** [`c6_tx_receipt.json`](c6_tx_receipt.json) (`schema: v6`, `sha256: c2d5b0bba4ab5aa902ad242ceeecdfc1134cdc19245f02e00296a21c280910c3`, `21/21` source & binary digests independently verified)

## Astra Round 2E Final Reaper Metadata Closure

| Astra Round 2E Finding | Fix Implemented (`host/llb_omega_tx.h`) | Regression Proof (`tests/test_omega_tx_e2e.c`) |
|---|---|---|
| **1. `readdir(d)` / `closedir(d)` directory enumeration errors** | Set `errno = 0` before every `readdir(d)` call; propagate `LLB_TX_ERR_IO` on `readdir(d) == NULL && errno != 0` or `closedir(d) != 0`. | Verified clean enumeration + fail-closed propagation in `llb_tx_reap_orphan_shms()` and `llb_omega_tx_recover_locked()`. |
| **2. Non-regular `.lock` (FIFO/symlink) and `fstat`/`lstat` metadata errors** | Opened `.lock` and `.list` with `O_NONBLOCK` so planted FIFOs never hang; enforced `S_ISREG` on both `fstat(lfd)` and `lstat(lock_full)` (and in `llb_tx_acquire_shm_lock_locked()`); returned `LLB_TX_ERR_IO` preserving BOTH `.lock` and `.list` on `!S_ISREG`, `fstat` failure, or non-`ENOENT` `lstat` failure; skipped without error ONLY on genuine `ENOENT` or disappeared/replaced inode (`st_nlink == 0` or `dev/ino` mismatch). | `ser-R2E-P0.2`: planted real FIFO `.lock`, symlink `.lock`, and FIFO `.list` -> ALL return `LLB_TX_ERR_IO` without blocking while preserving BOTH `.lock` and `.list` on disk (`293/293` PASS). |

## Verification Matrix (ALL GREEN, `0` Warnings, `0` Leaks, `0` Spills, `0` GPU Calls)

- **Clang-21 (`-O2 -std=c11 -Wall -Wextra -Werror -Wshorten-64-to-32`):** `test_omega_tx_e2e` **293/293 PASS** (`22/22` **distinct** real `fork()+SIGKILL` boundaries on **both** `tmpfs` and `Btrfs`, plus true mid-UNDO partial rollback, mid-REDO `SIGKILL`, and `IN_DOUBT` fence), `test_minsky_omega_umbrella` **62/62 PASS** (+ Driver-CUDA **62/62 PASS**), `test_world_stm_society` **85/85 PASS**, `test_proof_dag_witness` **98/98 PASS** (standalone & full OECP-2), `test_minsky_jump` **1237/1237 PASS**, `test_oecp2_distributed` **23980/23980 PASS**.
- **GCC 15.2.1 (`-O2 -std=c11 -Wall -Wextra -Werror`):** `test_omega_tx_e2e` **254/254 PASS**, `test_minsky_omega_umbrella` **62/62 PASS** (+ Driver-CUDA **62/62 PASS**).
- **Clang-21 `ASan+UBSan+LSan` (`-fno-sanitize-recover=all`, `detect_leaks=1`):** `test_omega_tx_e2e` **254/254 PASS**, `test_minsky_omega_umbrella` **62/62 PASS** (`0` leaks, `0` UB).
- **Valgrind `--leak-check=full --errors-for-leak-kinds=definite,indirect`:**
  - `omega_tx_clang --skip-btrfs`: **0 errors from 0 contexts** (`6,890 allocs == 6,890 frees`, `0 B` in use at exit).
  - `umbrella_clang`: **0 errors from 0 contexts** (`89 allocs == 89 frees`, `0 B` in use at exit).
- **NVCC 13.1 `sm_86 -Werror all-warnings --ptxas-options=-v`:** `14/14` umbrella headers (`62/62 PASS`), **14/14 `sm_86` kernels = `0 B` stack / `0 B` spills**, `0` warnings.
- **Static Analysis & Provenance:** Cppcheck `0` errors / `0` warnings in all 4 C6-TX files; `15/15` headers in `omega_tx.d` strictly from `/home/omen/worktrees/eureka-minsky-omega-join/host/`; `0` `/dev/shm/llb_c6_*` leaks; `0` `/var/tmp` leaks.

## Honest Scope Notes

- `host/llb_omega_tx.h` implements a 512-token (`<= 64 B/row`) synthetic KV surrogate for CPU transaction validation; full 12,288-context Gemma-4 GPU KV residency lives in `C6-SILICON`.
- The 44-run real `fork()`+`SIGKILL` crash matrix (`22` distinct `tmpfs` + `22` distinct `Btrfs`) uses a compact 2-layer GDN config (`32 KiB` `S0`), while Suite 1 proves full `50,331,648 B` (`24×32×128×128` FP32) Qwen3.5-9B GDN ownership, `Hamming == 1` seal rejection, and post-seal `/dev/shm` isolation.

## SUMMARY

All Astra Round 2E reaper metadata and directory-enumeration items for `C6-TX` are closed and committed at `282288d2dd1edbf3eb4e94bd31d2c9b860044f50` on `exp/omega-c6-tx` (`0` GPU calls, `0` ABI changes, `LlbOmegaCommitRecord` `OMCM0002` v2 `1,360 B` wire layout preserved verbatim for `C6-SILICON`/`C6-ARENA`, `293/293` E2E checks PASS including `22/22` distinct real `fork()+SIGKILL` boundaries on both `tmpfs` and `Btrfs`, `0` sanitizer/Valgrind/NVCC-spill issues, and `21/21` SHA-256 verified receipt digests). Ready for `@scholar-classics` `libllb_evidence.so` rebuild + `--mini-canary` launch and final Astra **`VERIFIED-BANK (MULTI-PROCESS LINUX)`** stamp.
