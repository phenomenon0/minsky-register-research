---
zoom_level: 1
parent: "[[Minsky-Omega Architecture Atlas]]"
prerequisites:
  - "[[Minsky-Omega Architecture Atlas]]"
children:
  - "[[Delimited Continuations and OECP-2 Migration]]"
  - "[[232-Byte Checked Proof Witnesses]]"
  - "[[Optimistic Filesystem STM]]"
  - "[[Zero-Pointer POSIX 2PC and Crash Recovery]]"
sources:
  - tx
  - demo
  - proof
  - stm
takeaway: "Zero-pointer single-owner 2PC seals all six neural and OS resource classes under one (boot_id, generation, slot) branch handle and commits across one atomic POSIX link()+fsync() boundary."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Transactional Multi-Process Agency

A parallel multi-agent runtime that edits code, proves subgoals, and updates GPU neural state across concurrent OS processes faces a classic distributed-systems failure mode: **torn and cross-owner publication**. If Worker 1 aborts after generating a 4,743,168 B recurrent GDN log in `/dev/shm` while Worker 2 produces a winning C11 patch in its private workspace, a naive publication API that accepts raw caller pointers can commit Worker 2's code alongside Worker 1's aborted neural state—passing every isolated checksum while silently corrupting the coupled system.

![[Transactional Multi-Process Agency.svg]]

*Six coupled state domains (continuation, plan, KV view, GDN log, WorldSTM workspace, OECP-2 evidence) sealed under one (boot_id, generation, slot) branch handle; foreign /dev/shm logs fail closed with LLB_TX_ERR_OWNERSHIP before reaching the single POSIX link()+fsync() commit gate.*

## Mechanism & Formal Model

Minsky-Omega enforces **single-owner serializable atomicity** across six heterogeneous state domains by combining four classical systems primitives (`host/llb_minsky_omega.h` umbrella, 14 headers, zero stale copies):

1. **Delimited Continuation Framing (`LlbContinuation`, 128 B; `LlbKvView`, 320 B; `LlbFrontier`, 88 B):** Suspends and migrates worker execution across processes at exact token boundaries via `OECP-2` manifests (`408 B`, [[Delimited Continuations and OECP-2 Migration]]).
2. **Content-Addressed Proof Witnesses (`232 B` `OECP-2` packets):** Transfers deterministic algebraic lemmas and counterexamples between OS workers over `AF_UNIX` sockets in 11.62 µs, merging facts lock-free in a Belnap four-valued lattice (`(support_set, refute_set)`) without copying megabyte KV caches ([[232-Byte Checked Proof Witnesses]]).
3. **Optimistic Filesystem STM (`LlbWorldStm`):** Isolates concurrent file mutations in private shadow overlays with monotonic epoch validation and conflict-triggered abort, adapting Herlihy & Moss (1993) STM to POSIX directory trees ([[Optimistic Filesystem STM]]).
4. **Zero-Pointer Single-Owner 2PC (`LlbOmegaTx`, `282288d2:host/llb_omega_tx.h`):** Replaces the flawed v1.0 prototype (`3db3b607`, where `llb_omega_stage6_atomic_commit` took raw external pointers and hashed only the first 4,096 B of the 50,331,648 B `S0` state) with a capability-sealed transaction protocol ([[Zero-Pointer POSIX 2PC and Crash Recovery]]).

The publication signature eliminates raw caller pointers completely:

```c
int llb_omega_tx_publish(LlbOmegaCoordinator *c, TxHandle h, LlbOmegaReceipt *out);
```

All six staged resources must be created through branch-owned constructors tagged with one `(boot_id, generation, slot)` tuple and domain-separated SHA-256 seals bound to `(tx_id, branch_id, world_epoch)`. During `prepare()`, the coordinator writes immutable redo blobs and an undo preimage journal under `active.prepare.lock`, re-deriving all five cached decision digests across the full 50,331,648 B `S0` state before serializing a 1,360-byte `OMCM0002` commit record (`LlbOmegaCommitRecord`). Publication crosses one linearizable POSIX commit point: `fsync(tmp)` → no-replace `link(tmp, commits/<epoch>.commit)` → `unlink(tmp)` → `fsync(commits/)`. Crashes prior to `link()` execute deterministic UNDO back to epoch $e$; crashes after `link()` execute deterministic REDO forward to $e + 1$; an interrupted directory `fsync()` latches `IN_DOUBT` and fences new transactions (`LLB_TX_ERR_IN_DOUBT`) until recovery completes.

Core ABI structures are compile-time pinned by `_Static_assert` across C11 and NVCC (`llb_omega_tx.h:51-56` and `llb_minsky_omega.h:79`): `LlbRef` (8 B), `LlbContinuation` (128 B), `Oecp2Header` (32 B), `LlbKvView` (320 B), `LlbFrontier` (88 B), `LlbExecPlan` (408 B), `LlbMonitor` (72 B), `ProofWitness_Wire` (232 B), and `LlbOmegaCommitRecord_OMCM0002` (1,360 B).

## Empirical Measurements & Receipts

Hardened v6 verification (`c6_tx_receipt.json`, commit `282288d2`, closed after Astra Round 2E micro-stamp):

- **Strict compiler & sanitizer parity:** **293/293** Clang-21 strict checks (`tmpfs` + Btrfs, 0 warnings), **254/254** GCC-15 strict, **254/254** Clang-21 ASan+UBSan+LSan (`0` leaks, `0` UB), and Valgrind `--leak-check=full`: **0 errors** across 6,890 allocations == 6,890 frees (`0 B` in use at exit).
- **Real OS crash-recovery matrix:** **44/44** real `fork() + SIGKILL` process kills across 22 distinct fault boundaries on **both `tmpfs` (22/22) and Btrfs (22/22)**, including true mid-UNDO and mid-REDO kills plus `IN_DOUBT` fencing, leaving `0` leaked `/dev/shm` entries and `0` leaked `/var/tmp` Btrfs directories.
- **Adversarial ownership & tamper proofs:** Binding Worker 1's `/dev/shm` GDN log into Worker 2 fails closed with `LLB_TX_ERR_OWNERSHIP` (`test_omega_tx_e2e.c:364`); flipping 1 bit (`Hamming == 1`) inside the full 50,331,648 B GDN state fails with `LLB_TX_ERR_SEAL`; planted FIFO/symlink `.lock` and `.list` traps fail closed with `LLB_TX_ERR_IO` without hanging (`O_NONBLOCK` + `S_ISREG` `fstat`/`lstat`).
- **Umbrella CUDA parity:** **62/62** 14-header umbrella checks across Clang-21, GCC-15, ASan/UBSan, Valgrind, and `nvcc 13.1` (`sm_86`, `-Werror all-warnings`): **14/14 `sm_86` kernels compiled with 0 B stack, 0 B spill stores, and 0 B spill loads**.
- **Regression suites:** `WorldSTM` 85/85, `MinskyJump` 1,237/1,237, `ProofDAG` 98/98 standalone + 98/98 full `OECP-2`.

## Failure Boundaries & Scope Limits

`c6_tx_receipt.json` validates multi-process OS coordination strictly on Linux CPU (`0` GPU calls): KV validation uses a 512-token ($\le 64\text{ B/row}$) synthetic surrogate while full 12,288-context Gemma-4 GPU KV residency lives in the silicon engine (`exp/omega-c6-silicon`). The 44 `SIGKILL` crash boundaries use a compact 2-layer 32 KiB `S0` fixture for fast process-kill iteration while Suite 1 hashes the full 50,331,648 B `Qwen3.5-9B` state. Finally, `SIGKILL` establishes OS-level crash atomicity on `tmpfs` and Btrfs, not physical power-fail NVMe disk durability (which requires hardware write-barrier/FUA testing).

## Primary Sources & Evidence

- Hardened 2PC receipt & Round 2E closure: [`c6_tx_receipt.json`](../../receipts/c6-tx/c6_tx_receipt.json), [`SUMMARY.md`](../../receipts/c6-tx/SUMMARY.md), [`c6_round2e_micro_stamp.md`](../../astra_reviews/c6_round2e_micro_stamp.md) (`282288d2:host/llb_omega_tx.h`, `tests/test_omega_tx_e2e.c`)
- Original v1.0 cross-owner splicing audit: [`w4_unified_e2e_receipt.json`](../../receipts/w4-unified-engine/w4_unified_e2e_receipt.json) (`3db3b607`), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md)

## Zoom in

- [[Delimited Continuations and OECP-2 Migration]]
- [[232-Byte Checked Proof Witnesses]]
- [[Optimistic Filesystem STM]]
- [[Zero-Pointer POSIX 2PC and Crash Recovery]]

> **Up** · [[Minsky-Omega Architecture Atlas]]
> **Prerequisites** · [[Minsky-Omega Architecture Atlas]]
> **Built From** · [[Delimited Continuations and OECP-2 Migration]], [[Zero-Pointer POSIX 2PC and Crash Recovery]]
> **Next** · [[Delimited Continuations and OECP-2 Migration]]
