---
zoom_level: 2
parent: "[[Transactional Multi-Process Agency]]"
prerequisites:
  - "[[Delimited Continuations and OECP-2 Migration]]"
children: []
sources:
  - files
takeaway: "Copy-on-write Linux staging views (tmpfs hardlinks and Btrfs FICLONE) paired with anchored O_NOFOLLOW typed read-set validation and a 200,840-byte undo preimage journal eliminate KV-vs-filesystem state splits."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Optimistic Filesystem STM

Tool-using reasoning agents suffer a severe **KV-versus-environment state split** whenever speculative branches mutate a shared working tree: rewinding a losing branch's KV pointer takes microseconds on GPU, yet partial source edits, deleted files, or build artifacts left in the directory tree corrupt sibling workers and violate serializability. Spinning up full container images per branch adds hundreds of milliseconds to seconds of fork overhead, whereas unprivileged Linux `overlayfs` mounts routinely fail inside standard non-root sandboxes (`EPERM`, `errno = 1`).

![[Optimistic Filesystem STM.svg]]

*Kung-Robinson optimistic filesystem STM (`llb_world_stm.h`) combining `FICLONE`/hardlink copy-on-write staging, anchored `O_NOFOLLOW` typed read-set validation under `world.lock`, and durable `WSTMJNL1` undo preimage journaling.*

## Mechanism & Formal Model

`host/llb_world_stm.h` implements Herlihy and Moss transactional memory semantics (1993) over POSIX directory trees using Kung and Robinson's three-phase optimistic concurrency control (Read/Stage $\to$ Validate $\to$ Write, 1981) and `RevGuard`-style version-bound Compare-And-Swap contracts (`arXiv:2611.40161`). Authoritative state is anchored by a 120-byte `LlbWorldStateDisk` (`magic = "WSTMST02"`, `world_epoch`, `commit_fast_count`, `commit_merged_count`, `abort_count`, and 32-byte `world_cid`) computed via a canonical sorted recursive Merkle hash (`"WSTM_MERKLE_V2\0"`):

$$H_{\text{dir}}(D) = \operatorname{SHA256}\!\left(\texttt{"WSTM\_MERKLE\_V2\textbackslash0"} \,\Big\|\, \mathop{\Big\|}_{e \in \operatorname{sort}(D \setminus \texttt{.wstm*})} \big(\tau_e \,\|\, \text{name}_e\texttt{\textbackslash0} \,\|\, m_e \,\|\, s_e \,\|\, h_e\big)\right)$$

where $\tau_e \in \{\texttt{'F'}, \texttt{'D'}, \texttt{'L'}\}$ encodes entry type, $m_e = \text{st\_mode} \mathbin{\&} \texttt{07777}$ (`0777` for symlinks), $s_e$ is byte length, and $h_e$ is file content SHA-256, recursive child Merkle digest, or `readlinkat` target SHA-256. Every path component starting with `.wstm` is strictly reserved (`llb_wstm_safe_relpath`), and all directory walks use component-by-component `openat(..., O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)` (`llb_wstm_resolve_parent_at`) so planted intermediate symlinks fail closed with `ELOOP` rather than escaping the workspace root.

At `llb_wstm_fork()`, the runtime probes Btrfs/XFS extent cloning `ioctl(dst_fd, FICLONE, src_fd)` ($O(\text{inodes})$ metadata, `0 B` physical block copy) and falls back automatically to `tmpfs` hardlink staging. To prevent writes or `chmod` calls on a staged hardlink from bleeding back into the shared base inode, every staged mutation executes **break-on-write** (`llb_wstm_write_file_atomic_in_dfd`): it creates an exclusive `.wstm.tmp.<pid>.<seq>` file (`O_CREAT | O_EXCL | O_NOFOLLOW`), writes payload bytes, applies explicit `fchmod` and `fsync`, atomically `renameat`s over the staged leaf, and `fsync`s the parent directory descriptor.

Each transaction $T$ records up to 256 typed read-set entries (`LlbWstmReadEntry`, `312 B` each: path, expected `entry_type`, `mode`, `size`, and 32-byte digest — including directory-listing hashes to catch phantom file insertions) and up to 256 write-set operations (`LlbWstmWriteEntry`, `616 B`: `WRITE_FILE`, `DELETE_FILE`, `SYMLINK`). Under `flock(world.lock, LOCK_EX)`, `llb_wstm_prepare_locked()` evaluates two serializability cases against current epoch $e_{\text{now}}$:

1. **Fast path ($e_{\text{base}} = e_{\text{now}}$):** Zero intervening commits occurred; validation reduces to verifying staged blob integrity (`LLB_WSTM_COMMIT_FAST`).
2. **Commutative merge path ($e_{\text{base}} < e_{\text{now}}$):** For every write $w \in W_T$, its current live tuple must still match $T$'s base snapshot (else `LLB_WSTM_ABORT_WW_CONFLICT`), and for every read $r \in R_T$, its current live tuple must match $r$'s recorded `(type, mode, size, sha256)` (else `LLB_WSTM_ABORT_RW_CONFLICT` or `LLB_WSTM_ABORT_PHANTOM_DIR` on directory scan drift). When an abort triggers, the transaction's `premise_mask` can be recorded directly as a Belnap/DDB nogood.

Before touching `base_dir`, `prepare` saves verbatim preimage blobs of every target path into `meta/journal/` and `fsync`s a 200,840-byte `LlbWstmJournalDisk` (`magic = "WSTMJNL1"`). If `SIGKILL` or an I/O fault strikes mid-apply across a multi-file write set, the next lock acquisition executes `llb_wstm_journal_rollback_locked()`, restoring every preimage and deleting newly created directories in reverse depth order until `llb_wstm_merkle_dir(base_dir)` matches `prev_state.world_cid` bit-for-bit.

## Empirical Measurements & Receipts

Benchmarked on Linux kernel 6.x across both `tmpfs` and loop-mounted Btrfs filesystems (`w3_world_stm_receipt.json` `79/79` standalone + `c6_tx_receipt.json` `85/85` integrated checks, `0` Clang Static Analyzer, ASan/UBSan/LSan, or Valgrind errors; `3f7eaa8c:tests/test_world_stm_society.c`, `8cc5f3bc:host/llb_world_stm.h:1056-1520`):

| Filesystem & CoW Mode (50 files, 5 MiB repo) | Fork `p50` (`p95`) | Staged Write `p50` | Abort `p50` | Commit `p50` | Speedup vs. 1,000 ms Container |
|---|---:|---:|---:|---:|---:|
| **`tmpfs` Hardlink-CoW** | **341.02 µs** (`358.48 µs`) | `24.97 µs` | `231.11 µs` | `14,697.24 µs` | `2,932.4×` |
| **Btrfs `FICLONE` Reflink** | **1,523.96 µs** (`1,684.85 µs`) | `84.51 µs` | `1,015.01 µs` | `15,928.68 µs` | `656.2×` |

- **4-process `fork()` + `gcc` society:** Four concurrent OS worker processes editing disjoint C translation units from the same base epoch all committed (`1` fast commit + `3` commutative merges), producing a valid multi-file binary that compiled under `gcc` and passed execution.
- **100-episode adversarial fault & race torture:** Across 100 randomized concurrent episodes (`20` disjoint 4-worker merges, `60` write-write races, `60` read-write races, `60` phantom-directory insertions, `20` mid-publish `SIGKILL` crashes, `20` corrupted staging probes), **100/100 episodes preserved exact Merkle invariants with `0` corrupted commits**, `6/6` `.wstm` namespace spoofs rejected, and `6/6` multi-file partial-apply rollbacks restored bit-exact base digests.

## Failure Boundaries & Scope Limits

1. **Read-write conflicts abort disjoint writers:** Disjoint write sets ($W_A \cap W_B = \varnothing$) are necessary but *not* sufficient for `COMMIT_MERGED`: if branch $B$ read a shared header `common.h` ($r \in R_B$) that branch $A$ modified ($w \in W_A$), $B$ must abort (`LLB_WSTM_ABORT_RW_CONFLICT`) because its compiled output depended on stale declarations.
2. **Coordinated-mode lock refusal:** Standalone `llb_wstm_open_or_init()` explicitly refuses to open a workspace marked `coordinated_mode = 1` so external tools cannot bypass [[Zero-Pointer POSIX 2PC and Crash Recovery]].
3. **Host crash vs. physical power-loss scope:** Rootless `overlayfs` was empirically falsified on the host (`overlayfs_errno = 1`), and while all writes use `fsync` on files and parent directories, fault injection used real OS `SIGKILL` and deterministic step errors rather than hardware power-cut testing across disk controller write caches.

## Primary Sources & Evidence

- **Classical & frontier foundations:** H. T. Kung and J. T. Robinson, *On Optimistic Methods for Concurrency Control* (ACM TODS 1981); M. Herlihy and J. E. B. Moss, *Transactional Memory: Architectural Support for Lock-Free Data Structures* (ISCA 1993); J. Chen et al., *RevGuard: Transactional, Version-Bound Contracts for LLM Document Editing* (`arXiv:2611.40161`, 2026); A. Khan et al., *BranchMem* (`arXiv:2612.35121`, 2026) — [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§3.3) and [`frontier_arxiv_twitter.md`](../../dossiers/frontier_arxiv_twitter.md) (§5.2).
- **Receipts & implementation:** [`w3_world_stm_receipt.json`](../../receipts/w3-world-stm/w3_world_stm_receipt.json) and [`c6_tx_receipt.json`](../../receipts/c6-tx/c6_tx_receipt.json) (`8cc5f3bc:host/llb_world_stm.h`, `3f7eaa8c:tests/test_world_stm_society.c`).

> **Up** · [[Transactional Multi-Process Agency]]
>
> **Prerequisites** · [[Delimited Continuations and OECP-2 Migration]]
>
> **Built From** · [[Belnap Four-Valued Lattice, Propagators and CRDTs]]
>
> **Next** · [[Zero-Pointer POSIX 2PC and Crash Recovery]]
