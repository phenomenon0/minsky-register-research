---
zoom_level: 2
parent: "[[Transactional Multi-Process Agency]]"
prerequisites:
  - "[[232-Byte Checked Proof Witnesses]]"
  - "[[Optimistic Filesystem STM]]"
children: []
sources:
  - demo
  - tx
takeaway: "A zero-pointer six-seal 2PC protocol linearizes cross-resource neural and filesystem commits at one no-replace POSIX link() into commits/<epoch>.commit, recovering bit-exactly across 44 real fork()+SIGKILL crash boundaries."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Zero-Pointer POSIX 2PC and Crash Recovery

A multi-process reasoning engine maintains six coupled mutable state planes: continuation slots, execution plans, attention KV pages, recurrent Gated DeltaNet matrices (`50,331,648 B` on Qwen3.5-9B), workspace files, and Belnap evidence registries. Committing those planes sequentially without a single linearizable decision record invites catastrophic state tearing. In the early Wave 4 integration prototype (`3db3b607`), auditing exposed two classic distributed-systems defects (`round4_final_signoff.md` §6): first, Worker 1 aborted, yet Worker 2's commit silently spliced Worker 1's `4,743,168 B` recurrent log because validation checked epoch and length without cryptographic branch ownership; second, `llb_minsky_omega_v1.h` committed filesystem edits *before* GDN and continuation updates, leaving unrecoverable split state on mid-publish failure.

![[Zero-Pointer POSIX 2PC and Crash Recovery.svg]]

*Code-walked POSIX 2PC state machine (`llb_omega_tx.h` @ `282288d2`) showing six-seal `OMPR0003` preparation, the no-replace `link()` linearization point, the `IN_DOUBT` directory-`fsync` fence, and Undo/Redo recovery across 44 `SIGKILL` runs.*

## Mechanism & Formal Model

`host/llb_omega_tx.h` (`282288d2`) eliminates caller-supplied raw pointers from commit APIs (`llb_omega_tx_publish(coord, TxHandle, &receipt)`) and implements presumed-abort Two-Phase Commit (Gray 1978; Lampson and Sturgis 1979; Mohan et al. ARIES 1992) over a content-addressed POSIX object store (`meta/objects/<sha256>`). Every transaction handle resolves through a per-boot `boot_id`, slot index, and monotonic `generation` to an owner tuple $\Omega = (\text{tx\_id}, \text{branch\_id}, \text{parent\_cont\_cid}, e_{\text{world}}, \text{base\_world\_cid}, \text{worker}, \text{lane}, \text{gen})$.

When a worker exports a `/dev/shm` GDN deferred log (`40 B` socket descriptor), the coordinator atomically writes and `fsync`s `prepared/shm_<pid>_<boot8>.list` via `.tmp` + `rename` *before* `shm_open()`, guarded by a dedicated `flock`-held `shm_<pid>_<boot8>.lock` acquired inside `world.lock` with post-`flock` `S_ISREG` and `fstat == lstat` `(st_dev, st_ino, st_nlink > 0)` verification. Upon `llb_omega_tx_seal_shm_gdn()`, the coordinator validates segment inode identity and copies the `4,743,168 B` log into an immutable private buffer so post-seal worker writes to `/dev/shm` cannot mutate committed state (TOCTOU immunity).

At `llb_omega_tx_freeze(coord, h, r)` for accepted prefix $r \in [1, M]$, the coordinator seals boundary `[r - 1]` (`next_token`, `rng_counter`, `plan_trace`) and computes six domain-separated 272-byte `TxSeal` MACs (`LLB_TX_RES_CONT`, `PLAN`, `KV`, `GDN`, `WORLD`, `EVIDENCE`, with `omega.ev_reg_res.v3` binding `problem_cid`, `delta_ev_cid`, and canonical proof registry `omega.proof_registry.v2`).

At `llb_omega_tx_prepare(coord, h)`, under `world.lock` and a non-blocking `flock` lease on `prepared/active.prepare.lock` (enforcing a **single active prepared owner**), the verifier:
1. Recomputes all six seals, live `cont_pool.slots[slot].write_ticket`, `write.base_pos`, `premise_mask`, `world.writes[].link_target`, and `prev_commit`, requiring all eight prepared-only digests to be zero in `TX_FROZEN`.
2. Evaluates `llb_gdn_def_commit_cpu()` on a private `50,331,648 B` copy of `S0` (verifying IEEE-754 finiteness across all `12,582,912` FP32 elements) and merges `LlbEvidenceStore` privately.
3. Persists immutable CAS blobs (`gdn_base`, `gdn_log`, `kv`, `merged_ev`, `registry`, `redo_fs`) — recomputing full SHA-256 on any pre-existing same-sized CAS file (`llb_tx_obj_put`) so bit-rotted CAS hits fail closed with `LLB_TX_ERR_SEAL` — stages the `200,840 B` `WorldSTM` undo journal, seals `omega.prep_objs.v2`, and atomically writes the 672-byte `LlbOmegaPrepRecord` (`magic = "OMPR0003"`).

At `llb_omega_tx_publish(coord, h, &out)`, the verifier **re-derives** `next_ev` from `merge(c->evidence_store, tx->delta)` and `gdn_after` from `commit(c->gdn_S0, tx->log[0..r-1])` (defeating even simultaneous in-memory mutation of `next_ev`/`gdn_after` and `prep_objs_seal`), applies staged workspace files, writes and `fsync`s a temporary 1,360-byte `LlbOmegaCommitRecord` (`magic = "OMCM0002"`, version 2, carrying the 408-byte `manifest_wire` and signed by `SHA256("omega.commit.v2" || bytes[0..1327])`), and crosses the **single linearizable commit point**:

$$\texttt{link}(\text{tmp\_cpath},\; \texttt{commits/}e{+}1\texttt{.commit}) = 0 \;\longrightarrow\; \texttt{unlink}(\text{tmp\_cpath}) \;\longrightarrow\; \texttt{fsync}(\texttt{commits/})$$

Unlike `rename()`, POSIX `link()` is strictly **no-replace** (`EEXIST` $\to$ `LLB_TX_ERR_CONFLICT`), making double-decision overwrite impossible. If a fault strikes *after* `link()` but *before* `fsync(commits/)` completes, the coordinator sets `c->in_doubt = 1` (`LLB_TX_ERR_IN_DOUBT`), fencing all handles until `llb_omega_tx_recover_locked()` scans the contiguous commit chain `1..E`:
- **Pre-`link()` crash ($E < \text{prep.next\_epoch}$ and dead `active.prepare.lock`):** Verifies `journal_cid` against `OMPR0003` and executes `WorldSTM` preimage **UNDO** back to authority tuple $A_e$.
- **Post-`link()` crash ($E = \text{prep.next\_epoch}$ or clean reopen):** Executes idempotent **REDO** from `commits/E.commit` and its immutable CAS objects forward to $A_{e+1}$, merging `max(disk, local)` on `work_meter.bin` and `abort_count` (failing closed with `LLB_TX_ERR_IO` on any truncated meter/state file, non-regular/FIFO orphan `.lock`, or `readdir` error).

## Empirical Measurements & Receipts

Certified on Linux across Clang 21.1.8 (`-Wshorten-64-to-32 -Werror`), GCC 15.2.1 (`-Werror`), ASan+UBSan+LSan, Valgrind, and NVCC 13.1 `sm_86` 14-header co-compilation (`c6_tx_receipt.json` schema v6, `sha256: c2d5b0bba4ab...`; `282288d2:host/llb_omega_tx.h`, `tests/test_omega_tx_e2e.c`):

End-to-end verification passed **293/293 Clang-21 checks** (`254/254` GCC-15 and ASan `--skip-btrfs`), **0 Valgrind errors** (`6,890` allocations matched `6,890` frees, `0 B` leaked), `14/14` `sm_86` kernels at `0 B` stack and `0 B` register spills, and `0` `/dev/shm` or `/var/tmp` leaks.

In the adversarial tamper matrix, cross-worker `/dev/shm` splicing failed closed (`LLB_TX_ERR_OWNERSHIP`), a true 1-bit `Hamming == 1` flip inside the `50,331,648 B` Qwen3.5-9B GDN tensor was rejected, and all `33` individual field, P0.1, forged-seal, and CAS mutations plus `6` full data-plus-seal foreign resource substitutions returned `LLB_TX_ERR_SEAL` with `0` authority mutation.

Across the 44-boundary real `fork()` + `SIGKILL` matrix, all `22` distinct fault points (`01_AFTER_PREPARE` through `22_AFTER_READY_BEFORE_ACK`, spanning 5 mid-`WorldSTM` operations, pre/post-`link`, mid-GDN, mid-KV, plus true mid-UNDO and mid-REDO `SIGKILL`) passed **22/22 on `tmpfs` and 22/22 on Btrfs** (`44/44` total), converging bit-exactly to golden authority tuples $A_e$ (boundaries `01..09`) or $A_{e+1}$ (boundaries `10..22`) and succeeding on follow-up transactions $A_{e+2}$.

## Failure Boundaries & Scope Limits

1. **Historical review provenance:** Astra Round 2E (`c6_round2e_micro_stamp.md`) withheld integrated GPU launch on two narrow orphan-reaper defects (`readdir` `errno` propagation and non-regular FIFO `.lock` handling at `llb_omega_tx.h:1115,1138`); commit `282288d2` (`c6_tx_receipt.json` v6) closed and regression-tested both (`ser-R2E-P0.2`).
2. **CPU surrogate KV & compact crash fixture:** `llb_omega_tx.h` validates transactional KV semantics using a 512-token ($\le 64\text{ B/row}$) host surrogate (full 12,288-token GPU KV residency lives in `C6-SILICON`), and the 44 `SIGKILL` runs use a compact 2-layer (`32 KiB` `S0`) GDN config for process-kill throughput while Suite 1 hashes the full `50,331,648 B` (`24 × 32 × 128 × 128` FP32) Qwen3.5-9B state (`0` GPU calls executed in `test_omega_tx_e2e`).

## Primary Sources & Evidence

- **Classical foundations:** J. Gray, *Notes on Data Base Operating Systems* (1978); B. W. Lampson and H. E. Sturgis, *Crash Recovery in a Distributed Data Storage System* (Xerox PARC 1979); C. Mohan et al., *ARIES: A Transaction Recovery Method* (ACM TODS 1992).
- **Receipts & reviews:** [`c6_tx_receipt.json`](../../receipts/c6-tx/c6_tx_receipt.json) (v6), [`SUMMARY.md`](../../receipts/c6-tx/SUMMARY.md), [`c6_round2e_micro_stamp.md`](../../astra_reviews/c6_round2e_micro_stamp.md), and [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md) (§6) (`282288d2:host/llb_omega_tx.h`, `tests/test_omega_tx_e2e.c`).

> **Up** · [[Transactional Multi-Process Agency]]
>
> **Prerequisites** · [[232-Byte Checked Proof Witnesses]], [[Optimistic Filesystem STM]]
>
> **Built From** · [[Delimited Continuations and OECP-2 Migration]], [[Optimistic Filesystem STM]]
>
> **Next** · [[Minsky-Omega Architecture Atlas]]
