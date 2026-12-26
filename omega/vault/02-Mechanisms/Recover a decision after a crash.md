---
zoom_level: 2
parent: "[[Publish changes from one worker]]"
prerequisites:
  - "[[Send a checked result to another worker]]"
  - "[[Keep file edits private until they agree]]"
children: []
sources:
  - demo
  - tx
takeaway: "On restart the commit record tells the coordinator whether to undo work or finish it."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Recover a decision after a crash

If a process dies halfway through publishing a winning branch, should recovery roll the workspace back or push the remaining neural updates forward? Updating files, key-value pages, recurrent memory, continuations, and evidence sequentially without a single decision record leaves split state on a crash — and in the early seven-stage prototype, even allowed an aborted worker's recurrent log to accompany another worker's commit.

![[Recover a decision after a crash.svg]]

*A synchronized temporary record becomes authoritative at one no-replace `link()` into `commits/`: crashes before `link()` undo staged edits, crashes after `link()` replay immutable objects, and an unsynchronized directory latches `IN_DOUBT`.*

## Worked example

`llb_omega_tx.h` (`282288d2`) closes both gaps. Every prepared resource carries a domain-separated SHA-256 seal bound to `(tx_id, branch_id, world_epoch)`, and all five cached decision digests are re-derived before publication; trying to seal Worker 1's `/dev/shm` recurrent log into Worker 2 fails closed with `LLB_TX_ERR_OWNERSHIP`.

During `prepare()`, the coordinator writes immutable redo objects and an undo preimage journal under `active.prepare.lock`. At `publish()`, it writes and synchronizes a 1,360 B temporary record, then crosses one linearizable commit point via a no-replace `link()` into `commits/<epoch>.commit`, `unlink()` of the temporary path, and `fsync()` on `commits/` (several fault enum constants still keep the historical word `RENAME`). Across 22 distinct `fork()` plus `SIGKILL` boundaries on both `tmpfs` and Btrfs (22 × 2 = 44 process-kill runs, 293/293 Clang checks, 0 Valgrind leaks across 6,890 allocations, and 14/14 `sm_86` umbrella kernels with 0 B spills), every kill before `link()` rolled back bit-exactly to the prior epoch, every kill after `link()` replayed to the next epoch, and an interrupted directory `fsync()` fenced new transactions with `LLB_TX_ERR_IN_DOUBT` until recovery ran.

## Where it breaks

The Round 2E review (`c6_round2e_micro_stamp.md`) held integrated launch on orphan `.lock` regular-file checks and `readdir()` error propagation; commit `282288d2` (receipt v6) closed both with FIFO and symlink regression probes. Even so, all 293 checks run on Linux CPU (0 GPU calls) using a 512-token synthetic KV surrogate and a 32 KiB 2-layer GDN crash fixture, while Suite 1 hashes the full 50,331,648 B Qwen3.5-9B state.

## Evidence

- Hardened transaction receipt and summary: [`c6_tx_receipt.json`](../../receipts/c6-tx/c6_tx_receipt.json) and [`SUMMARY.md`](../../receipts/c6-tx/SUMMARY.md) (`282288d2:host/llb_omega_tx.h`, `tests/test_omega_tx_e2e.c`)
- Historical prototypes and audits: [`w4_unified_e2e_receipt.json`](../../receipts/w4-unified-engine/w4_unified_e2e_receipt.json), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md), and [`c6_round2e_micro_stamp.md`](../../astra_reviews/c6_round2e_micro_stamp.md)

> **Up** · [[Publish changes from one worker]]
> **Prerequisites** · [[Send a checked result to another worker]], [[Keep file edits private until they agree]]
> **Built From** · [[Resume at the first unread token]], [[Keep file edits private until they agree]]
> **Next** · [[Atlas]]
