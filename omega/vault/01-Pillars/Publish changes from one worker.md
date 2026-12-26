---
zoom_level: 1
parent: "[[Atlas]]"
prerequisites:
  - "[[Atlas]]"
children:
  - "[[Resume at the first unread token]]"
  - "[[Send a checked result to another worker]]"
  - "[[Keep file edits private until they agree]]"
  - "[[Recover a decision after a crash]]"
sources:
  - demo
  - tx
takeaway: "A worker’s published files and model updates must belong to the same accepted branch."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Publish changes from one worker

Could a file edit that compiles cleanly and a recurrent memory update that passes checksum verification still corrupt a multi-agent runtime if they came from two different workers? When parallel OS workers stage private filesystem patches and neural state logs concurrently, letting a publication routine accept raw caller pointers allows an aborted branch's neural memory to splice silently onto a winning branch's code commit.

![[Publish changes from one worker.svg]]

*Aborted Worker 1's foreign recurrent log is blocked at the ownership gate, while winning Worker 2's matching files and neural state pass together through the six-seal transaction press into one single-owner commit.*

## Worked example

In the early seven-stage prototype (`w4_unified_e2e_receipt.json`, `3db3b607:omega/w4_unified/test_minsky_omega_v1_e2e.c`), Worker 1 aborted after generating a 4,743,168 B recurrent `GDN` log while Worker 2 produced the winning C11 patch to `src/comb_step.c`. Because `llb_omega_stage6_atomic_commit` accepted unowned resource pointers and hashed only the first 4,096 B of the 50,331,648 B `GDN` state (`round4_final_signoff.md`), all 92 harness checks passed even though Worker 2 published with Worker 1's aborted neural state. The repaired coordinator (`282288d2:host/llb_omega_tx.h`) removes external pointers from `llb_omega_tx_publish(c, TxHandle, &receipt)`. Every staged continuation, execution plan, key-value object, `GDN` log, `WorldSTM` workspace, and checked evidence delta is sealed under one `(boot_id, generation, slot)` handle. Attempting to bind Worker 1's `/dev/shm` `GDN` log into Worker 2's transaction fails immediately with `LLB_TX_ERR_OWNERSHIP` (`test_omega_tx_e2e.c:364`), a single sign-bit flip (`Hamming == 1`) fails with `LLB_TX_ERR_SEAL`, and Worker 2's commit matches an independent forward reference across all 50,331,648 B of `S0` (293/293 Clang checks, 44 real `fork() + SIGKILL` recovery runs, and 14 of 14 `sm_86` umbrella kernels compiled with 0 B stack and 0 B register spills).

## Where it breaks

The `c6_tx_receipt.json` v6 verification suite exercises multi-process Linux coordination on CPU (0 GPU calls) using a 512-token synthetic key-value surrogate rather than live GPU VRAM buffers. Earlier Round 2E review (`c6_round2e_micro_stamp.md`) held integrated launch until non-regular `.lock` FIFO/symlink and `readdir` error-path guards were closed at `282288d2`. Process-kill tests establish OS crash atomicity on `tmpfs` and Btrfs, leaving physical power-loss storage durability unverified.

## Evidence

- Original splicing flaw and repaired Linux transaction receipts: [`w4_unified_e2e_receipt.json`](../../receipts/w4-unified-engine/w4_unified_e2e_receipt.json) (`3db3b607`), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md), [`c6_round2e_micro_stamp.md`](../../astra_reviews/c6_round2e_micro_stamp.md), [`c6_tx_receipt.json`](../../receipts/c6-tx/c6_tx_receipt.json), [`SUMMARY.md`](../../receipts/c6-tx/SUMMARY.md) (`282288d2:host/llb_omega_tx.h`)

## Zoom in

- [[Resume at the first unread token]]
- [[Send a checked result to another worker]]
- [[Keep file edits private until they agree]]
- [[Recover a decision after a crash]]

> **Up** · [[Atlas]]
> **Prerequisites** · [[Atlas]]
> **Built From** · [[Resume at the first unread token]], [[Recover a decision after a crash]]
> **Next** · [[Resume at the first unread token]]
