---
zoom_level: 2
parent: "[[Publish changes from one worker]]"
prerequisites:
  - "[[Resume at the first unread token]]"
children: []
sources:
  - files
takeaway: "A worker must check whether the files it relied on have changed before publishing its edits."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Keep file edits private until they agree

What happens when two parallel branches edit files in the same repository, or when Worker A updates a header that Worker B already read before compiling its own patch? Rewinding a model's token cache leaves half-written files behind unless filesystem edits stay isolated until commit validation succeeds.

![[Keep file edits private until they agree.svg]]

*Two copy-on-write sheets fan out from one locked base spine: Worker A's clean write joins epoch 2, while Worker B's disjoint write is blocked because a file in its read set changed underneath it.*

## Worked example

`llb_world_stm.h` isolates each branch inside a private copy-on-write directory view while recording SHA-256 preimage digests for every file read, directory listing, and staged write. On a 50-file, 5 MiB workspace, forking a private view took 341.02 µs median on `tmpfs` hardlinks (24.97 µs median write, 231.11 µs abort, 14,697.24 µs commit) and 1,523.96 µs median on Btrfs `FICLONE` reflinks (84.51 µs write, 1,015.01 µs abort, 15,928.68 µs commit).

Before publishing, the coordinator acquires `world.lock` and verifies that every recorded read hash and directory snapshot still matches the current committed workspace. In a four-process `fork()` plus `gcc` test, four workers editing disjoint source files all committed cleanly — 1 fast commit followed by 3 commutative merges — and the resulting C program compiled and passed its test. Across 100 adversarial torture episodes, all 60 write-write, 60 read-write, and 60 phantom-directory races aborted cleanly with 0 corrupted commits, and all 6 reserved `.wstm` path probes were rejected.

## Where it breaks

Writing different files is not enough to merge safely: if Worker B read a shared header that Worker A modified first, Worker B fails read-set validation (`LLB_WSTM_ABORT_RW_CONFLICT`) and must re-run from the updated epoch. Unprivileged `overlayfs` failed on this Linux host (`EPERM`, `errno=1`), requiring user-space hardlink or `FICLONE` staging, and `SIGKILL` tests establish process-crash recovery rather than physical power-loss durability.

## Evidence

- Linux copy-on-write workspace receipt: [`w3_world_stm_receipt.json`](../../receipts/w3-world-stm/w3_world_stm_receipt.json) (`3f7eaa8c:tests/test_world_stm_society.c`, `8cc5f3bc:host/llb_world_stm.h`)

> **Up** · [[Publish changes from one worker]]
> **Prerequisites** · [[Resume at the first unread token]]
> **Built From** · [[How to combine conflicting reports]]
> **Next** · [[Recover a decision after a crash]]
