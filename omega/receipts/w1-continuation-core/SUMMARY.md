# W1-B Receipt (Astra Round 3A §1 Final-Mile Remediated): Via Negativa Continuation Core, Belnap/Propagator CvRDT & `OECP-2` Distributed Merkle-KV Fabric

- **Experiment ID:** `W1-B` (Astra Round 1A + Round 1B + Round 3A §1 Remediated — **`100%` Blockers & Final-Mile Findings Closed**)
- **Worktree & Branch:** `/home/omen/worktrees/eureka-minsky-omega-qjl` (`exp/omega-w1-continuation-core-v2`)
- **Commit Lineage:** `cafba109ff045e963f2bfca802760bb9b5cffa78` -> `89877cbf72b8f1f37ecc275be57c918847b9519c` -> `a78db5ace51900e49a0262b2911a5396ec8c9751` -> `539f93ff79337d31d4718d91893fb62190be70c1` -> **`f90969ed5fa818293a28c544e095cdda924a6416`** (`f90969e`)
- **Scratch Build Path:** `/tmp/minsky-omega-build/w1-continuation-core/` (`0` build artifacts inside source worktree)
- **Structured JSON Receipt:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json` (`sha256: 6a9edb4ce368deb8be14a8d59996cb4f9f1798ac8d7549847175affbae82f469`)
- **GPU Usage:** `0` (`100%` CPU / multi-process Linux verification; deterministic synthetic KV fixtures over real `fork()`/`execv()` `AF_UNIX` & `/dev/shm` IPC)
- **Overall Verdict:** **`PASS`** (`0` compiler warnings, `0` sanitizer errors, `0` cppcheck errors, `0` failures across all 3 compiler/sanitizer tiers)

---

## 1. Compiler, Sanitizer & Exact Blob/Executable SHA-256 Gate

All nine standalone zero-CUDA C11 test executables (`test_minsky_reg`, `test_minsky_jump`, `test_oecp2_distributed` × `{Clang-21, GCC-15, Clang-21 ASan+UBSan+LSan}`) were compiled and executed against commit `f90969ed5fa818293a28c544e095cdda924a6416`:

| Compiler / Sanitizer Configuration | `test_minsky_reg` | `test_minsky_jump` | `test_oecp2_distributed` | Tier Total | Warnings / Errors |
|---|---|---|---|---:|---|
| **Clang 21.1.8** (`-O2 -std=c11 -Wall -Wextra -Werror -Wshorten-64-to-32 -pthread`) | `3,403 / 3,403` | `1,237 / 1,237` | `23,977 / 23,977` *(incl. `--receipt-json` write check)* | **`28,617 / 28,617`** | `0` warnings, `0` errors |
| **GCC 15.2.1** (`-O2 -std=c11 -Wall -Wextra -Werror -pthread`) | `3,403 / 3,403` | `1,237 / 1,237` | `23,976 / 23,976` | **`28,616 / 28,616`** | `0` warnings, `0` errors |
| **Clang 21.1.8 ASan + UBSan + LSan** (`-O2 -g -std=c11 -Wall -Wextra -Werror -Wshorten-64-to-32 -fsanitize=address,undefined -fno-sanitize-recover=all -pthread`, `detect_leaks=1`) | `3,403 / 3,403` | `1,237 / 1,237` | `23,976 / 23,976` | **`28,616 / 28,616`** | `0` warnings, `0` leaks, `0` UB (across parent + `execv` worker + `20` `execv` racers) |

### Verified Source Blob, Executable & Receipt SHA-256 Digests (`f90969ed5fa818293a28c544e095cdda924a6416`)

| Artifact | Exact SHA-256 |
|---|---|
| `host/llb_minsky_jump.h` | `fa88d4b9b9032ab44a83ccfcd40a42dace74fe4ddeee3420a01909f9bd670a10` |
| `host/llb_continuation.h` | `5bc6a12dba0856ff5b08ed7021c1d43346f625deecf25b6c2dcec3297a8c5052` |
| `host/llb_oecp2.h` | `f71dc296cd10f77cd8e0a82059e5383a9d04899a749cf27083ede27715bf8197` |
| `tests/test_minsky_jump.c` | `a67d0a767ecb7febf55440bc3c9023a122207a4d132e29fe82c998d70473aff5` |
| `tests/test_oecp2_distributed.c` | `1c9f2463614c3dfde0aedbceb2f677990fec86ce92e47103f95bf781a3670e4a` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_minsky_reg_clang` | `712f85359ed42c039b82b76d10174f3dfcdf614f7ce04053e3c444561ee0cae7` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_minsky_reg_gcc` | `9b8581a3258cb27495b714c27eab758c72c331cca0a89d6db4f97e4d25eaafe9` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_minsky_reg_asan` | `d7f61ec7bbbe461e56d5e1172fde2eb3551fcec050b7aa5b273f2399d4b855d6` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_minsky_jump_clang` | `a822add6b1b61b3acb462398ea9434a5465f61f3189888e5caa9b98f5cd026cb` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_minsky_jump_gcc` | `a2d461de5a12c4adde45b20130d4b8c62e9154eaad806bf1ee4998fb1104155d` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_minsky_jump_asan` | `d8f883ea44f7f2767e50a5c44c4011223336a91e282023cec4b396514c7733ab` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_oecp2_distributed_clang` | `5782eba31c46d0db306401a2e2c5a7e7a8734421b4e22d833f7392af981c8f6d` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_oecp2_distributed_gcc` | `4b06def16da6ed658810f5bb1c3b76c946c312aaa6c6d959e3dd381a3c967f5f` |
| `/tmp/minsky-omega-build/w1-continuation-core/test_oecp2_distributed_asan` | `b6498607d0f7637e6132319e331116a92e984f107e23914427fadf263e076230` |
| `w1_continuation_oecp2_receipt.json` | `6a9edb4ce368deb8be14a8d59996cb4f9f1798ac8d7549847175affbae82f469` |

---

## 2. Astra Round 3A §1 Final-Mile Remediations (`host/llb_oecp2.h` & `tests/test_oecp2_distributed.c`)

1. **Authenticated `PUBLISH_IF_CURRENT` Premise Binding & Monotonic Parent Inheritance (`host/llb_oecp2.h:930–949, 2266–2372`):**
   - Added `LLB_MANIFEST_FLAG_PREMISE_BOUND` (`1u << 8`), `llb_compute_bound_controller_cid()`, and `llb_bind_manifest_premises()` so manifests carrying non-zero `premise_mask` without evidence atoms cryptographically bind `(program, policy, premise_mask)` into `manifest.controller_root` before sealing.
   - Enforced `(ev.premise_mask & ~premise_mask) == 0ULL` on every incoming evidence atom, enforced `premise_mask == ev_union_mask` whenever `LLB_MANIFEST_FLAG_PREMISE_BOUND` is absent (allowing legitimate premise-free roots `premise_mask == 0, n_ev == 0` while failing closed with `OECP2_ERR_CONTRACT_MISMATCH` if `tx.branch_premise_mask = 0` spoofs an atom with `ev.premise_mask = 0x10`), and enforced monotonic parent premise inheritance `(parent_pm & ~premise_mask) == 0ULL` across committed parent-child chains.
2. **Fail-Closed Nogood Gate Before Publishing Fresh or Existing Continuations (`host/llb_oecp2.h:2365–2368`):**
   - Added `llb_ev_premises_valid(staged_ev, premise_mask)` inside `PUBLISH_IF_CURRENT` before creating or resuming `cand_ref`, rejecting any fresh or pre-existing continuation whose `premise_mask` contains a recorded nogood (or superset) with `OECP2_ERR_CONTRACT_MISMATCH`.
3. **Transactional Conflict Nogood Recording & `current_evidence_cid` Coherence (`host/llb_oecp2.h:2245–2264`):**
   - Staged stale-world conflict nogood insertion on a local `conflict_ev` copy and refreshed `node->current_evidence_cid` via `llb_compute_evidence_store_cid(&conflict_ev, &refreshed_cid)` transactionally under `node->mu`, keeping `QUERY_AUTHORITY`'s `current_evidence_cid` 100% coherent after conflicts.
4. **Zero-`malloc` Streaming `llb_compute_evidence_store_cid` (`host/llb_oecp2.h:952–1000`):**
   - Replaced the heap-allocating `void llb_compute_evidence_store_cid()` helper with an incremental FIPS 180-4 SHA-256 implementation returning checked `int` (`OECP2_OK` / `OECP2_ERR_ARG` on `NULL` or corrupted counts `> LLB_EV_MAX_NOGOODS` / `> LLB_EV_MAX_ATOMS`), verified bit-identical to buffered `"oecp2.evidence_store.v1"` digests.

---

## 3. Multi-Process `OECP-2` Benchmark Measurements (`Clang-21`)

| Benchmark Scenario | Global KV Payload | Live SWA Payload | Total KV Payload | Real `AF_UNIX` Framed Wire | Wall Latency (`Clang-21`) | SHA-256 Reconstruction |
|---|---:|---:|---:|---:|---:|---|
| **Cold 4,096-tok Dual-KV Baseline** | `80.000 MiB` (`83,886,080 B`) | `200.000 MiB` (`209,715,200 B`) | `280.000 MiB` (`293,601,280 B`) | `280.087 MiB` (`293,692,468 B`) | `911.74 ms` | `100%` bit-exact |
| **Cold 4,096-tok Folded `K=V`** | `40.000 MiB` (`41,943,040 B`) | `200.000 MiB` (`209,715,200 B`) | `240.000 MiB` (`251,658,240 B`) | `240.087 MiB` (`251,749,428 B`) | `769.46 ms` | `100%` bit-exact (`40987b45...`) |
| **Folded vs Dual-KV Reduction** | **`-50.0000%` exact payload** | `0.00%` | **`-14.2857%` (`1/7`)** | **`-49.9713%` framed glob wire / `-14.2813%` full framed wire** | — | — |
| **Warm Shared-Prefix `D=64` Child (`4,096 -> 4,160`)** | `640 KiB` delta (`4` pages) | `12.500 MiB` delta (`4` pages) | **`13.125 MiB` delta** (`240.625 MiB` live) | **`13.182 MiB` (`13,822,036 B`)** vs `240.711 MiB` cold (**`-94.5238%` framed wire cut**) | **`41.84 ms` median** *(+ `694.46 ms` post-resume `240.6 MiB` oracle audit)* | `100%` bit-exact (`9e81902a...`, `9` objects transferred) |
| **Warm `D=64` `/dev/shm` Bulk-Payload Pool** | `640 KiB` (`shm`) | `12.500 MiB` (`shm`) | `13.125 MiB` (`shm`) | **`41.97 KiB` (`42,980 B` socket control wire)** | **`43.08 ms`** | `100%` bit-exact |

---

## SUMMARY

- **Status:** **`PASS`** (`f90969ed5fa818293a28c544e095cdda924a6416` on `exp/omega-w1-continuation-core-v2`), with **100% of Astra Round 1A, Round 1B, and Round 3A §1 findings closed** and verified across `Clang-21` (`28,617/28,617`), `GCC-15` (`28,616/28,616`), `Clang-21 ASan+UBSan+LSan` (`28,616/28,616`), and `Cppcheck` (`0` warnings, `0` sanitizer errors).
- **Key Verified Metrics:** `sizeof(LlbContinuation) == 128 B`; `0 / 10,000` ABA hits; `100 / 100` (`100%`) 64-event CvRDT permutation bit-exact convergence + N-way batch antichain invariance; zero-`malloc` streaming `llb_compute_evidence_store_cid` + `PUBLISH_IF_CURRENT` premise authentication, nogood gate & conflict CID coherence verified live over `AF_UNIX`; **`94.5238%` warm `D=64` `AF_UNIX` wire reduction** in `41.84 ms` median wall; `30 / 30` (`100%`) 1-bit tamper rejection; and `10 / 10` direct-authority-verified `PUBLISH_IF_CURRENT` concurrency races.
