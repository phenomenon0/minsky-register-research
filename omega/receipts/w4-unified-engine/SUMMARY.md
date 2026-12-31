# Wave 4 Receipt (Round 3A Hardened Sync) — Unified Minsky-Omega v1.0 4-Primitive Integration Engine (`exp/omega-w4-unified-engine`)

- **Branch:** `exp/omega-w4-unified-engine` (inside `/home/omen/worktrees/minsky-omega-lab-w3`; all binaries & scratch workspaces strictly inside `/tmp/minsky-omega-build/w4-unified-engine/`).
- **Receipt JSON:** `omega/receipts/w4-unified-engine/w4_unified_e2e_receipt.json`
- **GPU Usage:** `0` GPU calls / `0` GPU FLOPs.

---

## 1. Synced to All 5 Final Astra Round 3A Hardened Commits (`0` Collisions)

`omega/w4_unified/llb_minsky_omega_v1.h` and `omega/w4_unified/test_minsky_omega_v1_e2e.c` directly co-compile all seven final Round-3A-hardened C11 headers in a **single C11 translation unit** with **`0` symbol, typedef, or macro collisions**:

| Subsystem | Final Hardened Commit | Pinned Header(s) & Exact Blob SHA-256 | Live Round-3A Hardened Invariant Exercised |
|---|---|---|---|
| **1. Continuation, Belnap CvRDT & `OECP-2`** | `f90969ed` (`W1-B`) | `llb_continuation.h` (`5bc6a12d...`), `llb_oecp2.h` (`f71dc296...`) | `LLB_MANIFEST_FLAG_PREMISE_BOUND` (`llb_bind_manifest_premises`), spoofed `branch_premise_mask = 0x0` rejected (`OECP2_ERR_CONTRACT_MISMATCH`), zero-`malloc` streaming `llb_compute_evidence_store_cid` |
| **2. Deferred GDN State Commitment** | `82d2f95` (`W3-PI`) | `llb_qwen_gdn_deferred.h` (`79de2c01...`) | `48.00 MiB` `24L × 32H × 128²` `S0` (`0 B` pre-commit write, `memcmp == 0` @ `r=5`) + **true 1-bit XOR (`^= 1u`, Hamming == 1) negative control** caught |
| **3. Unified `LlbExecPlan`, Inv-Q-Rot & `Hogwild!`** | `5e4b665` (`W3-PII`) | `llb_kv_view.h` (`8aa45d05...`), `llb_gemma4_join_hogwild.h` (`a62009b5...`) | `408 B` `LlbExecPlan`, `0 B` SWA key writes across concurrent `Delta=+16/+48` views, **ring-wrap prefix-alias guard** (`llb_hogwild_init(64, 4, 672, 2047) == -1`) |
| **4. Linux CoW Workspace STM** | `3f7eaa8c` (`W3-2`) | `llb_world_stm.h` (`080ebdd4...`) | Anchored `O_NOFOLLOW` typed entries, **`.wstm` / `.wstm.*` reserved namespace rejection**, **durable pre-image undo journal** rolling back file #1 bit-for-bit on step-2 mid-publish failure |
| **5. Backward Proof DAG & `232 B` Witnesses** | `f32a63b` (`W3-PIII`) | `llb_proof_dag.h` (`466a0a1e...`) | Explicit `LLB_PDAG_COST_OPTIMAL` status, UB-free checked 128-bit arithmetic, **independent `expected_oracle_claim == 1337`** rejecting self-consistent `9999` piecewise patch |

---

## 2. Live 7-Stage Astra §12.4 Multi-Process Execution Cycle Proof (`92/92` Checks PASS)

| Stage (Astra §12.4) | Live Multi-Process Execution & Measured Receipt | Status |
|---|---|---|
| **1. Reserve** | Rejects ring-wrap prefix alias (`64 + 4*672 = 2752 > 2048`), forks sealed `128 B` `LlbContinuation`s, compiles `408 B` `LlbExecPlan`, and forks isolated CoW workspaces in **`223.36 us` / `141.11 us` / `117.16 us`**. | **PASS** |
| **2. Execute** | Runs **3 concurrent `fork()` OS workers** over `AF_UNIX`: Worker 1 runs `M=8` speculative GDN steps on `48.00 MiB` `S0` (`0 B` `S0` mutation!) + `232 B` recurrence witness; Worker 2 emits `232 B` counterexample refutation + builds/tests C11 fix inside CoW branch (`0 B` base mutation!) + `232 B` patch witness; Worker 3 stages stale conflict + `10` fake `print(x)` & tampered `232 B` frames. | **PASS** |
| **3. Interrupt** | Low-margin trigger (`0.042` at `t=5`) executes read-only B-Brain probe via **Inverse Query Rotation** across 2 concurrent shifted views (`Delta=+16` err **`4.29e-6`**, `Delta=+48` err **`3.62e-6`**, **`0 B` SWA key writes**) + `Portal` 1-bit mask muting Worker 3's `16` tokens (`r = 5` accepted). | **PASS** |
| **4. Propagate** | Rejects `10/10` fake `print(x)` & tampered frames + rejects piecewise `9999 != 1337` oracle-spoof patch; refutes `777` (`CONFLICTED -> NO_WINNER`) + DDB Nogood `0x1` (`llb_ev_find_valid_ancestor` -> root, preserving `0x2`); `LLB_PDAG_COST_OPTIMAL` trajectory **`1,700 -> 6,500 -> 1,500 (-76.92%) -> 300 (-95.38%)`**. | **PASS** |
| **5. Select** | Single C11 `LlbEvidenceStore` selects verified `1337`; monotonic `LlbWorkMeter` retains **`840` GPU tokens** (including aborted Worker 3's `544` tokens + `2` rollbacks). | **PASS** |
| **6. Publish (`LlbCommit`)** | `48.00 MiB` GDN `r=5` commit **`memcmp == 0`** (+ 1-bit XOR `Hamming == 1` neg control caught); Worker 2 CoW `FAST` commit (`ep 1->2`), `W_1`-based disjoint doc `MERGED` (`ep 2->3`, `pos=39`), stale Worker 3 `WW_CONFLICT` abort (`Nogood 0x4`), `.wstm*` rejected, **step-2 failure injection rolled back file #1 via undo journal restoring `W_3` Merkle root bit-for-bit**, post-commit `base/` C11 build+test PASS. | **PASS** |
| **7. Migrate on Demand** | Routine collaboration transferred **`0 B` KV** (`696 B` witnesses). On-demand 4th `fork()` `Oecp2NodeState` daemon deduplicates `4` warm prefix pages, streams `3` delta objects (`3,446,214 B`), verifies **SHA-256 bit-exact reconstruction**, **rejects spoofed `0x0` premise against `LLB_MANIFEST_FLAG_PREMISE_BOUND` (`0x2`)**, publishes `(W_3, man_cid, evidence_root)`, survives `RELEASE` (`world_committed_pin`), and resumes at `pos=48, next_token=1337`. | **PASS** |

---

## 3. Compiler, Sanitizer & Static Analysis Gate

- **Clang-21 (`clang 21.1.8 -std=c11 -O2 -g -Wall -Wextra -Werror -Wshorten-64-to-32`):** **PASS (`0` warnings, `92/92` checks)**
- **GCC-15 (`gcc 15.2.1 -std=c11 -O2 -g -Wall -Wextra -Werror`):** **PASS (`0` warnings, `92/92` checks)**
- **Clang-21 `ASan + UBSan + LSan` (`-fsanitize=address,undefined -fno-sanitize-recover=all`, `detect_leaks=1`):** **PASS (`0` errors, `0` leaks)**
- **`Valgrind --leak-check=full --error-exitcode=1`:** **PASS (`0` errors, `0` leaks)**
- **`Cppcheck --error-exitcode=1 --enable=warning,performance,portability --std=c11`:** **PASS (`0` warnings)**

---

## SUMMARY

`exp/omega-w4-unified-engine` is synced to all five final Astra Round 3A hardened commits (`W1-B` `f90969ed`, `W3-PI` `82d2f95`, `W3-PII` `5e4b665`, `W3-2` `3f7eaa8c`, `W3-PIII` `f32a63b`) with `11/11` exact source & binary SHA-256 digests recorded, co-compiling all seven C11 headers in a single binary (`0` collisions) and passing `92/92` live 4-`fork()`-process checks across Astra §12.4's 7-stage execution cycle and all newly hardened Round 3A positive/negative controls (`LLB_MANIFEST_FLAG_PREMISE_BOUND`, `.wstm*` ban + durable pre-image undo-journal mid-publish rollback, `LLB_PDAG_COST_OPTIMAL`, independent `expected_oracle_claim == 1337`, ring-wrap prefix-alias rejection, and 1-bit XOR `Hamming == 1` GDN control) with `0` warnings and `0` leaks across Clang-21, GCC-15, `ASan+UBSan+LSan`, `Valgrind`, and `Cppcheck`.
