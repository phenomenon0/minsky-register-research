# Wave 3 Receipt (v2 — Astra Round 3A §5 Remediated) — Ceiling 5.0 Primitive III: Backward Proof Obligations, `232 B` `OECP-2` Proof Witnesses & Unified C11 `LlbEvidenceStore` Authority

- **Branch:** `exp/omega-w3-proof-witnesses` (inside `/home/omen/worktrees/minsky-omega-lab-w3`; all binaries & `.so` artifacts built strictly in `/tmp/minsky-omega-build/w3-proof-witnesses/`).
- **Receipt JSON:** `omega/receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json`
- **GPU Usage:** `0` GPU calls / `0` GPU FLOPs (`CUDA_VISIBLE_DEVICES=""`).

---

## 1. Astra Round 3A §5 Complete Remediation Summary

1. **§5.1 — Explicit BnB Optimality Status (`LLB_PDAG_COST_OPTIMAL` vs `LLB_PDAG_COST_BOUND_EXHAUSTED`) & Exact Solve:**
   - Added `LlbPdagCostStatus` (`LLB_PDAG_COST_OPTIMAL`, `LLB_PDAG_COST_INFEASIBLE`, `LLB_PDAG_COST_BOUND_EXHAUSTED`) and `llb_pdag_min_shared_work_bounded(dag, root, max_bnb_steps, &out_cost)` / `llb_pdag_min_shared_work_status(...)`.
   - Verified directly on **Astra's exact 17-goal counterexample** (shared diamond `5,200` + 12-node binary-choice chain with tree cost `7,200 < 9,200` and $2^{12}=4,096$ leaves):
     - At `max_bnb_steps = 4096`: explicitly returns **`LLB_PDAG_COST_BOUND_EXHAUSTED`** (never misreporting the `7,200` upper bound as optimal).
     - At `max_bnb_steps = 0` (`llb_pdag_min_shared_work`): solves the bounded domain to completion, returning **`LLB_PDAG_COST_OPTIMAL`** and the exact shared optimum **`5,200`**.

2. **§5.2a — UB-Free Checked 128-Bit Signed Arithmetic (`LLB_CHK_ERR_OVERFLOW` / `LLB_PDAG_ERR_OVERFLOW`):**
   - Implemented pure unsigned-magnitude `64×64 -> 128` checked helpers (`llb_i128_checked_add`, `llb_i128_checked_mul`, `llb_i128_checked_cube_term`) with zero `__muloti4` runtime dependency and zero signed overflow UB.
   - Verified under Clang-21 `-fsanitize=address,undefined` (`-fno-sanitize-recover=all`): 6-tuple products $\approx 2^{180} \gg 2^{127}$ in `LLB_CHK_RECURRENCE_CERT` and cubic evaluations $(2^{45})^3 = 2^{135} \gg 2^{127}$ in `LLB_CHK_COUNTEREXAMPLE_REFUTE` fail closed with **`LLB_CHK_ERR_OVERFLOW` (`-1`)** (`0` UBSan traps).

3. **§5.2b — Independent Expected Oracle Binding in `LLB_CHK_PATCH_BUILD_TEST`:**
   - Bound `uint64_t expected_oracle_claim` (`1337ULL`) into `LlbPatchBuildGoalSpec` and hashed it directly into `oecp2.proof_goal.patch_build_test.v2` `goal_cid`.
   - Verified via regression test: a piecewise patch `(n<20?(n*(n+1))/2+1127:9999)` that passes all 3 intermediate unit tests (`n = 1, 10, 15`), emits `CAND_ORACLE=9999`, and sets `ev.claim_id = 9999` is **100% rejected** against `expected_oracle_claim == 1337`.

4. **§5.3 — Dual C11 + Python Unverified Allowlist, C11 Problem-Bound Goal Authority, Shared Witness Registry & `.so` Digest:**
   - **C11-Side Unverified Allowlist (`llb_evidence_exports.c`):** `llb_c11_ev_ingest_fields` enforces `{CANDIDATE_SUPPORT, MATH_REFUTATION, EXEC_ERROR}` directly in C11 (rejecting `LLB_EV_VERIFIED_SUPPORT = 2` with `LLB_CONT_ERR_ARG = -1`), while Python validates representable `uint32`/`uint64` ranges before ABI narrowing (`(1 << 32) + 1`, `(1 << 32) + 2`, `-1` rejected).
   - **C11-Side `spec.problem_cid == store.problem_cid` Binding:** `LlbRecurrenceGoalSpec` embeds `problem_cid[32]` (hashed into `oecp2.proof_goal.recurrence.v2`), and `llb_c11_verify_and_ingest_recurrence_232b` enforces `memcmp(spec->problem_cid.bytes, store_problem_cid32, 32) == 0` inside C11 (`LLB_PDAG_ERR_PROBLEM_CID = -14`), blocking Astra's cross-problem replay counterexample even when two problems share `(world_cid, world_epoch)`.
   - **Shared `CanonicalWitnessRegistry` & `.so` Digest:** Stores sharing `problem_cid` share canonical bijective `branch_id <-> witness_id` (`0..63`) allocations (`WitnessAliasConflictError` on conflicting custom registries), and `libllb_evidence.so` SHA-256 (`9e2946b10f9f0491ae44f41f060efe30faf122489f79901caf9411f4b58ade28`) is recorded and verified via `verify_shared_lib_sha256()`.

---

## 2. Verification & Benchmark Summary

| Gate / Metric | Measured Result | Status |
|---|---|---|
| Proof Witness Wire Size & Compression | **`232 B`** (**`59,568.88×` smaller** than `13.82 MB` warm KV; **`1,085,117.98×` smaller** than `251.75 MB` cold folded KV) | **PASS** |
| Live 3-Process `AF_UNIX` `232 B` RTT (`N=1,000`) | **`p50 = 11.59 us`** (`min = 9.48 us`, `p95 = 14.33 us`, `p99 = 16.92 us`, `mean = 12.00 us`) | **PASS** |
| Astra §5.1 17-Goal DAG (`4,096` cap vs complete) | `4,096` cap -> `LLB_PDAG_COST_BOUND_EXHAUSTED` (`7,200`); complete -> `LLB_PDAG_COST_OPTIMAL` (**`5,200`**) | **PASS** |
| `1,856`-Bit Wire Tamper & `105` Fake `print(x)` Probes | **`1,856 / 1,856` (`100%`)** & **`105 / 105` (`100%`)** fail-closed rejected (`0` false `VERIFIED_SUPPORT`) | **PASS** |
| C11 Test Suite (`Clang-21`, `GCC-15`, `ASan+UBSan+LSan`, `Valgrind`, `Cppcheck`) | **`98 / 98` checks PASS**, `0` warnings, `0` errors, `0` leaks | **PASS** |
| Python -> C11 `ctypes` Parity Suite (`test_c11_bridge_parity.py`) | **`13 / 13` tests PASS (`0.016s`)** | **PASS** |

---

## SUMMARY

All four Astra Round 3A §5 items (and all §5.3 sub-items) on Ceiling 5.0 Primitive III (`exp/omega-w3-proof-witnesses`) are closed and verified with `0` GPU calls: `llb_proof_dag.h` now reports explicit `LLB_PDAG_COST_OPTIMAL` vs `LLB_PDAG_COST_BOUND_EXHAUSTED` (and solves Astra's 17-goal counterexample to exact `5,200`), guards all 128-bit recurrence and polynomial evaluations against signed overflow (`LLB_CHK_ERR_OVERFLOW` with `0` UBSan traps), and binds an independent `expected_oracle_claim` (`1337`) in `LLB_CHK_PATCH_BUILD_TEST`; `llb_evidence_exports.c` and `c11_evidence_bridge.py` enforce the unverified-kind allowlist and `spec.problem_cid == store.problem_cid` directly inside C11 alongside a shared `CanonicalWitnessRegistry` and pinned `.so` SHA-256 verification (`98/98` C11 checks + `13/13` Python parity tests PASS across Clang-21, GCC-15, `ASan+UBSan+LSan`, `Valgrind`, and `Cppcheck`).
