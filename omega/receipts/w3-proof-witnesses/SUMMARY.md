# Wave 3 Receipt (v3 — Astra Round 3B §7 Remediated) — Ceiling 5.0 Primitive III: Backward Proof Obligations, `232 B` `OECP-2` Proof Witnesses & Unified C11 `LlbEvidenceStore` Authority

- **Branch:** `exp/omega-w3-proof-witnesses` (inside `/home/omen/worktrees/minsky-omega-lab-w3`; all binaries & `.so` artifacts built strictly in `/tmp/minsky-omega-build/w3-proof-witnesses/`).
- **Receipt JSON:** `omega/receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json`
- **GPU Usage:** `0` GPU calls / `0` GPU FLOPs (`CUDA_VISIBLE_DEVICES=""`).

---

## 1. Astra Round 3B §7 & Round 3A §5 Complete Remediation Summary

1. **Round 3B §7 — First-Unused Witness-ID Allocation, All-Path Reservation & Pre-Merge Bidirectional Validation (`c11_evidence_bridge.py`):**
   - **Sparse-Safe Lowest-Unused Allocation:** Replaced `len(self._branch_to_wid)` with an explicit scan over `0..63` skipping `_wid_to_branch`, `_reserved_raw_wids`, and store-local `_local_raw_wids`, preventing any post-merge collision after importing sparse mappings such as `{1: 'B'}` (`register('C') -> 0`, preserving `'B' -> 1` and `support_count == 2`).
   - **All-Path Witness-ID Reservation:** Both `ingest_raw` and `verify_and_ingest_recurrence_witness` (`232 B` envelope offset `[136:144]`) record/reserve every ingested `witness_id`, so subsequent `register_branch_witness` never reuses an already-ingested raw or certificate `witness_id` (`ingest_raw(..., witness_id=0)` + `register('fresh') -> 1`, `support_count == 2`).
   - **Complete Pre-Mutation Bidirectional Validation:** `_validate_and_combine_registries` validates internal bijection (`len(w2b) == len(b2w)`), forward `wid -> branch`, reverse `branch -> wid`, and `raw_wids ∩ w2b.keys() == ∅` **before** calling `llb_c11_ev_merge` / `llb_c11_ev_merge_batch`, leaving C11 `LlbEvidenceStore` memory bit-for-bit untouched on any conflict while keeping `libllb_evidence.so` (`sha256: 9e2946b10f9f0491ae44f41f060efe30faf122489f79901caf9411f4b58ade28`) unchanged.

2. **Round 3A §§5.1–5.3 (All Preserved & Verified):**
   - Explicit `LLB_PDAG_COST_OPTIMAL` (`5,200` complete) vs `LLB_PDAG_COST_BOUND_EXHAUSTED` (`7,200` @ `4,096` cap) on Astra's 17-goal counterexample.
   - UB-free checked 128-bit signed arithmetic (`LLB_CHK_ERR_OVERFLOW`, `0` UBSan traps).
   - Independent `expected_oracle_claim` (`1337`) hashed into `LLB_CHK_PATCH_BUILD_TEST` `goal_cid`.
   - C11-side unverified-kind allowlist + C11-side `spec.problem_cid == store.problem_cid` binding + pinned `.so` SHA-256 verification.

---

## 2. Verification & Benchmark Summary

| Gate / Metric | Measured Result | Status |
|---|---|---|
| Proof Witness Wire Size & Compression | **`232 B`** (**`59,568.88×` smaller** than `13.82 MB` warm KV; **`1,085,117.98×` smaller** than `251.75 MB` cold folded KV) | **PASS** |
| Live 3-Process `AF_UNIX` `232 B` RTT (`N=1,000`) | **`p50 = 11.62 us`** (`min = 9.16 us`, `p95 = 14.62 us`, `p99 = 22.94 us`, `mean = 12.33 us`) | **PASS** |
| Astra §5.1 17-Goal DAG (`4,096` cap vs complete) | `4,096` cap -> `LLB_PDAG_COST_BOUND_EXHAUSTED` (`7,200`); complete -> `LLB_PDAG_COST_OPTIMAL` (**`5,200`**) | **PASS** |
| `1,856`-Bit Wire Tamper & `105` Fake `print(x)` Probes | **`1,856 / 1,856` (`100%`)** & **`105 / 105` (`100%`)** fail-closed rejected (`0` false `VERIFIED_SUPPORT`) | **PASS** |
| C11 Test Suite (`Clang-21`, `GCC-15`, `ASan+UBSan+LSan`, `Valgrind`, `Cppcheck`) | **`98 / 98` checks PASS**, `0` warnings, `0` errors, `0` leaks | **PASS** |
| Python -> C11 `ctypes` Parity Suite (`test_c11_bridge_parity.py`) | **`16 / 16` tests PASS (`0.019s`)** | **PASS** |

---

## SUMMARY

Astra Round 3B §7's witness-registry collision on Ceiling 5.0 Primitive III (`exp/omega-w3-proof-witnesses`) is completely closed and verified with `0` GPU calls: `CanonicalWitnessRegistry` and `C11AuthoritativeEvidenceStore` (`c11_evidence_bridge.py`) now allocate the lowest genuinely unused `witness_id` (`0..63`), reserve witness IDs observed across all raw, `232 B` envelope, and merge ingestion paths, and validate complete bidirectional (`wid <-> branch` and raw-vs-named) consistency before mutating C11 `LlbEvidenceStore` memory, with `98/98` C11 checks and `16/16` Python parity tests (including direct reproducers for both Round 3B §7 collision cases) passing against the unchanged `libllb_evidence.so` (`9e2946b10f9f0491ae44f41f060efe30faf122489f79901caf9411f4b58ade28`).
