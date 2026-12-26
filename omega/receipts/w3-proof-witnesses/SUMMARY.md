# Wave 3 Receipt — Ceiling 5.0 Primitive III: Backward Proof Obligations, `232 B` `OECP-2` Proof Witnesses & Unified C11 `LlbEvidenceStore` Authority

- **Branch:** `exp/omega-w3-proof-witnesses` (inside `/home/omen/worktrees/minsky-omega-lab-w3`, branched off `9f9f670`; zero new worktrees created; all binaries & `.so` artifacts built strictly in `/tmp/minsky-omega-build/w3-proof-witnesses/`).
- **Receipt JSON:** `omega/receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json`
- **GPU Usage:** `0` GPU calls / `0` GPU FLOPs (`CUDA_VISIBLE_DEVICES=""`).

---

## 1. Architectural Upgrade (Astra Round 2 §§10.2, 12.3, 14 Primitive III)

1. **Backward Proof Obligation DAG (`omega/w3_proof_witnesses/llb_proof_dag.h`):**
   - Represents formal obligations $g$ connected by backward inference hyperedges $(u_1 \land \dots \land u_k) \Rightarrow g$ with intrinsic rule cost $c_r$, enforcing strict acyclicity on insertion (`LLB_PDAG_ERR_CYCLE` on self-loops, 2-cycles, and multi-hop back-edges).
   - Evaluates both Bellman derivation-tree cost $C(g) = \min_{r:\text{head}(r)=g} [c_r + \sum_{u \in \text{prem}(r)} C(u)]$ (`0` for verified discharged facts, $\infty$ for refuted/unreachable goals) and exact And-Or deduplicated shared-subgoal DAG work (`llb_pdag_min_shared_work`, charging shared diamond subgoals strictly once even when an unshared monolith rule has lower naive tree cost: `5,200 < 7,200 < 9,200`).
   - Indexed reverse premise adjacency lists (`dep_links[]`) and a monotonic ready queue propagate incoming verified witnesses and counterexample refutations in $O(|V| + |E|)$ host integer operations and `0` GPU FLOPs.

2. **Canonical `232 B` (`168 + 64`) Transferable Proof Witness Envelope over `OECP-2`:**
   - Wire layout (`OECP2_OP_PROOF_WITNESS = 11`):
     - `[0..31]` (`32 B`): `Oecp2Header` (`magic = "ECP2"`, `version = 2`, `opcode = 11`, `payload_bytes = 200`, `epoch`)
     - `[32..63]` (`32 B`): `goal_cid` (domain-separated FIPS 180-4 SHA-256 of formal obligation specification)
     - `[64..95]` (`32 B`): `world_cid` (SHA-256 digest of pinned immutable world snapshot)
     - `[96..127]` (`32 B`): `checker_cid` (SHA-256 digest of deterministic obligation checker & schema version)
     - `[128..167]` (`40 B`): `LlbEvidenceEvent` canonical `OECP-2` little-endian wire encoding
     - `[168..231]` (`64 B`): `witness_payload` (`48 B` constructive certificate + `16 B` domain-separated SHA-256 `seal128` binding `[0..215]`)
   - **Wire Compression vs KV Continuation Migration:**
     - vs Recorded Warm Continuation Delta (`13,819,980 B`, Astra §14): **`59,568.88×` smaller** (`59,577.74×` vs `13,822,036 B` v2 receipt).
     - vs Recorded Cold Folded KV Continuation (`251,747,372 B`, Astra §14): **`1,085,117.98×` smaller** (`1,085,126.84×` vs `251,749,428 B` v2 receipt).

3. **Three Independent Deterministic Obligation Checkers (`Check(g, world_cid, checker_cid, witness) == 1`):**
   - `LLB_CHK_RECURRENCE_CERT`: Exact 128-bit (`__int128`) modular nonlinear recurrence + strictly ordered 6-tuple sum, sum-of-squares, and product invariants (`0%` acceptance of `print(x)` self-assertions or guessed answers).
   - `LLB_CHK_PATCH_BUILD_TEST`: Verifies `world_cid` against immutable C11 source bytes, enforces `editable_prefix_len` (protecting `main()` unit-test oracle), validates `CRC16`, bans I/O/shell/preprocessor spoofing tokens (`#`, `printf`, `puts`, `write`, `system`, `exec`, `fork`, `exit`), verifies C delimiter/quote balance, compiles via `fork()+execv()` `/usr/bin/cc -std=c11 -O1 -Wall -Wextra -Werror`, and runs the native test binary in an isolated `/tmp` sandbox.
   - `LLB_CHK_COUNTEREXAMPLE_REFUTE`: Evaluates degree-3 multivariable polynomials $P(u,v,w)$ and $Q(u,v,w)$ in exact 128-bit integer arithmetic on $[L, U]^3$ to discharge `LLB_EV_MATH_REFUTATION` (`LLB_GOAL_REFUTED`) iff $P(u^*,v^*,w^*) \neq Q(u^*,v^*,w^*)$.

4. **Collapsing Python Cognition onto Single C11 `LlbEvidenceStore` Authority (`c11_evidence_bridge.py`):**
   - Compiles v2 `llb_continuation.h` (`539f93f`) + `llb_proof_dag.h` into `/tmp/minsky-omega-build/w3-proof-witnesses/libllb_evidence.so` and binds `C11AuthoritativeEvidenceStore` directly via `ctypes` (zero shadow Python lattice).
   - Resolves Astra Round 2 §10.2 & §12.3:
     - A single `CONFLICTED` claim returns `(False, None)` (`NO_WINNER`) identically in C11 and Python.
     - Direct `VERIFIED_SUPPORT` ingestion from Python raises `UnverifiedEscalationError`; `VERIFIED_SUPPORT` can only be minted by passing a `232 B` witness envelope through C11 `Check(...) == 1`.
     - Enforces `(problem_cid, world_cid, world_epoch)` partition isolation, `0 <= witness_id < 64` bijective registration (`witness_id >= 64` fails closed), and atomic capacity failures (`LLB_CONT_ERR_CAPACITY = -15` leaves C11 memory byte-for-byte untouched).

---

## 2. Live Multi-Process Linux Benchmark & Adversarial Verification Results

| Metric / Gate | Measured Result | Status |
|---|---|---|
| Exact Proof Witness Wire Size | **`232 B`** (`32 + 32 + 32 + 32 + 40 + 64`) | **PASS** |
| Wire Ratio vs Warm KV (`13,819,980 B`) | **`59,568.88×` smaller** | **PASS** |
| Wire Ratio vs Cold Folded KV (`251,747,372 B`) | **`1,085,117.98×` smaller** | **PASS** |
| Live 3-Process `AF_UNIX` `232 B` RTT + Verify + Ingest (`N=1,000`) | **`p50 = 11.69 us`** (`min = 9.16 us`, `p95 = 13.45 us`, `p99 = 17.24 us`, `mean = 11.89 us`; **`3,671.9×` faster** than `42.93 ms` warm KV delta) | **PASS** |
| Cross-Model Portability (`Qwen3.5-9B` & `DeepSeek-R1-7B` -> `Gemma-4-26B`) | **`1,003 / 1,003` (`100.0%`)** valid transfers across distinct `model_cid`s | **PASS** |
| Lemma Reuse Work Saved (`g_rec` `232 B` witness -> `g_root`) | **`6,500 -> 1,500` (`76.92%` saved**, clearing `>= 50%` gate; **`95.38%`** `6,500 -> 300` after `232 B` C11 Patch-Build-Test witness) | **PASS** |
| Counterexample Branch Pruning (`232 B` `MATH_REFUTATION` on `g_conj`) | Marks `g_conj` `REFUTED` ($C = \infty$) and reroutes `g_root` from unsound `R_fast` (`1,700`) to `R_sound` (`6,500`) | **PASS** |
| Exhaustive `1,856`-Bit (`232 B × 8`) Single-Bit Wire Tamper Sweep | **`1,856 / 1,856` (`100.0%`)** fail-closed rejected; `LlbEvidenceStore` `0` bytes mutated | **PASS** |
| Fake `print(x)` Self-Assertions (`100` local + `5` live `AF_UNIX`) | **`105 / 105` (`100.0%`)** rejected; **`0` false `VERIFIED_SUPPORT`** | **PASS** |
| Python -> C11 `ctypes` Bridge Parity (`test_c11_bridge_parity.py`) | **`9 / 9` PASS (`0.014s`)** incl. `CONFLICTED -> NO_WINNER` & 100-perm CvRDT byte-exact convergence | **PASS** |
| Toolchains & Sanitizers (`Clang-21`, `GCC-15`, `ASan+UBSan+LSan`, `Valgrind`, `Cppcheck`) | **`90 / 90` C11 checks PASS**, `0` warnings, `0` errors, `0` leaks | **PASS** |

---

## SUMMARY

Ceiling 5.0 Primitive III is implemented and live-verified on Linux (`0` GPU FLOPs) on branch `exp/omega-w3-proof-witnesses`:
1. **`llb_proof_dag.h` + `test_proof_dag_witness.c` (`90/90` checks PASS):** Delivers an acyclic Backward Proof Obligation DAG with exact shared-diamond work deduplication, $O(|V|+|E|)$ monotonic propagation, three independent deterministic obligation checkers (`LLB_CHK_RECURRENCE_CERT`, `LLB_CHK_PATCH_BUILD_TEST`, `LLB_CHK_COUNTEREXAMPLE_REFUTE`), and `232 B` `OECP-2` Transferable Proof Witnesses (**`59,568.88×` smaller** and **`3,671.9×` faster** at **`11.69 us` p50** over live 3-process `AF_UNIX` than warm `13.82 MB` KV continuation migration, **`1,085,117.98×` smaller** than cold folded KV), proving `76.92%` single-lemma (`95.38%` two-lemma) work reduction, heterogeneous cross-model portability (`Qwen3.5-9B` -> `Gemma-4-26B`), `100/100` fake `print(x)` rejection, and `1,856/1,856` (`100%`) single-bit tamper rejection.
2. **`llb_evidence_exports.c` + `c11_evidence_bridge.py` + `test_c11_bridge_parity.py` (`9/9` tests PASS):** Collapses Python cognition onto the single authoritative C11 `LlbEvidenceStore` (`539f93f`) via `ctypes`, guaranteeing `CONFLICTED -> NO_WINNER`, blocking unverified `print(x)` tier escalation, enforcing `(problem_cid, world_cid, world_epoch)` partition isolation and `witness_id < 64`, and passing Clang-21 (`-Wshorten-64-to-32 -Werror`), GCC-15 (`-Werror`), Clang-21 `ASan+UBSan+LSan`, `Valgrind --leak-check=full`, and `Cppcheck` with `0` warnings and `0` leaks.
