# ASTRA Round 3A — Independent verification

**Verdict: 0/6 `VERIFIED-BANK`, 6/6 `NEEDS-FIX`.**

All six deliverables contain substantive engineering progress. The prior regressions are largely repaired. Independent counterexamples and inspection of the remaining acceptance paths prevent banking any of the six under their current claims.

The most consequential findings are the W1 premise-binding escape, a numerical counterexample to W2's conservative norm certificate, a physical KV-slot alias in Primitive II, non-atomic World STM publication, and a demonstrably suboptimal result from the purported exact proof-DAG optimizer.

## 0. Verification integrity

I inspected the pinned Git objects directly, independently calculated their SHA-256 digests, checked the recorded binaries, and ran CPU-only verification and additional in-memory harnesses.

**No files were modified. No GPU was accessed. No GPU locks were acquired.**

The supplied long W2 commit identifier contains a transcription error. I resolved the unique `2270224` object and verified it against the receipt's full identifier, `2270224e6f685101ad1c7f3f3b9ab5023d0e4972`.

### Artifact integrity

| Deliverable | Pinned commit | Recorded digest comparisons | Result |
|---|---|---:|---|
| W1-B v2 | `539f93f` | 15/15 | Match |
| W2-4 v2 | `2270224` | 7/7 | Match |
| Deferred GDN | `80b0dea` | 7/7 | Match |
| Inv-Q-Rot | `6880044` | 8/8 | Match |
| World STM | `1556c77` | 5/5 | Match |
| Proof Witnesses | `dd7c66e` | 6/6 | Match |
| **Total** | | **48/48** | **Match** |

These comparisons cover 22 source entries, 21 compiled artifacts, four receipt JSON digests and one preregistration digest. Matching digests establish artifact identity. They do not independently establish compiler provenance.

Receipt paths below are relative to `/home/omen/worktrees/minsky-omega-lab/omega/receipts/`. New counterexamples were executed in memory and are recorded directly in this audit, respecting the read-only constraint.

I applied Verdict Gates v2, the tolerance doctrine and ELPIS margins. The failures below concern explicit structural invariants, mathematical certification or incomplete preregistered gates. None depend on treating ordinary floating-point noise as a quality failure.

---

## 1. W1-B v2 — Continuation Core, Belnap CvRDT and OECP-2

**Verdict — `NEEDS-FIX`**

Receipt: `w1-continuation-core/w1_continuation_oecp2_receipt.json`

I executed the first four pinned distributed-test suites in memory, obtaining **23,623 checks with zero failures**. I also exercised the actual publication and release dispatchers through an in-memory transport.

### Round 1B blocker disposition

| Blocker | Finding |
|---|---|
| B3.1 — committed lifetime | **PASS** |
| B3.2 — exploratory isolation | **PASS** |
| B3.2 — strict premise binding | **FAIL** |
| B3.3 — evidence epoch and root | **PASS on normal allocation paths** |
| §2.2 — bounded witness IDs and batch convergence | **PASS** |
| B4.1 — effective numeric contract | **PASS for inspected Gemma4 geometry** |
| Receipt integrity | **PASS** |

### Committed lifetime is repaired

`host/llb_oecp2.h:1308–1358,2320–2328,2379–2384`

The independent committed-world pin correctly preserves the manifest after the client releases its reference. Superseding publication removes the old pin and permits reclamation.

I exercised eight publication/release rounds using two slots per pool. All seven superseded committed continuations were reclaimed. The current continuation remained live and queryable.

The separation of `session_pool` from `cont_pool` also resolves the original exploratory `RESUME` contamination at `2107–2118,2290–2315`.

### B3.2 remains open

The committed continuation's premise mask still originates from the transaction header. The publication path validates an existing committed reference against that mask, but a newly allocated reference accepts the supplied mask directly.

I reproduced the following through the pinned dispatcher.

| Operation | Observed result |
|---|---|
| Publish with transaction mask `0`, evidence mask `0x10`, correct evidence CID | Accepted |
| Introduce a stale-world conflict recording nogood `0x10` | Nogood recorded |
| Compare queried evidence CID with recomputed store CID | Different |
| Publish a fresh continuation carrying invalidated premise `0x10` | Accepted |

The last publication succeeded while the evidence-store premise-validity predicate returned false.

There are two independent defects.

- `host/llb_oecp2.h:2256–2284,2293–2310` fails to establish the dependency relationship between the transaction, evidence and committed continuation. Fresh publication also needs an authoritative premise-validity check.
- `host/llb_oecp2.h:2202–2207` mutates the evidence store on conflict without updating the authoritative evidence CID. The recording return status is discarded.

**Required fix.** Bind the transaction mask to authenticated dependency information, validate it against current nogoods before publication, and update evidence plus its CID transactionally under the existing lock. Preserve legitimate premise-free roots.

Additionally, `host/llb_oecp2.h:926–932` silently produces a zero CID on allocation failure. Make CID computation return a checked failure status.

### Evidence convergence and numeric contract

`host/llb_continuation.h:897–898,1084–1093,1190–1227`

Witness IDs outside the 64-bit domain are rejected. The three-store, 64-superset case converged byte-identically across all six permutations, retaining the two minimal nogoods. Overflowing pairwise merge preserved the destination.

`host/llb_oecp2.h:667–676,899–922,957–970`

The effective frequency contract includes the frequency weights. I independently compared the default 256 global and 128 sliding-window frequency pairs against `host/llb_gemma4.h:1032–1046`. All 384 matched bitwise.

**Banking decision.** Retain the lifetime, pool separation, batch merge and numeric-contract repairs. Block the combined authority milestone until premise binding and evidence-CID coherence are repaired.

---

## 2. W2-4 v2 — Exact QR GDN unroller

**Verdict — `NEEDS-FIX`, including as an exact research comparator**

Receipt: `w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json`

The pinned Clang CPU executable reproduced **453 successful checks**. The additional receipt-writing assertion accounts for the recorded 454-check run.

### The invariant-subspace theorem is correct

For

\[
B_t=\alpha_t^{-1}(I+\gamma_t k_tk_t^\top),
\qquad
\gamma_t=\frac{\beta_t}{1-\beta_t\|k_t\|^2},
\]

let \(\mathcal K=\operatorname{span}\{k_0,\ldots,k_{L-1}\}\).

Each \(B_t\) preserves \(\mathcal K\). For \(u\in\mathcal K^\perp\),

\[
B_tu=\alpha_t^{-1}u.
\]

Consequently, when the orthogonal complement is nonempty,

\[
\boxed{
\|P\|_2 =
\max\left(
\|P|_{\mathcal K}\|_2,
\prod_t \alpha_t^{-1}
\right)
}
\]

for \(P=B_{L-1}\cdots B_0\).

The implementation accumulates the product by left multiplication in increasing temporal order at `host/llb_qwen_gdn_unroll.h:403–432,1136–1157`.

That order is correct. The reverse product is its transpose because every factor is symmetric, giving the same spectral norm even when the factors do not commute.

The two-pass MGS implementation at `374–388,1105–1123` avoids division by zero using its residual threshold. The restricted Jacobi calculation at `246–304` is mathematically appropriate.

### The implemented certificate is not conservative

`host/llb_qwen_gdn_unroll.h:346–362,1085–1095`

The code substitutes the smaller of the FP32 and FP64 denominators to obtain an ostensibly conservative coefficient.

Increasing individual positive rank-one expansion coefficients does not guarantee monotonicity of the spectral norm of their noncommuting product.

I constructed a three-key counterexample and compared the pinned guard with an independent long-double, closed-form two-dimensional singular-value calculation.

The FP32 inputs, zero-padded to the head dimension, were

\[
\begin{aligned}
k_0&=(0.4,\ 0.916497),\\
k_1&=(0.9999998,\ 0),\\
k_2&=(-0.4,\ 0.916497),\\
\alpha&=(0.49365473,\ 1,\ 1),\\
\beta&=(0.99,\ 0.8,\ 0.99).
\end{aligned}
\]

| Measurement | Result |
|---|---:|
| Pinned QR guard | 999.99993104 |
| Independent mathematical norm | 1000.00008853 |
| Spill threshold | 1000 |
| Pinned spill decision | No spill |

This is a direct counterexample to the claimed upper bound. The numerical discrepancy is small, but it crosses the actual decision boundary. It establishes a certification defect without establishing a downstream model-quality regression.

**Required fix.** Construct the mathematical product consistently in FP64 and separately account for implementation error. Spill whenever the certified interval intersects the threshold. Include QR residuals and the remaining Jacobi off-diagonal error in the certification argument.

### Prior counterexamples and transactional fallback

The original orthogonal-key regressions are repaired.

| Regression | Receipt QR amplification | Result |
|---|---:|---|
| Round 1B, \(L=4\) | 76,696.867 | Correctly caught |
| Round 1B, \(L=7\) | 178,972.034 | Correctly caught |
| Round 2, \(L=7\) | 9,999.963 | Correctly caught |

Source: receipt JSON lines 49–51 and independent CPU rerun.

I also exercised appended `4+4` workloads in batch and streaming modes. With fallback disabled, forcing the 97th candidate during the second half returned `-3`, preserved the existing four steps and left the state unchanged. With fallback enabled, accepted-prefix replay reproduced the reference state exactly.

The high-beta fixture produced 492/768 candidates. Its generated beta values vary, reaching approximately `0.999996424`, so the fixture label `0.999974` should be qualified.

Three additional issues remain.

1. `host/llb_qwen_gdn_unroll.h:733–750,817–819` can copy uninitialized `plan_kappa` entries after fallback is already active.
2. `tests/test_qwen_gdn_unroll.c:1427–1431,1500–1506,1544–1555` lacks a complete GPU overflow dispatcher and meaningful nonzero-prefix fallback exercise.
3. `tests/test_qwen_gdn_unroll.c:1607–1611` uses an absolute-difference comparison that can silently accept NaN. The separate state-comparison checks fail closed, but this output path remains incomplete.

The fallback anchor alone costs 48 MiB. The simultaneous anchor and selective pool allocations amount to approximately **61.547 MiB**, or **67.547 MiB** including the additional 6 MiB recovery allocation, before metadata.

**Banking decision.** Preserve the subspace decomposition and transactional CPU fallback. Withdraw the exact conservative-certificate claim until the counterexample is resolved.

---

## 3. Ceiling 5.0 Primitive I — Deferred GDN state commitment

**Verdict — `NEEDS-FIX`**

Receipt: `w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json`

Preregistration: `omega/prereg/2026-12-26-w3-gdn-deferred.md:14–23`

This is the strongest of the six deliverables from a mechanism-design perspective. The deferred recurrence and memory calculation survive inspection. The preregistered acceptance harness remains incomplete.

### Gate A — Arithmetic and indexing

`host/llb_qwen_gdn_deferred.h:116–171`
`host/llb_qwen_gdn_deferred.cuh:13–19,36–95,105–139`

The CUDA verification path computes

\[
u=\operatorname{RN}(\alpha_t s),
\]

\[
\delta_{tj}=
\operatorname{RN}\bigl(
\operatorname{RN}(v_{tj}-sk)\beta_t
\bigr),
\]

\[
s'=\operatorname{FMA}_{RN}(\delta_{tj}, k_{ti},u).
\]

Materialization applies the same rounded decay and FMA using the saved innovation. By induction over the accepted prefix, this reconstructs the verifier's state exactly for identical logged inputs.

I found no pre-commit write to `S0`. The zero-prefix return is structurally correct.

The indexing is sound for the declared head geometry.

| CUDA property | Finding |
|---|---|
| Threads per block | 128 |
| State rows per block | 16 |
| Lanes per row | 8 |
| `float4` indices | 0–31, disjoint |
| XOR reduction offsets | 4, 2, 1 |
| Commit shared memory | \((128+16+1)\times4=580\) B |
| Shared key logging | Unique writer per key element |

The guard `j == 0 && hv < nk` correctly prevents duplicate key writes when 32 value heads share 16 key heads. The two barriers protect shared-memory reuse.

The CPU rerun reproduced **54/54 checks, 17/17 prefixes, zero state-byte differences, zero pre-commit mutations and four detected negative controls**.

The CPU serial reduction and CUDA reduction tree have distinct evaluation orders. CPU success establishes the CPU contract. CUDA equivalence still requires its own execution gate.

### Negative-control discrepancy

`tests/test_qwen_gdn_unroll.c:1281–1289`

The purported single-bit control uses `nextafterf`. In the pinned fixture it changes `0x3e71922b` to `0x3e71922c`, which flips three bits.

I independently tested a genuine one-bit perturbation, `0x3e71922b` to `0x3e71922a`. It was detected.

Replace the shipped control with an explicit bit flip and assert its Hamming distance.

### Gate B — Memory passes

For the declared geometry,

\[
4(24)(16\cdot128+32\cdot128+32)
=592{,}896\ \mathrm{B/token}.
\]

| Window | Recurrent log | Total including convolution | Frozen cap | Result |
|---|---:|---:|---:|---|
| \(M=7\) | 4,150,272 B | 12.208 MiB | 13 MiB | PASS |
| \(M=8\) | 4,743,168 B | 13.523 MiB | 14 MiB | PASS |

Source: `host/llb_qwen_gdn_deferred.h:65–80` and CPU receipt Gate B.

### Gate C — Incomplete acceptance implementation

`tests/test_qwen_gdn_unroll.c:1122–1141,1394–1469`

The benchmark contains the correct three principal regimes, 15 cyclically ordered paired blocks, both comparison floors and a 4,000-resample bootstrap with seed `20261016`.

However, the following preregistered requirements are missing.

- GPU verification supplies null query and output pointers, leaving `out_seq` equivalence untested.
- The GPU gate omits the complete zero-to-\(M\) prefix sweep and the required negative controls.
- CPU finite checking is incomplete across intermediate outputs and logged values.
- Per-regime confidence intervals are computed, but the equal-weight pooled confidence interval is absent.
- Invalid bootstrap denominators can produce a zero ratio.
- The benchmark returns `gpu_gate_a_ok` alone. Latency failures and unsuccessful receipt creation cannot reliably fail the process.

The pooled bootstrap must resample paired blocks within each regime, compute the three regime ratios for each draw, average them with equal weights, and then calculate the percentile interval.

Implement the frozen `0.95`, `1.05`, `1.01` and `1.10` decision boundaries exactly as preregistered.

**Banking decision.** Gate B passes. The recurrence mechanism is sound for the declared geometry. Gate A coverage and Gate C enforcement must be completed before banking the integrated primitive.

---

## 4A. Ceiling 5.0 Primitive II — Inverse query rotation

**Verdict — `NEEDS-FIX`**

Receipt: `w3-join-hogwild/w3_inv_qrot_cpu_receipt.json`

### Rotation mathematics passes

`host/llb_gemma4_join_hogwild.cuh:468–483,514–531,559–603`

Orthogonality gives

\[
(R_{-\Delta}Q)^\top K_j
=Q^\top R_{-\Delta}^\top K_j
=Q^\top R_\Delta K_j.
\]

The implementation uses the correct negative query shift and NeoX half-pair geometry \((p,p+128)\). Both cached and fallback paths are consistent.

The inverse-query path performs zero rebase writes to existing SWA keys. Ordinary generation still writes new tokens.

The pinned CPU suite reproduced **52/52 checks**.

I additionally ran two barrier-synchronized CPU readers for 32 calls per shift against the same immutable keys.

| Shift | Maximum absolute error | Existing keys |
|---|---:|---|
| \(+24\) | \(1.296\times10^{-5}\) | Unchanged |
| \(+96\) | \(7.972\times10^{-6}\) | Unchanged |

This strengthens the pinned sequential multiview test at `tests/test_gemma4_join_hogwild.c:1024–1025`.

### Round 2 fixes

| Requirement | Finding |
|---|---|
| Portal out-of-range bits | PASS |
| Null paged table | PASS |
| Fourteen-segment peer cap | PASS |
| GPU event before `ready_epoch` advancement | PASS for the inspected serialized, same-stream path |
| Execution-plan layout | PASS — 320 B + 88 B = 408 B |

Relevant sources are `host/llb_kv_view.h:198–237,547–556,618–625` and `host/llb_gemma4_join_hogwild.h:641–655`.

### Blocking physical-slot alias

`host/llb_kv_view.h:488–530`

I reproduced a successful initialization and allocation with

```c
llb_hogwild_init(&board, 64, 4, 672, 2047);
```

Worker three's first private allocation resolves to

\[
(64+3\cdot672)\ \&\ 2047=32.
\]

Physical slot 32 belongs to the live shared prefix.

Initialization, allocation and view validation all succeeded. A private decode write can consequently overwrite a shared prefix key, invalidating the immutability premise required by inverse query rotation.

**Required fix.** Validate the complete physical live ranges before accepting a board configuration. Include ring wraparound, shared-prefix reservation, concurrent private lanes and published blocks.

Two further integration gaps remain.

- `host/llb_gemma4_join_hogwild.h:627–655` mutates worker publication state incrementally. A later worker failure or event failure can leave partially advanced host state. Stage the board transition and fence a captured epoch before exposing it.
- `host/llb_gemma4_join_hogwild.h:689–696,751–754` and `tests/test_gemma4_join_hogwild.c:1241–1284` do not establish concurrent inverse-rotation GPU execution. The existing GPU comparisons cover the flat and physical-rebase paths.

**Banking decision.** Retain the inverse-rotation mathematics and descriptor fixes. Block the integrated immutable-KV claim on physical allocation correctness.

---

## 4B. W3-2 — CoW World STM

**Verdict — `NEEDS-FIX`**

Receipt: `w3-world-stm/w3_world_stm_receipt.json`

I inspected the pinned filesystem implementation and used in-memory directory-entry fixtures. I did not run the disk-mutating society test under the read-only constraint.

### What is correct

`host/llb_world_stm.h:295–419`

The directory implementation sorts entries deterministically and incorporates ordinary filenames, entry types, file contents, sizes, permission bits and symbolic-link targets into its recursive representation.

The independent directory fixtures confirmed that ordering permutations preserve the root and ordinary additions or deletions change both membership and recursive digests.

`host/llb_world_stm.h:444–515`

The normal write API uses temporary-file replacement and rename. This correctly separates a modified branch file from its hardlinked parent. Automatic cloning attempts `FICLONE`, then hardlinking, then copying. Explicit clone mode fails closed when unsupported.

Direct, unmanaged in-place writes to hardlinked branch files remain unsafe.

`host/llb_world_stm.h:659–671,724,884,919–975`

The cross-process lock and ordinary read/write validation support disjoint-file merges. A normal create, deletion or rename affecting a tracked directory changes its membership digest and forces the later reader to abort.

That guarantee has important exceptions.

### Blocker 1 — Invisible directory members

`host/llb_world_stm.h:200–214,305,361,542`

The public path validator permits filenames beginning with `.wstm.tmp.`, while directory membership hashing, recursive hashing and cloning omit them.

I reproduced the discrepancy using the in-memory entry `src/.wstm.tmp.fixture`.

| Operation | Membership CID | Recursive CID |
|---|---|---|
| Add ordinary file | Changed | Changed |
| Delete ordinary file | Changed | Changed |
| Add accepted `.wstm.tmp.*` file | Unchanged | Unchanged |

A permitted user-visible namespace is therefore excluded from the world identity and phantom guard.

Reserve the internal staging namespace explicitly at every path component or move staging outside the tracked tree.

### Blocker 2 — Incomplete typed validation

`host/llb_world_stm.h:767–773,821–826,895–975`

The validation model primarily compares regular-file existence and content hashes.

Consequently:

- Mode-only changes can escape read/write conflict detection.
- A symbolic link and an absent regular file can produce the same existence classification.
- Parent-component path traversal can follow symbolic links.
- Rename semantics require explicit tracking of both source and destination.
- Staging truncation is checked, but the validation model does not comprehensively re-establish each staged object's type, mode and expected absence.

Represent each tracked entry with its actual type, mode, size and relevant content or link-target identity. Resolve paths relative to anchored directory descriptors with explicit no-follow semantics.

### Blocker 3 — Multi-file publication lacks atomicity

`host/llb_world_stm.h:983–1044`

The implementation applies individual replacements and deletions directly to the authoritative tree. It subsequently recomputes the root and persists the new epoch.

If the second replacement fails after the first succeeds, `fail_abort` does not restore the first file. A Merkle recomputation or state-persistence failure creates the same problem.

The existing kill test at `tests/test_world_stm_society.c:478–496` exercises interruption before authoritative publication. The truncation test at `499–543` also fails before the critical partial-publication window.

A recoverable transaction journal or staged immutable root with an atomic authority switch is required. Add failure injection after every publication operation and verify recovery against the pre-commit or fully committed world.

**Banking decision.** The ordinary disjoint-merge mechanism is useful. Full transactional world authority remains unproven and has explicit failure paths.

---

## 5. Ceiling 5.0 Primitive III — Proof DAG, witnesses and C11 authority

**Verdict — `NEEDS-FIX`**

Receipt: `w3-proof-witnesses/w3_proof_witnesses_receipt.json`

Source paths in this section are relative to `omega/w3_proof_witnesses/` at `dd7c66e`.

### 5.1 Backward proof DAG

Cycle rejection at `llb_proof_dag.h:1536–1584` correctly performs reachability checking across multiple hops. The topological Bellman evaluation at `1212–1312` is appropriate for derivation-tree cost.

I reproduced the diamond workload.

| Cost measurement | Result |
|---|---:|
| Derivation-tree cost | 9,200 |
| Shared-subgoal cost | 5,200 |
| Shared cost after discharge | 1,200 |

The shared-work implementation uses genuine bitmask branch-and-bound.

**Its exactness claim fails.**

`llb_proof_dag.h:1322–1339,1371–1389,1438–1441`

The solver has a fixed 4,096-step search budget. Exhaustion silently returns the incumbent without establishing optimality.

I constructed a 17-goal DAG containing the original shared diamond and a competing chain with twelve binary derivation choices. The chain consumes the search budget before the cheaper shared derivation is reached.

| Independent counterexample | Cost |
|---|---:|
| Returned shared-work result | 7,200 |
| Explicit feasible shared optimum | 5,200 |
| Excess over optimum | 38.46% |

The 5,200 construction consists of one shared 4,000-cost subgoal, two 500-cost branches and a 200-cost root.

Return explicit optimality status. An exhausted search may provide an upper bound with `UNKNOWN`, or the bounded domain must be solved to completion before reporting an exact minimum.

### 5.2 Canonical proof witnesses

`llb_proof_dag.h:349–355,508–562,1691–1744`

The wire layout is correct.

| Component | Bytes |
|---|---:|
| OECP-2 header | 32 |
| Goal, world and checker CIDs | 96 |
| Canonical evidence event | 40 |
| Constructive certificate | 48 |
| Integrity seal | 16 |
| **Total** | **232** |

I reproduced **1,856/1,856 single-bit mutation detections** against the recurrence fixture, with unchanged evidence on rejection.

The receipt's bit-flip result is valid for that envelope. It does not establish semantic completeness across every checker.

The three-CID design permits model-independent witness transfer. The reviewed tests demonstrate model-independent protocol behavior and labeled-process interoperability. They do not independently establish successful end-to-end inference transfer between live models.

### Checker assessment

| Checker | Established behavior | Remaining defect |
|---|---|---|
| `RECURRENCE_CERT` | Rejects zero entries and unordered tuples | Signed 128-bit accumulation can overflow |
| `PATCH_BUILD_TEST` | Protected test cases reject a constant function | Final claimed answer lacks an independent expected-value check |
| `COUNTEREXAMPLE_REFUTE` | Checks domain membership and polynomial inequality | Signed 128-bit polynomial evaluation can overflow |

At `llb_proof_dag.h:694–706`, six unrestricted positive 64-bit operands can overflow the signed 128-bit product before it is compared with the target. Similar issues occur in polynomial arithmetic at `1060–1072`.

Use checked arithmetic or establish safe operand bounds before evaluation.

The patch checker at `937–996` accepts the emitted final value when it matches the sender's claim. The fixture at `test_proof_dag_witness.c:71–87` independently tests three inputs but merely prints the result for input 20. The trusted checker must independently bind the expected final answer, which is 1,337 for this fixture.

I did not execute the patch compiler because it creates temporary files.

### 5.3 Single-authority C11 bridge

The pinned continuation header and its proof-project copy have identical SHA-256 digests.

```text
5bc6a12dba0856ff5b08ed7021c1d43346f625deecf25b6c2dcec3297a8c5052
```

The existing C11 shared library passed **9/9 Python parity tests**. A sole `CONFLICTED` claim returned `(False, None)`, correctly representing `NO_WINNER`.

Ordinary direct `VERIFIED_SUPPORT` ingestion is rejected. Explicit merge partition mismatches are also rejected at `c11_evidence_bridge.py:484–519`.

Three authority gaps remain.

**Verified-ingestion boundary.** `c11_evidence_bridge.py:412–431` checks the event kind before narrowing it to the ABI's unsigned representation. `llb_evidence_exports.c:29–46` lacks an independent raw-ingestion allowlist. Validate representable ranges and enforce the unverified-event allowlist at both boundaries.

**Problem binding.** `c11_evidence_bridge.py:454–468` and `llb_evidence_exports.c:171–199` accept a caller-provided goal specification without verifying that it belongs to the store's problem partition. I reproduced acceptance of the same verified recurrence witness for claim 389 under two different problem CIDs sharing a world and epoch.

Bind the approved goal specification to the problem identity before checked ingestion.

**Witness identity.** `c11_evidence_bridge.py:377–388` independently assigns local witness identifiers. Two fresh registries can allocate the same first identifier to different witnesses, undermining merged witness independence. Use a shared canonical registry or explicit remapping on merge.

Finally, the proof receipt names its shared library without recording its digest. The existing library independently hashes to

```text
7501a8c3b94446f7d6af844b4b13568fe9e947e5e2a3d47628c15808a892fcd9
```

Record and validate this artifact alongside its pinned source.

---

## Recommended repair order

1. **World STM and W1 authority.** Restore atomic publication, premise validity and authoritative CID coherence before extending distributed execution.
2. **Proof authority.** Enforce checked arithmetic, problem-bound verification and explicit optimization completeness.
3. **Primitive II allocation.** Establish physical disjointness before concurrent GPU multiview testing.
4. **Primitive I harness.** Complete the preregistered GPU acceptance logic before spending hardware time.
5. **W2 comparator.** Correct the certificate and preserve its role as a research baseline.

No new thresholds are needed. The existing frozen contracts are sufficient to adjudicate these repairs.

## SUMMARY

| Deliverable | Strict verdict | Required fixes at pinned source lines |
|---|---|---|
| W1-B v2 `539f93f` | **NEEDS-FIX** | `host/llb_oecp2.h:926–932,2202–2207,2256–2310` — checked CID computation, premise binding, nogood validation and authoritative CID refresh |
| W2-4 v2 `2270224` | **NEEDS-FIX** | `host/llb_qwen_gdn_unroll.h:346–362,733–750,817–819,1085–1095` and `tests/test_qwen_gdn_unroll.c:1427–1431,1544–1555,1607–1611` — conservative certificate, fallback initialization and GPU failure enforcement |
| W3-PI Deferred GDN `80b0dea` | **NEEDS-FIX** | `tests/test_qwen_gdn_unroll.c:1122–1141,1252–1289,1394–1469` — complete GPU correctness controls, pooled bootstrap and preregistered exit gates |
| W3-PII Inv-Q-Rot `6880044` | **NEEDS-FIX** | `host/llb_kv_view.h:488–530`, `host/llb_gemma4_join_hogwild.h:627–655` and `tests/test_gemma4_join_hogwild.c:1241–1284` — prevent physical aliasing, stage publication and exercise inverse GPU execution |
| W3-2 World STM `1556c77` | **NEEDS-FIX** | `host/llb_world_stm.h:200–214,305,361,542,895–1044` — reserve staging names, validate typed entries and implement recoverable atomic world publication |
| W3-PIII Proof Witnesses `dd7c66e` | **NEEDS-FIX** | `llb_proof_dag.h:694–706,984–996,1060–1072,1438–1441`, `c11_evidence_bridge.py:377–388,412–468`, `llb_evidence_exports.c:29–46,171–199` — checked arithmetic, independent oracle, optimization completeness and problem-bound authority |

**Final disposition — 48/48 recorded digest comparisons matched. Zero integrated deliverables cleared banking. Preserve the verified component-level repairs and reopen the six identified acceptance paths.**