# ASTRA ROUND 3B — Final certification sweep

**1/8 VERIFIED-BANK (CPU/Armed-GPU) · 7/8 NEEDS-FIX**

The strongest positive result is W1-A’s measured **3.539× aggregate throughput**. I independently reproduced its speedup and confidence interval. The most urgent blocker is W3-PI’s invalid CUDA verification call, which needs correction before its silicon run.

All eight reviews were completed read-only. No files were modified, no GPU was accessed, and no live workload was interrupted.

## Verification integrity

I inspected items 1–7 using `git -C <repo> show <full-sha>:<path>` against the supplied commits. W1-A was inspected directly, with its working-tree digests checked again at the end.

| Deliverable | Source SHA-256 matches | Binary SHA-256 matches |
|---|---:|---:|
| W1-B | 5/5 | 9/9 |
| W2-3 | 6/6 | 8/8 |
| W2-4 | 2/2 | 4/4 |
| W3-PI | 3/3 | 2/2 |
| W3-PII | 4/4 | 3/3 |
| W3-2 | 2/2 | 3/3 |
| W3-PIII | 6/6 | 4/4 |
| **Total** | **28/28** | **33/33** |

I independently reran the existing hash-matched CPU executables without receipt-writing arguments.

| CPU oracle | Independent result |
|---|---:|
| ReTree + DualGate | 83/83 |
| QR GDN | 467/467 |
| Deferred GDN | 59/59 |
| Inverse query rotation | 55/55 |
| Python/C11 evidence bridge | 13/13 |

The QR and deferred CPU totals exclude receipt-creation checks. Their recorded JSON totals are 468 and 60 respectively.

Two documentation discrepancies remain. W3-PI’s `SUMMARY.md:3–5` references `80b0dea`, and W3-PII’s `SUMMARY_INV_QROT.md:3–4` references `6880044`. Both summaries contain obsolete receipt hashes. Their newer JSON manifests match the requested commits.

Neither requested W3 RTX 3090 receipt had landed at the final check.

## 1. W1-B — `f90969ed` — NEEDS-FIX

**Round 3A’s fresh-publication regression is repaired.** The remaining defect concerns stale-world publication.

| Requirement | Finding |
|---|---|
| Explicit premise-bound manifest | PASS |
| Evidence premise containment and union | PASS |
| Fresh publication against current nogoods | PASS |
| Transactional evidence-CID refresh | PASS |
| Allocation-free evidence CID | PASS |
| Authenticated conflict premise | **FAIL** |

`host/llb_oecp2.h:2247–2266,2274–2286`

The stale-world path records the transaction’s supplied premise mask before resolving the sealed child and checking its authenticated premise binding.

The pinned regression itself demonstrates the discrepancy.

- `tests/test_oecp2_distributed.c:1879–1884` binds `b2_pkg` to premise `32`.
- `tests/test_oecp2_distributed.c:1984–1992` submits that manifest with premise `1ULL << 34`.
- The test expects the unrelated premise to become an authoritative nogood.

The refreshed CID correctly represents the resulting store. The recorded dependency remains unjustified.

Additionally, `host/llb_oecp2.h:2253–2264` handles allocation failure but discards `LLB_CONT_ERR_CAPACITY`.

**Required repair.** Establish the authenticated dependency before recording a conflict nogood. Explicitly propagate capacity failure and retain transactional CID refresh.

[W1-B receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json)

## 2. W2-3 — `22101eb1` — NEEDS-FIX

The CPU implementation and most Round 2 repairs are sound.

| Requirement | Finding |
|---|---|
| Three topologies × both corruption directions | PASS |
| Full hidden-row and finite comparisons | PASS |
| Separate hash status and failure propagation | PASS |
| Admission and pre-draft token validation | PASS |
| Keyed history and persistent cue staging | PASS |
| Cost-aware LIN4/LIN6 selector | PASS |
| Alternating order and useful-token accounting | PASS |
| Eight independent continuation views | **FAIL** |
| Complete fold-mode consistency | **FAIL** |

### P0 — The continuation differential can reject a perfect candidate

`tests/gemma4_retree_bench.c:1063–1069,1360–1379`
`host/llb_gemma4.h:1314–1322`

The control arm hashes the entire SWA ring, then decodes 16 tokens. Reset clears cursor and frame state while retaining those KV writes. Treatment prefill does not overwrite the newly populated suffix rows.

Consequently, the second initial-state hash can differ before DualGate executes.

Restore an identical captured allocation state, or deterministically initialize inactive rows in both arms. Preserve the direct post-probe decode.

### P0 — Eight probe identities share one continuation

`tests/gemma4_retree_bench.c:1381–1405`
`host/llb_gemma4_retree.h:1956–1989`

All eight probes receive the same target runtime, KV allocation and hidden anchor. Lane-specific history exists, but the experiment does not establish isolation across eight distinct suffix continuations.

### P1 — Linear escape retains the old folding predicate

`host/llb_gemma4_retree.h:720–724,1747,1801–1804`
`host/llb_gemma4_mtp.h:906,924,1027,1375`

ReTree computes effective folding correctly. Its linear escape calls the unchanged MTP implementation, whose borrower and graph keys still inspect allocation folding alone.

The CPU oracle independently passed 1,218/1,218 attention comparisons and 756/756 positional negative controls. Preserve those results.

[W2-3 receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-retree-dualgate/w2_retree_cpu_receipt.json)

## 3. W2-4 — `aef18b27` — VERIFIED-BANK (CPU/Armed-GPU)

All requested Round 3A regressions are closed for the CPU comparator and inspected GPU dispatch.

I independently reconstructed the three-key product using the original FP32-rounded inputs, 70-digit decimal arithmetic and the closed-form largest singular value of its two-dimensional restriction.

| Measurement | Result |
|---|---:|
| Previous QR guard | 999.99993104 |
| Independent mathematical norm | 1000.000088534689 |
| New recorded upper bound | 1000.00008859 |
| Frozen threshold | 1000 |
| Spill | **YES** |

`host/llb_qwen_gdn_unroll.h:300–315,358–376,405–478,782–786`

The correction consistently constructs FP64 coefficients, includes remaining Jacobi off-diagonal terms, adds measured QR projection residual contributions and initializes `plan_kappa` unconditionally.

`tests/test_qwen_gdn_unroll.c:1731–1795,1846`

The GPU harness now exercises transactional overflow rejection, fallback-enabled `8→4` replay, exact `8→0` restoration and finite output comparison.

My CPU rerun reproduced the 20/26/42/74/83 spill counts at horizons 1/2/4/7/8 and zero failures.

**Scope qualification.** This certifies the comparator against the requested regression suite. The floating-point inflation formula still lacks a general formal rounding-error proof. The randomized trials at `tests/test_qwen_gdn_unroll.c:1408–1413` adapt thresholds to individual norms, so they should not be described as 100 independent trials at the fixed 1,000 boundary.

[W2-4 receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json)

## 4. W3-PI — `82d2f95f` — NEEDS-FIX

**Critical GPU execution blocker.**

`tests/test_qwen_gdn_unroll.c:1544–1548` calls the one-step verifier with all three log destinations set to `NULL`.

The pinned kernel unconditionally writes those destinations.

| Kernel location | Destination |
|---|---|
| `host/llb_qwen_gdn_deferred.cuh:84` | `delta_log` |
| `host/llb_qwen_gdn_deferred.cuh:88` | `alpha_log` |
| `host/llb_qwen_gdn_deferred.cuh:91–93` | `k_log` |

The first one-step output comparison therefore contains invalid device stores. Allocate separate valid reference logs or implement a genuinely log-free verifier specialization.

### Gate disposition

| Gate | Finding |
|---|---|
| CPU exact prefixes | 17/17 PASS |
| CPU finiteness | PASS |
| Genuine XOR/Hamming-one control | PASS |
| CPU negative controls | 4/4 PASS |
| M=7 total recovery | 12.208 MiB ≤ 13 MiB |
| M=8 total recovery | 13.523 MiB ≤ 14 MiB |
| Equal-weight 4,000-resample CI90 | PASS |
| GPU Gate A | **BLOCKED** |
| Gate C enforcement | **INCOMPLETE** |

Two additional corrections are necessary.

- `tests/test_qwen_gdn_unroll.c:1599–1614` times query/output computation only in the deferred treatment. Both controls omit that work, biasing the throughput comparison.
- `tests/test_qwen_gdn_unroll.c:1644–1654` assigns every intermediate result `KILL`, collapsing the frozen unresolved region. Invalid bootstrap returns can also leave per-regime statistics uninitialized before subsequent reads at lines 1623–1640.

The CPU mechanism and memory result remain bankable independently.

[CPU receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json) · [Frozen preregistration](file:///home/omen/worktrees/minsky-omega-lab/omega/prereg/2026-12-26-w3-gdn-deferred.md)

## 5. W3-PII — `5e4b665b` — NEEDS-FIX

**The physical allocation repair passes.**

`host/llb_kv_view.h:488–512` establishes the complete reserved-span bound.

\[
64+4(672)=2752>2048
\]

The original counterexample is rejected. The exact-boundary configuration \(64+4(496)=2048\) succeeds.

Transactional host staging at `host/llb_kv_view.h:603–619` and captured-epoch publication at `host/llb_gemma4_join_hogwild.h:627–658` address the previous partial-board mutation.

My CPU rerun confirmed the 408-byte execution plan and zero immutable-key changes.

| CPU inverse-rotation comparison | Maximum error |
|---|---:|
| Three-branch JOIN | 3.350e−05 |
| View A, Δ=24 | 1.296e−05 |
| View B, Δ=96 | 7.972e−06 |
| Four-worker Hogwild | 1.824e−05 |

### Remaining GPU verification defect

`tests/test_gemma4_join_hogwild.c:1283–1298,1312–1356,1393`

The parity check uses a flat view with zero rotation displacement. The actual two-view test constructs different displacements, initializes both query vectors to zero, launches the kernel and measures elapsed time.

It never checks the two resulting attention vectors. The immutable-key comparison covers only the preceding single-view decode’s layer-zero prefix. Multiple CUDA and decode return values are ignored.

Since \(R_{-\Delta}0=0\), this experiment cannot distinguish correct inverse rotation from omitted or incorrectly signed rotation.

**Required repair.** Use nonzero queries, compare both reduced outputs against independent references, verify unchanged shared keys around the multi-view operation and propagate all failures.

[W3-PII receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-join-hogwild/w3_inv_qrot_cpu_receipt.json)

## 6. W3-2 — `3f7eaa8c` — NEEDS-FIX

The typed identity and anchored traversal repairs substantially improve the STM.

The receipt records 79 passing checks, 100 successful adversarial episodes, six verified multi-file rollbacks and successful recovery after a real mid-publication `SIGKILL`.

`tests/test_world_stm_society.c:822–913` contains the requested publication, Merkle, state-persistence and termination fixtures.

Three implementation gaps remain.

| Location in `host/llb_world_stm.h` | Finding |
|---|---|
| `216–219` | Reserves `.wstm` and `.wstm.*`, leaving other `.wstm*` names permitted. The original invisible-member fixture is closed. |
| `615–624,702–706,1858–1864` | Journal and replacement publication lack file and directory durability synchronization. |
| `1060–1064,1236–1246,1976–1988` | Rollback consumes preimages, initialization removes an existing journal, and failed rollback can be followed by unconditional journal removal. |

The latter two findings prevent a durable recovery guarantee. A process termination during recovery can leave the next recovery attempt without its original preimages.

**Required repair.** Preserve rollback material until verified recovery completes, restore an existing journal before initialization, enforce persistence ordering and retain the journal on any rollback failure.

[W3-2 receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-world-stm/w3_world_stm_receipt.json)

## 7. W3-PIII — `f32a63bd` — NEEDS-FIX

The proof solver and arithmetic repairs pass inspection.

| Requirement | Result |
|---|---|
| 17-goal bounded solver, 4,096 steps | `BOUND_EXHAUSTED`, upper bound 7,200 |
| Complete solver | `OPTIMAL`, 5,200 |
| Checked signed-128 arithmetic | PASS |
| Independent patch oracle 1,337 | PASS |
| Oracle bound into goal CID | PASS |
| C11 raw-kind allowlist | PASS |
| Problem CID comparison | PASS |
| Pinned Python bridge suite | 13/13 PASS |
| Canonical witness independence | **FAIL** |

The independently verified shared-library SHA-256 is

```text
9e2946b10f9f0491ae44f41f060efe30faf122489f79901caf9411f4b58ade28
```

### Reproduced witness-registry collision

`omega/w3_proof_witnesses/c11_evidence_bridge.py:172–185,629–635`

The registry uses `len(self._branch_to_wid)` as its next identifier. In-place merge can import a sparse mapping.

I reproduced the following using the pinned Python source loaded directly into memory and the verified shared library.

| Operation | Observed result |
|---|---|
| Source registry assigns branch B | ID 1 |
| Merge into empty destination | `{1: 'B'}` |
| Register fresh branch C | ID 1 |
| Query original B | ID 1 |
| Destination reverse mapping | `{1: 'C'}` |
| Independent support count | 1 instead of 2 |

A second independent check showed that raw ingestion of ID 0 followed by registration of a fresh named branch also reused ID 0.

**Required repair.** Allocate the first genuinely unused identifier, reserve IDs observed through every ingestion path and validate the complete bidirectional mapping before mutating evidence during merge.

[W3-PIII receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json)

## 8. W1-A — Live silicon — NEEDS-FIX

### Run 1 silicon results independently confirmed

The underlying suffix-batch mechanism clears the measured throughput, storage and recorded exactness gates.

| Metric | Run 1 | Verdict |
|---|---:|---|
| Compute-sanitizer memcheck | 0 errors | PASS |
| Added KV | 0 B | PASS |
| Non-KV scratch | 8.185 MiB | PASS |
| Exact differentials | 12/12, 420 transitions | PASS |
| Maximum exact logit difference | 0.000e+00 | PASS |
| Lane permutation | 0.000e+00 | PASS |
| Token and NaN sibling poison | 0.000e+00 | PASS |
| Parent restoration | 16/16, 0 B copied | PASS |
| Winner promotion across wrap | 48/48 | PASS |
| Repulsive censor | 0/16 strong flips | **FAIL** |

The winner-promotion result covers lanes 0, 3 and 7 at positions 2047→2079. Round 0’s broader requirement to promote every lane and verify EOS/budget clipping remains incompletely evidenced.

### Independent throughput reconstruction

I recomputed the paired median ratios and percentile CI90 from the seven recorded throughput rounds using the harness’s SplitMix64 seed `20261016` and 4,000 resamples.

| Arm at context 4,096 | tok/s | Speedup | CI90 | Gate |
|---|---:|---:|---:|---|
| Serial B=1 | 138.513 | 1.000× | — | Reference |
| Suffix B=1 | 134.417 | 0.971× | [0.970, 0.972] | PASS |
| Diverse B=4 | 345.208 | **2.493×** | [2.489, 2.495] | PASS |
| Identical B=8 | 539.523 | 3.898× | [3.890, 3.900] | PASS |
| Diverse B=8 | 490.219 | **3.539×** | **[3.531, 3.542]** | PASS |
| Agency α=0.35 | 489.480 | **3.533×** | [3.527, 3.538] | PASS |

The B=1 throughput regression is approximately 2.893%, inside the frozen 3% limit.

**The routing result is especially significant.** The independent uniform-routing model predicts

\[
E[U_8]=128\left[1-(1-8/128)^8\right]=51.620.
\]

Run 1 measured 27.430 unique experts for diverse B=8. That is approximately 46.9% fewer unique experts than the uniform model predicts. This supports the correlated-routing explanation for exceeding Round 0’s 2.86× projection.

The AIM-516 \(H_{128}\) agency arm independently records \(U_8=27.562\), eight unique trajectories and `div64=0.7651`.

[Run 1 JSON](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) · [Run 1 GPU log](file:///tmp/minsky-omega-build/w1-suffix-batch/gpu_run.log)

### Run 2 source review

| Polish | Inspection | Disposition |
|---|---|---|
| B=1 Q8_SPLIT dispatch | `host/llb_gemma4_suffix_batch.h:856–889` | Correctly routes fast B=1 through ordinary linear dispatch. |
| Open-ended censor prompt | `tests/gemma4_suffix_batch.c:781–856` | Uses a clean LRU implementation prompt and 32 generation steps. |
| Matched floor/candidate KL | `tests/gemma4_suffix_batch.c:865–938` | Correctly compares eight lanes × four teacher-forced positions against exact reference. |

The physical-slot helper and geometry admission still preserve the ring-slack invariant at `host/llb_gemma4_mtp.cuh:1834–1838` and `host/llb_gemma4_suffix_batch.h:518–537`.

Two outstanding certification defects remain.

1. `tests/gemma4_suffix_batch.c:856` records tiny-bias flips but omits them from the acceptance predicate. The changed prompt and new thresholds also require a dated, hashed preregistration amendment.
2. `tests/gemma4_suffix_batch.c:931–932,1324–1337` defaults the KL ratio to 1 when floor KL is zero and excludes fast numerical quality from the overall acceptance decision. A diagnostic KL measurement alone does not satisfy the shared v2 numerical gate.

The Run 1 receipt explicitly reports `overall_pass=false`. Its binary digest differs from the currently available rebuilt executables. The Run 2 log remained empty at the last check.

**Bank the measured throughput and recorded isolation results separately. Withhold integrated certification until the revised harness produces a passing silicon receipt.**

## SUMMARY

| # | Deliverable | Certification | Decisive evidence |
|---:|---|---|---|
| 1 | W1-B `f90969ed` | **NEEDS-FIX** | `llb_oecp2.h:2247–2266` — conflict premise unbound |
| 2 | W2-3 `22101eb1` | **NEEDS-FIX** | `gemma4_retree_bench.c:1360–1405` — inequivalent initial allocations and shared continuation |
| 3 | W2-4 `aef18b27` | **VERIFIED-BANK (CPU/Armed-GPU)** | Three-key regression caught, 467/467 independent CPU checks |
| 4 | W3-PI `82d2f95f` | **NEEDS-FIX** | `test_qwen_gdn_unroll.c:1544–1548` — null CUDA log destinations |
| 5 | W3-PII `5e4b665b` | **NEEDS-FIX** | `test_gemma4_join_hogwild.c:1335–1356` — zero-query timing without multi-view output verification |
| 6 | W3-2 `3f7eaa8c` | **NEEDS-FIX** | `llb_world_stm.h:1061,1238,1978–1982` — recovery can discard required undo material |
| 7 | W3-PIII `f32a63bd` | **NEEDS-FIX** | `c11_evidence_bridge.py:178–184` — independently reproduced witness-ID collision |
| 8 | W1-A Run 1 + V2 | **NEEDS-FIX** | `gemma4_suffix_batch.c:856,931–932,1335–1337` — censor failure and incomplete numerical gate |