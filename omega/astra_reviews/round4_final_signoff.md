# ASTRA ROUND 4 — Final Minsky-Omega campaign certification

**Verdict — BANK the component results and unified compilation milestone. HOLD unconditional v1.0 production certification.**

Four RTX 3090 component experiments have credible live receipts. Four Linux multiprocess experiments have earned their respective verification tiers. The 13-header integration passes its compilation and recorded assertion gates.

I found **three consequential gaps** during independent verification.

| Finding | Consequence |
|---|---|
| **ReTree's eight supposedly distinct suffixes tokenize to the same first token.** | Round 3B §2 remains open. Hold GPU clearance for that differential. |
| **W4 embeds the older seven-header snapshots and permits an aborted worker's GDN log to accompany another worker's publication.** | The seven-stage demonstration passes, but cross-domain transactional correctness remains unproven. |
| **The deferred GDN receipt omits the underlying paired block timings.** | `PASS_SPEED` is supported by the recorded native benchmark. Its confidence intervals cannot be independently regenerated from the retained data. |

I modified no files, acquired no GPU locks, and made no GPU calls. All independent executions used CPU-only verification.

## 1. Master unified engine — `8cc5f3bc`

**Disposition — VERIFIED-BANK (CPU / ARMED-GPU), with outstanding integration qualifications.**

I verified the exact Git commit `8cc5f3bc4249d59f618c7488b86f66095a531e8f` against the [integration receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/v1-unified/v1_unified_integration_receipt.json), [integration summary](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/v1-unified/SUMMARY.md), and [Round 3B certification](file:///home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/round3b_final_certification.md).

### Independent integration checks

| Check | Recomputed result | Verdict |
|---|---:|---|
| Required umbrella headers | 13/13 | PASS |
| Git source blob SHA-256 and byte lengths | 30/30 | PASS |
| Compiled artifact SHA-256 and byte lengths | 50/50 | PASS |
| Pre-GPU artifact SHA-256 and byte lengths | 3/3 | PASS |
| Total receipt digest entries | **83/83** | PASS |
| Independent Clang/GCC C11 syntax checks, including CUDA-driver configuration | 4/4 | PASS |
| Recorded execution logs | 46/46 | PASS |
| Clang checks | 76,170 | PASS |
| GCC checks | 76,170 | PASS |
| Sanitized checks | 75,981 | PASS |
| Additional NVCC host umbrella checks | 51 | PASS |
| **Total recorded assertions** | **228,372** | **PASS** |
| Distinct Minsky-Omega `sm_86` kernels with zero spills | **59/59** | **PASS** |

The assertion total is independently reconciled from the individual logs. It includes repeated suites across configurations.

I parsed the six NVCC logs under `/tmp/minsky-omega-build/v1-unified/logs/`. They contain 98 emitted entry occurrences and 84 distinct kernels. All 59 campaign kernels have zero spill loads and stores. The broader compilation also contains 25 pre-existing Gemma MTP kernels, including `g4m_lm_f32_argmax_smallm` with 20 B of spill stores and 20 B of spill loads.

The ledger's **59/59** claim is valid within its named campaign kernel set.

### Round 3B closure audit

| Closure | Exact pinned source | Certification |
|---|---|---|
| OECP-2 stale-world publication | `8cc5f3bc:host/llb_oecp2.h:2247–2350` | **PASS with interface qualification** |
| Nonzero concurrent MultiView | `8cc5f3bc:tests/test_gemma4_join_hogwild.c:1314–1463` | **PASS** |
| WorldSTM recovery | `8cc5f3bc:host/llb_world_stm.h:1056–1275` | **PASS for demonstrated process recovery** |
| DualGate continuation differential | `8cc5f3bc:tests/gemma4_retree_bench.c:1348–1494` | **PARTIAL — distinct suffix requirement fails** |

**OECP-2.** The implementation authenticates the sealed child, workspace, bound controller, applicable parent premise inheritance and evidence root before recording conflict nogoods. The regression test preserves the existing ten nogoods under spoofed publication and reaches eleven under genuine conflict. Capacity exhaustion is handled explicitly and translated to `OECP2_ERR_FRAME_TOO_LARGE`. Unflagged legacy manifests remain accepted under the exact evidence-union rule.

**WorldSTM.** The reserved-prefix check, existing-journal replay, preimage preservation and publication `fsync` calls landed. The new test exercises genuine `SIGKILL` followed by reinitialization and Merkle comparison. However, initialization resets the persisted epoch to one, and rollback directory operations lack complete parent-directory durability ordering. The evidence supports process-crash recovery. Power-loss durability and monotonic restart semantics remain open.

### ReTree — independently reproduced blocker

The 30-layer KV zeroing before both prefills landed. The linear fallback also synchronizes `kv_folded` in `host/llb_gemma4_retree.h:1745–1758`.

The remaining defect is in the following pinned statement at line 1397.

```c
lane_prompt[np_l++] = (nsfx > 0) ? sfx[0] : prompt[(l + 1) % np];
```

I executed the exact pinned Gemma tokenizer against the actual model's GGUF metadata on CPU. The tokenizer source SHA-256 was `42264f51601cf6993cec2800dd493c7bcc0e1a899fdf64c022ffcbe24ee99264`.

| Requested suffix | Encoded tokens | Token actually appended |
|---|---|---:|
| `" 1"` | 236743, 236770 | 236743 |
| `" 2"` | 236743, 236778 | 236743 |
| `" 3"` | 236743, 236800 | 236743 |
| `" 4"` | 236743, 236812 | 236743 |
| `" 5"` | 236743, 236810 | 236743 |
| `" 6"` | 236743, 236825 | 236743 |
| `" 7"` | 236743, 236832 | 236743 |
| `" 8"` | 236743, 236828 | 236743 |

**Actual distinct continuation count is 1/8.**

The deterministic duplicate-state guard at line 1409 should reject the second identical continuation. Append the complete encoded suffix and establish eight distinct token sequences before launching the differential.

The [ReTree receipt directory](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-retree-dualgate/) still contains only the CPU receipt and summary. No live RTX 3090 JSON has landed.

The CPU results remain bankable. I reproduced 83/83 test checks, 1,218/1,218 attention comparisons and 756/756 wrong-position controls.

---

## 2. W1-A — Live suffix batching

**Disposition — VERIFIED-BANK (LIVE RTX 3090).**

[Run 2 receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) · [Summary](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-suffix-batch/SUMMARY.md)

The recorded executable's SHA-256 matches the retained binary.

| Artifact | SHA-256 |
|---|---|
| `2607ad63:tests/gemma4_suffix_batch.c` | `e4f16963c063a3aa730750b2171e1232777b6260bf6a199431b56c64ed3df7db` |
| `2607ad63:host/llb_gemma4_suffix_batch.h` | `07a18f15c11b590befbd24c5e8f94b0360d401247645096c5a919f3559cddccc` |
| Executed binary | `bf82877aa92b17254696271ea53a05ea3c9eb914303e7d706a872040b569eabf` |

The receipt identifies the branch and binary. Its JSON lacks a commit SHA, and the Git commit postdates the completed Run 2 log by approximately 27 seconds. The artifacts match their recorded digests, with a remaining source-to-binary provenance qualification.

### Independent paired bootstrap

I reproduced the algorithm in `2607ad63:tests/gemma4_suffix_batch.c:79–105` using the raw `round_tok_s` arrays, seven paired rounds, SplitMix64 seed `20261016`, 4,000 resamples and sorted indices 199 and 3799.

The implementation uses a median of paired ratios for the point estimate and a bootstrap ratio of summed throughputs for the interval.

| Arm | Median tok/s | Recomputed speedup | Recomputed CI90 |
|---|---:|---:|---:|
| Serial control | 138.501 | 1.000× | — |
| B=1 | 136.843 | 0.988174× | [0.987563, 0.989444] |
| B=4 | 344.981 | 2.489788× | [2.488808, 2.494972] |
| **B=8 diverse** | **490.223** | **3.539491×** | **[3.536124, 3.545404]** |
| **B=8 Agency, α=0.35** | **491.237** | **3.540277×** | **[3.531868, 3.541858]** |

**All requested rounded speedups and confidence intervals reproduce.**

### Correctness, isolation and memory

| Check | Independently reconciled result |
|---|---|
| Implemented gate conjunction | 8/8, `overall_pass=true` |
| Compute-sanitizer | 0 errors in recorded smoke runs |
| Additional KV | 0 B |
| Scratch | 8,582,488 B = 8.184898 MiB |
| Agency bank | 61,440 B total across eight lanes |
| Differential | 12/12 cases, 420 greedy transitions, zero mismatches |
| Observed maximum logit difference | 0.000e+00 |
| Lane permutation and token/NaN poison | 0.000e+00 |
| Parent-abort continuation | 16/16, 0 B copied |
| Ring-wrap winner promotion | 48/48, maximum difference zero |
| Repulsive censor | 0 graph resets, tiny η 0/32, strong η 18/32 |
| Agency greedy diversity | 8/8 unique trajectories |

Five qualifications survive.

1. The 420 transitions establish greedy agreement. Full logit comparisons cover the 66 terminal lane vectors in the differential cases.
2. Winner promotion covers lanes 0, 3 and 7. Other lanes and explicit EOS clipping remain outstanding.
3. The repulsive gate does not explicitly require the tiny-η result.
4. The eight-gate conjunction at `tests/gemma4_suffix_batch.c:1325–1337` excludes KL and memcheck. Those results have separate evidence.
5. The diverse throughput arm uses controlled divergent inputs. Agency trajectory diversity comes from separate greedy telemetry.

The fast-mode KL calculation independently gives

\[
\frac{0.03004207412}{0.03049742270}=0.9850693.
\]

That is a favorable **32-position diagnostic**. Both fast paths agree with the exact reference on 30/32 greedy positions. The complete 2,304-position quality battery and its confidence-bound gate remain outstanding under [v2core](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/tools/v2core.py) and the [elpis margins](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md).

**Bank the aggregate decoding throughput result. Keep task accuracy and full-distribution numerical quality open.**

---

## 3. W3-PI — Deferred GDN commit

**Disposition — VERIFIED-BANK (LIVE RTX 3090), recorded `PASS_SPEED`.**

[Live receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json) · [Summary](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/SUMMARY.md)

The exact commit `2a7bbdf43f62eb57101bf0dbd2f2434922c18771` precedes the silicon execution. Its nullable log stores and symmetric query/output verification landed before the run.

The retained binary matches SHA-256 `35aa6ddd67b263d11639e3b3b9bae437575f9a7b1e6f5c45ca7b154a51a742a0`.

### Gates A and B

| Gate | Verification |
|---|---|
| GPU prefixes `r=0..7` | 8/8 exact |
| GPU output sequence | 7/7 exact |
| Incorrect-prefix and bit-flip controls | 2/2 caught |
| Nonfinite values | 0 |
| CPU prefix replay | 17/17 exact |
| CPU negative controls | 4/4 caught |
| Compute-sanitizer | 0 memory errors |
| Native benchmark | Exit 0, `PASS_SPEED` |

The instrumented benchmark exited 1 because its timing gate failed under instrumentation. The sanitizer itself reported zero errors. Both facts should remain visible.

The independent storage calculation is

\[
4 \times 24 \times (16 \times 128 + 32 \times 128 + 32)
=592,896\ \text{B/token}.
\]

| Recovery allocation | Bytes | MiB |
|---|---:|---:|
| Seven-token innovation log | 4,150,272 | 3.958 |
| Convolution recovery allocations | 8,650,752 | 8.250 |
| **Total** | **12,801,024** | **12.208** |
| Six additional recurrent snapshots | 301,989,888 | 288.000 |

**Gate B passes the 13 MiB ceiling.** The 72.76× reduction applies to the recurrent log alone. Comparing the entire listed deferred allocation against the 288 MiB ring gives 23.59×.

### Gate C — statistical audit

| Floor | Recomputed mean of published regime ratios | Recorded pooled ratio | Recorded CI90 | Speedup |
|---|---:|---:|---:|---:|
| A — snapshot ring | 0.439867 | 0.4399 | [0.4357, 0.4436] | 2.27× |
| B — backup and replay | 0.641633 | 0.6417 | [0.6370, 0.6460] | 1.56× |

Both recorded pooled upper bounds clear 0.95. The largest individual regime upper bounds are 0.5187 and 0.9555, also within the preregistered 1.05 limit.

**The requested independent 4,000-resample CI reconstruction is impossible from the retained files.**

I inspected `2a7bbdf4:tests/test_qwen_gdn_unroll.c:1155–1190`, the exported receipt, native stdout and `/tmp/minsky-omega-build/rtx3090-logs/gdn_native_raw.json`. The implementation performs the correct paired, within-regime resampling and equally weights `r∈{1,4,7}`. It retains the 135 individual timings only in memory.

The native raw JSON SHA-256 is `fb44fc138f64d7276b3be1eda952dc84e4e0089facff970890cd7cac3fe60d12`. It contains the derived statistics.

The speed verdict is credible at the primitive level. Future receipts must retain the paired measurements. The current experiment uses real model-derived decay parameters and constructed recurrent inputs across 768 heads. A live 24-layer Qwen solving session remains unverified.

---

## 4. W3-PII — Concurrent inverse query rotation

**Disposition — VERIFIED-BANK (LIVE RTX 3090).**

[Live receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json) · [Summary](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-join-hogwild/SUMMARY_INV_QROT.md)

The relevant test and implementation blobs are identical between `ef188c8305226ddc599380c72e9875f8de1abee5` and `8cc5f3bc`.

The live binary matches SHA-256 `bcfe94427a37263ee0e3d9471afb9cf590be759f74f18e275f29b17da94d775e`.

| Check | Result |
|---|---:|
| Loaded Gemma-4 model | 15.91 GiB, 30 layers |
| Concurrent views | B=2, Δ=+24 and +96 |
| Seeded FP16 SWA slots | 384 |
| Compared reduced output elements | 8,192 |
| Recorded maximum absolute error | **2.421439e−8** |
| Key-buffer comparison | 1,572,864 B unchanged |
| `keys_imm` | 1 |
| Recorded sanitizer errors | 0 |
| CPU checks rerun | 55/55 |

I independently reproduced the nonzero CPU oracle controls using the pinned seeded vectors.

| Negative control | View 1 | View 2 |
|---|---:|---:|
| Unrotated | 0.0733077191 | 0.0512257833 |
| Wrong rotation sign | 0.0652703089 | 0.0687203589 |

The immutable key comparison and read-only implementation support the zero-key-write claim. The comparison establishes unchanged bytes without a hardware store counter.

**The two recorded latency numbers have different scopes.**

- **10.240 µs** measures the two-view flash-decode kernel for one layer. Its timer excludes reduction.
- **55.296 µs** measures physical rebasing of three 64-token fragments across the 25 SWA layers.

See `tests/test_gemma4_join_hogwild.c:1397–1410` and `host/llb_gemma4_join_hogwild.h:579–607`.

The receipt establishes a concurrent primitive operating on seeded layer-zero inputs with the real model loaded. It does not establish a 5.4× end-to-end JOIN speedup. The flat-view log's `ref=100 view=100` is one matching token ID, not 100 independent parity cases.

---

## 5. W2-2 — QJL and TurboQuant

**Disposition — VERIFIED-BANK (LIVE RTX 3090), optional codec.**

[Live receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-turboquant-qjl/w2_qjl_rtx3090_receipt.json) · [CPU receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json)

The binary for `27f44f7043c79e090f3c0bebffcbb4c027475260` matches SHA-256 `266c79539465db155973a7082cd6e390ef4ff75fd2a94e8ddcc7b92f4863625f`.

| Check | Result |
|---|---:|
| Compute-sanitizer | 0 errors |
| SWA `H-Q8_0+1b QJL`, W=1,024 | 1.257285e−8 maximum error |
| Global `TQ-3.5`, context 4,096 | 1.0252e−5 maximum error |
| Global split-K kernel | 341.668 µs mean |
| Independent CPU suite | 27/27 |
| Hybrid synthetic router | 0/120 flips, 16/16 greedy |
| Forced active-SWA `TQ-3.5` | 92/120 flips, 3/16 greedy |

The GPU comparisons in `27f44f70:tests/test_gemma4_qjl.c:1242–1403` use generated tensors and the checked head-zero output. The latency averages 100 split-K launches and excludes host reduction.

**Keep the hybrid codec available. Kill active-window `TQ-3.5` as a default.** Full 30-layer perplexity, real router stability, and sustained decoding efficiency remain unmeasured.

---

## 6. W3-PIII and W4 — Proof transfer and unified execution

### W3-PIII — Sparse witness collision closed

**Disposition — VERIFIED-BANK (MULTI-PROCESS LINUX).**

[Proof receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json)

I verified `d38dadd1e102a9144a269cada7b75c25f80d2bfc` directly, including the bridge implementation and its sparse merge regression.

`omega/w3_proof_witnesses/c11_evidence_bridge.py:174–201,535–544,654–778` allocates the lowest unused witness ID and validates the bidirectional registry before mutating C11 evidence state.

| Check | Result |
|---|---:|
| Python suite independently rerun | **16/16** |
| C11 recorded suite | **98/98** |
| Sparse merge regression | Existing witness 1, new witness 0, count 2 |
| Single-bit tamper rejection | 1,856/1,856 |
| Fake `print(x)` rejection | 105/105 |
| Witness wire size | 32 + 96 + 40 + 64 = **232 B** |
| Recorded `AF_UNIX` median RTT | 11.62 µs |

**Round 3B §7 is closed.**

One numerical correction remains. The published 59,568.88× ratio uses an earlier 13,819,980 B transfer. The latest W1-B warm transfer is 13,822,036 B, giving **59,577.74×** relative to a 232 B witness. These operations also convey different information. A checked lemma can avoid a migration when its prerequisites already exist at the receiver.

### W4 — Seven-stage multiprocess integration

**Disposition — VERIFIED-BANK (MULTI-PROCESS LINUX), scoped demonstration.**

[W4 receipt](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w4-unified-engine/w4_unified_e2e_receipt.json)

I verified the exact commit `3db3b6075de9d835e84890b6ae7d870a5af7182f` and compared all seven embedded headers by content.

| Embedded header group | Matching snapshot |
|---|---|
| Continuation and OECP-2 | `f90969ed` |
| Deferred GDN | `82d2f95f` |
| KV view and JOIN/Hogwild | `5e4b665b` |
| WorldSTM | `3f7eaa8c` |
| Proof DAG | `f32a63bd` |

**W4 embeds the pre-Round-3B snapshots.** Four headers remain byte-identical to master. OECP-2, WorldSTM and ProofDAG differ. The later Python sparse-registry repair is outside this harness.

The recorded **92/92** checks are supported. The harness runs three worker processes and a separate migration daemon, performs a real GCC build, and completes all seven stages. I independently replayed its CPU GDN fixture at `r=5` and recovered zero differing bytes across 50,331,648 B.

Four architectural boundaries prevent broader certification.

| Boundary | Pinned evidence |
|---|---|
| **Winner/log ownership** | `test_minsky_omega_v1_e2e.c:637–654,951–980` aborts Worker 1 and subsequently uses its GDN log when publishing Worker 2. Epoch and length checks do not establish branch ownership. |
| **Atomic publication** | `llb_minsky_omega_v1.h:264–319` commits the filesystem before GDN and continuation publication. Later failure paths return without coordinated rollback. |
| **Communication accounting** | Three witnesses occupy 696 B, while Worker 1 also transfers 4,743,168 B of deferred GDN data through the socket. Routine KV migration is zero by construction. |
| **Live decoding** | The margin, token accounting, KV fixture and next-token value are generated or supplied by the harness. The 3,446,214 B migration verifies restoration at position 48 with token 1337. There is no subsequent live model inference. |

The purported one-bit `delta_log` corruption check also flips the reference state in the test. That establishes detection of a state mismatch and leaves direct corrupted-log injection untested.

**W4 demonstrates useful process integration. A transactional neural computer requires winner-bound recurrent state and recoverable cross-resource publication.**

---

## 7. Architecture and ledger corrections

I reviewed the latest available versions of both documents.

| Document | SHA-256 |
|---|---|
| [MINSKY_OMEGA_ARCHITECTURE.md](file:///home/omen/worktrees/minsky-omega-lab/omega/MINSKY_OMEGA_ARCHITECTURE.md) | `705f1ce9cf937efe1165c155f18755da34a42b44b836311c83ad56fc1a2edf26` |
| [AUTORESEARCH_LEDGER.md](file:///home/omen/worktrees/minsky-omega-lab/omega/AUTORESEARCH_LEDGER.md) | `395c43b99f5f5e37ad60771d7ede16c7e14206d76f5ae82f7826e0a1a6875f4e` |

**I cannot certify zero overstatement in their current form.** The most important corrections are below.

| Location | Required correction |
|---|---|
| Architecture lines 13, 164, 234 | Remove blanket Round 3B closure until the ReTree tokenization error is corrected. |
| Architecture lines 145, 152–153 | Distinguish KL diagnostic coverage, inverse-rotation timing scope and generated codec inputs. |
| Architecture lines 161–164 | Separate standalone counts from unified reruns. W1-B is 23,977 standalone and 23,980 unified. WorldSTM is 79 standalone and 83 unified. |
| Architecture lines 209–214, 263 | Identify constructed GDN inputs, supplied margins, accounting tokens, additional GDN wire traffic, and the W4 publication boundary. |
| Architecture line 229 | The C11 evidence bridge exists. The pinned W1-C cognition harness still contains its Python Belnap path at `c28f959:omega/w1_cognition/minsky_cognition.py:899,942`. |
| Ledger rows 31–43 | Correct the gate membership, ReTree closure, W4 snapshot lineage and master-wide closure wording. |
| Architecture abstract and conclusion | Distinguish the 3.958 MiB recurrent log from 12.208 MiB total recovery storage. Correct or explicitly source the witness comparison denominator. |

The offline cognition result remains useful. TB20 replay improves from 6/20 to 7/20 under incumbent-preserving selection. Pure zero-tool W1A remains at 14/30 against flat 14/30 while consuming 15.23% more wall time.

Live W1B AIME 2025, the four-task Podman smoke, full TB20, SWE-bench solving and ReTree GPU evaluation remain open. The Colab BF16 receipt directory is empty. The externally reported HTTP 503 blocker has no independent receipt here.

### Receipt integrity

The SHA-256 of the ordered `sha256sum receipts/*/*.json` output, computed from the lab's `omega` directory, is

`0d255017975767f2e7cd08ed9548891a6528f3f2b65696360df17edd57f1c8b3`

This covers all 17 supplied JSON receipts. The final matrix below gives the individual SHA-256 prefixes and direct evidence paths. Several campaign receipts and document revisions remain local artifacts outside the lab's committed HEAD. Their current content is pinned by these hashes.

## Ceiling 6.0 — Three highest-leverage next steps

### 1. Make one accepted branch own every committed resource

Rebuild W4 against the exact unified headers and integrate the `d38dadd1` bridge. Bind `LlbExecPlan`, `LlbContinuation`, GDN logs, evidence roots and WorldSTM transactions to the same branch identity, world epoch and accepted prefix.

Implement recoverable publication across these resources. Inject failure after every publication boundary and verify that restart exposes either the previous complete state or the accepted complete state. Include mismatched-worker GDN logs and the corrected eight-suffix DualGate differential.

This is the most important remaining correctness work.

### 2. Run complete neural sessions under frozen paired gates

Wire suffix batching and inverse rotation into the live 30-layer Gemma path, and deferred GDN commit into the live 24-layer Qwen path. Measure complete inference sessions including reductions, projection, routing, scheduling, rejected work, synchronization and migration.

Freeze the numerical and performance gates before execution. Retain individual block timings, source and binary digests, model hashes, token tapes and paired outcomes. Complete the 2,304-position quality battery and evaluate end-to-end AIME 2025, TB20 and SWE-bench performance at matched time and token budgets.

Use the existing [Verdict Gates v2](file:///home/omen/agent-lib/entries/verdict-gates-v2.md), [tolerance doctrine](file:///home/omen/agent-lib/TOLERANCE-DOCTRINE.md) and [elpis margins](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md).

### 3. Learn outcome-RLVR policies over verified execution

Expose branching, stopping, tool escalation, witness transfer, rollback and winner selection as policy decisions. Train on separate development tasks using independently verified outcomes and charge the policy for every generated token, tool invocation, rejected trajectory and elapsed second.

Keep publication legality, proof checking and transactional constraints deterministic. Freeze the learned controller before evaluating it against fixed heuristics and flat inference. Keep TDB items strictly evaluation-only.

The decisive Ceiling 6.0 metric should be **verified problems solved per fixed resource budget**, accompanied by paired uncertainty and failure attribution.

## SUMMARY

The matrix follows the twelve experimental and integration entries in the current ledger. The master umbrella is recorded separately.

| ID | Commit | Final earned tier | Banked result and receipt SHA-256 prefix |
|---|---|---|---|
| W1-A | `2607ad63` | **VERIFIED-BANK (LIVE RTX 3090)** | 3.539× diverse, 3.540× Agency, zero added KV. [b86fd75d6f57](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) |
| W1-B | `f90969ed` + `8cc5f3bc` | **VERIFIED-BANK (MULTI-PROCESS LINUX)** | 94.52% warm wire reduction, authenticated conflict handling. [6a9edb4ce368](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json) |
| W1-C | `c28f959` | **VERIFIED-BANK (CPU / ARMED-GPU)** | Offline replay and harness. Live solving queued. [9900f8a0c1f3](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-cognition/offline_forensic_replay.json) |
| W2-2 | `27f44f70` | **VERIFIED-BANK (LIVE RTX 3090)** | Hybrid codec kernels and synthetic router. [d4d2249a7a9a](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-turboquant-qjl/w2_qjl_rtx3090_receipt.json) |
| W2-3 | `22101eb1` + `8cc5f3bc` | **VERIFIED-BANK (CPU / ARMED-GPU)** | CPU geometry and oracle only. GPU clearance held for suffix repair. [6b1129598ae2](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-retree-dualgate/w2_retree_cpu_receipt.json) |
| W2-4 | `aef18b27` | **VERIFIED-BANK (CPU / ARMED-GPU)** | Certified numerical comparator, 468/468. Retired from default execution. [ee7a5fbb0726](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json) |
| W2-5 | `9f9f670` | **DEMOTED (EXPERIMENTAL / OPTIONAL POLICY)** | Lossy extreme-context compaction. KL 1.6905 at 64 anchors. [db54264f207e](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w2-attention-matching/w2_am_cpu_receipt.json) |
| W3-PI | `2a7bbdf4` | **VERIFIED-BANK (LIVE RTX 3090)** | Exact deferred commit, 12.208 MiB total, recorded 2.27× and 1.56× speedups. [a9904eff5a26](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json) |
| W3-PII | `ef188c83` + `8cc5f3bc` | **VERIFIED-BANK (LIVE RTX 3090)** | Concurrent inverse rotation, 2.421e−8 error, unchanged keys. [5a815894ec33](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json) |
| W3-2 | `3f7eaa8c` + `8cc5f3bc` | **VERIFIED-BANK (MULTI-PROCESS LINUX)** | CoW transactions and process-crash recovery. [4d60977acd67](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-world-stm/w3_world_stm_receipt.json) |
| W3-PIII | `d38dadd1` | **VERIFIED-BANK (MULTI-PROCESS LINUX)** | Sparse-safe proof witnesses, 232 B, 16/16 Python and 98/98 C11. [a3610043ddf6](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json) |
| W4 | `3db3b607` | **VERIFIED-BANK (MULTI-PROCESS LINUX)** | 92/92 seven-stage checks on older snapshots. [68a01978784b](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w4-unified-engine/w4_unified_e2e_receipt.json) |
| **Master** | **`8cc5f3bc`** | **VERIFIED-BANK (CPU / ARMED-GPU)** | **13/13 headers, 83/83 digests, 59/59 campaign kernels, 228,372 checks.** [0b59e63ba81a](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/v1-unified/v1_unified_integration_receipt.json) |
| Retired policies | Multiple | **KILLED AS DEFAULT** | Pure zero-tool W1A, unconditional POP, `tie_prefer_b2`, active-SWA TQ-3.5 and selective inverse rollback. |
| **Campaign** | **12 deliverables + master** | **BANK COMPONENTS — HOLD PRODUCTION CERTIFICATION** | **4 live RTX, 4 multiprocess Linux, 3 CPU/armed, 1 demoted. ReTree suffix repair, winner-bound publication and live solver validation remain decisive.** |