# ASTRA CEILING 6.0 ROUND 2 — PRE-GPU CERTIFICATION

**Decision — HOLD GPU LAUNCH.** I found reproducible correctness failures in transaction ownership, numerical verdict enforcement, arena accounting, evidence persistence, and the cross-branch JSONL contract.

Several underlying implementations are sound. The current integration can nevertheless produce a successful receipt for an experiment that violates its preregistration.

I completed the review with **zero GPU calls, zero GPU locks, and zero file modifications**. All new execution used CPU-only Python, compiler syntax checks, or in-memory LLVM execution.

## 1. Provenance and verification scope

I checked the pinned revisions against their working files, read the Pass 1 architecture review, both frozen preregistrations, Verdict Gates v2, the tolerance doctrine, and the elpis margin evidence. I applied the existing thresholds without adjustment.

| Artifact | Independently checked | Result |
|---|---|---|
| C6-TX | `c6c66b7ba20b65d68024934ba9ccc7658d1c4341` | MATCH |
| C6-SILICON | `32f09dd3638da8641182f808bb98f3b2bbd8d55c` | MATCH |
| C6-ARENA | `40fa08ea9625ed98bdb3f5da5cfc0a1ee0500f03` | MATCH |
| Pass 1 review | `b1ab990f…` | MATCH |
| Silicon preregistration | `9319f5fe…` | MATCH |
| Arena preregistration | `99b99155…` | MATCH |
| TX receipt | `e31ac05e…` | MATCH |
| Arena build receipt | `7444532e…` | MATCH |
| Gemma GGUF, full 17,090,276,672-byte SHA-256 | `87121467dee16160e5678be823187079784ccda8f20d3ad2f77a77739581a148` | MATCH |
| `v2core.py` | `284d86f3…` | MATCH |

The silicon Python adapters and frozen lab artifacts are untracked working files in `minsky-omega-lab`. The specific adapter revisions audited have SHA-256 prefixes `2bf1148a` and `d28502fc`.

**Evidence distinction.** I independently executed the read-only CPU checks described below. Filesystem-mutating crash tests, sanitizer executions requiring builds, and GPU measurements remain archived evidence or pending execution. I did not create new receipt files because of the explicit read-only instruction.

---

# 2. C6-TX — NEEDS-FIX

## 2.1 What passed

| Invariant | Finding |
|---|---|
| Zero-pointer publication | PASS. `host/llb_omega_tx.h:1921–1922` accepts precisely coordinator, handle and receipt output. |
| Full recurrent-state digest | PASS. `host/llb_omega_tx.h:456–491` hashes the full state. Changing the final float changed the digest. |
| Genuine Hamming-one corruption | PASS in independent arithmetic and seal probes. |
| Rejected-tail isolation | PASS in independent arithmetic and seal probes. |
| Worker 2 independent trajectory | Present in `tests/test_omega_tx_e2e.c:206–305,415–448`. |
| Stale conflicting sibling and fresh replay | Covered at `tests/test_omega_tx_e2e.c:454–510`. |
| Standalone WorldSTM reopening | Normal persistence, checksum rejection, missing commit-backed state rejection and epoch/CID ABA checks are implemented. |
| Umbrella compilation | PASS under independent Clang and GCC syntax checks. |
| Header provenance | All 15 dependency paths resolve to the master host directory, including the umbrella over 14 headers. |
| Receipt digest parity | **6/6 source files and 22/22 scratch binaries matched.** |

Archived results in [c6_tx_receipt.json](/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-tx/c6_tx_receipt.json) and [SUMMARY.md](/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-tx/SUMMARY.md) report 141/141 TX, 62/62 umbrella and 85/85 WorldSTM checks.

I found no copied headers in the TX scratch build and no matching leaked `/dev/shm/llb_c6_*` segments at inspection time.

### Independent one-bit differential

I executed the pinned GDN implementation with the fixture's state and Worker 2 seeds, a full 50,331,648-byte recurrent state, eight innovations and an accepted prefix of five.

| Mutation | Hamming distance | Prepare seal block | Full state equals independent reference |
|---|---:|---|---|
| Clean | 0 | `LLB_TX_OK` | Yes |
| Accepted innovation `t=4` | 1 | `LLB_TX_ERR_SEAL` | No |
| Rejected innovation `t=5` | 1 | `LLB_TX_OK` | Yes |

This independently closes the arithmetic weakness identified in Pass 1. The archived E2E also exercises the complete prepare rejection.

## 2.2 P0 — Freeze creates six seals, prepare validates only three

[host/llb_omega_tx.h:1645–1694](/home/omen/worktrees/eureka-minsky-omega-join/host/llb_omega_tx.h#L1645) creates continuation, plan, KV, GDN, world and evidence seals.

[Lines 1729–1764](/home/omen/worktrees/eureka-minsky-omega-join/host/llb_omega_tx.h#L1729) recompute only the GDN prefix, staged directory with write count, and evidence delta.

I independently executed that exact prepare validation block after real `freeze()` and changed each resource separately in memory.

| Post-freeze mutation | Observed seal-check return | Required |
|---|---|---|
| Accepted KV byte | `0` | Reject |
| Plan trace byte | `0` | Reject |
| Continuation write ticket | `0` | Reject |
| Accepted token ID | `0` | Reject |
| World transaction ID | `0` | Reject |
| Boundary next token | `0` | Reject |
| RNG counter | `0` | Reject |

These are isolated prepare-block results. I did not run a filesystem-backed prepare for these mutations.

The consequence is concrete. Lines 1823–1827 persist mutable KV under previously computed authority, and lines 2133–2137 install those mutable rows. A continuation ticket failure can occur after the durable decision at line 2144.

**Required patch**

- Reconstruct and compare the accepted tape, KV root, continuation ownership, write ticket, generation, plan sequence and numerical contract before staging any recovery objects.
- Bind the WorldSTM transaction ID, original epoch, typed read/write sets and expected resulting root.
- Publish exclusively from the validated immutable representation.
- Add independent same-shape foreign KV, plan, filesystem and evidence substitution tests at `tests/test_omega_tx_e2e.c:305–324`.

The existing negative controls cover a foreign branch label, mismatched evidence and forged handles. They do not establish complete cross-resource rejection.

## 2.3 P0 — The accepted continuation can contain a rejected suffix

[host/llb_omega_tx.h:1457–1508](/home/omen/worktrees/eureka-minsky-omega-join/host/llb_omega_tx.h#L1457) records the consumed input token as `boundary_next_token` and overwrites the RNG counter at every step.

`freeze(r)` retains the final recorded cursor and plan trace.

My eight-step fixture produced the following.

| Field | Observed |
|---|---:|
| Recorded input IDs | 2000–2007 |
| Accepted prefix | 5 |
| Last accepted input | 2004 |
| RNG counter at accepted boundary | 14 |
| Stored RNG counter | **17** |
| Stored next token | **2007** |

The actual boundary prediction is absent from this API.

The incorrect fields flow into the manifest and decision at lines 1991–2021. Publication sets only `staged.next_token` at line 2142. Recovery separately reconstructs the continuation pool and authority at lines 926–944 without restoring equivalent continuation RNG state.

**Required patch:** record the predicted next token, RNG state and cumulative plan digest at each accepted boundary. Freeze selects exactly boundary `r`. Restore the same complete continuation on publication, recovery and migration.

The existing 32→37 position test cannot establish this property.

## 2.4 P0 — Two prepared transactions can destroy crash atomicity

The single-decision mechanism contains a serialization gap.

| Location | Issue |
|---|---|
| `host/llb_omega_tx.h:1832,1883–1915` | Prepare uses a shared journal and `active.prepare`, then releases the world lock. |
| `host/llb_world_stm.h:2018–2020` | A subsequent prepare retires the existing journal. |
| `host/llb_omega_tx.h:1931–1964` | Publish reacquires the lock and checks epoch/CID without confirming ownership of the durable prepare record. |
| `host/llb_omega_tx.h:2069` | Ordinary `rename()` permits replacement of an existing decision filename. |
| `host/llb_omega_tx.h:2233–2244` | Abort can remove shared preparation state without proving ownership. |

A counterexample follows directly from these transitions.

1. A prepares a change to file `a`.
2. B prepares a disjoint change to file `b`, replacing A's undo journal.
3. A reacquires the lock while the original epoch and CID still match.
4. A applies its change and dies before decision publication.
5. Recovery has B's journal. It lacks A's preimage.

The recovered workspace cannot be guaranteed to equal the old tuple. This is a source-level counterexample, independent of the archived single-coordinator crash counts.

**Required patch:** enforce one durable prepared owner across processes. Validate its transaction ID and predecessor decision under the world lock during prepare, publish, abort and recovery. Use no-replace decision publication and revalidate the complete decision chain before opening or initializing authority.

## 2.5 P0 — Evidence authority and shared-memory immutability

At `host/llb_omega_tx.h:1514–1555`, the coordinator accepts raw evidence and compares decoded witness fields against expected CIDs supplied by the caller.

I constructed a validly encoded fixture witness with an unrelated goal, world and checker, and epoch 999. Staging into an epoch-1 transaction returned `LLB_TX_OK` and created one evidence atom.

The coordinator must derive these expected bindings itself, execute the registered checker, verify the problem and world partition, and persist the canonical registry and proof obligations alongside the merged evidence.

At lines 1584–1625, `mprotect(PROT_READ)` protects the coordinator's mapping. Existing writable mappings in other processes survive unlinking. The log is subsequently reread during preparation and publication.

Require completed producer ownership transfer and a genuinely immutable backing object or verified private snapshot. Also cover crashes between named shared-memory creation at line 1334 and sealing at line 1616. The current recovery record cannot identify every such orphan.

## 2.6 WorldSTM and recovery coverage

The standalone implementation correctly addresses several Pass 1 issues.

- `host/llb_world_stm.h:1117–1155,1402–1444` checks persisted state and preserves valid existing counters.
- Lines 1908 and 1951 provide epoch overflow protection and epoch-plus-CID fast-path validation.
- Lines 296–317, 378–380, 1172–1173, 1246–1247, 2097–2099 and 2162–2178 cover important parent-directory synchronization operations.

The coordinated recovery path still has the following defects.

| File and lines | Required correction |
|---|---|
| `llb_omega_tx.h:844–849` | Reconstruct persisted counters. The current `memset` drops them on coordinated reopen. |
| `llb_omega_tx.h:958–968` | Propagate meter persistence failures and preserve all monotonic counters. |
| `llb_omega_tx.h:1153–1170` | Discover and validate existing authority under the initialization lock. Prevent accidental re-genesis. |
| `llb_omega_tx.h:620–649` | Validate epoch continuity and predecessor CIDs across the commit chain. |
| `llb_world_stm.h:1265–1315,1404–1410` | Prevent standalone recovery from independently undoing a coordinator-decided transaction. |
| `llb_omega_tx.h:1053–1057,2177–2180,2205–2212,2233–2244` | Propagate retirement, rollback and directory-sync errors. Retain recovery material on failure. |
| `llb_world_stm.h:2217,2240` | Check durable retirement results. |

### Crash matrix qualification

The archived `20/20` results on both tmpfs and Btrfs are useful evidence. The fixture checks the complete five-root authority tuple and double reopening.

However, the coverage is narrower than the certification claim.

| Requirement | Actual coverage |
|---|---|
| All listed matrix cases | Archived 20/20 on each filesystem |
| Real process death in matrix | 2 cases, with 18 injected error-return cases |
| Mid-apply after every operation | Two boundaries for four staged operations |
| Mid-UNDO SIGKILL | Hook fires **before** rollback at `llb_omega_tx.h:1033–1039` |
| Mid-REDO SIGKILL | Genuine partial installation at `llb_omega_tx.h:844–855` |
| Pre-crash handle rejection in killed-child cases | Explicitly skipped at `test_omega_tx_e2e.c:767` |
| Work monotonicity in killed-child cases | Baseline remains zero at lines 691–718 |
| Follow-on continuation differential | Checks epoch advancement at lines 795–801, without comparing an independent continuation |

The crash fixture also uses a compact GDN configuration at `tests/test_omega_tx_e2e.c:541–547`. The full-size arithmetic differential is a separate test.

Finally, `llb_omega_tx.h:54–55,1182–1187,1471–1476` implements a 512-token surrogate KV store with up to 64 bytes per row and synthetic initialization. It cannot yet represent the live 12,288-context Gemma continuation.

**TX verdict — NEEDS-FIX.** The full-state arithmetic and header provenance are bankable sub-results. Multi-process transaction certification remains withheld.

---

# 3. C6-SILICON

## 3.1 Unit 2A — ReTree distinct-suffix differential

**Verdict — NEEDS-FIX.** The suffix repair passes. The frozen single-receipt requirement remains incomplete.

I executed the actual CPU tokenizer preflight against the pinned GGUF.

| Lane | First suffix ID | Second suffix ID |
|---:|---:|---:|
| 0 | 236743 | 236770 |
| 1 | 236743 | 236778 |
| 2 | 236743 | 236800 |
| 3 | 236743 | 236812 |
| 4 | 236743 | 236810 |
| 5 | 236743 | 236825 |
| 6 | 236743 | 236832 |
| 7 | 236743 | 236828 |

All four domain prompts passed, with **28/28 distinct lane pairs**. The CPU ReTree oracle passed **83/83** checks.

`tests/gemma4_retree_bench.c:1024–1077,1894–1906` performs model opening, suffix validation and model closing before runtime initialization.

| Frozen check | Implementation assessment |
|---|---|
| Two-token suffixes | CPU PASS |
| 28 token inequalities | CPU PASS |
| 28 initial-hash inequalities | Enforced in GPU routine |
| Eight initial control/treatment matches | Enforced |
| Eight post-probe matches | Enforced |
| 128 continuation ID matches | Enforced by complete ID-array comparison |
| Eight terminal-hash matches | Enforced |
| Zero reported target KV writes | Checked, but producer reports a constant zero |
| Injected hash failure | Enforced |
| Sibling and single-lane controls | Present in smoke, incomplete in benchmark receipt |

The main differential is correctly structured at lines 1427–1497.

**Required patch**

- `tests/gemma4_retree_bench.c:1034–1075` — assert the pinned token pairs and emit success after all domains finish.
- `:1541–1550,1657–1666` — collect single-lane, sibling and eight-lane results into one result structure.
- `:1793–1812` — emit all ten measured outcomes, counts and negative-control results. The current continuation field is hardcoded `true`, and exact-only execution returns before receipt generation.
- `host/llb_gemma4_retree.h:2037` — distinguish the constant reported write count from independently observed state preservation.

The GPU-dependent invariants remain unmeasured.

## 3.2 Unit 2B-1 — Numerical quality battery

**Verdict — NEEDS-FIX.** Corpus structure and numerical formulas pass. The judge can publish a passing numerical verdict despite failed validity controls.

### Independent corpus reconstruction

Receipt directory [w1a-v2core/corpus](/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-silicon/w1a-v2core/corpus).

| Check | Independent result |
|---|---:|
| Tape SHA-256 | `0618035a4396e7c0054c43b8c7f7f27301d262b479178785d2a46d40d1cb5163` |
| Manifest SHA-256 | `fefb573818ac3c4329a685f1b628c8093831988ed3a46000d6c374c058205c8a` |
| Source ranges | 295 across 241 files |
| Overlapping byte ranges | **0** |
| Unique scored blocks | 288 |
| Scored positions | 2,304 |
| Root 512 | 256, split 128/128 |
| Root 11,264 | 32, split 16/16 |
| Early/deep | 144/144 |
| Focal rotation | 36 blocks per lane |
| Distractors | Seven distinct trajectories |
| Independent retokenization | **2,124,048/2,124,048 bytes identical** |
| Vocabulary | 262,144 |

One design limitation is that even focal lanes receive early positions and odd lanes receive deep positions. The frozen marginal counts are satisfied. Lane identity and suffix depth remain confounded in any subsequent per-lane interpretation.

### Corpus hygiene exception

`corpus_slices.tsv:50,261` includes `tools/ears/mel_tables_glibc.h`, which identifies itself as generated numerical data. These are blocks 42 and 253.

Block 141 includes the evaluation harness `tests/eval_aime2025.py`. I found no actual TDB evaluation item or answer-key leakage in the inspected corpus.

The stronger claim of zero generated content is unsupported. The frozen preregistration specifically excludes generated JSON/Markdown receipts, so the numerical table requires an explicit scope disposition. Any corpus replacement requires a dated amendment and rehash before execution.

### Numerical implementation

`tests/gemma4_suffix_batch.c:349–392,489–596` correctly implements compensated float64 log-sum-exp, probability-space top-two margins, forward KL and next-token NLL differences.

I independently compared the C implementation against NumPy on synthetic full-vocabulary vectors. Maximum absolute discrepancy across the tested metrics was **2.22 × 10⁻¹⁵**.

The implementation uses the proper probability margin. `LlbMonitor.margin_ema` does not enter this quality calculation.

### P0 — Calibration and data validity do not control the final verdict

The six synthetic self-test expectations pass. Additional negative probes expose missing enforcement.

| Probe | Observed outcome |
|---|---|
| Short 128-position dictionary with missing repeat evidence | `PASS-EQUIV` |
| Complete-sized synthetic files with invalid position metadata and mismatched repeat identities | Accepted for judging |
| Scrambled control deliberately identical to the candidate | `calibration_gate_pass=false`, candidate still `PASS-EQUIV` |

Required changes in [judge_quality.py](/home/omen/worktrees/minsky-omega-lab/omega/c6_silicon/judge_quality.py):

- **Lines 79–112** — require precisely 2,304 entries, canonical dtypes, contiguous block ordering, correct block counts, mandatory repeat data, a positive nondegenerate floor and repeat-noise validation before candidate evaluation.
- **Lines 115–131** — replace removable assertions with hard validation. Match main and repeat block IDs, positions, focal lane, root, target, validity flags and vocabulary bounds against the frozen tapes.
- **Lines 133–145** — withhold the candidate verdict until both positive controls pass and the scrambled control fails all four required gates.
- **Lines 188–189** — return an unsuccessful process status for invalid evidence or calibration failure.

At `tests/gemma4_suffix_batch.c:513–549,563–569`, bind the cached F logits to the binary, route flags, tape digest and block range. The repeat route should reproduce the same serial execution contract, including state handling. Persist and enforce repeat probability normalization.

No live quality verdict exists yet.

## 3.3 Unit 2B-2 — GDN raw timing and bootstrap

**Verdict — NEEDS-FIX.** The raw writer and bootstrap arithmetic pass independent CPU reproduction. The offline certification interface accepts incomplete evidence.

I ran the pinned `--deferred-cpu` suite against the actual Qwen model.

| CPU verification | Result |
|---|---:|
| Checks | **59/59** |
| Prefix differentials | **17/17 bit-exact** |
| Negative controls | **4/4** |
| Pre-commit mutation | 0 |
| Non-finite values | 0 |

`tests/test_qwen_gdn_unroll.c:2026–2136,2477–2654` implements the intended rotating timing design and `%.17g` serialization.

I independently exercised the native C writer and bootstrap against `replay_gdn.py` using synthetic timing matrices, including the archived raw-schema fixture at `/tmp/minsky-omega-build/c6-silicon/gdn_cpu_rec.json.raw_schema_selftest.json`.

| Bootstrap property | Result |
|---|---|
| Raw measurements | 135 |
| Regimes | 1, 4, 7 |
| Paired blocks per regime | 15 |
| SplitMix64 seed | 20261016 |
| Resamples | 4,000 |
| Order statistics | 200 / 3800 |
| Point and interval comparisons | 24 per fixture |
| Maximum observed relative discrepancy | **1.83 × 10⁻¹⁶** |
| Required tolerance | ≤ 10⁻¹² |

The replay mathematics passes comfortably.

**Blocking defect:** deleting Gate A, both native pooled results, all regime reports and the native verdict still allowed the replay adapter to return `ok=true` and `PASS_SPEED`.

Patch [replay_gdn.py:48–82](/home/omen/worktrees/minsky-omega-lab/omega/c6_silicon/replay_gdn.py#L48) to require the complete native schema, exact regime identities, timing metadata, bootstrap configuration, finite reported statistics, explicit Gate A success and all native comparison fields.

Also change `tests/test_qwen_gdn_unroll.c:2335–2340,2645–2654` to distinguish synthetic schema fixtures from genuine hardware receipts and require a receipt path for a certification run.

A real timing verdict additionally requires the frozen compute-sanitizer evidence.

## 3.4 Unit 2C — Persistent batch session

**Verdict — NEEDS-FIX.** The underlying early-prefix implementation is substantially correct. Its acceptance test does not prove the required lifecycle.

### Source-level passes

| Invariant | Evidence |
|---|---|
| Terminal generation, lane and length validation | `host/llb_gemma4_suffix_batch.h:69–75` |
| Physical slack and context geometry | `:555–575` |
| Parent hidden-anchor capture | `:577–609` |
| Exact accepted-row SWA/global promotion | `:1141–1179` |
| Early-stopped lane-zero anchor restoration | `:1180–1199` |
| Parent anchor restoration on abort | `:1208–1222` |
| Matched categorical sampler | `tests/gemma4_minsky_session.c:87–130,522–524,575–578,902–905,939–942` |
| Lazy normalized-anchor requantization | `:111–130` |
| Per-lane EOS, stop clipping and terminal freezing | `:908–958` |
| Full physical width charging | `:913–921` |
| Open-batch mutation guards | Present across the command handlers |

The CPU geometry checks covered 46,340 cases without overlap.

Terminal scratch is 180,224 bytes. The saved parent contributes another 22,528 bytes, yielding 202,752 bytes of hidden-anchor scratch. The implementation adds no dedicated KV allocation.

### Required lifecycle corrections

1. **`tests/gemma4_minsky_session.c:1217–1268`** — `--smoke-batch` checks return codes and positions for eight promotions. It never compares accepted KV bytes, padding exclusion, terminal anchors, restored RNG, the parent distribution, or actual meter values. Its back-to-back burst uses `cur` from step eight after promoting step five.

2. **`:680,717–736`** — `PUSH` saves the next token. `POP` restores that token while the stochastic logits, hidden state and RNG may still describe the discarded child. Extend the frame and invalidate or restore cached logits.

3. **`:902` and `host/llb_gemma4_suffix_batch.h:588`** — RNG derivation includes mutable `batch_gen`. An aborted attempt changes subsequent streams. Bind deterministic streams to the explicit trial, generation, proposal and lane identity, retaining generation checks separately.

4. **`:1004–1015`** — reject zero-length promotion in transactional mode and require a valid coordinator decision. The present direct promotion is suitable only for standalone differential testing.

The new smoke must exercise the actual JSONL handlers, all eight terminal states, staggered EOS/stop boundaries, wraparound, consecutive bursts, invalid nested commands and meter reconciliation.

---

# 4. C6-ARENA — NEEDS-FIX

## 4.1 Tasks, oracle and proof witnesses

The independently recomputed canonical manifest is exactly

`3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83`

All 64 hexadecimal characters match.

The independent CPU results agree with the [arena build receipt](/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-arena/c6_arena_build_receipt.json).

| Verification | Result |
|---|---:|
| Public task families | 4/4 |
| Deterministic reference feasibility | 20/20 |
| Python/C11 candidate-CID parity | 20/20 |
| Native network witness checks | 35/35 |
| Single-bit witness tamper rejection | **1,856/1,856** |
| Hidden vectors | 82,160 |
| Binary vectors in hidden suite | **0** |
| Hidden suite digest | `020d58e3…` |
| In-memory compiled C11 reference grading | 20/20 |
| Development-width tokenizer examples | 40 proposals, 7–46 tokens |

The development examples covered widths 6 and 7, all four families, `FULL` starting and reference representations, and representative DELETE, REPLACE and INSERT programs. They provide no reason to change the frozen primary geometry.

`network_oracle.py:110–153` implements the required bit-parallel zero-one verification. The edit parser at lines 179–249 enforces the principal command and comparator bounds and isolates malformed proposals as execution errors.

One parser correction remains at lines 191–193. It ignores arbitrary nonblank content after `END`. Require the terminator to be the final nonblank line of the clipped proposal.

### Evidence partitioning — capacity passes, persistence fails

The network witness body and envelope are correctly formed at `omega/w3_proof_witnesses/llb_proof_dag.h:393–394,1292–1429`.

I exercised 100 successive round partitions with eight witnesses per round. Witness IDs stayed within 0–7, so the current design avoids exhausting the 64-bit witness mask.

However, `run.py:298–305` constructs a new store every round. Checked historical evidence disappears with the store. A previously produced witness could also be ingested into a fresh same-world partition without enforcement of the expected request/round identity.

Required corrections:

- `run.py:298–367` — retain task-scoped checked counterexamples and deterministic registries, with explicit round partitions and bounded promotion into history.
- `c11_evidence_bridge.py:738–805` and `llb_evidence_exports.c:270–309` — verify expected request identity and registry ownership along with goal, world and epoch.
- `llb_evidence_exports.c:19,118–149` — consume the master umbrella and master evidence-CID implementation.
- `c11_evidence_bridge.py:324–359` — bind the shared-library cache and loaded binary digest to the actual master headers.
- Move network checker kinds 4 and 5 into the master proof header. They currently exist only in the arena branch's sibling header.

The `LlbProofDag` obligations required by the full arm are also missing from the runner.

## 4.2 Hidden-grader isolation fails the campaign contract

`export_c11.py:40–83,110–146,163–218` provides appropriate nonbinary construction, canonical C emission and independent scalar checking. The GCC and Clang sanitizer command lines match the intended compiler configurations.

The archived receipt reports full dual-compiler success. My read-only execution independently checked the emitted implementations through LLVM and GCC syntax validation.

The runner violates the required sequencing.

- `run.py:422–432` makes hidden grading optional and allows `hidden_ok=None` to qualify as a solve.
- `run.py:492–503` can grade an earlier task before searching later tasks.
- `run.py:399–401,434–461` does not retain the complete executable incumbent history needed for retrospective grading.

**Required patch:** separate search and grading into distinct phases. Authenticate the frozen hidden suite before launch, finish and seal the complete search campaign, then evaluate every retained incumbent under both compiler configurations. Any disagreement invalidates the campaign. Reject missing hidden results.

## 4.3 P0 — Arm 2 has no durable transaction path

At [run.py:380–418](/home/omen/worktrees/minsky-omega-lab-w3/omega/c6_arena/run.py#L380), an accepted incumbent results in:

- A direct `PROMOTE_LANE` RPC.
- Assignment of Python incumbent variables.
- Incrementing a Python `world_epoch`.
- Computing a synthetic world CID.

There is no call to `llb_omega_tx_prepare()`, `llb_omega_tx_publish()`, WorldSTM staging or an authoritative transaction decision.

The strict comparator ratchet and count/depth/CID tie-breaking are implemented correctly. Durable publication is absent.

Consequences include an invalid `A2-T` durability ablation, because it disables C11 witnesses instead of isolating the cost of durable publication. `A2-H` also effectively duplicates the primary arm while repulsive steering remains unimplemented.

## 4.4 P0 — Physical and wall-clock budgets are incorrect

I injected a CPU-only session fixture returning six executed steps with valid early termination across every lane.

| Arm | Actual launched rows | Runner reported | Overcharge |
|---|---:|---:|---:|
| Arm 0 | 192 | 4,096 | 3,904 |
| Arm 1 | 192 | 4,096 | 3,904 |
| Arm 2 | 192 | 4,096 | 3,904 |

The runner charges `B × D` unconditionally at `run.py:273–295` and counts nonexistent steps as padding at lines 314–315.

The silicon implementation stops launching steps once all lanes finish. The frozen physical accounting requires charging every **launched** row, including padding and aborted work. Unlaunched rows consume no physical decode work.

The corrected accounting must satisfy

\[
\text{physical rows}=B\,\text{steps executed}
=\text{useful tokens}+\text{padding rows}.
\]

Use the server's measured counters, reconcile them against `STATS`, and adjust the final burst depth to the remaining physical budget. Detect zero-progress responses.

Campaign W also requires correction.

- `run.py:237–243` starts timing before process creation and cold model startup.
- `:374–418` tests the deadline before publication, then records the earlier timestamp as the solve time. A late promotion can win.
- `:309–372` verifies proposals serially. The frozen eight-worker configuration is absent.

Warm the session before starting the scored clock. Count a winner only after the complete verified recording or transaction acknowledgement finishes within 24.000 seconds. Preserve the cost of late discarded work.

## 4.5 Verdict Gates v2 — false-positive reproduction

`judge.py:47–121,124–204` implements the principal paired bootstrap, exact McNemar calculations, restricted means and cohort summaries. The seven-win, zero-loss example correctly produces one-sided `0.0078125` and two-sided `0.015625`.

The final classification is unsafe.

I constructed an incomplete seven-task mock cohort with absent hidden grading. The judge returned **`PASS_POWER`**. Setting the mini-canary marker correctly changed the result to `MINI_CANARY_DIAGNOSTIC`.

| Location | Defect |
|---|---|
| `judge.py:153–159` | Dictionary construction silently collapses duplicate task IDs. |
| `:169–171` | Width-cluster sensitivity is computed for gain only. |
| `:181–189` | Campaign T uses censored first-solve work for the efficiency gate instead of cohort physical tokens per solve. |
| `:183–192` | Missing V-G4 point-regression kill condition and incomplete zero-denominator handling. |
| `:207–224` | Missing exact cohort, arm identity, hidden result, proof, transaction, meter, provenance and wall-deadline validation. |
| `:232–249` | Mock status is reported without preventing final classification. |
| `:275–295` | A single campaign can earn a final architectural verdict. |

Require all three correct primary arms, all 20 unique manifest tasks, complete structural receipts, both campaigns, verified hidden results and recomputed outcomes. Reject mock, development, partial and inconsistent inputs before statistical evaluation.

Keep the mini-canary path diagnostic only.

`PREREG.md:37,44` also diverges from the frozen lab preregistration on unconditional burst billing and efficiency measurement. The frozen lab document governs this review.

---

# 5. Cross-branch JSONL wire certification

**Verdict — NEEDS-FIX.**

The following comparison uses the actual pinned implementations.

- **P** — [40fa08ea:omega/c6_arena/run.py](/home/omen/worktrees/minsky-omega-lab-w3/omega/c6_arena/run.py)
- **C** — [32f09dd3:tests/gemma4_minsky_session.c](/home/omen/worktrees/eureka-minsky-omega/tests/gemma4_minsky_session.c)
- **H** — [32f09dd3:host/llb_gemma4_suffix_batch.h](/home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4_suffix_batch.h)

## 5.1 Command-by-command parity

| Command | Actual C request and response | Python status |
|---|---|---|
| `RESET` | Optional integer `max_gpu_tokens`, `max_decode_tokens`. Returns `pos`, `depth`. Clears counters. C283–295. | **Absent.** Use at task boundaries after warming. |
| `COUNT_TOKENS` | String `text` or `prompt`, optional boolean `reset`, `parse_special`, `add_bos`. Returns `tokens`, `pos`, `ctx_cap`, `remaining`, `fits`, `overflow_tokens`. C237–268. | **Absent.** Required for exact context planning. |
| `PREFILL` | String `text`/`prompt` or integer `ids[]`, optional reset and tokenizer booleans. Returns `added_tokens`, `tokens`, `pos`, `peak_pos`, `peak_kv_pos`, `next_token`, `elapsed_us`. C298–399. | **Mismatch.** P125–127 reads `n_tokens` and estimates a fallback. |
| `GENERATE` | Scalar numeric `temperature`, numeric `seed`, integer `max_tokens`, booleans `think`, `return_ids`, string-array `stop_seqs`. Optional reasoning fields. C403–637. | **Absent.** Arm 0 currently uses batch generation. |
| `SET_AGENCY_BANK` | String `mode`, integer `B`, numeric `alpha`, `seed`, optional integer-array `lane_policies`. Repulsive parameters discussed below. C783–829. | Initial Hadamard request matches. Repulsive flow absent. |
| `GENERATE_BATCH` | String `batch_id`, integers `B`, `D`, scalar or B-element numeric `temperature`, numeric `seed`, string-array `stop_seqs`, boolean `return_ids`, optional integer `capture_rlog_step`. C832–883. | Basic request matches. Response handling and capture incomplete. |
| `PROMOTE_LANE` | String `batch_id`, integer `lane`, optional integer `accepted_prefix`. Returns corresponding identity, `pos`, `next_token`, `copied_bytes`, `elapsed_us`. C1004–1032. | Names match. Acknowledgement and authorization unchecked. |
| `ABORT_BATCH` | Optional string `batch_id`. Returns `batch_id`, `pos`, `next_token`, `copied_bytes`, `elapsed_us`. C1035–1054. | Request matches. Restoration unchecked. |
| `PUSH` | Optional integer `slot`, boolean `eager`. Returns `slot`, `frame_id`, `pos`, `saved_pos`, `depth`, `saved_bytes`, `latency_us`. C650–692. | Unused. |
| `POP` | Optional integer `slot`. Returns `slot`, `pos`, `pos_before`, `erased_tokens`, `evicted_tokens`, `depth`, `restored_bytes`, `latency_us`, `next_token`. C694–749. | Unused. Stochastic restoration incomplete. |
| `COMMIT` | Optional integer `slot`. Returns `slot`, `pos`, `depth`. C751–780. | Unused. This commits a Minsky stack frame only. |
| `STATS` | No arguments. Returns flat session, geometry, mode, work and memory counters. C1081–1121. | **Absent.** No runtime reconciliation. |
| `QUIT` | No arguments. Returns `ok`, `cmd`. C1425–1437. | Sent. C attempts abort twice when a batch remains open. |

All successful responses include `ok:true` and `cmd`. Errors use `ok:false`, `error` and, where applicable, `cmd` and context overflow details.

P112–123 checks only a truthy `error`. Require strict response identity, success boolean, required keys, types, cardinality and applicable lifecycle assertions.

### Numeric and identity contract

The current Python generation seed is limited to 31 bits at P291, so its conversion is exact. The C parsers at C422, C790 and C873 convert JSON floating-point numbers to `uint64_t`.

For the shared protocol, require integral JSON numbers in `[0, 2^53−1]`, or add explicit decimal-string parsing for full-width unsigned seeds.

At C883, reject missing, empty and oversized batch IDs. The existing 64-byte buffer silently truncates long identifiers. Require exact ID equality for every lifecycle response.

## 5.2 Batch response mismatch

The C server emits `lanes`, with this per-lane schema.

| Field | C type and semantics | Python handling |
|---|---|---|
| `lane` | Integer | Read |
| `accepted_length` | Integer, actual consumed token IDs | Read with unsafe `D` default |
| `text` | String, display-clipped | Read |
| `ids` | Integer array when requested | Ignored |
| `next_token` | Integer | Ignored |
| `finish` | String | **Incorrectly reads `finish_reason`** |
| `stop_seq` | String or null | Ignored |
| `margin_ema` | Number | Ignored |
| `router_gap_ema` | Number | Ignored |
| `monitor_flags` | Integer | Ignored |

There is no nested `monitor`, `results` or `work_meter` object.

The top-level batch response at C971–998 contains the following fields in addition to `ok`, `cmd` and `lanes`.

```text
batch_id, B, D, steps_executed, budget_exhausted
mean_unique_experts, byte_weighted_u_b, active_expert_bytes
physical_decode_rows, useful_tokens, padding_rows, eos_stop_rows
added_kv_bytes, host_anchor_bytes, elapsed_us, wall_ms
```

P292–322 must consume and validate these values rather than reconstructing them from configured depth.

### Exact termination literals

| C `finish` | Meaning |
|---|---|
| `"stop"` | EOS/EOG |
| `"stop_seq"` | Matched stop sequence, including the matched terminator in displayed text |
| `"length"` | Depth or token limit |
| `"budget_exhausted"` | Physical budget exhausted |
| `"cancelled"` | Cancelled generation |
| `"ctx_limit"` | Serial generation reached context capacity |

P312–322 reads `finish_reason` and can synthesize `END` on `"stop"`. Under the actual C protocol, `"stop"` means EOG. Fabricating a terminator can convert incomplete model output into an admitted proposal.

Read `finish`, preserve the exact accepted IDs, verify `len(ids) == accepted_length`, and parse only legitimately terminated text. Preserve whole token IDs when display clipping ends inside a token piece.

### Why the existing wire test passed

[ test_c6_arena_e2e.py:166–195 ](/home/omen/worktrees/minsky-omega-lab-w3/omega/c6_arena/test_c6_arena_e2e.py#L166) launches a Python fake server that emits `n_tokens`, `finish_reason`, stripped terminators and incomplete acknowledgements.

Those are precisely the assumptions the real C server violates.

Replace that fixture with the pinned C schemas and add negative cases for wrong IDs, missing lanes, inconsistent accounting, invalid finish values and stale acknowledgements.

## 5.3 Arm 0 must use the serial interface

At P289–295, every arm calls `generate_batch()`.

The frozen Arm 0 request should use the existing C serial handler.

```json
{
  "cmd": "GENERATE",
  "max_tokens": 128,
  "think": false,
  "temperature": 0.7,
  "seed": 20261016,
  "stop_seqs": ["\nEND"],
  "return_ids": true
}
```

C614–637 returns `thought_text`, `answer_text`, `full_text`, `text`, `stage1_tokens`, `stage2_tokens`, `tokens_generated`, `tokens`, `rf_triggered`, `stage2_triggered`, `finish`, `stop_seq`, optional `ids`, `pos`, peak positions, `next_token`, timing, throughput and graph status.

Use `answer_text` for the clipped proposal. Serial generation advances the session directly, so it must not enter the batch promotion/abort path.

## 5.4 Context renewal is currently inconsistent

The C server defaults to context 8,192 and unfolded global KV at C1273. The arena requires verified runtime configuration with `--ctx 12288 --fold`.

P283–287 estimates prompt length from characters. It resets its local position estimate even though C300 defaults `reset` to false and therefore appends to the existing context.

This breaks both renewal accounting and the independence of Arm 1.

| Configuration | Maximum legal root |
|---|---:|
| B=8, D=128 | 11,264 |
| B=4, D=256 | 11,264 |
| B=1, D=128 | 12,160 |

Enforce both geometry constraints using the acknowledged position.

\[
BD\le1024,\qquad pos+BD\le12288.
\]

Use `COUNT_TOKENS` and returned `pos`. Use `PREFILL(reset:true)` for planned context renewal, preserving the task meter. Reuse the unchanged Arm 1 root after aborts. Append actual verified feedback to Arms 0 and 2.

The present P280–287 constructs updated feedback strings but usually never transmits them after the first prefill. Its counterexample reuse counter is therefore overstated.

## 5.5 Repulsive censor compilation is entirely disconnected

The initial Hadamard configuration is correct. H420–465 implements the expected seed, orthogonal policies, layer band and unbiased lane zero.

P408–409 increments `repulsive_triggers`. It sends no corresponding repulsive command.

My CPU session fixture observed **four claimed triggers and only one agency command**, the initial Hadamard installation.

The required flow is:

1. Request `capture_rlog_step` on `GENERATE_BATCH` at a frozen checkpoint.
2. Verify the failed candidate and its counterexample.
3. Abort the unresolved batch.
4. Install the repulsive policy using the captured failed and baseline lane logits.
5. Record the acknowledged policy configuration and compilation time.

For example, the existing C repulsive handler accepts this request shape.

```json
{
  "cmd": "SET_AGENCY_BANK",
  "mode": "repulsive",
  "B": 8,
  "fail_lane": 3,
  "base_lane": 0,
  "policy_id": 3,
  "eta": 4.0,
  "max_abs": 2.0,
  "lane_policies": [-1, 1, 2, 3, 4, 5, 6, 7]
}
```

This illustrates the schema. The capture checkpoint and failed-lane selection rule still need to be frozen before scored execution.

Server-side corrections are also required.

- **C794–806,838,922–925** — bind captured logits to the batch ID, step and valid active lanes. Invalidate stale capture state and reject missing or padded captures.
- **H770–776,1010** — preserve the existing non-graph capture behavior and report its cost.
- **H531–540** — recheck the final bias bound. Subtracting the post-clipping mean can move a value beyond `max_abs`.

## 5.6 Required telemetry reconciliation

C1089–1120 exposes flat `STATS` fields covering position, context capacity, stack depth, active slots, cursor, token totals, push/pop/commit counts, saved and restored bytes, numerical and folded-KV modes, graph state, batch state and memory.

The critical meter fields are:

```text
physical_decode_rows
useful_tokens
padding_rows
eos_stop_rows
promoted_rows
rejected_rows
meter_prefill
meter_decode
meter_copied_bytes
meter_rollbacks
```

The arena presently consumes none of them.

P434–461 should retain immutable per-attempt records containing the request and trajectory identities, token IDs, parser outcome, checker result, counterexample, policy action, transaction decision, response position and measured work. Currently the detailed event list is discarded and only `events_count` survives.

---

# 6. Required closure order

| Priority | Work required before clearance |
|---|---|
| **P0.1** | Repair all TX seal bindings, accepted-boundary continuation state, evidence authority and single prepared-owner serialization. |
| **P0.2** | Expand process-crash coverage to every filesystem operation and genuine mid-UNDO, with killed-child handle and meter verification. |
| **P0.3** | Make all three silicon receipt and judge paths reject incomplete or invalid certification evidence. |
| **P0.4** | Strengthen `--smoke-batch` to verify actual KV, anchors, RNG, stop behavior, command guards and accounting. |
| **P0.5** | Correct the JSONL client, serial Arm 0, context renewal, feedback transmission and physical billing. |
| **P0.6** | Connect Arm 2 to master C11 proof authority, durable transaction publication and real repulsive steering. |
| **P0.7** | Separate hidden grading, enforce complete cohort provenance and require both matched-budget campaigns for final classification. |

Retain the frozen numerical and statistical thresholds. The 0.90 efficiency target and 1.15 regression boundary remain consistent with the preregistration and the [elpis margin evidence](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md).

The Pass 1 implementation-size targets were also exceeded in raw added lines. `git diff --numstat` reports 4,012 TX additions, 1,154 silicon engine additions plus 289 adapter lines, and 1,549 arena core additions before bridge and witness changes. I classify this as an engineering simplification issue, independent of the correctness failures.

Any change to the frozen corpus, routes, capture policy, experimental configuration or thresholds needs a dated amendment and updated digest before execution.

## SUMMARY

| Certification target | Verdict | Decisive blocker |
|---|---|---|
| **C6-TX** | **NEEDS-FIX** | Unchecked seals, incorrect accepted cursor, competing prepared journals and incomplete recovery evidence |
| **C6-SILICON 2A** | **NEEDS-FIX** | Correct suffix repair, incomplete ten-point receipt |
| **C6-SILICON 2B-1** | **NEEDS-FIX** | Failed calibration can accompany `PASS-EQUIV` |
| **C6-SILICON 2B-2** | **NEEDS-FIX** | Correct bootstrap, missing native and Gate A evidence accepted |
| **C6-SILICON 2C** | **NEEDS-FIX** | Smoke does not establish exact continuation restoration and accounting |
| **C6-ARENA** | **NEEDS-FIX** | Missing durable TX, disconnected censor, incorrect budgets and false-positive statistical verdict |
| **Cross-Branch JSONL Wire Parity** | **NEEDS-FIX** | Response schema, lifecycle, context and accounting mismatches |

**RTX 3090 launch clearance withheld for both `--mini-canary` and the full 20-task campaigns.**

**Audit execution — 0 GPU calls · 0 GPU locks · 0 file modifications.**