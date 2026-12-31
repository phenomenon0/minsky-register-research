# Lean 4 formal verification audit — Minsky-Omega v1

**Verdict: Strong mathematical verification library. Incomplete runtime verification. No end-to-end formal guarantee for Minsky-Omega transactions.**

The Lean proofs are genuine. The principal weakness is the distance between their mathematical models and the executable C11/CUDA state transitions. Several of the most consequential runtime failures occur entirely outside the Lean state space.

The strongest example is W4. **The numerical oracle can pass with the wrong branch's GDN log.** Nothing currently proved in Lean rules that out.

## 1. Inventory and proof hygiene

### Audited revisions

| Component | Revision |
|---|---|
| Lean repository | `18455119183fff4eb3243535df51a379163c15e3` |
| Lean source tree | `c5b705ada44cf727c1be3a6097e37ec1b2530e43` |
| Unified runtime | `8cc5f3bc4249d59f618c7488b86f66095a531e8f` |
| W4 demonstration | `3db3b6075de9d835e84890b6ae7d870a5af7182f` |
| Lean toolchain | `4.37.1`, compiler revision `6be762c4` |

Path abbreviations used throughout:

- **L** = `/home/omen/effortless-eureka/lean/EffortlessEureka/`
- **P** = `/home/omen/effortless-eureka/lean/EEProofChecks/`
- **C** = `/home/omen/worktrees/eureka-minsky-omega-join/host/`
- **T** = `/home/omen/worktrees/eureka-minsky-omega-join/tests/`
- **A** = `/home/omen/worktrees/minsky-omega-lab/omega/`
- **W4** = `3db3b607:omega/w4_unified/` in the Minsky-Omega lab repository.

### Exact counts

| Metric | Result |
|---|---:|
| Lean source files | **24** |
| Main library modules, including Export | 20 |
| Independent proof-check modules | 3 |
| Root import module | 1 |
| Lean source lines | 15,586 |
| Explicit theorem declarations | **536** |
| Public theorems | 345 |
| Private theorems | 191 |
| Separate `lemma` declarations | 0 |
| Exporter-registered theorems | **247** |
| Explicit theorems outside registry | 289 |
| `sorry` | **0** |
| Proof-hole `admit` | **0** |
| Custom axioms | **0** |
| `native_decide` | **0** |
| `unsafe` declarations | **0** |
| Project `@[extern]` / `@[implemented_by]` overrides | **0** |

`admit` occurs as an ordinary Boolean parameter in `CertifiedGate.lean:54–98`, not as a proof escape.

**Verification method.** I enumerated declarations across all source files and independently re-elaborated the proof bodies through Lean 4.37.1 using an in-memory `--stdin` compilation, including the registry dependency audit. I matched all 536 named theorems against the resulting environment and ran `Lean.collectAxioms`.

| Axiom dependencies | Theorems |
|---|---:|
| None | 51 |
| `propext` | 53 |
| `propext`, `Classical.choice` | 19 |
| `propext`, `Quot.sound` | 5 |
| All three standard axioms | 408 |
| Disallowed dependencies | **0** |

**Hygiene verdict: PASS.**

The LF-normalized proof-tree SHA-256, independently computed following `L/Export.lean:117–146`, is:

`b462cdee66e6c6db5f491545e455643ba98ba5002f8ad5698d341e88f9beb199`

Strictly read-only inspection. No source changes, build outputs, or GPU executions. The in-memory elaboration combined modules and excluded the exporter's filesystem-dependent DAG checks, hash embedding and executable entry point. Consequently, this establishes proof-body validity independently of a full Lake build.

### 1.1 Export.lean — the certification boundary

| Finding | Severity | Evidence |
|---|---|---|
| Registry covers 247 of 536 explicit declarations | Medium | `L/Export.lean:491–743` |
| Compile-time dependency allowlist is genuine | Positive | `L/Export.lean:1218–1235` |
| Override audit starts from five selected roots and follows only `EffortlessEureka.*` constants | Medium | `L/Export.lean:1237–1271` |
| Proof checks are discovered and hashed, but their modules are outside Export's imported theorem environment | Medium | `L/Export.lean:1201–1216`, `P/SchedulePair.lean:6` |
| Proof hash excludes C, CUDA, generated kernels and compiler output | **High** | `L/Export.lean:117–146` |
| `proof_complete` and `audit_ok` are literal JSON fields | **High** | `L/Export.lean:242–269,1390–1394` |

The two preset theorems are legitimate. `certifiedPresetSchedules_steps_valid` and `certifiedPresetSchedules_wf` computationally establish successful guarded rewrites and well-formedness for the 29 presets (`L/Export.lean:470–487`).

The dangerous interpretation is treating `proof_complete: true` as certification of the emitted executable. Even the batch error serializer emits `audit_ok: true` (`L/Export.lean:264–269`).

**The exporter certifies its Lean-side model and checks. It does not establish executable equivalence.**

### 1.2 MinskyHandoff.lean — strongest claims under scrutiny

The opening claim of “1:1 semantics” at `L/MinskyHandoff.lean:2–5` overstates the evidence.

| Theorem or model | What actually limits its guarantee |
|---|---|
| `minsky_push_pop_roundtrip`, lines 830–846 | Quantifies over successful in-frame execution. Failed intermediate execution has no rollback obligation. |
| `minsky_depth_bounded_64`, lines 908–919 | Genuine bounded reachability and boundary refusal. Strong structural proof. |
| `minsky_callee_save_mask_exact`, lines 958–965 | Genuine 32-bit masked restoration, including loop equivalence and boundary masks. |
| `minsky_quarantine_taint_noninterference`, lines 993–1031 | Assumes `capEmpty`, `worldClean` and confinement of register writes. It never proves those properties from actual capabilities or filesystem effects. |
| `minsky_pop_clears_speculative_taint`, lines 1124–1141 | Uses an all-ones save mask and strict policy. Strict policy consists of four literal `true` values, lines 68–77. |
| `minsky_slot_epoch_monotonic`, line 1571 | Epochs are unbounded `Nat`. No finite counter exhaustion or generation reuse. |
| `minsky_disjoint_slot_isolation`, line 1613 | Functional map updates establish isolation by construction. Shared physical pages, pointers and concurrent writers are absent. |
| `minsky_handoff_conservation`, lines 1707–1728 | Successful round-trip starts with a freshly captured copy of the same slot. Restore ignores `_targetBackend` and directly installs `ckpt.vm`, lines 1338–1346. |

Three additional critical mismatches:

1. **Register arithmetic.** Lean uses `Nat → Int` and mathematical addition (`L/MinskyHandoff.lean:96,302–305`). C uses checked `int64_t` arithmetic with explicit overflow errors (`C/llb_minsky_reg.h:69,177–188`).

2. **Physical snapshots.** Lean copies `List Int` and KV length (`L/MinskyHandoff.lean:202–230,258–277`). The runtime supports FP32, FP16 and Q8_0 snapshots with physical storage and conversion (`C/llb_minsky_reg.h:537–545,1218–1312`).

3. **Checkpoint representation.** Lean's checkpoint verification uses a simplified 32-bit arithmetic seal over selected fields, including stack length (`L/MinskyHandoff.lean:1220–1242,1274–1279`). There is no proof of complete serialized-state fidelity or correspondence with OECP-2's manifest representation.

**Vacuity verdict.** I found no inconsistent premises establishing arbitrary conclusions. The negative and positive witnesses at lines 1833–1850 are meaningful. The problem is conditional proof scope, assumptions supplied as Booleans, and implementation behavior omitted from the model.

---

## 2. Proof depth and model fidelity

Counts below are explicit theorems, including private helpers. Ratings describe the mathematical contribution relative to the runtime.

| Module | Count | Assessment |
|---|---:|---|
| **MinskyHandoff** | 35 | **Strong structural, incomplete operational.** Genuine stack, mask and taint laws. Missing physical restoration, checked execution, transactional ownership. Lines 830–1141, 1571–1728. |
| **GDNRecurrence** | 6 | **Over-idealized.** `gdn_single_pass_equiv` proves integer distributivity. `gdn_ring_rollback_equiv` indexes a list of complete snapshots. Neither models deferred FP32 logs. Lines 24–42, 66–70, 85–104. |
| **Gemma4** | 13 | **Mixed.** Useful rotary masks, donor selection and pre-normalization distinctions. Softcap uses `cx/(c+abs x)`, while CUDA uses `cap*tanhf(x/cap)`. Lines 74–115, 185–191, 219–237 versus `C/llb_gemma4.cuh:2165`. |
| **DFlashBlock** | 9 | **Strong indexing.** Genuine power-of-two masking and bounded-window injectivity. `dflash_split_kv_equiv` assumes buffer contents already correspond to the sequence. Lines 66–78, 140–145. |
| **SpecVerify** | 6 | **Strong algorithmic invariant.** `spec_greedy_lossless` proves exact linear greedy equivalence for a generic deterministic step. No branch tree, physical KV compaction or tokenizer. Lines 41–77, 118–121. |
| **Hadamard** | 36 | **Strong exact algebra.** Orthogonality, involution and butterfly reorderings. No floating-point accumulation or quantization error bound. Lines 163–165, 245, 273–275, 635–642. |
| **OnlineSoftmax** | 36 | **Strong abstract algebra, weak numerical fidelity.** Requires exact associativity, distributivity and exponential multiplication laws. Actual binary32 lacks these guarantees. Lines 16–30, 67, 131, 366–412. |
| **RMSNormQuant** | 65 | **Mixed.** Concrete rational construction and useful Q8 identities. Inverse RMS is supplied externally, and epsilon breaks scale homogeneity. Lines 137–155, 554, 737–740. |
| **MoEDedup** | 15 | **Strong structural.** Partition, slot bijection and capacity results. Eight-slot safety requires distinct token/expert pairs and `m ≤ 8`. Lines 174–184, 287–292. |
| **QuantBit** | 65 | **Excellent bit-level coverage.** Actual `BitVec` packing, SWAR arithmetic, layout and address properties. Does not establish CUDA instruction selection or QJL approximation quality. Lines 32–60, 477–541, 924, 1192–1201. |
| **TensorTile** | 24 | **Strong structural.** Tiled products, TMEM address injectivity and modeled lifecycle. CUDA asynchronous execution remains separate. Lines 115–130, 221–277, 531–623. |
| **Multimodal** | 15 | **Mixed.** Index bijections and exact rotation algebra. Matching-angle rotation differs from JOIN's inverse-query rebasing. Lines 34–65, 111–114, 242, 434. |
| **DiTVideo** | 59 | **Broad structural coverage.** Patch layout, arithmetic bounds, buffer liveness and scheduling. Its creative-stage slot model does not implement Omega transactions. Lines 567–752, 1332–1432, 1544–1587. |
| **EuqCartridge** | 21 | **Strong layout and algebra.** Signed FWHT, swizzle bijection and cartridge partition. No statistical residual guarantee. Lines 129, 188–195, 445, 843, 966. |
| **InklingLoop** | 13 | **Abstract.** Rational activation surrogates and recurrence identities. Lines 38–66, 147–178. |
| **CrossIsaGates** | 12 | **Useful structural guards.** Subgroup completeness, alignment and explicit failure witnesses. No compiled ISA correspondence. Lines 78–108, 122–158. |
| **ScheduleIR** | 23 | **Strong internal consistency.** Validator equivalence and mathematical evaluation. Hardware lowering is excluded from `evalIR`. Lines 426, 1078–1085. |
| **Rewrites** | 26 | **Strong semantic rewrites, weak lowering guarantee.** Lowering preservation follows immediately from unchanged `spec` and `alg`. Lines 395–400, 842, 1160. |
| **CertifiedGate** | 16 | **Genuine fallback and selection proof.** Requires a buildable baseline. Preserves the abstract evaluator. Lines 259–277. |
| **Export** | 2 | **Real finite preset validation.** No theorem connecting emitted code to evaluator semantics. Lines 475–487. |
| **AddressCheck** | 24 | **High-value independent checking.** Bounds, access equivalence and concrete mutation rejection. Natural-number address model with explicit scope limits. `P/AddressCheck.lean:4–12,167–206,379–449`. |
| **Float32** | 7 | **High-value counterexamples.** Kernel-checked reassociation, FMA and wrong-operand differences. No general kernel equivalence. `P/Float32.lean:10–43`. |
| **SchedulePair** | 8 | **Genuine builder-level verification.** Successful schedules preserve shared-base meaning. Parser correctness is explicitly outside scope. `P/SchedulePair.lean:16–28,36–47,72–98`. |

### The biggest internal semantic weakness

`L/ScheduleIR.lean:1098–1118` computes rotated attention scores, output and softmax state using separately supplied `env.attnW` and `env.smToks`.

Consequently, the evaluator can establish equality of these components without proving that the attention weights actually came from those scores through the implemented softmax.

Similarly, `L/Rewrites.lean:395–400` proves lowering preservation by rewriting unchanged mathematical fields. A lowering error involving synchronization, physical addressing or instruction operands can leave that theorem completely intact.

The project already contains its own warning against overclaiming. `P/Float32.lean:14–24` proves that reassociation and FMA contraction can change binary32 results.

---

## 3. Why the Round 0–4 failures escaped

| Failure | Runtime evidence | Missing Lean model |
|---|---|---|
| **Jump-table `R_taint_mask` rollback** | Snapshot and restoration now present at `C/llb_minsky_jump.h:374–379,501–506`. Regression controls at `T/test_minsky_jump.c:545–658`. | `execSteps` returns `Option`. No forced-span executor, partial failure state, execution cursor or rollback obligation on error. |
| **OECP-2 stale-world nogood spoofing** | Manifest/premise checking and transactional evidence update at `C/llb_oecp2.h:2247–2275,2329–2348`. Controls at `T/test_oecp2_distributed.c:1983–2018`. | No sealed-manifest authority, premise inheritance, stale-world conflict semantics or evidence-store transition. |
| **WorldSTM crash replay** | Journal replay at `C/llb_world_stm.h:1148–1204,1261–1263`, publication at 1889–2000. Reinitialization crash test at `T/test_world_stm_society.c:918–940`. | No durable state, journal, interruption model, directory effects or recovery semantics. |
| **W3-PI NULL log** | Nullable CUDA stores at `C/llb_qwen_gdn_deferred.cuh:84–98`. CPU verification rejects a null log at `.h:106–111`. | Lean functions are total mathematical values. There is no optional output memory or distinction between verification-only and materialization modes. |
| **W3-PI `alpha=0.000328`** | `A/receipts/w3-gdn-deferred/SUMMARY.md:18`, `T/test_qwen_gdn_unroll.c:2157–2183`. | An `Int` decay cannot represent this input directly. No rounded recurrence, conditioning or inverse-step error model. |
| **W2-3 BPE suffix collision** | `T/gemma4_retree_bench.c:1394–1397` appends only `sfx[0]`. Recorded tokenizer differential at `A/astra_reviews/round4_final_signoff.md:70–85`. | Generic `Tok` equality begins after tokenization. Nothing proves distinct intended suffixes become distinct actual continuation sequences. |
| **W4 cross-branch log ownership** | `W4/test_minsky_omega_v1_e2e.c:637–654,951–965`. | No transaction identity shared by continuation, GDN log, KV plan, evidence and filesystem transaction. |

Two findings deserve special emphasis.

### W2-3 remains a real coverage failure at the pinned revision

The eight suffix strings tokenize into different two-token sequences, all beginning with `236743`. The benchmark appends the common first token.

**Actual distinct continuations: 1/8**, according to the recorded tokenizer execution. The duplicate-state guard at line 1409 should reject the differential.

The proof of `spec_greedy_lossless` remains perfectly true throughout.

### W4 demonstrates why numerical parity is insufficient

I checked the W4 source directly at `3db3b607`.

- Lines 637–654 receive Worker 1's GDN log.
- Lines 951–955 abort Worker 1's reservation.
- Lines 960–961 publish Worker 2 using that same log.
- Lines 946–948 construct the numerical reference from the shared fixture.
- Lines 969–971 check numerical equality.
- Lines 974–977 perturb the reference state for the negative control.

The numerical check establishes correct replay of the supplied fixture. It establishes nothing about which worker owns that fixture.

Furthermore, `W4/llb_minsky_omega_v1.h:277–314` commits WorldSTM before GDN materialization and continuation publication. Subsequent errors return without a coordinated cross-resource rollback.

This is the central Ceiling 6.0 verification problem.

---

## 4. Minsky-Omega coverage matrix

The authoritative inventory is `C/llb_minsky_omega.h:50–65`. It includes `llb_minsky_reg.h` and `llb_qwen_gdn_unroll.h`, which complete the 13-header set.

I use a conservative classification:

- **COVERED** — the principal runtime contract is formally modeled with implementation correspondence.
- **PARTIAL** — an identifiable constituent operation has a meaningful Lean theorem.
- **ZERO** — no theorem establishes the header's defining operational contract.

| # | Header | Coverage | Existing Lean theorem or missing invariant |
|---:|---|---|---|
| 1 | `llb_minsky_reg.h` | **PARTIAL** | `minsky_push_pop_roundtrip`, `minsky_depth_bounded_64`, `minsky_callee_save_mask_exact`, `minsky_quarantine_taint_noninterference`, `minsky_pop_clears_speculative_taint`. Missing checked arithmetic and physical snapshot refinement. C lines 177–188, 342–414, 1218–1312. |
| 2 | `llb_minsky_jump.h` | **ZERO** | No `llb_mj_collect_forced` transition, error atomicity, DECJZ budget or cursor conservation. Lines 365–515. |
| 3 | `llb_continuation.h` | **ZERO** | No generation-checked references, ticket lifecycle, reclamation, immutable lineage, monotonic work, Belnap merge or nogood semantics. Lines 188–200, 272–312, 409–462, 726–788, 879–1190. |
| 4 | `llb_oecp2.h` | **ZERO** | No manifest/premise binding theorem, semantic KV contract validation, evidence authorization or conditional publication. Lines 825–852, 928–949, 2247–2348. |
| 5 | `llb_proof_dag.h` | **ZERO** | No witness-checker soundness, world/goal binding, dependency discharge or evidence-ingestion theorem. Lines 1746–1799, 1853–1940. |
| 6 | `llb_world_stm.h` | **ZERO** | No serializability, read/write validation, durable recovery, publication atomicity or replay idempotence. Lines 1056–1204, 1684–2027. |
| 7 | `llb_kv_view.h` | **PARTIAL** | `dflash_ring_mask_eq_mod`, `dflash_ring_no_alias`, `dflash_split_kv_equiv`. Missing segmented/paged resolution, portal visibility, branch offsets and publication readiness. Lines 210–242, 281–303, 379–474. |
| 8 | `llb_gemma4_join_hogwild.h` | **ZERO** | `mrope_rot_pair_dot` is related algebra only. No inverse-query rebase equivalence, portal-aware attention or GPU completion-before-publication theorem. Lines 253–320, 621–653. |
| 9 | `llb_qwen_gdn_unroll.h` | **PARTIAL** | `gdn_single_pass_equiv` covers forward-row algebra. No Sherman–Morrison inverse correctness under rounding, conditioning classifier or spill recovery. Lines 317–355, 678–724, 858–932. |
| 10 | `llb_qwen_gdn_deferred.h` | **PARTIAL** | `gdn_single_pass_equiv`, `gdn_ring_rollback_equiv`, `gdn_modulo_head_bounds`. Missing innovation-log generation, exact prefix replay and ownership. Lines 48–55, 106–176. |
| 11 | `llb_gemma4_qjl.h` | **PARTIAL** | `hadamard_dot_inv`, `hadamard_factor_equiv`, `euq_fwht_norm_and_involutive`, `q8_0_layout_planes`. Missing residual sketch estimator error and rounded reconstruction. Lines 266–293, 366–411, 490–550. |
| 12 | `llb_gemma4_retree.h` | **PARTIAL** | `spec_greedy_lossless`, `spec_progress_bounds`. Missing tree-path selection, sibling isolation, destructive compaction correctness and DualGate state conservation. Lines 251–293, 429–487, 523–582. |
| 13 | `llb_gemma4_suffix_batch.h` | **PARTIAL** | `dflash_ring_no_alias`, `dflash_ring_mask_eq_mod`, `hadamard_sq`. Missing multi-lane physical injectivity, promotion/abort preservation and Agency parameter implementation. Lines 62–64, 391–426, 528–547, 1079–1133. |
| 14 | **`LlbOmegaTx` — Ceiling 6.0** | **ZERO** | No transaction datatype or cross-resource commit theorem at the pinned revision. Proposed contract appears in `A/AUTORESEARCH_LEDGER.md:46–49` and `A/astra_reviews/round4_final_signoff.md:382–390`. |

The umbrella itself performs compile-time ABI assertions (`C/llb_minsky_omega.h:68–76`). Those are useful integration checks.

### Coverage totals

| Classification | 13 runtime headers | Including Ceiling 6.0 |
|---|---:|---:|
| COVERED | **0** | **0** |
| PARTIAL | **7** | **7** |
| ZERO | **6** | **7** |

These counts measure contract coverage under the definitions above. They are not percentages of verified implementation lines.

---

## 5. Top five Lean theorems for Ceiling 6.0

The following are proposed statement sketches. Their definitions must be executable and tied to the real runtime transitions. None currently exists.

### 1. `omega_prepare_iff_winner_bound`

**Highest priority. Directly addresses W4.**

```lean
theorem omega_prepare_iff_winner_bound
    (s : OmegaState) (tx : OmegaTx) :
    (prepare s tx).isOk = true ↔
      liveReservation s tx.ticket ∧
      tx.branch = selectedWinner s ∧
      tx.baseEpoch = s.worldEpoch ∧
      tx.baseRoot = s.worldRoot ∧
      sameProvenance tx.cont tx.plan tx.gdn tx.world ∧
      validAcceptedPrefix s tx ∧
      evidenceAdmissible s tx
```

Bind provenance to independently recorded reservation identities, generation, immutable base-state identity and accepted token sequence. A caller-supplied label alone cannot establish ownership.

Require concrete witnesses demonstrating successful preparation and rejection of a different worker's log with identical epoch, length and numerical contents.

**Runtime target:** `W4/llb_minsky_omega_v1.h:264–314`, `C/llb_qwen_gdn_deferred.h:48–55,156–160`, `C/llb_continuation.h:409–437`.

### 2. `omega_publish_crash_atomic`

**Highest scientific payoff. Establishes the central transactional claim.**

```lean
theorem omega_publish_crash_atomic
    (s : OmegaState) (tx : OmegaTx)
    (p : PreparedTx)
    (hp : prepare s tx = .ok p)
    (cut : Nat) :
    let d := crashAfter cut (publishTrace s p)
    let r := recover d
    (authoritative r = authoritative s ∨
     authoritative r = committedImage s p) ∧
    authoritative (recover (persist r)) =
      authoritative r ∧
    s.work ≤ r.work
```

`authoritative` must include the filesystem, continuation, KV frontier, GDN state and committed evidence references. Define rollback accounting and independently transferable evidence separately, so recovery cannot refund consumed work.

Model durable writes, synchronization boundaries, commit records and interrupted recovery. A single atomic Lean assignment would trivialize the property.

**Runtime target:** `C/llb_world_stm.h:1148–1204,1889–2027`, `W4/llb_minsky_omega_v1.h:276–319`.

### 3. `gdn_deferred_commit_prefix_exact`

**Highest numerical verification payoff.**

```lean
theorem gdn_deferred_commit_prefix_exact
    (s : GdnState) (xs : List GdnInput)
    (log : DeferredLog) (r : Nat)
    (hv : verifyAndRecord s xs = .ok log)
    (hr : r ≤ xs.length) :
    commitPrefix s log r =
      .ok (runSequentialRN s (xs.take r)) ∧
    verifyWritesToBase s xs = ∅ ∧
    (r = 0 → commitWrites log r = ∅)
```

Use explicit binary32 rounded multiplication and FMA semantics. Record the rounded innovations produced by verification. Prove replay through those actual recorded values, including indexing and layout.

This is tractable because exact replay requires matching operation order. It does not require proving arbitrary floating-point reassociation.

**Important indexing distinction:** `L/GDNRecurrence.lean:101–104` restores snapshot index `nAccept` after **`nAccept + 1`** updates. `C/llb_qwen_gdn_deferred.h:155–171` materializes **`accepted_r`** updates, including zero. The new theorem must distinguish those conventions explicitly.

Include verification-only nullable logs and the fast-decay fixture.

### 4. `omega_evidence_ingest_authorized`

**Closes the gap between evidence transport and justified publication.**

```lean
theorem omega_evidence_ingest_authorized
    (s : Authority) (msg : Message)
    (s' : Authority)
    (h : processMessage s msg = s') :
    (∀ e ∈ newEvidence s s',
      boundToGoalWorldChecker s msg e ∧
      independentlyChecked s msg e) ∧
    (∀ n ∈ newNogoods s s',
      authenticatedConflict s msg n ∧
      inheritedPremisesPreserved s msg) ∧
    (rejected s msg →
      evidenceProjection s' = evidenceProjection s)
```

Separate a legitimate stale-world conflict that contributes a nogood from an invalid message that must leave evidence unchanged. Model the actual checker predicates and evidence transitions. Treat established digest operations through explicit interface contracts.

**Runtime target:** `C/llb_oecp2.h:2247–2348`, `C/llb_proof_dag.h:1876–1940`, `C/llb_continuation.h:1017–1190`.

### 5. `omega_speculative_branch_isolation`

**Connects the existing DFlash and SpecVerify mathematics to actual speculative execution.**

```lean
theorem omega_speculative_branch_isolation
    (s : DecodeState) (b : BranchBatch)
    (h : validateBatch s b = true) :
    pairwiseDisjointWritableSlots s b ∧
    preservesLivePrefix s b ∧
    (∀ i ∈ b.lanes,
      abortLane s b i ≈ s) ∧
    (∀ i p, acceptPath s b i = some p →
      promote s b i p ≈
        sequentialDecode s p.tokens)
```

The validator must derive the physical conditions from actual descriptors, including:

- `B × D ≤ C − W` for ring slack.
- Logical-to-physical lane addressing and page visibility.
- Ancestor-only tree attention and safe in-place compaction.
- Complete encoded token sequences for distinct-lane differential fixtures.
- GPU completion before a published view becomes readable.

Use observational equivalence over live state. Dead scratch rows need not be byte-identical.

**Runtime target:** `C/llb_gemma4_suffix_batch.h:528–547,1079–1133`, `C/llb_kv_view.h:210–242,281–303`, `C/llb_gemma4_retree.h:429–487`, `C/llb_gemma4_join_hogwild.h:634–649`.

### Immediate smaller proof worth doing alongside these

`mj_collect_forced_error_atomic` should establish that every failed forced-span execution restores registers, taint mask, operation counter and execution cursor, with zero visible emitted tokens.

This is the smallest direct regression proof for a previously observed failure. It is a good first test of the C-to-Lean correspondence infrastructure before attempting the full transaction model.

## 6. Prevent another model-to-runtime disconnect

The next investment should be an implementation correspondence layer.

1. **Make the Lean transaction model executable.** Preserve explicit intermediate mutations, error outcomes and crash boundaries.
2. **Bind each proof receipt to implementation revisions.** Include the relevant C headers, CUDA source, ABI description, compile flags and backend identity alongside the Lean proof hash.
3. **Replay identical operation traces through Lean and C.** Compare projected state after every operation, including rejected operations.
4. **Require historical regression mutations to fail.** Missing taint restoration, invalid premise acceptance, interrupted publication, truncated suffixes and wrong-owner logs are especially valuable controls.
5. **Separate mathematical, implementation and numerical evidence.** Exact structural properties should receive exact checks. Approximate QJL and compressed numerical paths need separately declared error budgets under the house tolerance doctrine.

Differential testing provides implementation evidence. A full formal correspondence claim still requires a proved refinement or verified translation.

## SUMMARY

**536 genuine Lean theorems. Zero proof holes. Zero custom axioms. Zero end-to-end verified Omega headers.**

- **Keep:** bit-level packing, address proofs, masked restoration, abstract speculative decoding, exact algebra, schedule validation and mutation witnesses.
- **Correct the claims:** physical quarantine, cross-backend handoff, floating-point equivalence and executable certification currently exceed the proved scope.
- **Highest priority:** winner-bound `LlbOmegaTx` preparation followed by recoverable cross-resource publication.
- **Most consequential finding:** W4 can demonstrate exact numerical replay while publishing another branch's recurrent state.
- **Publication verdict:** The current work supports a paper claiming formally verified mathematical and structural components. A claim of a formally verified transactional C11/CUDA inference runtime remains unsupported.

The next five transaction-aware theorems would deliver substantially more scientific value than another hundred isolated arithmetic lemmas.