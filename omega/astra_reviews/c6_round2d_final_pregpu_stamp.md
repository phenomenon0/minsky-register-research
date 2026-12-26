# ASTRA CEILING 6.0 — Round 2D Final Pre-GPU Sign-Off

**Decision — HOLD the integrated GPU launch. Approve standalone C6-SILICON Units 2A, 2B-2 and 2C.**

Round 2D closes the principal numerical, transaction-seal, deadline-accounting and statistical-classifier defects. Four areas still require correction for complete specification conformance.

**Review discipline:** 0 GPU calls · 0 GPU locks · 0 file modifications · 0 threshold changes.

## 1. Provenance and Amendment A1

All three worktrees match their requested commits. All three source ranges pass `git diff --check`.

| Artifact | Independently verified SHA-256 prefix | Result |
|---|---|---|
| Silicon A1 | `b82dced5e15a4660` | MATCH |
| Arena A1 | `f61a493d54665ee4` | MATCH |
| Frozen tapes | `34078f5cbf66b20a` | MATCH |
| Corpus manifest | `8cbb02c6ba28cfaf` | MATCH |
| Quality judge | `f20fc997547746f2` | MATCH |
| TX receipt | `65ea2ee6cc339c1a` | MATCH |
| Arena receipt | `5afbed68fb7124ed` | MATCH |
| C11 shared library | `cb8f045c70d1cf60` | MATCH |

I independently rehashed all seven TX source files, fourteen TX scratch binaries and both Arena sanitizer binaries. All matched their receipts.

**Amendment A1 verdict — VERIFIED.** Both frozen preregistrations retain their Round 2C identities.

## 2. C6-TX — NEEDS-FIX

Reviewed `395bd206..84a803a4` against the [TX receipt](../minsky-omega-lab/omega/receipts/c6-tx/c6_tx_receipt.json).

### P0.1 — Cached decision integrity

The five original mutable decision fields are repaired.

| Requirement | Finding |
|---|---|
| `problem` bound in `omega.ev_reg_res.v3` | PASS |
| Recomputed `log_prefix` and `delta_ev_cid` | PASS |
| Frozen `next_ev`, `gdn_after` and six object CIDs zero | PASS |
| Prepared `omega.prep_objs.v2` binding | PASS |
| `OMPR0003` decision-field binding | PASS |
| Independent evidence merge and GDN commit re-derivation | PASS |
| Frozen `backend`, `numeric_contract_cid`, `gdn_base` zero | **FAIL — literal specification** |

I executed the actual freeze and six-seal verification routines through in-memory Clang/LLVM fixtures, covering both Gemma KV-only and compact GDN configurations.

| CPU fixture | Frozen mutations rejected | Prepared mutations rejected |
|---|---:|---:|
| Gemma KV-only | 9/9 | 9/9 |
| Hybrid GDN | 9/9 | 9/9 |

The prepared cases included recomputing the prepared-object seal after changing `next_ev` or `gdn_after`. Both were rejected.

The remaining discrepancy is precise. [llb_omega_tx.h:1879–1883](host/llb_omega_tx.h#L1879) initializes three fields from coordinator authority. [Lines 2451–2453](host/llb_omega_tx.h#L2451) require them to match that authority throughout verification.

A valid frozen hybrid fixture returned:

```text
verifier=0 backend=3 contract_zero=0 base_zero=0
```

This is a defensible integrity design. It satisfies the distinction documented in the TX receipt between prepared-only fields and coordinator-derived fields. It does not satisfy the Round 2D request’s literal zero-field requirement.

**Required resolution:** reconcile the specification with the coordinator-derived invariant, or implement the requested frozen-state representation.

### P0.2 — Persistence and shared-memory tracking

The original in-place truncation defect is repaired. The replacement uses a dedicated lock and atomic temporary-file publication through [llb_world_stm.h:735–770](host/llb_world_stm.h#L735).

Independent CPU checks also confirmed:

| Check | Actual result |
|---|---:|
| Short regular file supplied as `work_meter.bin` | `-9` |
| Short regular file supplied as `world_state.bin` | `-9` |
| Invalid meter/state file type | `-9` |
| Duplicate recurrence registration | `-7` |
| Duplicate counterexample registration | `-7` |
| Duplicate network registration | `-7` |

Here `-9` is `LLB_TX_ERR_IO` and `-7` is `LLB_TX_ERR_EVIDENCE`.

**Two shared-memory recovery defects remain.**

1. **Lock creation race.** [llb_omega_tx.h:1668–1673](host/llb_omega_tx.h#L1668) creates the visible lock file before acquiring `flock`. A concurrent recovery can acquire and unlink that file through [lines 1057–1072](host/llb_omega_tx.h#L1057). The creator can then successfully lock its already-unlinked inode. Subsequent recovery discovers owners exclusively through visible `.lock` files.

2. **Failed orphan-list reads discard recovery information.** [Lines 1022–1041](host/llb_omega_tx.h#L1022) unlink the list even if opening or reading it fails. The caller subsequently removes its lock file.

I exercised the changed C routines with an in-memory filesystem model and injected the corresponding scheduling and I/O conditions.

| Modeled condition | Result |
|---|---|
| Live owner already holding lock | Preserved correctly |
| Recovery between creation and acquisition | Creator succeeds with no visible lock |
| Subsequent recovery | Orphan remains untracked |
| Orphan-list read returns `EIO` | Tracking files removed, orphan remains |

These are modeled interleavings. I did not rerun a filesystem-mutating multiprocess experiment.

The archived [Clang log](/tmp/minsky-omega-build/c6-tx/logs/omega_tx_clang.log) confirms **275/275 checks passed**, including 22/22 crash configurations on each filesystem. Those results remain valid within their tested coverage.

**TX verdict — NEEDS-FIX.** Withhold `VERIFIED-BANK (MULTI-PROCESS LINUX)` until lock acquisition and recovery cleanup preserve discoverability under these failure conditions.

## 3. C6-SILICON

### Unit 2A — APPROVED-FOR-GPU

The reviewed silicon delta contains no ReTree changes. Carry forward the Round 2C **83/83 CPU oracle** clearance and the original hardware acceptance requirements.

### Unit 2B-1 — NEEDS-FIX

The frozen digest is correctly bound at [judge_quality.py:14](../minsky-omega-lab/omega/c6_silicon/judge_quality.py#L14).

I exercised the actual CLI entry point using the frozen tapes, archived `m_ok.bin` and `r_ok.bin` fixtures under `/tmp/minsky-omega-build/c6-silicon/`, and an in-memory single-token tape alteration. Receipt output was redirected to memory.

| Input | Verdict | Eligible | Exit |
|---|---|---:|---:|
| Frozen tapes, default | `PASS-EQUIV` | true | 0 |
| Altered tapes, default | `INVALID` | false | 1 |
| Altered tapes, empty override | `DIAGNOSTIC_NON_FROZEN` | false | 1 |
| Altered tapes, replacement override | `DIAGNOSTIC_NON_FROZEN` | false | 1 |
| Frozen tapes, explicit frozen digest | `PASS-EQUIV` | true | 0 |
| Altered tapes, empty override + `--allow-diagnostic` | `DIAGNOSTIC_NON_FROZEN` | false | **0** |
| Altered tapes, replacement override + `--allow-diagnostic` | `DIAGNOSTIC_NON_FROZEN` | false | **0** |

The original false-certification defect is closed. Altered tapes cannot earn a certification verdict through these overrides.

The remaining exit-status discrepancy is explicit at [judge_quality.py:378–381](../minsky-omega-lab/omega/c6_silicon/judge_quality.py#L378). `diag_ok` independently authorizes exit zero. The CLI also treats an explicitly supplied identical frozen digest as equivalent to omitting the option.

**Required repair:** reserve exit zero for successful certification under the requested contract. Keep alternative-corpus diagnostics ineligible and exit 1. Distinguish explicit overrides from an omitted argument if every explicit override must be diagnostic.

### Unit 2B-2 — APPROVED-FOR-GPU

The native Qwen and replay sources are unchanged across this delta.

Carry forward Round 2C’s **59/59 CPU checks**, **17/17 prefix comparisons** and mandatory hardware Gate A and compute-sanitizer requirements.

### Unit 2C — APPROVED-FOR-GPU

#### BF16 projection

I compiled the actual projection and expansion routines into an in-memory LLVM CPU fixture. I independently decoded every stored BF16 entry into integer multiples of \(2^{-133}\), allowing exact summation without relying on the implementation’s floating-point accumulator.

The random vectors used SplitMix64 seed `0x51600128`, the source test’s distribution, 128 experts and scale −4.

| Requested cap | Random vectors | Exact nonzero sums | Observed peak | Symmetric tie sum |
|---:|---:|---:|---:|---:|
| 2.0 | 4,096 | 0 | 2.0 | 0.0 |
| 0.1 | 4,096 | 0 | 0.099609375 | 0.0 |
| 0.37 | 4,096 | 0 | 0.369140625 | 0.0 |

**12,288/12,288 random projections and 3/3 symmetric ties passed.** The two previously residual tie entries are now stored as zero.

The implementation is at [llb_gemma4_suffix_batch.h:132–280](../eureka-minsky-omega/host/llb_gemma4_suffix_batch.h#L132). The updated regression test requires exact zero.

This establishes the requested empirical conformance. The bounded balancing loop still lacks a final explicit postcondition check, so the results do not constitute a universal proof over every possible input.

#### Seed parsing and commit authorization

The actual C parser and commit verifier passed independent in-memory CPU checks.

| Control | Result |
|---|---|
| JSON literals `1e3`, `2.0`, `-0` | Rejected |
| Ordinary decimal integer | Accepted |
| Maximum unsigned 64-bit decimal string | Accepted |
| Overflowing decimal string | Rejected |
| Master commit structure | 1,360 bytes |
| Master and silicon accepted-tape CID calculations | Identical |
| Retained Round 2D Arena commits | 3/3 accepted |
| Changed accepted token | 3/3 rejected |
| Wrong next token | 3/3 rejected |
| Replayed commit CID | 3/3 rejected |

The retained records came from the namespaced `sort_n8` T/W runs under `/tmp/minsky-omega-build/c6-arena/tx/20261226T18252*/`.

The reader enforces fixed length at [gemma4_minsky_session.c:186–215](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L186). The position and accepted-tape checks are present at [lines 304–315](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L304), using the preserved winning lane IDs at [lines 1416–1420](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L1416).

#### Smoke oracle and KV accounting

The stochastic continuation oracle is corrected at [lines 2212–2228](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L2212).

The six preliminary RNG advances account for the initial generator advance, root sampling and four preceding token predictions. Sampling the step-four serial logits consumes the seventh draw.

An independent two-logit C fixture produced:

- **8/8** matching sampled terminal tokens and RNG states.
- **3/8** sampled tokens differing from the greedy prediction, confirming the original regression’s significance.

The smoke gate now requires sampled-token agreement followed by **32/32 continuation matches**.

Exact KV accounting at [lines 2058–2064 and 2159–2165](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L2058) agrees with the promotion implementation’s SWA and active global K/V row accounting.

**Unit 2C verdict — APPROVED-FOR-GPU.** The hardware smoke must still demonstrate the 32/32 continuation result and actual copy accounting.

## 4. C6-ARENA — NEEDS-FIX

Reviewed `c8199a01..29cdaa36` against the [Arena build receipt](../minsky-omega-lab/omega/receipts/c6-arena/c6_arena_build_receipt.json).

### P0.5 — Provenance and persistent evidence

| Requirement | Result |
|---|---|
| Master TX commit `84a803a4` | MATCH |
| Recomputed 52-header source cache key | `338e09478f69` |
| Loaded shared-library digest | `cb8f045c70d1cf60…` |
| New evidence and prepared-object domain identifiers in library | Confirmed |
| Scored search requires pinned library | PASS |
| Unique run namespace with exclusive directory creation | PASS |
| Previous transaction directories retained | PASS |
| Task-scoped C11 evidence across rounds | PASS |
| Deferred grading preserves original provenance | **FAIL** |

The new evidence-store lifecycle at [run.py:563–615](../minsky-omega-lab-w3/omega/c6_arena/run.py#L563) operates across rounds and rotates at partition changes.

A controlled CPU runner fixture with real C11 evidence ingestion and simulated transaction persistence retained eight atoms in the first epoch and 32 atoms across four subsequent rounds in the second epoch.

The remaining defect is at [run.py:1038–1045](../minsky-omega-lab-w3/omega/c6_arena/run.py#L1038).

```python
obj["c11_evidence_so_sha256"] = obj.get("c11_evidence_so_sha256", so_sha)
```

Deferred grading supplies the current library digest when the original search receipt lacks one.

I tested the actual grade-only control flow with an in-memory synthetic 20-task receipt, simulated successful hidden grading and memory-only output.

| Stage | Result |
|---|---|
| Original receipt with missing library digest | Judge rejects |
| `--grade-only` | Exit 0, current digest inserted |
| Resulting receipt | Judge reports zero validation errors |

Loading the correct library during grading cannot establish which library produced the earlier search evidence.

**Required repair:** require the original search receipt’s digest to be present and equal to the frozen pin before deferred grading. Preserve it unchanged.

### P0.6 — Single completion timestamp

**PASS.** The deadline split is repaired.

I exercised the actual runner with controlled monotonic clocks, simulated transaction persistence and the frozen `sort_n8` proposal.

| Completion time | Arm 1 final cost | Arm 2 final cost | First solve |
|---:|---:|---:|---|
| 23.999 s | 19 | 19 | 48 rows, 23.999 s |
| 24.000 s | 19 | 19 | 48 rows, 24.000 s |
| 24.001 s | 28 | 28 | None |

Later bookkeeping occurred after the deadline in every case. The accepted incumbents retained consistent solve measurements.

The relevant decisions are at [run.py:817–828](../minsky-omega-lab-w3/omega/c6_arena/run.py#L817) and [lines 868–887](../minsky-omega-lab-w3/omega/c6_arena/run.py#L868).

### P0.7 — Statistical classifier validation

**PASS for all requested receipt-field checks.**

The hardened [_validate_arm_receipt()](../minsky-omega-lab-w3/omega/c6_arena/judge.py#L166) correctly requires the library pin, strict improvement counts, history-length consistency, nonempty commit-path strings, finite measurements and bounded first-solve work.

Independent extensions of the existing synthetic 20-task fixture produced **35/35 negative-control rejections**. The valid control returned zero validation errors.

The read-only-compatible upstream tests `test_01`, `test_02` and `test_06` also passed **3/3**.

This validates the requested receipt structure. The classifier checks commit-path strings without independently reopening and authenticating each referenced artifact.

**Arena verdict — NEEDS-FIX.** Withhold the three-task mini-canary and both full campaigns pending provenance and wire closure.

## 5. Cross-Branch JSONL Wire Parity — NEEDS-FIX

The nominal C producer and Python consumer now agree on accepted-tape identity, promotion fields, transactional confirmation and canonical lane ordering.

Independent in-memory response injection established the following.

| Response condition | Actual client behavior |
|---|---|
| Missing initialization configuration flags | Rejected |
| Boolean batch token, ID, lane or step count | Rejected |
| Accepted length exceeding executed steps | Rejected |
| Incorrect aggregate useful-token count | Rejected |
| Duplicate lane | Rejected |
| Reversed valid lanes | Canonicalized |
| `tx_verified:false` or integer `1` | Rejected |
| Wrong promotion next token | Rejected |
| Negative final useful or padding rows | Rejected |
| **Negative initialization useful or padding rows** | **Accepted** |
| **Missing final configuration flags** | **Accepted** |
| **Final `fold_global_kv:false` or integer transactional mode** | **Accepted** |
| **Serial `tokens_generated:true`** | **Accepted** |

The reversed-lane runner fixture independently selected **lane 1 at capture step 4** on all four eligible rounds.

The outstanding issue is inconsistent validation across response paths.

- [run.py:138–150](../minsky-omega-lab-w3/omega/c6_arena/run.py#L138) validates configuration during initialization.
- [run.py:308–309](../minsky-omega-lab-w3/omega/c6_arena/run.py#L308) returns subsequent `STATS` responses without common validation.
- [run.py:929–940](../minsky-omega-lab-w3/omega/c6_arena/run.py#L929) validates final counters while omitting configuration checks.
- [run.py:190–199,711–719](../minsky-omega-lab-w3/omega/c6_arena/run.py#L190) permits boolean serial counts through integer coercion.

**Required repair:** centralize configuration and nonnegative strict-integer validation inside `stats()`, retain the expected transactional mode for every invocation, and apply strict integer validation to serial generation accounting.

**Wire verdict — NEEDS-FIX.** The accepted-tape and transactional promotion interoperability checks themselves pass.

## 6. Remaining closure ledger

| Priority | Status | Remaining work |
|---|---|---|
| P0.1 | Partial | Resolve frozen coordinator-field specification discrepancy |
| P0.2 | Partial | Eliminate lock creation race and preserve orphan records on read failure |
| P0.3 | Partial | Require non-certifying diagnostic exit 1 |
| P0.4 | **CLOSED** | Hardware execution remains pending |
| P0.5 | Partial | Reject missing original library provenance during deferred grading |
| P0.6 | Partial | Complete consistent STATS and serial integer validation |
| P0.7 | **CLOSED** | Requested classifier controls pass |

No statistical or numerical threshold amendment is warranted. The [Verdict Gates v2](/home/omen/agent-lib/entries/verdict-gates-v2.md), [tolerance doctrine](/home/omen/agent-lib/TOLERANCE-DOCTRINE.md) and [elpis margins](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md) remain applicable.

This review is delivered inline to preserve the read-only contract. Independent CPU test results are recorded above. Filesystem-mutating crash suites and GPU smoke tests were not rerun.

## SUMMARY

| Certification target | Round 2D verdict | Decisive finding |
|---|---|---|
| Amendment A1 Preregistrations | **VERIFIED** | Both frozen hashes retained |
| C6-TX | **NEEDS-FIX** | Lock creation race, orphan cleanup and frozen-field discrepancy |
| C6-SILICON 2A | **APPROVED-FOR-GPU** | Round 2C clearance retained |
| C6-SILICON 2B-1 | **NEEDS-FIX** | Non-frozen diagnostics can exit zero |
| C6-SILICON 2B-2 | **APPROVED-FOR-GPU** | Round 2C clearance retained |
| C6-SILICON 2C | **APPROVED-FOR-GPU** | Exact BF16 checks, tape binding and corrected smoke oracle |
| C6-ARENA | **NEEDS-FIX** | Deferred grading can manufacture missing provenance |
| Cross-Branch JSONL Wire Parity | **NEEDS-FIX** | Inconsistent STATS validation and serial integer coercion |

**GPU clearance — standalone Units 2A, 2B-2 and 2C only. HOLD `--mini-canary`, Campaign T and Campaign W.**

**0 GPU calls · 0 GPU locks · 0 file modifications.**