# ASTRA CEILING 6.0 — Round 2C Pre-GPU Sign-Off

**Decision — HOLD the integrated GPU launch. Retain standalone GPU clearance for Units 2A and 2B-2.**

The Round 2C changes close most of the specifically named Round 2B defects. Independent CPU checks nevertheless reproduce remaining transaction-integrity, numerical, receipt-validation and JSONL conformance failures.

**Audit discipline — 0 GPU calls, 0 GPU locks, 0 file modifications.** No thresholds were changed.

## 1. Provenance and Amendment A1

All three worktrees match their requested commits, with clean tracked working files. All three source diffs pass `git diff --check`.

| Artifact | Independently verified SHA-256 prefix | Result |
|---|---|---|
| Silicon A1 | `b82dced5e15a4660` | MATCH |
| Arena A1 | `f61a493d54665ee4` | MATCH |
| Frozen tapes | `34078f5cbf66b20a` | MATCH |
| Corpus manifest | `8cbb02c6ba28cfaf` | MATCH |
| Quality judge | `5ca5a8ad6ecc9f33` | MATCH |
| TX receipt | `9e3f174bf49b9655` | MATCH |
| Arena receipt | `8ad4b6301be0fbfb` | MATCH |
| C11 shared library | `2424bd6c9f61abdc` | MATCH |
| Hidden nonbinary suite | `020d58e3a4da6cb7` | MATCH |
| Canonical task manifest | `3c4eda73f741c69c` | MATCH |

I independently rehashed all seven TX source files, fourteen TX scratch binaries and both Arena sanitizer binaries. All matched their receipts.

The [Silicon A1 amendment](../minsky-omega-lab/omega/prereg/2026-12-26-c6-silicon-v2core.md#L165) records the replacement corpus and mandatory input-validation rules. The [Arena A1 amendment](../minsky-omega-lab/omega/prereg/2026-12-26-c6-power-arena.md#L145) records the hidden digest, checkpoint four, depth clamp, lowest eligible failed lane and commit-before-promote ordering.

Both amendments are dated `2026-12-26T17:35:00Z` and declare zero prior relevant trials and zero threshold changes. The available receipts are consistent with those declarations. Historical absence of execution cannot be independently established from source alone.

**Amendment A1 verdict — VERIFIED.**

## 2. C6-TX — NEEDS-FIX

Reviewed `5f24cccc..395bd206` and the [TX receipt](../minsky-omega-lab/omega/receipts/c6-tx/c6_tx_receipt.json).

### Confirmed closures

| Requirement | Independent finding |
|---|---|
| Continuation ownership and write fields | All eight requested field mutations rejected with `LLB_TX_ERR_SEAL` |
| Six prepared object references | All six individual CID mutations rejected |
| Existing same-sized CAS object | Content recomputation implemented at `llb_omega_tx.h:788–807` |
| Comparator specification | Changing either comparator count or comparator payload changes the goal CID |
| Registry and witness partition | Implemented at `:729–759,2074–2089,2203–2219` |
| Live prepared-owner lease | Nonblocking `flock` implemented |
| Recovery journal identity | Journal digest, predecessor world and epoch checked |
| Continuation recovery | Correct premise argument and epoch restoration at `:1368–1382` |
| Crash matrix | 22 distinct fault configurations at `test_omega_tx_e2e.c:1422–1443` |

The archived [Clang execution log]( /tmp/minsky-omega-build/c6-tx/logs/omega_tx_clang.log) reports **248/248 checks**, including 22/22 on each filesystem. I inspected that evidence without rerunning the filesystem-mutating matrix.

### P0.1 — Prepared decision inputs remain mutable

I executed the actual freeze and six-seal verification routines through an in-memory LLVM CPU fixture, including a prepared-state fixture with a valid prepared-object seal.

| Additional single-bit mutation | Verifier return | Required |
|---|---:|---|
| `tx->next_ev` | **0** | Reject |
| `tx->gdn_after` | **0** | Reject |
| `tx->log_prefix` | **0** | Reject |
| `tx->delta_ev_cid` | **0** | Reject |
| `tx->problem` | **0** | Reject |

`0` means `LLB_TX_OK`.

[llb_omega_tx.h:2496–2526](host/llb_omega_tx.h#L2496) recomputes resource payloads without comparing every separately cached digest consumed by publication at `:2885–2887,2927–2939`.

The merged-evidence discrepancy is particularly decisive. Publication copies the mutable `next_ev` into the authoritative decision, while recovery independently verifies the merged evidence object against that value at `:1301–1305`. A successful live decision can consequently produce an unrecoverable record.

**Required repair:** derive those decision fields from the verified representation or bind and revalidate them before publication.

### P0.2 — Shared-memory and persistence failure paths

| Location in `host/llb_omega_tx.h` | Remaining defect |
|---|---|
| `:993–1008,1916` | The newly durable shared-memory registration is subsequently truncated and rewritten in place. Death between truncation and rewrite loses the orphan record. |
| `:1404–1426` | A failed or short meter read is silently ignored before writing the local snapshot. |
| `:1429–1440` | An unreadable world-state record increments only the local abort counter and returns success. |
| `:2161–2185` | An identical duplicate goal registration returns success, although conflicting registration is rejected. |

I independently supplied an invalid state-file path to the abort persistence helper. The underlying state reader returned `-1`, while the persistence helper returned **`0`**.

Exact duplicate registration returned `0`, conflicting checker registration returned `-7`, and the registry retained one goal. The registration is idempotent but does not satisfy the requested explicit duplicate rejection.

The successful-path meter merge and missing-preparation abort rejection are implemented correctly.

**TX verdict — NEEDS-FIX.** Multi-process bank certification remains withheld.

## 3. C6-SILICON

### Unit 2A — APPROVED-FOR-GPU

The ReTree source remains unchanged across the reviewed delta. I reran its CPU-only oracle through LLVM.

**83/83 checks passed.**

The original ten-point hardware acceptance requirements remain in force.

### Unit 2B-1 — NEEDS-FIX

The [quality adapter](../minsky-omega-lab/omega/c6_silicon/judge_quality.py) passes its built-in ten-control self-test.

I additionally exercised its actual CLI entry point with in-memory receipt streams and the archived fixtures under `/tmp/minsky-omega-build/c6-silicon/`.

| Input | Verdict | Exit |
|---|---|---:|
| Clean evidence | `PASS-EQUIV` | 0 |
| Failed calibration | `INVALID` | 1 |
| Missing repeat / truncated main | `INVALID` | 1 |
| Negative or nonfinite KL, all four routes | `INVALID` | 1 |
| Negative or nonfinite repeat maximum difference | `INVALID` | 1 |
| Unnormalized probabilities | `INVALID` | 1 |
| Altered context token, default configuration | `INVALID` | 1 |
| **Altered context token, empty digest override** | **`PASS-EQUIV`** | **0** |
| **Altered context token, replacement digest override** | **`PASS-EQUIV`** | **0** |

Failed calibration correctly withholds the candidate result. Individual calibration diagnostics remain visible.

The remaining blocker is at [judge_quality.py:172–182,335–343](../minsky-omega-lab/omega/c6_silicon/judge_quality.py#L172). The certification CLI accepts a caller-selected expected digest, and an empty string disables enforcement altogether.

**Required repair:** make the A1 digest unconditional for certification. Any alternative-corpus diagnostic must be incapable of returning a certification verdict.

### Unit 2B-2 — APPROVED-FOR-GPU

The native Qwen source and replay adapter retain their Round 2B identities.

Fresh CPU-only execution produced:

- **59/59** checks with receipt-file generation disabled.
- **17/17** bit-exact prefix comparisons.
- **4/4** negative controls.
- Zero precommit mutations and nonfinite results.

The replay self-test and explicit synthetic-schema replay passed. Both archived CPU receipt hashes match Round 2B.

Retain the mandatory native Gate A inspection and compute-sanitizer requirement before any hardware speed verdict.

### Unit 2C — NEEDS-FIX

#### BF16 projection

I executed the actual CPU projection over 4,096 deterministic 128-expert vectors per cap, using the source test’s SplitMix64 initialization.

| Requested cap | Observed peak | Ordinary nonzero means |
|---:|---:|---:|
| 2.0 | 2.0 | 0/4,096 |
| 0.1 | 0.099609375 | 0/4,096 |
| 0.37 | 0.369140625 | 0/4,096 |

The requested magnitude bounds held. Exact zero sum still has a counterexample.

With `r_base` all zero, `r_fail = [0, 0, 63 × +1, 63 × −1]` and scale `−4`, the two nominally zero entries retain small, same-sign BF16 values.

| Cap | Residual BF16 entries | Exact stored mean |
|---:|---|---:|
| 2.0 | `0x27aa`, `0x27aa` | 7.3726 × 10⁻¹⁷ |
| 0.1 | `0x25aa`, `0x25aa` | 4.6079 × 10⁻¹⁸ |

The other 126 entries cancel exactly. Ordinary sequential double accumulation hides the residual.

[llb_gemma4_suffix_batch.h:168–198,230–236](../eureka-minsky-omega/host/llb_gemma4_suffix_batch.h#L168) can terminate without establishing an exact stored sum. The regression test at `gemma4_suffix_batch.c:350` allows means up to `1e-6`.

This is a strict specification discrepancy. The observed residual itself provides no evidence of meaningful model-quality degradation.

#### Session validation and authorization

I executed the actual C seed parser, capture validator and commit verifier through CPU-only LLVM fixtures.

| Check | Result |
|---|---|
| Whitespace, signed and overflowing seed strings | Rejected |
| Maximum unsigned 64-bit decimal string | Accepted |
| Missing or mismatched capture identity | Rejected |
| Retained post-genesis Arena commits | **76/76 accepted** |
| Wrong epoch, lane, prefix or next token | **304/304 rejected** |
| Reused commit CID | **76/76 rejected** |

The `OMCM0002` structure is 1,360 bytes. The reader’s field offsets agree with the master TX structure.

Two qualifications remain.

- `gemma4_minsky_session.c:90–110` accepts JSON numeric literals `1e3`, `2.0` and `-0`. Its string path enforces decimal digits.
- `:159–200,275–283` accepts variable-length records and does not compare the commit's accepted-tape CID against the actual winning lane history. I found retained records with identical epoch, lane, accepted length, next token and parent position but different tape CIDs.

#### Smoke regression

The smoke fixture genuinely uses `ses_dispatch_line()` at `:1752–1766`. Nested-command, abort, anchor, RNG and meter checks are substantive improvements.

The continuation oracle remains inconsistent.

- `:1797–1799,1272–1277` generates stochastic terminal predictions.
- `:1382,807–810` starts greedy continuation from the stored sampled prediction.
- `:2112–2120` obtains the reference prediction independently through greedy serial forwarding.

A two-logit CPU fixture using the actual sampler and smoke seeds produced different sampled and greedy sixth tokens on three of eight lanes. A correct promotion can therefore fail the smoke comparison.

Furthermore, `:2059–2065` checks only positive versus zero copied bytes. It does not establish the exact accepted KV-byte count.

**Unit 2C verdict — NEEDS-FIX.** Align the continuation oracle, verify exact KV preservation and enforce the declared projection invariant before clearance.

## 4. C6-ARENA — NEEDS-FIX

Reviewed `29fac4bb..c8199a01` and the [Arena build receipt](../minsky-omega-lab/omega/receipts/c6-arena/c6_arena_build_receipt.json).

### Confirmed closures

| Requirement | Independent result |
|---|---|
| Master header cache key | All 52 matching headers included, digest `d4c1be3a6196` reproduced |
| Explicit incorrect library pin | Rejected before loading |
| Checked network witnesses | 20/20 accepted, 20/20 incorrect request IDs rejected |
| Winning token history | Archived `sort_n8` six-token tape CID independently reproduced |
| Boundary prediction | Retained epoch-2 record contains expected next token 77 |
| Segment rollover | In-memory runner fixture crossed 512 tokens, preserved predecessor CID and next token |
| Commit ordering | All six simulated commits preceded promotion |
| Arm 1 history | CPU fixture recorded incumbent costs `28 → 19` |
| Counterexample receipt | All 687 fixture entries retained |
| Hidden suite | Independently regenerated digest matches A1 |
| Deferred grading | `--grade-only` implemented |
| Duplicate T campaigns | `INVALID` |
| T efficiency plus W power only | `UNRESOLVED` |

The mixed classifier fixture recorded efficiency CI90 upper bounds of **0.25 for T** and **1.553846 for W**. The combined efficiency verdict was correctly withheld.

The three read-only-compatible Arena tests, `test_01`, `test_02` and `test_06`, all passed.

### P0.5 — Provenance and durable evidence

Three gaps remain in the integration.

1. [c11_evidence_bridge.py:376–391](../minsky-omega-lab-w3/omega/w3_proof_witnesses/c11_evidence_bridge.py#L376) enforces the expected library digest only when explicitly supplied or configured through `LLB_EVIDENCE_SO_SHA256`. The scored runner does not independently require the receipt pin.
2. [run.py:509–513](../minsky-omega-lab-w3/omega/c6_arena/run.py#L509) removes an existing deterministic transaction directory when an identical task, arm, campaign and seed are rerun. Earlier receipts can lose their referenced evidence.
3. `run.py:643–648,694–712` still constructs a fresh C11 evidence store each round. The persistent Python counterexample history is now complete, but checked C11 evidence is not maintained in a task-scoped partition across rounds.

The bridge now records actual token IDs and boundary predictions. Its `rng_counter + s` and synthetic KV rows remain CPU surrogates at `llb_evidence_exports.c:373–377`. They cannot establish full neural continuation equivalence.

### P0.6 — Deadline consistency

I exercised the runner with a controlled monotonic clock.

A winning `sort_n8` proposal completed at **23.999 seconds**. The later bookkeeping check observed **24.001 seconds**.

| Result | Observed |
|---|---|
| Final cost | 19 |
| Target | 23 |
| Incumbent history | `[28, 19]` |
| First-solve rows | `None` |
| First-solve seconds | `None` |

This reproduced for Arm 1 and the transient Arm 2 control.

[run.py:729–736,774–789,818–822](../minsky-omega-lab-w3/omega/c6_arena/run.py#L729) uses different timestamps for accepting an incumbent and recording the threshold crossing. An eligible improvement can subsequently invalidate its own receipt.

Use one authoritative completion timestamp for both decisions.

### P0.7 — Remaining classifier false positives

I extended the existing `test_06` synthetic 20-task fixture, retaining valid campaign labels and the frozen bootstrap configuration.

| Negative control | Actual dual verdict |
|---|---|
| T supplied twice | `INVALID` |
| Missing witness count | `INVALID` |
| Missing required solve measurement | `INVALID` |
| Negative server meter | `INVALID` |
| **Remove all TX fields from improved Arm 2 rows** | **`PASS_POWER`** |
| **Replace every required commit path with `null`** | **`PASS_POWER`** |
| **Nonfinite W first-solve time** | **`PASS_POWER`** |

The decisive locations are [judge.py:199–231](../minsky-omega-lab-w3/omega/c6_arena/judge.py#L199).

- Missing `verified_improvements` defaults to zero and bypasses durable evidence validation.
- `tx_commit_files` is checked by list length alone.
- Nonfinite elapsed values evade ordinary range comparisons.
- First-solve work can exceed reported total work without rejection.

The distinct-campaign and independent-efficiency repairs at `judge.py:387–409` are correct.

**Arena verdict — NEEDS-FIX.** Withhold both the mini-canary and full campaigns.

## 5. Cross-Branch JSONL Wire Parity — NEEDS-FIX

The nominal promotion and repulsive command schemas now agree across the pinned branches. The earlier missing-`tx_id` incompatibility is closed.

I independently exercised the Python response validators with inconsistent acknowledgements.

| Injected response | Client result |
|---|---|
| Duplicate lane | Rejected |
| Missing IDs | Rejected |
| String next token | Rejected |
| Wrong accepted prefix | Rejected |
| Negative physical rows or decode meter | Rejected |
| **Missing both configuration flags** | **Accepted** |
| **Boolean next token** | **Accepted** |
| **Accepted length exceeding executed steps** | **Accepted** |
| **Incorrect aggregate useful-token count** | **Accepted** |
| **Transactional acknowledgement with `tx_verified:false`** | **Accepted** |
| **Negative STATS useful or padding rows** | **Accepted** |

Source locations in [run.py](../minsky-omega-lab-w3/omega/c6_arena/run.py) are `:129–138,219–240,257–261,829–836`.

A separate A1 conformance failure occurs at `:635–641,713–714`. The runner accepts reordered lane responses and selects the first eligible lane encountered. Reversing an otherwise valid response selected **lane 7 instead of lane 1**, at the correct capture step four.

The current C producer emits sorted lanes. The Python receiver must enforce the frozen lowest-index rule independently.

**Wire verdict — NEEDS-FIX.** Require complete configuration acknowledgements, strict integer and accounting validation, positive transactional confirmation, winning-token agreement and order-independent failed-lane selection.

## 6. Required closure order

| Priority | Required repair |
|---|---|
| P0.1 | Bind remaining cached TX decision digests before publication. |
| P0.2 | Preserve shared-memory registrations across interrupted rewrites and fail closed on persistence read errors. |
| P0.3 | Make frozen-tape certification non-overridable. |
| P0.4 | Correct the smoke oracle, exact KV accounting, BF16 residual handling and winning-tape binding. |
| P0.5 | Require the pinned shared library and retain independently identifiable transaction and checked evidence histories. |
| P0.6 | Complete JSONL validation, deterministic lane selection and single-timestamp deadline accounting. |
| P0.7 | Validate actual durable evidence and finite, internally consistent solve measurements independently of optional counters. |

No numerical or statistical threshold relaxation is warranted. The existing Verdict Gates v2 and [elpis margin evidence](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md) remain applicable.

The review is delivered here inline to preserve the requested read-only execution contract.

## SUMMARY

| Certification target | Round 2C verdict | Decisive finding |
|---|---|---|
| **Amendment A1 Preregistrations** | **VERIFIED** | Both hashes and required frozen parameters confirmed |
| **C6-TX** | **NEEDS-FIX** | Five mutable decision inputs, interrupted SHM registration and persistence failures |
| **C6-SILICON 2A** | **APPROVED-FOR-GPU** | Fresh 83/83 CPU oracle pass |
| **C6-SILICON 2B-1** | **NEEDS-FIX** | Altered tapes earn `PASS-EQUIV` through digest override |
| **C6-SILICON 2B-2** | **APPROVED-FOR-GPU** | Fresh 59/59 CPU checks and 17/17 prefix parity |
| **C6-SILICON 2C** | **NEEDS-FIX** | Stochastic-versus-greedy smoke oracle and incomplete exact-state verification |
| **C6-ARENA** | **NEEDS-FIX** | Reproduced `PASS_POWER` without durable transaction evidence |
| **Cross-Branch JSONL Wire Parity** | **NEEDS-FIX** | Nominal schemas match, inconsistent acknowledgements still accepted |

**RTX 3090 clearance — standalone Units 2A and 2B-2 only. HOLD `--mini-canary` and both full 20-task campaigns.**

**0 GPU calls · 0 GPU locks · 0 file modifications.**