# ASTRA CEILING 6.0 — Round 2E Final Micro-Stamp

**Decision — HOLD integrated GPU launch.** C6-ARENA and Cross-Branch JSONL Wire Parity pass. Two narrow error-handling discrepancies remain in C6-TX and C6-SILICON Unit 2B-1.

**Review discipline:** 0 GPU calls · 0 GPU locks · 0 filesystem modifications · 0 threshold changes.

## 1. Provenance — VERIFIED

I independently recomputed the following SHA-256 digests. Both requested commit ranges also pass `git diff --check`.

| Artifact | Verified SHA-256 prefix | Result |
|---|---|---|
| Silicon Amendment A1 | `b82dced5e15a4660` | MATCH |
| Arena Amendment A1 | `f61a493d54665ee4` | MATCH |
| Frozen tapes | `34078f5cbf66b20a` | MATCH |
| Quality judge | `6d2f49a36a83e447` | MATCH |
| TX receipt | `456d63ee6d082b26` | MATCH |
| Arena receipt | `b441bdc42a870890` | MATCH |
| C11 shared library | `69d55a255ab77126` | MATCH |
| Arena task manifest | `3c4eda73f741c69c` | MATCH |

Both worktrees match their requested commits and parents. P0.1 is closed under the clarified coordinator-derived invariant. P0.4 and P0.7 retain their Round 2D clearance.

## 2. C6-SILICON Unit 2B-1 — NEEDS-FIX

### P0.3 — Certification exit status repaired

[judge_quality.py:369–384](../minsky-omega-lab/omega/c6_silicon/judge_quality.py#L369) correctly distinguishes an omitted digest from an explicit override. Exit zero now requires eligibility, successful calibration and `PASS-EQUIV`.

I executed the actual CLI entry point using the frozen tapes, archived CPU fixtures under `/tmp/minsky-omega-build/c6-silicon/`, and an in-memory tape alteration. Receipt writes were redirected to memory.

| Input | Verdict | Eligible | Exit |
|---|---|---:|---:|
| Frozen, default | `PASS-EQUIV` | true | 0 |
| Altered, default | `INVALID` | false | 1 |
| Explicit frozen digest | `DIAGNOSTIC_NON_FROZEN` | false | 1 |
| Explicit empty digest | `DIAGNOSTIC_NON_FROZEN` | false | 1 |
| Explicit replacement digest | `DIAGNOSTIC_NON_FROZEN` | false | 1 |
| Frozen + diagnostic | `DIAGNOSTIC_NON_FROZEN` | false | 1 |
| Altered + matching override + diagnostic | `DIAGNOSTIC_NON_FROZEN` | false | 1 |

**16/16 primary combinations passed**, including every combination of frozen versus altered tapes, the four digest settings and the diagnostic flag.

### Remaining discrepancy — Diagnostic failure receipts

Three additional archived negative controls exposed an exception to the requested unconditional diagnostic classification.

| Fixture with `--allow-diagnostic` | Receipt verdict | Receipt eligibility | Exit |
|---|---|---|---:|
| `m_badcal.bin` | `INVALID` | **Missing** | 1 |
| `r_badn.bin` | `INVALID` | false | 1 |
| `r_badm.bin` | `INVALID` | false | 1 |

The early validation returns at [lines 212–253](../minsky-omega-lab/omega/c6_silicon/judge_quality.py#L212) use the default `INVALID` verdict. The calibration-failure receipt at [lines 275–293](../minsky-omega-lab/omega/c6_silicon/judge_quality.py#L275) also omits `certification_eligible`.

**Required repair:** apply the diagnostic classification consistently to early failures, retain the underlying failure reason and explicitly serialize `certification_eligible: false`.

There is **no remaining false-certification exit-zero path** in the tested cases. The outstanding issue concerns the exact receipt contract.

## 3. C6-TX — NEEDS-FIX

Reviewed `84a803a4..829267eb` against the [TX receipt](../minsky-omega-lab/omega/receipts/c6-tx/c6_tx_receipt.json).

### P0.2 — Creation race and list recovery

The principal Round 2D defects are repaired.

| Requirement | Result |
|---|---|
| Create and acquire owner lock under `world.lock` | PASS |
| Verify positive link count and matching device/inode | PASS |
| Retry after an unlinked acquisition | PASS |
| Release acquired lock on subsequent initialization failure | PASS |
| Check owner inode before reaping | PASS |
| Preserve tracking records on list read and `shm_unlink` failures | PASS |

The acquisition and release logic is at [llb_omega_tx.h:1070–1105](host/llb_omega_tx.h#L1070), [1810–1829](host/llb_omega_tx.h#L1810) and [1906–1910](host/llb_omega_tx.h#L1906).

I compiled the changed C helpers directly into an in-memory Clang/LLVM fixture with modeled filesystem operations and injected failures.

| Injected condition | Return | Both records preserved |
|---|---:|---|
| Live owner | 0 | Yes |
| List open `EACCES` | −9 | Yes |
| List symlink | −9 | Yes |
| List directory | −9 | Yes |
| List `fstat` failure | −9 | Yes |
| Read `EIO` | −9 | Yes |
| Premature EOF | −9 | Yes |
| `shm_unlink` failure | −9 | Yes |
| Lock `fstat` failure | **0** | Yes |
| Lock `lstat` failure | **0** | Yes |
| Non-regular FIFO lock | **0** | **No** |
| Directory enumeration `EIO` | **0** | Yes |

Here −9 is `LLB_TX_ERR_IO`.

### Remaining discrepancy — Reaper metadata errors

[llb_omega_tx.h:1138–1144](host/llb_omega_tx.h#L1138) combines metadata failures and stale-inode conditions into a single `continue` branch. It also lacks a regular-file check on the lock descriptor.

Consequently, the modeled non-regular lock was accepted and both tracking records were removed. Genuine lock metadata errors returned success.

Additionally, [line 1115](host/llb_omega_tx.h#L1115) treats directory enumeration failure as ordinary end-of-directory.

**Required repair:** distinguish genuine metadata errors from disappeared entries, reject non-regular lock descriptors, and propagate directory enumeration errors. Preserve both records on these failure paths.

The archived [Clang E2E log](/tmp/minsky-omega-build/c6-tx/logs/omega_tx_clang.log) confirms **286/286 PASS**, including 22/22 crash boundaries on each filesystem. Those results remain valid within their coverage. I did not rerun filesystem-mutating multiprocess tests.

**Verdict — withhold `VERIFIED-BANK (MULTI-PROCESS LINUX)` pending this narrow recovery correction.**

## 4. C6-ARENA — APPROVED-FOR-GPU

### P0.5 — Deferred-grading provenance CLOSED

The [Arena build receipt](../minsky-omega-lab/omega/receipts/c6-arena/c6_arena_build_receipt.json) matches `bce8585f` and identifies master TX `829267eb`.

I independently recomputed the bridge source digest `94f9c894a173`, loaded the existing shared library through its pinned loader and confirmed its full SHA-256.

[run.py:1068–1084](../minsky-omega-lab-w3/omega/c6_arena/run.py#L1068) now checks all three original search commitments before hidden grading.

| In-memory grade-only control | Result |
|---|---|
| Missing, null or incorrect library digest | 3/3 rejected |
| Missing, null or incorrect preregistration digest | 3/3 rejected |
| Missing, null or incorrect manifest digest | 3/3 rejected |
| Valid original commitments | 1/1 preserved |

All nine negative controls were rejected before grading or output. The valid control used simulated hidden grading and memory-only receipt output.

**No provenance substitution remains.**

### P0.6 — JSONL validation CLOSED

I injected JSONL responses through the actual `LiveSessionClient` using memory-backed streams.

| Validation path | Negative controls rejected |
|---|---:|
| Initialization `STATS` | 58/58 |
| Final `STATS` | 58/58 |
| Serial `GENERATE` | 30/30 |
| `PREFILL` | 12/12 |
| `COUNT_TOKENS` | 6/6 |
| **Total** | **164/164** |

Valid controls passed, including zero-token generation.

[run.py:317–336](../minsky-omega-lab-w3/omega/c6_arena/run.py#L317) centralizes context capacity, folding, transactional mode, strict meter types, nonnegativity and accounting consistency.

[Lines 167–208](../minsky-omega-lab-w3/omega/c6_arena/run.py#L167) reject boolean integer substitutions across the requested serial fields. The optional `tokens` alias is strictly validated when supplied. `tokens_generated` remains mandatory and bounded.

**Cross-Branch JSONL Wire Parity — APPROVED.**

The three-task mini-canary and full twenty-task Campaign T and W configurations receive Arena-side approval. Integrated execution remains subject to the outstanding TX and Silicon gates.

## SUMMARY

| Certification target | Round 2E verdict | Disposition |
|---|---|---|
| Amendment A1 Preregistrations | **VERIFIED** | Both frozen hashes retained |
| C6-TX | **NEEDS-FIX** | Lock metadata and enumeration error handling |
| C6-SILICON 2A | **APPROVED-FOR-GPU** | Round 2D retained |
| C6-SILICON 2B-1 | **NEEDS-FIX** | Diagnostic failure receipt classification |
| C6-SILICON 2B-2 | **APPROVED-FOR-GPU** | Round 2D retained |
| C6-SILICON 2C | **APPROVED-FOR-GPU** | Round 2D retained |
| C6-ARENA | **APPROVED-FOR-GPU** | P0.5 and P0.6 closed |
| Cross-Branch JSONL Wire Parity | **APPROVED** | 164/164 negative controls rejected |
| **Integrated GPU launch** | **HOLD** | **Two narrow conformance corrections remain** |