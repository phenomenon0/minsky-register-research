# ASTRA ROUND 1A — Pre-bank and pre-GPU audit

| Target | Verdict | Decision |
|---|---|---|
| W1-B — Continuation core, Belnap, OECP-2 | **`NEEDS-FIX`** | Hold banking. Reproduced continuation lifecycle and CvRDT correctness failures. |
| W1-C — Cognitive runtime and benchmarks | **`FIX-BEFORE-GPU`** | Hold GPU allocation. Correct the replay claims, live gates, and TB4 experimental controls first. |

**The central W1-C finding is that the claimed `6/6` preservation is false.** The actual result is `6/7`. The four historical Python rescues are genuine, but every one used substantially more reasoning tokens than the proposed W1B verifier receives.

I verified the pinned commits, read the three mandatory house-rule documents, executed CPU-only functional tests through in-memory Clang/LLVM compilation, and independently recomputed the historical receipts. No files modified, GPU accessed, containers launched, or model-generated Python executed.

The audit covers functional correctness, transaction semantics, experimental validity, accounting, and test coverage. Adversarial vulnerability discovery and security certification are outside its scope.

### Citation key

All subsequent paths are relative to these roots.

| Prefix | Location |
|---|---|
| `E/` | `/home/omen/worktrees/eureka-minsky-omega-dist/` |
| `L/` | `/home/omen/worktrees/minsky-omega-lab/` |
| `C/` | `L/omega/w1_cognition/` |
| `R/` | `L/omega/receipts/` |
| `H/` | `L/experiments/gemma4_v2_upgrades/counterfactual_search/results/` |
| `A` | `H/aime2025_gemma4_counterfactual_receipt.json` |
| `D` | `H/gemma4_armD_counterfactual_receipt.json` |
| `O` | `R/w1-cognition/offline_forensic_replay.json` |
| `P` | `L/omega/prereg/2026-12-26-w1-cognition.md` |

---

# 1. W1-B — `NEEDS-FIX`

## 1.1 Commit and receipt integrity

Verified using `git show 89877cbf --stat`, direct Git blob hashing, and worktree comparison.

- Engine commit `89877cbf72b8f1f37ecc275be57c918847b9519c`.
- Current engine branch `exp/omega-w2-gdn-unroll`, still pointing at that commit during inspection.
- Lab commit `1bea45501b80205ae195a5c7ae426a8fc6f4a6de`.
- Actual header lengths are **1,189 and 2,472 LOC**, totaling 3,661.

**Two of five recorded W1-B source digests disagree with the pinned commit.**

| Artifact | Recorded SHA-256 prefix | Actual prefix | Result |
|---|---|---|---|
| `host/llb_minsky_jump.h` | `fa88d4b9` | `fa88d4b9` | Match |
| `host/llb_continuation.h` | `5d9699b6` | `43e45ca6` | **Mismatch** |
| `host/llb_oecp2.h` | `f9b68bde` | `f9b68bde` | Match |
| `tests/test_minsky_jump.c` | `2a71cfa3` | `2a71cfa3` | Match |
| `tests/test_oecp2_distributed.c` | `781f087a` | `122bdcb4` | **Mismatch** |

Receipt reference `R/w1-continuation-core/SUMMARY.md:23–31`.

The mismatches persist when hashing `git show 89877cbf:<path>` directly. The child branch does not explain them.

The receipt directory is also currently untracked in the lab worktree. The summary declares 28,077 checks per compiler tier, although its GCC and sanitizer rows sum to 28,076.

**Required correction:** regenerate the verification receipts against the final source blobs, including compiler commands, source identities, executable digests and per-tier counts. The existing sanitizer result cannot establish coverage of the exact pinned source.

## 1.2 Transactional taint rollback — verified

**The `R_taint_mask` fix is correct for the current instruction set.**

`E/host/llb_minsky_jump.h:374–379,501–506` saves and restores the complete internally mutated VM state.

| State | Mutation source | Restored |
|---|---|---|
| `R[]` | Register arithmetic and assignments | Yes |
| `R_taint_mask` | Tainted writes and arithmetic propagation | Yes |
| `ops_executed` | Register operations | Yes |
| `LlbMjExec` | PC, counters, halt/generation state | Yes |
| Stack frames, spill arena, frame taint metadata | No internal writes from these instructions | Unchanged |

I traced the actual dispatch at `llb_minsky_jump.h:403–495` into `llb_minsky_reg.h:151–259`. The frame-taint helper only reads frame metadata.

The new regression at `E/tests/test_minsky_jump.c:542–623` genuinely exercises both propagation paths and compares the entire VM and executor against their snapshots.

Independent in-memory execution produced:

```text
test_minsky_jump: 1224 checks, 0 failures
```

One coverage qualification remains. Both new taint cases terminate through output overflow. Add explicit tainted arithmetic-error and loop-limit cases to substantiate the broader failure-path claim. The caller's output buffer and external encoder side effects are outside the VM transaction.

**Bank this individual fix.**

## 1.3 BLOCKER B1 — DDB can resume a reclaimed ancestor

**Location:** `E/host/llb_continuation.h:272–308,462–489,1161–1182`.

`llb_cont_resume()` resolves the destination, removes the previous active pin, invokes cascading reclamation, and only afterward installs the destination's active pin.

That order fails when the destination is an ancestor whose remaining lifetime depends on the current child.

I reproduced the ordinary lifecycle using a two-slot pool, relinquished caller ownership, and a DDB-selected ancestor.

```text
DDB=0 resume=0 live=0 active_get=-5
```

Both DDB lookup and resume reported success. The pool then contained zero live continuations. Resolving the newly active handle returned `LLB_CONT_ERR_STALE_GEN`.

This defeats the advertised generation-checked authority switch.

**Required edit at lines 470–487**

- Acquire the destination's active pin before releasing the old authority.
- Complete the authority transition before cascading reclamation.
- Preserve the same-reference fast path.
- Test ownerless ancestors, multi-level ancestry and repeated DDB rewind.
- Require every successful resume to leave a resolvable, sealed active continuation.

The current tests at `E/tests/test_oecp2_distributed.c:589–649` verify ancestor lookup, but leave the tested continuations owned. They miss the lifetime interaction.

## 1.4 BLOCKER B2 — CvRDT merge is order-dependent at capacity

**Location:** `E/host/llb_continuation.h:839–858,910–925,994–1003,1014–1048,1066–1079`.

The underlying algebra is genuine. The implementation sorts and deduplicates evidence atoms, maintains a minimal antichain of nogoods, and projects the four Belnap states correctly on the tested domain.

The bounded merge implementation breaks that guarantee in two ways.

### Failure A — partial mutation after rejected merge

I merged a 63-claim store with two additional distinct claims.

```text
merge rc=-15 atoms=65 claims=64
```

The merge returned `LLB_CONT_ERR_CAPACITY`, but the destination retained 65 atoms and an incomplete 64-claim projection.

The raw insertion helper consults `n_claims` before that count has been recomputed for the batch. The final recomputation fails after mutating the destination.

### Failure B — reversing the join changes success

I constructed two individually valid nogood stores whose canonical union needs only two entries. One store contained 64 incomparable supersets, and the other supplied their subsuming premise alongside an independent premise.

```text
join AB=-15 count=64 BA=0 count=2
```

One order fails. The reverse order succeeds.

This is a direct counterexample to the unconditional convergence guarantee at lines 843–848, even though the final canonical result fits comfortably.

**Required edit at lines 1066–1079:** construct the canonical union in temporary storage, minimize the complete nogood union before enforcing capacity, validate all atom and claim counts, and install the completed projection only on success. A rejected merge must leave the destination unchanged.

Add tests for both merge orders, both associative groupings and capacity rejection without mutation.

### Additional evidence-accounting concern

`llb_continuation.h:927–949,1099–1122` increments support counts per atom, while the selection documentation describes distinct witnesses. Multiple atoms from one witness can contribute multiple weights.

Define whether the intended unit is a witness or an evidence atom, and make the weighting, support count and selection documentation agree before integrating with W1-C.

## 1.5 BLOCKER B3 — `PUBLISH_IF_CURRENT` does not establish an atomic world-continuation commit

**Location:** `E/host/llb_oecp2.h:1145–1157,1943–2001`.

The base-world comparison, read-set checks and mutex serialization are real. The commit semantics remain incomplete.

- The world table has a fixed 64-key capacity at line 864. Its setter returns `void` and silently omits additional distinct keys when full.
- Evidence ingestion results are discarded at line 1990.
- The world CID, active manifest CID, epoch and commit count advance unconditionally at lines 1992–1995.
- The supplied child CID is assigned without resolving an existing sealed child continuation or switching the continuation pool's authority.

The race test illustrates the last limitation. `E/tests/test_oecp2_distributed.c:803–840` derives a child manifest CID from a string tag. It never offers and seals that child as a corresponding continuation.

Therefore the reported **10/10 single-winner rounds** establish serialized competition over world versions. They do not establish that a successful transaction publishes a complete, resumable world-continuation pair.

Round 0 explicitly requires that coupling at `L/omega/astra_reviews/round0_raw_astra.md:1598–1609`.

**Required edits**

1. Make the world setter report failure.
2. Resolve and validate the sealed child and its workspace association.
3. Stage the complete write set and evidence projection.
4. Commit the world, continuation authority, evidence and epoch together only after all operations succeed.
5. Extend the race test to use actual sealed children and verify the winner's resulting world and continuation state.

## 1.6 OECP-2 authenticity and numerical verification

Several important implementation claims hold.

| Mechanism | Audit result | Source |
|---|---|---|
| SHA-256 | Genuine implementation, five known-answer vectors | `llb_oecp2.h:66–221`, distributed test `153–205` |
| Canonical wire encoding | Explicit little-endian integer and floating-point encoding | `llb_oecp2.h:258–303,414–437,461–503,526–560,615–670` |
| Folded global KV | Correct five layers, scalar constants, 2 heads, dimension 512, active pairs `[0,64)` | `llb_oecp2.h:683–712` |
| Multiprocess IPC | Genuine worker and racer `fork()`/`execv()` | Distributed test `686–759,1167–1179,1538–1571` |
| Belnap isolation | Execution errors excluded from mathematical support and refutation | `llb_continuation.h:935–959` |
| DDB | Actual premise invalidation and parent traversal | `llb_continuation.h:899–907,1158–1182` |

Independent CPU execution of the SHA, continuation, meter, ABA, permutation and DDB test functions produced:

```text
CPU subset checks=23273 fails=0
```

The additional failures in §§1.3–1.4 were reproduced separately.

### Wire arithmetic

Recomputed from `R/w1-continuation-core/w1_continuation_oecp2_receipt.json:23–65`.

| Metric | Recomputed |
|---|---:|
| Dual global payload | 83,886,080 B |
| Folded global payload | 41,943,040 B |
| Global payload reduction | 50.0000% |
| Global wire reduction | 49.9713% |
| Full live payload reduction | 14.2857% |
| Full wire reduction | 14.2814% |
| Warm child delta KV | 13,762,560 B |
| Warm wire reduction | 94.5247% |
| Median of five recorded warm trials | 72.993 ms |

The arithmetic checks out.

However, `L/omega/AUTORESEARCH_LEDGER.md:31` specifies **50% global wire reduction**. The measured wire result falls short by **0.0287 percentage points**. Under the house doctrine this is a documentation and gate-definition issue deserving explicit treatment. Do not silently substitute payload reduction for wire reduction.

### Claims requiring narrower wording

- **Synthetic KV:** `test_oecp2_distributed.c:58–59,911–918,954,984` generates deterministic token and KV fixtures. Real IPC is established. Live Gemma state migration remains unverified.
- **Resume:** `llb_oecp2.h:1873–1887` creates a fresh root using position, next token and zero premises. It does not reconstruct the complete continuation's referenced runtime objects.
- **Shared memory:** sender copying occurs at `llb_oecp2.h:998–1005`, receiver private copying at `1078–1086`. The recorded 40,924 B is socket control traffic. Calling the entire migration zero-copy is inaccurate.
- **Timing:** distributed test lines 1126–1145 stop the migration timer before the full verification oracle. The receipt separately records 1,081.565 ms for that oracle.
- **Contract identity:** the contract stores RoPE theta and active pairs, but lacks an explicit frequency-vector identity required by Round 0 line 1673. The contract size comment at line 9 also says 88 B while the actual encoding is 92 B at line 613.

### Via Negativa recommendation

Keep the continuation representation and explicit pool APIs. Move the Gemma-specific contract construction out of the generic transport layer before Qwen integration. Make short `PUSH`/`POP`/`COMMIT` macros opt-in at `llb_continuation.h:688–698`, and avoid extending the translation-unit-local bound-pool mechanism at lines 148–155.

The immediate priority is correcting the lifecycle and transaction semantics. Reducing LOC alone would not resolve those defects.

---

# 2. W1-C — `FIX-BEFORE-GPU`

## 2.1 Preregistration and replay integrity

The preregistration digest verifies exactly.

```text
70896a447b209449a68f60fb09e79274ffe7ef92bd94c74af4e82762562e8ec4
```

Both committed checksum files contain the same digest.

I independently checked all three historical receipt SHA-256 identities against `O:6–10`, all 30 problem prompt hashes against the current dataset, and reran the two offline forensic functions in memory.

| Verification | Result |
|---|---:|
| Historical receipt hashes | 3/3 match |
| Current AIME prompt identities | 30/30 match |
| Arm1, Flat B1, 3A B1 and 3B B1 raw text | 30/30 match |
| Re-extraction drift across 71 Flat attempts and 81 Arm3A branches | 0/152 |
| Recomputed AIME forensic JSON subtree | Exact match |
| Recomputed TB forensic JSON subtree | Exact match |
| Read-only Python unit tests | 6/6 pass |

The replay is reproducible. Its interpretation contains material errors.

## 2.2 Physical POP de-anchoring — corrected result

The nine broken wrong consensuses are real. The four rescue IDs are real. The preservation denominator is wrong.

### Complete 30-item partition

I grouped every item using historical Flat Attempt 1, Flat Attempt 2, Arm3A B2, and the recorded Python result.

| Historical routing outcome | AIME IDs | Count |
|---|---|---:|
| Correct Flat consensus preserved | 02, 03, 04, 05, 10, 11 | 6 |
| Correct Flat consensus broken | **30** | 1 |
| Wrong Flat consensus preserved | 09, 23, 28 | 3 |
| Wrong Flat consensus broken, Python solved | 21, 22, 24, 27 | 4 |
| Wrong Flat consensus broken, Python unresolved | 06, 18, 19, 26, 29 | 5 |
| Flat already disagreed, pure adjudication solved | 15, 20, 25 | 3 |
| B1 unresolved, retained B2 solved | 01, 16 | 2 |
| B1 and retained B2 unresolved | 07, 08, 12, 13, 14, 17 | 6 |
| **Total** | | **30** |

Source `A:418–10151`, cross-checked against `O:1648–4588`.

The correct denominators are:

- Wrong Flat early exits disrupted **9/12 = 75.00%**.
- Correct Flat early exits preserved **6/7 = 85.71%**.
- Historical successful Python rescues disrupted **4/4**.
- Historical admissible-B1 counterfactual disagreements **13/22**.
- Historical W1B Python routing, including retained B2 answers, **15/30**.

### The omitted counterexample

**AIME-30**, gold 240.

| Branch | Prediction | Generated tokens |
|---|---:|---:|
| Flat Attempt 1 | 240 | 2,048 |
| Flat Attempt 2 | 240 | 2,048 |
| Counterfactual B2 | 189 | 2,048 |
| Pure B3A | 240 | 1,795 |
| Historical Python | No valid answer | 2,048 |

Source `A:9896–9926,9965–10030,10112–10150`. The offline JSON itself records the contradiction at `O:4505–4546`.

`C/run_offline_forensic_replay.py:516–535` computes only the broken wrong consensuses. Lines 590–592 and 661 hardcode the `6/6` narrative without computing the true-positive denominator.

**Correct those lines and regenerate `O:1559` and `OFFLINE_FORENSIC_SUMMARY.md:29–36`.**

### What happened to the other five?

| ID | Flat | Counterfactual B2 | B3A | Historical Python outcome |
|---|---:|---:|---:|---|
| 06 | 182 | 144 | 182 | Printed `Difference = 279`, outside accepted output format |
| 18 | 451 | 334 | 451 | No admissible integer |
| 19 | 444 | 114 | 444 | Indentation error |
| 26 | 147 | 165 | 165 | Indentation error |
| 29 | 55 | 117 | 117 | Indentation error |

Source `O:1442–1480,1520–1532,1546–1558`; execution records `A:2189–2202,6147–6160,6487–6500,8837–8850,9793–9806`. I independently parsed the recorded code with `ast.parse`.

AIME-06 is especially informative. The correct numerical value appears in stdout, but the historical parser correctly classified it under its existing output contract. Do not retrospectively broaden extraction to recover that item.

### Causal interpretation

The historical comparison changes both retained context and the challenger prompt. Compare `C/minsky_cognition.py:366–389` with the Flat follow-up at `C/run_w1_aime_live.py:301–309`.

The evidence supports a **combined isolated-challenger effect**. It does not identify physical POP alone as its cause.

The historical IDs are also already known when proposing W1B. Its live run is a prospective execution of a retrospectively motivated policy on the same 30 items. Report that distinction explicitly.

## 2.3 The offline W1A result fails its primary gate

My recomputation reproduces `O:1394–1429,1561–1601`.

| Metric | Flat | Selective W1A |
|---|---:|---:|
| Correct | 14/30 | 14/30 |
| Oracle coverage | 14/30 | 14/30 |
| Generated tokens | 137,565 | 160,578 |
| Mean logical peak | 4,954.7 | 3,401.5 |
| Mean live KV peak | 248.39 MiB | 233.22 MiB |
| Reserved KV | 520 MiB | 520 MiB |
| Wall | 1,125.38 s | 1,296.75 s |

Paired results using the frozen 10,000 resamples and seed `20261221`:

- Accuracy delta **0/30**, McNemar `p=1`.
- Logical peak reduction **31.35%**, CI90 **[23.98%, 39.14%]**.
- Wall change **+15.23%**, CI90 **[+8.81%, +22.42%]**.
- Generated-token increase **16.73%**.
- Reserved allocation reduction **0%**.

The lower confidence bound misses the 25% efficiency threshold by 1.02 percentage points. The wall point estimate exceeds the 15% kill threshold.

The reported +2 rescues against historical Arm3A are valid descriptive results. Flat remains the preregistered primary comparator.

**W1A offline verdict remains `FAIL_KILL_GATE`.**

## 2.4 BLOCKER C1 — W1B's shortened branches invalidate the historical rescue extrapolation

The proposed routing is arithmetically budget compliant under its default parameters. Its historical evidence is much weaker than the summary suggests.

### Actual lengths of correct historical attempts

I filtered each historical branch by `extracted == gold` and inspected its recorded stage counts.

| Branch | Correct attempts | Above 1,536 tokens | Observed length |
|---|---:|---:|---:|
| Flat Attempt 1 | 7 | 7 | 1,794–2,048 |
| Flat Attempt 2 | 12 | 12 | 1,794–2,048 |
| Flat Attempt 3 | 7 | 7 | 1,794–2,048 |
| Counterfactual B2 | 8 | 8 | 1,795–2,048 |
| Pure B3A | 6 | 6 | 1,794–2,048 |
| Python rescue branches | 4 | 4 | 2,048 |

Every correct historical B2 and B3A received 1,792 stage-one tokens. W1B reduces that allowance to 1,280.

Every Python rescue used the full historical **1,536 reasoning + 512 answer** allocation. W1B reduces reasoning to 512 while retaining a 512-token forced answer allowance.

This removes **66.67% of historical Python reasoning capacity**.

Historical Python rescue stage counts are directly recorded at `A:7169–7171,7511–7513,8127–8129,9163–9165`.

The token evidence establishes changed generation conditions. It cannot establish that all those answers actually require their full historical allowance.

### Historical cost of retaining both successful branches

| ID | B1 | B2 | B3A | Python | Combined | Over cap |
|---|---:|---:|---:|---:|---:|---:|
| 21 | 1,795 | 2,048 | 2,048 | 2,048 | 7,939 | +1,795 |
| 22 | 2,048 | 2,048 | 2,048 | 2,048 | 8,192 | +2,048 |
| 24 | 2,048 | 2,048 | 2,048 | 2,048 | 8,192 | +2,048 |
| 27 | 1,795 | 2,048 | 2,048 | 2,048 | 7,939 | +1,795 |

All **13/13** historical counterfactual-disagreement paths exceed 6,144 when their original pure and Python branches are retained together. The observed range is 7,685–8,192.

`C/run_offline_forensic_replay.py:428–435` explicitly constructs this unbudgeted combination. `O:1426–1428` correctly labels it diagnostic. The Markdown summary overstates what it establishes.

**18/30 is an unbudgeted historical combination, with no demonstrated 18/30 budget-matched result.**

### Actual W1B routing and allocated ceilings

I exercised the live W1B controller in memory using historical extracted branch decisions, charging the full requested allowance per branch and substituting a nonexecuting certificate result.

| Path | Historical IDs routed | Maximum generated | Unused capacity |
|---|---:|---:|---:|
| B1 valid, B2 agrees | 9 | 3,584 | 2,560 |
| B1 valid, B2 differs or unresolved | 13 | 6,144 | 0 |
| B1 unresolved, retained B2 valid | 2 | 5,120 | 1,024 |
| B1 unresolved, retained B2 unresolved | 6 | 6,144 | 0 |

Source `C/run_w1_aime_live.py:525–533,563–590,592–687`.

The resulting maximum for those fixed historical routes is **159,232 generated tokens**. The actual live routes can change because B2 receives a different budget.

The historical Python-trigger set is:

```text
01 06 15 16 18 19 20 21 22 24 25 26 27 29 30
```

Six currently correct Flat items enter Python verification under those historical routing decisions: **01, 15, 16, 20, 25, 30**.

The risk is therefore bidirectional. There are four observed rescue opportunities and six existing solves exposed to a potentially incorrect executable answer, before accounting for changed B2 routing.

**Recommendation:** retain the frozen budgets if the objective is to test this exact policy. Remove the guaranteed-rescue narrative. Record branch-level truncation, Python acceptance, candidate displacement and lost/gained oracle coverage. Any revised allocation policy requires a dated amendment before execution.

## 2.5 Winner selection — correct ordering, overstated verification

`C/minsky_cognition.py:207–223,276–288,290–340,800–844`.

I exercised 64 candidate combinations over `{None, 0, 1, 2}`, each with absent, failed and successful distinct certificates. All 192 selector checks followed the implemented ordering.

| Inputs | Python | Winner |
|---|---|---:|
| `840,840,None` | Skipped | 840 |
| `840,761,840` | Execution error | 840 |
| `840,761,840` | 610 | **610** |
| `145,149,149` | Execution error | 149 |
| `145,149,149` | Incorrect valid 999 | **999** |
| `44,197,106` | Execution error | 106 |
| `58,None,19` | Execution error | 19 |
| `145,149,None` | Execution error | 145 |
| `None,None,None` | Execution error | None |

The `EXEC_ERROR` semantics are correct. Its amplitude is zero and the event never enters a claim's refutation set.

The executable result has absolute priority among supported candidates. Successful execution establishes that a program produced an integer. It does not establish mathematical correctness.

Additional discrepancies:

- `minsky_cognition.py:507,759–771` accepts a matching substring. For example, the current regex extracts `610` from `ANSWER=610.5`.
- It also accepts an untagged final integer. Historical AIME-22 actually printed bare `907` at `A:7529`.
- Lines 657–670 establish syntactic parsing. There is no repeated execution check for the determinism required by `P:24`.
- `run_w1_aime_live.py:683–684` gives Python all prior candidate integers, making the verification branch candidate-conditioned.
- Line 692 charges B3A's configured budget instead of actual generated tokens in the evidence diagnostic.
- Line 703 records the Python branch's prose extraction in `explicit_candidates`, potentially omitting the executed answer itself.

**Required edits:** define the accepted complete output grammar, validate the entire final result, preserve separate executed-answer provenance, use actual token charges and record every certificate override alongside the pure winner. If certificate admissibility or its priority changes, amend the preregistration.

### Gold leakage and ID tuning

I found no problem-ID-specific decision rule or live gold-dependent prompt construction. The continuation decision uses only B1's admissibility.

Mock mode intentionally inserts gold into prompts at `run_w1_aime_live.py:787–789`. Consequently, mock and live receipts must be strictly separated during resume and gate evaluation.

## 2.6 BLOCKER C2 — The live gate can issue a false PASS

**Locations:** `C/minsky_cognition.py:1077–1146`, `C/run_w1_aime_live.py:738–765,781–870`.

The live gate omits mandatory conditions from `P:53–56`.

I passed two synthetic paired items with two improvements into the actual `evaluate_aime_gate()` function. It returned:

```text
PASS_ACCURACY_RESCUE
```

That is a two-item run.

The same function is invoked after every item while building the live receipt.

| Required condition | Implemented? |
|---|---|
| Exactly 30 unique official items | No |
| Shared B1 exact canary against Arm1 | No |
| Oracle coverage comparison | No |
| Baseline budget validity | No |
| Treatment budget validity | Yes |
| Every POP restoration validated | Partial |
| No mixed mock/live resume | No |
| Compatible historical binary and configuration | No |
| Paired CI90 sign conventions | Yes |

The `--skip-flat` help text promises a canary that the implementation never performs.

The historical binary SHA-256 is `039dd9eb735d610e…` at `A:13` and `D:12`. The current default resolved scratch binary independently hashes to `db1e2a5a6262e9bc…`.

This makes unchecked reuse of historical timing particularly problematic.

**Required edits**

- `run_w1_aime_live.py:753–765` — validate input identity, configuration, model identity, binary digest, preregistration digest, mock flag and enabled arms before accepting cached rows.
- Lines 791–809 — compare complete shared B1 text and extracted predictions between every enabled arm, including the reference.
- Lines 821–849 — mark incomplete evaluations `IN_PROGRESS`. Require the complete official paired cohort before issuing a verdict.
- `minsky_cognition.py:1077–1128` — accept and enforce oracle coverage, canary results, restore results, and baseline validity. Compare unrounded statistics against thresholds.
- Line 397 and W1B line 555 — persist the continuation decision before branch two. Currently it is computed before branch two and written after the entire item.

The paired cost sign calculation at `minsky_cognition.py:1026–1074` is correct, including reversal of the confidence interval endpoints for reduction.

## 2.7 BLOCKER C3 — Restore and physical accounting are incomplete

### POP validation

| Runner | Checked restores | Unchecked restores |
|---|---|---|
| W1A | Lines 442–443, 461–462 | 481–485 |
| W1B | None | 579–582, 629–632, 636–639, 653–656, 677–680 |
| TB4 | None | 494–496 |

The session returns the restored next token at `E/tests/gemma4_minsky_session.c:614–618`. The runner does not compare it against the parent checkpoint.

Create one checked restore helper and use it at every site. Verify the expected position, slot/depth and saved next token. Preserve the results in the receipt.

### Snapshot traffic

The static KV formula at `C/minsky_cognition.py:954–989` is correct.

- SWA reservation `2,048 × 204,800 = 419,430,400 B`.
- Folded global reservation `12,288 × 10,240 = 125,829,120 B`.
- Total **545,259,520 B = 520 MiB**.
- Live KV at position 48 **10,321,920 B**.

The snapshot accounting does not follow the native lazy-save mechanism.

`E/tests/gemma4_minsky_session.c:526,554–558` samples saved bytes at PUSH. `E/host/llb_gemma4.h:1511–1540` subsequently accumulates physical copies as SWA eviction occurs.

Consequently, a PUSH reporting zero saved bytes can later restore substantial data. TB4 ignores the PUSH byte field altogether.

For AIME-21 and AIME-30, I independently summed **29,491,200 restored bytes each** across the historical Arm3A branches. Those copies necessarily had corresponding saved data.

Additional receipt problems:

- `run_offline_forensic_replay.py:403–409` sets current logical position equal to peak even on fully popped branches.
- Line 562 hardcodes `723558400` bytes. That value matches the current historical sum, but must be derived.
- The native generator adds forced suffix tokens to prefill at `gemma4_minsky_session.c:423–430`. Summing historical positions against explicit prefill and generation reveals **420 additional Flat prefill tokens** and **480 additional Arm3A prefill tokens**.

**Required correction:** expose final frame save traffic at POP and COMMIT, accumulate it once, and reconcile native prefill/generation totals with controller totals. Record separately the selected logical position, resident position, peak, reserve, save/restore traffic and sampled VRAM.

### COMMIT protocol deviation

`P:45–47` specifies COMMIT after unresolved B1. Actual W1B lines 592–634 keep the checkpoint alive through Attempt 2 and only commit if B2 also fails.

This is sensible for subsequent isolated Python verification, but it changes the physical checkpoint lifetime. Amend the preregistration to describe the actual mechanism.

### GPU locks

`C/minsky_cognition.py:1172–1203` correctly nests the two house locks in session acquisition order.

`flock -w 30` bounds acquisition waiting. It does not terminate a twenty-minute session after thirty seconds.

The runner still exposes `--no-gpu-locks` and holds both locks throughout the session, including Python and TB grading. Require locks for official runs, and finish the session cleanly before another lane is admitted.

---

# 3. TB4 — Experiment 3 is not yet controlled

## 3.1 BLOCKER C4 — Missing workspace evidence is converted to CHANGED

This is the largest offline TB finding.

`C/run_offline_forensic_replay.py:103–115` synthesizes:

```python
disk_summary = "reconstructed; changed_paths=present"
```

when no workspace diff was recorded and certain rejection conditions are absent.

`C/minsky_cognition.py:857–868` subsequently treats any remaining `changed_paths=` field as `CHANGED`.

The historical runner computed a final diff at `L/experiments/gemma4_v2_upgrades/counterfactual_search/run_tb20_counterfactual.py:569–580`, but its saved trajectory at lines 881–891 omits that final branch summary.

I inspected all 20 historical trajectories. **33 of 39 executed branch traces contain no `disk_summary` entry.** All thirteen B1 `max_turns` cases credited with avoided escalation lack this observation.

I reran the forensic calculation in memory with missing summaries preserved as `UNKNOWN`, applying the existing frozen escalation predicate unchanged.

| Metric | Published reconstruction | Missing evidence preserved |
|---|---:|---:|
| TB20 B2 launches | 6 | **19** |
| TB20 generated tokens | 126,700 | **186,650** |
| Estimated TB20 wall | 1,303.65 s | **1,924.33 s** |
| Estimated TB20 wall saving | 32.25% | **0%** |
| D1-only passes | 7/20 | **6/20** |
| D1+D2 passes | 7/20 | 7/20 |
| TB4 B2 launches | 1 | **4** |
| Estimated TB4 wall | 182.59 s | **291.04 s** |
| Estimated TB4 saving | 37.26% | **0%** |

Source inputs `D:49–928`, `O:12–99`, and the trajectories resolved by replay lines 60–72.

The strict reconstruction does not establish that live savings will be zero. It establishes that the reported savings depend on imputing information absent from the recorded traces.

The selection-only recovery of `git-leak-recovery` remains supported under this sensitivity calculation.

**Required edit:** remove the unconditional `changed_paths=present` reconstruction. Report observed evidence and an explicitly labeled hypothetical known-workspace scenario separately. Record final workspace evidence in every future live trajectory.

Also hash every trajectory input. The replay currently falls back to a legacy absolute path for `sanitize-git-repo` at `D:706`, while `run_offline_forensic_replay.py:685–689` records only three aggregate receipt digests.

## 3.2 BLOCKER C5 — Live TB4 changes the controller

Round 0 requires identical B1 generation, prompts, limits and sandbox setup, along with identical launched B2 controllers. See `L/omega/astra_reviews/round0_raw_astra.md:1943–1955`.

The current smoke runner changes multiple variables simultaneously.

| Component | Historical | W1-C |
|---|---|---|
| System prompt | `run_20task_rollback_ab.py:57–64` | `run_w1_tb4_smoke.py:54–60` |
| Initial user template | Historical lines 85–93 | Line 479 |
| B2 strategy directive | `run_tb20_counterfactual.py:136–146` | Lines 69–75 |
| Command failure semantics | Historical lines 514–525 | Lines 357–368 |
| Recon checkpoint advancement | Historical lines 552–562 | Absent |
| Self-check controller | Historical lines 264–343 | Lines 298–338 |
| Self-check token ceiling | Historically 1,280 | 1,024 at line 308 |

The native session can additionally expand an undersized requested generation ceiling when the supplied thinking and answer allocations sum to more than the request. See `E/tests/gemma4_minsky_session.c:380–389`.

A TB4 improvement under this implementation cannot confidently be attributed to evidence-gated escalation.

**Required edit:** reuse the historical loop, prompt constants, initial prompt formatter and failure classifier. Restrict treatment changes to the intended escalation, selection and accounting behavior. Record D0, D1 and D2 decisions separately.

## 3.3 BLOCKER C6 — Workspace identity is asserted through string matching

`C/run_w1_tb4_smoke.py:494–517,533–537`.

The new selector correctly returns the selected branch's `cur_pos`. This fixes the narrow historical `T:896` reporting defect.

The stronger identity gate is still missing.

After a B1 POP and B2 execution, the resident model continuation is B2. If B1 wins selection, the runner constructs a string describing B1 and checks whether the branch name appears in the selected container's name.

That check cannot establish that B1's model continuation was retained or restored.

**Required edit:** store a real continuation identity alongside each workspace, retain or reconstruct the winning state, and verify its identity independently of the container name. Record resident and selected positions separately until that is implemented.

A static B1 label attached to the correct container is insufficient for the declared identity gate.

## 3.4 BLOCKER C7 — TB selector contradicts the frozen support tiers

`P:24–29` assigns ordinary non-degraded changed workspaces Tier 1 and clean completion Tier 2.

`C/minsky_cognition.py:895–906` instead awards:

| Workspace evidence | Frozen tier | Implemented tier |
|---|---:|---:|
| Passed self-check, changed | 4 | 4 |
| Clean `<done/>`, changed | 2 | 2 |
| Ordinary non-degraded changed workspace | 1 | **3** |
| Degraded changed workspace | Unspecified | 1 |

An unfinished ordinary changed workspace can therefore defeat a clean completed workspace.

**Required edit:** implement the frozen tier hierarchy and explicitly define the treatment of degraded workspaces. Add a complete pairwise truth-table regression. The existing tests at `C/test_minsky_cognition.py:127–168` cover a tied unfinished pair and a successful self-check, leaving this inversion undetected.

## 3.5 Podman isolation, grading and cleanup

The intended split is present:

- Separate B1 and B2 `PodmanTaskSandbox` objects at smoke runner lines 463–467 and 498–503.
- Fresh detached containers with unique names at `L/experiments/gemma4_rollback_20task/container_sandbox.py:77–97`.
- Official verification called once after selection at smoke runner line 517.
- Official tests copied during verification at sandbox lines 207–231.
- `should_escalate_tb()` is genuinely invoked at smoke runner line 488.

I also verified that all four current instruction files match their manifest digests.

The remaining integration gate deficiencies are:

1. **Cleanup uncertainty becomes success.** `run_w1_tb4_smoke.py:409–416` returns zero when container enumeration fails. Sandbox lines 273–279 discard removal status.
2. **Incomplete cohort can pass.** Smoke runner lines 568–594 do not require precisely the four frozen tasks and both original passes.
3. **Hygiene is incompletely evaluated.** The Boolean gate does not independently evaluate runtime-error counts, verifier failures or recorded test-exposure checks.
4. **Image identity is absent from the resulting receipt.** The manifest contains image IDs, but the runner uses image tags without recording resolved identities.
5. **Mock success is promoted to the same verdict label.** Line 574 exempts mock runs from the wall threshold.
6. **Runtime errors bypass the stated escalation path.** The branch loop does not convert execution exceptions into the registered `runtime_error` state.

Require successful cleanup confirmation, fixed cohort identity, resolved image identities, complete grading status, and explicit hygiene fields before issuing a live smoke PASS.

The frozen TB4 wall ceiling is:

\[
291.04 \times 0.80 = \mathbf{232.832\ seconds}.
\]

The current evidence does not establish that this gate will clear.

---

# 4. Pre-GPU action plan

## Mandatory before allocating Slot #1

| Priority | Edit | Acceptance condition |
|---|---|---|
| P0 | `run_offline_forensic_replay.py:103–115,516–535,590–592,661` | Correct `6/7`, preserve missing workspace evidence, distinguish diagnostic and budgeted results |
| P0 | `minsky_cognition.py:1077–1146` | Reject incomplete cohorts, enforce canary, oracle coverage, restoration and paired budget validity |
| P0 | `run_w1_aime_live.py:753–765,791–849` | Validate reused receipts and prevent mixed configuration or mock/live results |
| P0 | All AIME/TB POP sites | Check parent position and next token, reconcile snapshot counters |
| P0 | `run_w1_tb4_smoke.py:54–81,220–406` | Restore historical controller parity |
| P0 | `run_w1_tb4_smoke.py:494–537,568–594` | Genuine continuation identity, strict four-task gate, confirmed cleanup |
| P0 | `minsky_cognition.py:895–906` | Correct frozen workspace tier ordering |
| P1 | `minsky_cognition.py:507,757–797` | Exact executable-output contract and deterministic evidence accounting |
| P1 | `run_w1_aime_live.py:688–707` | Actual branch token costs, executed-answer provenance and override ledger |

### Preregistration amendment — required

The existing hash is valid. The implementation and stated physical protocol diverge.

Create a dated pre-run amendment covering:

- Actual checkpoint lifetime on unresolved B1 and retained B2.
- Executable-output admissibility, determinism and displacement accounting.
- Historical control reuse requirements and binary compatibility.
- Missing workspace evidence and corrected offline interpretation.
- Exact selected-continuation identity requirements.
- Controller parity and smoke gate enforcement.

Recompute both checksum sidecars or designate one canonical sidecar. The runner currently verifies `2026-12-26-w1-cognition.sha256` at `C/minsky_cognition.py:50–51,81–94`.

Preserve the existing accuracy and cost thresholds. No historical result justifies relaxing them.

### GPU scheduling reality

The default runner executes Flat, W1A and W1B sequentially. Historical Flat plus reconstructed W1A alone totals **2,422.13 seconds = 40.37 minutes**, before W1B. Source `O:1395–1420`.

A twenty-minute reservation cannot reasonably cover the default full run at those historical rates.

Once the blockers are resolved, use a separately identified integration canary before committing the full paired evaluation. Keep any partial cohort provisional. A final accuracy verdict requires the complete frozen cohort.

---

## SUMMARY

| Target | Strict verdict | Evidence | Exact action |
|---|---|---|---|
| W1-B taint rollback | **Verified individually** | 1,224 CPU checks, zero failures | Keep fix. Extend tainted error-path coverage. |
| W1-B continuation lifecycle | **NEEDS-FIX** | Successful DDB resume left zero live slots and stale active handle | Pin destination before reclaiming old authority at `llb_continuation.h:470–487`. |
| W1-B CvRDT | **NEEDS-FIX** | Merge returned `-15` with 65 atoms and 64 claims. Reverse-order merge produced different status. | Transactional canonical union at `llb_continuation.h:1066–1079`. |
| W1-B OECP-2 | **NEEDS-FIX** | Genuine IPC and 94.5247% warm wire reduction. Incomplete world-continuation transaction. Two source digest mismatches. | Stage atomic publication at `llb_oecp2.h:1943–2001`, require sealed children, regenerate receipts. |
| **W1-B overall** | **`NEEDS-FIX`** | **Do not bank `89877cbf`.** | Correct lifecycle, merge, publication and provenance. |
| W1-C offline AIME | **Correction required** | 4/4 rescues genuine, correct consensus preservation **6/7**, W1A **14/30**, wall **+15.23%** | Correct denominators and remove budget-matched extrapolation. |
| W1-C live AIME | **FIX-BEFORE-GPU** | All correct historical B2/B3A attempts exceed 1,536 tokens. Two-item evaluation can return PASS. | Enforce complete gates, restore checks, physical accounting and certificate provenance. |
| W1-C TB4 | **FIX-BEFORE-GPU** | Missing workspace evidence changes estimated savings from 37.26% to 0% under strict replay. Controller and identity gates diverge. | Restore controller parity, use genuine continuation identities, enforce cleanup and fixed cohort. |
| **W1-C overall** | **`FIX-BEFORE-GPU`** | **Do not allocate Slot #1 for the current runner.** | Complete P0 corrections, date and re-hash the preregistration, then run the integration canary. |