# ASTRA Round 0 — Minsky-Omega architectural audit

**Recommendation: retain Flat as the production control, collapse the runtime around a versioned continuation, and spend Wave 1 on parallel suffix decoding, selective continuation, and evidence-gated branch execution.**

The December evidence supports three conclusions.

1. **Rollback is already cheap.** Reducing its latency further will have negligible impact on the failed experiments.
2. **The runtime discards useful computation and then pays to regenerate it.** This explains much of the observed accuracy and wall-time regression.
3. **The strongest unused silicon capability is already partially implemented.** The MTP target verifier contains most of the small-batch matrix machinery required for simultaneous agency execution. Its attention addressing and state management prevent that use today.

There is no evidence yet for a simultaneous 5–10× decode speedup and accuracy improvement. There is substantial evidence for higher branch residency, and a credible path toward approximately 2–3× aggregate decode throughput.

I inspected all eight requested primary files, the associated runners, saved per-item results, CUDA integration points, and the actual GGUF tensor directory. I also verified the proposed short-suffix address mapping exhaustively on the CPU. I did not launch a new GPU experiment.

Automatic approval review rejected creation of the review directory with `approval request failed`, without a more specific reason. I have therefore provided the complete review inline. Neither worktree was modified.

---

## 0. Evidence and scope

The following abbreviations identify exact paths throughout this review.

| Reference | Path |
|---|---|
| `E` | `/home/omen/worktrees/eureka-minsky-omega` |
| `L` | `/home/omen/worktrees/minsky-omega-lab` |
| `C` | `L/experiments/gemma4_v2_upgrades/counterfactual_search` |
| `U` | `L/experiments/gemma4_v2_upgrades/receipts` |
| `G` | `E/host/llb_gemma4.h` |
| `K` | `E/host/llb_gemma4.cuh` |
| `P` | `E/host/llb_gemma4_paged.h` |
| `M` | `E/host/llb_gemma4_mtp.h` |
| `MC` | `E/host/llb_gemma4_mtp.cuh` |
| `R` | `E/host/llb_minsky_reg.h` |
| `J` | `E/host/llb_minsky_jump.h` |
| `S` | `E/host/llb_minsky_sys1.h` |
| `SES` | `E/tests/gemma4_minsky_session.c` |
| `A` | `C/run_aime2025_counterfactual.py` |
| `T` | `C/run_tb20_counterfactual.py` |

**Inspected Git revisions**

- Eureka — `cafba109ff045e963f2bfca802760bb9b5cffa78`
- Lab — `9298add98a488f44dc10c60d4e19f78811ecb007`

**Primary receipts, independently hashed**

| Receipt | SHA-256 prefix |
|---|---|
| `C/results/aime2025_gemma4_counterfactual_receipt.json` | `b3238f9b54ac78ca` |
| `C/results/gemma4_armD_counterfactual_receipt.json` | `f83406c88007062e` |
| `C/results/tb20_gemma4_counterfactual_receipt.json` | `d03d6849910c58b1` |
| `U/gemma4_mtp_receipt.json` | `3374152289f6c62a` |
| `U/paged_swa_128k_receipt.json` | `307b7e39b07ac3b6` |
| `C/PREREG_COUNTERFACTUAL.md` | `d7568c2c5dc7be05` |

The historical session binary at `/var/tmp/eureka-gemma4-minsky/gemma4_minsky_session` still hashes to `039dd9eb735d610e5513d810f6c82559410fcfa16f8d249cb2ca50869845d867`, matching the recorded experiment configuration.

Historical measurements, my recomputations from those measurements, hardware estimates, and proposed gates are distinguished below.

---

# 1. Via negativa — what to delete

## 1.1 Critical finding — four competing owners of continuation state

The runtime currently has several independent representations of what it means to resume execution.

| Existing structure | State owned | Source |
|---|---|---|
| `G4MinskyFrame` | Saved position, ring eviction interval, snapshot buffers, generation | `G:194–207` |
| `G4FrameRoot` | Position, parent slot, generation, SWA and global page tables, CoW accounting | `P:89–110` |
| `G4Runtime` | Host cursor, device cursor, active-bank metadata, stack and paging hook | `G:254–362` |
| `G4MtpRuntime` | Drafter anchor, verification IDs, graphs and target-layer views | `M:28–168` |
| `LlbMinskyFrameMeta` | Saved target/MTP position, registers, callee-save mask | `R:58–65` |
| `Q4MinskySlot` | Saved target/MTP position again, recurrent buffers and history | `R:755–763` |
| `Q4MinskySession` | Token sequence, token count, next token and saved next-token arrays | `S:40–58` |
| `LlbMjExec` | Program counter, generation state, forced-token progress | `J:71–119` |
| Gemma session state | Next token, saved next tokens, slot IDs and generation counters | `SES:30–46` |

Each representation is individually understandable. Their composition has no single authoritative commit boundary.

A future branch operation can restore the correct KV while retaining the wrong next token, speculative anchor, register state, program counter, tokenizer state or workspace.

The most dangerous case is already visible in `M:1557–1575`. On speculative rejection, `g4_mtp_step()` rewinds the target device state with frame ID zero, then independently replaces the anchor hidden state. That operation has no knowledge of an outer paged continuation or the Gemma session's saved-token stack.

### Delete the three independent frame-control mechanisms

Collapse the following into one continuation interface.

1. The public flat `G4MinskyFrame` stack.
2. The public paged `G4FrameRoot` stack and active-slot protocol.
3. The VM/session's independent saved-cursor and saved-next-token stacks.

Retain their useful physical storage implementations behind that interface.

I would introduce `E/host/llb_continuation.h` with this local runtime representation.

```c
#include <stdint.h>

typedef struct {
    uint32_t slot;
    uint32_t generation;
} LlbRef;

typedef struct {
    LlbRef parent;
    LlbRef kv;
    LlbRef recurrent;
    LlbRef tokens;
    LlbRef program;
    LlbRef vm;
    LlbRef controller;
    LlbRef anchor;
    LlbRef policy;
    LlbRef workspace;
    LlbRef evidence;
    LlbRef numeric_contract;

    uint64_t logical_pos;
    uint64_t commit_epoch;
    uint64_t rng_counter;

    int32_t  next_token;
    uint32_t flags;
} LlbContinuation;

_Static_assert(sizeof(LlbContinuation) == 128,
               "continuation layout changed");
```

These references are local, generation-checked handles. They are unsuitable as distributed identities.

The payloads differ by backbone.

- Gemma's KV handle resolves either to protected flat-ring storage or persistent page tables.
- Qwen's recurrent handle resolves to GDN state, convolution histories, PLE history and partial index blocks.
- The VM handle includes the register bank, masks, taint state and logical spill references.
- The controller handle includes the jump-program execution state, generation budgets, stop automaton and pending tokenizer state.
- The anchor handle includes the MTP hidden state and its numerical convention.

The physical GPU replicas of a cursor remain necessary. They cease to be independent authorities.

### State invariant

For every published continuation \(F\), with \(p=F.\text{logical\_pos}\),

\[
KV(F)=\operatorname{Forward}(x_0,\ldots,x_{p-1};\theta,\pi_F).
\]

The saved next token is the prediction following that prefix. It has not yet been consumed into KV.

The workspace, register bank, evidence and controller must correspond to exactly the same committed boundary.

For a speculative round starting at \(p\), with \(a\) accepted drafts, the target commits \(a+1\) consumed inputs. The bonus prediction remains outside KV. The saved hidden state comes from verification row \(a\).

That is the convention implemented by `M:1548–1575`. It should become a runtime invariant.

Use five operations.

```c
int llb_fork(LlbRef parent, LlbRef *child);
int llb_reserve(LlbRef child, uint32_t n, LlbWrite *w);
int llb_publish(LlbWrite *w, uint32_t accepted, LlbRef *out);
int llb_abort(LlbWrite *w);
int llb_resume(LlbRef sealed);
```

`PUSH`, `POP` and `COMMIT` become compatibility wrappers.

**The work meter must remain outside the continuation.** Restoring an old branch can restore logical budgets where the program requires it. It must never refund already consumed GPU tokens, tool executions or wall-clock costs.

---

## 1.2 Critical finding — paging exists, but the December session does not use it

Paging is physically implemented.

- `P:701–813` initializes the pool, allocates the page-table arena and installs `G4PagedHook`.
- `G:2555–2714` selects real paged QKV and attention kernels.
- `G:2956–2961,2997–3000,3030–3033` invokes the allocator callbacks around the forward operation.
- `P:905–1023` implements fork, switch, destroy, push, pop and commit.

The December Gemma session initializes the standard runtime at `SES:825`, calls flat `g4_minsky_push/pop/commit` at `SES:546,595,640`, and generates through `g4_forward_chunk()` at `SES:457`.

The paging initializer's actual C callers are in `E/tests/gemma4_paged_bench.c`.

The MTP initializer and step's callers are in `E/tests/gemma4_mtp_bench.c` and `E/tests/gemma4_mtp_race.c`.

The AIME/TB runners launch the regular session with folded KV. Their saved configurations do not establish a paged or MTP execution path.

**The December experiment measures the flat-ring rollback policy. It cannot establish the performance or accuracy of a combined paged, speculative, multi-agency runtime.**

### Paging simplifications

| Delete or change | Reason |
|---|---|
| `G4BranchExtent`, `n_extents`, `extents[]` | `P:41–47,104–106,566–573`. The execution path consults the page tables. The extent records have no corresponding addressing consumer. |
| `branch_start_pos` as independent authority | `P:897,920`. Derive it from the immutable parent. |
| Raw externally visible frame-slot IDs | `P:960–1023`. A reused slot must never resolve an old handle to an unrelated branch. |
| Independent `stack_depth` and parent lifetime | `P:967–1023`. Destruction rejects the active slot but does not establish ownership of every saved stack parent. |
| Mutating the public page table during reservation | `P:537–695`. Reserve changes privately and publish the table after successful completion. |
| Separate public flat and paged reset protocols | `G:1301–1324`, `P:882–903`. Route both through continuation reset. |

`G4BranchExtent` contains five 32-bit fields. Sixty-four entries cost **1,280 bytes per root**, or 2.5 MiB at the declared 2,048-frame maximum.

This is small compared with KV. Its removal is worthwhile because `P:484–494` permits a fallback allocation made of noncontiguous subpages. An extent representation invites a false contiguity assumption.

Keep the page allocator, page IDs, reference counts and deferred GPU-event retirement. Those enforce real physical constraints.

### Fork is payload-zero-copy, with linear metadata work

`P:925–951` copies the SWA page IDs, increments reference counts, traverses all live global pages, clears the remaining destination entries and copies the device page tables.

At context 12,288, the page-table capacity is

\[
128(4)+\frac{12288}{16}(4)=3,584\text{ bytes}.
\]

At 131,072 tokens, it is 33,280 bytes.

The implementation has zero KV payload copying at fork. Its metadata complexity depends on context and configured capacity.

The simple remedy is a persistent global page-table tree with immutable shared segments and a private writable tail. Defer that implementation until host profiling shows metadata becoming material.

---

## 1.3 High severity — the register and jump machines are separate from live Gemma generation

`R:68–93` provides a real C11 register VM with 32 signed 64-bit registers, taint tracking, stack metadata and an append-only spill store.

`R:194–208` implements conventional pre-decrement zero testing. `J:362–513` collects deterministic forced spans, and `J:515–563` handles free-generation budgets.

The Qwen integration is real. See `E/host/llb_qwen4.h:4698–4700,4868–4908,5122`.

Gemma's experiment session instead implements the two-stage generation controller directly in `SES:312–477`, using host counters, suffixes and stop conditions.

The reported Gemma `DECJZ` experiments validate the behavior of a hard generation-budget controller. They do not independently demonstrate the general register machine running Gemma's autoregressive loop.

### A concrete transactional defect

`llb_mj_collect_forced()` promises transactional rollback on failure.

It saves the following at `J:374–378`.

- `vm->R`
- `vm->ops_executed`
- `*ex`

On error, `J:500–504` restores those fields.

However, `llb_minsky_set`, `llb_minsky_inc` and `llb_minsky_decjz` mutate `R_taint_mask` in a tainted frame, as shown in `R:159–207`.

The transaction can therefore fail after changing the taint mask and restore the old register values while leaving altered provenance.

The minimum correction is straightforward.

```c
uint32_t saved_taint = vm->R_taint_mask;

/* Existing forced-span transaction. */

if (status != LLB_MJ_OK) {
    memcpy(vm->R, saved_R, sizeof saved_R);
    vm->R_taint_mask = saved_taint;
    vm->ops_executed = saved_vm_ops;
    *ex = saved_ex;
    return status;
}
```

Add a differential test that performs a tainted register write followed by a forced-span overflow. All externally visible VM state must equal the initial state after the error.

### Further deletions

- Move the large embedded benchmark and test implementations in `R:1381–2992` and `J:1128–3262` into test translation units.
- Preserve the VM instruction definitions and pure execution routines.
- Replace Gemma's bespoke saved-next-token stack with the universal continuation.
- Compile the jump controller into a small deterministic device-visible stop/budget state when it is safe to do so.

`q4_mj_run_batched()` at `J:1080–1084` batches deterministic spans. It does not provide simultaneous autoregressive branch decoding.

---

## 1.4 High severity — unconditional host synchronization

The regular Gemma graph path in `G:2944–3034` performs an input-ID transfer, graph launch, optional four-byte result transfer and `cuStreamSynchronize()` for each generated token.

A full logit tap transfers

\[
262144\times4=1,048,576\text{ bytes}.
\]

A hidden-state tap transfers

\[
2816\times4=11,264\text{ bytes per token}.
\]

Both observability modes interfere with normal graph execution.

The session adds further synchronization at RPC frame boundaries. Qwen's recurrent snapshot and restore routines have their own synchronization boundaries in `R:1087–1105,1203–1235,1346–1376`.

**Delete per-token host participation wherever the controller can specify a bounded device-side operation.**

The host should receive a compact completion record containing the accepted token span, stop reason, budget change and exceptional events. Full logits should be collected in a separate numerical-validation run.

This will reduce synchronization tax. The measured December results show that synchronization and rollback latency alone cannot account for the observed regressions.

---

# 2. Autopsy of the December 21 failures

## 2.1 AIME — the experiment confounds context retention and branch framing

The primary evidence is `C/AIME_REPORT.md:12–29,35–64`, with individual raw generations in the AIME JSON receipt.

| Arm | Correct | Oracle coverage | Generated tokens | Mean peak position | Mean wall |
|---|---:|---:|---:|---:|---:|
| Vanilla | 0/30 | 0/30 | 61,440 | 2,237.2 | 16.21 s |
| Single hard-budget attempt | 7/30 | 7/30 | 59,416 | 2,175.5 | 15.74 s |
| Flat three-attempt | 14/30 | 14/30 | 137,565 | 4,954.7 | 37.51 s |
| Counterfactual 3A | 12/30 | 12/30 | 161,588 | 2,369.5 | 43.17 s |
| Counterfactual 3B | 12/30 | 13/30 | 162,853 | 2,378.1 | 43.54 s |

The initial premise requires one correction.

**Flat also has a 2,048-token per-attempt cap.**

`A:814–975` executes three separate bounded attempts. `A:871–884` appends the second attempt to the growing context. `A:912–956` appends the third attempt when needed.

`A:978–1067` resets the counterfactual branches to the system-only checkpoint, at position 48 in the receipt. Each sibling receives a different user framing.

`A:1081–1096` supplies the pure adjudicator with the problem and compact valid candidate integers.

The exact experimental difference is therefore retained computational history, changed framing, and a different effective distribution of attempts.

The 30/30 first-attempt text match rules out initial-generation drift.

### AIME2025-08 — gold 588

Receipt begins at `C/results/aime2025_gemma4_counterfactual_receipt.json:2555`.

| Attempt | Flat raw answer | Flat position | 3A raw answer | 3A position |
|---|---:|---:|---:|---:|
| 1 | 1152 | 2,016 | 1152 | 2,016 |
| 2 | 1152 | 3,954 | 2106 | 2,156 |
| 3 | **588** | 5,818 | 1260 | 2,329 |

Flat generated 1,796 + 1,796 + 1,795 = **5,387 tokens**.

3A generated 1,796 + 1,796 + 2,048 = **5,640 tokens**.

The raw Flat derivation retains intermediate coordinate relationships and signed area calculations. The third attempt reaches the correct area.

The counterfactual branches restart the derivation. Every displayed answer is outside the permitted AIME integer range.

The extractor at `A:228–305` correctly rejects these four-digit answers.

### AIME2025-17 — gold 293

Receipt begins at `C/results/aime2025_gemma4_counterfactual_receipt.json:5480`.

| Attempt | Flat raw answer | Flat position | 3A raw answer | 3A position |
|---|---:|---:|---:|---:|
| 1 | 1007 | 2,077 | 1007 | 2,077 |
| 2 | 1007 | 4,015 | 1037 | 2,469 |
| 3 | **293** | 5,879 | 1037 | 2,138 |

The generated-token totals are again 5,387 versus 5,640.

The Flat context preserves successive geometric calculations. Its third attempt obtains the correct area. Counterfactual replay produces three invalid integers.

### What this proves

On these two failures, the correct answer never entered 3A's candidate set. An improved selector over those same candidates cannot recover either item.

The causal claim that these problems *require* an uninterrupted proof longer than 2,048 tokens is stronger than the evidence permits. Every successful individual Flat attempt here consumed fewer than 1,800 generated tokens.

The competing mechanisms are:

1. Earlier reasoning supplied useful intermediate information.
2. The alternative framing changed the reasoning trajectory.
3. The repeated flat correction prompted an advantageous computational path.
4. The reset discarded all intermediate information except valid answer integers.

A matched continuation ablation can distinguish them.

`L/paper_arch/ARCHITECTURE_REPORT.md:84` cites a 6,035-token uninterrupted proof on another example. That establishes a plausible failure regime. It does not identify the cause on 08 or 17.

---

## 2.2 The real cost of 3A was additional generation

I summed the per-problem fields in the AIME receipt.

| Quantity | Flat | 3A | Difference |
|---|---:|---:|---:|
| Attempts executed | 71 | 81 | +10 |
| Early exits | 19 | 9 | −10 |
| Correct early exits | 7 | 6 | −1 |
| Generated tokens | 137,565 | 161,588 | +24,023 |
| Prefill tokens | 10,657 | 19,657 | +9,000 |
| Total wall | 1,125.383 s | 1,295.074 s | +169.690 s |

The sum of all 81 recorded 3A POP latencies is **9,227.605 µs**.

That is approximately **0.0054% of the additional wall time**.

Even a physically instantaneous POP would leave almost the entire regression intact.

The saved `restored_bytes` fields also reveal a discrepancy with the simplified zero-copy description in the preregistration.

| Recorded restoration | Count |
|---|---:|
| 9,830,400 bytes | 73 |
| 5,939,200 bytes | 1 |
| Zero bytes | 7 |
| **Total** | **723,558,400 bytes** |

The explanation is in `G:1511–1544`. Once the physical ring would overwrite a preserved prefix, the runtime snapshots its evicted rows.

For the 48-token system prefix,

\[
48\times204800=9,830,400\text{ bytes}.
\]

The observed restored-byte counters agree with the implementation.

### Peak position is a misleading memory headline

At 12,288-token capacity, the flat folded cache allocates 520 MiB.

- SWA ring — 400 MiB.
- Global folded KV — 120 MiB.

Both Flat and 3A use that capacity.

Reducing mean peak position from 4,954.7 to 2,369.5 reduces the logically occupied global KV by approximately **25.25 MiB**. The SWA working set is already saturated in both arms.

The reported 52.2% peak-position reduction cannot be interpreted as a 52.2% reduction in allocated VRAM.

Require every future receipt to distinguish:

- Logical position.
- Live KV bytes.
- Reserved GPU allocation.
- Peak total device allocation.
- Bytes copied and retired.

---

## 2.3 Python adjudication — four rescues and two distinct failure mechanisms

The relevant code is `A:1093–1123`, with the fallback selector in `L/benchmarks/eval_aime2025.py:589–614`.

The two arms share branches one and two. Their third branches are different computations.

3A receives a pure reasoning adjudicator.

3B receives a Python-writing adjudicator, with 1,536 thinking tokens and a 512-token response reserve.

The Python branch replaces the independent third reasoning attempt in 3B's accounting.

### The four rescues

| Problem | 3A candidates | Python answer | Computational mechanism |
|---|---|---:|---|
| AIME2025-21 | 840, 761, 840 | **610** | Dynamic programming against greedy coin selection over 1–1,000 |
| AIME2025-22 | 746, 440, 746 | **907** | Counting sequences with a constrained consecutive-run state |
| AIME2025-24 | 112, 34, 112 | **113** | Counting perfect matchings across cyclic distance classes |
| AIME2025-27 | 459, 500, 500 | **735** | Counting ordered triples using cube-residue frequencies |

Raw receipt starting lines are respectively `6864`, `7206`, `7822` and `8858`.

The common advantage is precise execution of a finite computational model. These problems supply cases where a compact algorithm can replace repeated approximate arithmetic.

All four Flat arms exited early on incorrect matching answers.

| Problem | Flat consensus |
|---|---:|
| 21 | 840, 840 |
| 22 | 746, 746 |
| 24 | 112, 112 |
| 27 | 459, 459 |

This matters for the proposed architecture. A policy that invokes tools exclusively on Flat disagreement misses every one of these observed rescues.

### The four destroyed successes

| Problem | B1 | B2 | Pure B3A | Python outcome | Final 3B |
|---|---:|---:|---:|---|---:|
| 15 | 44 | 197 | **106** | `SyntaxError`, unfinished `n =` | 44 |
| 16 | — | — | **237** | Exit zero, no valid integer printed | — |
| 20 | 145 | **149** | **149** | `IndentationError` | 145 |
| 25 | 58 | — | **19** | `IndentationError` | 58 |

Raw receipt starting lines are `4773`, `5129`, `6508` and `8164`.

**Only problem 20 is recoverable through selection over the recorded 3B candidates.**

On 15, 16 and 25, the correct candidate existed exclusively in the displaced pure third attempt.

The displayed candidate lists filter out missing values. This obscures the branch provenance on 16 and 25.

### Exact fallback defect

The controlling code is effectively:

```python
if py_ans is not None:
    final_3b = py_ans
else:
    final_3b, vote_3b = vote_three_candidates(
        a1, a2, b3b["extracted"]
    )
```

When there is no usable third candidate, `vote_three_candidates()` falls back to the first available answer in the relevant disagreement case.

For problem 20 the operation becomes:

```text
vote_three_candidates(145, 149, None) → 145
```

There is no mathematical evidence favoring 145 over 149.

The fallback implements the preregistered separation rule. It was forbidden to consult B3A's answer. The defect lies in the experimental architecture, which destroys the incumbent computation before establishing that its replacement produces useful evidence.

### The five-second timeout was irrelevant

I reconstructed all 21 Python invocations from `Arm3B.branches[].python_check`.

| Outcome | Count |
|---|---:|
| Valid integer | 5 |
| Nonzero exit | 10 |
| No valid integer | 6 |
| Timeout | 0 |
| Total recorded execution time | 641.48 ms |

All 21 used the entire 512-token response allowance.

All five accepted outputs happened to be correct, including the non-rescue on problem 01. The sample is much too small to establish general verifier reliability.

The primary failure occurs while producing executable code, before Python execution becomes expensive.

`A:308–335` can extract incomplete blocks. `A:338–457` executes and parses them. `A:440–446` accepts a valid final-line integer under its fallback parsing rule.

A successful process returning an integer is evidence of a completed computation. Whether that computation models the original mathematical problem correctly is a separate question.

### The 18/30 union

From the saved outcomes,

\[
|F|=14,\quad |P|=12,\quad |F\cap P|=8,
\]

so

\[
|F\cup P|=14+12-8=18.
\]

That is a genuine **60% oracle union**.

It is not an achieved 60% solving policy.

I also computed the cost of replaying both recorded policies while sharing their identical first attempt.

\[
137565+162853-59416=241002
\]

generated tokens.

That exceeds the original total allowance of 184,320 tokens. On 21 of 30 individual problems, the combined execution exceeds 6,144 tokens. The maximum is 10,240.

The four rescue problems would consume 7,686, 8,192, 8,192 and 7,686 tokens respectively.

The union establishes valuable complementary capability. It leaves the scheduling and selection problem open.

---

## 2.4 TB20 — the second branch created no additional coverage

Primary evidence is `C/TB20_REPORT.md:12–26,32–51` and both TB JSON receipts.

| Arm | Pass | Generated | Mean peak | Mean wall | KV exhausted |
|---|---:|---:|---:|---:|---:|
| A, 16-turn Flat | 7/20 | 91,077 | 8,106.2 | 41.21 s | 4 |
| C, selective rollback | 7/20 | 95,137 | 7,865.7 | 47.24 s | 2 |
| A2, 28-turn Flat | 7/20 | 116,253 | 9,986.7 | 60.90 s | 11 |
| D, two branches | 6/20 | 186,650 | 9,301.6 | 96.22 s | 4 |

I reconstructed the actual branch outcomes by combining `selected_branch`, `passed` and `diagnostic_unselected_branch_passed`.

| Execution | Passing manifest indices |
|---|---|
| Branch 1 | 1, 2, 9, 10, 12, 13, 17 |
| Branch 2 | 1, 2, 10, 12, 17 |
| Union | 1, 2, 9, 10, 12, 13, 17 |

Branch 2 ran on 19 tasks. It produced **zero unique solves**.

The first branch already achieved 7/20. Selection reduced that to 6/20.

Even an omniscient selector could achieve only 7/20 using these recorded D branches.

### Task 13 — `git-leak-recovery`

The relevant receipt begins at `C/results/gemma4_armD_counterfactual_receipt.json:580`.

| Quantity | Recorded value |
|---|---:|
| Root position | 369 |
| B1 final position | 4,081 |
| Rewound tokens | 3,712 |
| POP latency | 287.425 µs |
| B2 position after directive | 605 |
| B2 final position | 4,249 |
| B1/B2 turns | 16 / 12 |
| Generated tokens | 5,158 |
| Agent wall | 50.86 s |

Both branches reached `max_turns`. Both had disk changes. Neither established a winning self-check. Both finished with a clean final command.

`select_winning_branch()` at `T:168–199` runs through its ordered rules and reaches:

```python
return "branch2", "tie_prefer_b2"
```

The official selected-container result was four of five tests passing. The unselected container passed all five.

The failing assertion is recorded in:

- `C/results/tb20_runs/gemma4_armD_counterfactual/git-leak-recovery/ctrf.json`
- `C/results/tb20_runs/gemma4_armD_counterfactual/git-leak-recovery/unselected_diag/ctrf.json`

The selected branch failed `test_flag_file_exists_and_correct`.

Eight tasks reached `tie_prefer_b2`. The aggregate damage was one lost success.

This is a deterministic selection defect. It supplies no evidence that consulting official tests during selection would be legitimate.

### The physical wall-time explanation

Summing the historical trajectories and receipt fields gives:

| Component | Total |
|---|---:|
| B1 turns | 289 |
| B1 generated tokens | 89,921 |
| B2 turns | 216 |
| B2 generated tokens | 96,729 |
| D total agent wall | 1,924.33 s |
| A2 total agent wall | 1,218.09 s |
| A total agent wall | 824.14 s |
| All 19 D POPs | **6.924 ms** |

The additional wall time against A2 was 706.24 seconds.

The second branch generated more tokens than the first branch despite having fewer allowed turns.

The experiment is matched on maximum turn count. It is considerably mismatched on actual GPU work.

The historical `trajectory_path` for task 15 was used because the corresponding worktree trajectory was absent. The master receipts agree between locations.

### Container and KV coupling

`T:772–854` performs the following sequence.

1. Preserve the first container.
2. Restore the GPU checkpoint.
3. Compress the previous failure into a diagnostic of at most 360 characters.
4. Start a fresh second Podman container.
5. Continue with a different directive.
6. Select one workspace after the second execution.

That creates two independent world histories. It does not snapshot and restore a single coupled model-and-environment state.

Other concrete defects are visible.

- `T:552–565` allows advancing the clean checkpoint across reconnaissance turns. All 20 recorded `tier1_turn` values were zero.
- `T:319–336` can treat a repeated completion declaration or a clean command result as a successful self-check.
- `T:403–457` allows the self-check to add a turn outside the main loop. Task 9 records 17 B1 turns.
- `T:508–525` tracks repeated commands without a complete workspace-version identity.
- `T:851` disables the consecutive-failure stall limit for B2.
- `T:896` assigns `final_kv` from B2 whenever B2 exists, including cases where B1 won.
- `L/experiments/gemma4_rollback_20task/container_sandbox.py:166–205` uses a filtered and bounded filesystem-diff summary. An unknown result can be treated as changed by `T:160–165`.

The evidence establishes incomplete coupling and weak selection signals. It does not establish that cross-container corruption occurred.

The timer stops at `T:858`, before final selection and official verification. The reported 96.22 seconds is the agent execution measurement. The receipts do not separately establish the exact Podman startup contribution.

---

## 2.5 Architectural synthesis — preserve incumbents and charge marginal work

The necessary rule is:

> A branch can replace an incumbent only when it supplies stronger admissible evidence. Starting a challenger must preserve the incumbent's recoverable state.

Represent a candidate as

\[
c=(\text{answer},\text{continuation},\text{world},
   \text{premises},\text{evidence},\text{cost}).
\]

The scheduler must distinguish three operations.

- **Continue** when the existing context contains valuable unfinished computation.
- **Challenge** when an alternative computational route can obtain new evidence.
- **Retire** when a candidate is contradicted or its remaining expected benefit falls below its physical cost.

This directly addresses the two experiments.

For AIME, preserve the reasoning continuation across invalid or unresolved answers. Put executable computation in a separate candidate with explicit evidence and resource accounting.

For TB20, preserve the first workspace and its associated continuation. A second candidate must earn its creation and replacement rights separately.

Parallel execution can reduce marginal cost. Evidence ordering can prevent avoidable losses. Neither mechanism guarantees that a new candidate will contain a correct answer.

The required demonstration is a paired experiment measuring both effects.

---

# 3. RTX 3090 silicon and KV ceiling

## 3.1 Hardware correction and measured model geometry

The RTX 3090 uses GDDR6X. Its 19.5 Gb/s memory rate and 384-bit interface imply the requested nominal 936 GB/s bandwidth. This is a theoretical device-memory ceiling. [MSI RTX 3090 specifications](https://www.msi.com/Graphics-Card/GeForce-RTX-3090-VENTUS-3X-24G/Specification)

I inspected the tensor directory of:

`/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`

The file occupies 17,090,276,672 bytes. Its 658 tensor descriptors and weight-row formats were used for the following calculation, including the CUDA packing rules in `E/host/llb_gemma4_fmt.h:46–78,1007–1033`.

| Matrix category | Parameters | Packed bytes |
|---|---:|---:|
| Shared trunk, including router | 1,656,258,560 | 1,792,552,960 |
| Tied embedding/output head | 738,197,504 | 784,334,848 |
| All routed experts | 22,837,985,280 | 14,498,660,352 |
| Active routed experts, 8 of 128 | 1,427,374,080 | 906,166,272 |
| **Active matrix total** | **3,821,830,144** | **3,483,054,080** |

The actual active matrix traffic is approximately **3.48 GB per isolated decode token** before KV reads and intermediate work.

Treating this model as four billion uniformly four-bit parameters would substantially underestimate traffic.

The GGUF contains mixed quantization.

- 29 expert gate/up tensors use Q4_K.
- One uses Q5_K.
- 28 expert down tensors use Q5_1.
- Two use Q8_0.
- The tied head uses Q8_0.

The output head alone accounts for approximately 22.5% of the active packed matrix bytes.

That makes shared-batch LM-head execution a major opportunity.

---

## 3.2 Physical KV geometry

The SWA configuration is 25 layers, eight KV heads, head dimension 256, separate FP16 K/V.

\[
b_{\rm SWA}=25(2)(8)(256)(2)
=204800\text{ B/token}.
\]

The five global layers have two KV heads, head dimension 512, and folded FP16 storage.

\[
b_{\rm global}=5(2)(512)(2)
=10240\text{ B/token}.
\]

The combined increment is **215,040 bytes per fully materialized token**.

| Physical object | Size |
|---|---:|
| One live 1,024-token SWA window | 200 MiB |
| One 2,048-token SWA ring | 400 MiB |
| Folded global KV at 4,096 | 40 MiB |
| Folded global KV at 12,288 | 120 MiB |
| Folded global KV at 131,072 | 1,280 MiB |
| One 16-token SWA page | 3.125 MiB |
| One 16-token folded global page | 160 KiB |
| One 64-token combined suffix | 13.125 MiB |
| Eight 64-token suffixes | 105 MiB |

Sources are `G:976–1006,1086–1117` and `P:17–35,717–724`.

This geometry makes short shared-prefix branches economical. It also explains why long independent branches eventually become expensive.

A 2,048-token branch requires approximately 200 MiB of live SWA plus 20 MiB of new global KV after the sliding window saturates, excluding page rounding, retained parents and allocation slack.

---

## 3.3 What is already wired

| Capability | Actual state |
|---|---|
| Folded global KV | Live Gemma forward path |
| Flat-ring lazy snapshot | Live Gemma session |
| Paged attention | Real CUDA path selectable through pool initialization |
| Persistent sibling fork | Real page sharing and CoW |
| Simultaneous sibling decode | Missing |
| Four-layer MTP | Standalone live CUDA implementation |
| Multi-row target verification | Real, contiguous positions in one sequence |
| MTP with paged KV | Missing |
| Router bias | Live kernel, single shared adapter |
| Per-row router agencies | Missing |
| General register/jump VM on Gemma session | Missing |
| Coupled KV/workspace continuation | Missing |

### Paging's actual concurrency evidence

`U/paged_swa_128k_receipt.json`, `concurrency_probe`, records:

| Configuration | Capacity | Per suffix | Measurement |
|---|---:|---:|---|
| Flat 12K folded | 11 | 520 MiB | Allocation capacity |
| Paged FP16, depth 64 | 420 | 13.125 MiB | Resident branch buffers |
| Cold Q8, depth 64 | 781 | 6.972656 MiB | Packed branch buffers |

Free memory after model and scratch was 6,005.25 MiB, with a 256 MiB reserve.

The FP16 switch measured 3.072 µs GPU median and 7.114 µs wall median.

The cold Q8 pack/unpack round trip measured 108.544 µs median.

`E/tests/gemma4_paged_bench.c:818–928,974–987,1000–1095` shows the scope of those claims. Allocation capacity and a switched decode probe establish resident capacity. They do not establish 420 simultaneously progressing autoregressive streams.

The same receipt records an important tail-copy cost. Two siblings forked at unaligned position 1,500 each copied **3,440,640 bytes** on first write.

That is one SWA page plus one folded global page.

At 128K logical workload, the recorded folded Flat run took 253.57 seconds and the paged rollback run took 181.20 seconds. The benchmark at `E/tests/gemma4_paged_bench.c:1152–1263` deliberately discards documents and retains compact notes.

Its reported 244.73 MiB is sampled live page memory after rollback. The pool was initialized with twelve 50 MiB SWA slabs and six 10 MiB global slabs, reserving at least 660 MiB before further growth.

The result is useful evidence for scoped document processing. It cannot be transferred directly to lossless arbitrary-context decode.

---

## 3.4 The arithmetic intensity of parallel agencies

Let \(B\) be simultaneous branches, and \(U_B\) the mean number of unique selected experts per layer.

A useful first-order byte model is

\[
W_B =
2{,}576{,}887{,}808+
14{,}498{,}660{,}352\frac{U_B}{128}.
\]

The first term is the shared trunk plus the tied head.

For independent uniform top-eight routing,

\[
\mathbb E[U_B]
=128\left[1-\left(\frac{15}{16}\right)^B\right].
\]

For a context of length \(T\), conservatively charge separate KV reads to every row,

\[
Q_B(T)=W_B+
B\left[
204800\min(T,1024)+10240T
\right].
\]

The approximate matrix and attention arithmetic is

\[
F_B(T)=B\left[
2(3.82183\times10^9)
+4(16)(25\cdot256\min(T,1024)+5\cdot512T)
\right].
\]

These omit dequantization instructions, intermediate buffers, launch overhead and cache effects. They assume effective reuse of common matrix weights.

### Estimated traffic at context 4,096

| Batch | Expected unique experts | Batch traffic | Ideal memory time | Arithmetic | FLOPs/byte | Aggregate reuse gain |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.00 | 3.735 GB | 3.990 ms | 8.73 GFLOP | 2.34 | 1.00× |
| 4 | 29.12 | 6.882 GB | 7.353 ms | 34.94 GFLOP | 5.08 | 2.17× |
| 8 | 51.62 | 10.437 GB | 11.151 ms | 69.87 GFLOP | 6.69 | **2.86×** |

At batch eight, the model predicts approximately 35% of the serial traffic per generated token.

The routing sensitivity is material.

| B=8 expert overlap | Estimated aggregate gain |
|---|---:|
| All siblings choose identical experts | 5.44× |
| Independent uniform routing | 2.86× |
| Eight disjoint expert sets | 2.52× |

At context 12,288 the independent-routing gain falls to 2.75×. At 131,072 it falls to 1.93×.

The inputs to these estimates came directly from the inspected model directory. The calculation uses the nominal 936 GB/s bandwidth.

**Diversity and weight reuse compete.** A steering policy that maximizes expert disagreement can destroy part of the throughput advantage it was intended to exploit.

Measure actual expert-set occupancy, weighted by packed layer bytes, alongside diversity and accuracy.

---

## 3.5 The strongest new mechanism — use the existing ring's unused capacity

This is my first silicon recommendation.

The current ring holds 2,048 positions. The attention window needs only 1,024.

A sealed parent therefore has 1,024 ring positions available for temporary suffixes without overwriting its live SWA state.

Eight sibling branches of 64 tokens require 512 positions.

**The first multi-agency prototype can reuse the existing flat allocation with zero additional KV allocation.**

The implementation needs a branch-aware physical address function.

Let the frozen prefix end at \(p\), the branch index be \(i\), and the allocated depth be \(D\).

\[
\operatorname{addr}_i(j)=
\begin{cases}
j,& j<p\\
j+iD,& p\leq j<p+D.
\end{cases}
\]

Use modulo 2,048 for SWA. Global addressing remains linear.

```c
typedef struct {
    int32_t root_pos;
    int32_t depth;
    int32_t lanes;
    int32_t step;
} G4SuffixBatch;

static inline int g4_suffix_slot(
    int logical, int lane,
    int root_pos, int depth, int mask)
{
    int physical = logical < root_pos
                 ? logical
                 : logical + lane * depth;
    return mask ? (physical & mask) : physical;
}
```

The safety conditions are:

\[
BD\leq C-W,\qquad p+BD\leq\text{ctx\_cap}.
\]

The first prototype should reject nested snapshots, ragged depths, unsupported cache geometry and capacity overflow.

Every row uses **logical** query position \(p+s\). Every row sees the common prefix and its own suffix through step \(s\). RoPE uses logical positions throughout.

I exhaustively checked disjointness between the preserved parent ring interval and every suffix slot across all valid prefixes for the following configurations.

| B | D | Prefix positions verified | Overlaps |
|---:|---:|---:|---:|
| 4 | 64 | 12,033 | 0 |
| 8 | 64 | 11,777 | 0 |
| 8 | 128 | 11,265 | 0 |
| 4 | 256 | 11,265 | 0 |

Method: enumerate every \(p\in[0,12288-BD]\), construct the masked set of live parent slots and all suffix slots, assert cardinality \(BD\) and empty intersection.

This verifies the address arithmetic. CUDA data dependencies, masking and numerical equivalence remain untested.

### Reuse existing target-verification kernels

`M:1095–1364` already provides most of the necessary batched target implementation.

| Existing operation | Source |
|---|---|
| Small-M fused QKV projection | `M:1133–1147` |
| Shared and routed MLP | `M:1194–1313` |
| Grouped expert execution | `M:1267–1289`, `MC:1127–1284` |
| All-row tied LM head | `M:1322–1356`, `MC:1288–1375` |
| Final hidden states for every row | `M:1315–1320` |

The required modifications concentrate in the temporal addressing.

- `MC:1562,1630` currently uses `*d_pos + m`.
- `MC:1590,1657` stores according to that temporal position.
- `MC:1680,1757` computes a causal query position using the row index.
- `MC:1699,1777` reads shared flat KV addresses.
- `MC:1787` rotates using the key position.
- `M:1358–1363` advances the cursor by \(M\).

Replace these with sibling-aware logical positions and addresses. Advance the batch step by one.

At promotion, copy the winning suffix into canonical lane zero, handling ring wrap, then publish its matching hidden state, next token and controller. Alternatively, replay only the winning short suffix.

This prototype has much smaller integration risk than immediately combining the paged allocator, MTP drafter, heterogeneous agents and graph capture.

---

## 3.6 MTP — the existing measured speedup and its limitations

`U/gemma4_mtp_receipt.json` contains the strongest directly measured decode acceleration.

| Quantity | Recorded result |
|---|---:|
| Baseline median | 141.114 tok/s |
| K=4 MTP median | 254.145 tok/s |
| Speedup | **1.801×** |
| Acceptance rate | 71.992% |
| Mean emitted tokens per round | 3.8797 |
| Draft time | 2.8867 ms |
| Verification time | 12.1758 ms |
| Total round wall | 15.2561 ms |
| Assistant weights | 445,960,704 B |
| Assistant scratch | 1,277,152 B |
| Additional persistent KV | 0 B |
| Exact greedy agreement | 512/512 |
| Fast free-running agreement | 298/512 |

The four-layer assistant borrows layer 28 SWA and layer 29 global KV. See `M:567–602,852–938`.

`M:1428–1467` captures the output-normalized anchor. `M:1023–1066` runs the serial draft steps inside a graph. `M:1492–1589` verifies and accepts the greedy prefix.

Despite the source comment describing a single transfer, `M:1531–1534` performs two asynchronous D2H transfers followed by one synchronization. Their combined payload at K=4 is 36 bytes.

### Why this cannot simply be enabled on paged KV

The assistant borrows raw flat `kv_k`/`kv_v` pointers.

The verifier directly passes those pointers into its QKV and attention kernels at `M:1156–1189`. `g4_mtp_verify_batch_async()` at `M:1367–1409` invokes the flat snapshot hook and advances the shared position.

There are no corresponding paged pre-write/post-write transitions or per-row page-table descriptors.

A paged runtime initialized with skipped flat KV can therefore have no valid flat backing for those paths.

### Tree verification economics

At the recorded baseline, one token costs approximately 7.087 ms.

A 15.2561 ms verification round breaks even at approximately

\[
15.2561/7.087=2.153
\]

emitted tokens.

The existing 3.8797 tokens/round clears this threshold comfortably.

A speculative tree is beneficial only when

\[
\frac{\mathbb E[\text{accepted path length}+1]}
     {t_{\rm proposal}+t_{\rm tree\ verify}}
>
\frac{3.8797}{15.2561\text{ ms}}.
\]

For example, a proposed 20 ms tree round must emit more than 5.09 useful tokens on average to beat the existing K=4 throughput.

A tree requires ancestor-based attention masks, separate writable suffix addresses, branch-specific positional depths and winner-path compaction.

The existing verifier assumes a single causal chain. Feeding tree nodes into the current contiguous verifier would allow sibling information to leak.

The existing receipt also shows domain sensitivity. K=6 reaches approximately 326.9 tok/s on math but falls to 172.6 tok/s on prose, compared with 302.1 and 197.5 respectively at K=4.

Adaptive draft depth is worth testing after integrating committed-boundary handling. The saved fast free-running agreement requires proper matched-position numerical evaluation before shipping.

---

## 3.7 Position-free global KV and interior excision

The actual GGUF has constant global `attn_k_norm.weight` vectors.

| Layer | Scalar |
|---:|---:|
| 5 | 0.062255859375 |
| 11 | 0.060058593750 |
| 17 | 0.063476562500 |
| 23 | 0.063476562500 |
| 29 | 0.061523437500 |

I checked all 512 elements in each vector. I also verified the global rotary-frequency mask in the model.

`G:1035–1046` sets inactive frequencies to zero. The first 64 NeoX pairs rotate, pairing dimensions \(r\) and \(r+256\).

For the folded global layers,

\[
V_j=\operatorname{RMSNorm}(h_jW_K),
\qquad
K_j=c_\ell R(j)V_j.
\]

The cache stores \(V_j\). The key rotation can be reconstructed during attention, as implemented in `K:3440–3484,3554–3590` and `MC:1776–1795`.

For a position shift \(\Delta\),

\[
K_{j+\Delta}=R(\Delta)K_j.
\]

This is an exact rotational identity in real arithmetic. Finite precision still needs testing.

The important limitation is causal.

Suppose an interior passage \(B\) is deleted from \(A,B,C\). The hidden states used to construct \(C\)'s KV can already contain information from \(B\).

Generally,

\[
h_C(A,B,C)\ne h_C(A,C).
\]

Rotating keys cannot remove that dependency.

**Exact rebasing solves address and phase changes. Exact excision requires recomputation of causally affected state.**

Use rebasing for relocation, shared-prefix addressing and position-compatible independent fragments. Treat unrecomputed interior deletion as an approximation with explicit quality gates.

---

## 3.8 Ranked silicon opportunities

| Rank | Mechanism | Expected benefit | Verdict |
|---:|---|---|---|
| 1 | Shared-prefix small-M suffix decode | Approximately 2–3× aggregate throughput under plausible routing overlap, zero additional KV for bounded suffixes | Build first |
| 2 | Integrate existing K=4 MTP into committed session execution | Existing standalone 1.801× measurement | High-confidence follow-up |
| 3 | Paged per-row branch execution | Large warm capacity and longer independent suffixes | Extend after addressing proof |
| 4 | Per-row router bias | Low-memory diversity, unknown accuracy benefit | Instrument and test |
| 5 | Adaptive/tree MTP | Potential improvement where linear drafts reject early | Requires measured marginal benefit |
| 6 | Global folded-KV rebasing | Cheap relocation and wire reduction | Useful infrastructure |
| 7 | Bennett recursive pebbling | Checkpoint-memory tradeoff for recurrent models | Defer |

Bennett-style recursive checkpointing can reduce retained recurrent snapshots toward logarithmic space at substantial recomputation cost. A classical binary reversible construction incurs approximately \(N^{\log_2 3}\) work.

Gemma already has a bounded SWA history and persistent global KV. The principal benefit would apply to Qwen's recurrent trajectory storage. The existing Q8 GDN snapshot is only 14.25 MiB according to `L/paper_arch/ARCHITECTURE_REPORT.md:50–53`.

The opportunity cost makes this a poor first-wave target.

---

# 4. Cognitive architecture — the smallest useful Society of Mind

The runtime needs three cognitive capabilities beyond continuation management.

1. Detect when further computation is unlikely to help.
2. Generate genuinely different computational trajectories.
3. Preserve and reconcile evidence independently of chronological KV state.

Everything else can be built on those capabilities.

## 4.1 Censors and reflective interrupts

A monitor should consume internal signals already available in the forward pass.

| Signal | Existing tensor or kernel |
|---|---|
| Hidden representation | `G4Runtime.d_x`, `d_x_norm`, `G:289–296` |
| Router logits | `d_router_log`, `G:306–309` |
| Selected experts | `d_top_ids`, `d_top_w` |
| Output confidence | LM-head partial reductions, `M:1322–1356` |
| Speculative agreement | Draft and target IDs, `M:1531–1555` |
| Controller progress | `LlbMjExec`, `J:107–119` |

Define a small device-side monitor.

```c
typedef struct {
    float entropy_ema;
    float margin_ema;
    float router_gap_ema;
    float hidden_change_ema;

    uint64_t recent_hash[4];
    uint64_t workspace_epoch;

    uint32_t repeated_spans;
    uint32_t unchanged_steps;
    uint32_t flags;
    uint32_t last_progress;
} LlbMonitor;
```

### Logit uncertainty

For vocabulary logits \(z\),

\[
H=\log\sum_i e^{z_i}
-\frac{\sum_i z_i e^{z_i}}{\sum_i e^{z_i}}.
\]

The LM-head reduction can accumulate a stable maximum, exponential sum and weighted exponential sum.

Full entropy adds arithmetic and reduction overhead. A cheaper first experiment maintains the top-two margin.

\[
m_t=z_{(1)}-z_{(2)}.
\]

### Router stability

At each selected layer,

\[
g_{\ell,t}=r_{\ell,(8)}-r_{\ell,(9)}.
\]

The existing warp-level routing implementation at `K:3819–3895` can expose the ninth score and the selected-expert bitset.

### Hidden-state recurrence

A rolling measure of representation recurrence is

\[
d_t=1-\frac{h_t^\top h_{t-k}}
{\|h_t\|_2\|h_{t-k}\|_2}.
\]

A low distance alone is insufficient. Repeated valid code, mathematical enumeration and structured JSON naturally exhibit recurrence.

Combine it with repeated token spans, unchanged external state, no new evidence and no reduction in outstanding obligations.

### Intervention hierarchy

| Condition | Action |
|---|---|
| Exact repeated deterministic action against identical world state | Suppress redundant execution |
| Repeated token span and unchanged obligations | Suspend and preserve continuation |
| High entropy or narrow router gap | Consider alternative branch |
| Low draft acceptance | Reduce draft depth |
| Verified contradiction | Invalidate dependent candidate |
| Exhausted hard budget | Interrupt at the exact committed boundary |

These monitors need zero additional generated reasoning tokens. Their GPU arithmetic and launch overhead must still be measured.

A low-confidence signal should initially request suspension. It should never automatically erase an otherwise viable mathematical proof.

---

## 4.2 K-Lines and router-bias agencies

The live model already accepts a pre-softmax BF16 router bias.

`G:218–229` defines `G4LoraAdapter`, including `d_router_bias`.

`G:2763–2778` dispatches the bias-aware path. `K:3819–3895` applies a single bias vector for the current layer across all rows.

The bias size is exceptionally attractive.

\[
30\times128\times2=7680\text{ bytes}.
\]

Eight biases occupy only 61,440 bytes.

The architectural problem is that `g4_rt_attach_lora()` at `G:2434–2441` invalidates graphs and resets runtime state. A per-agency bias switch must avoid this path.

### Minimal implementation

Add a stable device bank.

```c
typedef struct {
    CUdeviceptr d_bias_bank;
    CUdeviceptr d_lane_policy;
    uint32_t policy_count;
    uint32_t layer_stride;
} G4AgencyBank;
```

The router kernel indexes its bias by branch, layer and expert.

\[
z'_{b,\ell,e}=z_{b,\ell,e}+b_{b,\ell,e}.
\]

For Wave 1, generate deterministic balanced vectors with a fixed seed and zero training. Use unmodified branch zero as the incumbent.

A simple construction is

\[
b_{b,\ell,e}
=\alpha_\ell\left(s_{b,\ell,e}-\overline{s}_{b,\ell}\right),
\]

where each \(s\) is a balanced collection of \(+1\) and \(-1\) values.

The existing bounded implementation is at `L/experiments/gemma4_minsky/gemma4_pass2_mechanisms.py:320–357`.

Its stability certificate supplies a useful control:

\[
2\|\Delta z\|_\infty<
z_{(8)}-z_{(9)}
\Longrightarrow
\operatorname{Top8}(z+\Delta z)=\operatorname{Top8}(z).
\]

This guarantees unchanged expert membership. Mixture coefficients may still change.

### K-Line conditioning

`L/experiments/gemma4_minsky/frozen_kline_router.py:79–81,116–168` supplies frozen intermediate-feature extraction.

For 30 layers, its default two-thirds hook corresponds to index 19. The reported trained Gemma classifier in `L/paper_arch/ARCHITECTURE_REPORT.md` uses a separate layer-26 configuration.

Do not silently substitute one for the other.

A zero-training variant retrieves a normalized hidden direction associated with a prior independently verified success, then applies a bounded bias across the corresponding layer interval.

The selected policy and its activation boundary belong in the continuation identity.

A shared prefix has an important consequence. If all branches inherit the same already-computed next token, they initially consume that same token. Steering affects subsequent predictions. To diversify the first new prediction, reprocess the final prefix token under each policy from an earlier sealed boundary.

### Required measurements

- Unique expert count and byte-weighted overlap.
- Token divergence after 8, 32 and 64 tokens.
- Candidate-answer diversity.
- Oracle coverage and selected accuracy.
- Incremental latency.
- Whether useful diversity survives the unchanged weights and greedy decoding.

Expert diversity alone earns no keep.

---

## 4.3 Dependency-directed backtracking

`L/experiments/gemma4_minsky/gemma4_pass2_mechanisms.py:692–809` already contains `TransactionalTMSGraph` and digest-based dependency invalidation.

The key architectural change is to separate evidence dependencies from token chronology.

```c
typedef struct {
    LlbRef claim;
    LlbRef premises;
    LlbRef witness;
    LlbRef world;
    LlbRef produced_at;

    uint32_t relation;
    uint32_t verifier_kind;
} LlbEvidenceEvent;
```

Each event refers to the assumptions and workspace version under which it is valid.

Suppose

\[
A\rightarrow B,\qquad
A\rightarrow C,\qquad
B,C\rightarrow D.
\]

A contradiction of \(B\) invalidates \(D\). It need not invalidate \(C\).

The runtime should locate the latest continuation whose prerequisites remain valid. Independent evidence from \(C\) survives.

The KV restoration algorithm must distinguish two cases.

- If \(C\)'s actual transformer state depends on the rejected premise, replay the affected suffix.
- If \(C\) was independently computed in a sibling frame, reuse its compatible sealed continuation or its verified evidence.

This prevents the false assumption that logical independence automatically implies transformer-state independence.

### Monotonic evidence cells

Store separate positive and negative evidence sets for each claim.

\[
E(c)=(S_c,R_c).
\]

Their merge operation is set union.

\[
E_1\sqcup E_2=(S_1\cup S_2,R_1\cup R_2).
\]

The resulting interpretation has four states.

| Positive evidence | Negative evidence | Interpretation |
|---|---|---|
| Empty | Empty | Unknown |
| Present | Empty | Supported |
| Empty | Present | Refuted |
| Present | Present | Conflicted |

Invalidation is an appended event referencing the rejected premise or witness. Historical records remain available for replay.

A Python exception contributes evidence about the failed execution. It supplies no mathematical refutation of the incumbent's answer.

That single distinction prevents the erroneous reasoning behavior exposed by the 3B fallback.

---

## 4.4 Parallel agency competition and free-energy scoring

A useful agency objective separates verification from resource allocation.

First establish a partial order over evidence. A sound independent certificate dominates an unsupported assertion. Two conflicting certificates require resolution. Repetition of one computation is correlated evidence.

Then score candidates within an admissible evidence class.

For branch \(b\),

\[
J_b =
V_b
-\lambda_t t_b
-\lambda_m M_b
-\lambda_r R_b
-\lambda_d D_b,
\]

where \(V_b\) measures independently supported progress, \(t_b\) is wall cost, \(M_b\) is incremental memory, \(R_b\) is redundant work and \(D_b\) is unresolved contradiction cost.

A resource distribution can minimize

\[
\mathcal F(q)=
-\sum_b q_bJ_b+
\tau D_{\rm KL}(q\|\pi),
\]

giving

\[
q_b\propto \pi_b e^{J_b/\tau}.
\]

This is a scheduler. Its parameters must be frozen independently of the evaluation items.

Constructive interference occurs when independent computations support the same claim. Destructive interference occurs when a checked contradiction eliminates a candidate's premises.

Averaging hidden states or logits from incompatible workspaces has no established validity. Merge evidence, promote a coherent continuation, and preserve the provenance of both.

---

# 5. Distributed multi-agent substrate

## 5.1 The minimum primitive

**A sealed continuation is an immutable, content-addressed snapshot of executable state, with one conditional operation for publishing its effects.**

This unifies migration, memory tiering, branch sharing and dependency-directed recovery.

The existing `L/paper_arch/FUTURE_TESTS.md:45–71` proposes OECP-1 discovery, checkpoint operations and `xkv-bridge`.

I found no completed OECP-2 implementation in the two inspected worktrees. The following is a proposed protocol extension.

## 5.2 Canonical identity

Use an established SHA-256 implementation over a canonical, versioned, length-delimited serialization. Separate object domains.

```c
typedef struct {
    uint8_t bytes[32];
} LlbCid;

typedef struct {
    LlbCid model;
    LlbCid tokenizer;
    LlbCid numeric_contract;
    LlbCid program;
    LlbCid policy;
    LlbCid token_prefix;
    LlbCid kv_root;
    LlbCid recurrent_root;
    LlbCid controller_root;
    LlbCid workspace_root;
    LlbCid evidence_root;
    LlbCid parent;

    uint64_t logical_pos;
    uint64_t logical_epoch;
    uint32_t next_token;
    uint32_t flags;
} LlbContinuationManifest;
```

The in-memory struct is descriptive. The wire format serializes fields explicitly, independent of ABI padding or endianness.

A KV page descriptor needs the following information.

```c
typedef struct {
    LlbCid semantic_contract;
    LlbCid prefix_at_start;
    LlbCid payload;

    uint64_t logical_start;
    uint32_t valid_tokens;
    uint16_t layer_first;
    uint16_t layer_count;

    uint16_t geometry;
    uint16_t dtype;
    uint16_t codec;
    uint16_t flags;
} LlbPageDescriptor;
```

The semantic contract includes:

- Exact model and quantization identity.
- Tokenizer and special-token conventions.
- Numerical execution tier.
- Adapter or router-policy identity and activation interval.
- Layer geometry and attention mask.
- RoPE frequency vector and positional convention.
- KV dtype, folded representation and compression codec.
- Recurrent history and anchor conventions where applicable.

Content identity must exclude device addresses, physical page numbers, local stream IDs and allocator slots.

Lossy Q8-packed pages need distinct identities and numerical contracts from their FP16 source pages.

### Merkle page hierarchy

Use immutable page payloads and immutable interior nodes.

- The global KV root references ordered immutable page descriptors.
- SWA records the accessible logical interval and corresponding pages.
- Qwen recurrent state references its checkpoint slabs and history.
- The token prefix is separately identifiable.
- A writable tail remains private until a GPU completion event seals it.

Forking shares the parent manifest. Local reference counting and residency determine which payloads remain on a GPU.

NVMe storage, pinned-host storage and GPU memory become interchangeable residency tiers behind the same identity.

---

## 5.3 Distributed operations

| Operation | Semantics |
|---|---|
| `SUSPEND` | Finish committed writes, seal tail pages, publish immutable manifest |
| `FORK` | Create an independent writable child referencing the sealed parent |
| `MIGRATE` | Negotiate compatibility, transfer missing objects, validate and resume |
| `JOIN` | Merge admissible evidence and conditionally promote a coherent child |
| `REWIND` | Resume an already sealed ancestor or compatible sibling |
| `RELEASE` | Drop a local residency reference after all readers complete |

A forked continuation is multi-shot. Multiple workers can resume the same sealed snapshot.

A joined continuation cannot generally be obtained by concatenating the tails of two independently decoded siblings.

The runtime must select an existing coherent child or compute a new continuation from an agreed evidence set.

---

## 5.4 Coupling KV and external world state

A container filesystem should have an immutable lower image and a branch-specific copy-on-write writable layer.

The sealed world manifest must include the relevant filesystem tree, image digest, executable configuration, working directory, environment, mounted input identities and recorded tool results.

A filesystem checkpoint alone cannot reproduce arbitrary running processes, network interactions or external service effects. Those require explicit treatment.

The minimal execution model is a transaction over immutable inputs and private written outputs.

\[
T=(W_{\rm base},R,W,\Delta E,F_{\rm child}).
\]

Here \(R\) is the observed read set, \(W\) the write set, \(\Delta E\) the produced evidence and \(F_{\rm child}\) the final model continuation.

Before publishing:

1. Verify the baseline workspace version.
2. Validate the read set, including directory membership when relevant.
3. Check write conflicts.
4. Ensure every accepted tool result belongs to the selected world.
5. Atomically publish the new workspace and continuation identity.
6. Record the evidence events.

If validation fails, preserve the branch privately and replay or reconcile it.

Independent evidence events admit commutative merging. Arbitrary mutable filesystem writes do not.

External side effects need an explicit committed-effect log and idempotent execution where supported. A GPU rewind cannot reverse an external action that has already occurred.

This is the distributed version of the defect exposed by TB20.

---

## 5.5 Proposed OECP-2 wire contract

Maintain the discovery and telemetry concepts from `FUTURE_TESTS.md:52–64`.

Add a canonical message envelope.

```c
typedef struct {
    uint32_t magic;
    uint16_t version;
    uint16_t opcode;
    uint64_t request_id;
    uint64_t payload_bytes;
    uint64_t epoch;
} Oecp2Header;
```

This is a 32-byte logical header. Encode it explicitly in the specified wire byte order.

The minimum message set is:

```text
HELLO
CAPABILITIES
OFFER_MANIFEST
WANT_OBJECTS
OBJECT
SEAL
RESUME
VERIFY_PREFIX
PUBLISH_IF_CURRENT
RELEASE
```

The receiver must validate object membership, content identity, model identity, geometry and numerical compatibility before installing pages.

Unsupported geometry falls back to canonical token replay.

### `k_eq_v_scalar_folded` descriptor

The Gemma descriptor must specify:

```text
representation     k_eq_v_scalar_folded
payload_dtype      fp16
global_layers      [5, 11, 17, 23, 29]
kv_heads           2
head_dim           512
rope_pairing       neox_half
active_pairs       [0, 64)
stored_value       normalized_pre_rope
key_derivation     K(j) = c[layer] * R(j) * V(j)
```

Include the exact scalar vector and frequency-vector identity established in §3.7.

At 4,096 tokens:

| Transfer | Separate K/V | Folded |
|---|---:|---:|
| Global KV | 80 MiB | 40 MiB |
| Live SWA | 200 MiB | 200 MiB |
| Combined | 280 MiB | 240 MiB |

The global component halves. The complete live cache decreases by approximately 14.3%.

At longer contexts the global component dominates, increasing the relative value of folding.

The most valuable distributed optimization is transferring only missing immutable objects. A worker already holding the shared prefix needs approximately 13.125 MiB of additional FP16 KV for a newly materialized 64-token suffix.

The existing OECP-1 proposal's 16-token greedy handoff, numerical comparison and global wire-byte checks remain useful conformance tests. Cross-engine exactness and performance still require actual implementation and measurement.

---

# 6. Top three Wave 1 experiments

These are prospective experimental designs dated **2026-12-26**. They have not been executed or frozen into repository preregistration files.

Thresholds below should be committed to a dated, hashed preregistration before fresh execution. Historical December results remain historical evidence. No problem-specific or task-specific rule should enter the implementation.

## Shared gate discipline

The governing files are:

- `~/agent-lib/entries/verdict-gates-v2.md:10–34`
- `~/agent-lib/TOLERANCE-DOCTRINE.md:8–24`
- `~/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md:5–36`
- `~/lab/fabric/runs/wave-best/RULES-BETTER/VERDICT-RULES-V2.md:15–86`
- `C/PREREG_COUNTERFACTUAL.md:14–42,48–79`

Elpis's ±2-token tolerance concerns depth/content measurement. It cannot excuse a corrupted continuation, wrong attention mask or an extra committed speculative token.

The Elpis rejection of gains at or below 1% also justifies substantially higher experimental performance targets.

### Numerical gate for changed kernels

Use identical teacher-forced positions and prefixes for the exact reference, candidate, shipped fast floor and repeat.

| Check | Proposed governing threshold |
|---|---|
| Matched probes | At least 2,304 positions, contiguous eight-position blocks |
| Bootstrap | 4,000 paired block resamples, seed 20261016 |
| V-T1 | CI90 lower bound at least −2.0 percentage points versus floor |
| V-T1 equivalence | CI90 lower bound at least −0.5 points |
| V-KL | CI90 upper bound of mean KL ratio ≤1.25 |
| V-NLL | CI90 upper bound of excess absolute mean NLL ≤0.05 nat |
| V-FLIP | Reject high-margin excess when one-sided exact McNemar \(p<0.0125\) |
| Repeat noise | At most 0.1× measured floor |
| Calibration controls | Perfect and floor-identical pass, garbage fails |

Use the existing `RULES-BETTER/tools/v2core.py` implementation.

If the floor is degenerate, use the preregistered Q8 comparator when available. Otherwise record `NO-FLOOR` and leave the numerical verdict unresolved.

All structural safety invariants remain exact.

### Execution hygiene

Use isolated branches and scratch builds under `/tmp/minsky-omega-build/<lane>`.

```bash
flock -w 30 /tmp/bend-bench.lock \
  flock -w 30 /tmp/llb-gpu-bench.lock \
  /tmp/minsky-omega-build/<lane>/run_gpu
```

Respect the house lock acquisition and release pattern. Do not interfere with other lanes.

Use Clang 21 and GCC 15 with strict warnings, CPU ASan/UBSan for the new host-state and address routines, and Compute Sanitizer memcheck on real-weight CUDA smoke cases. Run timed measurements separately.

Every lane should write its own preregistration, command line, model and binary hashes, per-item data, timing samples, allocation counters and kept/dropped disposition.

Both runners currently contain absolute references to `/home/omen/minsky-register-research` in `A:35–53,1438–1552` and `T:32–55,949–960,1117–1258`. New harnesses should derive paths from their worktree and reject stale cached results with mismatched identities.

---

## Experiment 1 — simultaneous short-suffix target decode

**Priority 1. Highest silicon return.**

Suggested branch: `feat/omega-w1-suffix-batch`

### Hypothesis

Eight simultaneous 64-token continuations sharing a single immutable prefix can improve aggregate target-decode throughput by at least 1.5× while retaining the baseline flat KV reservation.

This replaces serial branch switching and repeated dense/head weight loads.

### Implementation

| File | Change | Estimated new or modified LOC |
|---|---|---:|
| `E/host/llb_gemma4_mtp.cuh` | Logical-position and physical-slot helpers for the four small-M attention/store kernels | 90–150 |
| `E/host/llb_gemma4_mtp.h` | Extract reusable target emission, add sibling-mode path and private step cursor | 100–160 |
| `E/tests/gemma4_suffix_batch.c` | Serial differential, timing, promotion and wraparound checks | 180–260 |
| `L/omega/w1_suffix_batch/run.py` | Paired benchmark and receipt generation | 80–120 |

Estimated total: **450–690 LOC**, primarily reuse of existing MTP target operations.

Do not execute the drafter. Extract or initialize only the verifier's required scratch and kernel module. Account separately for any additional temporary allocation.

### Protocol

Use folded `Q4_K_XL`, 12,288 context, fixed clocks and no adapter.

- Control A — sequential ordinary B=1 target decode.
- Control B — sequential small-M target backend with one active lane.
- Treatment C — four sibling rows.
- Treatment D — eight sibling rows.

Use predeclared contexts including 512, 1,500, 2,047, 2,048, 4,096 and 8,192.

Test both \(D=32\) and \(D=64\). Give the siblings distinct fixed initial-token tapes during the teacher-forced tests. Include greedy execution separately.

Measure seven alternating paired rounds following warm-up.

Require lane-order permutation tests, sibling-poison tests, ring-wrap tests, winner promotion from every lane, parent restoration, and exact EOS/budget clipping.

Collect aggregate throughput, branch latency, expert occupancy, VRAM and full-logit probes in separate passes.

### Proposed gates

| Metric | PASS | Kill / unresolved |
|---|---|---|
| B=8 aggregate throughput | CI90 lower bound ≥1.50× serial | Point estimate ≤1.10× kills |
| B=4 throughput | CI90 lower bound ≥1.20× | Material regression documented |
| B=1 regression | ≤3% | >5% kills default integration |
| Added KV allocation | 0 bytes for accepted geometry | Any unexpected allocation kills claimed mechanism |
| Additional non-KV scratch | ≤16 MiB excluding temporary audit logits | Exceedance requires redesign |
| Parent and sibling isolation | Zero incorrect reads/writes | First reproducible violation kills |
| Exact backend | Identical greedy output in every differential | Any reproducible structural mismatch kills |
| Fast backend | Pass shared v2 numerical gate | V2 failure kills fast route |
| Sanitizers | Zero errors | Any error kills |

An intermediate throughput result is unresolved. It does not justify scaling to long paged branches until the bottleneck is identified.

**Why first:** the addressing proof is simple, the required matrix kernels exist, and the mechanism directly tests the main silicon hypothesis.

---

## Experiment 2 — continuation promotion before destructive reset

**Priority 2. Highest chance of recovering the observed pure-reasoning losses.**

Suggested branch: `feat/omega-w1-continuation-promotion`

### Hypothesis

When a bounded reasoning attempt ends without an admissible answer, retaining its committed state preserves useful intermediate work. Destructive reset should be conditional on the availability of a compact replacement state.

This removes the unconditional deletion at `A:1027`.

### Implementation

| File | Change | Estimated LOC |
|---|---|---:|
| `C/run_aime2025_counterfactual.py` | Extract shared attempt execution and deferred commit/pop | 90–140 |
| `L/omega/w1_continuation/run.py` | Explicit controller, paired execution and receipt writer | 100–160 |
| `E/tests/gemma4_minsky_session.c` | Add optional frame identity and physical-memory counters | 35–60 |

Retain the existing extraction policy, prompts, answer suffixes, temperature, model and generation ceilings.

The treatment controller runs B1 once. It decides whether to retain the continuation before executing a destructive POP.

For an unresolved initial answer, retain the incumbent and use the existing Flat follow-up sequence. For an admissible answer, execute the existing isolated counterfactual path.

Freeze this policy independently of item IDs. The observed December examples are diagnostic evidence and cannot serve as a tuning set.

Add a separate matched synthetic context-retention test using identical following tokens to isolate retained-history effects from alternative framing.

### Protocol

Primary comparison is Flat versus selective continuation.

Historical 3A supplies the negative baseline. For a fresh causal comparison, remeasure its affected control path under the same binary and prefix setup.

- All 30 AIME 2025 items.
- Three attempts maximum.
- 2,048 tokens maximum per attempt.
- 6,144 generated tokens maximum per item.
- Identical 1,792/256 pure-reasoning controller.
- No Python, router modification or MTP.
- No item-specific branching instructions.

Log the branch decision before observing subsequent answers. Retain the complete candidate provenance, with null candidates explicitly represented.

Use the historical timing to budget approximately 19 minutes for a full Flat evaluation and approximately 22 minutes for a treatment of similar cost to 3A. Shared deterministic prefixes can reduce duplicate evaluation work if the receipt accounts for their full logical cost.

### Proposed gates

| Metric | PASS | Kill / unresolved |
|---|---|---|
| Accuracy rescue | Net ≥2/30 over paired Flat, or positive paired McNemar \(p\leq0.10\) | Negative net with no compensating accepted gate fails |
| Efficiency at parity | Accuracy ≥Flat and CI90 lower bound ≥25% reduction in peak position or wall | Failure to clear either path gives no keep |
| Coverage | No reduction in oracle coverage relative to Flat | Record lost/gained candidates per item |
| Physical memory | Reserved allocation no greater than Flat, separately report snapshot overhead | Unreported allocation growth invalidates memory claim |
| Wall safeguard | Point wall increase ≤5% for a memory-only keep | >15% with no accuracy rescue kills |
| Budget | All items ≤6,144 generated | Any overrun invalidates arm |
| Restore correctness | All parent positions, next tokens and sampled exact replay valid | Any reproducible mismatch kills |

Use exact two-sided McNemar and 10,000 paired item bootstrap resamples with seed 20261221.

Do not advertise a memory win based solely on logical position. An efficiency result must state which physical or logical quantity it improved.

This experiment does not claim to capture the four Python rescues. It establishes whether the runtime can preserve existing reasoning capability before adding a more expensive challenger.

---

## Experiment 3 — evidence-gated workspace escalation

**Priority 3. Largest immediately addressable waste of complete agent executions.**

Suggested branch: `feat/omega-w1-evidence-escalation`

### Hypothesis

Blindly treating an exhausted turn allowance as sufficient justification for a new workspace causes unnecessary regeneration. A second branch should require a specific unresolved failure or contradiction.

This removes unconditional escalation at `T:796–854` and isolates the cost of the second container.

### Implementation

| File | Change | Estimated LOC |
|---|---|---:|
| `C/run_tb20_counterfactual.py` | Extract escalation predicate and preserve incumbent selection | 70–110 |
| `L/experiments/gemma4_rollback_20task/container_sandbox.py` | Explicit workspace-state result and timing instrumentation | 40–80 |
| `L/omega/w1_workspace/run.py` | Paired execution, branch-cost accounting and receipt writer | 100–150 |
| `E/tests/gemma4_minsky_session.c` | Optional continuation identity in `STATS` | 20–40 |

The initial treatment should remain deliberately small.

```python
def should_escalate(branch):
    if branch["selfcheck_passed"]:
        return False

    return branch["stop_reason"] in {
        "selfcheck_failed",
        "kv_exhausted",
        "stalled_4_consec_failures",
    }
```

Use a separate failure state for unknown workspace metadata. Preserve the incumbent on incomparable evidence.

A clean turn-limit stop may still represent an unfinished task. The experiment measures that risk explicitly.

### Historical motivation

Thirteen B1 executions ended in `max_turns`.

Their subsequent B2 traces account for **59,950 generated tokens**, approximately 32.1% of all D generation.

This is a retrospective cost decomposition. It is not a new scored treatment.

### Protocol

Start with the first four manifest tasks for the time-bounded integration and timing smoke.

1. `fix-git`
2. `prove-plus-comm`
3. `cobol-modernization`
4. `overfull-hbox`

Their historical D wall totals 291.04 seconds.

Compare:

- D0 — original escalation and original selector.
- D1 — evidence-gated escalation with unchanged selector when B2 runs.
- D2 — selection-only replay, evaluated offline with the original preregistered evidence inputs.

This separates scheduling from selection.

Keep B1's generation, prompts, limits and sandbox setup identical. Keep every launched B2's controller identical. Collect fixed image identity, container startup time, tool time, prefill time, decode time, workspace-diff time, selected-world identity and cleanup status.

Official tests remain unavailable during execution and selection. Grade the selected workspace once. Any unselected result remains post-hoc diagnostic evidence.

The four-task execution is an integration and cost gate. A full 20-task paired result is required for a TB20 accuracy claim.

### Proposed gates

| Metric | PASS | Kill / unresolved |
|---|---|---|
| Four-task smoke | No lost baseline pass, ≥20% mean agent-wall reduction | Any unexplained baseline divergence blocks expansion |
| Full TB20 accuracy rescue | Net ≥2/20 over paired Flat | Record every gain and loss |
| Efficiency at parity | Accuracy ≥Flat and ≥25% reduction in mean peak position or agent wall | No qualifying path gives no keep |
| Second-branch utility | Explicit count of unique solves and additional GPU seconds | Zero unique solves plus >10% wall overhead kills generic escalation |
| Workspace identity | Selected continuation and selected workspace match on every task | First mismatch kills |
| Selection hygiene | Zero official-test exposure or diagnostic leakage | Any violation invalidates the run |
| Cleanup | Zero stray containers and zero runtime errors | Failure blocks keep |
| Sanitizers | Zero errors on modified native paths | Any error kills |

The full historical D execution alone took approximately 32 minutes. A fresh two-arm TB20 comparison may consume most of a Wave 1 window.

Use the subset to falsify the implementation cheaply. Continue into a full predeclared evaluation only when the integration and cost gates justify it. A four-task smoke cannot be promoted to a full-suite verdict.

---

## 6.4 Practical Wave 1 scheduling

The work can be developed concurrently. The GPU must remain a single serialized experimental resource.

| Elapsed period | GPU work | Parallel CPU-side engineering |
|---|---|---|
| 0–15 min | Existing binary canaries and warmed baseline | Three isolated implementations, frozen protocols |
| 15–30 min | Suffix address and numerical smoke | AIME controller tests, TB workspace instrumentation |
| 30–50 min | AIME Flat or matched continuation control | Analyze suffix receipts |
| 50–72 min | AIME continuation treatment | Offline TB replay, sanitizer checks |
| 72–90 min | TB four-task integration if ready | Paired comparison and ledger preparation |

This is an engineering estimate. CUDA debugging, numerical-probe duration and the actual availability of the house locks can extend it.

For a strict 60-minute limit, prioritize experiment 1 and the causal continuation test. Preserve the complete TB20 protocol for the subsequent slot.

### Proposed receipt layout

```text
L/omega/
  prereg/
    2026-12-26-w1-suffix-batch.md
    2026-12-26-w1-continuation.md
    2026-12-26-w1-workspace.md
  receipts/
    w1-suffix-batch/
    w1-continuation/
    w1-workspace/
  AUTORESEARCH_LEDGER.md
```

Each receipt directory should contain the preregistration hash, revisions, binary identity, configuration, raw paired observations, confidence intervals, numerical controls, sanitizer results and final disposition.

These paths are proposed. They were not created during this review.

---

# 7. Immediate corrections to the campaign's architectural assumptions

Before the next wave, amend the interpretation in `L/omega/AUTORESEARCH_LEDGER.md:12–16` without rewriting the original historical verdicts.

| Current interpretation | Evidence-supported replacement |
|---|---|
| Rigid 2,048-token caps caused the two AIME losses | Both arms shared those caps. Context retention and framing are confounded. |
| Python overwrote four valid consensus answers | Three losses removed the only correct third candidate. One lost a correct B2 through fallback. |
| 18/30 is available through simple adjudicator composition | It is oracle coverage. Recorded shared-first-attempt replay costs 241,002 generated tokens. |
| POP is the branch-search bottleneck | AIME POP totals 9.23 ms against 169.69 additional seconds. TB20 POP totals 6.92 ms against 706.24 additional seconds. |
| 52.2% smaller peak KV means 52.2% less GPU memory | Both Flat and 3A use the same 520 MiB flat folded reservation before snapshots. |
| 420 warm branches imply parallel decode | The receipt demonstrates residency and switching. |
| The MTP and paged implementations compose directly | Both are live implementations with incompatible current KV access protocols. |
| RoPE rebasing permits exact arbitrary interior deletion | It permits exact positional transformation. Causal state dependencies remain. |

One additional reporting issue should be corrected in future result renderers. The comparative tables in `AIME_REPORT.md` and `TB20_REPORT.md` print some point estimates as increases while their confidence intervals use the reduction convention. Use one sign convention for both point estimates and intervals.

---

## SUMMARY

**Keep**

- The existing folded global KV representation.
- The lazy flat-ring snapshot as a minimal control.
- Paged CoW allocation, reference counting and event retirement.
- The small-M target verifier and four-layer borrowing drafter.
- The checked register arithmetic and deterministic jump controller.
- Immutable model weights and independently versioned policies.

**Delete or merge**

- Independent cursor, frame and saved-next-token authorities.
- Unused branch extents and duplicated frame metadata.
- Unconditional destructive rollback.
- Unconditional second-container escalation.
- Arbitrary recency tie-breaking.
- Per-token host synchronization where a bounded device controller suffices.
- Claims that conflate context position, VRAM residency and active throughput.

**Build in order**

1. **Eight-lane shared-prefix suffix decoding** using the existing ring slack and MTP target kernels.
2. **Selective continuation promotion** that preserves incomplete reasoning before destructive reset.
3. **Evidence-gated workspace escalation** that preserves the incumbent and measures genuine marginal branch utility.

The strategic primitive is a **sealed continuation containing the model state, controller, workspace and evidence at one committed boundary**.

The silicon objective is amortized matrix traffic per useful committed token. The cognitive objective is independently verified progress per unit of physical computation. The distributed objective is coherent resumption across storage and execution locations.

The December receipts show precisely where those objectives are currently violated. Wave 1 should establish whether correcting them produces a measured win before introducing additional architectural machinery.