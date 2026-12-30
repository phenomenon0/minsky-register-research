# Minsky-Omega V2.2 — Socratic architecture review, Pass 1

**Verdict — Keep Engine V2.1. Redesign the search policy before investing in more GPU machinery.**

The most consequential result in the A2 receipts is that Omega spent **116,976 physical decode rows to produce just 10 candidates that reached public testing without compilation, sanitizer or timeout errors.** BoN produced 14 such candidates using 95,888 rows.

The GPU already generates proposals fast enough to compete. Our immediate problem is converting those proposals into executable repairs, learning from failure, and spending the remaining budget intelligently.

I recommend four changes, in order of expected solve-rate improvement per implementation effort.

| Rank | Architectural change | Expected return | Implementation effort |
|---|---|---|---|
| 1 | Disable router perturbation for code generation. Retain stochastic sampling and the transactional ratchet. | High | Very low |
| 2 | Enforce compact, unambiguous patch generation. Evaluate bounded native thinking separately. | Very high | Low to medium |
| 3 | Adapt batch width between rounds. Introduce resumable batches for early termination. | High | Medium |
| 4 | Share structured failure evidence across lanes and retain useful alternative workspaces. | High, conditional on candidate quality | Medium |

These are architectural recommendations. The six-task canary cannot establish their solve-rate effects.

---

# 1. Forensic reconstruction of Campaign T

## 1.1 Receipt verification

I inspected all three graded JSON files and their raw counterparts, covering **133 generated attempts**. I independently reconciled token-array lengths, physical rows, padding, task-level server meters, patch application against the recorded base workspaces, final workspace digests and solve flags.

I also reconstructed the failed C candidates and confirmed all nine reported compilation failures with Clang 21 syntax-only checks.

| Metric | Flat | BoN | Omega |
|---|---:|---:|---:|
| Batch width | 1 | 4 | 4 |
| Router alpha | 0 | 0 | 0.35 |
| **Hidden-confirmed solves** | **2/6** | **1/6** | **1/6** |
| Public passes | 3/6 | 3/6 | 2/6 |
| Wall time | 1,084.838833 s | 527.319381 s | 632.844670 s |
| Physical decode rows | 97,104 | 95,888 | 116,976 |
| Nonpadding tokens | 97,104 | 84,387 | 95,377 |
| Padding rows | 0 | 11,501 | 21,599 |
| Padding fraction | 0% | 11.99% | 18.46% |
| Prefill tokens | 34,940 | 12,673 | 17,114 |
| Rounds | 49 | 10 | 11 |
| Attempts | 49 | 40 | 44 |
| Patch rejections | 35 | 25 | 28 |
| Truncations, included above | 14 | 22 | 21 |
| Compilation errors | 2 | 1 | 6 |
| Sanitizer errors | 0 | 0 | 0 |
| Timeouts | 0 | 0 | 0 |
| Executable candidates | 12 | 14 | 10 |
| Repulsive triggers | 0 | 0 | 1 |
| Accepted 232-byte witnesses | 0 | 0 | 16 |
| Durable commits | 0 | 0 | 4 |

Sources — [Flat receipt](omega/receipts/c7-code/canary-6task-a2/arm0_flat_d3072_T.json), [BoN receipt](omega/receipts/c7-code/canary-6task-a2/arm1_bon_d3072_T.json), [Omega receipt](omega/receipts/c7-code/canary-6task-a2/arm2_omega_d3072_T.json).

The wall-time figures sum `tasks[].wall_sec`, excluding process cold start and offline hidden grading. All eighteen task records reconcile with their server counters.

The receipt SHA-256 prefixes are `35ace7c33b422f`, `2f66a9b7642030` and `6d45aef3afbee1`. The live session and bridge hashes also match Amendment A2.

### Where Omega actually spent its compute

I partitioned physical rows using each attempt's accepted token count and recorded outcome.

| Destination | Rows | Fraction |
|---|---:|---:|
| Truncated patches | 64,512 | 55.15% |
| Padding | 21,599 | 18.46% |
| Other patch rejections | 13,461 | 11.51% |
| Compilation failures | 7,035 | 6.01% |
| Executable patches | 10,369 | 8.86% |
| **Total** | **116,976** | **100%** |

**Eliminating every padding row would still leave 85,008 generated tokens spent on truncated, malformed or uncompilable proposals.**

That is why I would resist making continuous batching the first V2.2 project.

### The throughput distinction

| Derived metric | Flat | BoN | Omega |
|---|---:|---:|---:|
| Physical rows/s | 89.51 | 181.84 | 184.84 |
| Nonpadding tokens/s | 89.51 | 160.03 | 150.71 |
| Executable candidates per 10,000 rows | 1.236 | 1.460 | 0.855 |
| Executable candidates/minute | 0.664 | 1.593 | 0.948 |
| Seconds per confirmed solve | 542.42 | 527.32 | 632.84 |

Method — aggregate counts divided by aggregate task wall time or physical rows from the three receipts.

The quoted 184.9 tok/s is consistent with using rounded wall time. The unrounded A2 values give 184.84.

The separate [V2.1 silicon certificate](omega/receipts/v21-unbounded-swa/v21_rtx3090_cert.json) records 181.67 physical tok/s at `B=4, D=4096`, 6.619 ms for durable transaction commit, 0.997 ms for promotion, and zero graph resets. The [kernel certificate](omega/receipts/v21-unbounded-swa/v21_kernel_sanitizer_cert.json) confirms all four sanitizer tools passed.

Those are genuine engineering wins. A2 does not retain graph counters in its task receipts, so zero resets during these particular runs cannot be independently established from the supplied JSONs.

## 1.2 Per-task reconstruction

Each result below gives **public passes / hidden passes**, followed by the number of generation rounds.

| Task | Flat | BoN | Omega |
|---|---|---|---|
| TLV parser | 6/6 · 9/10 · R1 | 6/6 · 9/10 · R1 | 6/6 · 9/10 · R1 |
| Robin Hood | **6/6 · 10/10 · R4** | **6/6 · 10/10 · R1** | **6/6 · 10/10 · R2** |
| Regex NFA | 2/6 · 3/10 · R8 | 2/6 · 3/10 · R2 | 2/6 · 3/10 · R2 |
| HTTP chunked | 5/6 · 7/10 · R14 | 6/6 · 8/10 · R1 | 5/6 · 7/10 · R2 |
| F16 RTNE | 2/8 · 1/10 · R9 | 2/8 · 1/10 · R2 | 2/8 · 1/10 · R2 |
| KV WAL | **5/5 · 10/10 · R13** | 3/5 · 9/10 · R3 | 2/5 · 7/10 · R2 |

The only confirmed solve separating Omega and Flat is WAL.

The [A2 judge receipt](omega/receipts/c7-code/canary-6task-a2/judge_canary_a2_T.json) gives the following paired results.

| Comparison | Wins/losses | Solve difference | Paired CI90 | One-sided McNemar |
|---|---:|---:|---:|---:|
| Omega vs Flat | 0/1 | −16.67 pp | [−50, 0] pp | 1.000 |
| Omega vs BoN | 0/0 | 0 pp | [0, 0] pp | 1.000 |

The registered verdict remains `CANARY_DIAGNOSTIC`. Under Verdict Gates v2, the single WAL loss belongs in the flip ledger. It does not establish a statistically significant policy regression.

There is also no Campaign W receipt in this A2 directory. Campaign T timing cannot substitute for that experiment.

---

# 2. Failure mechanism I — Lockstep padding and insufficient repair rounds

## 2.1 The exact accounting

For a batch with lane completion lengths \(L_0,\ldots,L_{B-1}\), let

\[
M=\max_i L_i.
\]

The current lockstep implementation charges

\[
P=BM,\qquad U=\sum_i L_i,\qquad
P_{\text{pad}}=BM-\sum_i L_i.
\]

The padding fraction is therefore

\[
\rho=1-\frac{\sum_i L_i}{B\max_i L_i}.
\]

This follows directly from the batch loop in [gemma4_minsky_session.c, lines 1319–1399](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L1319). Every executed step charges all \(B\) physical rows, including retired lanes.

### Omega's actual lane lengths

| Task and round | L0 | L1 | L2 | L3 | Physical | Padding |
|---|---:|---:|---:|---:|---:|---:|
| TLV R1 | 999 | 975 | 1,291 | 980 | 5,164 | 919 |
| Robin Hood R1 | 615 | 1,511 | 1,333 | 328 | 6,044 | 2,257 |
| Robin Hood R2 | 945 | 2,338 | **849** | 646 | 9,352 | 4,574 |
| HTTP R1 | 1,534 | 1,268 | 3,072 | 2,678 | 12,288 | 3,736 |
| HTTP R2 | 3,072 | 3,072 | 3,072 | 1,465 | 12,288 | 1,607 |
| WAL R1 | 1,998 | 3,072 | 1,506 | 1,311 | 12,288 | 4,401 |
| WAL R2 | 2,600 | 1,008 | 1,760 | 927 | 10,400 | 4,105 |
| Regex, both rounds | 3,072 | 3,072 | 3,072 | 3,072 | 24,576 | 0 |
| F16, both rounds | 3,072 | 3,072 | 3,072 | 3,072 | 24,576 | 0 |

Source — Omega receipt, grouping `tasks[].attempts[]` by round and lane.

Consequently,

- Robin Hood wastes **6,831 / 15,396 = 44.37%**.
- WAL wastes **8,506 / 22,688 = 37.49%**.
- HTTP wastes **5,343 / 24,576 = 21.74%**.

The strongest example is Robin Hood R2. The winning lane completed at token 849. The engine continued until token 2,338 while lane 1 generated an ultimately rejected response.

## 2.2 `CONTINUE_BATCH` — what it mathematically buys

**Chunking alone saves exactly zero padding rows.**

If the batch continues until every original lane finishes, every term in the accounting equation remains unchanged.

The benefit comes from making an earlier decision possible.

Let \(C\) be the chunk size, and suppose an eligible completion occurs at step \(e\). With zero verification lag, the first available decision boundary is

\[
s=\min\left(M,C\left\lceil\frac{e}{C}\right\rceil\right).
\]

Then

\[
P(s)=Bs
\]

\[
U(s)=\sum_i\min(L_i,s)
\]

\[
P_{\text{pad}}(s)=Bs-U(s).
\]

The rows saved are \(B(M-s)\). Unfinished prefixes remain fully charged.

For Robin Hood R2, both 256-token and 512-token chunks allow a decision at step 1,024.

| Metric | Existing | Early public-pass exit |
|---|---:|---:|
| Executed steps | 2,338 | 1,024 |
| Physical rows | 9,352 | 4,096 |
| Padding | 4,574 | 632 |
| Unfinished prefix tokens | 0 | 1,024 |
| Physical rows saved | — | **5,256** |

This assumes the winner has been verified before further GPU work starts.

## 2.3 Counterfactual replay of all eleven Omega rounds

I replayed the recorded completion lengths and candidate outcomes under several hypothetical policies. These calculations retain the original trajectories, assume immediate verification, and do not reinvest saved rows.

The quorum experiment stops at the earlier of a full public pass or two terminal outputs plus one additional chunk. It intentionally includes failed outputs to expose the danger of an overly aggressive rule.

| Exit rule | Chunk | Bursts | Physical rows | Padding | Pad rate | Unfinished tokens |
|---|---:|---:|---:|---:|---:|---:|
| Drain all lanes | 256 | 117 | 116,976 | 21,599 | 18.46% | 0 |
| Drain all lanes | 512 | 59 | 116,976 | 21,599 | 18.46% | 0 |
| First public pass | 256 | 109 | 110,652 | 16,856 | 15.23% | 2,048 |
| First public pass | 512 | 55 | 110,652 | 16,856 | 15.23% | 2,048 |
| First strict improvement | 256 | 99 | 100,512 | 11,317 | 11.26% | 6,656 |
| First strict improvement | 512 | 50 | 100,512 | 11,317 | 11.26% | 6,656 |
| Two finishes + grace | 256 | 91 | 93,184 | 5,636 | 6.05% | 13,824 |
| Two finishes + grace | 512 | 48 | 98,204 | 8,374 | 8.53% | 11,264 |

These are derived accounting scenarios, not measured V2.2 results. A changed incumbent invalidates the original downstream trajectory.

Three findings matter.

**First, public-pass termination saves 6,324 rows, or 5.41% of Omega's total.** All these savings occur on tasks that already stopped successfully on public tests. They improve wall time and cost, but cannot purchase another repair on WAL or HTTP under independent per-task budgets.

**Second, verification lag matters.** Allowing one additional complete burst before acting increases the public-pass scenario to 112,700 rows at 256 and 113,768 at 512.

**Third, minimizing padding can destroy solve rate.** The aggressive 256-token quorum reduces padding to 6.05% while abandoning 13,824 partially generated tokens.

The existing BoN receipt provides a direct counterexample to aggressive early promotion.

| Robin Hood BoN R1 | Completion | Public |
|---|---:|---:|
| L2 | 609 | 5/6 |
| L0 | 615 | 5/6 |
| L3 | 641 | 5/6 |
| L1 | 1,480 | **6/6** |

The slowest lane produced the sole complete solution. First-improvement stopping would have discarded it. A 256-token quorum with one chunk of grace would also have discarded it.

**Recommendation:** terminate immediately on a verified full public pass under a declared tie rule. Evaluate partial-improvement quorum separately, counting only valid completed test executions toward that quorum.

## 2.4 Adaptive width is the simpler immediate win

Campaign T allows 24,576 physical decode rows per task. At the full 3,072-token horizon, the worst-case geometry is straightforward.

| Width schedule | Full-length rounds | Total proposals | Physical rows |
|---|---:|---:|---:|
| 4 → 4 | 2 | 8 | 24,576 |
| 2 → 2 → 2 → 2 | 4 | 8 | 24,576 |
| 4 → 2 → 1 → 1 | 4 | 8 | 24,576 |
| Eight serial rounds | 8 | 8 | 24,576 |

The mixed schedule doubles the number of opportunities to incorporate evidence while preserving the number of full-length proposals.

WAL makes the immediate opportunity concrete.

- Omega used 22,688 rows.
- The remaining budget was 1,888 rows.
- The current fixed-width scheduler computes \(D=\lfloor1888/4\rfloor=472\).
- The 1,024-token minimum remainder guard rejects that round.
- A width-one batch could instead receive 1,888 tokens, subject to context capacity.

Another width-four launch would require saving at least 2,208 rows. Adaptive width can exploit that remainder without implementing resumable batches.

See [run_code_arena.py, lines 535–609](omega/c7_code_arena/run_code_arena.py#L535).

My proposed initial policy for preregistration is:

1. Explore at width four when sufficient budget remains.
2. Narrow after a verified partial improvement.
3. Prefer depth and additional repair opportunities when siblings repeatedly fail for the same reason.
4. Select the largest remaining width that preserves a viable answer horizon.
5. Use the transactional batch API even at width one, preserving Omega's witness and promotion semantics.

The optimal width for W requires measurement. Narrowing can surrender GPU throughput, especially when the task genuinely benefits from independent exploration.

## 2.5 Exact engine contract for `CONTINUE_BATCH`

The existing engine already provides most of the required primitives.

The important implementation constraint is that an open resumable batch represents **one logical generation transaction with multiple host-visible yields**.

The current handler allocates considerable generation state locally and destroys it on return. See [gemma4_minsky_session.c, lines 1283–1432](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L1283).

I would introduce the following protocol.

| Command | Contract |
|---|---|
| `GENERATE_BATCH` | Allocate the complete horizon, initialize one generation and execute the first bounded burst. |
| `CONTINUE_BATCH` | Resume the existing generation at its expected cursor. |
| `PROMOTE_LANE` | Commit one completed, verified lane from that generation. |
| `ABORT_BATCH` | Retire the entire generation and restore its parent. |

A yield must never be reported as `finish=length`.

### Mandatory state invariants

| Component | Required behavior |
|---|---|
| `batch.depth` | Remains the original full horizon. Changing it changes global KV lane offsets. |
| `batch.step` | Monotonically advances across bursts. |
| `batch_gen` | Increments once at begin. |
| `written[lane]` | Counts actual active KV writes across the complete logical batch. |
| `d_step_meta` | Preserve root, stride, width and cursor. Update the active mask on-stream. |
| RNG | Preserve each lane's exact state and already sampled next token. |
| Token tape | Append into the original full-depth stride. |
| Text buffers | Retain partial token pieces, visible length and stop-sequence overlap. |
| Terminal anchors | Freeze immediately at completion, before any subsequent padding step. |
| Router capture | Use the absolute logical step, once per batch. |
| Accounting | Charge every executed row exactly once, including abandoned prefixes and padding. |

The relevant implementation is [llb_gemma4_suffix_batch.h, lines 870–953](../eureka-minsky-omega/host/llb_gemma4_suffix_batch.h#L870).

### Terminal capture is the critical correctness constraint

The existing `g4_suffix_capture_lane_terminal` explicitly rejects late capture when the accepted length differs from the current batch step. Padding can overwrite `d_x` and `d_x_norm`.

That means the following sequence is mandatory.

1. The lane consumes its final accepted token.
2. The engine records its next token, RNG and monitor state.
3. The engine captures both hidden-state anchors immediately.
4. The lane permanently leaves the active mask before the next decode step.
5. Subsequent bursts preserve its frozen terminal record.

An initial EOG uses the parent anchor and produces no promotable transactional tape.

The unbounded-ring promotion predicate must remain

\[
\text{accepted}=\text{written[lane]}=\text{complete tape length}>0.
\]

Retrospective prefix truncation remains forbidden. The sliding-window ring may have overwritten KV needed for an earlier prefix.

See [terminal capture and promotion](../eureka-minsky-omega/host/llb_gemma4_suffix_batch.h#L1487).

### CUDA Graph resets

The current suffix graph is cached per width. Its invalidation keys include fold configuration, exact mode, monitoring and unbounded-SWA configuration. Lane-policy updates and the live mask are already passed through device memory.

See [graph selection and replay](../eureka-minsky-omega/host/llb_gemma4_suffix_batch.h#L1350).

Therefore, assuming stable allocations and unchanged graph keys,

\[
\Delta\text{graph resets}_{\text{chunking}}=0.
\]

That is a design invariant deduced from the existing invalidation conditions. A live V2.2 run must still demonstrate it.

The implementation must also distinguish a new width's first graph capture from a graph reset. A router-log capture currently bypasses graph replay on the selected step. It must happen once at the original absolute `capture_rlog_step`, with the original active-lane mask, batch identifier and generation binding.

A resumable implementation that captures router logs at step four of every burst is incorrect.

The continuation regression suite should compare uninterrupted execution against split execution at boundaries around EOG, stop sequences, router capture, SWA wrap, budget exhaustion and staggered retirement. Require identical token tapes and continuation state for this output-neutral refactor, zero graph resets, reconciled meters and successful promotion or abort.

### Transactional safety

I independently inspected the four referenced durable commit artifacts. Each is 1,360 bytes. I checked record hashes, predecessor continuity, accepted-tape hashes, winning workspace contents and the corresponding 232-byte witness files.

| Task | Round | Winner | Accepted | Root position | Committed position |
|---|---:|---:|---:|---:|---:|
| TLV | 1 | L0 | 999 | 1,478 | 2,477 |
| Robin Hood | 1 | L0 | 615 | 2,022 | 2,637 |
| Robin Hood | 2 | L2 | 849 | 2,055 | 2,904 |
| HTTP | 1 | L0 | 1,534 | 1,110 | 2,644 |

Source — Omega `tx_commit_files`, `incumbent_history_summary` and attempt token IDs, checked against the [session artifact verifier](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L158).

The 16 ingested witnesses include unsuccessful compilations. They establish evidence ingestion across the attempted workspaces. Four became winning transaction artifacts.

For V2.2, CPU verification can overlap GPU generation safely if workers receive immutable copies of completed proposals. Only one session owner may issue continuation, abort or promotion commands.

At a decision boundary:

- Quiesce GPU work on that generation.
- Reject stale results by batch generation, base workspace, world epoch, request ID and lane.
- Commit the selected files, witness and complete token tape once.
- Preserve existing on-disk predecessor, root, lane, next-token and tape verification.
- Require `tx_verified=true` and the expected committed position in the promotion acknowledgment.
- Invalidate all outstanding sibling results.

The current engine correctly copies the last \(\min(\text{accepted},W)\) SWA rows even for lane zero. Nonzero lanes additionally require global KV installation.

A pre-publication abort restores the parent. A failed GPU installation after durable publication requires recovery from the published record. Preserve the existing poisoned-promotion behavior.

**Campaign W has a separate prerequisite.** The runner checks the clock before commit and again after publication. A commit can cross the deadline between those checks. The current late-credit rejection cannot undo durable publication.

See [run_code_arena.py, lines 743–815](omega/c7_code_arena/run_code_arena.py#L743).

Introduce deadline-aware admission, measured verification and transaction reserves, explicit publication timestamps and a fail-closed deadline-integrity check. Do not claim a guaranteed zero-late-publication contract from a host-side timestamp check alone.

## 2.6 Continuous lane refill — defer

Continuous refill is attractive when servicing independent requests. Here the whole batch derives its proposals from a shared, potentially changing workspace.

The current engine has a shared suffix cursor, fixed global KV stride, monotone retirement mask and one parent anchor. `g4_suffix_set_live_mask` explicitly rejects reactivating retired lanes.

Refill would require independent lane positions, generation identities, reusable KV ownership, routing-log lifetimes, transaction ancestry and protection of completed but still promotable lanes.

A successful ratchet would also render remaining proposals against the old workspace potentially stale.

**Decision:** defer continuous refill. Implement adaptive width first and resumable fixed-width batches second.

---

# 3. Failure mechanism II — Router perturbation and syntax damage

## 3.1 Exact lane-by-lane attribution

I classified every attempt into mutually exclusive outcomes. The final column is a subset of executable candidates.

The parser's unexpected-prose category includes stray protocol markers. I separated those from genuine natural-language prose.

| Arm and lane | Attempts | Length | SEARCH miss | Stray marker | Actual prose | Compile | Executable | Public pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat L0 | 49 | 14 | 20 | 1 | 0 | 2 | 12 | 3 |
| BoN L0 | 10 | 5 | 1 | 0 | 0 | 1 | 3 | 1 |
| BoN L1 | 10 | 6 | 1 | 0 | 0 | 0 | 3 | 2 |
| BoN L2 | 10 | 6 | 0 | 0 | 0 | 0 | 4 | 1 |
| BoN L3 | 10 | 5 | 1 | 0 | 0 | 0 | 4 | 2 |
| **Omega L0** | **11** | **5** | **0** | **1** | **0** | **2** | **3** | **1** |
| Omega L1 | 11 | 6 | 0 | 1 | 1 | 2 | 1 | 1 |
| Omega L2 | 11 | 6 | 1 | 1 | 0 | 0 | 3 | 1 |
| Omega L3 | 11 | 4 | 1 | 1 | 0 | 2 | 3 | 1 |

The Hadamard implementation assigns lane zero policy `-1` and lanes 1–3 the nonzero policies when alpha is enabled. Its magnitude is layer-weighted and applies throughout suffix generation.

Source — [llb_gemma4_suffix_batch.h, lines 750–799](../eureka-minsky-omega/host/llb_gemma4_suffix_batch.h#L750).

### Aggregate attribution

| Outcome | Omega unbiased L0 | Omega biased L1–3 | BoN L1–3 |
|---|---:|---:|---:|
| Attempts | 11 | 33 | 30 |
| Compilation errors | 2 | 4 | 0 |
| Unexpected prose/marker errors | 1 | 4 | 0 |
| Truncations | 5 | 16 | 17 |
| Executable candidates | 3 | 7 | 11 |
| Public-pass candidates | 1 | 3 | 5 |

The syntax evidence argues for removing default perturbation. The causal interpretation needs restraint.

- Two of Omega's six compilation failures occurred on unbiased lane zero.
- Four of five unexpected-prose rejections were malformed patch markers.
- Across first rounds alone, lanes 1–3 truncated **8/18 in both arms**.
- Those first-round lanes produced two public passes for Omega versus five for BoN.
- Lane-zero first-round token IDs matched exactly across five of six tasks. TLV had different prefill counts.
- Omega's total padding was 1.878× BoN's padding count and 1.539× its padding fraction.

The arms differ in ratcheting, subsequent prompts, number of attempts and stopping behavior. The receipts do not isolate alpha as the sole cause.

## 3.2 Actual failures

### `c11_algo_robin_hood_ht`

| Attempt | Length | Finding |
|---|---:|---|
| Omega R1 L0 | 615 | 5/6 public |
| Omega R1 L1 | 1,511 | Unused variable `dist`, rejected under `-Werror` |
| Omega R1 L2 | 1,333 | 5/6 public |
| Omega R1 L3 | 328 | 5/6 public |
| Omega R2 L0 | 945 | Redeclared `mask`, `idx`, `dist` |
| Omega R2 L1 | 2,338 | Genuine prose outside the patch |
| Omega R2 L2 | 849 | **6/6 public, 10/10 hidden** |
| Omega R2 L3 | 646 | Redeclared `mask`, `idx`, `dist` |

BoN L1 solved the task in its first round with 1,480 tokens.

Omega's own winner was a perturbed lane. Any recommendation to permanently remove Hadamard steering needs to account for that counterexample.

### `py_proto_http_chunked`

Omega R1:

- L0 produced the same 5/6 workspace as BoN L0.
- L1 emitted an unexpected `>>>>>>> END_FILE`.
- L2 exhausted 3,072 tokens.
- L3 emitted an unexpected `>>>>>>> REPLACE`.

Omega R2:

- L0, L1 and L2 exhausted 3,072 tokens.
- L2 emitted **425 occurrences** of `>>>>>>> REPLACE`.
- L3 produced another 5/6 candidate.

BoN L2 independently emitted **453 occurrences** of that marker, with zero router perturbation. BoN L3 achieved 6/6 public but only 8/10 hidden.

This is evidence of an output-protocol failure that survives removal of router bias.

### `multi_c11_kv_wal`

| Attempt | Finding |
|---|---|
| Omega R1 L0 | Same workspace as BoN R1 L0. Compiler diagnosed a `memcpy` destination-size error and `frame_start` declaration problems. |
| Omega R1 L1 | 3,072-token truncation |
| Omega R1 L2 | Second SEARCH operation missing in `wal.c` |
| Omega R1 L3 | Second SEARCH operation missing in `wal.c` |
| Omega R2 L0 | Stray `REPLACE` marker |
| Omega R2 L1 | `memcpy` size diagnostics and undeclared `klen` / `vlen` |
| Omega R2 L2 | Stray `REPLACE` marker |
| Omega R2 L3 | `memcpy` size diagnostics |

**Omega never produced one executable WAL candidate in eight attempts.**

A sophisticated coverage-aware search cannot rescue an execution cohort containing no runnable proposals.

## 3.3 Repulsive routing contributed no subsequent generation

One particularly important finding came from tracing actual control flow.

The sole Omega repulsive trigger occurred on HTTP. R1 improved the incumbent, so the trigger path was skipped. R2 generated a completed assertion failure on L3 and exhausted the remaining physical budget.

The repulsive policy update therefore had **zero subsequent decode rows** on which to operate.

There is also a concrete implementation defect.

[verifier.py, lines 253–271](omega/c7_code_arena/verifier.py#L253) reconstructs the public C11 `VerifyResult` without propagating `summary_found`. The field defaults to false. The repulsive eligibility predicate in [run_code_arena.py, lines 712–718](omega/c7_code_arena/run_code_arena.py#L712) requires that flag.

Consequently, the current C11 public verification path suppresses otherwise eligible repulsive updates.

Finally, decoding the first five HTTP token IDs confirms that the captured step belongs to the shared `FILE http_chunked` header across all four lanes.

We have no established causal relationship between those router logits and a later protocol assertion failure.

**Decision:** retire repulsive steering from the primary code policy. Retain it as an independently testable research mechanism.

## 3.4 Syntax-safe diversity

| Method | Assessment | Decision |
|---|---|---|
| Constant Hadamard bias | Perturbs syntax, copied source and implementation tokens throughout generation. | Remove from primary candidate. |
| First \(K_{\rm div}\) steps | Often targets file headers and SEARCH copying. Can still affect code emission. | Weak ablation. |
| Thought-only steering | Separates hypothesis generation from answer emission more cleanly. | Preferred future steering experiment. |
| Zero alpha plus stochastic sampling | Already supported, with independent per-lane RNG. | Primary baseline. |
| Per-lane temperatures | Existing batch handler accepts temperature arrays. | Cheap controlled ablation. |
| Top-p | Current sampler performs full-vocabulary temperature sampling. | Requires additional implementation. |
| Structured hypotheses | Gives lanes genuinely different engineering objectives. | Test after fixing candidate validity. |

The current `ses_sample_logits_f32` implementation is visible at [session lines 412–434](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L412).

The immediate experimental comparison already exists in [ARM_CONFIGS](omega/c7_code_arena/run_code_arena.py#L106).

- `a2_r_d3072` — unbiased sampling, ratchet, witnesses and durable transactions.
- `a2_h_d3072` — Hadamard steering with repulsion disabled.
- `arm2_omega_d3072` — complete current policy.

Run those matched-seed ablations before writing another routing mechanism.

If steering survives that comparison, constrain nonzero policies to thought generation. Switch the lane to policy `-1` before forwarding the closing delimiter, because its forward pass predicts the first answer token.

Even then, earlier steered thinking changes KV state. Zero bias during answer generation does not restore an identical unsteered distribution.

Structured lane prompts also require care. Current suffix batches start from a shared root. Distinct textual instructions require explicitly supported lane-specific prefixes or separately charged roots. They cannot appear for free.

---

# 4. Failure mechanism III — Parallel credit assignment and backtracking

## 4.1 The existing ratchet discards more evidence than necessary

The runner evaluates all lanes and ranks them by public success, number of passed tests and lowest lane index.

On an improving round, it records the accepted candidate and refreshes the workspace. On a failed round, its feedback message includes only `round_diag_msgs[0]`.

See [run_code_arena.py, lines 660–737](omega/c7_code_arena/run_code_arena.py#L660) and [lines 819–871](omega/c7_code_arena/run_code_arena.py#L819).

This is a genuine information bottleneck. We already paid for the other diagnostics.

The current attempt JSON also omits the successful verification path's individual diagnostic text, failure signature and per-test outcomes. It records aggregate counts. That prevents retrospective reconstruction of coverage diversity directly from these receipts.

## 4.2 WAL exposes the value of sequential repair

Flat's WAL trajectory was:

| Rounds | Outcome |
|---|---|
| 1–10 | SEARCH mismatch, including eight identical responses |
| 11 | `store.c` changes, 2/5 public, tied with starter |
| 12 | `wal.c` changes, 3/5 public |
| 13 | Combined repair, 5/5 public and 10/10 hidden |

The first eleven rounds did not improve the accepted workspace.

A particularly useful cross-arm finding is that **Flat R11 and BoN R1 L2 produced exactly the same `store.c` workspace**, digest prefix `4e8a110f`.

BoN subsequently produced 3/5 candidates. Omega produced none.

Comparing Flat's final files with R11 and R12 reveals related changes across both components. The final implementation also changed CRC coverage from 8 to 12 bytes and added an explicit seek after reopening the compacted log.

This demonstrates why blindly combining patches is unsafe. Individually reasonable edits can still require reconciliation and further verification.

It also shows why a tied 2/5 workspace might contain valuable partial work even when it fails a monotonic scalar ratchet.

## 4.3 HTTP exposes the limits of candidate diversity

Flat reached 5/6 in round two, spent fourteen rounds overall and repeated one identical failed response eight times.

Omega reached 5/6 in round one. Its only executable round-two response tied that score.

Both reconstructed Omega 5/6 workspaces remove the size line from the buffer before establishing that the complete chunk body is available. Reading the public byte-at-a-time test suggests a shared state-management failure.

That last conclusion is static analysis. The attempted isolated public-test replay was unavailable because the environment rejected the required execution approval. I cannot claim measured distinct test masks for these candidates.

Here, useful synthesis would identify the repeated implementation mistake and direct the next repair toward preserving parser state across calls.

## 4.4 Proposed Minsky Society-of-Mind loop

I would start with a deterministic, bounded host-side evidence ledger.

No additional model, no training and no uncharged inference.

Each completed candidate contributes:

| Evidence | Purpose |
|---|---|
| Base workspace digest and candidate digest | Prevent stale or duplicate credit |
| Changed files and symbols | Locate independent repair opportunities |
| Patch rejection class | Separate grammar failures from algorithmic failures |
| Compiler diagnostic and source location | Identify structural mistakes |
| Public test pass/fail mask | Identify complementary coverage |
| Failure signature | Detect repeated misconceptions |
| Compact changed hunk | Preserve a useful implementation detail |
| Witness and transaction identity | Maintain auditable ancestry |

The public verifier already processes the driver's output. Extend it to preserve authoritative per-test results. Missing or incomplete summaries must produce unknown coverage, never an inferred pass.

### Synthesis rule

At the end of a round:

1. Deduplicate workspace digests and normalized failure signatures.
2. Identify public tests fixed by each executable sibling.
3. Identify tests regressed relative to the incumbent.
4. Retain distinct compiler and patch failures separately from assertion failures.
5. Produce one bounded feedback turn organized around the outstanding repair.
6. Submit any synthesized implementation to the existing strict parser and complete public verifier.

An illustrative feedback turn could look like this:

> The current workspace passes three of five public tests. One rejected proposal improved deletion handling in `store.c`. Another repaired recovery in `wal.c` but introduced a compilation error. Preserve the accepted recovery behavior. Address the remaining deletion failure with a minimal edit. Use the current workspace as the SEARCH source.

This is an example of the proposed format, not a verbatim observed diagnostic.

The model should receive credible evidence about what worked and what failed. It should never receive a claim that the union of passing test subsets constitutes a verified solution.

For fairness, charge every generated synthesis token. Record feedback prefill separately under T, as A2 does today, and include it in W elapsed time. A fixed prefill allowance or secondary total-work analysis would prevent excessively long feedback from becoming an unreported advantage.

## 4.5 Pareto retention before `PUSH/POP`

Define \(S_i\) as the set of public tests passed by candidate \(i\).

A candidate whose coverage strictly contains another candidate's coverage deserves priority, assuming comparable execution integrity.

When

\[
S_A\not\subseteq S_B
\quad\text{and}\quad
S_B\not\subseteq S_A,
\]

the two workspaces are incomparable. A scalar pass count can erase that distinction.

My initial design retains:

- One authoritative incumbent.
- One alternative host-side workspace with genuinely complementary coverage.
- A compact ledger of failed, duplicated and regressive proposals.

Revisit the alternative only after a preregistered stagnation condition. Re-prefill its files, bind a fresh transaction segment and preserve the global best verified solution separately.

I would avoid native nested stack search in V2.2.

The current `GENERATE_BATCH` explicitly requires `minsky_depth == 0`. The suffix geometry validator independently imposes the same restriction. `PUSH` and `POP` reject open batches.

See [session lines 995–1050](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L995), [session line 1215](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L1215) and [suffix geometry](../eureka-minsky-omega/host/llb_gemma4_suffix_batch.h#L870).

Supporting nested search requires coordinating model state with files, evidence, transaction epochs and durable history. The current Minsky snapshots alone cannot roll back that entire world safely.

**Establish measurable value from retaining a second workspace before extending the engine's snapshot semantics.**

---

# 5. Failure mechanism IV — Reasoning spillover and generalization

## 5.1 Regex and F16 are different failures

The shorthand “8/8 truncations” is correct for each task in each parallel arm.

| Task | Flat | BoN | Omega |
|---|---:|---:|---:|
| Regex NFA | 7/8 | 8/8 | 8/8 |
| F16 RTNE | 6/9 | 8/8 | 8/8 |

Together, these tasks consumed **49,152 Omega rows, 42.02% of the entire campaign, with zero padding and zero incumbent improvement**.

No lockstep scheduler optimization can directly recover those rows while preserving the same generations.

I decoded the stored token IDs against the actual GGUF vocabulary. I matched the token pieces to recorded attempt text and attributed each token by its first byte to SEARCH-shaped spans, replacement comment lines and other regions.

The comment measure counts replacement lines beginning with `#` or `//` after indentation. It excludes inline commentary and is therefore a deliberately narrow proxy.

| Omega output region | Regex NFA | F16 RTNE |
|---|---:|---:|
| Total tokens | 24,576 | 24,576 |
| SEARCH-shaped copying | 7,260 | 7,148 |
| Fraction spent copying | 29.54% | 29.09% |
| Replacement comment-line tokens | 3,582 | 12,035 |
| Fraction on comment lines | 14.58% | 48.97% |
| Remaining tokens | 13,734 | 5,393 |

A few concrete examples illustrate the distinction.

- Regex R2 L0 spent 1,886 tokens on replacement comment lines.
- Regex R2 L2 spent only 75 such tokens and still truncated.
- Regex R2 L0 and L1 began with `FULL_FILE` before emitting SEARCH syntax.
- Regex R2 L3 emitted 71 `REPLACE` markers.
- F16 R1 L0 spent 1,926 tokens on replacement comment lines.
- F16 R1 L2 emitted 102 `REPLACE` markers.

The actual text includes repeated reconsideration of parser structure, anchor handling, exponent arithmetic and rounding logic.

**F16 has a substantial visible reasoning-spillover problem. Regex also has a large representation and implementation-length problem.**

A single thinking-budget adjustment is unlikely to address both completely.

## 5.2 The current prompt explicitly closes thought

Both initial and feedback prompts end with:

```text
<|turn>model
<|channel>thought
<channel|>
```

See [run_code_arena.py, lines 115–172](omega/c7_code_arena/run_code_arena.py#L115).

The live serial client additionally sends `think=False`. The batch client submits temperatures and stop sequences without native thought stages.

See [c6_arena/run.py, lines 196–246](omega/c6_arena/run.py#L196).

The model is being asked to start directly in answer mode. Source-code comments provide a syntactically plausible location in which planning can continue.

That is a plausible mechanism, backed by visible output. The receipts cannot establish that closing the thought channel caused the behavior.

## 5.3 Fix representation first

The registered A2 investigation already identified approximate reference lengths of 2,212 tokens for regex in `FULL_FILE` format versus 3,138 using SEARCH/REPLACE.

The 3,072-token horizon is consequently poorly matched to a full regex rewrite expressed through SEARCH/REPLACE.

My first experiment would introduce a common deterministic formatting policy across all three arms.

- Present exactly one patch grammar per request.
- Prefer `FULL_FILE` when a compact file requires a substantial rewrite.
- Prefer surgical SEARCH/REPLACE for localized edits in larger workspaces.
- Require the model to omit explanatory commentary from newly generated code.
- Detect repeated protocol markers and reject irrecoverably malformed streams early, with all executed rows charged.
- Preserve the existing strict parser.

The selection rule must depend only on observable public workspace and request properties. No task-specific choice informed by reference fixes or hidden results.

This targets both the 14,408 SEARCH-shaped tokens across the two Omega tasks and the malformed mixed-format responses.

## 5.4 Native bounded thinking — worthwhile as an ablation

The serial implementation is closer to supporting this than it initially appears.

[gemma4_minsky_session.c, lines 745–955](../eureka-minsky-omega/tests/gemma4_minsky_session.c#L745) already supports `max_think_tokens`, thought detection, staged generation and forced suffixes.

However, there are two important semantics to address.

1. Without a forced suffix, exhausting the thought stage without seeing the natural close can terminate generation without producing an answer.
2. The existing forced-suffix path uses prefill. Its inserted tokens do not have identical decode-row and returned-tape semantics to naturally generated tokens.

Reusing that behavior directly would compromise matched-budget accounting.

### Proposed common contract

Use an open thought channel for all three arms and introduce independent per-lane phases.

| Phase | Behavior |
|---|---|
| Thought | Generate until natural close or the declared thought cap. |
| Transition | Consume exactly one natural or forced closing delimiter as a charged token. |
| Answer | Generate only the patch with the remaining horizon. |
| Terminal | Preserve the complete tape, RNG, next token and anchors. |

Begin with an experimental maximum of 256 thought tokens, subject to preregistration.

At \(D=3072\), a lane using the entire thought allowance would retain

\[
3072-256-1=2815
\]

answer-token positions.

On natural early closure, the unused allowance returns to the answer.

The batch handler must support different lane phases simultaneously. Thought tokens must remain in the actual token tape and KV state. Only answer text goes to the patch parser. The `\nEND` stop sequence must be restricted to answer mode.

The common experimental comparison should be:

| Condition | Purpose |
|---|---|
| Closed thought, compact grammar | Establish the representation improvement. |
| Bounded thought, compact grammar | Isolate whether planning improves executable and semantic yield. |
| Bounded thought with thought-only steering | Isolate the additional value of router diversity. |

All three arms should receive the same thought policy within a comparison condition.

Allowing unrestricted thinking is a poor first experiment. The existing failure is already excessive generation without complete patches.

I cannot conclude that bounded thinking will solve regex or F16. Its success condition is more completed, correct implementations per physical-row and wall-time budget.

## 5.5 TLV exposes a separate generalization problem

All three arms independently reached 6/6 public and 9/10 hidden.

The recorded hidden diagnostic identifies the empty-container depth boundary.

Inspection of all three final `tlv.c` implementations shows the same structural decision:

```c
if (depth >= TLV_MAX_DEPTH) {
    ...
}

while (off < limit) {
    ...
}
```

The public specification restricts the depth of actual child records. An empty child slice contains no child record, but the recursive entry guard rejects it immediately.

This is a correlated semantic error across all three winning workspaces.

More sampling alone may reproduce the same interpretation repeatedly.

I would evaluate a **uniform specification-review step** after a public pass, within the existing budget. It should challenge boundary conditions, empty inputs, equality cases, specification qualifiers and state transitions using only the visible contract.

No hidden diagnostic, hidden test or task-specific correction should enter the search prompt. The exposed result belongs solely in this forensic analysis.

There is a further hygiene issue worth resolving before promotion. [tasks_all.py, lines 52–69](omega/c7_code_arena/tasks_all.py#L52) constructs full task objects before stripping hidden and reference fields. The returned public objects are stripped, but the loader does not provide literal physical isolation from hidden material in the search process.

I would separate the public manifest from the offline grading payload before making a strong isolation claim.

---

# 6. Recommended V2.2 architecture

## Upgrade 1 — Make unbiased transactional refinement the candidate

**Keep:** independent stochastic lanes, public verification, workspace ratcheting, 232-byte witnesses, durable 2PC and ring promotion.

**Disable by default:** Hadamard steering, repulsive updates and their router-log capture.

The existing `a2_r_d3072` configuration already implements the core experimental contrast.

Expected value comes from preserving syntax and reducing unnecessary divergence. The current receipt contains no evidence that repulsive routing influenced subsequent generation.

## Upgrade 2 — Recover the answer-token budget

Implement one grammar per request and remove explanatory commentary instructions from the generation surface.

Measure compact formatting independently before adding bounded thinking.

The primary evidence is the 49,152 rows spent on regex and F16 without improvement. This is the largest concentrated failure in the canary.

## Upgrade 3 — Purchase more feedback rounds

Implement adaptive width at transaction boundaries before modifying the CUDA execution path.

Then introduce `CONTINUE_BATCH` with a complete generation state, terminal-only verification and public-pass early exit.

The proposed mixed-width sequence permits four full-length feedback rounds within the same maximum physical budget that currently permits two.

Defer aggressive partial stopping until its lost-solution rate is measured.

## Upgrade 4 — Preserve distinct verified information

Extend verification receipts with test-level outcomes, normalized diagnostics and changed-symbol information.

Start with deterministic feedback synthesis and one alternate host workspace.

The immediate objective is to prevent eight identical failed repairs from consuming most of a task's budget, as observed on both Flat WAL and HTTP.

### What I would cut from V2.2

| Proposed feature | Decision | Evidence |
|---|---|---|
| Continuous lane refill | Defer | Requires replacement of shared cursor and monotone-retirement assumptions. |
| Nested GPU branch-stack search | Defer | Existing suffix batch requires zero stack depth. |
| Permanent per-token router steering | Disable by default | Four biased compile failures and four biased prose/marker errors across 33 attempts. |
| Repulsive routing | Research only | One trigger and zero subsequent generation rows in A2. |
| Dedicated learned synthesis model | Cut | Current verified evidence is already discarded before feedback. |
| Heavy asynchronous verification infrastructure | Defer | Omega spent only 0.850681 s in verification across 632.844670 s total. |

That last number is especially important. The maximum direct gain from hiding the observed verification time is about **0.13%** of Omega's task wall time. The real value of asynchronous verification is enabling earlier termination decisions.

---

# 7. Experimental contract for a decisive win

The current [Amendment A2](omega/prereg/2026-12-27-c7-code-arena.md) already defines the primary statistical machinery. Preserve it and freeze any changed policy in a dated, rehashed amendment before further scored runs.

| Requirement | Campaign T | Campaign W |
|---|---|---|
| Primary budget | 24,576 physical decode rows/task | 150.0 s/task |
| Weight changes | None | None |
| Hidden feedback | None | None |
| Controls | Flat and BoN | Flat and BoN |
| Sampling and grammar | Matched within condition | Matched within condition |
| Integrity | Complete meter and TX reconciliation | Same, plus deadline integrity |

The registered `PASS_POWER` requires, against both controls in both campaigns:

- At least three net paired solve wins.
- Paired solve-difference CI90 lower bound above zero.
- One-sided exact McNemar \(p\leq0.05\).
- Hidden-grounded gain difference CI90 lower bound of at least 0.05.

The gain metric caps normalized public improvement at the effective hidden pass fraction, preventing public-only progress from receiving full credit.

The exact McNemar requirement is more demanding than the nominal three-win floor.

| Paired wins–losses | One-sided exact p |
|---|---:|
| 3–0 | 0.1250 |
| 4–0 | 0.0625 |
| 5–0 | 0.03125 |
| 6–1 | 0.0625 |
| 7–1 | 0.03516 |

Method — exact upper binomial tail over discordant pairs, matching [judge_code.py, lines 96–104](omega/c7_code_arena/judge_code.py#L96).

**Five uncontested additional solves are the minimum needed to meet that significance predicate.** The confidence bounds and gain requirement must independently pass.

### Stronger V2.2 claim

The user's objective additionally requires a wall-clock advantage. `PASS_POWER` alone does not establish that.

I recommend preregistering paired time superiority alongside the existing power gate:

- Under T, compare total task seconds per hidden-confirmed solve.
- Under W, compare restricted mean time to confirmed solution, censoring unsuccessful tasks at 150 seconds.
- Require the paired ratio's CI90 upper bound below 1 against both controls.
- Report the stronger existing 0.75 efficiency threshold separately.

Use the existing 4,000-resample paired bootstrap with seed 20261016, plus domain-cluster sensitivity. Preserve the full 24-task registered evaluation and report the 18 unexposed tasks independently. A claim of generalization should stand on that unexposed cohort.

These additional time criteria are proposed V2.2 gates, not retrospective judgments on A2.

This follows [Verdict Gates v2](../../agent-lib/entries/verdict-gates-v2.md), the [Tolerance Doctrine](../../agent-lib/TOLERANCE-DOCTRINE.md) and the [ELPIS-MARGINS practice](../../lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md). Exact continuation equivalence is appropriate for the output-neutral chunking refactor. Search-policy changes need paired quality and performance evidence.

---

# 8. Five hard Socratic questions for Pass 2

### 1. What exactly does router perturbation contribute that independent stochastic sampling cannot?

If `a2_r_d3072` achieves better executable yield, solve rate and elapsed time than both steering configurations, are we prepared to remove the Agency Bank from the primary code-search policy?

The architecture should earn its complexity on the target task.

### 2. Why are we assuming that the fastest completed lane deserves the remaining compute budget?

BoN's only Robin Hood solution was its slowest lane. The other three completed before token 642.

What measurable evidence would justify killing that lane before token 1,480, especially on tasks whose correct repairs require larger implementations?

### 3. Are we actually producing complementary intelligence across lanes?

On Omega WAL, none of the eight candidates reached executable testing. On HTTP, both executable candidates appear to retain the same failure mechanism.

Before building a Society-of-Mind synthesis engine, what fraction of rounds contain two executable candidates with genuinely incomparable public coverage?

### 4. Will bounded thinking recover more answer capacity than it consumes?

F16 spent approximately 49% of its output on replacement comment lines. Regex spent approximately 15%, with another 30% on SEARCH-shaped copying.

Can 256 tokens of explicit planning improve both tasks sufficiently to justify reducing the answer horizon, or is compact output representation the dominant intervention?

### 5. What result would make us abandon Omega's current search formulation?

Suppose unbiased adaptive-width Omega with evidence sharing beats Flat on wall time, ties BoN on solves, and fails the matched-row superiority gate.

Would we classify it honestly as an efficient serving architecture with unresolved search advantages, or continue adding mechanisms without evidence that the search itself has improved?

The answer determines whether V2.2 remains a falsifiable experiment.

---

## SUMMARY

**My recommendation is to build V2.2 around verified iterative repair.**

The current receipts establish four priorities.

1. **Recover executable yield.** Omega spent 55.15% of physical rows on truncated patches and only 8.86% on executable proposals.
2. **Increase repair depth.** Mixed-width scheduling can double the number of full-length feedback rounds at the same physical-token ceiling.
3. **Preserve useful evidence.** Retain complementary public outcomes and distinct failure diagnostics before investing in nested branch search.
4. **Make continuation safe and selective.** Preserve graph caches, terminal anchors, exact token accounting and durable transaction binding. Avoid premature sacrifice of long, correct candidates.

The strongest first experiment is already available in the runner — **unbiased transactional Omega, followed by compact patch generation and adaptive width.**

The six-task data establish neither statistically significant solve superiority nor a Campaign W win. They do establish where the existing policy spends its budget.

I completed the receipt reconstruction, syntax-only compilation checks, transaction-artifact verification and fixed-trajectory scheduling calculations. The read-only environment rejected approval requests for a separate memo directory and an isolated public-test rerun, so the memo is delivered here and individual unrecorded test-mask conclusions remain unverified. No V2.2 implementation, GPU trial or preregistration modification was made.