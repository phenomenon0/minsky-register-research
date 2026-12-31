# Final Converged Minsky-Omega V2.2 Blueprint

**Socratic Pass 2 · 2026-12-30 · Architecture locked · A3 launch pending**

I accept the width counter-challenge. I withdraw the planned serial tail from Pass 1.

V2.2 will use **unbiased transactional refinement, four-lane exploration followed by two-lane repairs, resumable generation, compact representation and deterministic evidence sharing.**

Retain Engine V2.1’s unbounded SWA architecture. No new CUDA kernels are required.

## 1. Joint Campaign T + W width schedule

### Decision — `4 → 2 → 2 → 2 → …`

Omega opens with four independent proposals and uses pairs for subsequent repairs. Width one is exclusively a Campaign T remainder mechanism.

This preserves the opening exploration capacity of BoN while purchasing additional opportunities to incorporate verifier feedback.

### Exact budget comparison

Let \(v_B\) denote aggregate physical decode rows per second at width \(B\). For executed steps \(s_i\), including padded steps,

\[
R=\sum_i B_i s_i,\qquad
t=H+\sum_i\frac{B_i s_i}{v_{B_i}}
\]

Here \(H\) represents costs outside the measured rates.

Using the architect’s planning assumptions of 90, 145–160 and 185 rows/s at widths one, two and four respectively, with \(D=3,072\):

| Schedule | Full physical rows | Campaign T | Campaign W projected seconds |
|---|---:|---|---:|
| **4 → 2 → 2 → 2** | 30,720 | Three full rounds | 181.62–193.54 |
| **4 → 2 → 2** | 24,576 | Exact fit | **143.22–151.17** |
| 4 → 2 → 1 → 1 | 24,576 | Exact fit | 173.09–177.06 |
| 2 → 2 → 2 → 2 | 24,576 | Exact fit | 153.60–169.49 |

These are derived projections with zero additional overhead. Pass 1’s measured 89.51 and 184.84 physical rows/s already include task wall time. Width-two performance still requires live certification.

**The decisive correction:** replacing the final pair with two serial rounds costs

\[
6144\left(\frac1{90}-\frac1{v_2}\right)
=\mathbf{25.89\text{–}29.87\ seconds}.
\]

That is too expensive under W.

### Campaign T — exact admission rule

```python
R = 24576 - physical_decode_rows

if round_index == 0:
    B = 4
elif R >= 2048:
    B = 2
elif R >= 1024:
    B = 1
else:
    break

D = min(3072, R // B)
```

After prefill, apply the existing context-capacity check again. Require \(D\ge1024\) before starting a new round.

Three full rounds consume exactly:

\[
12,288+6,144+6,144=24,576.
\]

A fourth pair requires earlier savings of:

- **2,048 rows** for minimum admission.
- **6,144 rows** for full depth.

The previous WAL remainder of 1,888 rows therefore purchases one transactional proposal of depth 1,888.

I checked the remainder rule exhaustively across all 24,577 possible remaining-row values.

### Campaign W — exact admission rule

Keep width two after the opening round, independently of Campaign T’s row ceiling.

Three full rounds fit when:

\[
v_2\ge
\frac{12,288}{150-H-12,288/185}.
\]

At zero additional overhead, the break-even rate is **147.024 rows/s**.

| Width-two rate | Affordable third-round depth | Time remaining after three full rounds |
|---:|---:|---:|
| 145 rows/s | 2,987 | −1.166 s |
| 150 rows/s | 3,072 | 1.658 s |
| 160 rows/s | 3,072 | 6.778 s |

Uniform pairs remain the strongest rejected alternative. They permit three full rounds followed by a fourth of 1,659–2,784 tokens per lane under the same assumptions. They also provide earlier first feedback.

I select the four-lane opening because it matches BoN’s initial exploration and affords greater aggregate proposal capacity under W. The solve-rate advantage remains an experimental hypothesis.

**Deadline implementation:** preregister a synthetic calibration fixture. Measure conservative per-width generation rates \(u_B\) and a common verification, publication and cleanup reserve \(h\). Freeze those values before canary execution.

After prefill:

```python
remaining = deadline - time.monotonic()
D = min(3072, floor((remaining - h) * u_B / B))
D = min(D, (ctx_cap - root_pos) // B)

if D < 1024:
    break
```

Recheck the clock at every continuation boundary. Preserve the original logical horizon throughout an open batch.

---

## 2. Minimal V2.2 change list

**Estimated implementation budget: 850 production lines touched plus approximately 300 certification and regression-test lines.**

These are engineering estimates, excluding generated public-manifest data.

| Lines | File and functions | Locked change |
|---:|---|---|
| 210 | Engine `tests/gemma4_minsky_session.c` — `ses_handle_generate_batch`, new `ses_handle_continue_batch`, `ses_dispatch_line`, promotion, abort and reset handlers | Persistent generation state, 512-step yields, loop retirement and deadline checks |
| 60 | `omega/c6_arena/run.py` — `LiveSessionClient.generate_batch`, new `continue_batch`, `generate_serial`, `promote_lane` | Continuation protocol and strict response validation |
| 140 | `run_code_arena.py` — `ARM_CONFIGS`, `run_task_arm`, both prompt formatters, `_eval_lane_patch`. `patch_engine.py::parse_and_apply_patch` | Adaptive width, compact grammar, terminal verification and common guards |
| 100 | `verifier.py` — `VerifyResult`, `_parse_pass_and_diag`, both language runners, `verify_candidate` | Authoritative test masks and summary propagation |
| 95 | `run_code_arena.py` — new `update_ledger`, `select_alternate` | Deterministic negative memory and one alternate |
| 70 | `tasks_all.py` — `build_public_tasks`, new offline exporter. `run_code_arena.py::main` | Physical hidden-suite isolation |
| 85 | `c7_tx_bridge.py::commit_files`, `c7_tx_exports.c::llb_c7_omega_tx_commit_files`, engine `host/llb_omega_tx.h::llb_omega_tx_publish` | Deadline-aware durable publication |
| 90 | `judge_code.py` — arm registries, `_validate_arm_receipt`, `compare_pair`, `evaluate_dual_campaign` | A3 provenance, transaction replay and dual-cohort scoring |

### 2.1 Primary arm configuration

| Property | Flat | BoN | Omega V2.2 |
|---|---|---|---|
| Width | 1 | 4 | 4 → 2 → … |
| Workspace ratchet | Yes | No | Yes |
| Compact grammar | Yes | Yes | Yes |
| Loop protection | Yes | Yes | Yes |
| Public-pass exit | Yes | Yes | Yes |
| Multi-lane ledger | No | No | Yes |
| Alternate workspace | No | No | One |
| Witnesses and 2PC | No | No | Yes |
| Router alpha | 0 | 0 | 0 |
| Repulsion | Off | Off | Off |

Preserve temperature 0.7, matched seed derivation, independent stochastic sampling and the 3,072-token maximum horizon.

Omega inherits `a2_r_d3072`’s transactional configuration. Register its new arm identifier explicitly in both `DURABLE_TX_ARMS` and `WITNESS_232B_ARMS`.

### 2.2 `CONTINUE_BATCH` — minimum viable engine change

Use **512-step bursts**. Pass 1’s replay found identical public-pass row savings at 256 and 512, making 512 the simpler initial choice.

One logical batch owns:

- Immutable root, width, depth, generation ID and tape stride.
- Persistent RNG, sampled next tokens, text buffers, stop-string overlap and monitors.
- Monotone cursor, per-lane write counts and frozen terminal anchors.

A yield must never become `finish=length`.

Reuse `g4_suffix_set_live_mask` and `g4_suffix_capture_lane_terminal`. Capture terminal anchors before subsequent padding overwrites transient hidden states.

Maintain:

\[
\Delta\text{physical}
=B\Delta\text{steps}
=\Delta\text{useful}+\Delta\text{padding}.
\]

Charge abandoned prefixes and retired-lane padding exactly once.

**Only two search-policy exits are authorized.**

1. **Verified full public pass.** Verify newly completed lanes at each boundary. Select the lowest lane index among full passes within that boundary. Immediately stop generation and commit the winner where applicable.
2. **Individual pathological loop.** Retire a lane after six consecutive identical complete protocol-marker lines or four consecutive identical 32-token blocks. Preserve healthy siblings.

I replayed both loop detectors over the 133 recorded A2 T attempts. They identified the same four attempts, all parser failures.

Two qualifications matter. Repeated legal patch operations must remain admissible. Exact periodic repetition can theoretically occur in legitimate code, so record every retirement for false-positive analysis.

Mask retirement alone saves no physical rows while siblings continue.

The Robin Hood R2 counterfactual remains:

\[
4(2338-512\lceil849/512\rceil)
=\boxed{5,256\text{ rows saved}}.
\]

Require complete nonempty winning tape, matching write count, verified predecessor, root, workspace, witness, next token and `tx_verified=true`.

### 2.3 Representation and evidence ledger

Freeze the grammar using the **original starter workspace**.

```python
full_file = (
    len(task.starter_files) == 1
    and len(next(iter(task.starter_files.values())).splitlines()) <= 220
)
```

This selects exactly **12 FULL_FILE tasks and 12 SEARCH/REPLACE tasks** across the frozen suite.

Enforce the selected grammar in both prompts and parser. Add “No explanatory comments inside code.” Keep thought closed.

Fix the C public-verifier wrapper in [`verifier.py`](omega/c7_code_arena/verifier.py#L253) with:

```python
return dataclasses.replace(res, clang_asan_ok=res.ok)
```

This preserves `summary_found` and future evidence fields.

Instrument public-driver success increments in scratch copies using stable test ordinals. Use the loop index for table-driven drivers. Leave canonical driver strings unchanged.

Accept a coverage mask only when the driver provides a complete summary, expected denominator, consistent exit status, valid bits and matching population count. Treat malformed summaries, compilation failures, sanitizer failures and timeouts as unknown coverage.

**Omega ledger contract**

- Deduplicate rejected proposals by base digest and generated-text digest.
- Deduplicate applied failures by workspace digest and verified mask.
- Preserve repeat counts and normalized diagnostics.
- Render incumbent passed/failed test IDs and up to four distinct recent failures within a proposed 256-token feedback budget.
- Include explicit `Do NOT repeat these failed approaches` entries.

Retain one alternate when its passed-test set and the incumbent’s set each contain a distinct success. Rank alternatives by additional coverage, then total passes, then workspace digest.

After two stagnant rounds, revisit it once through fresh prefill and transaction rebinding. Promote only a descendant beating the global incumbent. Otherwise restore the incumbent.

### 2.4 P0-07 — physical hidden-test isolation

**Leave all four existing task-definition modules unchanged.**

The current [`build_public_tasks()`](omega/c7_code_arena/tasks_all.py#L66) constructs private objects before stripping them. That leaves hidden and reference strings resident in imported modules.

Replace this with a separate offline export.

1. Offline exporter calls `build_all_tasks()` and verifies both frozen digests.
2. Serialize an ordered allowlist of public fields, including `hidden_test_count`. Exclude hidden files, reference files and reference notes.
3. Start a fresh live search process loading only that projection. Restore empty private fields and tuple types.
4. Exclude private task modules, bytecode, previous grading receipts and hidden payloads from the search and public-verifier filesystem view.
5. Require `--skip-hidden-grade` during search. Run `--grade-only` in a separate offline process after sealing receipts.

I tested the proposed projection through a fresh isolated Python process with private-module opens blocked.

| Verified property | Result |
|---|---|
| Public records | 24 |
| Serialized projection | 201,363 bytes |
| Manifest SHA-256 | `f7ee99b39922be32aa6f167635a582bc0ddddab616cb3c3640498f32322738ce` |
| Hidden SHA-256 | `b9a8b83c1ff9c0770f9a134acd10fd72ab67577bbe1af5cae586ede9835905a7` |
| Private task modules imported by child | 0 |

This establishes format compatibility. Production isolation still requires certification.

### 2.5 Campaign W publication integrity

The durable transaction decision occurs at the no-replace `link()` inside `llb_omega_tx_publish`.

Carry the absolute monotonic deadline through the Python and C bridges. Check immediately before that decision. Record actual publication, directory synchronization and promotion acknowledgement times.

Roll back pre-publication expiry. Invalidate any run with late or uncertain durable publication and recover from the durable record if necessary.

A host-side pre-commit clock check cannot guarantee filesystem completion before the deadline.

### 2.6 Specification review — defer

**Exclude post-public-pass specification review from V2.2.**

TLV establishes a genuine correlated generalization failure. However, a review pass introduces three additional experimental variables:

- Compute reserved after apparent success.
- A second generation policy.
- A replacement rule between equally scoring public candidates.

It also conflicts with immediate public-pass termination.

Evaluate it separately after V2.2, uniformly across arms, using only visible specifications and a preregistered replacement rule.

Also defer bounded thought, thought-only steering, AST merging, continuous refill, nested GPU search and asynchronous verifier infrastructure.

---

## 3. Staged validation and Amendment A3 launch sequence

### Step 1 — Close the A2 diagnostic micro-check

I reconciled the available [A2 receipts](omega/receipts/c7-code/canary-6task-a2/) against raw and graded JSON, frozen provenance, physical meters and all four recorded Omega transaction tapes.

The newly available Flat W receipt records:

- One hidden-confirmed solve across six tasks.
- Four late rounds.
- **9,838 discarded physical rows.**
- **62.273316 seconds** of cumulative task-deadline overrun, calculated as the sum of positive wall-time excess above 150 seconds.

The `a2_r_d3072`, BoN W and Omega W receipts were absent at my last check. Their matched comparisons remain pending.

The steering decision is already bounded in Campaign T. Steered Omega solved one task, making its maximum possible net advantage over `a2_r_d3072` one solve. It cannot reach A2’s three-net-win floor even if the unsteered ablation solves nothing.

**Lock steering off for the primary V2.2 policy.** Complete the remaining diagnostic comparison and retain the research flags.

### Step 2 — Implement and certify

Extend `certify_v21_unbounded.py` and `test_c7_code_arena_e2e.py`.

Require the following before scored execution:

- Uninterrupted versus split-generation equivalence at widths 1, 2 and 4.
- Exact continuation coverage across stop boundaries, SWA wrap, retirement and every winner lane.
- Zero continuation-induced graph resets and meter discrepancies.
- Successful rollback and rejection of stale generations, wrong roots and mismatched tapes.
- All four GPU sanitizer tools clean.
- Public-driver adapter parity against original drivers.
- Negative tests for private imports, malformed masks, missing provenance and late publication.

Build exclusively under `/tmp` and acquire both house GPU locks.

Freeze the synthetic calibration method before measuring rates and reserves. Then issue a dated A3 amendment referencing the current A2 SHA-256:

`6b37ca7cb0f78002dd94be886e842645134e85de62f7e59cf629e5e589407103`

Pin the engine, bridge, arena, adapter, public projection, model, thresholds, schedules, seeds and both original dataset hashes.

### Step 3 — Six-task diagnostic canary

Run all three arms under both campaigns.

**Classification remains `CANARY_DIAGNOSTIC` exclusively.**

Measure executable yield, truncation, duplicate failures, coverage diversity, retirement false positives, achieved width-two throughput, overhead, deadline integrity and transaction correctness.

Seal raw search receipts before offline grading.

Any integrity failure blocks launch. Correct it, date and rehash the amendment, then repeat affected certification and diagnostic checks.

Do not tune against canary solve outcomes.

### Step 4 — Frozen 24-task showdown

Execute the complete matched trio under:

- **T:** 24,576 physical rows per task.
- **W:** 150.0 seconds per task.

Retain the A2 model, 24,576-token context, folding, temperature 0.7 and seed 20261227.

Seal all six full search receipts before hidden grading.

Validate the complete receipts first, then independently evaluate:

| Cohort | Interpretation |
|---|---|
| All 24 tasks | Registered full-suite performance |
| Strictly unexposed 18 | Generalization evidence |

Derive the second cohort from the same scored rows. Preserve original task indices, seeds and full manifest hashes.

Use the existing 4,000-resample paired bootstrap, seed 20261016, task-level CI90 for decisions, domain-cluster CI90 for sensitivity, exact McNemar, flip ledger and hidden-grounded gain.

### Final verdict contract

Preserve [Amendment A2 §7](omega/prereg/2026-12-27-c7-code-arena.md), [Verdict Gates v2](file:///home/omen/agent-lib/entries/verdict-gates-v2.md), the [Tolerance Doctrine](file:///home/omen/agent-lib/TOLERANCE-DOCTRINE.md) and [Elpis acceptance practice](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md).

Each `PASS_POWER` comparison requires:

- Net paired solve wins ≥ 3.
- Solve-difference CI90 lower bound > 0.
- One-sided exact McNemar \(p\le0.05\).
- Hidden-grounded gain CI90 lower bound ≥ 0.05.

Require both controls in both campaigns.

For A3, additionally require both cohorts to clear those gates before claiming generalization. This strengthens A2’s separate-cohort reporting requirement.

Preserve the existing invalidity, regression and efficiency predicates. A W advantage over Flat without separation from BoN earns `PASS_SILICON_ONLY` when its registered predicate holds. Otherwise report `UNRESOLVED` if no other gate applies.

## SUMMARY

**V2.2 architecture locked.**

- **Width:** 4 → 2 → 2 → …, with width one reserved for T remainders.
- **Generation:** 512-step resumable bursts, verified full-pass exit and individual pathological retirement.
- **Search:** Unbiased stochastic lanes, transactional ratchet, negative memory, authoritative masks and one alternate.
- **Representation:** One starter-selected grammar across all arms.
- **Deferred:** Specification review, bounded thinking, steering and additional GPU machinery.
- **Launch:** Complete A2 diagnostics, certify V2.2, freeze A3, run the six-task diagnostic, then score both the 24-task and unexposed 18-task cohorts.

The blueprint passed 34 in-memory numerical checks and an independent reader review of the scheduling calculations. No GPU trial or implementation change was performed.

Automatic approval review rejected saving the Pass 2 Markdown and claims register with `approval request failed`. The blueprint is therefore delivered inline, and the workspace’s Pass 2 placeholder remains empty.