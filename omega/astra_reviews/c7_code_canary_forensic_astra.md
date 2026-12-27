# Astra — C7-CODE Amendment A1 postmortem

**The dominant failure is that promising generations never reach the verifier.** Across Campaign T, 144 of 169 attempts failed before verification. Omega spent 47,773 decode rows on truncated generations and 4,440 on synchronization padding.

There is also a provenance failure and a previously unrecognized correctness gap in Flat’s winning WAL implementation.

## 0. Scientific baseline

I inspected the graded receipts, their raw counterparts, the arena implementation, the preregistration, the judge and the V2.1 engine geometry. All analysis was read-only. No GPU operations, builds or file modifications.

### Campaign T — 16,384 physical rows per task

| Metric | Flat | BoN | Omega |
|---|---:|---:|---:|
| Public passes | 3/6 | 2/6 | 2/6 |
| **Hidden-confirmed solves** | **2/6** | **1/6** | **1/6** |
| Mean hidden-grounded gain | 0.483333 | 0.316667 | 0.316667 |
| Attempts | 53 | 56 | 60 |
| Applied patches | 11 | 8 | 6 |
| Compile errors | 2 | 3 | 2 |
| Physical rows | 69,936 | 75,580 | 82,816 |
| Useful tokens | 69,936 | 70,944 | 78,376 |
| Padding rows | 0 | 4,636 | 4,440 |
| Search wall time | 772.070 s | 431.823 s | 484.473 s |
| Physical rows per solve | 34,968 | 75,580 | 82,816 |

Sources: [Flat T](omega/receipts/c7-code/canary-6task-a1/arm0_flat_d1792_T.json), [BoN T](omega/receipts/c7-code/canary-6task-a1/arm1_bon_d1792_T.json), [Omega T](omega/receipts/c7-code/canary-6task-a1/arm2_omega_d1792_T.json).

The paired Omega-versus-Flat solve difference is −16.67 percentage points, with a 90% bootstrap interval of [−50, 0] percentage points and two-sided exact McNemar p = 1.0. Omega and BoN have identical solve sets.

Under [Verdict Gates v2](../../agent-lib/entries/verdict-gates-v2.md), that single-task difference is insufficient evidence for a policy kill.

**Provenance blocker.** I reproduced `INVALID` using the judge’s in-memory validation against the frozen bridge hash.

| Artifact | SHA-256 prefix |
|---|---|
| Preregistered C11 bridge | `890fcd941a5e` |
| Flat and BoN T | `45efc8982c94` |
| Omega T | `45e3e57748c2` |

The task manifest, hidden suite and preregistration hashes match. All physical, useful, padding and decode meters reconcile. The bridge mismatch independently prevents a formal verdict.

### Campaign W — 60 seconds per task

At the last inspection, only [Flat W](omega/receipts/c7-code/canary-6task-a1/arm0_flat_d1792_W.json) was available.

It solved **1/6**, Robin Hood, at 43.315028 seconds. It produced 26 attempts, including 13 colon rejections and nine truncations. Five tasks exceeded the nominal deadline. WAL consumed 76.199751 seconds and finished at 2/5 public, 7/10 hidden.

The [runner](omega/c7_code_arena/run_code_arena.py#L499) checks the deadline between generations and rejects late improvements. A generation already underway can continue beyond the deadline. This becomes especially important with longer horizons.

## 1. The `FILE:` colon tax

The prompt displays `=== FILE: <name> ===` but requests `FILE <name>`. The [parser](omega/c7_code_arena/patch_engine.py#L54) accepts only the latter. Copying the displayed header is a credible explanation, although the receipts cannot establish causality.

### Exact rejection accounting

| Campaign T | Flat | BoN | Omega | Total |
|---|---:|---:|---:|---:|
| Attempts | 53 | 56 | 60 | **169** |
| Applied | 11 | 8 | 6 | **25** |
| `FILE:` rejection | 16 | 13 | 17 | **46** |
| Truncation | 25 | 35 | 37 | **97** |
| Other parser rejection | 1 | 0 | 0 | **1** |

The remaining rejection was Flat’s unmatched SEARCH block in `rh_ht.c`.

**Exactly 46 completed attempts died at the colon. At most 42 could be recovered by correcting only that header.**

I found four additional visible defects in HTTP outputs already rejected for the colon.

- BoN, round 1 lane 0 and round 2 lane 2 — malformed `END_FILE` markers.
- Omega, rounds 1 and 2 lane 0 — stray `END_FILE` markers, with the second also searching for an absent `import re`.

That gives recovery upper bounds of **16 Flat, 11 BoN, 15 Omega**.

The actual recoverable count is unknown. The [receipt writer](omega/c7_code_arena/run_code_arena.py#L617) preserves only 200 leading and 120 trailing characters of rejected answers. Even the `_raw.json` files discard their middle. Consequently, no complete replay can establish how many would apply, compile or solve.

Another 53 truncated outputs began with `FILE:`. I counted those exclusively as truncations to avoid double-counting.

Flat W adds another 13 completed colon rejections, bringing the observed total across available campaigns to **59**.

### Did alpha 0.35 damage syntax?

| Omega T | Lane 0 | Lanes 1–3 |
|---|---:|---:|
| Attempts | 15 | 45 |
| Applied | 3 | 3 |
| Colon rejection | 4 | 13 |
| Other recorded parser errors | 0 | 0 |
| Truncation | 8 | 29 |
| Truncation rate | 53.33% | 64.44% |
| Compile errors | 1 | 1 |
| Colon errors among completed answers | 4/7 | 13/16 |

The perturbed lanes show an 11.11-point truncation disadvantage. But unperturbed BoN also shows a lane-position difference, with 8/14 truncations on lane 0 versus 27/42 on lanes 1–3, a 7.14-point gap.

More revealingly, in the first round, before any repulsive feedback, Omega’s perturbed lanes truncated **7/18**, compared with **9/18** for BoN’s corresponding lanes.

Omega selected lane 0 for both public passes. Only Robin Hood survived hidden grading. Lane 3 produced zero applied patches across 15 attempts.

**Verdict:** No independent syntax-fidelity penalty from alpha 0.35 has been established. There is a concerning completion and formatting imbalance, but the experiment confounds perturbation, lane-specific randomness, repulsion and feedback history. I would retain alpha as an experimental variable.

## 2. Horizon bottleneck

The recorded 97 truncations contain two distinct failure modes.

I reconstructed the executed horizon from each round’s physical-row increment divided by its batch width.

| Actual cutoff | Truncated attempts |
|---|---:|
| 1,792 | 66 |
| 1,089 | 1 |
| 735 | 4 |
| 512 | 24 |
| 256 | 2 |
| **Total** | **97** |

**31 of 97 truncations were shortened final rounds.** Raising the configured horizon alone cannot solve that problem.

### How much output space is actually necessary?

I independently counted tokens using the local Gemma-4 GGUF vocabulary and BPE merge metadata on CPU, following the [engine tokenizer](../eureka-minsky-omega-v21/host/llb_gemma4_fmt.h#L683). The implementation reproduced all four corresponding BoN prompt lengths exactly.

For each offline reference implementation, I encoded changed files in both supported patch formats, including terminators, and verified that the existing parser reconstructed the reference workspace.

These are offline feasibility measurements. No reference content was supplied to the model.

| Task | Full / shortened truncations | Reference `FULL_FILE` | Whole-source SEARCH/REPLACE |
|---|---:|---:|---:|
| Regex NFA | 25 / 9 | 2,212 | 3,138 |
| HTTP chunked | 9 / 9 | 1,072 | 1,481 |
| F16 RTNE | 25 / 9 | 1,103 | 1,943 |
| KV WAL | 7 / 4 | 3,917 | 6,743 |

### `py_algo_regex_nfa`

**34/34 attempts truncated.**

The starter uses backtracking. The requested implementation requires a parser, character classes, grouping, alternation, quantifiers, anchors and active-state simulation.

The surviving tails show generations still constructing quantifiers, transitions and recursive-descent parsers. Twelve outputs begin with `FULL_FILE` immediately followed by `<<<<<<< SEARCH`, mixing the two formats and copying existing source unnecessarily.

**Recommendation:** D = 3,072 for clean whole-file generation. D = 4,096 provides more room for verbose implementations.

Source: [tasks_py.py — regex](omega/c7_code_arena/tasks_py.py#L23).

### `py_proto_http_chunked`

**18/40 attempts truncated, 21 hit the colon, and the sole applied patch failed compilation.**

Flat completed 15 of 16 attempts. Its only truncation occurred at the remaining 735-token budget.

The parallel tails include repeated `>>>>>>> REPLACE` markers, restarts, trailer-parsing logic and attempts to switch patch formats midway.

This is predominantly a formatting and generation-control problem. A correct full-file implementation already fits comfortably inside 1,792 tokens.

**Recommendation:** Fix grammar first. A 3,072 ceiling is reasonable insurance.

Source: [tasks_py.py — HTTP](omega/c7_code_arena/tasks_py.py#L1723).

### `num_bit_f16_rtne`

**34/34 attempts truncated.**

Many tails contain lengthy derivations of subnormal scaling, alternative shift formulas and rounding arithmetic inside generated C comments. Some generations barely reach the second conversion function. Others repeat patch delimiters and restart.

The reference requires 1,103 tokens as a full file. Copying the entire starter into SEARCH raises that to 1,943 before any additional reasoning overhead.

**Recommendation:** D = 3,072 with clean full-file emission. Test 4,096 separately to establish whether additional reasoning produces completed implementations.

Source: [tasks_numbit.py](omega/c7_code_arena/tasks_numbit.py#L23).

### `multi_c11_kv_wal`

**11/37 attempts truncated.**

The tails show work spanning CRC coverage, torn-tail recovery, tombstone replay and compaction. A complete reference replacement costs 3,917 tokens. Flat already demonstrated that incremental edits can succeed at 1,792.

**Recommendation:** D = 4,096 for a whole-project attempt, with shorter incremental repairs preferred once progress exists.

Source: [tasks_multifile.py](omega/c7_code_arena/tasks_multifile.py#L22).

### What horizon genuinely unlocks these tasks?

**4,096 is the smallest proposed ceiling that accommodates all four measured reference full-file encodings.** The exact horizon needed by Gemma’s own unfinished generations remains unmeasured.

Regex and F16 together consumed **98,304 physical rows with zero padding and zero applied patches**. They are the clearest evidence that horizon and output representation deserve priority.

## 3. Round depth versus parallel width

### The WAL evidence

| Metric | Flat | BoN | Omega |
|---|---:|---:|---:|
| Rounds | 13 | 3 | 3 |
| Attempts | 13 | 12 | 12 |
| Distinct trajectories | 12 | 4 | 12 |
| Applied patches | 7 | 0 | 0 |
| Verified improvements | 3 | 0 | 0 |
| Physical rows | 15,756 | 16,384 | 16,384 |
| Useful tokens | 15,756 | 12,475 | 14,813 |
| Padding | 0 | 3,909 | 1,571 |
| Padding rate | 0% | 23.86% | 9.59% |
| Wall time | 201.630 s | 90.832 s | 101.668 s |
| Final public | 5/5 | 2/5 | 2/5 |
| Final hidden | 10/10 | 7/10 | 7/10 |

The exact executed parallel horizons were:

- **BoN:** 1,570 → 1,437 → 1,089.
- **Omega:** 1,569 → 1,792 → 735.

BoN never reached 1,792 on WAL despite suffering the larger padding tax.

Flat’s winning progression is especially instructive.

| Round | Generated rows | Cumulative rows | Public |
|---|---:|---:|---:|
| 0 | 0 | 0 | 2/5 |
| 10 | 344 | 12,049 | 2/5 |
| 11 | 1,520 | 13,569 | 3/5 |
| 12 | 1,024 | 14,593 | 4/5 |
| 13 | 1,163 | 15,756 | 5/5 |

The final three improvements cost **3,707 rows**. Even perfect removal of Omega’s 1,571 padding rows could fund only one comparable repair.

Omega produced twelve distinct WAL trajectories, yet none reached the verifier. Diversity alone delivered no usable progress.

### A subtle but serious finding about Flat’s solve

Flat’s [winning `wal.c`](omega/receipts/c7-code/canary-6task-a1/arm0_flat_d1792_T.json#L845) contains this calculation in both append and replay:

```c
uint32_t crc = wal_crc32(&h.op, 8, 0u);
```

The [published task contract](omega/c7_code_arena/tasks_multifile.py#L27) explicitly requires **12 metadata bytes**. Eight bytes cover `op`, padding and `klen`, omitting `vlen`.

Flat therefore earns the frozen 10/10 score while violating the specified wire format. Its writer and reader agree with each other, allowing the defect to survive the current tests.

Keep the recorded score unchanged. A future independently versioned suite should verify interoperability against an independent frame-format oracle.

### How to recover both compute efficiency and wall-clock performance

V2.1 solves SWA storage capacity. Its [generation loop](../eureka-minsky-omega-v21/tests/gemma4_minsky_session.c#L1316) still charges all B physical rows at every step, including finished lanes.

The required scheduler has three properties.

1. **Compact active lanes physically.** Remove finished lanes from subsequent GPU execution while preserving their logical identity, RNG, KV state, router policy and promotion metadata. Continue charging every row actually executed.
2. **Verify completed lanes immediately.** Overlap CPU verification with remaining generation. Commit verified improvements and cancel obsolete siblings under a deterministic selection rule.
3. **Reserve sequential repair capacity.** Treat four as maximum concurrency. Spend width on exploration and narrow the batch after verified progress or when the remaining budget cannot sustain another useful wide round.

The arithmetic makes fixed-width expansion dangerous.

| Geometry | Maximum round cost | Remaining T rows |
|---|---:|---:|
| 4 × 1,792 | 7,168 | 9,216 |
| 4 × 3,072 | 12,288 | 4,096 |
| 4 × 4,096 | 16,384 | **0** |

Campaign W is equally restrictive. Completing a full four-lane 3,072 burst in 60 seconds requires at least 204.8 physical rows/s. A 4,096 burst requires 273.07 rows/s. Omega’s observed end-to-end WAL rate was 161.15 rows/s.

A fixed 4 × 4,096 launch risks exhausting both campaigns before feedback can matter.

I would preserve the strict fixed-width control and test the adaptive scheduler as a separately identified policy. Apply the same physical compaction and verification scheduler to BoN so Omega must earn its advantage through verified refinement.

## 4. TLV — legitimate hidden test or ambiguity?

**Keep `h7_empty_container_depth7`. It measures legitimate specification generalization.**

The [contract](omega/c7_code_arena/tasks_c11.py#L3559) defines valid record depths as 0 through 7 and prohibits child records at depth 8.

The two fixtures exercise different cases.

| Fixture | Actual records | Expected result |
|---|---:|---|
| [Public depth test](omega/c7_code_arena/tasks_c11.py#L265) | Nine records, including one at depth 8 | `TLV_ERR_DEPTH` |
| [Hidden H7](omega/c7_code_arena/tasks_c11.py#L407) | Eight containers, last payload empty | `TLV_OK`, count 8 |

All three Campaign T final implementations perform the same check before examining whether the recursive slice contains any records:

```c
if (depth >= TLV_MAX_DEPTH) {
    return TLV_ERR_DEPTH;
}
```

They then recurse unconditionally for containers.

The eighth container is counted successfully. Its empty payload causes a recursive call at depth 8. The function rejects that empty invocation before discovering that there is no child record.

All three return exactly `rc=-4 cnt=8`, passing 6/6 public and 9/10 hidden. The hidden suite fails under both compiler configurations.

The error is confusing recursion depth with record depth. The [reference implementation](omega/c7_code_arena/tasks_c11.py#L143) correctly distinguishes them.

The broader experimental problem is that search terminates at the first complete public pass. Any remaining verified reasoning opportunity disappears at that point. Preserve the hidden fixture and keep its specific contents out of model feedback.

## 5. Via Negativa — four ranked surgical changes

| Rank | Change | Expected impact |
|---|---|---|
| **1** | Remove conflicting patch syntax | Highest-confidence improvement in verifier access. Up to 42 additional T attempts could become applicable. |
| **2** | Remove redundant source copying and raise the horizon | Largest potential solve-rate gain. Directly addresses the two tasks with 68/68 truncations. |
| **3** | Remove synchronization padding and preserve repair depth | Strongest route to equal-row efficiency and lower wall-clock latency. |
| **4** | Stop applying repulsion to formatting failures | Isolates whether Omega’s search policy contributes genuine semantic improvements. |

### 1. Unify the grammar

- Remove the colon from displayed source-file headers.
- Accept an optional colon in the patch header grammar.
- Clearly separate SEARCH/REPLACE and FULL_FILE examples.
- Preserve editable-file restrictions, unique SEARCH matching, termination, ambiguity and no-op checks.
- Save full candidate text, accepted token counts and base workspace identifiers for offline replay.

Apply identically to all arms. There is no task-specific hint.

### 2. Introduce bounded long generation

Use V2.1 with `--ctx 24576 --unbounded-swa 4 --fold`, retaining `--transactional` for Omega. Remove the incompatible A1 `--swa-cap 8192`.

Preregister 3,072 and 4,096 as calibration ceilings. Prefer concise surgical edits or complete files without duplicating the original source.

The current [runner](omega/c7_code_arena/run_code_arena.py#L92) registers configurations only through 2,048. Its context accounting also assumes 12,288. The [bridge](omega/c7_code_arena/c7_tx_bridge.py#L17) defaults to the older engine headers, whose transaction limit is 2,048 tokens. Point it at the [V2.1 headers](../eureka-minsky-omega-v21/host/llb_omega_tx.h#L60) and validate actual context and transaction capacity before launching.

### 3. Make width budget-aware

For Campaign T, my proposed preregistered policy reserves 4,096 of the existing 16,384 rows for sequential repair. This would accommodate the observed 3,707-row WAL improvement sequence in principle.

For Campaign W, admit work according to measured remaining time, overlap verification with generation and require completed verification and commit before the deadline.

Do not discount padding that the GPU actually executes. Measure physical savings after compaction.

### 4. Remove indiscriminate router feedback

Omega recorded:

- 13 repulsive triggers.
- Six accepted 232-byte witnesses.
- Two durable commits.
- Twelve repulsive triggers on tasks that produced **zero applicable patches**.

The [runner](omega/c7_code_arena/run_code_arena.py#L767) can compile repulsive bias from a rejected syntax or truncated generation. Four triggers occurred in terminal rounds with no subsequent generation to influence.

Restrict repulsion to externally verified public failures. Run matched-seed comparisons of alpha 0 and 0.35 with repulsion disabled, then enable verified-failure repulsion separately.

This provides causal evidence before changing or discarding the agency mechanism.

### The genuine PASS gate

Freeze a dated, hashed A2 amendment before the next experiment. Pin identical engine and bridge artifacts across arms, register the new arm names in the judge’s witness and transaction checks, and retain offline hidden grading.

There is an important discrepancy between the [preregistration](omega/prereg/2026-12-27-c7-code-arena.md#L67) and [implemented judge](omega/c7_code_arena/judge_code.py#L619).

| Gate | Preregistration | Implemented judge |
|---|---|---|
| Power | Positive solve **or** gain superiority | Strong solve **and** strong gain |
| Efficiency ratio upper CI90 | ≤ 0.75 | ≤ 0.90 |
| Solve non-inferiority lower CI90 | ≥ −0.05 | ≥ −0.01 |

I recommend satisfying both standards. For power, the implementation requires at least three net solves gained, positive paired solve CI90 lower bound, one-sided exact McNemar p ≤ 0.05 and hidden-grounded gain lower bound ≥ 0.05 against both controls in both campaigns.

Even with zero losses, that McNemar threshold requires **five paired wins**.

Retain the A1 budgets without post-hoc slack, following the [tolerance doctrine](../../agent-lib/TOLERANCE-DOCTRINE.md) and [ELPIS measured-margin practice](../../lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md).

## SUMMARY

- **46** Campaign T colon rejections, **at most 42** recoverable by header normalization alone.
- **97** truncations, including **31** artificially shortened final-round outputs.
- **98,304** rows consumed by regex and F16 without a single applicable patch.
- **No established independent alpha penalty.**
- **Flat’s WAL solve deserves its frozen score**, although its checksum violates the specification.
- **TLV H7 is legitimate.** Keep it hidden.
- **V2.1 needs grammar repair, longer effective horizons, adaptive width and verified-failure routing.**

The six-task evidence remains diagnostic. The most valuable next experiment is to increase the number of completed, independently verified repairs per physical row while preserving strict wall-clock accounting. No genuine `PASS_POWER` or `PASS_EFFICIENCY` has yet been demonstrated.
