# Astra — Minsky-9B Wave 3 architecture memo

**Recommendation to Antigravity:** Freeze the backbone and existing specialists. Prioritize semantic routing, physically reversible execution, and verified multi-turn recovery before adding another adapter.

## 1. Three architectural flaws and surgical fixes

| Flaw | Evidence | Engineering fix |
|---|---|---|
| **The router is lexical.** | `minsky_vector_graph_runtime.py:132–165,216–272` hashes both prototypes and queries. Missing datasets silently leave seed prototypes active. | Replace both embedding calls with frozen hidden-state extraction. Package precomputed prototypes with the runtime and fail initialization on incomplete coverage. |
| **Arm 3 simulates rollback through reprompting.** | `modal_e_exec_recover_train_and_gate.py:192–218` constructs another prompt and calls `generate()`. Even v2 retains a 2,400-character suffix. | Implement physical KV/GDN snapshots, persistent artifact handles, and incremental repair. Preserve complete executable artifacts outside context. |
| **Wave 3 destroys trajectory supervision.** | `grab_wave3_real_corpora.py:94–156` selects one final assistant response. The trainer at `:455–467` supervises its entire response, including reasoning. | Emit every verified decision transition, retain structured tool calls, and supervise action spans exclusively. |

**Critical receipt finding:** I joined all Blind48 records by ID in `modal_step3_v1_train_and_gate_receipt.json → arms.*.records`.

- Arms 2 and 3 disagree on first-attempt correctness for **6/48** IDs, despite identical aggregate p@1.
- Among **17 jointly retried IDs**, Flat recovered **5**, Minsky **0**. Minsky consumed **153,040 vs 110,458** generated tokens.
- Across all Arm 3 retries, **15/19** ended with missing executable code or assertion scripts.
- SciTerm scored **16/16 without retry** in both arms. It has yet to demonstrate rollback effectiveness.

Truncation is a credible contributor. First-attempt variation and final-action failures also require controlled isolation.

## 2. TRUE frozen Directional-Vector Router

**Implement `FrozenDirectionalEncoder` inside `minsky_vector_graph_runtime.py`.**

- Load immutable BF16 Qwen3.5-9B, adapters disabled, `eval()`, `torch.inference_mode()`, `use_cache=False`.
- Start with **decoder block 24** (zero-based index 23), capturing its residual output through a forward hook. Compare blocks 16/24/28 exclusively on disjoint development families.
- Encode the original task before specialist instructions. Mask padding, template tokens and benchmark identifiers.
- Pool contextual semantics and the final user-token representation together.

```python
u = cat([H[user_mask].float().mean(0), H[last_user].float()])
v = normalize(u - mu_train)
p[e,s] = normalize(mean(v_train[e,s], dim=0))
score[e] = max(dot(v, p[e,s]) for s in subskills[e])
```

Keep separate directions for physics, chemistry, biology, algorithmic coding, repository repair, terminal science, offline numerics, API workflows and factual retrieval.

Use training-only centering and balanced prototype populations. Optional closed-form ridge probe `W = (XᵀX + λI)⁻¹XᵀY` requires no backbone or adapter updates. Benchmark it against pure cosine routing separately.

**Route to the demonstrated winning execution policy.**

| Request | Destination | Receipt basis |
|---|---|---|
| GPQA-style reasoning | `E_stem_think` | Step 0 paired +28.79 pp |
| Interactive execution | `E_exec_recover` | Step 3 Arm 2 weighted 71.43% |
| Standalone competitive coding | **Stock + compact RET@4** | Step 0 hidden 82.5% vs `E_code` 67.5% |
| Factual retrieval | Calibrated Stock | Step 1 τ=95, 7.5844 modeled points |

Remove unconditional STEM diamond forks and lexical overrides at `:287–318`. Invoke a second expert only below a development-calibrated margin, subject to protocol and remaining budget.

**Clean router test:** Freeze encoder, prototypes, thresholds and SHA-256 manifests before shuffling GPQA198 + Blind48 + LCB40 + untouched Omni300. Exclude all four from prototype construction and calibration.

Require **>95% top-1 recall per class**: ≥189/198, 46/48, 39/40 and 286/300 respectively. Report confusion matrix, fallback rate, paraphrase/option-permutation robustness, routing cost and downstream accuracy against oracle routing. This is a proposed target.

## 3. Make physical rollback outperform Flat Retry

**Train the decision to recover, then measure the benefit of restoring state.**

1. Replace `_messages_to_minsky_sft()` with `iter_verified_transitions()`. Preserve `tool_calls`, arguments, call IDs, observations and actual stop decisions, including short actions currently filtered out.
2. Replay trajectories in isolated environments. Generate frozen-9B mistakes and verified minimal repair demonstrations. Pair running/completed, broken/correct and partial/complete artifact states.
3. Split by repository, underlying task and trajectory family before expansion. Decontaminate every turn and artifact, reject missing holdout-index coverage, and deduplicate equivalent tasks.
4. Replace character slicing with token-budgeted windows. Mask observations, failed actions, synthetic reasoning and automatic returns. Assert complete supervised action survival.
5. Connect Wave 3 output explicitly to the trainer at `:417`, which currently loads only `e_exec_recover_train.json`.

**Runtime control loop**

```text
PUSH(adapter, KV blocks, GDN recurrent/conv state, positions)
EXECUTE(action) → persist complete artifact, logs, job state
VERIFY(public tests, schema, units, observable invariants)
PASS → STOP
FAIL → POP → RET(handle, error, failing location, artifact hash)
PATCH(minimal diff) → reverify → submit
```

- Bash/SWE: retrieve failing functions and apply patches against immutable artifact versions.
- Science: poll existing jobs, reopen completed files, independently recompute suspect quantities.
- TMS `:59–93`: default claims to unverified, reject missing dependencies and invalidate stale descendants when artifact hashes change.
- Preserve the best verified candidate. Never overwrite it with an unchecked retry.

**Decisive experiment:** Generate Attempt 1 once per ID and fork identical model/environment snapshots into Flat, compact-reprefill and physical-rollback arms. Match adapter, sampling seeds, tools, stopping policy and total budgets. Correct Arm 1's current compact-retry flag at `:573`.

Record generated tokens, uncached prefill, restored tokens, tool calls and latency separately. Require positive paired accuracy improvement **and** negative paired total-token delta, with confidence intervals excluding zero. Retain the plan's ≥4 pp promotion criterion and retention requirements.

## 4. Wave 3 execution checklist

Using the weights and protocols in `docs/AA_V5_ELITE_MINSKY_PLAN.md:8–26`:

- [ ] **Execution, 35%** — live disposable repositories, real persistent shells, 30-second command timeouts, background jobs, offline Python and independent numerical verification.
- [ ] **FrontierCode + AutomationBench, 20%** — multi-file patch testing, API state reconciliation, idempotency and recovery from interrupted operations.
- [ ] **Briefcase, 15%** — retain original spreadsheet inputs at `grab_wave3_real_corpora.py:259–282`. Generate actual `.xlsx` with `openpyxl`, recalculate through headless LibreOffice, reopen and validate formulas, totals and formatting. Add `.docx` workflows with `python-docx`, rendered-page inspection and independent content checks.
- [ ] **HLE-Diamond + GDP.pdf, 15%** — preserve native multimodal processing. Remove the zero-image restriction at trainer `:324,569` for the vision endpoint. Evaluate text/image subsets separately without tools, using the frozen vision tower and checking STEM-adapter compatibility.
- [ ] **Omniscience, 15%** — independently validate τ=95 under a recall floor. Keep abstention isolated from science and HLE.
- [ ] **Official comparison** — freeze the complete endpoint and run identical official protocols against both peers. Report every component, aggregate score, uncertainty and single-GPU cost.

**Illustrative score budget:** 40% weighted execution × 35 + 20% weighted transfer × 35 + 6 Omniscience points = **27 modeled points**, before HLE/GDP contributions. This establishes a measurable path past both supplied targets without assuming GPQA or LCB transfers directly.

## SUMMARY

The strongest immediate investment is **semantic routing → verified multi-turn transitions → physical rollback**. Step 1's 13 recoverable failures among 38 diagnostic tasks support prioritizing recovery. Step 3's Arm 2 lift remains promising at +10.71 pp, with a paired 90% CI of −0.89 to +22.32 pp. Neither >95% routing nor an official AA score above 25 has been demonstrated yet. The next experiment should establish both architectural attribution and real execution efficiency before scaling.