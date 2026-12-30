# `HOLD_FIX_FIRST`

**Hold the V2.1 merge and scored Amendment A2 launch.** Report #2 can document the successful silicon experiments, provided it explicitly classifies certification as incomplete.

I reproduced a compiler-gate failure, a wrong-bridge configuration, a false `KILL_POLICY` verdict, and an efficiency verdict that violates the preregistered threshold.

| Decision | Verdict |
|---|---|
| V2.1 long-horizon silicon functionality | **PASS on measured cases** |
| V2.1 complete certification | **HOLD** |
| Report #2 as an interim experimental report | **CLEAR with qualifications** |
| A2 scored GPU trials | **HOLD** |

**Audit binding:** Engine `fa0ccd564b5db6bcd2c5c88d1322e135068a23fc`, lab `fbc8d20`, working-tree certifier SHA-256 `4c742fc007f9…`, silicon receipt `959d7a11a6d9…`, sanitizer receipt `0cc47c9a89fd…`.

The two receipt hashes reflect the latest files inspected during this audit.

## 1. Engine V2.1 silicon certification

### Confirmed measurements

| Test | Observed result |
|---|---:|
| Four-lane greedy parity | 4 × 1,040/1,040 |
| Winner 0 promotion | 209,715,200 B |
| Winner 2 promotion | 220,364,800 B |
| PUSH → 1,100 tokens → POP | 32/32 exact |
| ABORT after 2,048 steps | 0 B copied, 32/32 exact |
| Transactional D=4,096 | 16,384 physical rows |
| Physical throughput | 181.67 rows/s |
| Useful throughput | 168.67 tokens/s |
| Graph launches / resets | 4,095 / 0 |
| Memcheck | **PASS**, 805.742 s |
| Synccheck | **PASS**, 336.929 s |
| Initcheck | **OOM**, exit 1 |
| Racecheck | No result in inspected receipt |

I independently reconciled the copy arithmetic, token accounting, throughput and executable hash. Synccheck completed while this audit was underway.

Sources: [v21_rtx3090_cert.json:7–84](omega/receipts/v21-unbounded-swa/v21_rtx3090_cert.json#L7), [v21_sanitizer_cert.json:9–27](omega/receipts/v21-unbounded-swa/v21_sanitizer_cert.json#L9).

### P0-01 — Four-lane initcheck cannot replace eight-lane coverage

The existing smoke handler **cannot run successfully with `--unbounded-swa 4`**. It hardcodes `B=8` in both generation requests, and geometry validation rejects eight lanes against a four-lane allocation.

Furthermore, the actual attention kernels dispatch separately:

| Width | Executed kernel |
|---|---|
| B≤4 | `g4s_flash_decode_256_suffix_le4_unb` |
| B>4 | `g4s_flash_decode_256_suffix_gt4_unb` |

The short sanitizer smoke starts at position **63** and executes eight steps. It never crosses the 1,024-slot private SWA wrap.

- [gemma4_minsky_session.c:1994–1996,2037,2077–2084](../eureka-minsky-omega-v21/tests/gemma4_minsky_session.c#L1994)
- [llb_gemma4_suffix_batch.h:885–888,1072–1083](../eureka-minsky-omega-v21/host/llb_gemma4_suffix_batch.h#L1072)
- [certify_v21_unbounded.py:314–319](omega/c7_code_arena/certify_v21_unbounded.py#L314)

**Required closure:** Run a separate four-lane JSONL initcheck with actual wrap, retirement, abort and promotion. Preserve an independent eight-lane `gt4` gate.

I attempted a dual-lock, VRAM-conditional four-lane live sweep. Automatic approval rejected the command with `approval request failed`, without a more specific reason. Consequently, **four-lane initcheck remains experimentally unverified**.

### P1-01 — The mandatory stack-frame gate actually fails

I reproduced this using Clang 21, `-O2 -std=c11 -Werror -Wframe-larger-than=16384 -ffp-contract=off`.

```text
gemma4_minsky_session.c:2034:12: error:
stack frame size (47560) exceeds limit (16384)
in 'ses_run_smoke_batch'
```

The certified executable independently confirms the oversized frame through disassembly at `0x405daa`.

The cause includes `fill_ids[8192]` and `ids[2100]`. An in-memory compile experiment reusing `ids_scratch` for the former and heap-allocating the latter passed the same compiler gate.

[gemma4_minsky_session.c:2013,2025,2034–2042](../eureka-minsky-omega-v21/tests/gemma4_minsky_session.c#L2013) · [unbounded_swa_ring_spec.md:198–202](omega/astra_reviews/unbounded_swa_ring_spec.md#L198)

### P1-02 — Certification predicates remain weaker than advertised

| Gap | Exact location |
|---|---|
| Accepts abort horizons merely exceeding 1,024 | `certify_v21_unbounded.py:129–134` |
| Accepts D=4,096 winner lengths ≥2,048 | `certify_v21_unbounded.py:189–199,239–248` |
| Records PUSH burn length without enforcing 1,100 | `certify_v21_unbounded.py:106–113,157` |
| Supplies synthetic 10/10 witness results | `certify_v21_unbounded.py:211–218` |
| Permits missing certification stages in aggregate success | `certify_v21_unbounded.py:403–413` |
| Greedy serial oracle uses `g4_forward_chunk` | `gemma4_minsky_session.c:914–920` |

The measured horizons genuinely reached their targets. Future shortened executions could nevertheless earn the same success flag.

The [mandatory matrix, §6](omega/astra_reviews/unbounded_swa_ring_spec.md#L196) also remains incomplete, including poisoned unused slots, independent decode oracle, logical KV and logit comparisons, staggered retirement at 1,024/1,025, deep retirement, the 2,500-step abort checksum, and folded/unfolded graph configurations.

The 65,536-token recovery fixture additionally uses `fault_sigkill = 0` and samples every 257th row ([test_omega_tx_e2e.c:2452–2487](../eureka-minsky-omega-v21/tests/test_omega_tx_e2e.c#L2452)).

**Merge disposition:** The fast-forward ancestry check passes from `2256eff` to `fa0ccd5`. Certification remains the blocker.

## 2. Amendment A2 forensic fixes

| Applied fix | Audit verdict | Evidence |
|---|---|---|
| Optional colon grammar and clean prompt header | **PASS** | `patch_engine.py:54–55,142–157`, `run_code_arena.py:118–121` |
| Verified-failure-only repulsion | **PARTIAL** | `run_code_arena.py:622–660,765–772` |
| Dynamic context and 1,024-token minimum | **PARTIAL** | `run_code_arena.py:401–404,511–519,546–570` |
| Dual branch/history C capacity check | **PASS in V2.1 C path** | `c7_tx_exports.c:216–224` |

CPU parser probes confirmed all four intended header forms apply correctly, while double-colon forms fail.

## 3. A2 launch blockers

### P0-02 — The runner silently defaults to the wrong bridge

I loaded both existing shared libraries and queried their exported capacities.

| Bridge | SHA-256 prefix | Maximum branch |
|---|---|---:|
| Default unified | `9c07138ce1cc` | 2,048 |
| Certified V2.1 | `d902ae8d3633` | 16,384 |

The default configuration can reject a valid 3,072-token winning patch. Segment rotation cannot repair a branch exceeding its own capacity.

[c7_tx_bridge.py:18–22,43–47,265](omega/c7_code_arena/c7_tx_bridge.py#L18) · [run_code_arena.py:37–38,525–540](omega/c7_code_arena/run_code_arena.py#L525)

**Fix before launch:** Pin `LLB_UNIFIED_HOST_DIR=/home/omen/worktrees/eureka-minsky-omega-v21/host` before import for every runner and judge process. Fail closed against the certified session and bridge digests.

### P0-03 — Transaction verification accepts an unrelated logical position

**Yes, `session_v21 --transactional` accepts `initial_pos=0` despite a nonzero GPU root.**

The verifier computes the tape digest using the artifact's own `prev_pos`. It never compares that position with the active batch root or its predecessor's `next_pos`.

The passing smoke itself constructs a zero-position transaction against a nonzero root.

- [gemma4_minsky_session.c:294–315,2267,2310–2324](../eureka-minsky-omega-v21/tests/gemma4_minsky_session.c#L294)
- [run_code_arena.py:420–432,539–551,729–734](omega/c7_code_arena/run_code_arena.py#L420)

I also decoded the surviving A1 TLV commit referenced at [arm2_omega_d1792_T.json:43–58](omega/receipts/c7-code/canary-6task-a1/arm2_omega_d1792_T.json#L43). The GPU prefilled 1,478 tokens, while the integrity-checked transaction recorded `prev_pos=0`, `next_pos=982`.

**Required correction**

1. Initialize the coordinator after prefill using `cur_pos` and the returned `next_token`.
2. Rebind or explicitly segment after every full or incremental prefill that changes the GPU root.
3. Require `pred.next_pos == matched.prev_pos == batch.root_pos` and verify the promoted position.
4. Preserve predecessor linkage across segments.

The coordinator also synthesizes initial KV contents, and the bridge submits null KV rows. Describe this as durable workspace and token-tape verification until genuine GPU-state recovery is established.

[llb_omega_tx.h:2066–2085,2411–2417](../eureka-minsky-omega-v21/host/llb_omega_tx.h#L2066) · [c7_tx_exports.c:265–269](omega/c7_code_arena/c7_tx_exports.c#L265)

### P1-03 — Segment rotation uses the wrong capacity

`max_tokens` aliases the **16,384 branch capacity**. Cumulative history defaults to **65,536**, and `kv_len` already includes `initial_pos`.

The correct admission conditions are:

```python
cur_D <= tx_coord.branch_token_cap
tx_coord.kv_len + cur_D <= tx_coord.history_token_cap
```

Reject an oversized branch. Rotate for history exhaustion or explicit root rebinding. Do not add `initial_pos` twice.

With zero-based history under the proposed T budgets, Omega can accept at most 6,144 or 8,192 tokens respectively. Consequently, premature rotation is latent under the correct V2.1 bridge, although root rebinding remains essential.

[llb_omega_tx.h:60–63,1934–1938,2075](../eureka-minsky-omega-v21/host/llb_omega_tx.h#L60) · `c7_tx_exports.c:183–189` · `run_code_arena.py:525–544`.

### P0-04 — The judge can kill a perfect candidate

`judge_code.py:641` recognizes only `arm0_flat` and `arm0_flat_d512` as serial controls. It misclassifies `arm0_flat_d3072` as a matched-batch control.

I replayed the judge's synthetic ceiling fixture with all three arms solving 24/24, equal W costs, Flat consuming 3,072 rows and both parallel arms consuming 12,288.

| Serial arm label | Dual verdict |
|---|---|
| `arm0_flat` | `UNRESOLVED` |
| `arm0_flat_d3072` | **`KILL_POLICY`** |

Only the serial label changed.

The existing 13 self-test controls passed because the ceiling fixture uses the original arm names.

[judge_code.py:641–655,1091–1098](omega/c7_code_arena/judge_code.py#L641)

**Fix:** Derive width and serial status from frozen arm metadata. Add the exact D=3,072 ceiling regression test.

### P0-05 — Executable verdict thresholds contradict preregistration

| Criterion | Frozen preregistration | Implemented judge |
|---|---|---|
| Power | Solve **or** gain | Strong solve **and** gain |
| Efficiency upper CI90 | ≤0.75 | ≤0.90 |
| Solve non-inferiority | ≥−0.05 | ≥−0.01 |
| Silicon-only | Omega versus Flat in W | Can trigger from BoN versus Flat in either campaign |

I reproduced `PASS_EFFICIENCY` with identical 24/24 solves and exactly **20% savings** in both campaigns. The preregistration requires 25%.

[Preregistration:67–74](omega/prereg/2026-12-27-c7-code-arena.md#L67) · [judge_code.py:621–655,747–761,846–853](omega/c7_code_arena/judge_code.py#L621)

Freeze one executable rule before trials. I recommend retaining the stricter power requirements and the original 0.75 efficiency ceiling.

### P0-06 — Campaign W permits substantial overruns

The runner checks time between rounds. Omega can durably publish a transaction before checking whether it finished within budget.

This already happened. A1 Omega's Robin Hood task recorded **76.45639 seconds**, one durable transaction and zero credited improvements under W=60.

[arm2_omega_d1792_W.json:251–275](omega/receipts/c7-code/canary-6task-a1/arm2_omega_d1792_W.json#L251)

Across the six-task A1 W receipts, I counted late completion on **5/6 Flat, 5/6 BoN and 6/6 Omega**.

`run_code_arena.py:509–510,684–740` · `judge_code.py:440–459,613–621`.

Require deadline-aware generation, verification and publication. Preserve the last on-time incumbent and separately account for discarded work and actual resource consumption.

### P0-07 — Receipt validation does not establish experimental integrity

In-memory mutations of the existing Omega W receipt produced **zero validation errors** after independently removing STATS, substituting nonexistent commit paths, changing the seed, corrupting recorded padding, or setting wall time to 10,000 seconds.

The runner also loads hidden test payloads and reference files during search, contrary to the literal preregistration. I found no evidence they entered live prompts.

- `judge_code.py:205–221,294–300,431–438,476–493`
- `run_code_arena.py:920–930,969–987`
- `tasks_all.py:12–22,65–71`
- `2026-12-27-c7-code-arena.md:44–46`

Pin and validate actual session configuration, seed, budgets, model, bridge, source digests, complete meters and durable artifacts. Separate the public search registry from offline hidden grading.

## 4. Remaining fairness defects

| Severity | Finding | Required correction |
|---|---|---|
| P1 | BoN re-verifies the unchanged starter every round. `run_code_arena.py:410–413,521–523` | Cache the initial public result. |
| P1 | Flat assumes `finish="stop"` means EOG entered KV. The engine breaks before consuming it. `run_code_arena.py:165–167,682,776–795`, `gemma4_minsky_session.c:890–915` | Track consumed delimiters explicitly. |
| P1 | Full prefills lack a post-prefill geometry check. `run_code_arena.py:546–570`, `gemma4_minsky_session.c:1234–1243` | Enforce `root_pos + B × cur_D ≤ ctx_cap` after every prefill. |
| P1 | Judge summaries still print 4,096 rows and 30 seconds. `judge_code.py:879–883` | Render frozen A2 budgets dynamically. |
| P1 | Rejected candidates retain only head/tail text. `run_code_arena.py:627–631,671–676` | Preserve complete candidate text, token IDs, horizon and base workspace digest for replay. |

At D=3,072 and context 24,576, the maximum admissible root is **21,504 for Flat** and **12,288 for BoN/Omega**.

## 5. Exact Amendment A2 budget recommendation

### Campaign T

Using the requested 55 serial tokens/s assumption and measured 181.67 aggregate batch rows/s:

| T rows/task | Flat rounds | BoN/Omega rounds | Flat decode time | B4 decode time |
|---:|---|---|---:|---:|
| **24,576** | **8 full** | **2 full** | 446.84 s | 135.28 s |
| 32,768 | 10 + 2,048 tokens | 2 + 2,048 tokens/lane | 595.78 s | 180.37 s |
| 36,864 | 12 full | 3 full | 670.25 s | 202.92 s |

**Choose 24,576.** It provides eight full-horizon proposal opportunities per arm without a forced shortened tail when every generation reaches D.

If three complete parallel rounds are required, choose 36,864.

### Campaign W

One full serial round costs `3072 / 55 = 55.8545 s`. One full parallel round costs `12288 / 181.67 = 67.6391 s`.

| W/task | Flat full rounds | B4 full rounds | B4 time remaining after two |
|---:|---:|---:|---:|
| 90 s | 1 | 1 | −45.28 s |
| 120 s | 2 | 1 | −15.28 s |
| **150 s** | **2** | **2** | **+14.72 s** |

These are decode-only projections. EOS, verification, prefill, transaction costs and throughput variation change realized counts.

**Important rate discrepancy:** The A1 Flat T receipts imply 69,936 / 772.070 = **90.58 end-to-end rows/s** ([Report #1:26–30](omega/receipts/c7-code/canary-6task-a1/REPORT.md#L26)). The supplied 55 tok/s assumption needs independent V2.1 calibration on a non-arena prompt.

I also exercised the actual runner with a synthetic clock and full-length generations. W=120 launched three serial rounds and two parallel rounds, consuming 167.56 and 135.28 simulated seconds respectively. This confirms the deadline defect.

### Recommended frozen configuration

| Parameter | Flat | BoN | Omega |
|---|---:|---:|---:|
| B | 1 | 4 | 4 |
| D | 3,072 | 3,072 | 3,072 |
| Context | 24,576 | 24,576 | 24,576 |
| Unbounded SWA allocation | 4 | 4 | 4 |
| Temperature | 0.7 | 0.7 | 0.7 |
| Campaign T | 24,576 | 24,576 | 24,576 |
| Campaign W | 150 s | 150 s | 150 s |
| Fold | Yes | Yes | Yes |
| Transactional | No | No | Yes |

If restricted to the two proposed W budgets, choose **120 seconds** and explicitly characterize it as an equal-time experiment with limited parallel repair depth.

Apply the same 1,024-token minimum T remainder rule across all arms. Record unused rows, padding, realized horizons and completed verification counts. This follows the preregistration discipline and explicit-margin practice in [ELPIS-MARGINS.md:10–16,35–42](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md).

## 6. Hadamard and repulsive-censor disposition

**No independent coding handicap from α=0.35 has been established.** A1's pre-repulsion comparison showed 7/18 truncated perturbed Omega lanes versus 9/18 corresponding BoN lanes ([forensic audit:95–101](omega/astra_reviews/c7_code_canary_forensic_astra.md#L95)).

There are two remaining implementation concerns.

**P1 — Repulsion still accepts ambiguous failures.** CPU fault-injection probes confirmed that syntax rejection, ordinary truncation, compilation failure and timeout produce zero triggers. Sanitizer failures and missing driver summaries still produce triggers.

`run_code_arena.py:650–660,765–772` · `verifier.py:67–100,158–177,214–222`.

Require a completed public-test result with a valid denominator and an actual failed assertion. Track sanitizer findings separately.

**P1 — Step 4 samples the fifth input token.** This can represent patch boilerplate. The captured router logits precede the current layer's bias application, and repulsion replaces the selected policy slot persistently. That makes semantic credit assignment uncertain.

`gemma4_minsky_session.c:1330–1339` · `llb_gemma4_suffix_batch.h:831–865,1130–1148,1378`.

### Freeze these matched-seed ablations

| Omega variant | Alpha | Repulsion | Ratchet / witness / 2PC |
|---|---:|---|---|
| `a2_r_d3072` | 0.00 | Off | Enabled |
| `a2_h_d3072` | 0.35 | Off | Enabled |
| `arm2_omega_d3072` | 0.35 | Verified failures only | Enabled |

Keep `eta=4.0`, `max_abs=2.0`, capture step 4 and bank seed `0x51600727` fixed for the full-stack arm. Log actual trigger eligibility, policy changes and subsequent generations influenced.

The existing ablation definitions use D=256 (`run_code_arena.py:105–108`). They require explicit D=3,072 variants and corresponding judge registration.

Keep the six canaries diagnostic. Freeze the primary comparison before scoring, and report the remaining 18 previously unexposed tasks separately from the complete 24-task cohort.

## SUMMARY

**`HOLD_FIX_FIRST`**

1. **Engine:** Preserve the measured silicon wins. Close the stack-frame failure and outstanding sanitizer/oracle matrix before merge.
2. **Transactions:** Pin V2.1 everywhere, separate branch/history capacity, and bind every committed proposal to its actual GPU root.
3. **Methodology:** Repair the demonstrated false kill, reconcile verdict thresholds, enforce W deadlines and validate durable evidence.
4. **A2 budget:** Prefer **D=3,072, T=24,576, W=150 s**. Use W=120 if constrained to the proposed choices.
5. **Agency:** Retain α=0.35 as a preregistered experimental variable with the two clean ablations.

Both worktrees remain unchanged by this audit. No merge, commit or scored GPU trial was performed.