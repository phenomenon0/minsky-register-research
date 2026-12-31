# ASTRA CEILING 6.0 — Round 2B Pre-GPU Certification

**Decision — HOLD the integrated GPU launch. Approve standalone silicon Units 2A and 2B-2.**

The remediation closes substantial parts of Round 2. I independently reproduced remaining defects in transaction integrity, quality certification, session authorization, durable publication, and statistical classification.

**Execution discipline held throughout the audit — 0 GPU calls, 0 GPU locks, 0 file modifications.**

## 1. Provenance and verification scope

All three requested branches were clean and matched their pinned revisions.

| Artifact | Independently verified SHA-256 or commit | Result |
|---|---|---|
| C6-TX | `5f24cccc713b471de0651d2b9458646321d7935b` | MATCH |
| C6-SILICON | `577aa982b6ab8fa5a54a2bc8cde2f1dedd68cec5` | MATCH |
| C6-ARENA | `29fac4bb6b549845d79b5b869c7bfc721a56d035` | MATCH |
| TX receipt | `1841e9150697d391…` | MATCH |
| Arena build receipt | `2be806ed63f90022…` | MATCH |
| Master evidence `.so` | `c00c6a291991e109…` | MATCH |
| Gemma GGUF, full file | `87121467dee16160…` | MATCH |
| Qwen GGUF, full file | `809626574d0cb43d…` | Recorded |
| `v2core.py` | `284d86f3f56b3bd5…` | MATCH |
| Silicon preregistration | `9319f5fe…` | MATCH |
| Arena preregistration | `99b99155…` | MATCH |

I rehashed all seven TX receipt source files and sixteen listed scratch binaries, the arena shared library and both arena sanitizer binaries. All matched.

The untracked lab adapters audited were `judge_quality.py` at `77341b5b…` and `replay_gdn.py` at `0a099c3b…`.

I used fresh CPU-only Python tests, compiler syntax checks, LLVM execution with in-memory fixtures, and independent numerical replay. Filesystem-mutating crash matrices and sanitizer executions remain archived evidence. The explicit read-only constraint precludes rerunning those suites or writing a new review file.

The existing Verdict Gates v2, tolerance doctrine and [elpis margin evidence](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md) govern this review. I changed no thresholds.

---

# 2. C6-TX — NEEDS-FIX

[TX receipt](/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-tx/c6_tx_receipt.json) · [Archived summary](/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-tx/SUMMARY.md)

## 2.1 Confirmed closures

| Round 2 requirement | Independent finding |
|---|---|
| Six resource seals | All six recomputed in `host/llb_omega_tx.h:2167–2248`, called at `:2296,2527` |
| Named post-freeze mutations | **10/10 rejected** by the in-memory verifier |
| Foreign substitutions | **6/6 rejected** by the in-memory verifier |
| Accepted continuation | Eight recorded steps, `r=5` produced `next_token=2104`, `rng_counter=14` |
| Live and recovered RNG | Restored at `:1240–1248,2719–2724` |
| No-replace decision | `link` publication at `:2643–2649` |
| Contiguous predecessor validation | Implemented at `:807–855` |
| Network checkers | Master `host/llb_proof_dag.h:393–394,2033–2050` |
| Private GDN snapshot | Implemented at `host/llb_omega_tx.h:2047–2061` |
| Standalone workspace exclusion | `host/llb_world_stm.h:1285–1291` |
| Genuine mid-UNDO death | Confirmed by source and archived execution |

The staged-file mutation was simulated by changing one byte returned to the directory hashing routine in memory. I also confirmed that an accepted GDN sign-bit mutation fails and a rejected-tail mutation leaves verification successful.

The archived [Clang execution log](/tmp/minsky-omega-build/c6-tx/logs/omega_tx_clang.log) reports **220/220 checks**, including **22/22 cases on each filesystem**. The recovery fixture checks the piped stale handle, nonzero meter, subsequent golden continuation, and partially rolled-back disk state.

One coverage qualification remains. Cases 13 and 22 use the same `MID_GDN_COMMIT` fault point in `tests/test_omega_tx_e2e.c:1197,1206`. The receipt establishes 22 executions per filesystem, with 21 distinct matrix fault configurations. The separate true mid-UNDO test is genuine.

## 2.2 P0 — The six seals still permit divergent installation

I extended the successful mutation fixture with additional changes after a real freeze.

| Additional mutation | Verifier return | Required |
|---|---:|---|
| Live continuation slot ticket | `0` | Reject |
| Write-target generation | `0` | Reject |
| Write base position | `0` | Reject |
| Staged premise mask | `0` | Reject |
| Transaction premise mask | `0` | Reject |
| Symlink target | `0` | Reject |
| Predecessor commit CID | `0` | Reject |
| Prepared KV object CID | `0` | Reject |

`0` means `LLB_TX_OK`. The named negative controls returned `LLB_TX_ERR_SEAL` (`-5`).

**Concrete divergence reproduced.** After changing `write.base_pos` from 32 to 33, verification succeeded and the actual continuation publication routine committed position **38**, against the expected **37**.

The relevant locations are:

- [llb_omega_tx.h:508–522,2171–2177](/home/omen/worktrees/eureka-minsky-omega-join/host/llb_omega_tx.h#L2171) — incomplete continuation ownership and write-state binding.
- [llb_continuation.h:409–430](/home/omen/worktrees/eureka-minsky-omega-join/host/llb_continuation.h#L409) — publication consumes the mutable target, base position and staged premises.
- `llb_omega_tx.h:2439–2449,2575,2601–2613` — prepared object references and the transaction predecessor remain mutable inputs to the decision.
- `llb_omega_tx.h:557–573,2541–2552` and `llb_world_stm.h:2144,2178–2179` — the world seal omits the symlink target while application consumes it directly.

Also, `llb_omega_tx.h:737–739` accepts an existing same-sized object without validating its contents. KV and evidence object integrity can consequently fail after the durable decision.

The existing foreign-resource fixture at `tests/test_omega_tx_e2e.c:590–634` substitutes actual KV and plan data. Four remaining cases substitute only their seals. It exercises prepare rejection.

**Required closure:** bind every installation input before the irreversible decision and install from the verified representation.

## 2.3 P0 — Proof registry mutation survives verification

I reproduced this through the public network-goal registration API.

| Operation | Observed |
|---|---:|
| Register valid five-comparator sorting network | `0` |
| Stage checked witness and freeze | `0` |
| Replace registered specification with invalid four-comparator network | `0` |
| Original witness remains valid under replacement | No |
| Six-seal verification | **`0`** |

The network goal CID excludes the comparator payload. Registration overwrites the corresponding `net_spec`, and the canonical registry digest excludes that specification.

- `host/llb_proof_dag.h:1312–1321`
- `host/llb_omega_tx.h:692–708,1923–1929,2744–2754`

I separately reproduced acceptance of an epoch-2 witness while the registered goal still carried epoch 1 and a different world CID. The checks at `:1960–1971` compare against the transaction without fully validating the registered world partition.

The deterministic checkers themselves are present and execute correctly. The authority that selects their inputs remains mutable.

## 2.4 P0 — Multi-process recovery and meter persistence

The single-prepared-owner check works during normal prepare. Reopening introduces another ownership path.

| Location in `host/llb_omega_tx.h` | Remaining defect |
|---|---|
| `:1310–1375,1489–1492` | A newly opened coordinator can treat another live coordinator's preparation as a crash, roll it back and retire its marker. |
| `:1343–1354` | Recovery checks journal size and magic without establishing complete preparation ownership. |
| `:2866–2874` | Abort checks only transaction ID and can report success when its preparation record is missing or unreadable. |
| `:902–933,1673–1704` | Shared-memory tracking is rewritten from coordinator-local slots. Creation precedes durable registration. |
| `:1271–1289,2874–2878` | Independent coordinator snapshots can overwrite a higher persisted work meter with a stale lower value. |
| `:1105–1115,2586,2876` | An abort immediately followed by reopen loses its increment unless another decision persisted it. |
| `:2461,2824–2831` | Rollback, retirement and meter persistence errors are still discarded on failure paths. |

There is also a continuation recovery discrepancy. `:1236–1248` passes `next_epoch` as the fourth argument of `llb_cont_create_root()`. That argument is the premise mask. The fresh pool initializes `commit_epoch` independently at `llb_continuation.h:312–326`.

**TX verdict:** The accepted next-token/RNG repair and genuine crash tests are substantive advances. The remaining independently demonstrated installation and registry defects prevent `VERIFIED-BANK (MULTI-PROCESS LINUX)`.

---

# 3. C6-SILICON

## 3.1 Unit 2A — APPROVED-FOR-GPU

[gemma4_retree_bench.c](/home/omen/worktrees/eureka-minsky-omega/tests/gemma4_retree_bench.c#L1048)

The real Gemma tokenizer preflight passed across all four domains. The independent CPU oracle passed **83/83** checks.

The exact second-token sequence is:

```text
236770 236778 236800 236812 236810 236825 236832 236828
```

Every pair starts with `236743`.

- `:1048–1091,2001–2013` — pinned suffix validation before CUDA initialization.
- `:1499–1546,1707–1716` — measured continuation counts, state preservation, sibling isolation and negative controls.
- `:1725–1758,1901–1916` — both execution modes serialize the ten-point audit.

The producer's reported KV-write count remains constant zero at `host/llb_gemma4_retree.h:2039`. The receipt now distinguishes it from independently observed state preservation.

Use `--out-json` for both certification modes. The **128/128** continuation requirement is correctly enforced and remains pending hardware execution.

## 3.2 Unit 2B-1 — NEEDS-FIX

### Corpus — PASS

[Re-frozen corpus directory](/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-silicon/w1a-v2core/corpus/)

| Independent check | Result |
|---|---:|
| `tapes.bin` SHA-256 | `34078f5cbf66b20a…` |
| Manifest SHA-256 | `8cbb02c6ba28cfaf…` |
| Source ranges / files | 295 / 244 |
| Overlapping ranges | 0 |
| `mel_tables*` / `eval_aime*` | 0 / 0 |
| Unique scored blocks | 288 |
| Scored positions | 2,304 |
| Early/deep per lane, all eight lanes | **18/18** |
| Independent retokenization | **2,124,048/2,124,048 bytes identical** |

Each lane has 16 early and 16 deep blocks at root 512, plus two early and two deep blocks at root 11,264.

The [silicon preregistration](/home/omen/worktrees/minsky-omega-lab/omega/prereg/2026-12-26-c6-silicon-v2core.md) matches the corpus design. It contains neither the old nor the replacement corpus hashes. A dated, rehashed corpus amendment is still needed under the Round 2 freeze requirement.

### Cache and repeat route — PASS

`tests/gemma4_suffix_batch.c:333–337,537–555,572–590,604–611` binds the cache to the binary, tapes, vocabulary, context, fold, numerical mode and block range. The serial fast and repeat routes now share reset, prefill, push, serial execution, pop and synchronization behavior.

### Quality judge — blocking defects

I exercised the actual adapter using in-memory versions of the archived `m_ok.bin`, `m_badcal.bin`, `r_ok.bin`, `r_badm.bin` and `r_badn.bin` fixtures under `/tmp/minsky-omega-build/c6-silicon/`.

| Probe | Observed result |
|---|---|
| Clean synthetic evidence | `PASS-EQUIV`, exit 0 |
| Failed scrambled calibration | `INVALID`, exit 1 |
| Degenerate floor | `INVALID`, exit 1 |
| Missing or truncated repeat | Exception, nonzero exit, no new INVALID receipt |
| Metadata or normalization mismatch | Exception, nonzero exit, no new INVALID receipt |
| Repeat KL values all `-1` | **`PASS-EQUIV`, exit 0** |
| Nonfinite repeat maximum logit difference | **`PASS-EQUIV`, exit 0** |
| Changed unscored context token | **`PASS-EQUIV`, exit 0** |

[Judge source](/home/omen/worktrees/minsky-omega-lab/omega/c6_silicon/judge_quality.py#L94)

- `:94–115` — negative repeat divergence passes the one-sided noise check.
- `:123–141` — malformed inputs raise before producing an invalid receipt. Repeat diagnostic finiteness remains unchecked.
- `:151–160` — failed calibration still exposes a nested candidate `PASS-EQUIV`. Tape hashing records the supplied file without enforcing the frozen digest.
- `:203–206` — uncaught input failures can leave an earlier successful output intact.

The original calibration false positive is closed at the top level. Complete evidence rejection remains unfinished.

## 3.3 Unit 2B-2 — APPROVED-FOR-GPU

I reran the real Qwen CPU suite and redirected its receipt streams entirely into memory.

| Check | Result |
|---|---:|
| Receipt-enabled CPU checks | **69/69** |
| Prefix parity | **17/17 bit-exact** |
| Negative controls | **4/4** |
| Precommit mutation / nonfinite values | 0 / 0 |
| CPU receipt comparison | Byte-identical |
| Synthetic raw-schema receipt comparison | Byte-identical |

Receipt paths are `/tmp/minsky-omega-build/c6-silicon/gdn_cpu_rec.json` and its `.raw_schema_selftest.json` companion. Their reproduced SHA-256 prefixes are `642e80a6…` and `a5886765…`.

`tests/test_qwen_gdn_unroll.c:2336–2339,2383–2387,2649–2664` correctly separates synthetic and GPU identities and requires `--gpu-receipt-json`.

[replay_gdn.py:50–104](/home/omen/worktrees/minsky-omega-lab/omega/c6_silicon/replay_gdn.py#L50) rejected the default synthetic input, stripped Gate A, integer `1` instead of boolean `true`, missing pooled results, malformed regimes, nonfinite statistics and missing native verdict. The explicit synthetic opt-in succeeds.

**Qualification:** replay trusts the Gate A boolean. Contradictory `gpu_gate_a_details`, including `non_finite=1`, are ignored in the synthetic fixture. Retain native Gate A detail inspection and the frozen compute-sanitizer requirement before accepting a hardware speed verdict.

## 3.4 Unit 2C — NEEDS-FIX

The CPU session self-test passes. Batch-generation RNG is decoupled from mutable generation counters. Batch ID validation, aliases, single QUIT cleanup, and saved hidden anchors and RNG restoration are implemented.

Three blocking areas remain.

### Repulsive projection and capture binding

`host/llb_gemma4_suffix_batch.h:532–549` performs eight alternating projections followed by clipping and BF16 conversion.

I executed the actual pre-upload arithmetic on 128 experts at the center of the layer band.

| Requested bound | Observed BF16 result |
|---|---|
| `max_abs=2.0` | Peak 2.0, mean **−0.0020751953125** |
| `max_abs=0.1` | Peak **0.10009765625** |

The final representation does not guarantee both properties.

At [gemma4_minsky_session.c:854–864](/home/omen/worktrees/eureka-minsky-omega/tests/gemma4_minsky_session.c#L854), the CPU-executed request guards rejected padded baseline and failure lanes, and rejected a wrong batch ID. They accepted a missing batch ID and a requested checkpoint of five against stored checkpoint four.

The server stores `last_rlog_step` at `:1003–1005` and never validates it during compilation.

The seed parser at `:74–91` additionally accepts the string `" -1"` as `UINT64_MAX`.

### Transactional authorization

At `:1093–1099`, positive-prefix and nonempty-ID checks exist. Any nonempty string satisfies the authorization guard.

I exercised the actual C handler through its pre-device boundary.

| Request | Result |
|---|---|
| Arena's current promotion request | Rejected |
| Same request with arbitrary `tx_id:"x"` | Reaches promotion boundary |

A valid coordinator decision is still required.

### Smoke coverage

At `:1374–1426`, the upgraded smoke genuinely loops through all eight winning lanes, exercises `accepted=5 < step=8`, starts the next burst from `term.next_token`, and requires 32 serial continuation matches.

However, `:1347–1367` manually charges the meter and calls lower-level abort and stack primitives. It bypasses the session handlers whose restoration and accounting are under review.

The smoke consequently cannot establish exact accepted KV-byte preservation, both terminal anchors, restored RNG, nested-command rejection or actual handler meter reconciliation as required by frozen §5.

---

# 4. C6-ARENA — NEEDS-FIX

[Arena build receipt](/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-arena/c6_arena_build_receipt.json)

## 4.1 Master bridge and durable publication

The master umbrella inclusion is correct. The shared library matches the supplied digest. I independently verified **20/20 valid 232-byte network witnesses** and **20/20 incorrect-request-ID rejections**.

The canonical task and hidden-suite digests also reproduce as `3c4eda73…` and `020d58e3…`.

Real `LlbOmegaTx` begin, staging, freeze, prepare and publish calls exist. `a2_t` retains witness admission while disabling durable publication.

The remaining integration defects are decisive.

| Location | Finding |
|---|---|
| `omega/w3_proof_witnesses/c11_evidence_bridge.py:330–349,384–394` | Cache key covers only selected master headers. First loading accepts the current binary digest without requiring the receipt's expected digest. |
| `omega/c6_arena/run.py:568–573,619–637,756` | Fresh evidence store each round. The persistent Python counterexample list retains descriptive records, while the receipt retains only its length. |
| `llb_evidence_exports.c:339–343,365–367` | Token history may be truncated to remaining capacity. Empty history can generate fallback tokens. |
| `llb_evidence_exports.c:350,367` | Premises originate from the witness. The legacy recording API receives null KV and a derived `seed+s` counter. |
| `run.py:656–671` | Session promotion precedes the authoritative durable transaction. |
| `run.py:725–729` | Task teardown deletes the durable workspace and commit files. |

The legacy wrapper at master `host/llb_omega_tx.h:1856–1859` uses the consumed token as its prediction. Therefore the bridge's durable continuation can differ from the promoted model continuation even when the network incumbent file is correct.

## 4.2 Hidden grading and statistical gate

The post-search grading loop at `run.py:775–793,834–839` uses both compiler configurations and excludes missing hidden results from solve credit.

Remaining issues:

- Hidden-suite hashing at `run.py:815` lacks comparison with its pinned expected digest.
- Grading occurs after one arm/campaign invocation. There is no cross-invocation search-completion barrier.
- Arm 1 updates `best_ever` at `:651–653` without appending improvements to `incumbent_history`. My CPU fixture finished `sort_n8` at cost 19 with history containing only the initial cost 28.

### Statistical calculations — PASS

I independently replayed the paired SplitMix64 bootstrap using 4,000 resamples and seed 20261016.

| Synthetic fixture | Independent CI90 | Judge agreement |
|---|---:|---|
| T width-cluster ΔS | `[0.2000, 0.8000]` | Exact |
| T width-cluster ΔG | `[0.003636, 0.017778]` | Exact |
| T physical rows per solve ratio | `[0.1875, 0.583333]` | Exact |
| W width-cluster ΔS | `[0.0000, 0.7000]` | Exact |
| W width-cluster ΔG | `[0.0000, 0.208485]` | Exact |
| W censored time ratio | `[1.098901, 2.678571]` | Exact |

The V-G4 point-regression kill also fired correctly at a synthetic relative score of `0.94375`.

### P0 — Authoritative classifier still produces false positives

[Judge source](/home/omen/worktrees/minsky-omega-lab-w3/omega/c6_arena/judge.py#L156)

| Negative control | Actual verdict |
|---|---|
| Seven-task cohort | `INVALID` |
| Mock receipt | `INVALID` |
| Missing hidden result | `INVALID` |
| Duplicate task ID | `INVALID` |
| Single qualifying campaign | `SINGLE_CAMPAIGN_POWER_PASS` |
| **Campaign T supplied twice as T and W** | **`PASS_POWER`** |
| T+W lacking proof history, meter reconciliation, hidden digest and durable evidence | **`PASS_POWER`** |
| T with zero physical rows plus W with `hidden_history_all_ok=false` | **`PASS_POWER`** |

The first false positive follows from `judge.py:316–321,364–373`. Each group supplies its own expected campaign identity.

The receipt validator at `:156–209` also permits absent provenance fields, zero physical rows, missing solve timestamps and omitted structural evidence.

**A second classification error independently survives correct campaign labels.** I constructed a T campaign passing efficiency and a W campaign passing power with the following measured synthetic values:

| W efficiency statistic | Value |
|---|---:|
| Censored time ratio | 1.657459 |
| CI90 upper bound | **2.678571** |
| Frozen efficiency ceiling | **0.90** |
| Individual W efficiency decision | False |
| Combined verdict | **`PASS_SEARCH_EFFICIENCY`** |

`judge.py:374–375` allows a power result to substitute for the required efficiency result. That violates the frozen dual-campaign efficiency classification.

---

# 5. Cross-Branch JSONL Wire Parity — NEEDS-FIX

Compared [29fac4bb run.py](/home/omen/worktrees/minsky-omega-lab-w3/omega/c6_arena/run.py) with [577aa982 gemma4_minsky_session.c](/home/omen/worktrees/eureka-minsky-omega/tests/gemma4_minsky_session.c).

`P` denotes Python runner lines. `C` denotes C session lines.

| Contract | Result | Evidence |
|---|---|---|
| Persistent session | Partial | P118–126 checks liveness and minimum context. Fold mode and exact configuration remain unverified. |
| Task RESET and bank configuration | Pass | P443–448, C309–324 |
| Gemma-4 IT template | Pass | P102–112, independently tokenized |
| BOS handling | Equivalent tokens | P151,157 always send `add_bos:false` with literal `<bos>`. CPU tokenizer confirmed equivalence to automatic BOS. The requested literal flag contract differs. |
| COUNT_TOKENS and incremental feedback | Pass | P504–533 |
| Arm 0 serial generation | Pass | P163–172,539–547, C645–667 |
| Stop-sequence semantics | Pass | P414–430, `network_oracle.py:191–194` |
| Batch accounting and final-depth clamp | Pass | P213–219,497,549–555 |
| Lane and response validation | **Fail** | P203–234 |
| Transactional promotion | **Fail** | P221–228,656–671, C1093–1099 |
| Real repulsive command | Partial | P537,578,638,705–712, C854–864 |
| Eight-worker dispatch | Pass | P565,832 |
| STATS reconciliation | **Fail** | P732,762–769 |
| Post-commit W deadline | Partial | P651–680,720–724 |
| QUIT cleanup | Pass | C1590–1602 |

### Independently exercised accounting

My early-stop CPU fixture exercised the corrected physical accounting and final burst.

| Quantity | Result |
|---|---:|
| Launched physical rows | 4,096 |
| Useful tokens | 4,011 |
| Padding rows | 85 |
| Final requested depth | 2 |

The accounting arithmetic is correct.

I then supplied inconsistent acknowledgements and telemetry.

| Injected response | Python outcome |
|---|---|
| Eight copies of lane zero | Accepted |
| Requested IDs missing | Accepted |
| Promotion acknowledgement `accepted_prefix=0` against request 1 | Accepted |
| Server physical rows 0 against local 4,096 | Accepted |
| Server `meter_decode=-1` | Accepted |

The runner stores the STATS snapshot without comparing it to locally charged work.

For Campaign W, the Arm 2 post-commit deadline check correctly excludes a late winner from incumbent scoring. The preceding promotion and durable commit have already occurred. Arm 1 can additionally preserve a best candidate whose final timing record is missing.

The repulsive capture checkpoint is currently set to four at `run.py:56`. The frozen arena preregistration does not specify that checkpoint or the failed-lane selection rule. Freeze these explicitly before scored execution.

**Wire certification is withheld.** The strongest incompatibility is directly executable. The Python runner omits `tx_id`, and the transactional C server rejects that promotion request.

---

## 6. Required closure order

| Priority | Required repair |
|---|---|
| **P0.1** | Bind live continuation ownership, prepared object references, registry specifications and filesystem installation inputs before decision publication. |
| **P0.2** | Protect live prepared owners across coordinator opens. Preserve abort counters, shared-memory ownership and monotonic meters across processes. |
| **P0.3** | Make the quality judge produce an INVALID receipt for every invalid input, enforce frozen tapes and reject impossible numerical evidence. |
| **P0.4** | Authenticate transactional promotion, enforce capture identity and exercise actual session handlers through the smoke fixture. |
| **P0.5** | Couple the winning model continuation to the authoritative C11 transaction. Retain checked task evidence and durable decision receipts. |
| **P0.6** | Validate complete JSONL acknowledgements and reconcile all measured work counters. |
| **P0.7** | Require distinct T/W cohorts, complete hidden and structural evidence, and independent satisfaction of both campaign efficiency gates. |

No numerical or statistical threshold relaxation is warranted.

## SUMMARY

| Certification target | Round 2B verdict | Decisive finding |
|---|---|---|
| **C6-TX** | **NEEDS-FIX** | Unsealed installation inputs, mutable proof registry and cross-process recovery ownership |
| **C6-SILICON 2A** | **APPROVED-FOR-GPU** | Pinned preflight and measured ten-point receipt paths verified |
| **C6-SILICON 2B-1** | **NEEDS-FIX** | Clean corpus passes. Invalid numerical evidence can still earn `PASS-EQUIV` |
| **C6-SILICON 2B-2** | **APPROVED-FOR-GPU** | Native CPU receipts reproduced and required replay gates verified |
| **C6-SILICON 2C** | **NEEDS-FIX** | Transaction authorization, capture binding, projection and lifecycle coverage |
| **C6-ARENA** | **NEEDS-FIX** | Durable continuation mismatch and reproducible false-positive verdicts |
| **Cross-Branch JSONL Wire Parity** | **NEEDS-FIX** | Transactional promotion rejected and inconsistent telemetry accepted |

**RTX 3090 clearance — standalone 2A and 2B-2 only. Withhold `--mini-canary` and both full 20-task campaigns.**

**Audit completed with 0 GPU calls, 0 GPU locks and 0 file modifications.**