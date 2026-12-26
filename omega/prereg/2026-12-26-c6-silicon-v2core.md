# Pre-Registration: Ceiling 6.0 Silicon Quality, ReTree Differential, and GDN Raw Timing (`C6-SILICON`)

| Provenance Field | Frozen Value |
|---|---|
| Pre-Registration ID | `2026-12-26-c6-silicon-v2core` |
| Date Frozen (UTC) | `2026-12-26` (strictly prior to any Ceiling 6.0 GPU execution) |
| Author | `scout-frontier` |
| Architectural Authority | `omega/astra_reviews/c6_round1_socratic_architecture.md` (`sha256: b1ab990fefcba4af801ba70d44b87a28cdcfe774ed0a0ce87540e16d1615178a`), Sections 8 to 11 |
| Verdict Evaluator | `/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/tools/v2core.py` (`sha256: 284d86f3f56b3bd5dcd2da93ac7ad65fb05892b07e99f7283d39e190e7db5d84`) |
| Target Worktree & Branch | `/home/omen/worktrees/eureka-minsky-omega` (`exp/omega-c6-silicon`, branched from `8cc5f3bc`) |
| Session Base Digest | `tests/gemma4_minsky_session.c` (`sha256: bfc52823a72fb66669523f5e85a21124824cb6e81b12e08b2b9c3c12d0254977`) |
| Amendment A1 (Pre-GPU Corpus Freeze) | Appended `2026-12-26T17:35:00Z` (`0` `W1-A` `v2core` GPU trials run; freezes `tapes.bin` `34078f5c...` and `corpus_manifest.json` `8cbb02c6...` over base `sha256: 9319f5feff462fbec5f9840936da421696c0faa3343041c36957331732857818`) |
| Target Hardware | Single NVIDIA GeForce RTX 3090 (`sm_86`, 24 GiB VRAM) under dual `flock` house locks |

---

## 1. Prior-Data Disclosure and Pre-Freeze Isolation

Zero Ceiling 6.0 GPU trials have executed when this document is hashed. Three historical Ceiling 5.0 artifacts already exist on disk and are disclosed here so no threshold is tuned post-hoc:

1. Preliminary 32-position `W1-A` diagnostic (`omega/receipts/w1-suffix-batch/w1_suffix_batch_receipt.json`): recorded 30 of 32 top-1 agreement on both candidate and serial fast routes, candidate mean KL 0.03004207412 nat, and floor mean KL 0.03049742270 nat (ratio 0.985069). It also observed a maximum fast-versus-serial logit difference of 8.265595 and 490.223 tok/s aggregate throughput at `B=8`, `D=64`. Those 32 positions are insufficient for statistical signoff and motivate the 2,304-position distributional battery below.
2. Historical `W2-3` ReTree receipt (`omega/receipts/w2-retree/w2_retree_rtx3090_receipt.json`): ran with a single-token BPE truncation bug at `tests/gemma4_retree_bench.c:1397` where `{" 1".." 8"}` all truncated to space token `236743`. That receipt does not establish 8-branch distinct-suffix equivalence and requires a clean rerun after the two-token `dg_inputs()` repair.
3. Historical `W3-PI` GDN receipt (`omega/receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json`): reported pooled latency ratios 0.4399 (CI90 0.4357 to 0.4436) against `S_ring` and 0.6417 (CI90 0.6370 to 0.6460) against `backup_replay`, without persisting the underlying 135 `cudaEventElapsedTime` samples. Because raw samples cannot be reconstructed post-hoc, a fresh native GPU run and offline bootstrap reproduction are required.

All numerical pass thresholds below are inherited verbatim from `VERDICT-RULES-V2.md` and `2026-12-26-w3-gdn-deferred.md` (`sha256: c787127920ebed865d1acc3f9e25388bf6a4a9774004e2f165fac1f2e8ec9e3a`) with zero free parameters.

---

## 2. Unit 2A: `W2-3` 8-Lane Distinct-Suffix ReTree Differential (`tests/gemma4_retree_bench.c`)

### 2.1 Pinned Models and Suffix Encoding Contract

1. Target GGUF: `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (17,090,276,672 B; HF metadata digest `87121467dee16160e5678be823187079784ccda8f20d3ad2f77a77739581a148`).
2. Assistant checkpoint: `/var/tmp/gemma4-assistant/model.safetensors` (839,427,840 B).
3. `dg_inputs()` contract: for `lanes == 8`, encode fixed strings `{" 1"," 2"," 3"," 4"," 5"," 6"," 7"," 8"}` via `g4_tok_encode_ex(tok, text[l], 0, 0, sfx, 4)`. Require `nsfx == 2` (`236743` followed by unique digit token `236770, 236778, 236800, 236812, 236810, 236825, 236832, 236828`), `nsfx <= 128 - np`, and fail-closed return (`-1`) if any pair `(j, l)` with `j < l` shares equal length and identical token IDs.
4. Mandatory pre-GPU CPU guard: `main()` must invoke `g4_model_open()`, run `dg_inputs()` across the exact smoke and benchmark prompts, verify all 28 pairwise token-array inequalities on CPU, and call `g4_model_close()` prior to `g4_rt_init_ex()` or any CUDA initialization.

### 2.2 Frozen 10-Point Verdict Gate (`PASS_RETREE_DIFF`)

Unit 2A achieves `PASS_RETREE_DIFF` if and only if all 10 binary invariants hold simultaneously in a single receipt under `omega/receipts/c6-silicon/`:

1. All 8 lane suffixes encode to complete 2-token sequences (`nsfx == 2`).
2. All 28 pairwise lane token-array comparisons are unequal (`28/28`).
3. All 28 pairwise initial-state hashes across the 8 lanes are unequal (`28/28`).
4. Control and treatment initial state hashes match on all 8 lanes (`8/8`).
5. Target state hashes remain unchanged immediately post-probe on all 8 lanes (`8/8`).
6. Control and treatment continuation token IDs match bit-for-bit across all 128 positions (`128/128`).
7. Control and treatment terminal state hashes match on all 8 lanes (`8/8`).
8. Reported target KV writes during speculative probing equal zero (`0`).
9. Deliberate injected state-hash corruption negative control fails closed (`rejected == true`).
10. Sibling-isolation and single-lane (`lanes == 1`) controls pass (`100%`).

Any violation classifies Unit 2A as `FAIL_RETREE_DIFF`.

---

## 3. Unit 2B-1: `W1-A` 2,304-Position `v2core.py` Numerical-Quality Battery

### 3.1 Corpus Construction and Anti-Pseudoreplication Design

1. Sample size and block structure: `N = 2,304` scored teacher-forced positions partitioned into `288` contiguous 8-position blocks (`blk` IDs `0..287`).
2. Disjoint document rule: each of the 288 blocks originates from a distinct source file or non-overlapping document region drawn from the pinned engine C, C++, CUDA, Python, Rust, and engineering-text source tree. Excluded sources: TDB evaluation items, benchmark answer keys, copied third-party vendor files, and generated JSON/Markdown receipts. Cycling short prompts to manufacture 288 blocks is prohibited. Every source block must be non-empty and its file list, byte ranges, SHA-256 digests, and tokenized tapes must be frozen to disk before any model route runs.
3. Root-depth stratification at `ctx_cap = 12,288` (`B = 8`, `D = 128`, `B * D = 1,024` physical slack slots):
   - Stratum A (`root_pos = 512`): `256` blocks (`2,048` scored positions).
   - Stratum B (`root_pos = 11,264`, deepest legal root for a 1,024-slot burst at `ctx_cap = 12,288`): `32` blocks (`256` scored positions).
4. Single-focal-lane rotation and suffix-depth balance: each root scores exactly one focal lane `focal_lane = block_id % 8` (`36` blocks per lane across `0..7`) accompanied by 7 distinct deterministic distractor trajectories, preventing shared-prefix sibling pseudoreplication. Exactly `144` blocks score early suffix positions `1..8` and `144` blocks score deep suffix positions `121..128`, balanced 50/50 within Stratum A (`128` early, `128` deep) and Stratum B (`16` early, `16` deep). All four routes receive token-exact teacher-forced contexts.

### 3.2 Four Required Evaluation Routes (`F_ref = R`, `F_alt = F`)

All four routes evaluate `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` over vocabulary size `n_vocab = rt->meta.hp.n_vocab = 262,144` (never `248,320`):

| Route Symbol | Implementation Contract | Role in `v2core.py` |
|---|---|---|
| `R` | Serial Gemma-4 with `g4_rt_set_exact_mode(..., 1, ...)` and `g4_forward_decode_dpos()` full logits | Reference (`R` and `F_ref`) |
| `F` | Shipped fast serial `B=1` decode (`exact_mode = 0`) on identical token tapes | Named shipped-fast comparator (`F_alt`) |
| `C` | Fast `G4SuffixBatch` (`B=8`, `D=128`, `alpha=0.0` zero agency bias) on identical forced tapes with full focal-lane logits | Candidate (`C`) |
| `F_repeat` | Fresh-process execution of `F` with identical binary, flags, and token tapes | Determinism and repeat-noise control |

Scope note: setting `(F_ref, F_alt) = (R, F)` certifies `G4SuffixBatch --fast` against the named shipped-fast serial implementation class; receipts must state this comparator class explicitly and never claim bit-exact equivalence to `--exact`. Full-vocabulary metrics must stream in bounded chunks so `/tmp` never materializes 9 GiB of raw float32 logits.

### 3.3 Exact Float64 Log-Softmax Metrics and 10-Array `v2core.py` Schema

For each scored position with teacher-forced ground-truth next token `y` and full softcapped float64 logit vector `z_X` (`X in {R, F, C, F_repeat}`):

1. Log-probabilities and probabilities: `l_X = z_X - logsumexp(z_X)` and `p_X = exp(l_X)` in IEEE-754 `float64`.
2. Top-2 probability margin: `m_X = p_{X,(1)} - p_{X,(2)}`, where `p_{X,(1)} >= p_{X,(2)}` are the two largest probabilities in `p_X`. Passing `LlbMonitor.margin_ema` (a raw logit gap) is forbidden and invalidates the run.
3. Forward KL divergence: `KL(R || X) = sum_{v=0}^{262143} p_R(v) * (l_R(v) - l_X(v))` in nats.
4. Next-token NLL delta: `dNLL_X = l_R(y) - l_X(y)` in nats.

The adapter passes a dictionary `records` of 10 NumPy arrays, each of exact shape `(2304,)`, into `v2core.judge(records, B=4000, seed=20261016, m_override=None, delta_pt=None)`:

| Array Key | NumPy `dtype` | Exact Definition |
|---|---|---|
| `blk` | `int64` | Block index `0..287` (`8` contiguous positions per block ID) |
| `agree_C` | `uint8` | `1` if `argmax(z_C) == argmax(z_R)` else `0` |
| `agree_F` | `uint8` | `1` if `argmax(z_F) == argmax(z_R)` else `0` |
| `marg_C` | `float64` | Reference probability margin `m_R` paired with candidate |
| `marg_F` | `float64` | Floor reference probability margin `m_R` |
| `marg_Fa` | `float64` | Floor alternative probability margin `m_F` |
| `kl_C` | `float64` | Per-position `KL(R || C)` in nats |
| `kl_F` | `float64` | Per-position `KL(R || F)` in nats |
| `dnll_C` | `float64` | Per-position `dNLL_C = l_R(y) - l_C(y)` in nats |
| `dnll_F` | `float64` | Per-position `dNLL_F = l_R(y) - l_F(y)` in nats |

### 3.4 Mandatory Pre-Verdict Validity and Calibration Gates

Before inspecting candidate verdict outputs, the adapter must enforce all six validity and calibration checks:

1. Complete array integrity: all 10 arrays present, exact shape `(2304,)`, all floating entries finite, `blk` covering `0..287` with count 8 each, and probabilities summing to `1.0` within `1e-9`; partial-mode `v2core` invocations are rejected.
2. Repeat-noise validity (`P2PRIME` rule): `mean(KL(F || F_repeat)) <= 0.1 * mean(KL(R || F))`; violation yields `INVALID`.
3. Non-degenerate floor (`VERDICT-RULES-V2.md` Rule F1/F2): require `(mean(1 - agree_F) >= 0.01)` OR `(mean(kl_F) > 0.0 and sum(1 - agree_F) >= 5)`, together with a strictly positive finite `mean(kl_F)`; violation yields `NO-FLOOR`.
4. Perfect self-control (`C := R` on the measured logits): `v2core.judge` must return `PASS-EQUIV`.
5. Floor-identity control (`C := F` on the measured logits): `v2core.judge` must return `PASS-EQUIV`.
6. Scrambled-vocabulary negative control (deterministic permutation of `z_C`): `v2core.judge` must return `FAIL` across `V-T1`, `V-KL`, `V-NLL`, and `V-FLIP`.

### 3.5 Frozen Verdict Gates v2 Pass/Fail Table (`VERDICT-RULES-V2.md`)

Using `np.random.default_rng(20261016)`, 4,000 block-bootstrap resamples over the 288 block IDs, and 5th/95th percentiles (`CI90`), candidate `C` is judged by:

| Gate | `PASS` Criterion (`PASS-EQUIV` Tightening) | `FAIL` Criterion |
|---|---|---|
| `V-T1` | Paired `CI90_lo(same_top1(R,C) - same_top1(R,F)) >= -2.0 pp` (`>= -0.5 pp` for `EQUIV`) | Point difference `< -2.0 pp` |
| `V-KL` | `CI90_hi(mean(kl_C) / mean(kl_F)) <= 1.25` | Point ratio `> 1.25` |
| `V-NLL` | `CI90_hi(|mean(dnll_C)| - |mean(dnll_F)|)` / `v2core` excess NLL bound `<= 0.05 nat` | Point excess `> 0.05 nat` |
| `V-FLIP` | Model-specific `m = 2 * sqrt(mean((marg_Fa - marg_F)^2))`; exact 1-sided McNemar `p >= 0.0125` on flips with `m_R >= m` | McNemar `p < 0.0125` |

Overall quality verdict is `PASS` (or `PASS-EQUIV`) iff all six validity/calibration checks in Section 3.4 pass and all four gates (`V-T1`, `V-KL`, `V-NLL`, `V-FLIP`) achieve `PASS` without `UNRESOLVED` checks. Receipts archive under `omega/receipts/c6-silicon/w1a-v2core/`.

---

## 4. Unit 2B-2: `W3-PI` 135-Sample Raw GDN Timing Persistence and Offline Replay

1. Target test and model: `tests/test_qwen_gdn_unroll.c` running `/mnt/storage/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf` (9,527,502,048 B).
2. Raw timing persistence (`"raw_timing_schema": "gdn-paired-blocks-v1"`): persist all three `3 x 15` (`135` total) `cudaEventElapsedTime` microsecond measurements (`us_def[3][15]`, `us_ring[3][15]`, `us_bak[3][15]`, formatted with `%.17g`, strictly positive and finite) across `M = 7`, `r_order = [1, 4, 7]`, `blocks_per_regime = 15`, `arm_order = ["deferred", "ring", "backup_replay"]`, and `execution_order = "(block + turn) % 3"`.
3. Exact offline C bootstrap replay (`omega/c6_silicon/replay_gdn.py`): initialize `SplitMix64` to `seed = 20261016` independently per bootstrap call and draw `splitmix64_next(&rng) % 15` paired indices for `R_{X,r} = sum_{i=1}^{15} T_{def,r,i} / sum_{i=1}^{15} T_{X,r,i}`. Draw 15 independent indices per regime per replicate for equal-weight pooled `R_X = (R_{X,1} + R_{X,4} + R_{X,7}) / 3` across `4,000` replicates, sort ascending, and read zero-based indices `[200, 3800]`. Offline Python replay must match native C JSON point estimates and CI90 bounds within `1e-12` relative difference.
4. Frozen Gate A + Gate C decision rules (unchanged from `2026-12-26-w3-gdn-deferred.md`):
   - Prerequisite Gate A: bit-exact / tolerance-certified prefix state equivalence across `r in {0, 1, 4, 7}` and `0` `compute-sanitizer` errors.
   - `PASS_SPEED`: both pooled CI90 upper bounds (`deferred / ring` and `deferred / backup_replay`) `<= 0.95` AND all 6 per-regime principal CI90 upper bounds `<= 1.05`.
   - `KEEP_MEMORY`: valid run not meeting `PASS_SPEED`, no `KILL` condition triggered, and larger pooled CI90 upper bound `<= 1.01`.
   - `KILL`: pooled point ratio against faster control `> 1.05`, or any per-regime principal point ratio against faster control `> 1.10`.
   - `UNRESOLVED`: remaining valid runs.

---

## 5. Unit 2C: `GENERATE_BATCH` Session Bridge Pre-Arena Acceptance Gate

Before `tests/gemma4_minsky_session.c` is cleared to serve scored `C6-ARENA` campaigns, it must pass deterministic preflight tests verifying:

1. All 8 winner lane promotions (`lane in 0..7`) and staggered early-stop `accepted_prefix < D` promotions via `g4_suffix_promote_prefix()` copy exact `accepted_prefix` KV rows (`0` trailing padding rows committed) and restore exact `2 x 2,816` float32 terminal hidden anchors (`180,224 B` total host scratch, `0 B` added KV).
2. `ABORT_BATCH` restores the exact parent `root_pos`, `next_tok`, hidden anchor, and RNG state, and rejects nested `PUSH`/`POP`/`COMMIT`/`RESET`/`GENERATE_BATCH` commands while `OPEN_BATCH` is active.
3. First-token batch generation samples each lane's initial token from the retained parent prefill distribution using independent deterministic RNG streams without double-consuming the final prompt token.
4. SWA ring wraparound (`root_pos + B * D <= ctx_cap`, `B * D <= C - W = 1,024`) and immediate back-to-back burst execution succeed cleanly.
5. Physical `LlbWorkMeter` accounting reserves/charges the full launched batch width `B` per physical step via `llb_work_charge_tokens(meter, 0, (uint64_t)B, 0)` with zero refunds for padded, early-stopped, or aborted lanes.

---

## 6. GPU Execution Discipline

1. Acquire house GPU locks strictly in canonical order: block on `/tmp/bend-bench.lock`, then block up to 30 seconds on `/tmp/llb-gpu-bench.lock` (releasing `/tmp/bend-bench.lock` and retrying on timeout).
2. Never invoke `pkill` or disturb concurrent jobs. Build all binaries inside `/tmp/minsky-omega-build/c6-silicon/`.
3. Any modification to routes, block counts, sample sizes, or thresholds after hashing requires a dated amendment file and new SHA-256 receipt recorded prior to GPU execution.

---

## 7. Amendment A1: Pre-GPU Frozen 288-Block Corpus Digests (`2026-12-26T17:35:00Z`)

This amendment is appended strictly prior to any `W1-A` `2,304`-position GPU execution (`0` GPU probe trials have run on Unit 2B-1). It supersedes base preregistration digest `9319f5feff462fbec5f9840936da421696c0faa3343041c36957331732857818` solely by binding the exact SHA-256 digests of the CPU-tokenized 288-block corpus under `/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-silicon/w1a-v2core/corpus/` (changing zero routes, sample sizes, or statistical thresholds):

| Frozen Artifact | Exact Path or Identifier | Verified SHA-256 Digest |
|---|---|---|
| Tokenized Tapes (`2,124,048 B`) | `omega/receipts/c6-silicon/w1a-v2core/corpus/tapes.bin` | `34078f5cbf66b20a8ce95308405b6f27d3b74f2272dc1fa3812dba607dfc93e8` |
| Corpus Manifest (`288` blocks, `2,304` pos) | `omega/receipts/c6-silicon/w1a-v2core/corpus/corpus_manifest.json` | `8cbb02c6ba28cfafcc3412a8f2544ac264dae89d3e6ee31d19f8ab2afc495af4` |
| Source Slice Table (`295` ranges, `244` files) | `slices_tsv_sha256` inside `corpus_manifest.json` | `14c2c7b49543fd0e1d1ae20246031a23bb6480da35cf23ae8c9e96717b028a91` |
| Target Gemma-4 GGUF (`17,090,276,672 B`) | `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` | `87121467dee16160e5678be823187079784ccda8f20d3ad2f77a77739581a148` |

Independent CPU audit (`omega/astra_reviews/c6_round2b_pregpu_signoff.md` Section 3.2) confirmed zero byte-range overlaps, zero `mel_tables*` or `eval_aime*` inclusions, and `2,124,048` of `2,124,048` byte retokenization parity. It also verified exact `18/18` early/deep suffix balance on every lane `0..7` (`16` early and `16` deep at `root_pos = 512` plus `2` early and `2` deep at `root_pos = 11,264` per lane). `omega/c6_silicon/judge_quality.py` must enforce `tapes.bin` SHA-256 `34078f5cbf66b20a8ce95308405b6f27d3b74f2272dc1fa3812dba607dfc93e8` directly and always write an `INVALID` JSON receipt (`exit 1`) on any digest mismatch, negative or non-finite repeat KL / `max_logit_diff`, failed calibration gate, or malformed input file.

---

## SUMMARY

This preregistration freezes all four `C6-SILICON` experimental gates prior to Ceiling 6.0 GPU execution. First, Unit 2A locks the 10-point `W2-3` 8-lane two-token ReTree differential (`dg_inputs` pre-GPU CPU guard and `128/128` continuation parity). Second, Unit 2B-1 locks the 288-block (`2,304`-position) non-pseudoreplicated `v2core.py` quality battery (`B=4000`, `seed=20261016`, float64 probability margins over `n_vocab=262144`, 6 validity/calibration controls, `V-T1`/`V-KL`/`V-NLL`/`V-FLIP`). Third, Unit 2B-2 and Unit 2C lock the 135-sample `gdn-paired-blocks-v1` `SplitMix64` offline replay and the 5-point `GENERATE_BATCH` / `g4_suffix_promote_prefix` session integrity gate.
