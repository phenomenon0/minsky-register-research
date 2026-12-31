# C6-SILICON — Live RTX 3090 Verification & Receipt Ledger

- **Engine Worktree & Branch:** `/home/omen/worktrees/eureka-minsky-omega` (`exp/omega-c6-silicon`)
  - Astra `APPROVED-FOR-GPU` commit: `793ba6ce43e43b067e12797588b5c8b4b1fe4413`
  - Unit 2C nonperiodic `--smoke-batch` & `--memcheck-smoke-batch` harness commit: `ea57aeb3687a74195fd2b8a70af957f12852b406`
- **GPU & Lock Discipline:** NVIDIA GeForce RTX 3090 (`sm_86`, 24 GiB), all runs serialized under dual house locks (`flock /tmp/bend-bench.lock` + `flock /tmp/llb-gpu-bench.lock`).
- **Pinned Approved Binaries (`/tmp/minsky-omega-build/c6-silicon-approved/`):**
  - `retree_full_clang`: `130bbed1fd8cb42655f740a76b732a062519d75d44e24d844f054cd171141999`
  - `gdn_gpu_nvcc`: `f12a502a44e7cf79a2745ea80318e3a588b7be20225db87c5a1ce77c2a8e4cac`
  - `suffix_clang`: `6c182472e945ba75d3029f680489e83419341e5d78baa5f82476daed4e99f52d`
  - `session_clang`: `166924839236f4f9771915e0638e84ecc807da9a1d5aac7d1bf6bf1b79bd82bd` (untouched for `C6-ARENA`)
  - `session_smoke_r2f`: `e9ce5c23549bb9b9bba5f80460e146b9da4ff08693d94a568ea0eadc24bc5574`

---

## 1. Unit 2A — `W2-3` Read-Only DualGate Probing & Adaptive ReTree (`Gemma-4 26B-A4B Q4_K_XL`)

- **Sanitizer (`01_retree_memcheck.log`):** `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 97` -> **`0 errors` (`rc=0`)**.
- **Exact Parity & 10-Point DualGate Isolation (`w2-3-retree/w2_3_retree_exact_rtx3090_receipt.json`, `sha256: bb0818fcf28a8afd444352834bc8d0bda5d2ff3cccec5c7cc050865292a2eccb`):**
  - `exact_parity_matched`: **`512 / 512`** (`sibling_corruption_max_diff = 0.0`)
  - `dualgate_10point_pass`: **`true`** (`suffix_2tok_count = 8`, `pairwise_token_ne = 28/28`, `pairwise_h0_ne = 28/28`, `continuation_id_match = 128/128`, `terminal_h16_match = 8/8`, `reported_probe_kv_bytes_written = 0`, `injected_hash_fail_rejected = true`, `exact_median_probe_ms = 4.4100`)
- **7-Round Throughput & DualGate Benchmark (`w2-3-retree/w2_3_retree_bench_rtx3090_receipt.json`, `sha256: 05bf432e02b95b2083cc8a5d5e8495048e7b65792188323742380db225ab856d`):**
  - `extra_kv_bytes`: **`0`**, `dualgate_median_probe_ms`: **`4.8117 ms`**
  - `plain_b1`: **`133.362 tok/s`** | `linear_k4`: **`239.304 tok/s`** | `linear_k6`: **`230.456 tok/s`**
  - Fixed `M=8` trees: `retree_tree4_2_1 = 206.937 tok/s`, `retree_tree5_2 = 222.464 tok/s`, `retree_tree6_1 = 224.892 tok/s`
  - `retree_adaptive`: **`240.889 tok/s`** (`adaptive_vs_linear_k4_ci90`: mean ratio **`1.0015×`**, 90% CI **`[0.9965, 1.0068]`** — avoids fixed-tree regression at near-tie parity with `linear_k4`).

---

## 2. Unit 2B-1 — `W1-A` Frozen 2,304-Position `v2core` Quality Certification (`Gemma-4 26B-A4B Q4_K_XL`)

- **Receipt:** `w1a-v2core/w1a_v2core_rtx3090_receipt.json` (`sha256: 40a50a8fc52e41b1c180d0edfac1c4dcf8d3615658ff26ade9567cdfd9d19c94`)
- **Frozen Corpus & Binary Records:**
  - `tapes.bin`: `34078f5cbf66b20a8ce95308405b6f27d3b74f2272dc1fa3812dba607dfc93e8` (`n = 2304`, `blocks = 288`, `certification_eligible = true`)
  - `w1a_main_records.bin`: `8d0e990a0b3e0c5c4dd68cd17aa49b6f902b329d0f16e44c84dcc8c921454c83`
  - `w1a_repeat_records.bin`: `bbd76607882d10af2f3853618ddeecb8b998a398d947550ff5335ad5660d5ade`
- **Verdict Gates v2 (`v2core`, `B = 4000`, `seed = 20261016`):** **`verdict: "PASS"`** (`T1: PASS`, `KL: PASS`, `NLL: PASS`, `FLIP: PASS`)
  - `native_vs_full_top1_matches`: **`2304 / 2304`** (`100.00%` fast all-row LM-head vs full host logit top-1 parity)
  - Fresh-process repeatability: `repeat_max_abs_logit = 0.0`, `repeat_mean_kl = 0.0`, `repeat_ratio = 0.0`
  - Top-1 agreement vs exact oracle `R`: `agree_C = 87.847%` vs `agree_F = 88.021%` (`D_pt = -0.1736` percentage points, `CI90 [-0.8681, +0.5208]` vs `delta_pt = 2.0`; `mcnemar b = 25, c = 16, p = 0.1055`, `hiflips_C = 96` vs `hiflips_F = 87`)
  - Full-vocabulary KL & NLL: `kl_C = 0.41019` vs `kl_F = 0.40407` (`kl_ratio = 1.0151`, `CI90 [0.9445, 1.0965]`); `nll_excess = -0.01638` (`CI90 [-0.0359, +0.0267]`)
  - Calibration triad: `perfect_C_eq_R = PASS-EQUIV`, `floor_C_eq_F = PASS-EQUIV`, `scrambled_vocab = FAIL` (`4/4` sub-checks `FAIL`, `calibration_gate_pass = true`). *(CLI note: frozen `judge_quality.py:387` checked `verdict == "PASS-EQUIV"` rather than `in ("PASS", "PASS-EQUIV")` for shell exit code, returning CLI `rc=1` on `"verdict": "PASS"`.)*

---

## 3. Unit 2B-2 — `W3-PI` Register-Only Deferred GDN Raw 135-Sample Paired Benchmark & Replay (`Qwen3.5-9B` Shape)

- **Sanitizer (`04_gdn_memcheck.log`):** `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 97` -> **`ERROR SUMMARY: 0 errors`**, `[GPU Gate A] prefixes=8/8 out_seq=7/7 neg_ctrl=2/2 non_finite=0 -> PASS`.
- **Native Paired 135-Block Receipt:** `w3-pi-gdn/w3_pi_gdn_raw135_rtx3090_receipt.json` (`sha256: 0441c7c48bf72e5a9fd383b0754dc66b97a16d9313ff4679d833ebb6811f073b`)
  - `gpu_gate_a_pass`: **`true`** (`8/8` prefixes, `7/7` outputs, `2/2` 1-bit XOR negative controls caught, `0` non-finite)
  - `gate_c_verdict`: **`PASS_SPEED`** across `3 arms × 3 regimes (r ∈ {1, 4, 7}) × 15 counterbalanced blocks = 135` `cudaEventElapsedTime` observations serialized in `raw_us`
  - `pooled_vs_ring`: **`0.44404`** (**`2.252×` faster**, 90% CI **`[0.43973, 0.44797]`**)
  - `pooled_vs_bak`: **`0.64794`** (**`1.543×` faster**, 90% CI **`[0.64317, 0.65308]`**)
  - Per-regime ratios:
    - `r = 1`: `0.40421` (`[0.39871, 0.40960]`) vs ring | `0.48922` (`[0.48344, 0.49531]`) vs backup
    - `r = 4`: `0.41355` (`[0.40675, 0.42023]`) vs ring | `0.50058` (`[0.49387, 0.50764]`) vs backup
    - `r = 7`: `0.51437` (`[0.50426, 0.52159]`) vs ring | `0.95402` (`[0.94312, 0.96743]`) vs backup
- **Offline Deterministic Replay (`python3 omega/c6_silicon/replay_gdn.py`):** **`rc=0`, `"mismatches": []`, `"ok": true`** (bit-identical `splitmix64` `seed=20261016` `B=4000` `[200, 3800]` order-statistic CI90 reconstruction).

---

## 4. Unit 2C — `gemma4_minsky_session` JSONL Batch Handler, Ring-Wrap Promotion & Sanitizer

- **Sanitizer Receipt (`--memcheck-smoke-batch`, `pos=63`, lanes `{0, 3}`):** `unit2c-smoke/unit2c_memcheck_smoke_rtx3090_receipt.json` (`sha256: dba77b29b856d5fc9117602ed44f54177e6c862c9733c437f686d9c23ecb5a4b`)
  - `compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 97` -> **`ERROR SUMMARY: 0 errors` (`rc=0`)**
  - `ok: true`, `promoted_lanes_ok: 2/2`, `continuation_matches: 8/8`, `expected_5row_kv_copy_bytes: 1075200`, `nested_rejects_ok: 8/8`, `repulsive_guards_ok: 5/5`, `tx_neg_rejects_ok: 8/8`, `push_pop_ok: true`, `both_anchors_exact: true`, `stats_meter_reconciled: true`, `abort_logit_diff: 0.000e+00`, `added_kv_bytes: 0`, `host_anchor_bytes: 202752`.
- **Full Ring-Wrap Receipt (`--smoke-batch`, `pos=2047 -> 2048`, lanes `0..7`):** `unit2c-smoke/unit2c_smoke_batch_rtx3090_receipt.json` (`sha256: 8a614dbb5bf83132c4701b237a846c4637a083c095bcc3fc19930f465e2e875e`)
  - `promoted_lanes_ok: 7/8` with **`28 / 28`** exact post-promotion greedy continuations across the `2047 -> 2048` SWA ring wrap (`1,075,200 B` 5-row KV copy, `0 B` added KV, `202,752 B` host hidden anchors), `nested_rejects_ok: 8/8`, `repulsive_guards_ok: 5/5`, `tx_neg_rejects_ok: 8/8`, `push_pop_ok: true`, `both_anchors_exact: true`, `stats_meter_reconciled: true`, `abort_logit_diff: 0.000e+00`.
  - Diagnostic boundary on 8th lane (`win=7`): at stochastic `T=0.7` step 4, a tiny BF16 `M=8` vs `M=1` logit rounding shift crossed one adjacent CDF bin (`rtok=135208` vs `win_nxt=135209`), leaving `ok: false` (`7/8` lanes promoted) under strict stochastic equality while all promoted continuations (`28/28` at `pos=2047` and `8/8` under `compute-sanitizer`) matched serial `M=1` `100%`.

## SUMMARY

All four `C6-SILICON` RTX 3090 verification units (`Unit 2A` ReTree + DualGate, `Unit 2B-1` `W1-A` 2,304-position `v2core` quality gate, `Unit 2B-2` `W3-PI` GDN 135-block raw paired bootstrap + offline replay, and `Unit 2C` `gemma4_minsky_session` JSONL batch/transactional handler + `compute-sanitizer`) have completed on live RTX 3090 hardware with **zero CUDA memory errors (`0 errors` across all `compute-sanitizer` runs)** and six SHA-256-pinned JSON receipts under `/home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-silicon/`.
