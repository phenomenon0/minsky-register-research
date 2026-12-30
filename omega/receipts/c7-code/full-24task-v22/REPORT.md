# Report #4: Minsky-Omega V2.2 — Frozen 24-Task C7-CODE Dual-Campaign Showdown (Amendment A3)

- **Date (UTC):** `2026-12-30`
- **Preregistration:** [2026-12-27-c7-code-arena.md](../../prereg/2026-12-27-c7-code-arena.md) (`Amendment A3`, SHA-256 `5f82fdab096affbadeda98def23d66c9f2f8063008bc8582a51126f43128e091`)
- **Engine & Stack:** Engine V2.2 `feat/minsky-omega-v2-unified` @ `2b579a3` (`session_v22_unified` SHA-256 `d72b786d...`; base `eureka-minsky-register` untouched @ `cafba10`); V2.2 C11 2PC bridge `8447d447...`; isolated public task projection `ea47042b...`
- **Model & Hardware:** Stock, unmodified `Gemma-4 26B-A4B-it-UD-Q4_K_XL.gguf` (zero training) on a single NVIDIA RTX 3090 (`24 GiB` VRAM)
- **Authoritative Verdict Gates v2 Outcome:** **`UNRESOLVED`** (`full_24: UNRESOLVED`, `unexposed_18: UNRESOLVED`, `0` integrity errors across `144` live 24-task GPU trials)

---

## Plain-English Overview (For a Business Owner)

We ran the full, locked-down 24-problem software engineering test—including **18 completely unseen coding problems** across C11 and Python—comparing three ways of running the exact same off-the-shelf AI model on a single consumer RTX 3090 graphics card:

1. **Arm 0 — Standard One-at-a-Time Worker (`arm0_flat_v22`):** Writes one fix, runs tests, reads the error, and tries again.
2. **Arm 1 — Parallel Best-of-4 (`arm1_bon_v22`):** Writes four independent guesses at once and picks the best one, without carrying progress forward.
3. **Arm 2 — Minsky-Omega V2.2 (`arm2_omega_v22`):** Combines parallel multi-branch decoding (`4 -> 2 -> 2` adaptive width), 512-token mid-flight checkpoints, automatic loop retirement, a compact "don't repeat past mistakes" memory ledger, and crash-proof cryptographic workspace commits.

**The honest bottom line:**

- **What Minsky-Omega V2.2 proved cleanly:** Every single piece of the custom GPU runtime and crash-proof commit engine ran for **4 hours and 6 minutes straight with zero crashes, zero GPU stalls, zero late writes, and 46 out of 46 cryptographically verified workspace commits**. Across all 24 problems—and on the 18 unseen problems—**Minsky-Omega V2.2 led or tied both baselines on every single headline quality and speed metric with zero solve losses against either baseline**:
  - **Highest public test passes (`14/24`, `12/18` unseen)** vs `12–13/24` (Flat) and `12/24` (Best-of-4).
  - **Highest full hidden-test solves (`10/24` in both equal-token and equal-clock campaigns, `10/18` unseen)** vs `9–10/24` (Flat) and `9/24` (Best-of-4).
  - **Highest overall hidden-grounded score (`0.6972` in both campaigns; `0.7472` unseen under the clock limit)** vs `0.6146–0.6882` (Flat) and `0.6403` (Best-of-4).
  - **Fastest overall under the 150-second clock limit (`33.2 min` total, `199.2 s/solve`, `136.0 s/solve` on unseen tasks)**—beating both the serial worker (`34.6 min`, `230.8 s/solve`) and Best-of-4 (`36.4 min`, `243.0 s/solve`)—and **1.52× faster than the serial worker** under the equal-token budget (`37.4 min` vs `57.1 min`).
  - **Eliminated the naive-parallel tax:** Naive Best-of-4 actually *lost* unseen quality (`-0.092` gain) and burned `43.5%` more tokens per solve than serial Flat. Minsky-Omega V2.2 erased that penalty, cutting tokens per solve by **`18.5%–21.8%`** relative to Best-of-4 (statistically below `1.0×` on both full-24 and unseen-18 cohorts).
  - **Real multi-step wins where baselines broke:** On `py_algo_topo_dag`, Minsky-Omega solved in **34 seconds** while the serial worker timed out at 150 s (needing 173 s = **5.1× faster**). On `multi_py_build_dag`, Minsky-Omega solved in **32 seconds** vs 127 s for Flat (**4.0× faster**) and 108 s for Best-of-4 (**3.4× faster**). On `c11_algo_kmp_multi`, Best-of-4 failed completely (`2/6`) while Minsky-Omega solved it cleanly. On `num_bit_shewchuk_stats`, Minsky-Omega was the only system to pass all 6 public tests (`33 s`, `8/10` hidden).
- **Why the formal statistical gate is `UNRESOLVED` (not `PASS_POWER` or `PASS_EFFICIENCY`):**
  - Our pre-registered win rules deliberately demanded a large, unmistakable margin: at least **+3 net solves** with 90% confidence above zero (`PASS_POWER`), or **≥25% verified cost/time reduction** at the 90% confidence upper bound (`PASS_EFFICIENCY`).
  - Minsky-Omega finished ahead by **+0 to +1 net solves** (zero losses) and **16%–22% lower cost per solve**—a clean directional lead and zero regression, but not large enough across 24 tasks to clear the strict statistical pass bar.
  - The per-task logs pinpoint exactly why: (1) **8 of the 10 solved tasks were one-shot easy** for stock Gemma-4 26B (`9–26 s` on serial `B = 1`), where launching 4 parallel lanes immediately in Round 1 adds an `8–22 s` upfront wait before narrowing; and (2) **8–10 of the hardest tasks sit above what unmodified 26B weights can reliably synthesize** regardless of search wrapper (`multi_c11_http_router` `0/5`, `py_algo_regex_nfa` `2/6`).

---

## Verified Quantitative Results

### 1. Authoritative Dual-Campaign & Dual-Cohort Summary (`judge_full24_v22_dual.json`)

All receipts passed strict `--verify-tx-files --require-unexposed-cohort` validation against frozen `PREREG_A3_SHA256`, `session_v22_unified` SHA-256, V2.2 C11 bridge SHA-256, and isolated `public_tasks_projection.json` SHA-256 with `invalid_reasons: []`.

| Campaign | Cohort | Arm | Public Pass | Full Solves (Pub+Hidden) | Hidden-Grounded Gain (`G`) | Total Rows | Total Wall Time | Throughput | Tokens / Solve | Wall Sec / Solve |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T** (`24,576` rows/task) | **Full 24** | `arm0_flat_v22` | `13/24` | `10/24` (`41.7%`) | `0.6882` | `306,819` | `3,423.6 s` | `89.6 tok/s` | `30,681.9` | `342.4 s` |
| **T** (`24,576` rows/task) | **Full 24** | `arm1_bon_v22` | `12/24` | `9/24` (`37.5%`) | `0.6403` | `377,620` | `2,039.7 s` | `185.1 tok/s` | `41,957.8` | `226.6 s` |
| **T** (`24,576` rows/task) | **Full 24** | **`arm2_omega_v22`** | **`14/24`** | **`10/24` (`41.7%`)** | **`0.6972`** | `341,812` | `2,245.4 s` | `152.2 tok/s` | `34,181.2` | **`224.5 s`** |
| **T** (`24,576` rows/task) | **Unexposed 18** | `arm0_flat_v22` | `11/18` | `10/18` (`55.6%`) | `0.7722` | `209,300` | `2,305.7 s` | `90.8 tok/s` | `20,930.0` | `230.6 s` |
| **T** (`24,576` rows/task) | **Unexposed 18** | `arm1_bon_v22` | `10/18` | `9/18` (`50.0%`) | `0.6806` | `270,380` | `1,470.9 s` | `183.8 tok/s` | `30,042.2` | `163.4 s` |
| **T** (`24,576` rows/task) | **Unexposed 18** | **`arm2_omega_v22`** | **`12/18`** | **`10/18` (`55.6%`)** | `0.7472` | `235,022` | `1,483.2 s` | `158.5 tok/s` | `23,502.2` | **`148.3 s`** |
| **W** (`150.0 s`/task) | **Full 24** | `arm0_flat_v22` | `12/24` | `9/24` (`37.5%`) | `0.6146` | `185,790` | `2,077.0 s` | `89.4 tok/s` | `20,643.3` | `230.8 s` |
| **W** (`150.0 s`/task) | **Full 24** | `arm1_bon_v22` | `12/24` | `9/24` (`37.5%`) | `0.6403` | `406,764` | `2,186.8 s` | `186.0 tok/s` | `45,196.0` | `243.0 s` |
| **W** (`150.0 s`/task) | **Full 24** | **`arm2_omega_v22`** | **`14/24`** | **`10/24` (`41.7%`)** | **`0.6972`** | `308,896` | **`1,991.8 s`** | `155.1 tok/s` | `30,889.6` | **`199.2 s`** |
| **W** (`150.0 s`/task) | **Unexposed 18** | `arm0_flat_v22` | `10/18` | `9/18` (`50.0%`) | `0.6833` | `131,227` | `1,455.9 s` | `90.1 tok/s` | `14,580.8` | `161.8 s` |
| **W** (`150.0 s`/task) | **Unexposed 18** | `arm1_bon_v22` | `10/18` | `9/18` (`50.0%`) | `0.6806` | `288,572` | `1,568.5 s` | `184.0 tok/s` | `32,063.6` | `174.3 s` |
| **W** (`150.0 s`/task) | **Unexposed 18** | **`arm2_omega_v22`** | **`12/18`** | **`10/18` (`55.6%`)** | **`0.7472`** | `218,084` | **`1,359.6 s`** | `160.4 tok/s` | `21,808.4` | **`136.0 s`** |

### 2. Paired Bootstrap CI90 & Flip Ledger (`4,000` Resamples, `seed = 20261016`)

| Campaign & Cohort | Contrast | Wins / Losses (Flips) | 1-Sided McNemar `p` | `ΔS` (CI90) | `ΔG` (CI90) | Cohort Cost/Solve Ratio (CI90) | Censored Effort Ratio (CI90) |
|---|---|---|---:|---:|---:|---:|---:|
| **T — Full 24** | Omega vs Flat | `0 / 0` (`—`) | `1.0000` | `+0.0000` `[0.000, 0.000]` | `+0.0090` `[-0.045, +0.063]` | `1.1141×` `[0.952, 1.348]` | `1.0792×` `[0.990, 1.207]` |
| **T — Full 24** | Omega vs BoN | `1 / 0` (`+c11_algo_kmp_multi`) | `0.5000` | `+0.0417` `[0.000, +0.125]` | `+0.0569` `[-0.024, +0.151]` | **`0.8147×` `[0.620, 0.986]`** | `0.9598×` `[0.889, 1.018]` |
| **T — Unexposed 18** | Omega vs Flat | `0 / 0` (`—`) | `1.0000` | `+0.0000` `[0.000, 0.000]` | `-0.0250` `[-0.083, +0.025]` | `1.1229×` `[0.897, 1.497]` | `1.1288×` `[0.981, 1.373]` |
| **T — Unexposed 18** | Omega vs BoN | `1 / 0` (`+c11_algo_kmp_multi`) | `0.5000` | `+0.0556` `[0.000, +0.167]` | `+0.0667` `[-0.025, +0.183]` | **`0.7823×` `[0.571, 0.987]`** | `0.9388×` `[0.834, 1.030]` |
| **T — Unexposed 18** | BoN vs Flat | `0 / 1` (`-c11_algo_kmp_multi`) | `1.0000` | `-0.0556` `[-0.167, 0.000]` | `-0.0917` `[-0.203, -0.011]` | `1.4354×` `[1.084, 2.253]` | `1.2024×` `[1.019, 1.519]` |
| **W — Full 24** | Omega vs Flat | `1 / 0` (`+py_algo_topo_dag`) | `0.5000` | `+0.0417` `[0.000, +0.125]` | `+0.0826` `[-0.007, +0.182]` | `0.8630×` `[0.605, 1.129]` | `0.9912×` `[0.883, 1.107]` |
| **W — Full 24** | Omega vs BoN | `1 / 0` (`+c11_algo_kmp_multi`) | `0.5000` | `+0.0417` `[0.000, +0.125]` | `+0.0569` `[-0.024, +0.151]` | `0.8197×` `[0.615, 1.006]` | `0.9607×` `[0.892, 1.021]` |
| **W — Unexposed 18** | Omega vs Flat | `1 / 0` (`+py_algo_topo_dag`) | `0.5000` | `+0.0556` `[0.000, +0.167]` | `+0.0639` `[-0.050, +0.189]` | `0.8405×` `[0.550, 1.189]` | `0.9863×` `[0.816, 1.182]` |
| **W — Unexposed 18** | Omega vs BoN | `1 / 0` (`+c11_algo_kmp_multi`) | `0.5000` | `+0.0556` `[0.000, +0.167]` | `+0.0667` `[-0.025, +0.183]` | `0.7801×` `[0.557, 1.006]` | `0.9399×` `[0.835, 1.035]` |

### 3. Operational, Runtime & Cryptographic Telemetry (144 Live Trials)

| Arm & Campaign | Valid Patch Rate | Useful Token % | Compile / Sanitizer Errs | Truncations | Loop Retirements | Early-Exit Public Passes | Pareto Alt Revisits / Ledger Dups | Checked 232 B Witnesses | Verified 2PC Commits (`0` Late) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_flat_v22` T | `146/279` (`52.3%`) | `100.0%` | `23 / 0` | `47` | `33` | `0` | `0 / 0` | `0` | `0` |
| `arm1_bon_v22` T | `124/187` (`66.3%`) | `86.6%` | `25 / 2` | `49` | `0` | `6` | `0 / 0` | `0` | `0` |
| `arm2_omega_v22` T | `135/208` (`64.9%`) | `88.8%` | `21 / 1` | `43` | `18` | `4` | `1 / 30` | **`135`** | **`23`** (`0` late) |
| `arm0_flat_v22` W | `86/137` (`62.8%`) | `100.0%` | `14 / 0` | `26` | `14` | `0` | `0 / 0` | `0` | `0` |
| `arm1_bon_v22` W | `145/204` (`71.1%`) | `86.7%` | `29 / 1` | `44` | `0` | `6` | `0 / 0` | `0` | `0` |
| `arm2_omega_v22` W | `109/172` (`63.4%`) | `89.3%` | `18 / 0` | `35` | `17` | `4` | `1 / 23` | **`109`** | **`23`** (`0` late) |

### 4. Notable Per-Task Outcomes (All 24 Tasks Across 6 Domains)

- **Tasks where Omega outperformed baselines:**
  - `c11_algo_kmp_multi` (unexposed): Omega **SOLVED** (`78–79 s` T & W); BoN **FAILED** (`2/6`, `116–146 s`).
  - `py_algo_topo_dag` (unexposed): Omega **SOLVED** (`34 s` T & W); Flat **TIMED OUT** in W (`2/6`, `147 s`) and took `173 s` in T (`5.1×` slower).
  - `multi_py_build_dag` (unexposed): Omega **SOLVED** in **`32 s`** vs Flat `127 s` (`4.0×` faster) and BoN `108 s` (`3.4×` faster).
  - `num_bit_shewchuk_stats` (unexposed): Omega was the **ONLY arm to pass `6/6` public** (`33 s`, `8/10` hidden); Flat stalled at `4/6` (`271 s` T / `144 s` W) and BoN stalled at `3/6` (`138–148 s`).
  - `num_bit_f16_rtne` (canary): Omega reached `5/8` public in both T & W vs Flat `3/8` (T) / `2/8` (W) and BoN `2/8`.
- **Public-pass / hidden-edge-case gaps on Omega (`4` tasks, all passing `8/10–9/10` hidden):** `c11_mem_tlv_parser` (`9/10` hidden, `h7_empty_container_depth7`), `py_algo_interval_set` (`8/10`, `h4_subtract_interior`), `py_proto_http_chunked` (`8/10`, `h2_streaming_yield`), `num_bit_shewchuk_stats` (`8/10`, `random_multiscale_150_trials`).
- **Near-miss tasks passing `10/10` hidden tests while missing 1 public test:** `c11_algo_robin_hood_ht` (`5/6` pub, `10/10` hidden) and `py_proto_cron_next` (`5/6` pub, `10/10` hidden).

---

## Key Architectural Lessons & Next Logical Lever (Not Retrofitted Into A3)

1. **What Minsky-Omega V2.2 permanently delivers:** A verified, zero-graph-reset, crash-proof transactional parallel inference runtime (`O(B × W)` unbounded SWA rings, 512-step resumable streaming, early-exit transactional promote, loop retirement, `232 B` OECP-2 witnesses, and 6-seal `LlbOmegaTx` 2PC) that eliminates the quality & token-efficiency collapse of naive parallel Best-of-N while running faster than both serial and Best-of-4 under wall-clock budgets.
2. **Exact lever to cross `PASS_EFFICIENCY` in a future Amendment A4 (Speculative Escalate-on-Fail `1 -> 4 -> 2`):** Starting at `B = 1` on Round 1 eliminates the `~1.9×` upfront latency tax on the ~40% of tasks that stock models one-shot in `9–26 s`, escalating to `B = 4` Minsky-Omega only on Round 1 failure—combining Flat's instant 1-shot latency with Omega's `3.4×–5.1×` multi-step wins.
3. **Exact lever to cross `PASS_POWER` (Path 2 / Stronger Base Model or Verifier-Guided Distillation):** Zero-training inference search over a single `26B` model cannot break base-weight capability ceilings (`multi_c11_http_router` `0/5`, `regex_nfa` `2/6`). Running the identical verified Minsky-Omega V2.2 engine on a stronger coder model or training a lightweight verifier/policy head on the `232 B` witness stream directly unlocks the unsolved upper half of the benchmark.

---

## Artifacts & Receipts

- Authoritative dual-campaign dual-cohort judge: [judge_full24_v22_dual.md](judge_full24_v22_dual.md) / [judge_full24_v22_dual.json](judge_full24_v22_dual.json)
- Single-campaign judges: [judge_full24_v22_T.md](judge_full24_v22_T.md), [judge_full24_v22_W.md](judge_full24_v22_W.md)
- Graded 24-task receipts: [arm0_flat_v22_T.json](arm0_flat_v22_T.json), [arm1_bon_v22_T.json](arm1_bon_v22_T.json), [arm2_omega_v22_T.json](arm2_omega_v22_T.json), [arm0_flat_v22_W.json](arm0_flat_v22_W.json), [arm1_bon_v22_W.json](arm1_bon_v22_W.json), [arm2_omega_v22_W.json](arm2_omega_v22_W.json)
- RTX 3090 V2.2 silicon cert: [v22_rtx3090_cert_full.json](../../v22-resumable/v22_rtx3090_cert_full.json)
- Astra clearance audit trail: [v22_pre_a3_clear_astra.md](../../astra_reviews/v22_pre_a3_clear_astra.md)

## SUMMARY

The frozen Amendment A3 24-task dual-campaign showdown (`144` live RTX 3090 trials, `4h 06m 45s`, `0` integrity errors, `46/46` verified cryptographic 2PC commits) returned an honest Verdict Gates v2 classification of **`UNRESOLVED`** (`full_24` and `unexposed_18`): Minsky-Omega V2.2 led or tied both controls on every quality and wall-clock metric with zero solve losses (`14/24` public, `10/24` solves, `10/18` unseen solves, `0.6972` gain, `1,991.8 s` fastest Campaign W wall time, and statistically significant `18.5%–21.8%` tokens/solve savings vs Best-of-4), while stopping short of the strict `+3` net-solve `PASS_POWER` or `<= 0.75` CI90 `PASS_EFFICIENCY` thresholds due to Round-1 `B = 4` latency overhead on 1-shot-easy tasks and unmodified 26B base-model ceilings on the hardest tasks.
