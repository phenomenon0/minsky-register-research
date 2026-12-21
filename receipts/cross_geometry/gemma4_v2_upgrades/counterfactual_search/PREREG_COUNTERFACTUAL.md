# Pre-Registration — Upgrade #2: Two-Tier Pre-Question Counterfactual Multi-Branch Search + Discriminative Executable Verification (Stock Gemma-4 26B-A4B `Q4_K_XL`)

- **Frozen Date (UTC):** 2026-12-21 (strictly prior to ANY GPU execution)
- **Experiment Directory:** `/home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/counterfactual_search/`
- **Target Model:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (Stock `Q4_K_XL`, **ZERO training / ZERO LoRA**, deterministic greedy decoding `temperature=0.0`)
- **Session Runtime:** Configurable `--session-bin` (baseline verified native CUDA runtime `/var/tmp/eureka-gemma4-minsky/gemma4_minsky_session`, `fold=1`, `ctx_cap=12288`, `0` memcheck errors; compatible with upgraded `Paged-SWA-CoW` + `MTP` binary drop-in)
- **Hardware & Cost:** Local single RTX 3090 (24 GB VRAM) under mandatory dual GPU locks (`flock -w 300 /tmp/bend-bench.lock flock -w 300 /tmp/llb-gpu-bench.lock`), **`$0.00` cloud spend**.
- **Theoretical Grounding:** `Minsky-Runtime-Strategy.pdf` §3 (*How to precondition a search — Where to put the fork*) & §8 (*Scaling intelligence with the same core — verified solve rate vs oracle coverage*), evaluated strictly under **Verdict Gates v2** (`~/agent-lib/entries/verdict-gates-v2.md`).

---

## 1. Suite A — Official AIME 2025 (`n=30` Exact Integer Gold `0..999`)

- **Frozen Eval-Only Dataset:** `/home/omen/minsky-register-research/receipts/aime2025_problems.json` (`count=30`, `dataset_sha256=9d3360ed5cde280192cbd7666e2c740478a59371a80e098d247b7f29445b85c7`). Strictly eval-only (TDB); zero per-problem prompt tuning.
- **Engine Parameters:** `ctx_cap=12288`, `fold=1`, `B=2048` generated tokens per attempt/branch, total generated ceiling `<= 6144` (`3 * B`), `DECJZ` Stage-2 reserve `rf_toks=256` (`max_think_tokens=1792`, `rf_suffix="<channel|>\nFinal Answer: "`) for ALL pure-reasoning arms (Arms 1, 2, 3A).
  - *Amendment 1 (2026-12-21, pre-full-run after 1-problem RPC canary):* For the clearly separated tool-augmented Python adjudicator branch **Arm 3B Branch 3B** only, allocate `max_think_tokens=1536, rf_toks=512` (exact same `B=2048` total ceiling, `rf_suffix="<channel|>\n```python\n"`) with a concise no-comment script instruction so generated Python scripts are not truncated mid-function before `print("ANSWER=...")`. Zero changes to Arms 0, 1, 2, or 3A; 1-problem canary discarded before the clean 30-problem run.
- **Exact Deterministic Grading:** Reuses `benchmarks/eval_aime2025.py`'s strict integer extractor extended natively for Gemma-4 `<channel|>` (ignoring everything inside unclosed thought blocks, extracting the last valid integer `0..999` in `\boxed{...}` / `\fbox{...}` or explicit `Final Answer:` line post-`<channel|>`).

### Suite A Arms (Strict Anti-Confound Separation)

| Arm | Budget / Branch | Total Ceiling | `DECJZ` (`rf_toks=256`) | Physical `PUSH`/`POP` | Pre-Question Framing | Tools |
|---|---:|---:|---|---|---|---|
| **Arm 0 — Single-Shot Vanilla Default** | `2048` | `2048` | NO (`rf_toks=0`) | NO | NO | `0` |
| **Arm 1 — Single-Shot `DECJZ`** | `2048` | `2048` | YES (`1792+256`) | NO | NO | `0` |
| **Arm 2 — Compute-Matched Flat 3-Attempt** | `2048` | `6144` | YES (`1792+256`) | NO (growing KV) | NO (post-Attempt 1) | `0` |
| **Arm 3A — Minsky Tier-1 Counterfactual 3-Branch (Pure)** | `2048` | `6144` | YES (`1792+256`) | YES (Tier-1 `slot=0`) | YES (before problem) | `0` |
| **Arm 3B — Minsky Tier-1 + Executable Python Adjudicator** | `2048` | `6144` | YES (`1792+256`) | YES (Tier-1 `slot=0`) | YES (before problem) | Isolated 5s Python (disagreements/missing only) |

### Suite A Protocol Rules (Frozen)
1. **Tier-1 Early Checkpoint (`PUSH(slot=0)`):** Saved immediately after `<bos><|turn>system\n<|think|>\n{SYSTEM_PROMPT}<turn|>\n`, **BEFORE** any problem token is prefilled — directly implementing `Minsky-Runtime-Strategy.pdf` §3.
2. **Branch 1 (Direct Constructive):** Identical user prompt to Arm 1 (`<|turn>user\n{raw_prompt}<turn|>\n<|turn>model\n`). Provides a built-in **30/30 live GPU zero-drift canary** verifying `Arm 3 Branch 1 == Arm 1 (Arm 2 Attempt 1)` verbatim!
3. **Branch 2 (Pre-Question Counterfactual Alternative Representation):** `POP(slot=0)` back to Tier-1 (`~20 us`, `0 B` copy), re-`PUSH(slot=0)`, inject the domain-agnostic alternative-representation directive **BEFORE** `{raw_prompt}` so the model attends to every problem token through the counterfactual lens.
4. **Adaptive Early Exit (Identical across Arm 2, Arm 3A, Arm 3B):** If `a1 is not None and a2 is not None and a1 == a2`, commit `a1` immediately (`consensus_12_early_exit`, skipping Branch 3 and saving ~33% compute).
5. **Branch 3A (Pure-Reasoning Pre-Question Discriminative Adjudicator — `0` tools):** On disagreement or missing integer, `POP(slot=0)` back to Tier-1, inject ONLY the compact candidate integer(s) (`BOTH_VALID` / `ONE_VALID` / `NONE_VALID`) + discriminative verification directive BEFORE `{raw_prompt}` (no noisy failed traces!), generate with `DECJZ`, and apply the exact same deterministic `vote_three_candidates(a1, a2, a3)` rule as Arm 2.
6. **Branch 3B (Executable Python Adjudicator — Separate Row `Arm 3B`):** On disagreement or missing integer, `POP(slot=0)` back to Tier-1, ask Branch 3B to write a short self-contained Python 3 verification script printing `ANSWER=<int>`. Execute in an isolated disposable subprocess (`timeout=5s`, `RLIMIT_CPU=5s`, `RLIMIT_FSIZE=0`, empty temp cwd, sanitized env, no network). If Python returns a valid integer `0..999`, adopt it (`python_verified_match` if matching `a1`/`a2`, else `python_computed`); on execution failure, fall back strictly to Branch 3B's own `\boxed{}` answer or `a1`/`a2` (never peeking at Branch 3A, keeping total budget strictly `<= 6144`).
7. **Oracle Coverage (`Minsky-Runtime-Strategy.pdf` §8):** Report `any_branch_correct` alongside verified final accuracy for Arms 2, 3A, and 3B.

### Suite A Verdict Gates v2 Rules
- Paired exact two-sided McNemar test + 10,000-resample paired bootstrap 90% CI (`seed=20261221`, ratio-of-means estimand for KV & wall reductions).
- **Accuracy Rescue PASS:** Net rescues `>= +2/30` (`>= +6.7 pp`) OR exact McNemar `p <= 0.10` with positive delta.
- **Efficiency-at-Parity PASS (Arm 3A vs Arm 2):** `Arm 3A >= Arm 2` accuracy AND `>= 25.0%` reduction in mean peak KV OR wall time.
- Primary pure-reasoning apples-to-apples headline: **`Arm 3A` vs `Arm 2`** (both `0` tools, `<= 6144` tokens, `DECJZ`). Tool-augmented **`Arm 3B`** is always reported on a clearly labeled separate row.

---

## 2. Suite B — Official Dockerized Terminal-Bench 2.1 (`n=20` Frozen Manifest)

- **Frozen Manifest (UNCHANGED):** `/home/omen/minsky-register-research/experiments/gemma4_rollback_20task/tasks_20_manifest.json` (`sha256: 301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`) — 20 official `harborframework/terminal-bench-2.1` rootless Podman tasks (`0/20` solution leakage, `20/20` FAIL-ON-BASE).
- **Sandbox & Grading Hygiene:** Reuses `experiments/gemma4_rollback_20task/container_sandbox.py` verbatim. `/tests` NEVER exists inside any container during agent execution; official `/tests/test.sh` runs strictly post-selection ONCE for the official Arm score; `0` stray Podman containers verified post-run.
- **Read-Only Reference Baselines (Already Verified on Same Model & Manifest):**
  - `gemma4_arm0_vanilla` (`16` turns, `fold=0`, no `DECJZ`): `6/20` (`30.0%`), `mean_peak_kv=8541.1`, `mean_wall=47.90s`, `kv_exh=6`.
  - `gemma4_armA_decjz` (`16` turns, `fold=1`, `DECJZ`): `7/20` (`35.0%`), `mean_peak_kv=8106.2`, `mean_wall=41.21s`, `kv_exh=4`.
  - `gemma4_armC_selective_rb` (`16` turns, `fold=1`, `DECJZ` + selective rollback): `7/20` (`35.0%`), `mean_peak_kv=7865.7`, `mean_wall=47.24s`, `kv_exh=2`.

### Suite B New Compute-Matched Arms (`ctx_cap=12288`, `fold=1`, `DECJZ` `512+768`, `max_total_turns=28`)

1. **`gemma4_armA2_flat28` (Compute-Matched Flat 28-Turn Control):**
   - Exact same `28`-turn total ceiling (`16 + 12`), `DECJZ` (`max_think=512, rf_toks=768`), `fold=1`, NO physical `PUSH`/`POP`, NO container reset.
   - Shares the exact same 1-turn agent-initiated self-check gate upon `<done/>` (zero `/tests` access).
   - If still running at turn 16 (or after 4 consecutive failing/duplicate turns after turn 4, triggered at most once), appends the exact same strategy-rethink prompt flatly into its growing KV cache and continues up to turn 28 (or `kv_exhausted`).
2. **`gemma4_armD_counterfactual` (Minsky Two-Tier Counterfactual Multi-Branch Agent, `K=2`, `16 + 12 = 28` max turns):**
   - **Tier-1 Checkpoint (`PUSH(slot=0)`):** Saved immediately after system + initial timestamp-free workspace prompt, and advanced cleanly across up to `max_recon_turns = 2` initial read-only inspection turns ONLY when `exit_code == 0`, `not failed`, `cur_pos < ctx_cap // 3`, AND `podman diff` confirms `changed_paths=none` (guaranteeing 100% disk parity with a fresh container!).
   - **Branch 1 (Direct Strategy, up to `16` turns):** Runs standard `DECJZ`. Upon `<done/>`, runs a 1-turn agent-initiated on-disk verification self-check (strictly zero `/tests` access). If self-check passes (`exit_code == 0`, no error signatures, `changed_paths != none`) -> **COMMIT & STOP** (`0` Branch 2 cost on solved tasks!).
   - **Counterfactual Escalation Trigger (Zero Cheating):** Fires if Branch 1 (a) fails self-check or emits `<done/>` with `changed_paths == none`, (b) hits `kv_exhausted`, (c) hits `4` consecutive failing/duplicate/malformed turns after turn 4, or (d) reaches `branch1_max_turns = 16` without passing self-check.
   - **Physical Rewind + Branch 2 (Counterfactual Strategy, up to `12` turns):** Keeps `sb1` parked; calls physical GPU **`POP(slot=0)`** (`~20 us`!) erasing Branch 1's polluted context back to clean Tier-1; boots a **fresh Podman container `sb2`**; injects ONLY a compact 2-line diagnostic of Branch 1's failure + domain-agnostic counterfactual method directive; runs up to `12` turns with the identical self-check gate on `<done/>`.
   - **Zero-Cheating Deterministic Branch Selection (Strictly BEFORE any `/tests` copy):**
     1. If Branch 2 passed self-check (`b2_selfcheck_pass`) -> select `sb2`.
     2. Else if Branch 1 passed self-check (`b1_selfcheck_pass`) -> select `sb1`.
     3. Else if Branch 2 emitted `<done/>` with disk changes and Branch 1 did not -> select `sb2` (and symmetrically for Branch 1).
     4. Else if Branch 1 ended in `kv_exhausted`, `runtime_error`, zero disk changes, or trailing command failure while Branch 2 ended cleanly with disk changes -> select `sb2`.
     5. Else if Branch 1 ended cleanly with disk changes while Branch 2 did not -> select `sb1`.
     6. Else tie-break in favor of `sb2`.
     Official `/tests/test.sh` grades the **single selected container** for Arm D's official `passed` score. (Strictly post-hoc after selection & official grading, the unselected container's status may be logged ONLY as `diagnostic_unselected_branch_passed` for §8 oracle-coverage analysis, never influencing selection or Arm D's official score; both containers are immediately destroyed.)

### Suite B Verdict Gates v2 Rules
- Identical to `PREREG.md` / `PREREG_ARCH_MATRIX.md`:
  - **Accuracy Rescue PASS:** Net rescues `>= +2/20` (`>= +10.0 pp`).
  - **Efficiency-at-Parity PASS:** `treat_pass >= base_pass` AND `>= 25.0%` reduction in mean peak KV OR mean agent wall time (consistent ratio-of-means 90% paired bootstrap CI, `10,000` resamples, `seed=20261221`).
  - Paired exact two-sided McNemar `p` and 90% paired bootstrap CIs reported for `Arm D vs Arm A2`, `Arm D vs Arm A`, `Arm D vs Arm 0`, `Arm D vs Arm C`, and `Arm A2 vs Arm A`.
