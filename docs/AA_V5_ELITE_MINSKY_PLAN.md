# Minsky 9B for Artificial Analysis v5.0.2 — First-Principles Execution Plan (Rev 2)

> **Status:** Locked Doctrine (incorporating Socratic audit of `/home/omen/reports/Minsky 9B for Artificial Analysis.md` + verified live receipts from `2026-12-17`).  
> **Core Thesis:** Keep the `Qwen/Qwen3.5-9B` backbone and existing Layer 2c specialists frozen. First prove **Trophy 1**: `Minsky-9B` beats larger peers (`Qwen3.8-27B = 20`, `Qwen4-35B-A3B = 25`) on identical unseen execution workflows at a declared single-GPU budget. Only after clearing the paired blind gate (`>= +4 pp`, `90%` paired CI `> 0`, retention intact) port the verified runtime + adapter recipe to a larger trunk (`Qwen4-35B-A3B` / `DeepSeek-V4.1-Flash` / `Kimi-K3.1-Pro`) for **Trophy 2 (`47+`, #1 OSS)**.

---

## 1. Exact AA v5.0.2 Gap Anatomy (Why Execution First)

Verified December 17, 2026 AA v5.0.2 open-weight standings:
- **Open-weight leader:** `Kimi K3.1 Pro` (**`47`**) > `DeepSeek V4.1 Flash 1214 Max` (**`41`**) > `Qwen4-35B-A3B xhigh` (**`25`**) > `Qwen3.8-27B xhigh` (**`20`**).
- **Three execution benchmarks account for `58–60%` of the entire Qwen → Kimi gap (`12.67` modeled points):**

| AA v5.0.2 Execution Test | Weight | `Qwen4-35B-A3B` | `Kimi K3.1 Pro` | Modeled Gap | Protocol Constraint |
|---|---:|---:|---:|---:|---|
| **Terminal-Bench 4.1** | `10%` | `21.2%` | `68.2%` | `+4.70` pts | Live shell / repo repair, final env state graded |
| **Terminal-Bench-Science 0.1** | `15%` | `5.2%` | `34.3%` | `+4.365` pts | **30-second command timeout**, background jobs, exact units/files |
| **CritPt v2 Hard** | `10%` | `13.5%` | `49.5%` | `+3.60` pts | Offline Python, 50 turns, exact numerical/code deliverable |
| **Combined Primary Panel** | **`35%`** | — | — | **`+12.665` pts** | **58.3% of total 35B→Kimi gap (60.1% of 27B→Kimi)** |

- **Transfer & Separate Tracks:**
  - `FrontierCode-AA 2.0` (`15%`), `AA-Briefcase` (`15%`), `AutomationBench` (`5%`) = **+35%** adjacent tool/file/API workflows (measured separately for transfer).
  - `GDP.pdf` (`5%`) and `HLE-Diamond` (`10%`, includes 272 vision items — preserve multimodal endpoint!) = **no tools**, direct path.
  - **`AA-Omniscience v1.1` (`15%`)** = **strictly separate calibration track** (never bleed abstention into HLE/science!). Exact AA index formula:
    $$U_{\text{omni}} = 10\frac{C}{N} + 5\frac{P + A}{N - C} \quad (C < N)$$
    which has a **~48% break-even accuracy** (not `67%` from raw `+1/0/-2`). Sweep confidence thresholds on disjoint factual dev data *before* any abstention RL.

---

## 2. Core Minsky Control Law: Reversible KV vs. Monotonic World State

Our frozen `E_stem_think` saved `~4,500` generated tokens/question on `MMLU-Pro STEM` (`1,592` vs Stock `6,027`) — buying room for an independent check, recovery, and verification inside the original token budget.

The **single surgical skill** `E_exec_recover` (`1 × r=64` BF16 LoRA, SFT-first) must learn:
1. **Check before committing / STOP when already right:** Keep the first answer unless a concrete test, invariant, missing field, or disagreement challenges it. Never spoil a valid answer.
2. **Distinguish reversible KV rollback from irreversible external actions:**
   - Opening a child frame (`<minsky_push>`), inspecting a 30s-timeout log / noisy traceback, popping the bulky output (`<minsky_pop>`), and retaining compact structured evidence (`<minsky_ret>` with `job_id`, `output_path`, `units`, `completion_status`) **restores KV/GDN state — it does NOT undo files or running processes on disk**.
   - Train **paired counterfactuals** on the same prefix: *(completed CSV file → reopen, verify units/rows, submit once)* vs *(still-running job → poll)*; *(already-correct → STOP)* vs *(failed invariant → run second method)*.
3. **On-policy SCoRe repair + strict action-only loss masking:**
   - Run **frozen `Qwen3.5-9B`** on training workflows first to capture its **real mistakes**.
   - Ask **`moonshotai/Kimi-K3.1-Pro`** (the actual `#1` AA open-weight model, live on free Baseten credits) for the **smallest evidence-grounded recovery** at the failure step; cross-check independently.
   - Mask **100% of failed demonstration tokens, raw tool outputs, and automatic `<minsky_ret>` returns** out of SFT loss; assert the final action survives without truncation.

---

## 3. Mandatory Bugs Fixed & Trace-Integrity Gates (Before Bulk Distillation)

| Bug / Hazard | Mandatory Fix (Verified in Code) |
|---|---|
| `GPQA-Diamond` `n=55` all-`A` filter (`modal_vllm_crown_eval.py:213`) | Accept all 4 choices `in ("A","B","C","D")` (`n=198`), invalidate old `n=55` score, re-run paired Stock + reserved-finish + `E_stem_think`. |
| `E_stem_10choice_phd` A–D letter skew (`218/250`) | Balance positions uniformly before blind solving; test option-permutation invariance on MMLU-Pro STEM. |
| Parser leaking unfinished `<think>` (`train_layer2b_specialist.py:71–122`) | Enforce `require_think_close=True` on all thinking evals; score missing `</think>` finals as misses (zero regex rescue from `<think>`). |
| RL `4,608` post-scoring clip (`train_crown_thinking.py`) | Never truncate rewarded completion after scoring; verify final action survives; keep SFT checkpoint as baseline comparator. |
| `nvme_expert_runtime.py` serving mismatch | Preserve trained thinking mode, isolate caches per adapter, allow `A → B → A` repeat calls (`max_calls_per_expert=3`), pass prior evidence, keep base weights immutable. |
| Host Python execution & weak graders (`build_aa_v5_elite_traces.py`) | Disposable isolated temp sandbox (`env -i`, `RLIMIT_AS`/`RLIMIT_CPU`/`RLIMIT_FSIZE`, no `/home/omen` secrets/network); **independent withheld tests**; `<= 0.1%` (4-sig-fig) numerical tolerance; verify actual deliverable files & `expected_total`; zero substring matching (`199` vs `1999`); **deliberate-corruption unit test** proving every bad output is rejected. |
| Stride-3 decontam missing GPQA/HLE (`build_layer2b_datasets.py:88`) | Check **every** 13-word window (`stride=1`), include MMLU-Pro, AIME, MATH-500, LCB, GPQA-Diamond, HLE, and AA-Omniscience-Public, emit versioned manifest + SHA-256 dataset hashes. |

---

## 4. Phased Execution Pipeline & Strict Verdict Gates

### Step 0 — Receipt Repair, GPQA (`n=198`), Reserved-Finish Control & Paired Rescues/Losses (~5 min, `~$1.50` Modal `gnng`)
- Fix `GPQA-Diamond (n=198)` loader + visible-final-only grading.
- Run fast split `stock_9b` workers + **reserved finalization window (`</think>` forced wrap-up)** control + **MMLU-Pro option-permutation check** + **`composite_2spec_handoff` (`E_math -> E_code`, `n=30`)** reusing already-saved `modal_worker_{stem,math,code}_receipt.json`.
- Report exact **paired rescues vs losses** on every ID (`modal_step0_paired_receipt.json`).

### Step 1 — Grader Corruption Gate + Pre-SFT Failure Diagnostic on Frozen `9B` (~$1 Modal / `$0` local)
- Build isolated-sandbox micro-benchmark (`48` disjoint dev tasks: `16` CLI/repo w/ withheld tests, `16` 30s-timeout science terminal w/ background job state, `16` offline Python physics w/ `<= 0.1%` checks).
- **Gate 1a (Grader Corruption Test):** Deliberately corrupt code, units, file paths, duplicate rows, `101.4 vs 100.0`, and `"199" vs "1999"` — MUST achieve **100% rejection** before proceeding.
- **Gate 1b (Frozen `9B` Diagnostic):** Run frozen `Qwen3.5-9B` (with and without reserved finish) on the `48` dev tasks. Tally exact failure modes: *(a) missing/late final, (b) zero valid candidates, (c) valid candidate discarded* — and log cost/attempt.

### Step 2 — On-Policy `Kimi-K3.1-Pro` Multi-Turn Recovery Distillation (`~$5–$8` free Baseten credits)
- **320 distinct verified families** (100% family-grouped splits, SHA-256 hashed, 13-word decontaminated):
  - `120` scientific workflows (`60` 30s-timeout terminal w/ paired completed-vs-running world-state counterfactuals + `60` offline Python numerics w/ `<= 0.1%` & dimensional checks)
  - `120` CLI/repository repairs (frozen `9B` on-policy failure → `Kimi-K3.1-Pro` recovery → Fail-on-Base + **independent withheld test** pass)
  - `40` file/API/reconciliation state tasks (actual deliverable + `expected_total` verified)
  - `40` already-correct **STOP controls** (zero unnecessary intervention!)
- Record exact teacher calls (`Kimi-K3.1-Pro` primary + `DeepSeek-V4.1-Flash-1214-Fast` verifier) and strict **action-only loss masks**.

### Step 3 — Train ONE `E_exec_recover` (`r=64`, SFT-First) & Paired Blind Evaluation Gate (`~$5–$10` Modal `gnng`)
- Train **1 × `r=64` BF16 LoRA** (`lr=3e-5`, 2 epochs w/ held-out validation early stopping, action-only loss mask), **freezing the SFT checkpoint before any RL**.
- **Paired Blind Gate** (identical time, turn, tool, and token budgets; visible-final-only scoring; family-clustered paired bootstrap):
  - `Arm 1`: Frozen `Qwen3.5-9B` + reserved finish + clean retry
  - `Arm 2`: Frozen `Qwen3.5-9B` + `E_exec_recover` (flat prefill)
  - `Arm 3`: Frozen `Qwen3.5-9B` + `E_exec_recover` + Minsky physical `HYBRID_Q8` rollback
- **Weighted Primary Score:** `(10 × CLI + 15 × SciTerm + 10 × OfflineSci) / 35`.
- **Promotion Rule (Verdict Gates v2):** Double down / split specialists ONLY if observed lift **`>= +4.0 pp` AND lower bound of paired 90% CI `> 0`**, with STEM/code/factual retention intervals excluding regression beyond predeclared margins (using exact one-sided binomial risk bounds when zero regressions occur).
- **Separate Calibration Track:** Run confidence-threshold sweep on frozen `9B` using the exact nonlinear AA Omniscience formula (`10·C/N + 5·(P+A)/(N-C)`) on disjoint factual QA (`n=120`) under a recall floor before deciding whether `E_omni_cal` needs any RL.

## SUMMARY
- Replaced blind 5-specialist static SFT with a diagnostic-first, bug-fixed **single `E_exec_recover` (`r=64`) SFT-first** execution pipeline distilled on-policy from **`Kimi-K3.1-Pro` (`#1` OSS, `47 pts`)** inside an isolated sandbox with withheld tests, paired world-state/stop counterfactuals, and strict Verdict Gates v2 paired bootstrap criteria.
