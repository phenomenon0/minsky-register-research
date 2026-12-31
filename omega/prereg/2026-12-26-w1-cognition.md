# Pre-Registration: Wave 1 (`W1-C`) — Society-of-Mind Selective Continuation, Belnap Evidence Lattice & Evidence-Gated Workspace Escalation

- **Pre-Registration ID:** `2026-12-26-w1-cognition`
- **Date Frozen (UTC):** `2026-12-26` (strictly prior to any live Wave 1 GPU execution)
- **Branch:** `exp/omega-w1-cognition-bench` (`/home/omen/worktrees/minsky-omega-lab`)
- **Backbone & Decoding:** Stock `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`temp = 0.0` greedy, **ZERO fine-tuning / ZERO LoRA / ZERO problem-ID-specific rules**), `ctx_cap = 12288`, `fold_global_kv = 1` (`520 MiB` reserved flat folded KV: `400 MiB` SWA `C=2048` + `120 MiB` Global `K=V`).
- **Governance:** Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`), Astra Round 0 Forensic Guardrails (`omega/astra_reviews/round0_raw_astra.md` §§2.1–2.5, 4.3, 4.4, Experiments 2 & 3).

---

## 1. Unified 4-State Belnap Evidence Lattice & Incumbent-Preserving Partial Order

Every candidate claim or workspace $c$ maintains a monotonic evidence cell $E(c) = (S_c, R_c)$ with CvRDT join $E_1 \sqcup E_2 = (S_1 \cup S_2, R_1 \cup R_2)$ inducing four epistemic states:
- `UNKNOWN` ($S_c = \emptyset, R_c = \emptyset$)
- `SUPPORTED` ($S_c \neq \emptyset, R_c = \emptyset$)
- `REFUTED` ($S_c = \emptyset, R_c \neq \emptyset$)
- `CONFLICTED` ($S_c \neq \emptyset, R_c \neq \emptyset$)

### 1.1 Strict Separation of Execution Failure from Mathematical Refutation
An execution error in a verification script (`SyntaxError`, `IndentationError`, non-zero exit code, timeout, forbidden import, or missing `0..999` output) is recorded exclusively as `EvidenceKind.EXEC_ERROR` (`Feynman amplitude = 0.0`). It **never** enters $R_c$ for any incumbent candidate $c$ and **never** displaces a pure reasoning adjudicator branch.

### 1.2 Admissible Support Hierarchy & Incumbent Preservation
Among non-refuted `SUPPORTED` candidates ($R_c = \emptyset$), candidates are ordered by their highest admissible support tier:
1. **Tier 4 (`VERIFIED_SUPPORT`):** Clean isolated executable certificate (`ast.parse` valid, `exit_code == 0`, deterministic `0..999` witness within 5s `RLIMIT_CPU`, `RLIMIT_FSIZE = 0`) or passed read-only container self-check command (`exit_code == 0` on `WorkspaceState.CHANGED`).
2. **Tier 3 (`INDEPENDENT_CONSENSUS`):** $\ge 2$ reasoning branches independently supporting the same `0..999` answer (`consensus_12`, `majority_13`, `majority_23`).
3. **Tier 2 (`ADJUDICATOR_SUPPORT`):** Explicit discriminative adjudicator branch (`B3A`) that inspected prior candidate(s) and produced a closed-thought `0..999` judgment, or clean `<done/>` on `WorkspaceState.CHANGED` with zero trailing command failure.
4. **Tier 1 (`SINGLE_ASSERTION`):** Single non-adjudicator branch assertion (`B1` or `B2`), or non-degraded `WorkspaceState.CHANGED` workspace without `<done/>`.

**Incumbent Preservation Rule:** Whenever two candidates share identical `(epistemic_rank, max_support_tier, support_count)` (incomparable or tied evidence), the **earliest incumbent branch (`branch_order` minimum)** is strictly preserved. `tie_prefer_b2` is permanently retired.

---

## 2. Suite A — Official AIME 2025 (`n = 30`, Hard Cap `<= 6,144` Generated Tokens / Item)

### 2.1 Arms Under Test (Zero-Tool vs. Tool-Augmented Strictly Separated)
1. **`Arm2_Flat` (0-Tool Control, `<= 6,144` gen tok/item):** 3-attempt growing-KV flat baseline (`budget = 2,048` per attempt, `rf_toks = 256`, early exit when admissible `a1 == a2`).
2. **`W1A_SelectiveCont_Pure` (0-Tool Treatment — Astra Experiment 2 Causal Ablation, `<= 6,144` gen tok/item):**
   - Prefill system prompt (`pos = 48`), issue `PUSH(slot=0)`, run `B1` (`budget = 2,048`, `rf_toks = 256`).
   - **Pre-declared Item-Agnostic Continuation Gate (logged before Step 2):**
     - **If `a1 is None` (unresolved initial attempt):** Execute `COMMIT(slot=0)` (**retain continuation**, preserving intermediate coordinate/algebraic work) and run the matched flat follow-up sequence (`Attempt 2 <= 2,048`, and if `a2 is None` or `a1 != a2`, `Attempt 3 <= min(2,048, 6,144 - used_gen)`).
     - **If `a1 is not None` (admissible `0..999` incumbent banked):** Execute `POP(slot=0)` back to `pos = 48` and run isolated pre-question counterfactual challenger `B2` (`budget = 2,048`, `rf_toks = 256`). If `a2 == a1`, early-exit; else `POP(slot=0)` and run pure discriminative adjudicator `B3A` (`budget = min(2,048, 6,144 - used_gen)`, `rf_toks = 256`).
   - Adjudicate via §1 Belnap Evidence Lattice (`0` external tools).
3. **`W1B_SelectiveCont_BelnapCert` (Tool-Augmented Treatment — Non-Destructive Executable Certificate, Strictly `<= 6,144` gen tok/item):**
   - Shares `B1` (`budget = 2,048`, `rf_toks = 256`).
   - **If `a1 is None`:** `COMMIT(slot=0)` (retain continuation) and run pure `Attempt 2` (`budget = 2,048`, `rf_toks = 256`).
     - If `a2 is None`: run pure `Attempt 3` (`budget = min(2,048, 6,144 - used_gen)`, `rf_toks = 256`) so multi-step derivations finish unbroken.
     - If `a2 is not None`: retain `a2` in the Belnap lattice (`SINGLE_ASSERTION`), rewind/isolate to system checkpoint, and spend at most `min(1,024, 6,144 - used_gen)` tokens (`think = 512, code_rf = 512`, terse zero-comment code contract) on a non-destructive Python verification script `B_py`.
   - **If `a1 is not None`:** `POP(slot=0)` to `pos = 48` and run isolated counterfactual `B2` (`budget = 1,536`, `rf_toks = 256`).
     - If `a2 == a1`: early-exit at `<= 3,584` generated tokens (`INDEPENDENT_CONSENSUS`).
     - If `a2 != a1` (or `a2 is None`): run **both** pure discriminative adjudicator `B3A` (`budget = 1,536`, `rf_toks = 256`) **and** non-destructive compact zero-comment Python certificate `B4_py` (`budget = min(1,024, 6,144 - used_gen)`, `think = 512, code_rf = 512`), guaranteeing `2048 + 1536 + 1536 + 1024 = 6,144` maximum generated tokens (`0` budget overruns, `0` displacement of `B3A`).
   - Adjudicate `(a1, a2, a3_pure, py_cert)` via §1 Belnap Lattice (`EXEC_ERROR` = `0` refutation; clean `ast.parse` + `exit=0` `0..999` witness = `VERIFIED_SUPPORT`).

### 2.2 Pre-Registered AIME Pass / Kill Gates (`seed = 20261221`, `10,000` paired bootstrap resamples)
- **`PASS_ACCURACY_RESCUE`:** Net `>= +2/30` over paired `Arm2_Flat` (or positive paired exact two-sided McNemar `p <= 0.10`), with `100%` of items `<= 6,144` generated tokens (`> 6,144` on any item invalidates the arm).
- **`PASS_EFFICIENCY_AT_PARITY`:** Accuracy `>= Arm2_Flat`, no drop in oracle coverage, 90% paired bootstrap CI lower bound `>= 25.0%` reduction in mean logical peak KV position (or wall time), AND point wall-time change `<= +5.0%` (`> +15.0%` wall increase with no accuracy rescue = `FAIL_KILL_GATE`).
- **Restore & Canary Gate:** `30/30` exact match on shared `B1` vs `Arm 1` and exact parent position restoration on every `POP` (`0` runtime/sanitizer errors).

---

## 3. Suite B — Official Terminal-Bench 2.1 (`n = 20` Offline Forensic D0/D1/D2 + `n = 4` Live Smoke)

### 3.1 Explicit Workspace State & Evidence-Gated Escalation (`D1` / `D1+D2`)
- **Tri-State Workspace Classification:** `classify_workspace_state(disk_summary)` maps `changed_paths=none` $\to$ `CLEAN`, explicit `A:/C:/D:` leaf diffs $\to$ `CHANGED`, and `(sandbox not running)` / `unknown` $\to$ `UNKNOWN` (never conflating `UNKNOWN` with `CHANGED`).
- **Frozen Escalation Predicate (`should_escalate_tb(b1)`):**
  ```python
  if b1["selfcheck_passed"]:
      return False
  return (
      b1["stop_reason"] in {"selfcheck_failed", "kv_exhausted", "stalled_4_consec_failures", "runtime_error"}
      or b1["workspace_state"] == "UNKNOWN"
  )
  ```
  Clean `max_turns` completion on a valid workspace **never** blindly spawns a fresh container.
- **Selection & Accounting Fixes:** Apply §1 Belnap incumbent-preserving workspace selector (`0` `/tests` access prior to official grading) and attribute `final_kv_pos` strictly to the **selected** branch (`selected_workspace == selected_continuation`).

### 3.2 Pre-Registered Four-Task Live Integration & Cost Smoke Gate
- **Fixed Subset (First 4 Manifest Tasks):** `fix-git`, `prove-plus-comm`, `cobol-modernization`, `overfull-hbox` (historical `D0` total agent wall `291.04 s`, passes `2/4`).
- **`PASS_SMOKE_INTEGRATION_AND_COST`:**
  1. **Zero Lost Baseline Passes:** `>= 2/4` official passes (`fix-git` and `prove-plus-comm` preserved).
  2. **Wall-Time Reduction:** `>= 20.0%` mean agent-wall reduction relative to `D0`.
  3. **Hygiene:** `selected_continuation == selected_workspace` on `4/4` tasks, `0` `/tests` leakage during execution/selection, `0` runtime errors, `0` stray Podman containers.
  *(Per Astra §6 Exp 3, passing the 4-task smoke clears integration & cost gating for full 20-task expansion and is never reported as a 20-task accuracy verdict.)*

---

## 4. Mandatory Physical Memory & Sign-Convention Hygiene

1. **Five Separate Memory Counters in Every Receipt:**
   - `logical_peak_pos` (tokens)
   - `live_kv_bytes` ($\min(p, 1024) \times 204{,}800 + p \times 10{,}240$ bytes for Gemma-4 26B folded `K=V`)
   - `reserved_kv_alloc_bytes` (`545,259,520` B = `520.00 MiB` flat `ctx_cap=12288` reservation)
   - `snapshot_saved_bytes` & `snapshot_restored_bytes` (physical SWA prefix-eviction copy traffic)
   - `device_vram_used_mib` (sampled from `STATS` `vram_total_mib - vram_free_mib`)
2. **Unambiguous Paired Sign Convention:**
   - **Accuracy Delta:** $\Delta_{\text{acc}} = \text{Treat} - \text{Base}$ (`+` = improvement, `-` = regression).
   - **Cost Change (`Treat - Base`):** $\Delta_{\text{cost}}\% = \frac{\sum \text{Treat} - \sum \text{Base}}{\sum \text{Base}} \times 100\%$ (`-` = cost reduction/saving, `+` = cost increase), reported alongside `reduction_pct = -\Delta_{\text{cost}}\%` with 90% paired bootstrap CIs (`seed = 20261221`, `n_boot = 10000`).
