# Pre-Registration — 2-Backbone × Architectural-Mode 20-Task Matrix (True Vanilla Default vs Minsky Runtime)

- **Frozen Date (UTC):** 2026-12-20 (strictly prior to ANY GPU execution of the new arms)
- **Experiment Directory:** `/home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default/`
- **Frozen Benchmark Manifest (UNCHANGED):** `/home/omen/minsky-register-research/experiments/gemma4_rollback_20task/tasks_20_manifest.json` (`sha256: 301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`) — the EXACT SAME 20 official `harborframework/terminal-bench-2.1` tasks running in isolated rootless `podman` containers with post-run independent `/tests/test.sh` grading (`reward.txt >= 1.0`, `0/20` solution leakage, `20/20` verified FAIL-ON-BASE).
- **Hardware & Budget:** Local single RTX 3090 (24 GB VRAM) under dual GPU locks (`flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock`), **ZERO training / ZERO LoRA**, deterministic greedy decoding (`temperature=0.0`), **`$0.00` cloud spend**.
- **Verdict Doctrine:** Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`) — paired per-task comparisons, exact two-sided McNemar p-values, deterministic 10,000-resample paired bootstrap 90% CIs (`seed=20261219`, consistent ratio-of-means estimand for KV & wall reductions), zero post-hoc drops or threshold edits.

---

## 1. Two-Backbone × Architectural-Mode Matrix

All new arms reuse the red-team-hardened PREREG v2 container & prompt hygiene (`LC_ALL=C ls -A1F`, zero wall-time jitter in KV, `parse_special=False` for untrusted text, control-byte sanitization, exact `COUNT_TOKENS` headroom checks, in-container `timeout -k 5`, container-wide `podman diff`, `max_turns=16`, `obs_max_chars=2400`, `diag_max_chars=420`, `cmd_timeout_s=45`, `verifier_timeout_s=180`, `min_turn_headroom=1024`, `ctx_cap=12288`).

Total per-turn generation token cap is strictly matched across all modes: **`max_tokens_per_turn = 1280`** (`max_think_tokens = 512`, `max_answer_tokens = 768` for `DECJZ`; `max_tokens = 1280`, `rf_toks = 0` for `Vanilla Default` — same total ceiling, differing ONLY in whether `DECJZ` Stage-2 reserved finalization is active).

### Backbone I — Gemma-4 26B-A4B-it (`Q4_K_XL`, Pure-Attention SWA + Global Sparse MoE)
- **Model:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` via `/tmp/gemma4_minsky_session` (`sha256: 039dd9eb...`).
- **Chat Template:** Native Gemma-4 (`<bos><|turn>system\n<|think|>\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n`, thought closes at `<channel|>`).
- **Arms:**
  1. **`gemma4_arm0_vanilla` (NEW — True Vanilla Default):** `fold=0`, `rf_toks=0` (NO `DECJZ` Stage-2 wrap-up; `max_tokens=1280`, `think=true`), NO physical `PUSH`/`POP`. Directly isolates the exact value of Minsky `DECJZ` + Fold over stock flat serving!
  2. **`gemma4_armA_decjz` (VERIFIED READ-ONLY REFERENCE from Run 2):** `fold=1`, `DECJZ` (`max_think=512, rf_toks=768, rf_suffix="<channel|>\n<bash>"`), NO rollback — already verified at **`7/20 (35.0%)`**, `8,106.2` peak KV, `41.21s` wall (`experiments/gemma4_rollback_20task/results/ab_20task_run2_receipt.json`, `sha256: 6e0a8d7e...`).
  3. **`gemma4_armB_blind_rb` (VERIFIED READ-ONLY REFERENCE from Run 2):** `fold=1`, `DECJZ`, blind auto-rollback on every non-whitelisted failure + truncated draft — already verified at **`5/20 (25.0%)`**, `6,796.9` peak KV (`-16.1%`), `48.98s` wall (`+18.9%`).
  4. **`gemma4_armC_selective_rb` (NEW — Minsky Selective High-Bloat Rollback + DECJZ + Fold):** `fold=1`, `DECJZ`, physical `PUSH`/`POP` triggered **ONLY** under the frozen Selective High-Bloat Rollback rule (§2 below).

### Backbone II — Qwen3.5-9B (`Q4_K_M`, Hybrid Transformer-SSM Gated DeltaNet)
- **Model:** `/home/omen/.local/share/models/Qwen3.5-9B-Q4_K_M.gguf` (live 5.5 GiB local file; `/mnt/storage/models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf` is a dangling symlink to an unmounted drive) via `/tmp/qwen35_minsky_session` (native Eureka `HYBRID_Q8` slab runtime built & memcheck-verified by `gemma-cuda-fixer`).
- **Chat Template:** Native Qwen3.5 ChatML (`<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n`, thought closes at `</think>`).
- **Arms:**
  1. **`qwen35_arm0_vanilla` (NEW — True Vanilla Default):** `rf_toks=0` (NO `DECJZ`, `max_tokens=1280`, `think=true`), NO physical `PUSH`/`POP`.
  2. **`qwen35_armA_decjz` (NEW — Minsky DECJZ):** Flat + `DECJZ` Stage-2 (`max_think=512, rf_toks=768, rf_suffix="</think>\n<bash>"`), NO physical `PUSH`/`POP`.
  3. **`qwen35_armC_selective_rb` (NEW — Minsky Selective High-Bloat Rollback + DECJZ):** Identical `DECJZ` + native `HYBRID_Q8` physical `PUSH`/`POP` triggered ONLY under the exact same frozen Selective High-Bloat Rollback rule (§2 below).

---

## 2. Frozen Selective High-Bloat Rollback Trigger (`Arm C`, Identical Across Both Backbones)

Designed directly from the Run 2 falsification analysis to prevent BOTH verified blind-rollback failure modes (truncated-draft amnesia and benign-probe OOD perturbation) while physically reclaiming large dead-end KV frames:

A physical GPU `POP(slot=0)` fires on Arm C **if and only if ALL of the following hold**:
1. **NEVER on truncated drafts / malformed turns (`cmd is None`):** Partial code drafts (`answer_truncated_no_close_tag`, `no_command_emitted`) are NEVER rolled back — they COMMIT cleanly so the model retains its partial draft and finishes on the next turn (fixing `multi-source-data-merger`, `constraints-scheduling`, `regex-log`).
2. **NEVER on small missing-binary / probe failures:** `exit_code == 127` (command not found, e.g., `file`/`strace` absent) and empty-stderr `exit_code == 1` search/boolean probes (`grep`, `rg`, `diff`, `cmp`, `which`, `command`, `test`, `[`, `[[`, `compgen`, `pgrep`) NEVER roll back (fixing `vulnerable-secret`).
3. **Genuine Dead-End Execution Failure Detected:** Either:
   - Command timed out (`timed_out == True`), OR
   - Non-whitelisted non-zero exit (`exit_code not in (0, 127)`), OR
   - Conservative exit-0 runtime/build failure (`Traceback` in stderr, `pytest` `FAILED` summary, `AssertionError` in stderr, `pdflatex` `Overfull \hbox`), OR
   - Exact duplicate dead-end command (`duplicate_dead_end_cmd`: identical normalized command + exit code + output hash already observed earlier).
4. **High-Bloat Threshold Met (prevents popping cheap 100-tok turns that perturb stock models for negligible KV gain):**
   - `estimated_turn_kv_bloat >= 700` tokens (where `estimated_turn_kv_bloat = gen_tokens + obs_tokens`, measured exactly via `COUNT_TOKENS` on the clipped observation), **OR**
   - `raw_output_chars >= 1500` chars (noisy stderr/stdout bloat from compilers, LaTeX, duplicate dumps, or stack traces).
5. **Turn-Preserving Capsule (In-Distribution Format):** When `POP` fires, GPU KV rewinds to the exact open user-turn checkpoint (`PUSH(slot=0)`) and appends a single concise user-turn note (`<= 420` chars crisp diagnosis + `podman diff` disk summary) with ZERO fake assistant turns.

---

## 3. Frozen Paired Comparisons & Statistical Reporting

All comparisons are paired on the exact same 20 tasks (no task drops, zero spin):
1. **Minsky `DECJZ` (+ Fold) vs True Vanilla Default (per backbone):**
   - Gemma-4: `gemma4_armA_decjz` vs `gemma4_arm0_vanilla`
   - Qwen3.5-9B: `qwen35_armA_decjz` vs `qwen35_arm0_vanilla`
   - Reports exact pass rates, discordant pairs, McNemar exact `p`, 90% paired bootstrap CI (accuracy, peak KV ratio-of-means, wall ratio-of-means), and `stage2_triggers` rescue attribution.
2. **Minsky Selective High-Bloat Rollback (`Arm C`) vs Flat `DECJZ` (`Arm A`) & vs Vanilla Default (`Arm 0`):**
   - Gemma-4: `gemma4_armC_selective_rb` vs `gemma4_armA_decjz` (and vs `gemma4_arm0_vanilla` & `gemma4_armB_blind_rb`)
   - Qwen3.5-9B: `qwen35_armC_selective_rb` vs `qwen35_armA_decjz` (and vs `qwen35_arm0_vanilla`)
   - Verdict Gates v2 kill-gate (identical to Run 1/2): `PASS` if net rescues `>= +2/20` (`>= +10.0 pp`) OR accuracy parity/better (`Arm C >= comparator`) with `>= 25.0%` reduction in mean peak KV or agent wall time; `FAIL_KILL_GATE` otherwise (reported verbatim!).
3. **Receipts:** `results/arch_matrix_20task_receipt.json`, per-arm receipts `results/<arm_id>_receipt.json`, all per-trial `results/runs/<arm_id>/<task>/{trajectory.json,verifier.log,reward.txt}`, and `REPORT.md`.
