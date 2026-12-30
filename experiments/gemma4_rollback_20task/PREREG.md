# Pre-Registration — Zero-Training 20-Task Physical-Rollback A/B Proof (Stock Gemma-4 26B-A4B-it)

- **Frozen Date (UTC):** 2026-12-19 (strictly prior to ANY LLM execution)
- **Experiment Directory:** `/home/omen/minsky-register-research/experiments/gemma4_rollback_20task/`
- **Model (ZERO TRAINING):** Stock `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (Gemma-4 26B-A4B-it, 30L MoE, 25 SWA + 5 Global attention, **ZERO LoRA / ZERO fine-tuning**, deterministic greedy decoding `temperature=0.0`).
- **Runtime Binary:** Verified native CUDA persistent session engine `/tmp/gemma4_minsky_session` built from `eureka-minsky-register` (`llb_gemma4.h`, zero `compute-sanitizer --tool memcheck` errors, exact `0.0`-drift physical GPU KV `PUSH`/`POP`).
- **Hardware & Budget:** Local single RTX 3090 (24 GB VRAM) under dual GPU locks (`flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock`), `$0.00` cloud spend.
- **Benchmark:** 20 real, diverse, unseen official multi-turn terminal/coding tasks from `harborframework/terminal-bench-2.1` (exact pinned manifest `tasks_20_manifest.json`, SHA-256 `301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`).
- **Verdict Doctrine:** Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`) — paired forms decide; thresholds frozen before runs; all drops carry exact numbers.

---

## 1. Frozen 20-Task Suite (`tasks_20_manifest.json`)

All 20 tasks were selected strictly BEFORE any LLM execution from `harborframework/terminal-bench-2.1` using objective CPU-only infrastructure criteria (single-container rootless `podman` pull, shell boot probe, and official `tests/test.sh` returning `reward == 0` on the unmodified base container). Oracle `solution/` directories were NEVER downloaded. Decontamination check against all prior Minsky training corpora confirmed `0/20` 13-word n-gram hits (`results/base_verify_receipt.json`).

| # | Task | Category | Diff | Est. (m) | Base Verify (s) | Base Reward | Pinned Image ID (12-hex) |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `fix-git` | software-engineering | easy | 5 | 26.15 | `0` | `bed9051fa1e0` |
| 2 | `prove-plus-comm` | software-engineering | easy | 5 | 13.51 | `0` | `daba7f4d6263` |
| 3 | `cobol-modernization` | software-engineering | easy | 20 | 16.51 | `0` | `14e6e693be70` |
| 4 | `overfull-hbox` | debugging | easy | 60 | 43.75 | `0` | `492bea53bb36` |
| 5 | `crack-7z-hash` | security | medium | 5 | 11.36 | `0` | `cd0a22dc1d92` |
| 6 | `raman-fitting` | scientific-computing | medium | 5 | 8.58 | `0` | `64fc1c6d2f3d` |
| 7 | `constraints-scheduling` | personal-assistant | medium | 15 | 15.54 | `0` | `65694556a87d` |
| 8 | `polyglot-c-py` | software-engineering | medium | 20 | 10.04 | `0` | `e1956576c394` |
| 9 | `vulnerable-secret` | security | medium | 20 | 7.92 | `0` | `54e36ed5f26c` |
| 10 | `openssl-selfsigned-cert` | security | medium | 20 | 12.37 | `0` | `7082de4dab44` |
| 11 | `merge-diff-arc-agi-task` | debugging | medium | 20 | 29.52 | `0` | `1994f7ed8975` |
| 12 | `nginx-request-logging` | system-administration | medium | 20 | 10.20 | `0` | `41217bae6667` |
| 13 | `git-leak-recovery` | software-engineering | medium | 30 | 14.76 | `0` | `ac4c027aef4e` |
| 14 | `extract-elf` | file-operations | medium | 30 | 52.69 | `0` | `ce2d818d3384` |
| 15 | `sanitize-git-repo` | security | medium | 30 | 11.69 | `0` | `aed7717e5fcd` |
| 16 | `custom-memory-heap-crash` | debugging | medium | 30 | 15.80 | `0` | `7d4d46573a68` |
| 17 | `multi-source-data-merger` | data-processing | medium | 30 | 22.80 | `0` | `5096d3409e5c` |
| 18 | `db-wal-recovery` | file-operations | medium | 45 | 24.53 | `0` | `0ff6d2977f94` |
| 19 | `regex-log` | data-processing | medium | 45 | 11.56 | `0` | `0a15c19cc786` |
| 20 | `largest-eigenval` | mathematics | medium | 60 | 2.58 | `0` | `c46388bf47c6` |

---

## 2. Strictly Matched Experimental Arms & Frozen Caps

Both arms run on the EXACT SAME model binary, `ctx_cap` (max safe verified context on RTX 3090 handed off by `gemma-cuda-fixer`, e.g., `8192` or `12288`), `fold_enabled` flag (strictly per GPU qualification receipt), system prompt, initial user prompt, bash action parser, container image, and post-run official verifier (`/tests` is NEVER present in the container while the agent runs; it is copied in ONLY after agent termination):

- **Max turns per task:** `16`
- **Per-turn generation budget (Two-Stage Reserved Finish / DECJZ — IDENTICAL in both arms):**
  - Stage 1 (thought): `max_think_tokens = 512`
  - Stage 2 (reserved finish after `<channel|>\n` if needed): `max_answer_tokens = 384` (`rf_toks = 384`)
- **Per-command wall timeout:** `45s` (`bash -lc` inside isolated rootless `podman` container)
- **Post-run verifier timeout:** `180s` (`bash /tests/test.sh`, graded strictly from `/logs/verifier/reward.txt >= 1.0`)
- **Observation clip (Arm A and successful Arm B turns):** `2400` chars (head+tail balanced)
- **Minimum KV headroom to start a new turn:** `640` tokens (below this, arm stops cleanly with `stop_reason = "kv_exhausted"`)

### Arm A — Flat Stock + DECJZ (Control)
- Standard append-only rolling GPU KV transcript across turns + Two-Stage Reserved Finish (DECJZ).
- NEVER calls `PUSH` or `POP`. Every turn's thinking, command, and clipped tool output remains pinned in GPU KV.

### Arm B — Minsky Physical Rollback Stock + DECJZ (Treatment)
- Identical stock model, system prompt, DECJZ budgets, and caps.
- Executes real physical GPU KV `PUSH(slot=0)` at the exact user-turn boundary BEFORE each model generation.
- On clean progress (`exit_code == 0`, no failure signature, non-duplicate command): executes `COMMIT` (0 ms, 0 B), appending the identical observation as Arm A.
- On automatic domain-agnostic execution failure (`exit_code != 0`, command timeout, malformed turn with no `<bash>`/`<done/>`, exact duplicate dead-end command+output, or conservative runtime/build failure signature such as `Traceback` in stderr / `pytest` `FAILED` / `pdflatex` `Overfull \hbox`):
  1. Executes real physical GPU KV **`POP(slot=0)`** in microseconds (`0.0`-drift KV rewind back to `saved_pos`).
  2. Physically erases the failed chain-of-thought, broken command, and noisy logs from GPU KV.
  3. Injects ONLY a compact turn-aligned capsule (`<= 420` chars crisp error diagnosis + monotonic workspace disk-state summary of files modified since container boot).

---

## 3. Frozen Verdict Gates v2 Kill-Gate & Statistical Analysis

All primary decisions use **paired per-task comparisons** (Arm B vs Arm A on the exact same 20 tasks):
- **Primary metrics:**
  1. Official binary pass rate (`Arm B pass/20` vs `Arm A pass/20`), discordant pairs (`B-only` rescues vs `A-only` losses), exact two-sided McNemar p-value, and deterministic 10,000-resample paired bootstrap 90% (and 95%) CI (`seed = 20261219`).
  2. Mean Peak Active KV Position (`peak_kv_pos`, `%` reduction with paired 90% bootstrap CI), KV-exhausted task count, total physical `POP`s, evicted KV tokens, and median/p95 physical `POP` latency (µs).
  3. Mean Agent Wall Time (`agent_wall_s`, `%` reduction with paired 90% bootstrap CI).
- **Frozen Kill-Gate (PASS vs FAIL):**
  - **`PASS_BOTH_ACCURACY_AND_EFFICIENCY`:** Net rescues `>= +2/20` (`>= +10.0 pp`) **AND** (`kv_reduction_pct >= 25.0%` OR `wall_reduction_pct >= 25.0%`).
  - **`PASS_ACCURACY_RESCUE`:** Net rescues `>= +2/20` (`>= +10.0 pp`).
  - **`PASS_EFFICIENCY_AT_PARITY`:** `Arm B pass >= Arm A pass` (accuracy tie or better) **AND** (`kv_reduction_pct >= 25.0%` OR `wall_reduction_pct >= 25.0%`).
  - **`FAIL_KILL_GATE`:** Otherwise (including any net accuracy regression `Arm B pass < Arm A pass`, regardless of KV savings).
- **Honesty invariant:** Report exact raw receipts (`results/ab_20task_receipt.json`, `REPORT.md`, per-task trajectories & official verifier logs) verbatim with zero post-hoc task drops or threshold edits.

---

## Amendment 1 (2026-12-19 — PREREG v2, Pre-Run 2 Red-Team Harness Bugfixes)

- **Prior Run 1 Historical Record (Preserved Verbatim, Unmodified):**
  - Run 1 (`PREREG.md` v1 SHA-256 `78567c23ef27f5092527d1bf15ca687cd51b64c152087f4ecb595bddd5546a04`, manifest SHA-256 `301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`) is preserved verbatim in `results/ab_20task_run1_prereg_receipt.json` (`sha256: 0714539bb05904d2b6da6437f11427aeeac80e2e5e3628d132075e5906ff7267`), `results/REPORT_run1_prereg.md`, and `results/runs_run1/` (40 trajectories + official verifier logs).
  - Run 1 recorded `FAIL_KILL_GATE` (`Arm A 5/20` vs `Arm B 4/20`, `-1/20` / `-5.0 pp`, Mean Peak KV `-33.1%`, Wall `-18.2%`).
- **Scope of Amendment 1 (Strictly Frozen BEFORE Run 2 GPU Execution):**
  - **Unchanged:** The EXACT same 20 official `harborframework/terminal-bench-2.1` tasks (`tasks_20_manifest.json` SHA-256 `301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`), the EXACT same stock zero-training model (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, `temp=0.0`, `ctx=12288`, `--fold`), `max_turns=16`, `max_think_tokens=512`, `obs_max_chars=2400`, `diag_max_chars=420`, and the EXACT same Verdict Gates v2 kill-gate thresholds (`>= +2/20` / `>= +10 pp` net rescues OR `Arm B >= Arm A` accuracy parity with `>= 25.0%` lower mean peak KV or agent wall time).
  - **Confirmed Harness Defects Fixed Identically/Fairly Before Run 2:**
    1. **Eliminated fake assistant turn in Arm B rollback capsule:** Keep GPU KV at the open `<|turn>user\n...` boundary at `PUSH(slot=0)` so physical `POP(slot=0)` rewinds directly to the open user turn and appends ONLY a pure user-turn `[Rollback Attempt ...]` diagnosis + disk summary — ZERO synthetic `<|turn>model\n<bash># Turn N: no command emitted</bash>` assistant turns (eliminates the stock Gemma-4 in-context comment imitation loop that confounded 4 tasks in Run 1).
    2. **Raised `max_answer_tokens` identically on BOTH Arm A and Arm B (`384 -> 768`, `min_turn_headroom: 640 -> 1024`):** Prevents mid-heredoc truncation when writing multi-line Python/C scripts (`cat << 'EOF' > ...`).
    3. **Eliminated pre-rollback timestamp & wall-time confounds (Red-Team #79 #1):** Replaced `ls -la` with deterministic timestamp-free `LC_ALL=C ls -A1F` in `container_sandbox.py` and removed `{exec_res.wall_s:.2f}s` from the LLM observation prompt (kept only in `trajectory.json`), guaranteeing 100% bit-exact identical prompts & trajectories between Arm A and Arm B up to Arm B's first rollback.
    4. **Eliminated false-positive `exit=1` probe rollbacks (Red-Team #79 #2):** Do NOT roll back on normal Unix `exit_code == 1` with empty `stderr` when the final pipeline command is a search/boolean probe (`grep`, `egrep`, `fgrep`, `rg`, `ag`, `diff`, `cmp`, `which`, `command`, `test`, `[`, `[[`, `compgen`, `pgrep`). (`exit_code >= 2` or non-empty `stderr` still rolls back.)
    5. **Control-token isolation, control-byte sanitization & exact `COUNT_TOKENS` headroom guard (Red-Team #79 #3/#5):** Prefill trusted Gemma-4 turn tags with `parse_special=True` and ALL untrusted instruction/stdout/diagnosis text with `parse_special=False`; strip NUL (`\x00`) and non-whitespace control bytes before JSON RPC; verify exact token counts via `/tmp/gemma4_minsky_session`'s `COUNT_TOKENS` RPC (dynamically adapting observation length near `ctx_cap` so `PREFILL` overflow runtime errors never occur); anchor `rf_triggered` `<bash>` restoration with `re.match(r"^\s*<(?:bash|done\s*/?)>", ...)`.
    6. **Container hygiene & consistent statistical estimand (Red-Team #79 #4/#6):** Run commands under in-container `timeout -k 5` so timed-out child processes never leak across turns; compute container-wide monotonic disk state via `podman diff` (captures edits outside `/app` such as `/etc/nginx/nginx.conf`); bootstrap the exact ratio-of-means estimand `(1 - sum(B_boot)/sum(A_boot))*100` for KV and wall-time 90% CIs; report both Run 1 (historical) and Run 2 (clean) side-by-side in `REPORT.md`.
- **Run 2 Artifacts:** `results/ab_20task_run2_receipt.json`, `results/ab_20task_receipt.json`, `results/runs_run2/`, and `REPORT.md`.

