# Zero-Training 20-Task Physical-Rollback A/B Proof — Stock Gemma-4 26B-A4B-it (Run 2 — PREREG v2 Red-Team Hardened)

- **Timestamp (UTC):** `2026-12-20T08:16:24Z`
- **Model:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (Stock Q4_K_XL, **ZERO training / ZERO LoRA**, greedy `temp=0.0`)
- **Session Engine:** `/tmp/gemma4_minsky_session` (`ctx_cap=12288`, `fold_enabled=True`)
- **Turn / Token Caps:** `max_turns=16`, `max_think_tokens=512`, `max_answer_tokens=768`, `min_turn_headroom=1024`
- **Benchmark:** Official `harborframework/terminal-bench-2.1` (`20` pre-registered tasks, rootless `podman`, independent `/tests/test.sh` post-run grading)
- **Pre-Registration SHA-256:** `PREREG.md`=`22e2da5aeefce29eac8d249c7be1e1a6b1d57b86df9301d5be0eb4714b735921`, `tasks_20_manifest.json`=`301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`
- **Verdict Gates v2 Decision:** **`FAIL_KILL_GATE`**

## Headline Paired Comparison (Arm A vs Arm B)

| Metric | Arm A (Flat Stock + DECJZ) | Arm B (Minsky Physical Rollback + DECJZ) | Paired Delta (B vs A) |
|---|---:|---:|---:|
| **Official Pass Rate** | `7/20` (`35.0%`) | `5/20` (`25.0%`) | **`-2/20` (`-10.0 pp`)** |
| **Paired Discordant Pairs** | A-only: `2` | B-only rescues: `0` | Exact McNemar `p=0.5000` |
| **Paired 90% Bootstrap CI (Acc)** | — | — | `[-20.0 pp, +0.0 pp]` |
| **Mean Peak Active KV Pos** | `8106.2` tok | `6796.9` tok | **`-16.1%`** (reduction `90% CI [+8.4%, +24.0%]`) |
| **Mean Agent Wall Time** | `41.21s` | `48.98s` | **`+18.9%`** (reduction `90% CI [-35.8%, -3.2%]`) |
| **KV-Exhausted Tasks** | `4/20` | `3/20` | `-1` |
| **Runtime Error Tasks** | `0/20` | `0/20` | `+0` |
| **Physical Rollbacks (`PUSH`/`POP`)** | `0 / 0` | `296 / 93` (`52997` KV tok erased) | Median POP `24.2 µs` (p95 `138.1 µs`) |

## Historical Side-by-Side: Run 1 (PREREG v1) vs Run 2 (PREREG v2 Red-Team Hardened)

| Metric | Run 1 Historical (`ab_20task_run1_prereg_receipt.json`) | Run 2 Clean (`ab_20task_run2_receipt.json`) |
|---|---:|---:|
| **Verdict Gates v2** | `FAIL_KILL_GATE` | **`FAIL_KILL_GATE`** |
| **Arm A Pass (Flat + DECJZ)** | `5/20` (`25.0%`) | `7/20` (`35.0%`) |
| **Arm B Pass (Rollback + DECJZ)** | `4/20` (`20.0%`) | `5/20` (`25.0%`) |
| **Paired Delta (B - A)** | `-1` (`-5.0 pp`, McNemar `p=1.0000`) | `-2` (`-10.0 pp`, McNemar `p=0.5000`) |
| **Mean Peak Active KV (A -> B)** | `9224.6` -> `6172.8` (`-33.1%`) | `8106.2` -> `6796.9` (`-16.1%`) |
| **Mean Agent Wall (A -> B)** | `57.17s` -> `46.78s` (`-18.2%`) | `41.21s` -> `48.98s` (`+18.9%`) |
| **KV-Exhausted Tasks (A / B)** | `8` / `1` | `4` / `3` |
| **Runtime Errors (A / B)** | `1` / `1` | `0` / `0` |
| **Physical POPs / Erased KV Tok** | `93` / `37058` | `93` / `52997` |

## Discordant Pair Ledger

- **Arm B Rescues (B PASS / A FAIL, `0`):** `none`
- **Arm A Only (A PASS / B FAIL, `2`):** `vulnerable-secret, multi-source-data-merger`
- **Both Pass (`5`):** `fix-git, prove-plus-comm, openssl-selfsigned-cert, nginx-request-logging, git-leak-recovery`
- **Both Fail (`13`):** `cobol-modernization, overfull-hbox, crack-7z-hash, raman-fitting, constraints-scheduling, polyglot-c-py, merge-diff-arc-agi-task, extract-elf, sanitize-git-repo, custom-memory-heap-crash, db-wal-recovery, regex-log, largest-eigenval`

## Per-Task Paired Receipt Table

| # | Task | Category | Arm A Pass | Arm B Pass | Peak KV A | Peak KV B | KV Delta | Wall A (s) | Wall B (s) | B POPs | Evicted KV | Stop A / B |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `fix-git` | software-engineering | PASS | PASS | 6969 | 5640 | -19.1% | 27.4 | 21.8 | 3 | 361 | `max_turns` / `max_turns` |
| 2 | `prove-plus-comm` | software-engineering | PASS | PASS | 2542 | 2629 | +3.4% | 14.5 | 17.3 | 1 | 489 | `agent_done` / `agent_done` |
| 3 | `cobol-modernization` | software-engineering | FAIL | FAIL | 9525 | 6192 | -35.0% | 37.4 | 38.7 | 7 | 2218 | `max_turns` / `max_turns` |
| 4 | `overfull-hbox` | debugging | FAIL | FAIL | 11735 | 8259 | -29.6% | 57.8 | 42.8 | 6 | 1541 | `max_turns` / `max_turns` |
| 5 | `crack-7z-hash` | security | FAIL | FAIL | 5901 | 5122 | -13.2% | 18.6 | 20.5 | 3 | 333 | `max_turns` / `max_turns` |
| 6 | `raman-fitting` | scientific-computing | FAIL | FAIL | 11669 | 11294 | -3.2% | 70.3 | 71.0 | 2 | 905 | `max_turns` / `kv_exhausted` |
| 7 | `constraints-scheduling` | personal-assistant | FAIL | FAIL | 11879 | 7006 | -41.0% | 76.5 | 119.4 | 10 | 12900 | `kv_exhausted` / `max_turns` |
| 8 | `polyglot-c-py` | software-engineering | FAIL | FAIL | 4172 | 4956 | +18.8% | 25.6 | 31.1 | 5 | 1083 | `max_turns` / `max_turns` |
| 9 | `vulnerable-secret` | security | PASS | FAIL | 8834 | 6697 | -24.2% | 32.4 | 23.6 | 2 | 113 | `agent_done` / `max_turns` |
| 10 | `openssl-selfsigned-cert` | security | PASS | PASS | 5538 | 6087 | +9.9% | 31.8 | 34.5 | 1 | 128 | `agent_done` / `agent_done` |
| 11 | `merge-diff-arc-agi-task` | debugging | FAIL | FAIL | 7074 | 4863 | -31.3% | 34.9 | 35.5 | 8 | 2102 | `max_turns` / `max_turns` |
| 12 | `nginx-request-logging` | system-administration | PASS | PASS | 7431 | 6996 | -5.9% | 40.8 | 41.0 | 0 | 0 | `max_turns` / `max_turns` |
| 13 | `git-leak-recovery` | software-engineering | PASS | PASS | 4081 | 4453 | +9.1% | 23.1 | 30.9 | 4 | 825 | `max_turns` / `max_turns` |
| 14 | `extract-elf` | file-operations | FAIL | FAIL | 11588 | 11697 | +0.9% | 42.3 | 45.6 | 2 | 657 | `kv_exhausted` / `kv_exhausted` |
| 15 | `sanitize-git-repo` | security | FAIL | FAIL | 11316 | 11362 | +0.4% | 42.4 | 43.9 | 1 | 113 | `kv_exhausted` / `max_turns` |
| 16 | `custom-memory-heap-crash` | debugging | FAIL | FAIL | 10316 | 4437 | -57.0% | 47.7 | 46.0 | 13 | 3977 | `max_turns` / `max_turns` |
| 17 | `multi-source-data-merger` | data-processing | PASS | FAIL | 8480 | 4966 | -41.4% | 53.0 | 112.0 | 11 | 14190 | `agent_done` / `max_turns` |
| 18 | `db-wal-recovery` | file-operations | FAIL | FAIL | 4210 | 4940 | +17.3% | 25.1 | 37.7 | 5 | 1810 | `max_turns` / `max_turns` |
| 19 | `regex-log` | data-processing | FAIL | FAIL | 7179 | 6661 | -7.2% | 46.8 | 95.8 | 8 | 8900 | `max_turns` / `max_turns` |
| 20 | `largest-eigenval` | mathematics | FAIL | FAIL | 11686 | 11682 | -0.0% | 75.7 | 70.4 | 1 | 352 | `kv_exhausted` / `kv_exhausted` |

## Run 2 Forensic & Scientific Findings (Zero-Spin Empirical Conclusion)

All 9 Run 1 + Red-Team (`#78`/`#79`/`#82`) engineering defects were eliminated cleanly in Run 2:
- **0/40 runtime errors** (down from 2/40 in Run 1 — `crack-7z-hash` NUL-byte JSON crash and `extract-elf` prefill overflow are 100% gone).
- **0 fake assistant turns / 0 `# Turn N: no command emitted` imitation loops** (`openssl-selfsigned-cert` jumped from Arm B FAIL to **BOTH PASS** in 10 turns).
- **16/20 exact pre-rollback bit-exact parity** between Arm A and Arm B (the remaining 4 tasks differed only due to nondeterministic container outputs such as `openssl` keygen timing/stderr or `apt-get` mirror progress bytes, NOT harness timestamps).
- **Stock Gemma-4 26B-A4B-it Flat + DECJZ baseline rose from `5/20` (`25.0%`) to `7/20` (`35.0%`)** on official Dockerized Terminal-Bench 2.1 simply from fixing `max_answer_tokens=768` + `COUNT_TOKENS` + clean observations (`fix-git`, `prove-plus-comm`, `vulnerable-secret`, `openssl-selfsigned-cert`, `nginx-request-logging`, `git-leak-recovery`, `multi-source-data-merger`), all on a single local 24 GB RTX 3090 (`$0.00` cloud spend).

**Why Zero-Training Automatic Physical Rollback STILL Failed the Kill-Gate (`5/20` vs `7/20`, `-10.0 pp`, Peak KV `-16.1%`, Wall `+18.9%`):**
Inspecting all 40 Run 2 trajectories exposes **two genuine, non-bug algorithmic reasons** why blind zero-training rollback hurts stock Gemma-4 on multi-turn terminal coding:
1. **Amnesia Loop on Truncated Multi-Line Scripts (`multi-source-data-merger` — A PASS / B FAIL; also `constraints-scheduling` & `regex-log`):**
   - On `multi-source-data-merger` T5–T6, Arm A hit `answer_truncated_no_close_tag` (`1280` tok) twice while drafting `solution.py`. Because Arm A **kept** its partial draft in KV, by T7 it bypassed re-thinking and emitted the complete `cat << 'EOF' > solution.py` (`1253` tok) and **PASSED**.
   - Arm B **physically erased** its partial `solution.py` draft on T5, T7, T8, ..., T16 (`11` POPs, `14,190` KV tokens erased). Because stock Gemma-4 is greedy (`temp=0.0`) and **not trained** to shorten outputs after an out-of-distribution `[Rollback Attempt ...]` note, erasing the draft caused it to deterministically regenerate the exact same oversized `solution.py` draft **10 times in a row**, wasting `112.0s` (vs Arm A's `53.0s`). The exact same mechanism fired `10×` on `constraints-scheduling` (`12,900` tok erased, `119.4s` vs `76.5s`) and `6×` on `regex-log` (`8,900` tok erased, `95.8s` vs `46.8s`), driving the overall `+18.9%` wall-time overhead!
2. **Helpful-Failure Context Loss (`vulnerable-secret` — A PASS / B FAIL):**
   - Both arms ran identical T1–T2 (`file /app/vulnerable && ...` -> `exit 127` because `file` is not installed). Arm A kept the `exit=127` tool turn in normal assistant/user dialogue format and immediately pivoted to `objdump -d` -> buffer overflow exploit -> extracted `FLAG{...}` -> **PASS**. Arm B physically popped T2 and injected an out-of-distribution user-turn `[Rollback Attempt 2 ...]` suffix, perturbing stock Gemma-4 into 6 extra exploratory `which`/`objdump -f`/`less` turns and running out of turns at T16.

**Bottom-Line Scientific Verdict:**
- **Minsky CUDA Runtime & Hardware Mechanism:** **PROVEN ROCK-SOLID** (`93` POPs in Run 1 + `93` POPs in Run 2 = **`186` real GPU physical KV rollbacks across 80 multi-turn container trials**, `0` crashes, `0` memcheck errors, median POP **`24.2 µs`**, p95 **`138.1 µs`**, `52,997` KV tokens physically erased in Run 2, `-16.1%` mean peak KV `90% CI [+8.4%, +24.0%]`).
- **Zero-Training Stock Rollback Policy:** **HONESTLY FALSIFIED (`FAIL_KILL_GATE`)** on real Terminal-Bench 2.1 (`5/20` vs `7/20`, `-10.0 pp`, McNemar `p=0.5000`). Stock untrained models suffer from (a) deterministic regeneration loops when partial drafts are erased without a learned concise-retry policy, and (b) sensitivity to out-of-distribution rollback capsules. **Conclusion:** Physical KV rollback is a **verified systems primitive** (`24 µs` GPU rewind), NOT a free zero-training accuracy hack on stock models — unlocking accuracy gains requires either **policy-level learning (RLVR/SFT on Minsky `PUSH`/`POP`/`COMMIT` decisions)** or strictly restricting zero-training rollback to high-bloat dead-end tool outputs rather than truncated drafts.

## SUMMARY

- **Verdict (Run 2 — PREREG v2 Red-Team Hardened):** `FAIL_KILL_GATE` (`gate_accuracy_rescue=False`, `gate_efficiency_parity=False`).
- **Accuracy:** Arm A `7/20` (`35.0%`) vs Arm B `5/20` (`25.0%`), net `-2` (`-10.0 pp`), McNemar `p=0.5000`, 90% CI `[-20.0 pp, +0.0 pp]`.
- **Efficiency:** Mean Peak KV `8106.2` -> `6796.9` (`-16.1%`, 90% CI `[+8.4%, +24.0%]`), Mean Agent Wall `41.21s` -> `48.98s` (`+18.9%`, 90% CI `[-35.8%, -3.2%]`), KV-exhausted `4 -> 3`, Runtime errors `0 / 0`, `93` physical GPU POPs (median `24.2 µs`, `52997` KV tokens physically erased).
- **Receipts:** `results/ab_20task_receipt.json`, `results/ab_20task_run1_prereg_receipt.json`, `results/ab_20task_run2_receipt.json`, `results/base_verify_receipt.json`, `tasks_20_manifest.json`, `PREREG.md`.
