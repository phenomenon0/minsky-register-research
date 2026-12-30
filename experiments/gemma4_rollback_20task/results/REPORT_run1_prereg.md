# Zero-Training 20-Task Physical-Rollback A/B Proof — Stock Gemma-4 26B-A4B-it

- **Timestamp (UTC):** `2026-12-20T00:21:05Z`
- **Model:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (Stock Q4_K_XL, **ZERO training / ZERO LoRA**, greedy `temp=0.0`)
- **Session Engine:** `/tmp/gemma4_minsky_session` (`ctx_cap=12288`, `fold_enabled=True`)
- **Benchmark:** Official `harborframework/terminal-bench-2.1` (`20` pre-registered tasks, rootless `podman`, independent `/tests/test.sh` post-run grading)
- **Pre-Registration SHA-256:** `PREREG.md`=`78567c23ef27f5092527d1bf15ca687cd51b64c152087f4ecb595bddd5546a04`, `tasks_20_manifest.json`=`301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`
- **Verdict Gates v2 Decision:** **`FAIL_KILL_GATE`**

## Headline Paired Comparison (Arm A vs Arm B)

| Metric | Arm A (Flat Stock + DECJZ) | Arm B (Minsky Physical Rollback + DECJZ) | Paired Delta (B vs A) |
|---|---:|---:|---:|
| **Official Pass Rate** | `5/20` (`25.0%`) | `4/20` (`20.0%`) | **`-1/20` (`-5.0 pp`)** |
| **Paired Discordant Pairs** | A-only: `1` | B-only rescues: `0` | Exact McNemar `p=1.0000` |
| **Paired 90% Bootstrap CI (Acc)** | — | — | `[-15.0 pp, +0.0 pp]` |
| **Mean Peak Active KV Pos** | `9224.6` tok | `6172.8` tok | **`-33.1%`** (`90% CI [+17.9%, +39.9%]`) |
| **Mean Agent Wall Time** | `57.17s` | `46.78s` | **`-18.2%`** (`90% CI [-4.1%, +23.3%]`) |
| **KV-Exhausted Tasks** | `8/20` | `1/20` | `-7` |
| **Physical Rollbacks (`PUSH`/`POP`)** | `0 / 0` | `305 / 93` (`37058` KV tok erased) | Median POP `109.0 µs` (p95 `265.8 µs`) |

## Discordant Pair Ledger

- **Arm B Rescues (B PASS / A FAIL, `0`):** `none`
- **Arm A Only (A PASS / B FAIL, `1`):** `openssl-selfsigned-cert`
- **Both Pass (`4`):** `fix-git, prove-plus-comm, nginx-request-logging, git-leak-recovery`
- **Both Fail (`15`):** `cobol-modernization, overfull-hbox, crack-7z-hash, raman-fitting, constraints-scheduling, polyglot-c-py, vulnerable-secret, merge-diff-arc-agi-task, extract-elf, sanitize-git-repo, custom-memory-heap-crash, multi-source-data-merger, db-wal-recovery, regex-log, largest-eigenval`

## Per-Task Paired Receipt Table

| # | Task | Category | Arm A Pass | Arm B Pass | Peak KV A | Peak KV B | KV Delta | Wall A (s) | Wall B (s) | B POPs | Evicted KV | Stop A / B |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `fix-git` | software-engineering | PASS | PASS | 6493 | 6816 | +5.0% | 28.8 | 33.0 | 4 | 880 | `max_turns` / `max_turns` |
| 2 | `prove-plus-comm` | software-engineering | PASS | PASS | 2875 | 1633 | -43.2% | 19.4 | 13.4 | 1 | 530 | `agent_done` / `agent_done` |
| 3 | `cobol-modernization` | software-engineering | FAIL | FAIL | 10123 | 4624 | -54.3% | 48.6 | 38.4 | 6 | 1452 | `max_turns` / `max_turns` |
| 4 | `overfull-hbox` | debugging | FAIL | FAIL | 11814 | 9601 | -18.7% | 65.4 | 65.7 | 5 | 1774 | `kv_exhausted` / `max_turns` |
| 5 | `crack-7z-hash` | security | FAIL | FAIL | 7435 | 5195 | -30.1% | 30.7 | 27.6 | 6 | 687 | `max_turns` / `runtime_error` |
| 6 | `raman-fitting` | scientific-computing | FAIL | FAIL | 12152 | 11968 | -1.5% | 75.1 | 118.5 | 5 | 3490 | `kv_exhausted` / `max_turns` |
| 7 | `constraints-scheduling` | personal-assistant | FAIL | FAIL | 12229 | 3672 | -70.0% | 93.5 | 36.4 | 3 | 2707 | `kv_exhausted` / `max_turns` |
| 8 | `polyglot-c-py` | software-engineering | FAIL | FAIL | 4388 | 6208 | +41.5% | 31.2 | 60.8 | 7 | 2729 | `max_turns` / `max_turns` |
| 9 | `vulnerable-secret` | security | FAIL | FAIL | 11658 | 10223 | -12.3% | 54.0 | 38.4 | 6 | 958 | `kv_exhausted` / `max_turns` |
| 10 | `openssl-selfsigned-cert` | security | PASS | FAIL | 11567 | 3728 | -67.8% | 82.8 | 52.7 | 5 | 3995 | `max_turns` / `max_turns` |
| 11 | `merge-diff-arc-agi-task` | debugging | FAIL | FAIL | 6549 | 4564 | -30.3% | 43.8 | 38.6 | 6 | 1134 | `max_turns` / `max_turns` |
| 12 | `nginx-request-logging` | system-administration | PASS | PASS | 8697 | 8005 | -8.0% | 54.0 | 56.1 | 0 | 0 | `max_turns` / `agent_done` |
| 13 | `git-leak-recovery` | software-engineering | PASS | PASS | 4050 | 3636 | -10.2% | 22.8 | 28.9 | 4 | 1014 | `max_turns` / `max_turns` |
| 14 | `extract-elf` | file-operations | FAIL | FAIL | 11303 | 7818 | -30.8% | 60.4 | 39.5 | 9 | 2052 | `runtime_error` / `max_turns` |
| 15 | `sanitize-git-repo` | security | FAIL | FAIL | 11946 | 11811 | -1.1% | 55.5 | 54.1 | 2 | 294 | `kv_exhausted` / `kv_exhausted` |
| 16 | `custom-memory-heap-crash` | debugging | FAIL | FAIL | 9785 | 8208 | -16.1% | 58.0 | 47.2 | 4 | 1157 | `max_turns` / `max_turns` |
| 17 | `multi-source-data-merger` | data-processing | FAIL | FAIL | 12181 | 3460 | -71.6% | 99.1 | 46.6 | 5 | 3797 | `kv_exhausted` / `max_turns` |
| 18 | `db-wal-recovery` | file-operations | FAIL | FAIL | 5408 | 3647 | -32.6% | 33.0 | 27.2 | 4 | 948 | `max_turns` / `max_turns` |
| 19 | `regex-log` | data-processing | FAIL | FAIL | 11978 | 2216 | -81.5% | 100.3 | 33.2 | 3 | 2707 | `kv_exhausted` / `max_turns` |
| 20 | `largest-eigenval` | mathematics | FAIL | FAIL | 11861 | 6422 | -45.9% | 87.0 | 79.1 | 8 | 4753 | `kv_exhausted` / `max_turns` |

## SUMMARY

- **Verdict:** `FAIL_KILL_GATE` (`gate_accuracy_rescue=False`, `gate_efficiency_parity=False`).
- **Accuracy:** Arm A `5/20` (`25.0%`) vs Arm B `4/20` (`20.0%`), net `-1` (`-5.0 pp`), McNemar `p=1.0000`, 90% CI `[-15.0 pp, +0.0 pp]`.
- **Efficiency:** Mean Peak KV `9224.6` -> `6172.8` (`-33.1%`), Mean Agent Wall `57.17s` -> `46.78s` (`-18.2%`), `93` physical GPU POPs (median `109.0 µs`, `37058` KV tokens physically erased).
- **Receipts:** `results/ab_20task_receipt.json`, `results/base_verify_receipt.json`, `tasks_20_manifest.json`, `PREREG.md`.
