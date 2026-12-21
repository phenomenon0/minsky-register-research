# 2-Backbone × Architectural-Mode 20-Task Matrix — Official Terminal-Bench 2.1

- **Timestamp (UTC):** `2026-12-20T23:07:06Z`
- **Frozen Manifest:** `tasks_20_manifest.json` (`sha256: 301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`, `20` official `harborframework/terminal-bench-2.1` rootless Podman tasks)
- **Frozen Pre-Reg:** `PREREG_ARCH_MATRIX.md` (`sha256: 210b1418386d0fbb5f494ce3ddf7f648ea8c1a571f040940030e838c29444379`)
- **Training / Cloud Spend:** **ZERO training / ZERO LoRA**, local RTX 3090 (`ctx_cap=12288`, `temp=0.0`), **`$0.00`** cloud spend.

## 1. Master 2-Backbone × Mode Scoreboard

| Backbone | Architectural Mode | Official Pass | Mean Peak KV | Mean Wall (s) | KV-Exh | Errs | DECJZ S2 | Physical POPs (Evicted KV, Med µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4 26B-A4B (`Q4_K_XL`) | Arm 0 — True Vanilla Default (`fold=0`, no DECJZ) | **`6/20` (30.0%)** | `8541.1` | `47.90` | `6` | `0` | `0` | 0 |
| Gemma-4 26B-A4B (`Q4_K_XL`) | Arm A — Minsky `DECJZ` + Fold (Run 2 ref) | **`7/20` (35.0%)** | `8106.2` | `41.21` | `4` | `0` | `75` | 0 |
| Gemma-4 26B-A4B (`Q4_K_XL`) | Arm B — Blind Auto-Rollback + `DECJZ` + Fold (Run 2 ref) | **`5/20` (25.0%)** | `6796.9` | `48.98` | `3` | `0` | `82` | 93 (52997 tok, 24.2 µs) |
| Gemma-4 26B-A4B (`Q4_K_XL`) | Arm C — Selective High-Bloat Rollback + `DECJZ` + Fold | **`7/20` (35.0%)** | `7865.7` | `47.24` | `2` | `0` | `75` | 17 (5941 tok, 108.3 µs) |
| Qwen3.5-9B (`Q4_K_M`) | Arm 0 — True Vanilla Default (no DECJZ) | **`7/20` (35.0%)** | `7442.4` | `41.54` | `3` | `0` | `0` | 0 |
| Qwen3.5-9B (`Q4_K_M`) | Arm A — Minsky `DECJZ` | **`7/20` (35.0%)** | `7854.9` | `47.66` | `2` | `0` | `49` | 0 |
| Qwen3.5-9B (`Q4_K_M`) | Arm C — Selective High-Bloat Rollback (`Q8_0` 14.25 MiB) + `DECJZ` | **`7/20` (35.0%)** | `7105.7` | `44.65` | `3` | `0` | `43` | 11 (980 tok, 210.5 µs) |

## 2. Paired Comparisons (Verdict Gates v2 — Exact McNemar + Ratio-of-Means 90% Bootstrap CI)

| Paired Comparison (Treat vs Base) | Pass (Base -> Treat) | Net Delta (90% CI) | McNemar `p` | Peak KV Delta (90% CI) | Wall Delta (90% CI) | B-only Wins / A-only Losses | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `Gemma-4: DECJZ+Fold vs Vanilla Default` | `6 -> 7` | **`+1` (+5.0 pp)** `[+0.0, +15.0]` | `1.0000` | `-5.1%` `[-6.1%, +16.1%]` | `-14.0%` `[+0.8%, +26.0%]` | +`vulnerable-secret` / -`none` | **`FAIL_KILL_GATE`** |
| `Gemma-4: Selective Rollback+DECJZ+Fold vs Vanilla Default` | `6 -> 7` | **`+1` (+5.0 pp)** `[+0.0, +15.0]` | `1.0000` | `-7.9%` `[-3.2%, +18.4%]` | `-1.4%` `[-13.8%, +15.3%]` | +`vulnerable-secret` / -`none` | **`FAIL_KILL_GATE`** |
| `Gemma-4: Selective Rollback vs Flat DECJZ` | `7 -> 7` | **`+0` (+0.0 pp)** `[+0.0, +0.0]` | `1.0000` | `-3.0%` `[-1.6%, +8.1%]` | `+14.7%` `[-19.4%, -10.2%]` | +`none` / -`none` | **`FAIL_KILL_GATE`** |
| `Gemma-4: Selective Rollback vs Blind Rollback` | `5 -> 7` | **`+2` (+10.0 pp)** `[+0.0, +20.0]` | `0.5000` | `+15.7%` `[-27.2%, -6.6%]` | `-3.5%` `[-9.6%, +14.4%]` | +`vulnerable-secret, multi-source-data-merger` / -`none` | **`PASS_ACCURACY_RESCUE`** |
| `Qwen3.5-9B: Minsky DECJZ vs Vanilla Default` | `7 -> 7` | **`+0` (+0.0 pp)** `[+0.0, +0.0]` | `1.0000` | `+5.5%` `[-16.9%, +3.6%]` | `+14.7%` `[-31.2%, +1.7%]` | +`none` / -`none` | **`FAIL_KILL_GATE`** |
| `Qwen3.5-9B: Selective Rollback+DECJZ vs Vanilla Default` | `7 -> 7` | **`+0` (+0.0 pp)** `[+0.0, +0.0]` | `1.0000` | `-4.5%` `[-5.6%, +14.1%]` | `+7.5%` `[-27.0%, +11.2%]` | +`none` / -`none` | **`FAIL_KILL_GATE`** |
| `Qwen3.5-9B: Selective Rollback vs Flat DECJZ` | `7 -> 7` | **`+0` (+0.0 pp)** `[+0.0, +0.0]` | `1.0000` | `-9.5%` `[+1.3%, +18.6%]` | `-6.3%` `[-4.9%, +17.1%]` | +`none` / -`none` | **`FAIL_KILL_GATE`** |

## 3. Per-Task Pass Matrix (20 Official Terminal-Bench 2.1 Tasks)

| # | Task | Category | G4-Van | G4-DECJZ | G4-Blind | G4-SelRB | Q9-Van | Q9-DECJZ | Q9-SelRB |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `fix-git` | software-engineering | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| 2 | `prove-plus-comm` | software-engineering | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| 3 | `cobol-modernization` | software-engineering | fail | fail | fail | fail | fail | fail | fail |
| 4 | `overfull-hbox` | debugging | fail | fail | fail | fail | fail | fail | fail |
| 5 | `crack-7z-hash` | security | fail | fail | fail | fail | fail | fail | fail |
| 6 | `raman-fitting` | scientific-computing | fail | fail | fail | fail | fail | fail | fail |
| 7 | `constraints-scheduling` | personal-assistant | fail | fail | fail | fail | **PASS** | **PASS** | **PASS** |
| 8 | `polyglot-c-py` | software-engineering | fail | fail | fail | fail | fail | fail | fail |
| 9 | `vulnerable-secret` | security | fail | **PASS** | fail | **PASS** | fail | fail | fail |
| 10 | `openssl-selfsigned-cert` | security | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| 11 | `merge-diff-arc-agi-task` | debugging | fail | fail | fail | fail | fail | fail | fail |
| 12 | `nginx-request-logging` | system-administration | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| 13 | `git-leak-recovery` | software-engineering | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** |
| 14 | `extract-elf` | file-operations | fail | fail | fail | fail | fail | fail | fail |
| 15 | `sanitize-git-repo` | security | fail | fail | fail | fail | fail | fail | fail |
| 16 | `custom-memory-heap-crash` | debugging | fail | fail | fail | fail | fail | fail | fail |
| 17 | `multi-source-data-merger` | data-processing | **PASS** | **PASS** | fail | **PASS** | **PASS** | **PASS** | **PASS** |
| 18 | `db-wal-recovery` | file-operations | fail | fail | fail | fail | fail | fail | fail |
| 19 | `regex-log` | data-processing | fail | fail | fail | fail | fail | fail | fail |
| 20 | `largest-eigenval` | mathematics | fail | fail | fail | fail | fail | fail | fail |

## SUMMARY

- **`Gemma-4: DECJZ+Fold vs Vanilla Default`:** `6/20 -> 7/20` (`+5.0 pp`, McNemar `p=1.0000`), Peak KV `-5.1%`, Wall `-14.0%` -> **`FAIL_KILL_GATE`**.
- **`Gemma-4: Selective Rollback+DECJZ+Fold vs Vanilla Default`:** `6/20 -> 7/20` (`+5.0 pp`, McNemar `p=1.0000`), Peak KV `-7.9%`, Wall `-1.4%` -> **`FAIL_KILL_GATE`**.
- **`Gemma-4: Selective Rollback vs Flat DECJZ`:** `7/20 -> 7/20` (`+0.0 pp`, McNemar `p=1.0000`), Peak KV `-3.0%`, Wall `+14.7%` -> **`FAIL_KILL_GATE`**.
- **`Gemma-4: Selective Rollback vs Blind Rollback`:** `5/20 -> 7/20` (`+10.0 pp`, McNemar `p=0.5000`), Peak KV `+15.7%`, Wall `-3.5%` -> **`PASS_ACCURACY_RESCUE`**.
- **`Qwen3.5-9B: Minsky DECJZ vs Vanilla Default`:** `7/20 -> 7/20` (`+0.0 pp`, McNemar `p=1.0000`), Peak KV `+5.5%`, Wall `+14.7%` -> **`FAIL_KILL_GATE`**.
- **`Qwen3.5-9B: Selective Rollback+DECJZ vs Vanilla Default`:** `7/20 -> 7/20` (`+0.0 pp`, McNemar `p=1.0000`), Peak KV `-4.5%`, Wall `+7.5%` -> **`FAIL_KILL_GATE`**.
- **`Qwen3.5-9B: Selective Rollback vs Flat DECJZ`:** `7/20 -> 7/20` (`+0.0 pp`, McNemar `p=1.0000`), Peak KV `-9.5%`, Wall `-6.3%` -> **`FAIL_KILL_GATE`**.
- **Receipts:** `results/arch_matrix_20task_receipt.json`, per-arm `results/<arm_id>_receipt.json`, `PREREG_ARCH_MATRIX.md`.
