# Suite B — Official Terminal-Bench 2.1 (`n=20`) Counterfactual Multi-Branch Recovery (Stock Gemma-4 26B-A4B `Q4_K_XL`)

- **Timestamp (UTC):** `2026-12-21T23:55:09Z`
- **Frozen Manifest:** `tasks_20_manifest.json` (`sha256: 301b551acf1a8d94fb5fb411579009bd6ba460df7760de288c2a6c683e36dee3`, `20` official `harborframework/terminal-bench-2.1` rootless Podman tasks)
- **Frozen Pre-Reg:** `PREREG_COUNTERFACTUAL.md` (`sha256: d7568c2c5dc7be059e9eb997b9befa902965559f8aba9516c85acb2f8f6c3a1a`)
- **Hygiene:** ZERO training/LoRA, local RTX 3090 (`ctx_cap=12288`, `temp=0.0`), ZERO `/tests` access during agent execution or branch selection, `0` stray Podman containers.

## 1. Scoreboard

| Arm | Official Pass | Mean Turns | Total Gen Tok | Mean Peak KV | Mean Wall (s) | KV-Exh | Errs | Physical POPs (Evicted KV, Med µs) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm 0 — Vanilla Default (`16t`, `fold=0`, no DECJZ, ref) | **`6/20` (30.0%)** | `14.2` | `106473` | `8541.1` | `47.90` | `6` | `0` | 0 |
| Arm A — Flat `DECJZ` + Fold (`16t`, Run 2 ref) | **`7/20` (35.0%)** | `14.7` | `91077` | `8106.2` | `41.21` | `4` | `0` | 0 |
| Arm C — Selective High-Bloat Rollback (`16t`, ref) | **`7/20` (35.0%)** | `14.6` | `95137` | `7865.7` | `47.24` | `2` | `0` | 17 (5941 tok, 108.3 µs) |
| Arm A2 — Compute-Matched Flat Extended Control (`28t`, `DECJZ` + self-check) | **`7/20` (35.0%)** | `18.4` | `116253` | `9986.7` | `60.90` | `11` | `0` | 0 |
| Arm D — Minsky Tier-1 Counterfactual Multi-Branch (`16+12=28t`, `PUSH`/`POP`) | **`6/20` (30.0%)** *(oracle diag `7/20`, B2 trig `19`)* | `25.2` | `186650` | `9301.6` | `96.22` | `4` | `0` | 19 (144910 tok, 354.2 µs) |

## 2. Paired Comparisons (Verdict Gates v2 — Exact McNemar + Ratio-of-Means 90% Bootstrap CI)

| Comparison (Treat vs Base) | Pass (Base -> Treat) | Net Delta (90% CI) | McNemar `p` | Peak KV Delta (90% CI) | Wall Delta (90% CI) | Wins / Losses | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `Arm D (Counterfactual 28t) vs Arm A2 (Flat 28t Control)` | `7 -> 6` | **`-1` (-5.0 pp)** `[-15.0, +0.0]` | `1.0000` | `-6.9%` `[-0.1%, +13.5%]` | `+58.0%` `[-74.4%, -42.2%]` | +`none` / -`git-leak-recovery` | **`FAIL_KILL_GATE`** |
| `Arm D (Counterfactual 28t) vs Arm A (Flat DECJZ 16t)` | `7 -> 6` | **`-1` (-5.0 pp)** `[-15.0, +0.0]` | `1.0000` | `+14.8%` `[-25.2%, -7.0%]` | `+133.5%` `[-155.8%, -114.6%]` | +`none` / -`git-leak-recovery` | **`FAIL_KILL_GATE`** |
| `Arm D (Counterfactual 28t) vs Arm 0 (Vanilla Default 16t)` | `6 -> 6` | **`+0` (+0.0 pp)** `[-10.0, +10.0]` | `1.0000` | `+8.9%` `[-16.1%, -2.6%]` | `+100.9%` `[-122.7%, -81.6%]` | +`vulnerable-secret` / -`git-leak-recovery` | **`FAIL_KILL_GATE`** |
| `Arm D (Counterfactual 28t) vs Arm C (Selective Rollback 16t)` | `7 -> 6` | **`-1` (-5.0 pp)** `[-15.0, +0.0]` | `1.0000` | `+18.3%` `[-29.1%, -9.6%]` | `+103.7%` `[-123.5%, -86.3%]` | +`none` / -`git-leak-recovery` | **`FAIL_KILL_GATE`** |
| `Arm A2 (Flat 28t Control) vs Arm A (Flat DECJZ 16t)` | `7 -> 7` | **`+0` (+0.0 pp)** `[+0.0, +0.0]` | `1.0000` | `+23.2%` `[-35.5%, -13.6%]` | `+47.8%` `[-65.7%, -33.5%]` | +`none` / -`none` | **`FAIL_KILL_GATE`** |

## 3. Per-Task Pass Matrix & Arm D Branch Diagnostics

| # | Task | Category | Arm0(16) | ArmA(16) | ArmC(16) | Flat28 | ArmD(CF) | Arm D Details (Sel / Turns / POP / Evicted) |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `fix-git` | software-engineering | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | `branch1` (b1_clean_vs_b2_degraded) | `16+12t` | POP=`1` (`-7396` tok) | unsel=`PASS` |
| 2 | `prove-plus-comm` | software-engineering | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | `branch2` (b2_selfcheck_passed) | `6+9t` | POP=`1` (`-1905` tok) | unsel=`PASS` |
| 3 | `cobol-modernization` | software-engineering | fail | fail | fail | fail | fail | `branch2` (tie_prefer_b2) | `16+12t` | POP=`1` (`-8937` tok) | unsel=`fail` |
| 4 | `overfull-hbox` | debugging | fail | fail | fail | fail | fail | `branch2` (tie_prefer_b2) | `16+12t` | POP=`1` (`-11399` tok) | unsel=`fail` |
| 5 | `crack-7z-hash` | security | fail | fail | fail | fail | fail | `branch2` (b2_clean_vs_b1_degraded) | `16+12t` | POP=`1` (`-5610` tok) | unsel=`fail` |
| 6 | `raman-fitting` | scientific-computing | fail | fail | fail | fail | fail | `branch2` (tie_prefer_b2) | `16+12t` | POP=`1` (`-11243` tok) | unsel=`fail` |
| 7 | `constraints-scheduling` | personal-assistant | fail | fail | fail | fail | fail | `branch2` (tie_prefer_b2) | `6+10t` | POP=`1` (`-7016` tok) | unsel=`fail` |
| 8 | `polyglot-c-py` | software-engineering | fail | fail | fail | fail | fail | `branch1` (b1_clean_vs_b2_degraded) | `16+12t` | POP=`1` (`-3780` tok) | unsel=`fail` |
| 9 | `vulnerable-secret` | security | fail | **PASS** | **PASS** | **PASS** | **PASS** | `branch1` (b1_selfcheck_passed_no_b2) | `17+0t` | POP=`0` (`-0` tok) |
| 10 | `openssl-selfsigned-cert` | security | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | `branch2` (b2_selfcheck_passed) | `10+12t` | POP=`1` (`-5728` tok) | unsel=`PASS` |
| 11 | `merge-diff-arc-agi-task` | debugging | fail | fail | fail | fail | fail | `branch1` (b1_clean_vs_b2_degraded) | `16+12t` | POP=`1` (`-6378` tok) | unsel=`fail` |
| 12 | `nginx-request-logging` | system-administration | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | `branch2` (tie_prefer_b2) | `16+12t` | POP=`1` (`-7906` tok) | unsel=`PASS` |
| 13 | `git-leak-recovery` | software-engineering | **PASS** | **PASS** | **PASS** | **PASS** | fail | `branch2` (tie_prefer_b2) | `16+12t` | POP=`1` (`-3712` tok) | unsel=`PASS` |
| 14 | `extract-elf` | file-operations | fail | fail | fail | fail | fail | `branch2` (tie_prefer_b2) | `13+9t` | POP=`1` (`-11147` tok) | unsel=`fail` |
| 15 | `sanitize-git-repo` | security | fail | fail | fail | fail | fail | `branch2` (b2_clean_vs_b1_degraded) | `15+12t` | POP=`1` (`-10799` tok) | unsel=`fail` |
| 16 | `custom-memory-heap-crash` | debugging | fail | fail | fail | fail | fail | `branch2` (tie_prefer_b2) | `16+12t` | POP=`1` (`-9749` tok) | unsel=`fail` |
| 17 | `multi-source-data-merger` | data-processing | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | `branch1` (b1_done_with_changes) | `14+12t` | POP=`1` (`-8076` tok) | unsel=`PASS` |
| 18 | `db-wal-recovery` | file-operations | fail | fail | fail | fail | fail | `branch2` (b2_clean_vs_b1_degraded) | `16+12t` | POP=`1` (`-6236` tok) | unsel=`fail` |
| 19 | `regex-log` | data-processing | fail | fail | fail | fail | fail | `branch1` (b1_clean_vs_b2_degraded) | `16+9t` | POP=`1` (`-6673` tok) | unsel=`fail` |
| 20 | `largest-eigenval` | mathematics | fail | fail | fail | fail | fail | `branch1` (b1_clean_vs_b2_degraded) | `16+11t` | POP=`1` (`-11220` tok) | unsel=`fail` |

## SUMMARY

- **`Arm D (Counterfactual 28t) vs Arm A2 (Flat 28t Control)`:** `7/20 -> 6/20` (`-5.0 pp`, McNemar `p=1.0000`), Peak KV `-6.9%`, Wall `+58.0%` -> **`FAIL_KILL_GATE`**.
- **`Arm D (Counterfactual 28t) vs Arm A (Flat DECJZ 16t)`:** `7/20 -> 6/20` (`-5.0 pp`, McNemar `p=1.0000`), Peak KV `+14.8%`, Wall `+133.5%` -> **`FAIL_KILL_GATE`**.
- **`Arm D (Counterfactual 28t) vs Arm 0 (Vanilla Default 16t)`:** `6/20 -> 6/20` (`+0.0 pp`, McNemar `p=1.0000`), Peak KV `+8.9%`, Wall `+100.9%` -> **`FAIL_KILL_GATE`**.
- **`Arm D (Counterfactual 28t) vs Arm C (Selective Rollback 16t)`:** `7/20 -> 6/20` (`-5.0 pp`, McNemar `p=1.0000`), Peak KV `+18.3%`, Wall `+103.7%` -> **`FAIL_KILL_GATE`**.
- **`Arm A2 (Flat 28t Control) vs Arm A (Flat DECJZ 16t)`:** `7/20 -> 7/20` (`+0.0 pp`, McNemar `p=1.0000`), Peak KV `+23.2%`, Wall `+47.8%` -> **`FAIL_KILL_GATE`**.
- **Receipts:** `results/tb20_gemma4_counterfactual_receipt.json`, `results/gemma4_armA2_flat28_receipt.json`, `results/gemma4_armD_counterfactual_receipt.json`.
