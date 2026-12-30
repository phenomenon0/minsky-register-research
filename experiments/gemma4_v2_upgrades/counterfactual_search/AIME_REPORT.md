# Suite A — Official AIME 2025 (`n=30`) Two-Tier Pre-Question Counterfactual Multi-Branch Search (Stock Gemma-4 26B-A4B `Q4_K_XL`)

- **Timestamp (UTC):** `2026-12-21T22:15:45Z`
- **Model:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (Stock `Q4_K_XL`, **ZERO training / ZERO LoRA**, greedy `temp=0.0`)
- **Session Binary:** `/var/tmp/eureka-gemma4-minsky/gemma4_minsky_session` (`sha256: 039dd9eb735d610e...`, `ctx_cap=12288`, `fold=True`)
- **Budget:** `B=2048` per branch (`rf_toks=256`), total ceiling `<= 6144`
- **Dataset / Protocol SHA-256:** `aime2025_problems.json`=`9d3360ed5cde280192cbd7666e2c740478a59371a80e098d247b7f29445b85c7`, `protocol`=`760c32b9f9568ffac4ac34b0200df632631e082596061fc9591e7d4f85cc12bd`, `PREREG`=`d7568c2c5dc7be059e9eb997b9befa902965559f8aba9516c85acb2f8f6c3a1a`
- **Live Tier-1 Zero-Drift Canary (`Arm 3 B1 == Arm 1`):** `text=30/30`, `pred=30/30`

## 1. Scoreboard (Zero-Tool Apples-to-Apples + Clearly Separated Tool Row)

| Arm | Tools | Final Accuracy | Oracle Coverage (Any Branch) | Mean Peak KV (Max) | Total Gen Tok | Mean Wall (s) | Early Exit | POPs (Med µs, Erased KV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Arm 0 — Vanilla Single-Shot (`<=2048`, no DECJZ) | 0 | **`0/30` (0.0%)** | `0/30` (0.0%) | `2237.2` (`2383`) | `61440` | `16.21` | `0/30` | 0 |
| Arm 1 — Single-Shot `DECJZ` (`<=2048`, `rf=256`) | 0 | **`7/30` (23.3%)** | `7/30` (23.3%) | `2175.5` (`2378`) | `59416` | `15.74` | `0/30` | 0 |
| Arm 2 — Compute-Matched Flat 3-Attempt (`<=6144`, `DECJZ`) | 0 | **`14/30` (46.7%)** | `14/30` (46.7%) | `4954.7` (`6631`) | `137565` | `37.51` | `19/30` | 0 |
| Arm 3A — Minsky Tier-1 Counterfactual 3-Branch (`<=6144`, `DECJZ` + `PUSH`/`POP`) | 0 | **`12/30` (40.0%)** | `12/30` (40.0%) | `2369.5` (`2541`) | `161588` | `43.17` | `9/30` | 81 (130.9 µs, 180285 tok) |
| Arm 3B — Minsky Tier-1 + Isolated 5s Python Adjudicator (`<=6144`, tool-augmented) | 5s Python (disagreements) | **`12/30` (40.0%)** | `13/30` (43.3%) | `2378.1` (`2545`) | `162853` | `43.54` | `9/30` | 81 (130.8 µs, 182238 tok) |

## 2. Paired Verdict Gates v2 Comparisons (Exact McNemar + 90% Paired Bootstrap CI)

| Comparison (Treat vs Base) | Correct (Base -> Treat) | Net Delta (90% CI) | McNemar `p` | Peak KV Delta (90% CI) | Wall Delta (90% CI) | Wins / Losses | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `Arm 1 (DECJZ) vs Arm 0 (Vanilla)` | `0 -> 7` | **`+7` (+23.3 pp)** `[+10.0, +36.7]` | `0.0156` | `-2.8%` `[+1.2%, +4.3%]` | `-2.9%` `[+1.4%, +4.5%]` | +`AIME2025-02, AIME2025-03, AIME2025-04, AIME2025-05, AIME2025-10, AIME2025-11, AIME2025-30` / -`none` | **`PASS_ACCURACY_RESCUE`** |
| `Arm 3A (Minsky Counterfactual Pure) vs Arm 0 (Vanilla)` | `0 -> 12` | **`+12` (+40.0 pp)** `[+26.7, +53.3]` | `0.0005` | `+5.9%` `[-6.6%, -5.1%]` | `+166.3%` `[-180.0%, -151.7%]` | +`AIME2025-01, AIME2025-02, AIME2025-03, AIME2025-04, AIME2025-05, AIME2025-10, AIME2025-11, AIME2025-15, AIME2025-16, AIME2025-20, AIME2025-25, AIME2025-30` / -`none` | **`PASS_ACCURACY_RESCUE`** |
| `Arm 3A (Minsky Counterfactual Pure) vs Arm 1 (DECJZ)` | `7 -> 12` | **`+5` (+16.7 pp)** `[+6.7, +30.0]` | `0.0625` | `+8.9%` `[-10.6%, -7.3%]` | `+174.3%` `[-188.7%, -158.9%]` | +`AIME2025-01, AIME2025-15, AIME2025-16, AIME2025-20, AIME2025-25` / -`none` | **`PASS_ACCURACY_RESCUE`** |
| `Arm 3A (Minsky Pure, 0-tool) vs Arm 2 (Flat 3-Attempt, 0-tool)` | `14 -> 12` | **`-2` (-6.7 pp)** `[-13.3, +0.0]` | `0.5000` | `-52.2%` `[+49.2%, +54.9%]` | `+15.1%` `[-22.3%, -8.5%]` | +`none` / -`AIME2025-08, AIME2025-17` | **`FAIL_KILL_GATE`** |
| `Arm 3B (+5s Python Adjudicator) vs Arm 3A (Pure, 0-tool)` | `12 -> 12` | **`+0` (+0.0 pp)** `[-16.7, +16.7]` | `1.0000` | `+0.4%` `[-0.6%, -0.2%]` | `+0.9%` `[-1.4%, -0.4%]` | +`AIME2025-21, AIME2025-22, AIME2025-24, AIME2025-27` / -`AIME2025-15, AIME2025-16, AIME2025-20, AIME2025-25` | **`FAIL_KILL_GATE`** |
| `Arm 3B (+5s Python Adjudicator) vs Arm 2 (Flat 3-Attempt, 0-tool)` | `14 -> 12` | **`-2` (-6.7 pp)** `[-23.3, +10.0]` | `0.7539` | `-52.0%` `[+49.1%, +54.6%]` | `+16.1%` `[-23.4%, -9.4%]` | +`AIME2025-21, AIME2025-22, AIME2025-24, AIME2025-27` / -`AIME2025-08, AIME2025-15, AIME2025-16, AIME2025-17, AIME2025-20, AIME2025-25` | **`FAIL_KILL_GATE`** |

## 3. Per-Problem Receipt Table (All 30 Official AIME 2025 Problems)

| # | ID | Gold | Arm 0 | Arm 1 | Arm 2 (cands) | Arm 3A (cands) | Arm 3B (py) | KV A2 / 3A |
|---:|---|---:|---:|---:|---|---|---|---:|
| 1 | `AIME2025-01` | `70` | `None` (no) | `None` (no) | `70` (**OK**) `[70,70]` | `70` (**OK**) `[70,70]` | `70` (**OK**) `(py=70)` | `6468` / `2297` |
| 2 | `AIME2025-02` | `16` | `None` (no) | `16` (**OK**) | `16` (**OK**) `[16,16]` | `16` (**OK**) `[16,16]` | `16` (**OK**) `(early)` | `4427` / `2377` |
| 3 | `AIME2025-03` | `504` | `None` (no) | `504` (**OK**) | `504` (**OK**) `[504,504]` | `504` (**OK**) `[504,504]` | `504` (**OK**) `(early)` | `4136` / `2339` |
| 4 | `AIME2025-04` | `77` | `None` (no) | `77` (**OK**) | `77` (**OK**) `[77,77]` | `77` (**OK**) `[77,77]` | `77` (**OK**) `(early)` | `3904` / `2362` |
| 5 | `AIME2025-05` | `117` | `None` (no) | `117` (**OK**) | `117` (**OK**) `[117,117]` | `117` (**OK**) `[117,117]` | `117` (**OK**) `(early)` | `4371` / `2321` |
| 6 | `AIME2025-06` | `279` | `None` (no) | `182` (no) | `182` (no) `[182,182]` | `182` (no) `[182,144,182]` | `182` (no) `(py:no_valid_aime_int_in_stdout)` | `4391` / `2353` |
| 7 | `AIME2025-07` | `62` | `None` (no) | `None` (no) | `None` (no) `[—]` | `None` (no) `[—]` | `None` (no) `(py:nonzero_exit_1)` | `6527` / `2360` |
| 8 | `AIME2025-08` | `588` | `None` (no) | `None` (no) | `588` (**OK**) `[588]` | `None` (no) `[—]` | `None` (no) `(py:no_valid_aime_int_in_stdout)` | `5818` / `2329` |
| 9 | `AIME2025-09` | `821` | `None` (no) | `113` (no) | `113` (no) `[113,113]` | `113` (no) `[113,113]` | `113` (no) `(early)` | `4446` / `2396` |
| 10 | `AIME2025-10` | `468` | `None` (no) | `468` (**OK**) | `468` (**OK**) `[468,468]` | `468` (**OK**) `[468,468]` | `468` (**OK**) `(early)` | `3912` / `2115` |
| 11 | `AIME2025-11` | `49` | `None` (no) | `49` (**OK**) | `49` (**OK**) `[49,49]` | `49` (**OK**) `[49,49]` | `49` (**OK**) `(early)` | `4101` / `2305` |
| 12 | `AIME2025-12` | `259` | `None` (no) | `None` (no) | `None` (no) `[—]` | `None` (no) `[—]` | `None` (no) `(py:no_valid_aime_int_in_stdout)` | `6631` / `2464` |
| 13 | `AIME2025-13` | `81` | `None` (no) | `None` (no) | `None` (no) `[—]` | `154` (no) `[154,154]` | `154` (no) `(py:nonzero_exit_1)` | `6181` / `2518` |
| 14 | `AIME2025-14` | `510` | `None` (no) | `None` (no) | `526` (no) `[526]` | `105` (no) `[105,105]` | `105` (no) `(py:nonzero_exit_1)` | `6543` / `2323` |
| 15 | `AIME2025-15` | `106` | `None` (no) | `44` (no) | `106` (**OK**) `[44,106,106]` | `106` (**OK**) `[44,197,106]` | `44` (no) `(py:nonzero_exit_1)` | `6162` / `2448` |
| 16 | `AIME2025-16` | `237` | `None` (no) | `None` (no) | `237` (**OK**) `[237,237]` | `237` (**OK**) `[237]` | `None` (no) `(py:no_valid_aime_int_in_stdout)` | `6028` / `2355` |
| 17 | `AIME2025-17` | `293` | `None` (no) | `None` (no) | `293` (**OK**) `[293]` | `None` (no) `[—]` | `None` (no) `(py:nonzero_exit_1)` | `5879` / `2469` |
| 18 | `AIME2025-18` | `204` | `None` (no) | `451` (no) | `451` (no) `[451,451]` | `451` (no) `[451,334,451]` | `451` (no) `(py:no_valid_aime_int_in_stdout)` | `3884` / `2352` |
| 19 | `AIME2025-19` | `82` | `None` (no) | `444` (no) | `444` (no) `[444,444]` | `444` (no) `[444,114,444]` | `444` (no) `(py:nonzero_exit_1)` | `4379` / `2341` |
| 20 | `AIME2025-20` | `149` | `None` (no) | `145` (no) | `149` (**OK**) `[145,149,149]` | `149` (**OK**) `[145,149,149]` | `145` (no) `(py:nonzero_exit_1)` | `6082` / `2368` |
| 21 | `AIME2025-21` | `610` | `None` (no) | `840` (no) | `840` (no) `[840,840]` | `840` (no) `[840,761,840]` | `610` (**OK**) `(py=610)` | `4073` / `2541` |
| 22 | `AIME2025-22` | `907` | `None` (no) | `746` (no) | `746` (no) `[746,746]` | `746` (no) `[746,440,746]` | `907` (**OK**) `(py=907)` | `4382` / `2344` |
| 23 | `AIME2025-23` | `336` | `None` (no) | `360` (no) | `360` (no) `[360,360]` | `360` (no) `[360,360]` | `360` (no) `(early)` | `4265` / `2328` |
| 24 | `AIME2025-24` | `113` | `None` (no) | `112` (no) | `112` (no) `[112,112]` | `112` (no) `[112,34,112]` | `113` (**OK**) `(py=113)` | `4370` / `2329` |
| 25 | `AIME2025-25` | `19` | `None` (no) | `58` (no) | `19` (**OK**) `[58,19,19]` | `19` (**OK**) `[58,19]` | `58` (no) `(py:nonzero_exit_1)` | `6457` / `2485` |
| 26 | `AIME2025-26` | `104` | `None` (no) | `147` (no) | `147` (no) `[147,147]` | `165` (no) `[147,165,165]` | `147` (no) `(py:nonzero_exit_1)` | `4157` / `2372` |
| 27 | `AIME2025-27` | `735` | `None` (no) | `459` (no) | `459` (no) `[459,459]` | `500` (no) `[459,500,500]` | `735` (**OK**) `(py=735)` | `3884` / `2352` |
| 28 | `AIME2025-28` | `248` | `None` (no) | `157` (no) | `157` (no) `[157,157]` | `157` (no) `[157,157]` | `157` (no) `(early)` | `4447` / `2397` |
| 29 | `AIME2025-29` | `60` | `None` (no) | `55` (no) | `55` (no) `[55,55]` | `117` (no) `[55,117,117]` | `55` (no) `(py:nonzero_exit_1)` | `3940` / `2398` |
| 30 | `AIME2025-30` | `240` | `None` (no) | `240` (**OK**) | `240` (**OK**) `[240,240]` | `240` (**OK**) `[240,189,240]` | `240` (**OK**) `(py:no_valid_aime_int_in_stdout)` | `4397` / `2347` |

## SUMMARY

- **Zero-Tool Accuracy Ladder:** Arm 0 Vanilla `0/30` (0.0%) -> Arm 1 DECJZ `7/30` (23.3%) -> Arm 2 Flat 3-Attempt `14/30` (46.7%, oracle `14/30`) -> Arm 3A Minsky Tier-1 Counterfactual `12/30` (40.0%, oracle `12/30`).
- **Tool-Augmented Separate Row (Arm 3B +5s Python Adjudicator):** `12/30` (40.0%, oracle `13/30`, Python invoked `21` times, valid int `5`).
- **`Arm 1 (DECJZ) vs Arm 0 (Vanilla)`:** `0 -> 7` (`+23.3 pp`, McNemar `p=0.0156`), Peak KV `-2.8%`, Wall `-2.9%` -> **`PASS_ACCURACY_RESCUE`**.
- **`Arm 3A (Minsky Counterfactual Pure) vs Arm 0 (Vanilla)`:** `0 -> 12` (`+40.0 pp`, McNemar `p=0.0005`), Peak KV `+5.9%`, Wall `+166.3%` -> **`PASS_ACCURACY_RESCUE`**.
- **`Arm 3A (Minsky Counterfactual Pure) vs Arm 1 (DECJZ)`:** `7 -> 12` (`+16.7 pp`, McNemar `p=0.0625`), Peak KV `+8.9%`, Wall `+174.3%` -> **`PASS_ACCURACY_RESCUE`**.
- **`Arm 3A (Minsky Pure, 0-tool) vs Arm 2 (Flat 3-Attempt, 0-tool)`:** `14 -> 12` (`-6.7 pp`, McNemar `p=0.5000`), Peak KV `-52.2%`, Wall `+15.1%` -> **`FAIL_KILL_GATE`**.
- **`Arm 3B (+5s Python Adjudicator) vs Arm 3A (Pure, 0-tool)`:** `12 -> 12` (`+0.0 pp`, McNemar `p=1.0000`), Peak KV `+0.4%`, Wall `+0.9%` -> **`FAIL_KILL_GATE`**.
- **`Arm 3B (+5s Python Adjudicator) vs Arm 2 (Flat 3-Attempt, 0-tool)`:** `14 -> 12` (`-6.7 pp`, McNemar `p=0.7539`), Peak KV `-52.0%`, Wall `+16.1%` -> **`FAIL_KILL_GATE`**.
