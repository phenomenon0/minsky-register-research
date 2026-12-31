# Report #1: Live RTX 3090 `C7-CODE` Amendment A1 Calibration Canary & Astra Forensic Postmortem

- **Date (UTC):** `2026-12-27`
- **Engine & Binary:** `feat/minsky-omega-v2-unified` @ `2256eff`, `/tmp/minsky-omega-build/v2-unified/session_v2_unified` (`SHA-256: f1471a3373676085f644d80d6a697674051c8cbe3c45778c2902071b64b21145`), `--ctx 12288 --swa-cap 8192 --fold` (plus `--transactional` for `arm2_omega_d1792`)
- **Model (Zero Training):** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`17,090,276,672 B`)
- **Preregistration:** [2026-12-27-c7-code-arena.md](file:///home/omen/worktrees/minsky-omega-lab/omega/prereg/2026-12-27-c7-code-arena.md) Amendment A1 (`PREREG_A1_SHA256: 10594d93655c0a321630bbf6adec4230f8a357fbc6c94b7a4a2ee719935600a0`)
- **Astra Forensic Audit:** [c7_code_canary_forensic_astra.md](file:///home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/c7_code_canary_forensic_astra.md) (`gpt-6.3-astra --effort xhigh`)
- **Receipts Directory:** [canary-6task-a1](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/c7-code/canary-6task-a1)

---

## 1. Executive Summary

We executed the complete 6-task diverse calibration canary (one task per domain: `c11_mem`, `c11_algo`, `py_algo`, `py_proto`, `num_bit`, `multi_file`) on stock, untrained `Gemma-4 26B` across both matched-budget campaigns (`Campaign T = 16,384` physical decode rows/task; `Campaign W = 60.0 s` wall-clock/task) at `D = 1,792` tokens/turn, with strictly offline Phase-2 disjoint hidden grading (`gcc -O3` + `clang-21` ASan/UBSan on C11; `python3 -I -B` on Python).

- **Campaign W Judge Verdict (`judge_canary_W.json`):** **`CANARY_DIAGNOSTIC`** (`0` structural errors, uniform C11 bridge hash across all 3 arms).
- **Headline Finding:** Stock `Gemma-4 26B` **genuinely solves hard C11 systems bugs** — including a C11 Robin Hood hash table (`10/10` hidden under `gcc -O3` + ASan/UBSan across all 3 arms in Campaign T) and a **3-file coupled C11 key-value store + WAL** (`multi_c11_kv_wal`, `5/5` public + `10/10` hidden on `arm0_flat_d1792_T`).
- **Why `arm2_omega_d1792` did not yet beat `arm0_flat_d1792` (`1/6` vs `2/6` in T; `0/6` vs `1/6` in W):** Astra's forensic postmortem proved that **144 of 169 Campaign T attempts (85.2%) never reached the verifier**, driven by three concrete, fixable harness/horizon bugs rather than an inherent `alpha = 0.35` penalty.

---

## 2. Complete Dual-Campaign Live RTX 3090 Results

### 2.1 Campaign T — Matched Physical Decode Rows (`16,384` rows/task)

| Arm (`D = 1,792`) | Solves (`Pub + Hid`) | Public Passes | Mean Hidden Gain | Applied Patches | `FILE:` Colon Rejects | Truncations | Physical Rows | Wall Time | `LlbOmegaTx` / `232 B` / `Rep` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_flat_d1792` (`B=1`, serial ratchet) | **`2/6`** | `3/6` | `0.4833` | `11/53` | `16` | `25/53` (`47%`) | `69,936` | `772.1 s` | `0 / 0 / 0` |
| `arm1_bon_d1792` (`B=4`, Best-of-4) | **`1/6`** | `2/6` | `0.3167` | `8/56` | `13` | `35/56` (`63%`) | `75,580` | **`431.8 s`** | `0 / 0 / 0` |
| `arm2_omega_d1792` (`B=4`, `--transactional`) | **`1/6`** | `2/6` | `0.3167` | `6/60` | `17` | `37/60` (`62%`) | `82,816` | `484.5 s` | **`2 / 6 / 13`** |

*(Provenance disclosure: `arm2_omega_d1792_T` ran after committing `771ae10`, which fixed `LLB_EV_EXEC_ERROR` inside `232 B` compile-error witnesses in `c7_tx_exports.c`; `arm0`/`arm1` T used pre-fix bridge hash `45efc8982c94`, while all three Campaign W arms share the identical post-fix bridge hash `45e3e57748c2`.)*

### 2.2 Campaign W — Matched Wall-Clock Time (`60.0 s`/task, Judge Verdict: `CANARY_DIAGNOSTIC`)

| Arm (`D = 1,792`) | Solves (`Pub + Hid`) | Public Passes | Mean Hidden Gain | Truncations | Physical Rows | Wall Time | `LlbOmegaTx` / `232 B` / `Rep` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm0_flat_d1792` (`B=1`) | **`1/6`** (`robin_hood_ht` @ `43.3 s`) | `1/6` | `0.1667` | `9/26` (`35%`) | `35,489` | `383.0 s` | `0 / 0 / 0` |
| `arm1_bon_d1792` (`B=4`) | **`1/6`** (`robin_hood_ht` @ `39.7 s`) | `1/6` | `0.1667` | `22/48` (`46%`) | `75,476` | `469.2 s` | `0 / 0 / 0` |
| `arm2_omega_d1792` (`B=4`, `--transactional`) | **`0/6`** *(1 late tx @ `76.5 s`, honestly uncredited)* | `0/6` | `0.0000` | `23/52` (`44%`) | `83,716` | `500.2 s` | **`1 / 3 / 12`** |

### 2.3 Per-Task Breakdown (Campaign T)

| Task | Domain | `arm0_flat_d1792` | `arm1_bon_d1792` | `arm2_omega_d1792` | Root Cause / Note |
|---|---|---|---|---|---|
| `c11_mem_tlv_parser` | `c11_mem` | `6/6` pub, `9/10` hid (`11.4 s`) | `6/6` pub, `9/10` hid (`23.9 s`) | `6/6` pub, `9/10` hid (`28.5 s`, `tx=1`) | All 3 arms missed hidden `h7_empty_container_depth7` (legitimate hidden spec test). |
| `c11_algo_robin_hood_ht` | `c11_algo` | **SOLVED** (`10/10`, `44.2 s`, `r=3`) | **SOLVED** (`10/10`, `36.4 s`, `r=1`) | **SOLVED** (`10/10`, `74.0 s`, `r=2`, `tx=1`) | `arm2` lost Round 1 to `FILE:` colon rejections on Lanes 2 & 3. |
| `py_algo_regex_nfa` | `py_algo` | `2/6` pub (`10/10` trunc) | `2/6` pub (`12/12` trunc) | `2/6` pub (`12/12` trunc) | Exact BPE reference needs `2,212` (`FULL_FILE`) / `3,138` (`SEARCH/REPLACE`) tokens `> 1,792`. |
| `py_proto_http_chunked` | `py_proto` | `1/6` pub (`15` patch err, `1` trunc) | `1/6` pub (`10` trunc, `2` colon) | `1/6` pub (`7` trunc, `5` colon) | Fits in `1,072–1,481` tokens; dominated by `FILE:` colon & mixed format errors. |
| `num_bit_f16_rtne` | `num_bit` | `2/8` pub (`10/10` trunc) | `2/8` pub (`12/12` trunc) | `2/8` pub (`12/12` trunc) | Exact BPE `SEARCH/REPLACE` reference needs `1,943` tokens `> 1,792`. |
| `multi_c11_kv_wal` | `multi_file` | **SOLVED** (`5/5` pub, `10/10` hid, `r=13`) | `2/5` pub (`r=3`, `0` ratchet) | `2/5` pub (`r=3`, `6` trunc + `6` colon) | Proved multi-round ratcheting (`r=11->12->13` in just `3,707` rows) beats blind Best-of-N. |

---

## 3. Four Verified Root Causes Isolated by Astra (`c7_code_canary_forensic_astra.md`)

1. **`FILE:` Colon Grammar Mismatch (46 Campaign T + 13 Flat W Rejections):** Prompts printed `=== FILE: <name> ===` while `patch_engine.py` required `FILE <name>` without a colon. Up to `42/46` Campaign T patches died solely at that single character.
2. **Horizon Floor & Shortened Final-Round Clamping (`97` Truncations):** Exact CPU Gemma-4 BPE tokenization proved `py_algo_regex_nfa` (`2,212–3,138` tokens) and `num_bit_f16_rtne` (`1,943` tokens as `SEARCH/REPLACE`) cannot fit inside `D = 1,792` (`98,304` rows burned with `0` applied patches). Another `31/97` truncations came from clamping the final round's `cur_D = rem_rows // B` down to `512–735` tokens.
3. **Misfired Repulsive MoE Censors (`12/13` in T, `12/12` in W):** `run_code_arena.py` triggered `SET_AGENCY_BANK mode="repulsive"` on `FILE:` syntax errors and truncated outputs rather than restricting repulsion strictly to externally verified public test failures. Crucially, Astra found **no independent syntax penalty from `alpha = 0.35`** (Round-1 pre-repulsion truncation was `7/18` on Omega perturbed lanes vs `9/18` on unperturbed BoN).
4. **Parallel Width vs Round Depth:** Under `T = 16,384` rows at `B = 4, D = 1,792`, parallel arms received only `3` rounds (spending `4,440–4,636` rows on sync padding), whereas `arm0_flat` climbed `multi_c11_kv_wal` across rounds `11 -> 12 -> 13` in only `3,707` tokens once it cleared format errors.

---

## 4. Immediate Action Plan (Transitioning to Engine V2.1)

1. **Apply Astra's 4 surgical arena fixes (zero task hints, identical across all 3 arms):** accept `FILE:?` / `FULL_FILE:?` and strip the colon from displayed source headers; restrict repulsive censors strictly to verified public test failures; avoid launching artificially truncated `< 1,024`-token final rounds; and add V2.1 `D = 3,072` & `D = 4,096` (`--unbounded-swa 4 --ctx 24576`) arm configs.
2. **Certify Engine V2.1 (`fa0ccd5`, Astra Round 2 `CLEAR_FOR_SILICON`) on live RTX 3090** (`D = 1,040` multi-wrap exactness, `PUSH(eager=True) -> 1,100 decode -> POP`, `D = 2,048` zero-copy `ABORT_BATCH`, `B = 4, D = 4,096` transactional `LlbOmegaTx`, and 4-tool `compute-sanitizer`), then deliver **Report #2**.

## SUMMARY
- **Live RTX 3090 Amendment A1 Results:** Campaign T `arm0=2/6`, `arm1=1/6`, `arm2=1/6` (real `LlbOmegaTx` + `232 B` witnesses + repulsive censors active); Campaign W `CANARY_DIAGNOSTIC` (`arm0=1/6`, `arm1=1/6`, `arm2=0/6` with 1 uncredited late commit at `76.5 s`).
- **Four Fixable Bottlenecks Isolated:** `FILE:` colon rejection (46 T patches), `D = 1,792` < BPE floor of `py_algo_regex_nfa` (`2,212–3,138`) & `num_bit_f16_rtne` (`1,943`), `31` shortened final-round truncations, and `12/13` repulsive censors firing on syntax/truncated outputs instead of verified test failures.
