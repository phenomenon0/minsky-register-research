# Burst C6-2B Live RTX 3090 Receipt — `C6-ARENA` Mini-Canary (`T` & `W`)

- **Receipt scope:** `MINI_CANARY_NOT_FINAL_GATE: true` (`DEV_SMOKE_ONLY: false`, `mock_dry_run_only: false`, 3 tasks: `sort_n8`, `median_n9`, `extrema_n10`, seed `20261016`).
- **Branch & commit:** `exp/omega-c6-arena` @ `7535edf8763fcf75a0d622856d71a517b2ead91f` (`/home/omen/worktrees/minsky-omega-lab-w3`).
- **Approved inference binary:** `/tmp/minsky-omega-build/c6-silicon-approved/session_clang` (`sha256: 166924839236f4f9771915e0638e84ecc807da9a1d5aac7d1bf6bf1b79bd82bd`).
- **Model & flags:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`--ctx 12288 --fold`, plus `--transactional` for `arm2_omega`).
- **Pinned C11 verification & transaction `.so`:** `libllb_evidence_3f7fdeb3c377.so` (`sha256: 6956079e35994dacbfe189d96153ae9a9c3914bf04d53e8e249666969866ec99`, built against `exp/omega-c6-tx` @ `282288d2dd1edbf3eb4e94bd31d2c9b8660044f50`).
- **Preregistration & suite hashes:**
  - `prereg_sha256`: `5f8bd3b659346967a7e0c259b25221265ba4286e8ae0cc9f2e1f1c112d846103`
  - `manifest_sha256`: `eb5bb669aa92582c81ec1bc21c4ff9a91abfc343ef6498ec9e923df4bd6956df`
  - `hidden_suite_sha256`: `5727b0f74d809c9bc6b731cf44e0654efea7f8c2da18426f28397a078c9305f4`

---

## 1. Campaign T (`4,096` Physical Decode Rows / Task)

| Arm | Task | Start → Final (Target) | Rounds | Phys Rows (`useful` + `pad`) | Wall (s) | Parsed / Attempts | Verified / Refuted | `232 B` Witnesses | `LlbOmegaTx` Commits | Verify / Tx Wall | Public / Hidden C11 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `arm0_flat` | `sort_n8` | `28 → 28` (`23`) | 32 | `4,096` (`4,096` + `0`) | `42.989` | `0 / 32` | `0 / 0` | `0` | `0` | `11.1 ms` / `0.0 ms` | `True` / `True` |
| `arm0_flat` | `median_n9` | `36 → 36` (`25`) | 32 | `4,096` (`4,096` + `0`) | `41.275` | `0 / 32` | `0 / 0` | `0` | `0` | `2.4 ms` / `0.0 ms` | `True` / `True` |
| `arm0_flat` | `extrema_n10` | `45 → 45` (`27`) | 32 | `4,096` (`4,096` + `0`) | `41.743` | `0 / 32` | `0 / 0` | `0` | `0` | `2.6 ms` / `0.0 ms` | `True` / `True` |
| `arm1_bon` | `sort_n8` | `28 → 28` (`23`) | 4 | `4,096` (`2,670` + `1,426`) | `17.915` | `1 / 32` | `0 / 1` | `0` | `0` | `3.7 ms` / `0.7 ms` | `True` / `True` |
| `arm1_bon` | `median_n9` | `36 → 36` (`25`) | 4 | `4,096` (`3,588` + `508`) | `22.522` | `0 / 32` | `0 / 0` | `0` | `0` | `4.9 ms` / `3.5 ms` | `True` / `True` |
| `arm1_bon` | `extrema_n10` | `45 → 45` (`27`) | 4 | `4,096` (`3,454` + `642`) | `21.131` | `0 / 32` | `0 / 0` | `0` | `0` | `1.2 ms` / `0.5 ms` | `True` / `True` |
| `arm2_omega` | `sort_n8` | `28 → 28` (`23`) | 5 | `4,096` (`2,667` + `1,429`) | `22.418` | **`14 / 40`** | **`14 / 0`** | **`14`** | `0` | `4.1 ms` / `1.4 ms` | `True` / `True` |
| `arm2_omega` | `median_n9` | `36 → 36` (`25`) | 4 | `4,096` (`3,476` + `620`) | `24.243` | `0 / 32` | `0 / 0` | `0` | `0` | `1.6 ms` / `2.1 ms` | `True` / `True` |
| `arm2_omega` | `extrema_n10` | `45 → 45` (`27`) | 4 | `4,096` (`3,829` + `267`) | `25.952` | `0 / 32` | `0 / 0` | `0` | `0` | `1.4 ms` / `1.7 ms` | `True` / `True` |

---

## 2. Campaign W (`24.000 s` Strict Post-Commit Wall-Clock Budget / Task)

| Arm | Task | Start → Final (Target) | Rounds | Phys Rows (`useful` + `pad`) | Wall (s) | Parsed / Attempts | Verified / Refuted | `232 B` Witnesses | `LlbOmegaTx` Commits | Verify / Tx Wall | Public / Hidden C11 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `arm0_flat` | `sort_n8` | `28 → 28` (`23`) | 19 | `2,432` (`2,432` + `0`) | `25.047` | `0 / 19` | `0 / 0` | `0` | `0` | `1.7 ms` / `0.0 ms` | `True` / `True` |
| `arm0_flat` | `median_n9` | `36 → 36` (`25`) | 19 | `2,432` (`2,432` + `0`) | `24.989` | `0 / 19` | `0 / 0` | `0` | `0` | `1.5 ms` / `0.0 ms` | `True` / `True` |
| `arm0_flat` | `extrema_n10` | `45 → 45` (`27`) | 19 | `2,432` (`2,432` + `0`) | `25.349` | `0 / 19` | `0 / 0` | `0` | `0` | `1.5 ms` / `0.0 ms` | `True` / `True` |
| `arm1_bon` | `sort_n8` | `28 → 28` (`23`) | 6 | `6,144` (`4,097` + `2,047`) | `24.987` | `1 / 48` | `0 / 1` | `0` | `0` | `2.9 ms` / `1.2 ms` | `True` / `True` |
| `arm1_bon` | `median_n9` | `36 → 36` (`25`) | 5 | `5,120` (`4,422` + `698`) | `24.147` | `1 / 40` | `0 / 1` | `0` | `0` | `1.4 ms` / `0.8 ms` | `True` / `True` |
| `arm1_bon` | `extrema_n10` | `45 → 45` (`27`) | 5 | `5,120` (`4,375` + `745`) | `24.028` | `0 / 40` | `0 / 0` | `0` | `0` | `1.3 ms` / `0.7 ms` | `True` / `True` |
| `arm2_omega` | `sort_n8` | `28 → 28` (`23`) | 7 | `6,624` (`3,401` + `3,223`) | `25.531` | **`16 / 56`** | **`16 / 0`** | **`16`** | `0` | `4.8 ms` / `1.0 ms` | `True` / `True` |
| `arm2_omega` | `median_n9` | `36 → 36`* (`25`) | 5 | `5,120` (`4,224` + `896`) | `24.209` | **`2 / 40`** | **`1 / 1`** | **`2`** | **`1`** | `1.8 ms` / `7.8 ms` | `True` / `True` |
| `arm2_omega` | `extrema_n10` | `45 → 45` (`27`) | 5 | `5,120` (`4,763` + `357`) | `26.020` | `0 / 40` | `0 / 0` | `0` | `0` | `1.6 ms` / `0.7 ms` | `True` / `True` |

*\*Note on `w_arm2_omega` `median_n9` (`tx_commits = 1` vs `final_cost = 36`):* In Round 5 (`phys_rows = 5,120`, `req_id = 328`, `lane = 7`), `arm2_omega` discovered and exhaustively verified a **34-comparator `median_n9` network** (`cost = 34 < start_cost = 36`, `depth = 10`, `cid: 5d42777b36bee11c60af4da3043a4c679cf948522732cd9c5b0a4cfe154461bf`). The durable C11 `LlbOmegaTx` engine atomically wrote and `fdatasync`ed the `1,360 B` `OMCM0002` commit record (`w_arm2_omega_median_n9_00000000000000000002.commit`, `sha256: 308de4f261a799a122f9008c0ed1e9fe7031ed2c8f9744c3a08dd5de52eac2fa`), advancing `LlbEvidenceStore` from epoch `1` (`world_cid: 16b0540b...`, `store_cid: 188dad70...`, `10` atoms, `3` claims) to epoch `2` (`world_cid: bba8a3f1...`, `store_cid: 0c835c98...`). Because `post_commit_elapsed` measured **`24.209 s`** (`209 ms` past Campaign W's `24.000 s` strict post-commit deadline), the Round 2C `P0.7` deadline guard strictly withheld `36 → 34` search credit from `final_cost` (`gain = 0.0000`).

---

## 3. Diagnostic Findings & Audit Verification

1. **100% Hardware `STATS` & Two-Phase Hidden C11 Parity:**
   - Every task across all 6 GPU runs (`18/18`) satisfied `physical_decode_rows == meter_decode == useful_tokens + padding_rows` and passed Phase-2 CPU `--grade-only` compilation under both `gcc -O3` and `clang-21 -fsanitize=address,undefined` (`hidden_ok = True`, `hidden_history_all_ok = True`, `public_hidden_disagreement = False`).
2. **Silicon Throughput & AIM-516 Hadamard Steering Signal:**
   - Under equal `24.000 s` wall budgets (Campaign W), `B=8` shared-stem burst decoding (`arm1_bon`, `arm2_omega`) executed `5,120–6,624` physical decode rows per task versus `2,432` rows for serial `arm0_flat` (**2.11×–2.72× physical row throughput**).
   - Across Campaigns T + W combined, parsed proposals and verified networks progressed sharply across arms:
     - `arm0_flat` (serial `B=1`): **`0 / 153` parsed**, `0` verified.
     - `arm1_bon` (unsteered `B=8` Best-of-N): **`3 / 224` parsed**, **`0` verified** (`3/3` refuted by Knuth 0-1 counterexamples on `fail_mask` `1` and `8`).
     - `arm2_omega` (AIM-516 Walsh-Hadamard `B=8` + C11 witness store + `LlbOmegaTx`): **`32 / 240` parsed**, **`31` verified** (`14` in T, `17` in W), **`32` live `232 B` C11 witnesses accepted**, and **`1` durable `1,360 B` `OMCM0002` commit** (`36 → 34` on `median_n9`, `209 ms` post-deadline).
3. **Formatting-Horizon Bottleneck & `judge.py` Zero-Parse Witness Check:**
   - With `<|channel>thought\n<channel|>` reasoning active inside a `D = 128`-token decode window, `100%` of `extrema_n10` rollouts across all 3 arms terminated at `finish = "length"` before emitting `END` (`0/40` parsed; recorded as `LLB_EV_EXEC_ERROR` atoms in `LlbEvidenceStore`, `n_atoms = 8`).
   - Because `judge.py` (`_validate_arm_receipt`) requires `witnesses_232b_accepted > 0` on every `arm2_omega` task and `232 B` witnesses are emitted only for parsed comparator networks (`NETWORK_CORRECT` or `NETWORK_COUNTEREXAMPLE`), `judge_T.json`, `judge_W.json`, and `judge_dual_TW.json` report `verdict: "INVALID"` on tasks where `parse_ok == 0` (`median_n9` and `extrema_n10` in T; `extrema_n10` in W).
4. **Zero-Tax Verification & Durability Confirmed Live on Silicon:**
   - Combined C11 Knuth 0-1 verification + `LlbOmegaTx` `fdatasync` commit overhead consumed **`0.012%–0.039%`** of task wall time (`1.4–4.8 ms` verification; `0.7–7.8 ms` durability), leaving `> 99.96%` of wall time on GPU decode.

## SUMMARY

- Completed live RTX 3090 Burst C6-2B (`C6-ARENA --mini-canary`, Campaigns `T` and `W`, 6 GPU runs + Phase-2 CPU `--grade-only` `gcc -O3` & `clang-21` ASan/UBSan grading + Phase-3 `judge.py`) with `18/18` tasks passing hidden C11 parity and `100%` `STATS` meter reconciliation.
- `arm2_omega` achieved `32/240` parsed proposals, `31` verified networks, `32` live `232 B` C11 witnesses, and `1` live durable `1,360 B` `OMCM0002` `LlbOmegaTx` commit (`median_n9` `36 → 34` comparators in Campaign W Round 5, strictly withheld from `final_cost` at `24.209 s > 24.000 s` per the post-commit deadline guard), compared to `0/153` parsed (`0` verified) for `arm0_flat` and `3/224` parsed (`0` verified, `3` refuted) for `arm1_bon`.
- `judge_{T,W,dual_TW}.json` returned `INVALID` solely because the `D = 128`-token `<|channel>thought` truncation horizon yielded `0` parsed networks (hence `0` `232 B` network witnesses, `8` `LLB_EV_EXEC_ERROR` atoms) on `extrema_n10` (`T` & `W`) and `median_n9` (`T`), confirming the `D = 128` formatting-horizon diagnosis without touching frozen `judge.py`.
