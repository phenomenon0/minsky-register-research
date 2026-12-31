# W1-A Receipt — Zero-Alloc Ring-Slack Suffix-Batch (`G4SuffixBatch` + `G4AgencyBank` + `LlbMonitor`)

- **Branch:** `exp/omega-w1-suffix-batch`
- **Model:** `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`17090276672` B)
- **Binary SHA-256:** `bf82877aa92b17254696271ea53a05ea3c9eb914303e7d706a872040b569eabf`
- **Geometry:** `ctx_cap=12288`, `fold_global_kv=1`, SWA `C=2048`, `W=1024`, free ring slack `C-W=1024` slots
- **VRAM Accounting:** Added KV = **`0 B`**, Non-KV Suffix Scratch = **`8.185 MiB`** (`8582488 B`, incl. `61440 B` `G4AgencyBank` for 8 agencies), Base Flat KV = `520.00 MiB`

## Correctness, Isolation & Promotion Verification (Exact Mode)

| Check | Measured Result | Verdict |
|---|---|---|
| Exact differential (`p in {512,1500,2047,2048,4096,8192}`, `B in {1,4,8}`, `D in {32,64}`) | `12/12` cases, `0` greedy diffs / `420` steps, `max_abs_logit=0.000e+00`, `margin_err=0.000e+00` | **PASS** |
| Lane-order permutation (`p=2047`, lane 0 vs reversed lane 7) | `max_abs_logit=0.000e+00` | **PASS** |
| Sibling poison (adversarial tokens in `j != i`) | `max_abs_logit=0.000e+00` | **PASS** |
| Sibling poison (FP16 `NaN` KV + FP32 `NaN` hidden in `j != i`) | `max_abs_logit=0.000e+00` | **PASS** |
| Parent abort/restore (`p=2047`, after 8×64=512 writes) | `0 B` copied, `16/16` cont match, `max_abs_logit=0.000e+00`, `18.8 us` | **PASS** |
| Winner-lane promotion (`p=2047->2079` ring wrap, lanes `0, 3, 7`) | `3/3` cases, `48/48` cont match, `max_abs_logit=0.000e+00` (lane0 `18.7 us`, lane7 `57.5 us`) | **PASS** |
| Compile-on-pop repulsive bias (`G4AgencyBank`) | `graph_resets=0`, `step0_U_B=9.53`, `step0_logit_shift=2.140`, `tiny_eta_flips=0/32`, `strong_eta_flips=18/32` | **PASS** |
| Fast-mode vs shipped floor & exact (`p=2047, B=8, 32 pos`) | `cand_vs_floor=30/32` (`max_abs=8.266e+00`), `floor_vs_exact=30/32` (`KL=3.0497e-02`), `cand_vs_exact=30/32` (`KL=3.0042e-02`, `ratio=0.985x`) | **INFO** |

## Live RTX 3090 Paired Throughput & Diversity-vs-Roofline (`7` Alternating Rounds)

| Arm | ctx | B | alpha | Agg tok/s | ms/step | Speedup vs Ctrl A [CI90] | `U_B` | Byte-Wtd `U_B` | Div@8 | Div@32 | Div@64 | Uniq/B | Mon OH (ms/stp) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ctrl_a_serial_b1_ctx4096` | 4096 | 1 | 0.00 | 138.5 | 7.22 | **1.000x** [1.000, 1.000] | 8.00 | 8.00 | 0.000 | 0.000 | 0.000 | 0/1 | +0.000 |
| `ctrl_b_suffix_b1_ctx4096` | 4096 | 1 | 0.00 | 136.8 | 7.31 | **0.988x** [0.988, 0.989] | 8.00 | 8.00 | 0.000 | 0.000 | 0.000 | 1/1 | +0.069 |
| `treat_c_suffix_b4_div_ctx4096` | 4096 | 4 | 0.00 | 345.0 | 11.59 | **2.490x** [2.489, 2.495] | 22.21 | 22.26 | 0.979 | 0.958 | 0.961 | 4/4 | +0.086 |
| `treat_d_suffix_b8_ident_ctx4096` | 4096 | 8 | 0.00 | 538.8 | 14.85 | **3.890x** [3.888, 3.900] | 8.00 | 8.00 | 0.000 | 0.000 | 0.000 | 1/8 | +0.154 |
| `treat_d_suffix_b8_div_ctx4096` | 4096 | 8 | 0.00 | 490.2 | 16.32 | **3.539x** [3.536, 3.545] | 27.43 | 27.54 | 0.978 | 0.946 | 0.931 | 8/8 | +0.180 |
| `treat_d_agency_a000_ctx4096` | 4096 | 8 | 0.00 | 539.1 | 14.84 | **3.893x** [3.891, 3.901] | 8.00 | 8.00 | 0.000 | 0.000 | 0.000 | 1/8 | +0.176 |
| `treat_d_agency_a015_ctx4096` | 4096 | 8 | 0.15 | 503.2 | 15.90 | **3.632x** [3.623, 3.634] | 22.96 | 23.00 | 0.000 | 0.540 | 0.701 | 8/8 | +0.225 |
| `treat_d_agency_a035_ctx4096` | 4096 | 8 | 0.35 | 491.2 | 16.29 | **3.540x** [3.532, 3.542] | 27.56 | 27.60 | 0.000 | 0.603 | 0.765 | 8/8 | +0.259 |
| `treat_d_agency_a070_ctx4096` | 4096 | 8 | 0.70 | 504.0 | 15.87 | **3.630x** [3.623, 3.634] | 22.91 | 22.88 | 0.000 | 0.471 | 0.597 | 4/8 | +0.257 |
| `ctrl_a_serial_b1_ctx512` | 512 | 1 | 0.00 | 152.9 | 6.54 | **1.000x** [1.000, 1.000] | 8.00 | 8.00 | 0.000 | 0.000 | 0.000 | 0/1 | +0.000 |
| `treat_d_suffix_b8_div_ctx512` | 512 | 8 | 0.00 | 521.0 | 15.36 | **3.408x** [3.407, 3.413] | 37.80 | 37.86 | 0.964 | 0.973 | 0.969 | 8/8 | +0.045 |
| `ctrl_a_serial_b1_ctx8192` | 8192 | 1 | 0.00 | 128.7 | 7.77 | **1.000x** [1.000, 1.000] | 8.00 | 8.00 | 0.000 | 0.000 | 0.000 | 0/1 | +0.000 |
| `treat_d_suffix_b8_div_ctx8192` | 8192 | 8 | 0.00 | 423.6 | 18.89 | **3.288x** [3.286, 3.290] | 33.52 | 33.61 | 0.982 | 0.983 | 0.972 | 8/8 | +0.050 |

## SUMMARY

- **Overall Preregistered Gate Verdict:** **PASS**
- **Receipt JSON:** `/home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-suffix-batch/w1_suffix_batch_receipt.json`
