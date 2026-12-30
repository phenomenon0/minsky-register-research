# Pre-Registration Amendment v3 — Layer 2a Paged Virtual Memory, Persistent Register ABI & Steelmanned Flat-SFT Baseline

- **Date:** 2026-12-16 (frozen BEFORE launching Layer 2a v3 cloud GPU run)
- **Prior Frozen Prereg:** `PREREG.md` (`SHA-256: 4228139487a4c12c4d9a52a15368fa93b08297eb7dca58d8038ed6a00e89246e`)
- **Primary Model:** `Qwen/Qwen3.5-9B` (BF16, 24 GDN + 8 Full Attn), `HYBRID_Q8` (`17.06 MiB`, `2.90×`)
- **Dataset:** `layer2a_bundle_v3.json` (`681` verified SFT tasks → `3,053` Minsky segments + `681` matched Flat-SFT segments; `1,521` unique RLVR prompts; `11` strictly held-out eval suites).

## Why Amended (Root-Caused Directly From v2 Silicon Receipts)
1. **Unpaged 6K–8K file dumps** broke `98K–191.5K` virtual-context scaling (`0%`, `wasted_load=24..57`) → fixed via symmetric **512-token virtual-memory paging** (`<read_file name="X" page="P"/>`, identical for BOTH `Flat-SFT` and `Minsky-v3`), **anti-cheat random-depth buried needles (`0.03..0.99`)**, and a **VM duplicate-load guard**.
2. **Unfolded verbose `Q1` register logs** overflowed `4K` cap (`0%` at `4K`, `75%` at `8K+`) → fixed via **CPU accumulator ABI** (`R[3..31]` persist on `<minsky_pop>`, optional `rollback_regs="1"`), **`mul`/`mod` ALU + compact batched `<minsky_reg>`**, and **periodic 15-step chunk-folding** inside `4K`.
3. **Pure math regression (`MATH-500` `-16.7 pp`, `AIME 2025` `-8.3 pp`)** caused by `commit=3/57` imbalance and `<read_file>` hallucination without a manifest → fixed via **manifest-gated `<read_file>`**, balanced `Q3` SFT (`53` `commit`, `46` `pop`, `30` `0`-op direct), and `allow_zero_ops_bonus=True` in `Q3` GRPO reward.
4. **Fair baseline steelmanning & BFCL MT schema fix:** Train matched 1-epoch **`Flat-SFT`** (`r=32`, identical tasks & `<read_file page="P"/>`/`<tool_call>`, zero Minsky ops) and populate 100% of Official BFCL v3 `multi_turn_long_context` tool class schemas.

## Frozen v3 Pass Criteria (Evaluated Under Strict `4,096` Working-KV Cap Unless Sweeping Caps)
- **V3.1 (Q1 `4×` OOD Window Fix):** `q1_reg_ood_4x` (`N=85..150`) achieves `>= 85%` exactness **inside strict `4K` cap** (up from `0%` in v2 at `4K`), beating both `Stock Flat` and `Flat-SFT` by `>= +20 pp`.
- **V3.2 (Paged Buried-Needle Scaling up to `190K` Virtual):**
  - On `q2_real_repo_multipage_load` and `q2_50k/100k/190k_buried`, `Flat-SFT` succeeds at large caps (`>= 32K`) and collapses under tight `4K–8K` caps (`O(N)` KV), while `Minsky-v3` holds `>= 80%` at `50K–100K` virtual tokens and `>= 65%` at `190K` virtual tokens **inside `4K–8K` active KV**, with `wasted_load <= 1/task` and `syntax_err = 0`.
- **V3.3 (Q3 Math Parity — Zero Regression):** `Minsky-v3` matches or beats Stock Flat on `q3_math500_L45_eval` (`within <= 2 pp` or higher) and `q3_aime2025_eval_only`, with `0` hallucinated `<read_file>` errors and active `<minsky_commit/>` usage.
- **V3.4 (Official BFCL v3 + Q0 Restraint):** `q0_short_neg_control >= 95%` with `0` ops; `bfcl_parallel_multiple >= 95%`; `bfcl_irrelevance >= 90%`; non-zero verified `bfcl_mt_long_ctx_eval` accuracy for both `Flat-SFT` and `Minsky-v3`.
