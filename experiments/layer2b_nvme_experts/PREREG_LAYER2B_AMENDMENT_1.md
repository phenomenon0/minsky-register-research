# Pre-Registration Amendment 1 — Layer 2b Verified Ungated Datasets & Subroutine ABI

- **Date:** 2026-12-16 (frozen BEFORE any Layer 2b GPU training!)
- **Amends:** `PREREG_LAYER2B.md` (`SHA-256: a2e73d39255a7b9b5e25ed5a71ad018677abca885282a7f962ddc9729cf140bd`)
- **Reason for Pre-Run Amendment:** Verified live HuggingFace gating (`Idavidrein/gpqa` and `Salesforce/xlam-function-calling-60k` are `gated=auto`, `PrimeIntellect/SCP-116K` is 401) and Socratic pre-flight format audit (`Qwen3.5` `enable_thinking=True` chat template + ToolACE bracket-to-`<tool_call>` normalization + 2-turn `<minsky_call>`/`<minsky_ret>` return ABI).

## Frozen Verified Specialist Datasets (Seed `20261216`, 100% 13-Gram Decontaminated)
1. **`E_math`**: `1,200` verified DeepSeek-R1 `<think>...</think>` traces (`open-r1/OpenR1-Math-220k`, `correctness_math_verify=True`, `0` AoPS wiki fallback) + `600` verifiable `DAPO-Math-17k` RLVR (`SymPy` exact verifier) → Eval-only: `MATH-500` (`500`), `AIME 2024` (`30`), `AIME 2025` (`30`) (`35` overlaps scrubbed).
2. **`E_code`**: `800` verified `nvidia/OpenCodeReasoning` traces + `109` executable `DeepCoder` I/O unit-test RLVR (subprocess sandbox) → Eval-only: `LiveCodeBench Lite` (`120`) (`307` overlaps scrubbed).
3. **`E_tools`**: `1,000` `Team-ACE/ToolACE` traces (`850` AST-normalized `<tool_call>{...}</tool_call>` JSON + `150` clean abstentions) + `400` exact `bfcl_ast`/`bfcl_irrelevance` RLVR → Eval-only: Official `BFCL v3` (`40 parallel_multiple` + `40 irrelevance` + `24 multi_turn_long_context`) (`10` overlaps scrubbed).
4. **`E_stem`**: `800` traces (`600` `open-thoughts/OpenThoughts-114k` metadata shard 11 `camelai_{physics,chemistry,biology}` DeepSeek-R1 + `200` `allenai/sciq` MCQ) + `400` disjoint `SciQ` MCQ RLVR → Eval-only: Official `TIGER-Lab/MMLU-Pro` STEM (`120` 10-choice: `40 Physics + 40 Chemistry + 40 Biology`) (`0` overlaps).
5. **`core_router_lora`**: `400` 5-way 2-turn routing calibration examples (`80×4` specialists with Turn-1 `<minsky_call>` + masked env `<minsky_ret>` + Turn-2 relay/stop, plus `80` short 0-op negative controls).

## Frozen Phased Gate Protocol
- **Gate 2b-1 (`E_math` Fast Proof):** Train `E_math` (`r=64`, 2 ep SFT + 48-step `sft_ref`-anchored GRPO) + `core_router_lora`, run 3-arm eval (`Stock Qwen3.5-9B` vs `E_math Direct` vs `Minsky Core + Cold Read-Only NVMe <minsky_call expert="E_math"/>`) on `MATH-500`, `AIME 2024`, `AIME 2025`.
  - **Pass to Full `N=4`:** `E_math` improves over `Stock Qwen3.5-9B`, cold NVMe load overhead `< 3%` with `0 B` SSD writes, and specialist `<think>` KV is cleanly evicted on auto-POP (`final_kv < peak_kv`).
- **Gate 2b-2 (`Full N=4`):** Train `E_code`, `E_tools`, `E_stem` independently on `Qwen/Qwen3.5-9B` (`r=64` SFT + verifiable RLVR each) and run full 3-arm benchmark across all 4 flagship exam families + 0-op negative controls.
