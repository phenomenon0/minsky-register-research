# Pre-Registration — Layer 2c "Crown Stack": Minsky Scoped-Thinking + Verified Backtrack + Zero-Prefill FORK/JOIN + Thinking-Mode RLVR

- **Frozen Date:** 2026-12-17 (prior to any Layer 2c GPU run)
- **Core Thesis:** A `9B` dense hybrid core (`Qwen/Qwen3.5-9B`) + read-only BF16 NVMe Frame Specialists (`346 MB` each, `0 B` SSD writes) + Minsky's **exact `HYBRID_Q8` rollback (`17.06 MiB`, `512/512` parity)** unlocks three capabilities flat monolithic LLMs lack:
  1. **Concise `enable_thinking=True` Specialist RLVR:** Compresses `Qwen3.5-9B`'s runaway `8K–14K` thinking into razor-sharp `1,500–3,800`-token derivations via verified `<think>...</think>` SFT (`lr=3e-5`, `1` ep) + strict correctness-gated RLVR (`r = (1.0 + 0.15 * conciseness) if ok else 0.0`).
  2. **Minsky Verified-Backtrack Rollback (`<minsky_push>` → Execute Public Tests → `<minsky_pop>` Rollback on Failure):** Physically erases broken code/dead-end `<think>` KV/GDN state via `HYBRID_Q8` rollback and injects only a compact 1-line failure diagnostic into a clean retry frame — directly benchmarked against **Flat Multi-Turn Retry** (un-erased KV) and **Single-Pass** on `LiveCodeBench` (`n=40`, 50/50 stdin+functional).
  3. **Zero-Prefill `HYBRID_Q8` `FORK` / `JOIN` Tree Search (`K=4..8`):** Prefills once, forks `K` branches from one `17.06 MiB` snapshot, prunes clipped dead branches cleanly, and joins via `SymPy`-canonicalized voting + optional verification frame on `AIME 2024` (all `30`), `AIME 2025` (all `30`), `MATH-500` (`n=50` stratified), and Official `MMLU-Pro STEM` (`n=40..60`).
- **Crown Targets (vs. Published `Qwen3.5-27B`, `Qwen3.6-35B-A3B`, `Qwen4-35B-A3B`):**
  - `MMLU-Pro STEM` (`n=40..60`): **`>= 90.0%`** (exceeds `Qwen3.5-27B` `86.1%`, `Qwen3.6-35B-A3B` `85.2%`, `Qwen4-35B-A3B` `86.9%` GPQA tier)
  - `LiveCodeBench Lite` (`n=40`, 50/50): **`>= 82.5%`** (exceeds `Qwen3.6-35B-A3B` `80.4%` & `Qwen3.5-27B` `80.7%`)
  - `MATH-500` (`n=50`): **`>= 90.0%`**
  - `AIME 2024` (all `30`) & `AIME 2025` (all `30`): **`>= 75%–85%+`** (closing directly onto the `Qwen3.6`/`Qwen4` `88–92%` frontier tier on a single `9B` core!)
- **Strict Contamination & Honesty Invariants:** 100% 13-gram decontaminated training sets; `pass@1` (single-pass) AND Minsky `backtrack@K` / `fork_join@K` reported side-by-side with exact KV & wall-time telemetry (never conflating `pass@1` with `FORK/JOIN`).
