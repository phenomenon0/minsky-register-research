# Pre-Registration — Local RTX 3090 Head-to-Head A/B: Parallel Residual SwiGLU Side-Brain vs. Linear LoRA

- **Frozen Date:** 2026-12-17 (prior to ANY GPU run on this experiment)
- **Hardware:** Local NVIDIA RTX 3090 (`24 GB`, `$0.00`), strictly under dual house GPU locks (`/tmp/bend-bench.lock`, `/tmp/llb-gpu-bench.lock`).
- **Base Model:** `Qwen/Qwen3.5-4B` (BF16, 32L 3:1 hybrid: 24 Gated DeltaNet + 8 Full Attn, $d = 2560$) — exact architectural sibling of `Qwen3.5-9B`.
- **Strict Parameter-Matched Arms (Within `< 5%` Trainable Params & Byte Size):**
  1. **Arm 0 — Stock `Qwen3.5-4B`** (frozen control)
  2. **Arm 1 — Linear LoRA (`r = 64`)** on all attention/GDN/FFN projections (`_discover_lora_targets`)
  3. **Arm 2 — Architecture-Agnostic `ParallelSwiGLUSideBrain`** (`x <- x + B(silu(G(rms(x))) * A(rms(x)))`, exact step-0 zero-init `B`, `width_r` dynamically matched to Arm 1's exact parameter count!)
- **Three Falsifiable Benchmarks (Testing BOTH Steering & New-Knowledge Absorption + Rollback Safety):**
  1. **Benchmark A — Domain Skill Steering (`E_math`, `600` strictly decontaminated OpenR1-Math concise traces, `1` ep):**
     - Continuous signal: Held-out validation cross-entropy loss (`n = 60` unseen OpenR1-Math traces)
     - Discrete signal: Held-out **`MATH-500` stratified (`n = 40`, 8 per Level 1–5)** exact accuracy (`enable_thinking=False`, `max_new=1536`)
     - Forgetting control: Official **`MMLU-Pro STEM` (`n = 30`)** before vs after (`enable_thinking=False`, `max_new=1024`)
  2. **Benchmark B — Zero-Prior New-Knowledge Absorption (`128` Synthetic Unseen `MinskySDK` API/Entity Facts — Guaranteed `0%` Pretraining Overlap!):**
     - Train matched-param `LoRA` vs `ParallelSwiGLUSideBrain` for `6` epochs on `256` synthetic API usage Q&A pairs (`128` distinct unseen endpoints with unique ports, batch limits, error codes, and multipliers).
     - Evaluate with **ZERO docs in prompt** on:
       - Direct exact recall (`n = 40` held-out phrased queries)
       - Novel multi-fact composition (`n = 20` unseen combinations requiring 2 learned APIs together!)
       - General forgetting (`MMLU-Pro STEM`, `n = 30`)
  3. **Benchmark C — Systems & Rollback Integrity:**
     - Exact **`HYBRID_Q8` GDN rollback greedy parity (`64/64` tokens)** across `PUSH → pollute → POP(HYBRID_Q8) → continue` on Stock vs LoRA vs SwiGLU!
     - Decode throughput (`tok/s` at `B = 1`), peak training VRAM (`GB`), BF16 `.safetensors` pack size (`MB`), and **cold `posix_fadvise(DONTNEED)` NVMe load latency (`ms`)**!
- **Decision Rule (Honest Pre-Committed Verdict):**
  - **Adopt Parallel SwiGLU universally** if it matches/beats LoRA (within `<= 2.5 pp` on Benchmark A AND `>= +5 pp` on Benchmark B new-knowledge absorption OR strictly better forgetting / `HYBRID_Q8` rollback parity / faster inference).
  - **Adopt Hybrid Rule (LoRA for tiny steering, SwiGLU for knowledge vaults)** if LoRA clearly wins Benchmark A (`> 5 pp`) while SwiGLU wins Benchmark B or forgetting/systems.
  - **Keep LoRA** if LoRA wins both Benchmark A and Benchmark B with equal rollback parity and forgetting.
