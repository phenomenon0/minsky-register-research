# Pre-Registration — Layer 2b Read-Only NVMe Frame-Scoped Specialist Experts (`N = 4` Flagship Exam Proof)

- **Frozen Date:** 2026-12-16 (prior to any Layer 2b GPU training)
- **Core Trunk:** `Qwen/Qwen3.5-9B` (BF16) + frozen Layer 2a v3 Minsky Controller (`default`)
- **Modular Specialists (`r=64`, `173M` params / `~346 MB` BF16 each on read-only NVMe SSD — `0` bytes SSD write wear!):**
  1. **`E_math`** — Olympiad & competition math (`DeepScaleR-40k`, `OpenR1-Math`, `DAPO-Math-17k` → eval-only `MATH-500` + `AIME 2024/2025`, `SymPy`/`math_verify` RLVR)
  2. **`E_code`** — Competitive coding & real-repo patches (`OpenCodeReasoning` / `DeepCoder` / `KodCode` → eval-only `LiveCodeBench`, real `pytest`/unit-test RLVR)
  3. **`E_tools`** — Multi-turn agentic APIs (`APIGen-MT-5k`, `xLAM-60k`, `ToolACE` → eval-only Official `BFCL v3`, AST/state RLVR)
  4. **`E_stem`** — PhD STEM reasoning (`OpenThoughts-114k` STEM / `SCP-116K` → eval-only `GPQA Diamond`, exact MC/numeric RLVR)
- **Strict Decontamination Invariant:** 13-gram + normalized prefix decontamination against EVERY held-out eval benchmark (`0%` overlap asserted before saving datasets).
- **Real Silicon Head-to-Head Gate (Goal G3):**
  1. **Systems Invariant:** Read-only NVMe cold-load `< 100 ms` per specialist frame (`< 3%` end-to-end wall-clock overhead, `0 B` SSD writes), zero KV leakage across `<minsky_call expert="E_k"/> ... <minsky_pop>`.
  2. **Capability Target:** `Qwen3.5-9B` Core + `N=4` NVMe Specialists beats stock `Qwen3.5-9B` by `>= +15 pp` across the 4 flagship exam families AND achieves competitive/winning parity against compute-matched `Qwen3.5-27B` / `Qwen3.5-35B-A3B` on `MATH-500`, `AIME 2024/2025`, `LiveCodeBench`, `BFCL v3`, and `GPQA Diamond` while staying inside a single 24 GB GPU memory envelope!
