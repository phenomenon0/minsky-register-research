# Pre-Registration Amendment 2 — Second-Order Socratic Audit Hardening (Pre-GPU)

- **Date:** 2026-12-16 (frozen BEFORE any Layer 2b GPU training!)
- **Amends:** `PREREG_LAYER2B.md` + `PREREG_LAYER2B_AMENDMENT_1.md`
- **Five Empirical Bugs Caught & Fixed Prior to GPU Launch:**
  1. **`LiveCodeBench` Functional (LeetCode `class Solution:`) Verifier:** `lcb_test.jsonl` first 120 rows were `111/120` `functional`, not `stdin`. Upgraded `build_e_code` to balanced `60 stdin + 60 functional` with verbatim `starter_code` + `metadata`, and upgraded `verify_python_io_sandbox` to verify BOTH `stdin` and `functional` problems in an isolated subprocess.
  2. **True Cold Read-Only NVMe DMA Streaming:** Replaced slow Python `peft.load_adapter()` rebuilds + warm OS page-cache illusion with ONE pre-allocated GPU `"nvme_slot"` (`r=64`), explicit `os.posix_fadvise(POSIX_FADV_DONTNEED)` before every load, direct `safetensors` → GPU `tensor.copy_(non_blocking=True)`, and logged `cold_nvme_gbps` + `page_cache_evictions` + `0 B` SSD writes.
  3. **True Private Scoped Frame Isolation:** On `<minsky_call expert="E_k"/>`, `E_k` executes inside its own isolated private KV frame initialized with `SPECIALIST_SYSTEM_PROMPTS[E_k]` + user prompt + `<think>\n` (0% prefix mismatch against direct training/eval, 100% private KV eviction on return).
  4. **Anti-Regression Frontier SFT/RLVR Ablation (`Gate 2b-1`):** `Qwen/Qwen3.5-9B` is already a strong native reasoning model. Gate 2b-1 directly compares **Pure Online RLVR (`--skip-sft`, `r=64`, 48 real DAPO updates, `G=6`, `max_new=2560`)** vs **Gentle SFT (`lr=4e-5`, `1` ep, `max_seq_len=6144`) + RLVR** vs **Stock `Qwen3.5-9B`** on stratified `MATH-500` (`n=50`, 10/level) + ALL `30` `AIME 2024` + ALL `30` `AIME 2025` before committing CU to `E_code`, `E_tools`, and `E_stem`.
  5. **PhD-Only `E_stem` SFT:** Removed 200 easy `SciQ` SFT examples so `E_stem` SFT is 100% PhD-level `OpenThoughts` `camelai_{physics,chemistry,biology}` (`800` traces).
