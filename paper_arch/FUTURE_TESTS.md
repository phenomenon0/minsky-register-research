# Omen--Minsky Architecture: Pre-Registerable Phase 2 Future Tests & Falsification Roadmap

> **Purpose:** Specify two strictly falsifiable, zero-spin Phase 2 experiments that directly test the open scientific questions left unresolved by our zero-training Phase 1 runtime study ([omen_minsky_architecture.tex](file:///home/omen/minsky-register-research/paper_arch/omen_minsky_architecture.tex), [ARCHITECTURE_REPORT.md](file:///home/omen/minsky-register-research/paper_arch/ARCHITECTURE_REPORT.md)).
> **Governance:** Both tests follow **Verdict Gates v2** (`~/agent-lib/entries/verdict-gates-v2.md`) and SHA-256 frozen pre-registration prior to any GPU execution. Every claim requires raw per-trial receipts, paired statistics (exact McNemar + ratio-of-means 90% bootstrap CIs), and explicit kill gates.

---

## Future Test 1 — Causal Learned-Rollback Proof (`Flat-RLVR` vs. `Minsky-RLVR`)

### 1.1 Scientific Question & Hypothesis
Phase 1 established two hard empirical facts:
1. Physical GPU `PUSH`/`POP`/`COMMIT` is a verified microsecond systems primitive (`19.97 us` zero-copy SWA on Gemma-4 26B; `101.77 us` `14.25 MiB` `Q8_0` GDN slab on Qwen3.5-9B; `0` memcheck errors; `16/16` zero-drift replay).
2. On *untrained* greedy models, blind automatic rollback fails (`FAIL_KILL_GATE`, `-10.0 pp` in Run 2) because stock models suffer truncated-draft amnesia loops and out-of-distribution rollback-capsule perturbation.

**Open Causal Question:** When an LLM is post-trained via outcome-only RLVR to emit `<PUSH>`, `<POP(capsule)>`, and `<COMMIT>` natively, does **physical KV/state excision** actually outperform matched flat RLVR on hard verifiable reasoning/agentic tasks—and can we prove the gain comes *causally* from physical state rollback rather than extra training tokens or prompt formatting?

### 1.2 Experimental Design (Strict Confound Control)
- **Matched Backbone & Training Budget:**
  - Identical frozen base checkpoint (primary: `Gemma-4 12B-it` or `Gemma-4 26B-A4B-it` for exact `0.0`-drift segment-replay gradients; secondary cross-geometry replication: `Qwen3.5-9B` with `HYBRID_Q8` `17.062 MiB` replay check).
  - Identical LoRA rank ($r=64$), identical learning-rate schedule, identical total RL rollout token budget and GPU-hours, and identical verifier oracle.
- **Outcome-Only Reward (Zero Rollback Reward Hacking):**
  - Reward $r \in \{0, 1\}$ strictly from independent ground-truth task verification (unit tests / exact symbolic answer). **No** heuristic bonus for invoking `<POP>`, ensuring rollback is learned *only* if it genuinely increases solve rate under physical KV constraints.
- **Segment-Exact KV Replay Gradients:**
  - Every popped trajectory segment is trained using the exact pre-`POP` physical state $\Sigma_{p_0}$ under which it was generated (eliminating off-policy rollout-vs-train logprob skew; gate: $\max |\Delta \log p| < 10^{-3}$ on Geometry II).
- **Evaluation Suite & Matched Horizons:**
  - $n \ge 150$ strictly disjoint, decontaminated, verifiable hard multi-step reasoning and containerized execution tasks (zero overlap with RL training prompts).
  - Evaluate BOTH arms at:
    1. **Matched Tight Physical KV Caps (`4K` and `8K`):** `Flat-RLVR` vs. `Minsky-RLVR` (both strictly capped at `4,096` / `8,192` physical KV tokens).
    2. **Asymmetric Large-KV Horizon Stress Test:** `Minsky-RLVR @ 4K/8K physical KV` vs. **`Flat-RLVR @ 16K/32K physical KV`** (testing whether learned frame folding matches or beats $2\times$--$4\times$ larger flat KV memory!).
- **The Decisive Causal Ablation (`Physical-POP` vs. `No-Op-POP`):**
  - Take the **exact same trained `Minsky-RLVR` checkpoint** and run paired evaluation under two runtime switches:
    - **Arm M-Phys (`Physical-POP = ON`):** `<POP(capsule)>` physically rewinds GPU KV/state to $p_0$ and prefills only `capsule`.
    - **Arm M-NoOp (`Physical-POP = OFF`):** `<POP(capsule)>` emits the exact same capsule tokens onto the flat append-only KV tape *without* erasing the failed span (while still paying identical token budget up to `16K/32K` flat cap).
  - *Why this is decisive:* If `M-Phys` beats `M-NoOp` at matched logical tokens (or matches `M-NoOp` at $3\times$--$5\times$ lower physical KV and faster late-turn wall time), the benefit is proven **causally physical**, not an artifact of summarization phrasing or RL variance.

### 1.3 Pre-Registered Pass & Kill Gates (Verdict Gates v2)
| Gate | Primary Metric | Pass Threshold | Kill / Falsification Condition |
|---|---|---|---|
| **G1 — Matched-KV Accuracy (`4K`/`8K`)** | Paired pass rate (`Minsky-RLVR` vs. `Flat-RLVR`, $n \ge 150$) | $\ge +5.0$\,pp AND exact two-sided McNemar $p < 0.05$ AND 90% CI lower bound $> 0$ | $\Delta \le +1.0$\,pp OR negative net rescues $\Rightarrow$ **FALSIFIED** |
| **G2 — Asymmetric Memory Leverage (`8K` vs `16K`/`32K`)** | `Minsky-RLVR@8K` vs. `Flat-RLVR@32K` | Non-inferior accuracy (90% CI lower bound $\ge -2.0$\,pp) at $\ge 2.5\times$ lower mean peak physical KV and $\le 1.05\times$ wall time | Accuracy drops $> 3.0$\,pp OR wall slows $> 15\%$ due to amnesia loops |
| **G3 — Causal `Physical-POP` vs. `No-Op-POP`** | Same trained weights, physical eviction ON vs OFF | Non-inferior or higher accuracy ($\ge 0.0$\,pp) AND $\ge 2.0\times$ lower peak physical KV AND lower/equal late-turn decode latency | `No-Op-POP` strictly beats `Physical-POP` by $\ge +3.0$\,pp (proving text summarization, not physical erasure, drove the gain) |

---

## Future Test 2 — `OECP-1` / NeuralSplice Level 0/1/2 Interop on Eureka + OMEN Minsky

### 2.1 Architectural Motivation & Complementarity
Token-level speculative-decoding compositors and cross-engine KV interchange protocols—specifically **NeuralSplice / Open Engine Composition Protocol (`OECP-1`)**—operate at the **micro-token timescale** (1–4 token draft/verify `commit_rewind`, standardized vocabulary probes, and static cross-engine KV handoff via `xkv-bridge`). The **Omen--Minsky Register Runtime** operates at the **macro-frame timescale** (subtask/branch-level `PUSH`/`POP`/`COMMIT`, `14.25 MiB` compressed `Q8_0` GDN recurrent slabs, `50%` scalar-folded global `K=V`, `DECJZ` hard-budget control, and immutable-$W_0$ NVMe adapters).

Because micro-level speculative decoding accelerates *tokens per second inside a frame* while macro-level Minsky frames bound *physical KV depth and eliminate dead-end context across frames*, their speedups should compose **multiplicatively** rather than competing—provided the engine enforces strict committed-boundary synchronization (unverified speculative drafts never mutate Minsky registers, external tools, or frame boundaries).

### 2.2 Thin `OECP-1` Level 0 / Level 1 / Level 2 Conformance Shim on Eureka
Implement a zero-core-rewrite conformance adapter over `/tmp/gemma4_minsky_session` and `/tmp/qwen35_minsky_session` covering three graduated conformance levels:

1. **Level 0 — Discovery, Determinism & Telemetry:**
   - `GET /.well-known/oecp`: advertises backbone geometry (`hybrid_ssm_gdn` vs. `swa_global_kv_moe`), exact `fold_global_kv` scalar-folding capability (`c_l` scalars & `uniq==1` proof), `swa_kv_cap=2048` zero-copy boundary, and active `DECJZ` register bank.
   - `OECP_VOCAB_PROBE_V1`: canonical tokenizer round-trip + special-token boundary probe (`<|channel>thought`, `<channel|>`, `<think>`, `</think>`, `<|im_end|>`).
   - `exact_mode` parity lock (`g4_rt_set_exact_mode(1)` / `--exact`) + 32-byte binary `OecpStepMetrics` per-step telemetry tap (active `pos`, `frame_depth`, `accept_len`, `kv_bytes`, `step_us`, `flags`).
2. **Level 1 — Micro-Token `commit_rewind` + Macro `checkpoint_create`/`restore`:**
   - Bind micro-level 1–4 token `commit_rewind` directly to Gemma-4's `3.07 us` CUDA-event `d_pos` cursor rewind (with zero-copy SWA guard `draft_k <= C - W = 1024`) and Qwen3.5's `Q8_0` / `FP32` GDN rollback.
   - Bind macro-level `checkpoint_create(handle)` / `checkpoint_restore(handle)` to Minsky's `5.68 us` resident SWA snapshots (Geometry II) and `14.25 MiB` `Q8_0` GDN slabs (Geometry I).
   - Enforce **strict committed-boundary isolation**: speculative tokens remain invisible to `DECJZ` register decrements and `PUSH`/`POP` stack transitions until target verification commits them.
3. **Level 2 — Cross-Engine `xkv-bridge` Handoff:**
   - Export/import live KV + geometry metadata across two heterogeneous engines (e.g., Eureka CUDA $\leftrightarrow$ vLLM / SGLang / PyTorch reference) via `xkv-bridge`, including an explicit `k_eq_v_scalar_folded` descriptor (`c_l` vector + proportional NeoX rotary mask `[0,64) U [256,320)`) so folded `50%` global KV buffers transfer without doubling wire bandwidth.

### 2.3 Pre-Registered Pass & Kill Gates (Local RTX 3090, `$0` Cloud Spend)
| Gate | Measurement Protocol (5 Interleaved Paired Rounds) | Pass Threshold | Kill / Failure Condition |
|---|---|---|---|
| **O1 — Conformance & Safety** | `OECP-1` L0/L1/L2 test vector suite + `compute-sanitizer --tool memcheck` + Clang-21/GCC-15 `-Werror` | `100%` L0/L1/L2 vector pass, `0` memcheck errors, `0` compiler warnings, `0.0` drift on exact `commit_rewind` + `checkpoint_restore` | Any sanitizer error, non-zero exact rewind drift, or speculative token leaking into `DECJZ` register state |
| **O2 — Multiplicative Speedup** | 10-subtask `10K` scoped workload (`ctx=12288`) & `32K` long-horizon sweep: (A) Flat stock, (B) Spec-only (`OECP-1` L1), (C) Minsky-frame-only, (D) **Combined (`OECP-1` L1 × Minsky frames)** | Combined wall speedup $S_D \ge 0.90 \times (S_B \cdot S_C)$ (multiplicative composition within 10% overhead) AND $S_D > \max(S_B, S_C)$ with 90% bootstrap CI $> 1.0$ | Draft-verify rollback thrashing collapses combined speedup below $\max(S_B, S_C)$ |
| **O3 — `xkv-bridge` Fidelity & Bandwidth** | Cross-engine `ctx=4096` export/import on Gemma-4 26B (`k_eq_v_scalar_folded=true`) and Qwen3.5-9B (`Q8_0` slab) | `16/16` greedy match across engine handoff ($\text{step0\_kl} < 10^{-4}$), exact `50.0%` global-KV wire reduction on Gemma-4 | Greedy divergence or `> 10^{-3}` KL across `xkv-bridge` handoff |

---

## SUMMARY

- **Future Test 1 (`Flat-RLVR` vs. `Minsky-RLVR`)** resolves the core algorithmic question opened by Phase 1's honest Run 2 falsification: whether outcome-only learned `<PUSH>`/`<POP>`/`<COMMIT>` policies achieve statistically significant accuracy and memory wins causally attributable to physical KV excision (`Physical-POP` vs. `No-Op-POP` ablation on $n \ge 150$ disjoint hard tasks).
- **Future Test 2 (`OECP-1` / NeuralSplice Interop)** resolves the core systems-ecosystem question: whether micro-level speculative `commit_rewind` and `xkv-bridge` handoff compose multiplicatively with macro-level Minsky frames (`5.68 us` SWA zero-copy / `14.25 MiB` `Q8_0` GDN slabs) inside Eureka with `0` memcheck errors and `0.0` exact-mode drift.
