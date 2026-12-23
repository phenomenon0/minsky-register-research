# Omen–Minsky Register Architecture: A Deterministic Call Stack and Memory Plane for LLM Inference

*Omenworks · Eureka Engine · Technical Report · December 2026 · $0 model retraining*

| Artifact | Provenance |
|---|---|
| Control plane | `host/llb_minsky_reg.h`, `host/llb_minsky_jump.h`, `host/llb_minsky_sys1.h` (4,403/4,403 C11 assertions) |
| Geometry I | Qwen3.5-9B (24 Gated DeltaNet + 8 Full-Attention) and Qwen4-35B-A3B (`UD-IQ2_M` / `Q4_K_M`) |
| Geometry II | Gemma-4 26B-A4B (25 Sliding-Window W = 1,024 + 5 Global K=V + 128-expert top-8 MoE) |
| Hardware | Local NVIDIA GeForce RTX 3090 (24 GiB) and Colab A100-SXM4-80GB (BF16 parity & GPQA) |
| Receipts | 10 frozen JSON receipts under `receipts/` and `experiments/` · `paper_arch/omen_minsky_claims.json` (13/13 checks) |

## Abstract

We implement and evaluate the Omen–Minsky Register Architecture, a zero-retraining inference runtime that separates language-model execution into three hardware planes: a rewindable GPU scratch stack, a strictly forward CPU control plane (32 signed 64-bit registers, a lossless spill archive, and persistent disk state), and an immutable weight trunk with read-only NVMe adapters. Separating those concerns allows a serving engine to discard transient diagnostic work in microseconds without losing disk edits, loop budgets, or pretrained weights.

On hybrid state-space models (Qwen3.5-9B), warp-batched `Q8_0` snapshot compression cuts recurrent state 3.58× from 51.00 MiB to 14.25 MiB, accelerates round-trip switching 1.83× from 0.4119 ms to 0.2249 ms, and packs 1,093 warm instant-switch slabs onto a single 24 GiB RTX 3090 (versus 3 flat 128K sessions). On sliding-window Mixture-of-Experts models (Gemma-4 26B-A4B), doubling the physical sliding-window ring from C = 1,024 to C = 2,048 eliminates 130,816 invalid query-key references during M = 512 prefill (dropping KL from 2.573 to 0.0) and creates a 1,024-token zero-copy rollback runway switching in 5.68 / 5.70 µs p95 wall time with 0/18,960 MoE router flips on Colab A100 BF16. Algebraic scalar folding of constant global `k_norm.weight` vectors removes the global K cache for an exact 50.0% reduction (1,280.0 MiB saved at 128K). Across 4K to 128K on Qwen4-35B, KV folding yields 4.37× faster late decode and combined folding plus counter-guarded jump-forward reaches 6.93× late decode and 29.75× lower peak KV. Deterministic two-stage `DECJZ` finalization lifts BF16 Gemma-4 on GPQA-Diamond (n = 198) from 2.5% to 70.7% at a 4K token budget and Qwen4-35B on AIME 2025 (n = 30) from 33.3% to 53.3% (p = 0.03125).

Live evaluation also establishes an explicit boundary. On the official 20-task Terminal-Bench 2.1 matrix (140 local Docker runs, 0 errors), applying zero-training blind automatic rollback to stock greedy Gemma-4 cut peak KV by 16.15% relative to `DECJZ+Fold` but dropped solved tasks from 7/20 to 5/20 and added +18.86% wall time because erasing partial code drafts induced deterministic regeneration loops. Restricting rollback to high-bloat dead ends restored 7/20 on both backbones (7,105.7 lowest mean peak KV on Qwen3.5-9B) but remained below a pre-registered 25% peak-KV reduction gate without reinforcement learning.

---

## 1. Introduction

Standard language-model serving engines store every prompt, tool output, compiler traceback, and intermediate thought inside one append-only key-value (KV) cache. Each generated token allocates GPU memory, and the runtime exposes no primitive to release transient work once a subtask finishes. To reclaim memory, a serving engine must either drop tokens destructively or discard the session and recompute the prompt from scratch.

This layout forces four incompatible kinds of state into the same growing token buffer: exact integer budgets, temporary diagnostic scratchpads, permanent edits made to files on disk, and static model weights. Neural networks reason effectively over source code and error logs, yet they fail reliably at exact integer countdowns and frequently run out of context mid-thought before writing a final answer.

The Omen–Minsky Register Architecture breaks this coupling without retraining model weights. Rather than introducing a monolithic runtime all at once, we derive three distinct state planes sequentially from the concrete failure each one prevents: a Rewindable Scratch Stack on the GPU, a Monotonic Control Plane on the CPU, and an Immutable Weight Trunk backed by read-only NVMe lenses.

## 2. Why an append-only KV cache breaks on agent loops

During autoregressive decoding, generating one token requires streaming the entire active KV cache across GPU memory bandwidth. On an RTX 3090 serving a 35B quantized model with FP16 KV cache, late-turn decode speed drops steadily from 132.7 tok/s at 4K context down to 29.7 tok/s at 128K context because every generated token reads gigabytes of stale diagnostic output across GDDR6X.

The penalty is equally sharp for multi-agent residency. On Qwen3.5-9B, a single 128K FP16 session occupies 4,096 MiB of KV cache plus 51 MiB of recurrent state (4,147 MiB total), limiting a 24 GiB RTX 3090 to only three resident sessions once weights are loaded. In real coding loops, most of those cached tokens are temporary compiler dumps, failed test traces, and file listings that stop mattering the moment a fix lands on disk.

A second breakdown occurs under finite generation budgets. Reasoning models emit long internal thought blocks before writing an answer. Under a fixed token cap such as 2,048 or 4,096 tokens, stock decoding runs straight into the ceiling mid-sentence and halts without closing its thought channel, converting correct derivations into scored zeros. Counting remaining tokens inside floating-point weights is unreliable; counting them inside a CPU integer register is exact.

## 3. Separating runtime state, one plane at a time

When a serving runtime fails on long agent loops, it fails for three independent reasons: transient tokens cannot be freed, forward progress and budgets cannot survive a rewind, and specialist domain weights cannot be loaded without risking the base model or wearing out storage. We solve these three problems sequentially so each plane earns its place.

### 3.1 The Rewindable Scratch Stack (GPU working memory)

The first problem is memory bloat from temporary work. Suppose an agent has a clean 420-token task specification, runs a test suite, reads an 890-token pytest traceback, and edits one buggy line in `src/parser.c`. Once the test passes, those 890 tokens of error output are dead weight, yet an append-only KV cache forces the GPU to carry and re-read them on every future turn.

Causal Transformers with Rotary Position Embeddings (RoPE) give us a direct way to free that work. Because causal attention masks out every future token, appending tokens at positions p₀ through p₁ never modifies a single key or value vector already written at positions 0 .. p₀ − 1. Rolling a global KV cache back to p₀ therefore takes O(1) time and moves 0 B of global KV memory.

We expose that property as a Last-In, First-Out (LIFO) **Rewindable Scratch Stack** in GPU VRAM, controlled by three stack operations: `PUSH` records the parent cursor p₀ (and snapshots recurrent state where required), `POP` snaps the cursor back to p₀ in microseconds to free the transient scratchpad, and `COMMIT` appends a concise verified summary (e.g., 74 tokens) onto the clean parent prefix, leaving the subtask 92.5% smaller.

If `POP` unwound everything in the process, however, two fatal bugs would appear immediately: erasing the child frame would undo the real bug fix written to `src/parser.c` on disk, and rewinding any token budget counter back to its parent value would trap the agent in an infinite retry loop.

### 3.2 The Monotonic Control Plane (CPU registers, spill archive, and disk)

To prevent rollback from erasing progress or resetting budgets, we place every non-rewindable variable behind a strict boundary on the CPU: the **Monotonic Control Plane**. Nothing on this plane is ever undone by a GPU `POP`. Implemented as a standalone C11 Minsky register virtual machine (`host/llb_minsky_reg.h` and `host/llb_minsky_jump.h`, verified by 4,403/4,403 unit assertions under Clang 21 ASan, UBSan, IntSan, and Valgrind with zero errors), it holds three concrete structures.

First, 32 signed 64-bit integer registers `R[0..31]` driven by `DECJZ` (decrement a register and branch deterministically if zero) track token caps, retry limits, and structured-output field offsets exactly. Second, a lossless CPU **Spill Archive** captures raw token IDs evicted by `POP` under an integer handle h > 0 so calling `LOAD` with handle h re-prefills any discarded file or stack trace on demand. Third, real workspace mutations on disk (`src/parser.c`, compiled binaries, passing tests) stay intact when the GPU discards transient scratchpads.

With a rewindable scratch stack and a monotonic control plane, one pressure remains: specialist domains benefit from specialized weights, yet mutating base weights in place degrades general capability and inflicts continuous SSD write wear.

### 3.3 The Immutable Weight Trunk and Swappable NVMe Lenses

We lock the base checkpoint W₀ strictly read-only as an **Immutable Weight Trunk** so no agent action, rollback, or adapter swap can alter pretrained parameters. Domain specialization is handled by **Swappable NVMe Lenses**: read-only LoRA adapters and optional MoE router biases verified fail-closed by SHA-256. Calling `ATTACH` maps a lens into an additive forward hook `y = W₀x + Δₐ(x)` in 60.3 ms warm (121.1 ms cold) with 0 B of SSD writes; `DETACH` removes the hook with exact 0.0 logit drift against W₀.

### 3.4 Tracing all three planes together on one debugging subtask

Across one container debugging episode (Prefill 420 → `PUSH` 420 → Trace 1,310 → `DECJZ` + Patch 1,406 → `POP` 420 → `COMMIT` 494), the GPU Rewindable Scratch Stack discards 986 transient tokens in 20 µs on Gemma-4 (102 µs on Qwen3.5-9B), the Rollback Wall keeps CPU register `R[0]` (512 → 416), Spill Archive handle #1, and the patched `src/parser.c` intact, and the Immutable Weight Trunk keeps W₀ strictly read-only.

## 4. Two silicon memory geometries

Implementing the same six instructions on two frontier model families exposed opposite recurrent-versus-windowed memory physics.

| Property | Geometry I: Hybrid-SSM (Qwen3.5-9B) | Geometry II: SWA + MoE (Gemma-4 26B-A4B) |
|---|---|---|
| Layer topology | 24 Gated DeltaNet recurrent + 8 Full-Attention | 25 Sliding-Window (W = 1,024) + 5 Global K=V + 128-exp top-8 MoE |
| Mutation on append | Destructive in-place FP32 recurrent update | Immutable ring-slot write; prior tokens untouched inside runway |
| `PUSH` / `POP` mechanism | Warp-batched `Q8_0` pack/unpack snapshot of 24 GDN layers | Zero-copy cursor rewind (Δ ≤ 1,024); lossless delta past 1,024 |
| Snapshot footprint | 14.25 MiB (3.58× below 51.00 MiB FP32) | 0 B (Δ ≤ 1,024); 200 KiB/row past 1,024 (34.375 MiB at 1,200) |
| Switch latency | 224.9 µs round-trip (101.77 µs live Q4 median `POP`) | 5.68 µs push / 5.70 µs pop p95 wall (3.07 µs CUDA-event) |
| Replay parity | 16/16 greedy Q4 replay, 0 drift; `HYBRID_Q8` cuts BF16 KL 20× | 0.0 logit drift, identical `FNV64` hashes, 0/18,960 MoE flips |

### 4.1 Geometry I: Bandwidth-bound Q8_0 compression on Hybrid-SSM

In Qwen3.5-9B, 24 of the 32 layers are Gated DeltaNet (GDN) linear-recurrence layers that overwrite fixed-size FP32 recurrent matrices in place. Raw FP32 snapshots require 51.00 MiB (53,477,376 B; 64.25 MiB on 35B) and take 0.4119 ms per round-trip switch on RTX 3090.

Packing every 32-float GDN block on the fly into `Q8_0` (2 B FP16 scale + 32 × 1 B int8 = 34 B vs 128 B, 544 KiB/layer) with FP16 convolution state (64 KiB/layer) shrinks each frame 3.58× to 14.25 MiB (18.32 MiB on 35B). Because switching is memory-bandwidth bound on GDDR6X, moving 3.58× fewer bytes makes switching 1.83× faster: round-trip latency drops from 0.4119 ms to 0.2249 ms (4,446 switches/s; FP16 at 25.50 MiB switches in 0.2072 ms). At 14.25 MiB, a compressed frame beats flat 32.0 KiB/tok FP16 KV after 456 tokens, fitting 1,093 contiguous warm-switch slabs (973 per-slot after NVIDIA's 2 MiB VMM page tax) onto one RTX 3090 (`ctx = 16,384`) versus 3 flat 128K sessions (305 FP32, 610 FP16).

Two caveats scope this result: 1,093 measures warm instant-switch residency rather than simultaneous per-step batched decode (108–109 dedicated-4K agents), and on BF16 PyTorch Gate-0, uniform `Q8_0` showed `step0_kl = 1.41×10⁻²` on early GDN layers, which pinning the first 6 layers to FP16 (`HYBRID_Q8`, 17.062 MiB) cut 20× down to 3.4–6.4×10⁻⁴.

### 4.2 Geometry II: Fixing the SWA ring bug yields a zero-copy runway

Gemma-4 26B-A4B has zero recurrent layers (25 SWA W = 1,024 + 5 Global K=V + 128-expert top-8 MoE). Allocating the SWA ring with C = 1,024 physical slots breaks during chunked prefill of M = 512 tokens: writing all 512 entries before attention executes overwrites 511 live slots needed by earlier queries in the same chunk, creating 511 × 512 / 2 = 130,816 invalid query-key references (KL = 2.573, wrong argmax 532 ≠ 236786).

Doubling physical ring capacity to C = 2,048 (400.0 MiB allocated versus 200.0 MiB logical; +200.0 MiB static VRAM) and enforcing M ≤ C − W + 1 = 1,025 eliminates all invalid references (KL = 0.0) and leaves a 1,024-token zero-copy runway:

```text
n_evict(Δ; C, W) = min(W, max(0, Δ − (C − W))) · 200 KiB (204,800 B) per evicted SWA row
```

For Δ ≤ 1,024, both `PUSH` and `POP` copy 0 B. Across 10,000 live RTX 3090 Q4 cycles (Δ = 64), Gemma-4 switched in 5.68 µs p95 wall push and 5.70 µs p95 wall pop (3.07 µs CUDA-event), with 0.0 logit drift and identical `FNV64` hashes. Past the runway on Colab A100-SXM4-80GB BF16 (Δ = 1,200, saving 176 rows = 34.375 MiB), lossless delta rollback achieved 0.0 logit diff and 0/18,960 MoE router flips (15,360 teacher-forced + 3,600 autoregressive). Lossy `Q8_0` compression of Gemma-4 SWA snapshots caused MoE routing cliffs (KL = 1.26×10⁻², 1/16 autoregressive match), so Gemma-4 snapshots stay lossless.

## 5. Results

### 5.1 Exact 50% global K=V folding on Gemma-4 26B

All five global `k_norm.weight` vectors in Gemma-4 26B-A4B (`k_eq_v = true`) are exact constant scalars (std = 0.0: 0.0623, 0.0601, 0.0635, 0.0635, 0.0615). Because scalar multiplication commutes with RoPE (`⟨RoPE(q), RoPE(cₗ · v)⟩ = ⟨RoPE(cₗ · q), RoPE(v)⟩`), folding cₗ into queries deletes the global K cache for an exact 50.0% global KV cut (20.0 → 10.0 KiB/tok FP16; 40.0 MiB saved at 4K and 1,280.0 MiB at 128K). Poisoning the removed buffer with signaling `0x7e00` NaN values across 2,400 paired positions produced zero NaN reads, passing at 96.88% top-1 (exact) and 85.54% top-1 (fast).

### 5.2 Long-horizon decode scaling (4K–128K) and matched 10-subtask sweep

Across 5-round interleaved AB/BA sweeps on Qwen4-35B-A3B (`UD-IQ2_M`, 40/40 VRAM layers, FP16 KV) on RTX 3090 from 4K to 128K, flat decoding decayed from 132.73 to 29.72 tok/s (129.05 s wall, 126,775 peak KV = 3,249.85 MiB). Pure **D1 KV folding** held peak KV at 4,262 tokens (29.75× reduction; 173.51 MiB), sustaining 129.99 tok/s (4.37× late decode) and 63.00 s wall (2.05×). Adding **D2 counter-guarded jump-forward** (−41.59% GPU calls) lifted effective late decode to 205.85 tok/s (6.93×) and wall speedup to 2.41× (53.65 s). At 4K, pure D1 wall gain is +5.76% (160.54 tok/s) while D2 supplies most of the +33.72% (245.10 tok/s) speedup.

| Backbone & mode (`ctx = 12,288`) | Peak KV (tok) | KV + 1 frame (MiB) | Late tok/s | Wall (s) | Median POP | Replay |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B Default Flat | 9,227 | 339.3 (288.3 + 51.0) | 106.63 | 11.95 | — | — |
| **Qwen3.5-9B Minsky (5.69× KV)** | **1,622** | **64.9 (50.7 + 14.25)** | **109.76** | **11.64** | **101.77 µs** | **16/16** |
| Gemma-4 26B Default Flat | 10,075 | 196.78 global KV | 72.42 | 19.11 | — | — |
| **Gemma-4 26B Minsky + Fold (5.71× KV)** | **1,765** | **17.24 global (0 B snap)** | **76.59** | **19.66** | **19.97 µs** | **16/16** |

On Gemma-4 at `ctx = 12,288`, prefilling 761 summary tokens added +2.9% wall time (19.11 → 19.66 s) despite 1.06× faster late decode and an 11.42× global KV reduction (196.78 → 17.24 MiB).

### 5.3 Two-stage DECJZ finalization on GPQA-Diamond and AIME 2025

On GPQA-Diamond (n = 198, BF16 Gemma-4 26B-A4B, Colab A100, greedy), two-stage `DECJZ` wrap-up lifted accuracy from 0.5% (1/198) to 66.7% (132/198, +66.2 pp) at 2K and from 2.5% (5/198 visible, 8/198 thought-closed) to 70.7% (140/198, +68.2 pp) at 4K. On Official AIME 2025 (n = 30, Qwen4-35B Q4, RTX 3090), `DECJZ` with a `Q8_0` call-stack tree raised pass@1 from 33.3% (10/30, 18 truncated) to 53.3% (16/30, +20.0 pp, McNemar p = 0.03125), with 0/79 truncated branches, 2.82× lower KV, and −17.81% wall time versus flat 3-attempt decoding.

### 5.4 Live 20-task Terminal-Bench 2.1 ablation and blind rollback failure

Across 140 local Docker trials on Terminal-Bench 2.1 (0/140 errors), **Blind Zero-Training Rollback (Arm B)** on stock greedy Gemma-4 26B failed its kill-gate: peak KV dropped −16.15% vs Arm A, yet accuracy fell from 7/20 to 5/20 (−10.0 pp) and wall time rose +18.86% (41.21 → 48.98 s). Transcript audits traced both regressions to behavioral amnesia — popping truncated drafts triggered 10× identical regeneration loops on `multi-source-data-merger` (11 POPs, 14,190 evicted tokens, 112.0 s vs 53.0 s), and popping small `exit=127` probes perturbed `vulnerable-secret`. **Selective High-Bloat Rollback (Arm C)** restored 7/20 on both backbones (7,865.7 peak KV and 6 → 2 KV-exhausted on Gemma-4; 7,105.7 lowest mean peak KV on Qwen3.5-9B, −9.5% vs flat `DECJZ`), while remaining below a 25% peak-KV efficiency gate without RLVR.

| Backbone & arm (TB20, 140 runs) | Pass (/20) | Mean peak KV | Mean wall (s) | KV exhausted | POPs (median) |
|---|---:|---:|---:|---:|---:|
| Gemma-4 Arm 0: Vanilla Default | 6/20 (30%) | 8,541.1 | 47.90 | 6 | 0 |
| Gemma-4 Arm A: DECJZ + K=V Fold | 7/20 (35%) | 8,106.2 | 41.21 | 4 | 0 |
| Gemma-4 Arm B: Blind Rollback (FAIL) | 5/20 (25%) | 6,796.9 | 48.98 | 3 | 93 (24.2 µs) |
| **Gemma-4 Arm C: Selective High-Bloat** | **7/20 (35%)** | **7,865.7** | **46.47** | **2** | **11 (19.6 µs)** |
| Qwen3.5-9B Arm 0: Vanilla Default | 7/20 (35%) | 7,441.5 | 29.40 | 1 | 0 |
| Qwen3.5-9B Arm A: Flat DECJZ | 7/20 (35%) | 7,854.9 | 27.71 | 1 | 0 |
| **Qwen3.5-9B Arm C: Selective High-Bloat** | **7/20 (35%)** | **7,105.7** | **28.93** | **1** | **17 (101.6 µs)** |

### 5.5 Read-only NVMe lenses and multi-file spill recall

Attaching a 148.68 MB (141.80 MiB) rank-64 LoRA plus 7,680 B router bias on Gemma-4 26B-A4B from local NVMe took 60.3 ms warm and 121.1 ms cold, wrote 0 B to SSD, and restored 0.0 drift on `DETACH`, while adding +17.95% active decode latency (130.26 → 110.44 tok/s, +1.378 ms/tok). On Multi-File Codebase Recall (12 cross-file questions, Qwen4-35B Q4), spill-on-pop plus `LOAD` preserved 12/12 accuracy, reduced resting KV 47.06× (17,364 → 369 tokens), and cut GPU calls −32.43%, at a +55.4% wall-time reload tax across 12 forced spill reloads.

## 6. Limitations and failure modes

| Failure regime | Trigger condition | Measured outcome and mitigation |
|---|---|---|
| Blind rollback amnesia | Auto-popping truncated drafts or small `exit=127` probes on stock greedy models | Regeneration loops drop TB20 accuracy 7/20 → 5/20 (+18.86% wall vs Arm A). Gate zero-training `POP` to high-bloat dead ends or train RLVR control. |
| Short context and forced reloads | Context < 456 tokens (Qwen3.5-9B `Q8_0`) or small corpus with 100% cache-miss reloads | Snapshot bytes exceed flat KV below 456 tokens; 12 forced spill reloads traded 47.06× resting KV cut for +55.4% wall time. |
| Lossy MoE SWA and runway overflow | Quantizing Gemma-4 SWA snapshots to `Q8_0`, or child span Δ > 1,024 | Lossy SWA spikes KL to 1.26×10⁻² (1/16 AR match); keep Gemma-4 lossless and budget 200 KiB/row beyond Δ = 1,024. |
| Active adapter overhead | Leaving rank-64 NVMe LoRA attached outside specialist subtasks | Adds +17.95% active decode latency (+1.378 ms/tok); `DETACH` outside specialist frames. |
| Monolithic linear proofs | Unbroken derivation exceeding branch cap (`AIME2025-06`, 6,035 tokens) | Forced 2,048-token popping discards required intermediates unless `COMMIT` promotes the winning branch in place. |

## 7. Reproducibility and frozen receipts

| Evidence group | Files & frozen receipts |
|---|---|
| C11 control plane (M1) | `host/llb_minsky_reg.h`, `host/llb_minsky_jump.h`, `host/llb_minsky_sys1.h`, `receipts/leg1_compress_receipt.json`, `receipts/d2_receipt.json` |
| Geometry I scaling (M2, M3, M8) | `receipts/medium_9b_scaling_receipt.json`, `receipts/kv_sweep_receipt.json` |
| Geometry II ring, 10K cycles, K=V fold & NVMe ATTACH (M4, M5, M6, M11) | `experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json`, `experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json`, `experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json` |
| Matched systems & Terminal-Bench 2.1 (M7, M10) | `experiments/arch_reporting/systems_bench/matched_systems_receipt.json`, `experiments/arch_reporting/tb20_vs_default/results/arch_matrix_20task_receipt.json` |
| Exams & codebase recall (M9, M12) | `receipts/aime2025_receipt.json`, `receipts/code_recall_receipt.json`, `paper_arch/omen_minsky_claims.json` |
