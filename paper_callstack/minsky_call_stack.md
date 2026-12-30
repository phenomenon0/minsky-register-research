# A Call Stack for LLM Inference: Freeing Finished Subtask Memory for Faster Long Agents and Higher GPU Concurrency

**Author:** Jethro Adeniran (phenomenon0)
**Date:** December 2026
**Hardware Verified:** NVIDIA GeForce RTX 3090 (`sm_86`), Tesla T4 (`sm_7.5`), NVIDIA L4 (`sm_8.9`), A100-SXM4-40GB (`sm_8.0`), A100-SXM4-80GB (`sm_8.0`), Intel Xeon, AMD EPYC 7B12
**Models Verified:** Qwen3.5-4B / 9B / 27B / 35B-A3B, Qwen4-35B-A3B, Gemma-4 26B-A4B
**Receipt Archive:** `/home/omen/minsky-register-research/receipts/` and `/home/omen/minsky-register-research/experiments/`

> **Headline Before → After Gains**
>
> | 128K Agent Speed & Memory (RTX 3090) | Warm Parked Agents per GPU (Qwen3.5-9B) | Exact Rollback Across Both Model Families |
> |---|---|---|
> | Runtime `129 s → 63 s` (2.05× faster); late decode `29.7 → 130.0 tok/s` (4.37×); peak KV `3,250 → 174 MiB` (29.7× fewer tokens) | `3 → 1,093` on RTX 3090, `8 → 2,334` on A100-40GB, `18 → 4,096+` on A100-80GB (`0.20–0.22 ms` swap; `109` active 4K at once on 3090) | Qwen3.5-9B: `0.22 ms`, `16/16` exact greedy match; Gemma-4 26B: `3.07 us` GPU / `0 B` copied, `0/18,960` MoE router flips on A100 BF16 |

---

## Abstract

When an AI agent reads a long compiler log or runs a dead-end reasoning attempt, today's LLM servers keep every single token in the GPU's key-value (KV) cache until the session ends. There is no `free()`. As a result, a single long session slows down as memory reads grow, and a 24 GB GPU runs out of room after only a handful of concurrent agents.

We add a simple call stack (`PUSH`, `POP`, `COMMIT`) — the Minsky Call Stack — to LLM inference. Because rotary position embeddings leave earlier keys unchanged, `POP` reclaims a finished subtask's global KV memory in O(1) time without copying a single byte. To make rollback exact across modern models, we handle two opposite architectures under the same interface: for hybrid state-space models (Qwen3.5, Qwen4), 8-bit (`Q8_0`) checkpointing shrinks recurrent state 3.58× (51.00 to 14.25 MiB) and speeds switching 1.83× (411.9 to 224.9 us); for sliding-window MoE models (Gemma-4 26B-A4B), doubling the window ring buffer (`1,024` to `2,048` slots) fixes 130,816 batched-prefill overwrite errors and makes rollbacks up to 1,024 tokens zero-copy (3.07 us on GPU, 5.70 us host wall, 0 routing flips across 18,960 MoE decisions on A100 BF16).

On a 128K-token multi-turn workload on one RTX 3090 (Qwen4-35B-A3B), freeing finished subtasks cuts peak KV memory from 3,250 to 174 MiB (29.70× fewer tokens: 126,775 to 4,269), keeps late decode at 129.99 tok/s instead of 29.72 tok/s (4.37× faster), and halves total runtime (129.05 s to 63.00 s, 2.05× faster, with 32.99 ms total push/pop overhead). Across five GPU architectures (T4 through A100-80GB), parked warm Qwen3.5-9B agents scale from 3 to 1,093 on a 24 GB GPU and from 18 to 4,096+ on an 80 GB GPU — explicitly separated from 108–109 agents decoding simultaneously with dedicated 4K context windows. We also report where this fails — short contexts under 456 tokens, a +2.9% summary-prefill tax at 10K on Gemma-4, lossy MoE routing cliffs, and retry loops when an untrained model pops unfinished drafts on Terminal-Bench 2.1 — and separate four higher layers (budget counters, cold spill storage, global `K=V` folding with adapter swapping, and RL training for stack control) cleanly into Section 7.

---

## 1. Introduction: The Missing `free()` in LLM Inference

A language model agent executing a multi-step engineering task spends most of its tokens reading raw inputs it only needs once: terminal logs, compiler stack traces, test outputs, and intermediate reasoning drafts. Once the agent extracts a 70-token finding from an 800-token log, the raw trace carries no further value for downstream turns. Yet standard inference servers treat the GPU KV cache as a monotonically growing buffer that supports allocation (`prefill` and `decode`) without deallocation (`free`).

That single omission creates two distinct systems bottlenecks that worsen together as agentic workflows lengthen. First, a single long-running trajectory hits a **memory-bandwidth wall**: on an NVIDIA RTX 3090 running Qwen4-35B-A3B in full VRAM, decode throughput falls from 132.73 tok/s at 4K context down to 29.72 tok/s at 128K because every generated token must stream 3.17 GiB (3,250 MiB) of historical KV entries across GDDR6X. Second, a server hosting many concurrent agents hits a **VRAM residency wall**: at 128K context, a single Qwen3.5-9B session consumes 4,096 MiB of F16 KV cache plus 51 MiB of recurrent state, restricting a 24 GiB RTX 3090 to only 3 flat sessions.

Existing inference systems address orthogonal pieces of this problem. PagedAttention (vLLM) removes physical fragmentation via fixed-size blocks, and RadixAttention (SGLang) shares read-only prompt prefixes across requests. Lossy eviction schemes such as StreamingLLM and H2O discard attention sinks or low-score keys inside a flat stream, trading fidelity for bounded memory. None of these systems gives an agent an explicit, lossless, scoped memory frame that reclaims completed subtasks inside a running trajectory and restores exact prior GPU state across both hybrid state-space models and sliding-window Mixture-of-Experts models.

In this paper, we focus strictly on the **Minsky Call Stack** — adding `PUSH`, `POP`, and `COMMIT` to LLM inference — and keep every primary experiment in Section 5 free of higher-level runtime features (no budget-counter jump-forward, cold spill reloading, or adapter swapping). Those higher layers sit cleanly on top of the call stack and are organized separately in Section 7.

We make four concrete contributions:

1. **Scoped LIFO KV Reclamation:** We formalize `PUSH`, `POP`, and `COMMIT` over RoPE prefix invariance (`O(1)` time, `0 B` global KV movement) together with a minimal rollback boundary separating volatile GPU frames from persistent host workspace state (Section 2).
2. **Exact Rollback Across Two Opposite Model Families:** We solve destructive recurrence in hybrid state-space models via warp-batched 8-bit (`Q8_0`) compression (3.58× smaller, 1.83× faster switching, `Q8_0` accuracy floor) and circular sliding-window rings in SWA+MoE models via physical ring doubling (`1,024 -> 2,048` slots, eliminating 130,816 prefill collisions and yielding a 1,024-token `0 B` rollback runway verified to `0/18,960` MoE router flips) (Section 3).
3. **Closed-Form Capacity, Concurrency, and Crossover Laws:** We derive and verify exact formulas separating parked warm agents from simultaneous dedicated-4K active batched concurrency, quantifying the 2 MiB CUDA VMM page tax and the 456-token crossover threshold (Section 4).
4. **Multi-Horizon and Five-GPU Empirical Verification with Honest Boundaries:** We validate 4K-to-128K call-stack throughput (`29.70×` KV cut, `4.37×` late decode, `2.05×` wall), matched 10-subtask cross-architecture benchmarks, live `cuMemAlloc` residency across five GPUs (`T4`, `L4`, `RTX 3090`, `A100-40GB`, `A100-80GB`), and five concrete failure regimes including a real `sm_75` PTX bug and zero-training Terminal-Bench 2.1 retry loops (Sections 5 and 6).

---

## 2. The Scoped Call-Stack Abstraction

Consider an agent inspecting a series of diagnostic logs during one session. Before reading subtask log `k`, the sequence holds a verified prefix `P` ending at token position `p_mark`. The agent reads an 800-token log, runs 96 tokens of temporary analysis `S`, and distills a 70-token finding `C`. After writing `C`, the 896 tokens of `S` no longer need to occupy GPU memory.

### 2.1 RoPE Prefix Invariance and Global KV Reclamation

In causal Transformer layers using Rotary Position Embeddings (RoPE), the key and value vectors written at position `i` depend strictly on tokens `0 .. i` and the integer position `i`. Subsequent tokens appended at positions `j >= p_mark` never mutate keys or values stored at indices `i < p_mark`.

Because prefix keys and values are immutable, reclaiming the global attention KV cache for a completed subtask requires no tensor compaction and no device-to-device memory copy. Resetting the runtime write cursor `pos` from `p_end` back to `p_mark` invalidates every global KV slot in `[p_mark, p_end)` in `O(1)` time with `0 B` of global KV movement. When the compact 70-token capsule `C` is subsequently prefilled starting at `p_mark`, its tokens overwrite the freed physical slots cleanly with contiguous RoPE positions `p_mark .. p_mark + |C| - 1`.

### 2.2 The Three Call-Stack Primitives

We expose scoped reclamation through three runtime operations operating on a LIFO frame stack of bounded depth:

| Operation | Action on Global KV Cursor | Action on Non-Monotonic Layer State | Typical Use |
|---|---|---|---|
| `PUSH` | Records `pos_mark = pos` in host frame metadata (`0 B` global KV copy) | Snapshots GDN/Conv state (Geometry I) or registers ring cursor + delta watermark (Geometry II) | Open an isolated diagnostic subtask, tool call, or speculative branch |
| `POP` | Rewinds `pos <- pos_mark` (`O(1)`, `0 B` global KV copy) | Restores GDN/Conv state from frame slab (Geometry I) or rewinds SWA ring / restores delta rows (Geometry II) | Discard completed scratch trace or failed branch before appending summary capsule `C` |
| `COMMIT` | Keeps current `pos` intact (promotes child KV into parent frame) | Discards saved checkpoint slab and frees frame slot without restoring | Keep an unbroken derivation or winning branch in place |

`COMMIT` is essential for correctness when a trajectory cannot be compressed into a short capsule. If a branch turns out to be a long monolithic derivation whose intermediate steps remain directly needed, `COMMIT` collapses the stack depth without discarding the child tokens.

### 2.3 The Rollback Boundary

To prevent state divergence between the GPU and the outside world, the Call Stack enforces a strict **Rollback Boundary**:

- **Volatile GPU Working State (inside the boundary):** Global KV slots `[pos_mark, pos)`, recurrent GDN/Conv states, and SWA ring entries modified after `PUSH`. `POP` rewinds all of these deterministically to `pos_mark`.
- **Persistent Host and Workspace State (outside the boundary):** Files edited on disk, external tool side effects, committed capsules, and host session metadata. `POP` never erases persistent workspace artifacts; instead, the caller appends a concise summary capsule `C` back across the boundary at `pos_mark`.

*Figure 1 (in HTML / PDF): Physical ribbon diagram of `PUSH`, temporary scratch execution `S`, cursor-rewind `POP` (`0 B` global KV copied), and capsule append `C` across the Rollback Boundary.*

---

## 3. Exact Rollback Across Two Opposite Model Families

Global full-attention layers satisfy RoPE prefix invariance automatically, so rewinding `pos` is always free for them. Production LLMs, however, pair global attention with one of two sub-quadratic layer families whose GPU memory obeys opposite physics: destructive in-place recurrence (hybrid state-space models) or immutable circular buffers (sliding-window attention). A practical call stack must respect both architectures rather than forcing one mechanism onto both.

### 3.1 Hybrid State-Space Models (Qwen3.5 and Qwen4)

Hybrid Transformer-SSM architectures such as Qwen3.5 (4B, 9B, 27B, 35B-A3B) and Qwen4-35B-A3B interleave global attention layers with Gated DeltaNet (GDN) linear-recurrence layers at a 3:1 ratio (for example, 24 GDN layers and 8 full-attention layers in Qwen3.5-9B; 30 GDN and 10 full-attention layers in Qwen4-35B-A3B). Each GDN layer folds every incoming token destructively into a fixed-size state matrix `S` (`[H, d_k, d_v]` in FP32) and a short depthwise convolution buffer `b`.

Because `S` is overwritten in place on every step, rewinding the global KV pointer alone leaves the recurrent state polluted by the discarded child tokens. Restoring exact continuation requires checkpointing `(S, b)` on `PUSH` and restoring it on `POP`.

On Qwen3.5-9B, the raw FP32 recurrent footprint across all 24 GDN layers is 51.00 MiB (53,477,376 B; 64.25 MiB or 67,376,128 B on Qwen4-35B-A3B). Moving 51.00 MiB round-trip (`PUSH` + `POP`) across GDDR6X on an RTX 3090 takes 411.9 us (2,428 switches/s) and limits a 16.0 GiB free VRAM pool to roughly 313 warm frames.

#### Warp-Batched Block-32 `Q8_0` Compression Relieves Bandwidth

Rather than storing raw FP32 state matrices, our CUDA runtime fuses symmetric block-32 `Q8_0` quantization directly into the snapshot kernel: every 32 contiguous FP32 elements of `S` share one FP16 scale factor (`34 B` per 32 floats, `1.0625 B/elem`), while the tiny short-convolution buffers `b` remain in FP16 (`64 KiB/layer`). On Qwen3.5-9B, each recurrent frame shrinks **3.58×** from 51.00 MiB to **14.25 MiB** (14,942,208 B; 18.32 MiB or 19,207,168 B on Qwen4-35B-A3B).

Crucially, compressing on the fly does not slow switching down — it **speeds switching up by 1.83×**. On RTX 3090, `PUSH` + `POP` round-trip latency drops from 411.9 us (FP32) to **224.9 us** (`Q8_0`, 4,446 switches/s; FP16 25.50 MiB achieves 207.2 us). Because moving 51 MiB across GDDR6X is memory-bandwidth bound, warp-level `max-abs` reduction and integer packing execute inside registers while cutting DRAM traffic 3.58×. The exact same speedup reproduces on Tesla T4 (`1,035 -> 733 us`) and A100-40GB (`458 -> 206 us`).

#### Establishing `Q8_0` as the Empirical Quantization Floor

We tested whether recurrent frames could be compressed further to 4-bit (`Q4_0`). Direct inspection of live Qwen4-35B-A3B GDN tensors revealed a **27.25× peak-to-average channel magnitude ratio**. Under `Q4_0`, quantization noise perturbs top-8 Mixture-of-Experts routing and collapses autoregressive generation. At `Q8_0`, CUDA-vs-CPU bit-exact packing produces `0` diff bytes, signal-to-noise ratio reaches **39.20 dB** (`cosine = 0.999940`), live Qwen3.5-9B `Q4_K_M` session rollback matches **16/16** greedy tokens with `0` drift, and Qwen4-35B-A3B achieves **32/32** exact token match across depth-4 nested frames and 4-cycle stationary round-trips (`cycle_kl = 3.75e-9` across all 4 cycles).

We note one precision caveat verified on PyTorch BF16 Gate-0 (`A100-40GB`, `Qwen3.5-9B`): while live `Q4_K_M` CUDA replay matches 16/16 tokens under uniform `Q8_0`, unquantized BF16 weights show `step0_kl = 1.41e-2` on sensitive early GDN layers under uniform `Q8_0`. Pinning the first 6 GDN layers to FP16 (`HYBRID_Q8`, 17.062 MiB) cuts `step0_kl` by 20× down to `3.4–6.4e-4`.

*Figure 2 (in HTML / PDF): Physical bandwidth nozzle showing 51.00 MiB FP32 GDN squeezed via block-32 `Q8_0` to 14.25 MiB (`411.9 -> 224.9 us`) paired with an RTX 3090 die comparing 3 Flat-128K sessions against 1,093 `Q8_0` warm slabs.*

### 3.2 Sliding-Window MoE Models (Gemma-4 26B-A4B)

Pure-attention sliding-window Mixture-of-Experts models such as Gemma-4 26B-A4B (25 SWA layers with logical window `W = 1,024`, 5 global full-attention layers, 128 experts with top-8 routing) have **zero destructive recurrent state**. Every SWA KV row written at token position `t` is an immutable mathematical vector stored in a circular ring buffer at slot `t mod C`, where `C` is the physical ring capacity.

Copying the full 200.0 MiB SWA ring on `PUSH` as if it were a destructive GDN state is a severe architectural anti-pattern. Moreover, analyzing tight rings (`C = W = 1,024`) uncovered a latent correctness bug during batched prefill: when prefilling `M` tokens at once into a ring of size `C = 1,024`, later tokens in the same batch overwrite physical slots `t mod 1,024` that earlier tokens in the batch still attend to. For `M = 512`, this produces exactly `511 * 512 / 2 = 130,816` invalid Q-K references, spiking KL divergence from `0.0` to **2.573** and flipping the argmax token from `236,786` to `532`.

#### Physical Ring Doubling (`C = 2W = 2,048`) Yields Zero-Copy Rollback

Doubling the physical SWA ring from `C = 1,024` to **`C = 2,048`** (`+200.0 MiB` static VRAM: 400.0 MiB allocated vs 200.0 MiB logical) solves prefill correctness and zero-copy rollback with a single mechanism:

| Ring Capacity `C` | Prefill Chunk `M` | Invalid Q-K References | Measured KL vs 8×64 Ref | Argmax Token | Zero-Copy Rollback Runway (`C - W`) |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 64 | 2,016 | — | — | 0 tokens |
| 1,024 | 512 | 130,816 | 2.573 | 532 (wrong) | 0 tokens |
| 2,048 | 512 | 0 | 0.0 | 236,786 (exact) | 1,024 tokens |
| 2,048 | 1,025 | 0 | — | — | 1,024 tokens |
| 2,048 | 1,026 | 1 | — | — | 1,024 tokens |

With `C = 2,048`, any prefill chunk `M <= C - W + 1 = 1,025` has strictly `0` invalid references. Simultaneously, any child branch of length `Delta <= C - W = 1,024` tokens writes exclusively into the unused half of the circular ring and **never overwrites a single live parent SWA row**. `POP` simply rewinds the scalar cursor `d_pos` back to `pos_mark` with **0 B copied**.

#### Exact Piecewise Delta-Eviction Law

When a child branch exceeds the 1,024-token zero-copy runway (`Delta > C - W`), the runtime backs up only the exact count of overwritten parent SWA rows before they wrap:

`n_evict(Delta; C, W) = min(W, max(0, Delta - (C - W)))`

On Gemma-4 26B-A4B (25 SWA layers, 8 KV heads, `head_dim = 256`, F16 K and V), each token row across all 25 SWA layers occupies exactly **200 KiB** (`204,800 B`). Thus:

- For `Delta <= 1,024`: `n_evict = 0` rows (**0 B** copied). Across **10,000 resident cycles** on RTX 3090 (`parent = 1,500`, `child = 1,564`, `Delta = 64`), CUDA-event p95 latency is **3.07 us** (`5.68 us` push / `5.70 us` pop p95 host wall), with `0 B` copied, `0.0` logit drift, and identical `FNV64` hashes for both global (`297e4bd77ce22778`) and SWA (`eb0a9490d2b3c258`) caches.
- For `Delta = 1,025`: `n_evict = 1` row (`200 KiB`).
- For `Delta = 1,200`: `n_evict = 176` rows (**34.375 MiB**, `178.93 us` GPU-event round-trip).
- For `Delta >= 2,048`: `n_evict = 1,024` rows (**200.0 MiB** cap, `1,011.89 us` GPU-event round-trip).

Nested rollback preserves exact parity across evicting depths: a depth-2 nested stress test reaching `peak_pos = 3,200` restored both the inner (`76` rows, `15.56 MB`) and outer (`676` rows, `138.44 MB`) frames with exact `FNV64` parity and `0.0` `ret_step0_max_abs`.

#### Why MoE SWA Rollback Must Remain Lossless

Unlike Hybrid-SSM GDN state, SWA rollback in a 128-expert MoE model must stay **lossless** in native precision. On the `26B-A4B` Gate-0 architectural proxy (`gate0_gemma4_cuda_bf16_receipt.json` / `fp32`), quantizing evicted SWA rows to lossy `Q8_0` amplified routing divergence to `step0_kl = 1.26e-2` BF16 (`1.15e-2` FP32) and dropped autoregressive agreement to `1/16`, compared to `9.01e-4` on a dense 12B proxy. Conversely, lossless physical rollback on the full-weight BF16 Gemma-4 26B-A4B model (Colab A100-SXM4-80GB, `PUSH(1,500) -> 1,200 junk -> POP`) achieved `0.0` maximum logit difference and **`0 / 18,960` MoE router flips** (`15,360` teacher-forced slots across 64 tokens plus `3,600` autoregressive slots across 16 tokens).

*Figure 3 (in HTML / PDF): Side-by-side notched watch-dial circular SWA rings (`C=1,024` hatched prefill collisions vs `C=2,048` clean 1,024-token zero-copy runway) paired with the exact piecewise eviction ramp `n_evict(Delta)`.*

---

## 4. Analytical Capacity, Concurrency, and Crossover Laws

A frequent flaw in inference systems papers is conflating parked warm-session capacity with simultaneous batched decode concurrency. We separate them explicitly with four closed-form equations grounded in measured GGUF tensor sizes and CUDA memory allocator physics.

### 4.1 Warm Instant-Switch Residency and the 2 MiB VMM Page Tax

Let `V_free` be available GPU VRAM after loading model weights and a shared active KV pool, and let `S_frame` be the byte footprint of one compressed call-stack frame (`14.25 MiB` for Qwen3.5-9B `Q8_0`; `18.32 MiB` for Qwen4-35B-A3B `Q8_0`). When frames are packed inside a contiguous slab arena versus allocated individually via `cuMemAlloc` under NVIDIA's `P_vmm = 2 MiB` Virtual Memory Management granularity:

- Contiguous slab residency: `N_slab = floor(V_free / S_frame)`
- Per-slot `cuMemAlloc` residency: `N_slot = floor(V_free / (ceil(S_frame / P_vmm) * P_vmm))`

For Qwen3.5-9B, `S_frame = 14.25 MiB` rounds up to `16.00 MiB` per independent `cuMemAlloc` call — a **12.28% allocator page tax**. On RTX 3090 (`ctx = 16,384`, `V_free = 16,002.75 MiB`), contiguous slab allocation lifts live verified warm capacity from **973** individual slots to **1,093** slabs (`+12.3%`, 0 OOM).

### 4.2 Simultaneous Active Batched Concurrency

Warm slab capacity (`1,093` agents on RTX 3090) assumes parked agents share a pooled active KV budget and swap into execution in `225 us` (`4,446/s`). If `N_active` agents instead decode **simultaneously** in a continuous batch with each agent holding a dedicated private active KV window of `L_act` tokens at `B_kv` bytes per token:

`N_active(L_act) = floor(V_free / (S_frame + L_act * B_kv))`

For Qwen3.5-9B (`B_kv = 32.0 KiB/tok` F16, `17.0 KiB/tok` Q8 KV) at `L_act = 4,096` tokens (`128.0 MiB` F16 KV + `14.25 MiB` frame = `142.25 MiB/agent`), RTX 3090 supports **108–109** simultaneous dedicated-4K F16 agents (or **185–189** with Q8 KV) — still an order of magnitude above 3 flat 128K sessions, yet clearly distinct from the 1,093 warm instant-switch ceiling.

### 4.3 Context Crossover Law

Storing a recurrent checkpoint pays a fixed frame cost `S_frame` in exchange for reclaiming `L * B_kv` bytes of KV cache. The breakeven sequence length where a `Q8_0` frame matches flat KV size is:

`L_crossover = S_frame / B_kv`

On Qwen3.5-9B (`14.25 MiB` / `32.0 KiB/tok`), **`L_crossover = 456` tokens** (`1,632` tokens for uncompressed FP32 `51.00 MiB`). Below 456 tokens, flat KV uses less VRAM than saving a recurrent checkpoint. Above 456 tokens, the Call Stack wins monotonically, reaching a **291×** per-frame ratio against a flat 128K session (`4,147 MiB` vs `14.25 MiB`).

### 4.4 Three-Tier Warm Hierarchy (VRAM, Host RAM, NVMe)

Because a `Q8_0` frame is a self-contained flat byte block, parked agents spill smoothly down the memory hierarchy when GPU VRAM fills:

| Storage Tier | Qwen3.5-9B Footprint | Measured / Analytical Capacity | Measured Switch Latency |
|---|---:|---|---|
| GPU `VRAM-Q8_0` (RTX 3090 slab) | 14.25 MiB | 1,093 warm slabs (973 per-slot) | 224.9 us (4,446/s) |
| Host RAM `HOST-Q8_0` (PCIe 4.0 pinned) | 14.25 MiB | 857 live on 3090 host; 1,341 / 32 GiB; 6,261 / 128 GiB | 1.88–2.17 ms (`~500/s`, `2 MiB` VRAM scratch) |
| Local NVMe `NVMe-Q8_0` | 14.25 MiB | 57,244 warm agents per 1 TB (35B) / 73,583 (9B) | Multi-ms NVMe read + H2D |

---

## 5. Experimental Evaluation

Every experiment in this section evaluates **pure Layer-1 Call Stack execution** (`PUSH`, `POP`, `COMMIT`) without Layer-2 jump-forward or Layer-3/4 extensions, isolating the exact systems contribution of scoped KV reclamation and dual-geometry rollback.

### 5.1 Long-Trajectory KV Reclamation and Decode Throughput (4K to 128K)

We ran a 5-point context-horizon sweep from 4K to 128K on an RTX 3090 (`Qwen4-35B-A3B-UD-IQ2_M`, `40/40` layers in VRAM, `0` overflow layers, identical `f16` KV cache). Each horizon executed 5 interleaved `ABC`/`CBA` rounds (4 turns at 4K up to 48 turns at 128K, each turn prefilling `~1.9K` scratch tokens and decoding a compact structured summary), reporting medians and exact exhaustive `5^5 = 3,125` 90% confidence intervals.

| Horizon (Tier) | Turns | Flat Peak KV (tok / MiB) | Call-Stack D1 Peak KV (tok / MiB) | Peak KV Cut | Flat Late Decode | D1 Late Decode (Speedup) | Flat Wall | D1 Wall (Speedup, 90% CI) | Total `PUSH`/`POP` Overhead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K (VRAM) | 4 | 3,864 / 99.1 | 1,444 / 101.3 | 2.68× | 132.73 tok/s | 160.54 tok/s (1.21×) | 3.00 s | 2.83 s (+5.76%, [5.20, 6.06]) | 2.63 ms (0.09%) |
| 4K (HOST) | 4 | 3,864 / 99.1 | 1,444 / 37.0 | 2.68× | 133.24 tok/s | 159.94 tok/s (1.20×) | 2.99 s | 2.86 s (+4.98%, [4.45, 5.07]) | 21.57 ms (0.75%) |
| 16K (VRAM) | 8 | 15,920 / 408.1 | 2,660 / 132.4 | 5.98× | 98.35 tok/s | 137.56 tok/s (1.40×) | 9.53 s | 8.36 s (+14.01%, [13.70, 14.31]) | 5.68 ms (0.07%) |
| 32K (VRAM) | 16 | 31,845 / 816.3 | 2,949 / 139.9 | 10.80× | 74.12 tok/s | 135.94 tok/s (1.83×) | 21.94 s | 17.14 s (+28.02%, [27.65, 28.13]) | 10.95 ms (0.06%) |
| 64K (VRAM) | 32 | 64,228 / 1,646.5 | 3,493 / 153.8 | 18.39× | 49.23 tok/s | 133.45 tok/s (2.71×) | 55.77 s | 34.40 s (+62.17%, [62.05, 62.41]) | 22.83 ms (0.07%) |
| **128K (VRAM)** | **48** | **126,775 / 3,249.9** | **4,269 / 173.7** | **29.70×** | **29.72 tok/s** | **129.99 tok/s (4.37×)** | **129.05 s** | **63.00 s (+104.63%, [104.31, 104.99])** | **32.99 ms (0.052%)** |

Three structural findings emerge cleanly from the pure D1 sweep:

1. **Flat-line throughput immunity:** As logical trajectory length grows 32× from 4K to 128K, flat late decode collapses by 77.6% (`132.73 -> 29.72 tok/s`), whereas pure Call-Stack D1 holds steady at **129.99 tok/s** (**4.37×** faster), holding peak KV to **4,269 tokens** (**29.70×** smaller) and total KV+snapshot VRAM to **173.69 MiB** (`109.43 MiB` active KV + `64.25 MiB` snapshot) vs 3,249.85 MiB flat.
2. **Negligible rollback tax:** Across 48 consecutive `PUSH`/`POP` cycles at 128K, cumulative snapshot management takes **32.99 ms** out of 63,004.9 ms total wall time — just **0.052%**.
3. **Honest short-context crossover:** At 4K with an uncompressed 64.25 MiB FP32 VRAM snapshot, total D1 VRAM (`101.27 MiB`) slightly exceeds flat KV (`99.05 MiB`) until either the `HOST` tier (`37.02 MiB` VRAM, `+4.98%` wall) or `Q8_0` (`18.32 MiB`) is selected.

*Figure 4 (in HTML / PDF): Pure Call-Stack D1 4K-to-128K scaling curves showing late decode throughput (`4.37×` bracket) and bounded KV memory (`29.70×` cut), with `32.99 ms` push/pop overhead annotated.*

### 5.2 Matched Cross-Geometry 10-Subtask Systems Benchmark

To compare both GPU rollback geometries under identical workload conditions, we executed 10 sequential diagnostic subtasks (`~800–900` token system log + `96` decoded tokens per subtask, `ctx = 12,288`) on RTX 3090 across both Qwen3.5-9B (Geometry I) and Gemma-4 26B-A4B (Geometry II):

| Metric | Qwen3.5-9B Flat | Qwen3.5-9B Call Stack (`Q8_0`) | Gemma-4 26B Flat | Gemma-4 26B Call Stack (`C=2048` Ring) |
|---|---:|---:|---:|---:|
| Peak KV Position (tokens) | 9,227 | **1,622 (5.69× cut)** | 10,075 | **1,765 (5.71× cut)** |
| Final KV Position (tokens) | 9,227 | 773 | 10,075 | 839 |
| Bytes Copied Across 10 Frames | 0 B | 149.42 MB (`14.25 MiB/frame`) | 0 B | **0 B (zero-copy runway)** |
| Median `PUSH` / `POP` Latency | — | 132.79 us / **101.77 us** | — | 22.62 us / **19.97 us** |
| Late Decode (Subtasks 8–10 mean) | 106.63 tok/s | **112.54 tok/s (+5.5%)** | 126.89 tok/s | **134.46 tok/s (+6.0%)** |
| Total Wall Time (10 subtasks) | 11.95 s | **11.64 s (−2.6%)** | 19.11 s | **19.66 s (+2.9% capsule prefill)** |
| Greedy 16-Token Rollback Replay | — | **16/16 (0 drift)** | — | **16/16 (0 drift)** |

Both geometries cut peak KV by **5.69×–5.71×** with literal `16/16` greedy replay fidelity (`0` drift). Comparing the two backbones reveals an instructive physics difference: Gemma-4's `POP` is **5.1× faster** (`19.97 us` vs `101.77 us`) with **0 B** copied, yet at this short 10K horizon its total wall time is **+2.9% slower** (`19.66 s` vs `19.11 s`). Because Gemma-4's 25 SWA layers have constant attention cost regardless of sequence length, prefilling 761 summary capsule tokens adds modest work that is not yet fully amortized by the 5 global layers until trajectories grow past ~16K–32K tokens.

### 5.3 Warm Agent Residency Across Five GPU Architectures

We executed live `cuMemAlloc` allocation probes, CPU-oracle bit-exactness verification (`0` diff bytes/floats), and `compute-sanitizer --tool memcheck` (`0` errors) across five GPU architectures plus two x86_64 server CPUs (Intel Xeon and AMD EPYC 7B12):

| GPU (Architecture) | Model (`GGUF`) | Free VRAM | Flat-128K (`F16`) | `VRAM-FP32` (Slot / Slab) | `VRAM-Q8_0` (Slot / Slab) | Slab Gain vs Flat-128K | Dedicated 4K Active (`F16` / `Q8`) | `FP32 -> Q8_0` Switch Latency |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Tesla T4 (`sm_7.5`, 16 GB) | Qwen3.5-4B-Q4 | 11.24 GiB | 2 | 216 / 220 | **703 / 789** | 394.5× | 79 / 136 | 1,034 -> **728 us** (1,374/s) |
| Tesla T4 (`sm_7.5`, 16 GB) | Qwen3.5-9B-Q4 | 8.38 GiB | 2 | 160 / 163 | **520 / 584** | 292.0× | 58 / 101 | 1,035 -> **733 us** (1,365/s) |
| RTX 3090 (`sm_8.6`, 24 GB) | Qwen3.5-9B-Q4 | 15.63 GiB | 3 | 296 / 313 | **973 / 1,093** | 364.3× | 108–109 / 185–189 | 412 -> **225 us** (4,446/s) |
| A100-40GB (`sm_8.0`) | Qwen3.5-9B-Q4 | 32.74 GiB | 8 | 639 / 652 | **2,079 / 2,334** | 291.8× | 233 / 404 | 458 -> **206 us** (4,845/s) |
| A100-40GB (`sm_8.0`) | Qwen3.5-27B-Q4 | 21.67 GiB | 2 | 144 / 144 | **522 / 522** | 261.0× | 73 / 123 | 1,051 -> **556 us** (1,800/s) |
| A100-40GB (`sm_8.0`) | Qwen4-35B-IQ4 | 18.96 GiB | 5 | 290 / 298 | **958 / 1,045** | 209.0× | 155 / 223 | 567 -> **252 us** (3,977/s) |
| A100-80GB (`sm_8.0`) | Qwen3.5-9B-Q4 | ~73 GiB | 18 | — | **4,096+ cap** (5,173 slab) | 227×+ (287×) | — | **200 us** (4,989/s) |
| A100-80GB (`sm_8.0`) | Qwen4-35B-IQ4 | 59.05 GiB | 17 | — | **2,993 slot** | 176.1× | — | — |

On NVIDIA L4 (`sm_8.9`, 22.5 GiB), Stage 1 CPU tests, `compute-sanitizer` (`0` errors), bit-exact `Q8_0` kernel parity on 4B/9B/27B, and live `Qwen4-UD-IQ2_M` CUDA Graph `--bench` (`40/40` VRAM, `7.14 GiB` free) all passed before cold-NVRTC compilation hit a 300 s harness timeout on `--minsky-test-d1 --exact`. Testing on `Tesla T4 (sm_7.5)` caught a real hardware portability defect: `q4_f2h` and `q4_f2h2` emitted `cvt.rn.f16x2.f32`, which requires `sm_80+` and failed PTX assembly on Turing (`t4_pre_fix.json`). Guarding with `#if __CUDA_ARCH__ >= 800` and falling back to scalar `cvt.rn.f16.f32` brought `Tesla T4` to 100% pass (`t4_pass.json`, `0` diff bytes, `0` memcheck errors).

*Figure 5 (in HTML / PDF): Multi-GPU warm agent scaling frontier (`T4 16GB`, `RTX 3090 24GB`, `A100-40GB`, `A100-80GB`) contrasting Flat-128K, Dedicated-4K Active F16, and Warm `VRAM-Q8_0` slabs with measured switch latencies.*

### 5.4 Rollback Fidelity, Nesting Depth, and Runtime Verification

| Verification Suite | Target & Precision | Measured Result | Receipt |
|---|---|---|---|
| Standalone C11 Call-Stack & Register VM | Ryzen 7 7700X, Xeon, EPYC | 3,203 / 3,203 assertions PASS; Clang ASan/UBSan/IntSan + GCC 15 Valgrind 0 errors | `leg1_compress_receipt.json` |
| CUDA `compute-sanitizer --tool memcheck` | T4, L4, 3090, A100-40, A100-80 | 0 errors across Qwen3.5/4 and real 26B Gemma-4 workloads | `CLOUD_MATRIX_VERIFICATION_REPORT.md` |
| Hybrid-SSM Depth-4 Nesting & 4-Cycle | Qwen4-35B-A3B (`--exact`) | 32/32 AR & TF exact tokens (0 flips); stationary `cycle_kl = 3.75e-9 × 4` | `leg1_compress_receipt.json`, `a100_40gb_full.json` |
| Live A100-40GB D1 `--exact` & HTTP API | Qwen4-35B-A3B (`IQ4_XS`) | 4/4 literal `0.0` max logit diff (`193.1 tok/s`); HTTP `T1–T9` 9/9 PASS (6.68 s) | `a100_40gb_full.json`, `leg3_http_receipt.json` |
| SWA+MoE 10,000-Cycle Resident Switch | Gemma-4 26B (`Q4_K_XL`, 3090) | 0 B copied, `3.07 us` CUDA / `5.70 us` p95 wall, `0.0` drift, exact `FNV64` | `eureka_26b_cuda_e2e_qual_receipt.json` |
| SWA+MoE Depth-2 Nested Evicting | Gemma-4 26B (`peak_pos=3,200`) | Inner (76 rows, 15.56 MB) & outer (676 rows, 138.44 MB) `0.0` diff, exact `FNV64` | `eureka_26b_cuda_gate0_receipt.json` |
| SWA+MoE Full-Weight Router Audit | Gemma-4 26B (`BF16`, A100-80) | `Delta = 1,200`: `0.0` logit diff, **0 / 18,960 MoE router flips** (15,360 TF + 3,600 AR) | `colab_g4_26b_fullweight_step4a_receipt.json` |

---

## 6. Limitations, Failure Regimes, and Empirical Boundaries

Peer-reviewable systems work must state exactly where its mechanism stops winning. We identified five concrete operating boundaries:

1. **Warm Residency Is Not Simultaneous Batched Decode:** Fitting 1,093 `Q8_0` frames on RTX 3090 enables 225 us time-sliced switching across 1,093 warm agents sharing an active KV pool. Simultaneous per-step batched decode with dedicated 4K KV windows caps at 108–109 F16 agents (185–189 Q8 KV).
2. **Short-Context Crossover and Capsule Prefill Tax:** Below `L_crossover = 456` tokens on Qwen3.5-9B `Q8_0`, a saved checkpoint consumes more VRAM than flat KV. On Gemma-4 26B at short 10K horizons, prefilling summary capsules causes a +2.9% wall-time overhead until global-KV savings outrun capsule prefill.
3. **Gemma-4 `Delta > 1,024` Ramp and Lossy MoE SWA Cliff:** Child branches longer than 1,024 tokens pay 200 KiB per extra evicted SWA row (34.375 MiB at `Delta = 1,200`), and lossy `Q8_0` compression of SWA snapshots triggers MoE routing cliffs (`step0_kl = 1.26e-2`, `1/16` AR on the 26B Gate-0 proxy), requiring lossless native-precision snapshots.
4. **Unbroken Monolithic Derivations:** Problems whose solution requires one continuous chain exceeding a child frame cap (for example, `AIME2025-06`, which required 6,035 contiguous tokens) degrade if forced through `POP`; runtimes must invoke `COMMIT` to promote long monotonic chains in place.
5. **The Zero-Training Control Policy Boundary (Terminal-Bench 2.1):** On the 20-task containerized Terminal-Bench 2.1 coding matrix (RTX 3090, 7 arms × 20 tasks = 140 runs), **blind automatic rollback** on stock Gemma-4 26B cut peak KV by 16.15% yet dropped task accuracy from **7/20 to 5/20** (`-10.0 pp`, `+18.86%` wall). Transcript inspection ruled out memory corruption (verified at `0.0` drift and `0/18,960` router flips) and traced the failure to **zero-training behavioral amnesia**: popping a truncated code draft left the greedy model in the exact prior state, causing 10× identical oversized-script loops on `multi-source-data-merger` (`11` POPs, `14,190` evicted tokens, `112.0 s` vs `53.0 s`). Switching to **Selective High-Bloat Rollback** immediately rescued accuracy back to **7/20** (`0` regressions; `7,105.7` mean peak KV on Qwen3.5-9B), though conservative heuristic gating fired sparingly (11–17 POPs per 20 tasks) and remained below a strict 25% KV-cut gate. The substrate is exact; teaching models *when* to fold belongs in a higher learned layer.

---

## 7. Next Layers Built on the Minsky Call Stack

Isolating the Call Stack as **Layer 1 (Memory and Rollback Substrate)** clarifies how four orthogonal higher capabilities compose on top of it without muddying the memory abstraction itself. We summarize each next layer together with its preliminary verified operating point from our companion receipts:

| Layer | Capability | Mechanism Built on Layer 1 | Preliminary Receipt Operating Point |
|---|---|---|---|
| **Layer 1 (This Paper)** | **Minsky Call Stack** | `PUSH`/`POP`/`COMMIT`, RoPE reclamation, Geometry I `Q8_0` GDN, Geometry II `C=2W` SWA ring, warm slab pool | 29.70× KV cut & 4.37× late decode (128K); 1,093–4,096+ warm slabs; `3.07 us` / `0 B` SWA rollback |
| **Layer 2 (Next)** | **Deterministic CPU Register Control (`DECJZ` & Jump-Forward)** | 32 signed 64-bit host registers (`callee-save` across `PUSH`/`POP`) driving exact token-budget wrap-up and schema-forced span skipping | GPQA-Diamond: `0.5% -> 66.7%` (2K), `2.5% -> 70.7%` (4K, BF16 Gemma-4); AIME 2025: `33.3% -> 53.3%` (`p=0.03125`, `0/79` truncated); D1+D2 lifts 128K decode `4.37× -> 6.93×` (`205.85 tok/s`), wall `2.05× -> 2.41×` (`53.65 s`) |
| **Layer 3 (Next)** | **Lossless Spill Archive (`LOAD h`)** | Appends discarded child token IDs to a cold host/SSD arena on `POP` and re-prefills exact context on demand via integer handles | Multi-File Codebase Recall (`Qwen4-35B`): `12/12` accuracy at `47.06×` lower resting KV (`17,364 -> 369` tok), trading `+55.4%` reload wall tax across 12 forced cache misses |
| **Layer 4 (Next)** | **Global `K=V` Scalar Folding & Immutable-Trunk NVMe Lenses** | Folds constant scalar global `k_norm.weight` (`5/5`, `std=0.0`) onto queries to delete global K; mounts read-only rank-64 LoRA lenses (`ATTACH`/`DETACH`) over frozen `W0` | Exact `50.0%` global KV cut (`1,280.0 MiB` saved at 128K, verified via `0x7e00` NaN poisoning); `60.3 ms` warm / `121.1 ms` cold NVMe LoRA attach, `0 B` SSD writes, `0.0` detach drift (`+17.95%` active decode cost) |
| **Layer 5 (Next)** | **Learned Call-Stack Control (RLVR)** | End-to-end reinforcement learning from verifiable rewards training agents to emit `PUSH`/`POP`/`COMMIT`/`LOAD` natively | Directly addresses the Section 6 Terminal-Bench 2.1 zero-training policy gap without blind heuristic amnesia loops |

Each upper layer interacts with Layer 1 strictly through narrow interfaces: Layer 2 persists integer counters across `PUSH`/`POP` via callee-save masks; Layer 3 intercepts popped token spans into a cold arena; Layer 4 reduces the byte cost of global KV slots managed by Layer 1 and binds per-frame LoRA adapters to stack lifetimes; and Layer 5 learns the control policy that invokes Layer 1 primitives.

*Figure 6 (in HTML / PDF): Five-layer architectural stack showing Layer 1 (Minsky Call Stack — solid highlighted foundation) supporting Layers 2–5 stacked cleanly above as dashed next layers.*

---

## 8. Related Work

**Paged and Prefix-Sharing KV Managers.** vLLM (PagedAttention) eliminates external KV fragmentation through non-contiguous physical pages, and SGLang (RadixAttention) reuses shared read-only prompt prefixes across requests using a radix tree. vAttention replaces custom paged kernels with CUDA virtual memory APIs. These systems optimize *inter-request* sharing and physical allocation over append-only sequences, whereas the Minsky Call Stack introduces *intra-trajectory* LIFO reclamation (`PUSH`/`POP`/`COMMIT`) plus destructive recurrent state and circular SWA ring rollback. Indeed, our measurement of NVIDIA's 2 MiB VMM page tax (`973` vs `1,093` slabs) directly informs virtual-memory allocators.

**Lossy KV Eviction and Compression.** StreamingLLM, H2O, SnapKV, and KIVI bound memory in long contexts by permanently dropping low-attention tokens or quantizing historical KV entries inside a flat sequence. Eviction heuristics cannot restore dropped tokens and degrade needle retrieval or coding accuracy when evicted lines become relevant later. Scoped call-stack reclamation instead discards entire completed scratch frames at semantic boundaries while keeping all parent prefix keys strictly untouched (`0.0` drift on SWA+MoE).

**Hybrid-SSM and Sliding-Window Serving.** Mamba, Gated DeltaNet, Jamba, and Gemma-4 mix fixed-size recurrent or sliding-window layers with sparse global attention to reduce linear memory growth. Prior work treats fixed recurrent state primarily as a single-stream throughput advantage. We identify the dual systems consequences for agentic serving: destructive recurrence creates a rollback hazard solved faster-than-copy via bandwidth-bound `Q8_0` packing, while immutable SWA rings admit `0 B` rollback once widened to `C = 2W`.

**OS Stack Frames and Copy-on-Write Memory.** Our abstraction applies classic operating-system stack allocation and copy-on-write rings to GPU inference memory, pairing them with Minsky's (1967) counter-machine formalism when extended to Layer-2 deterministic control.

---

## 9. Reproducibility and Frozen Receipts

Every quantitative figure, latency median, confidence interval, and negative result in this paper maps directly to a frozen machine-readable receipt archived in `/home/omen/minsky-register-research/`:

| Receipt Path | Scope & Verification Artifacts |
|---|---|
| `receipts/kv_sweep_receipt.json` | 4K–128K 5-round AB/BA sweep (`Qwen4-35B-A3B`), exact `5^5` 90% CIs, pure D1 vs Flat & D1+D2 |
| `receipts/medium_9b_scaling_receipt.json` | GGUF audit (4B/9B/27B/35B), crossover laws, RTX 3090 `cuMemAlloc` slot vs slab probes, switch medians |
| `receipts/leg1_compress_receipt.json` | 3,203 C11 assertions, `Q8_0` vs `Q4_0` Pareto floor (`27.25×` ratio), depth-4 nesting, `HOST-Q8_0` RAM/NVMe |
| `receipts/cloud_matrix/CLOUD_MATRIX_VERIFICATION_REPORT.md` | 5-GPU (`T4`, `L4`, `3090`, `A100-40`, `A100-80`) + 2-CPU matrix, `sm_75` PTX fix, `compute-sanitizer` 0 errors |
| `experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json` | `C=1024->2048` 130,816 collision proof, delta eviction law, depth-2 evicting, Layer-4 NVMe LoRA timing |
| `experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json` | 10,000-cycle `3.07 us` / `5.70 us` `0 B` rollback, `FNV64` parity, Layer-4 `K=V` NaN-poison proof |
| `experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json` | Full-weight A100 BF16 `Delta=1,200` `0/18,960` MoE router flips + Layer-2 GPQA-Diamond (`n=198`) |
| `experiments/gemma4_minsky/receipts/gate0_gemma4_cuda_bf16_receipt.json` | `26B-A4B` Gate-0 proxy lossy `Q8_0` SWA MoE cliff (`step0_kl = 1.26e-2`, `1/16` AR) |
| `experiments/arch_reporting/systems_bench/matched_systems_receipt.json` | Matched 10-subtask RTX 3090 benchmark (`Qwen3.5-9B` & `Gemma-4 26B`, `ctx=12,288`, `16/16` replay) |
| `experiments/arch_reporting/tb20_vs_default/results/arch_matrix_20task_receipt.json` | 20-task Terminal-Bench 2.1 containerized matrix (140 runs: blind amnesia vs selective rescue) |
| `receipts/leg3_http_receipt.json` | Live HTTP session API `T1–T9` (`9/9 PASS`, clean shutdown, cross-route safety) |
| `receipts/aime2025_receipt.json` & `receipts/code_recall_receipt.json` | Layer-2 AIME 2025 (`n=30`) & Layer-3 Multi-File Codebase Recall (`12/12`, `47.06×` resting KV) |
