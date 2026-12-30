# Omen–Minsky: A Call Stack and Control Plane for Large Language Model Inference

**Omen–Minsky Systems Paper** · December 2026

| Field | Scope |
|---|---|
| Architecture | Three-plane separation: rewindable GPU scratch stack, monotonic CPU control plane, read-only weight trunk |
| Models tested | Qwen4-35B-A3B, Qwen3.5-9B, Gemma-4 26B-A4B, and Qwen2.5-Coder-3B (negative-result control) |
| Hardware | NVIDIA RTX 3090 (24 GB), Tesla T4 (16 GB), A100-40GB, and A100-80GB |
| Receipts | Publicly mirrored on [GitHub](https://github.com/phenomenon0/minsky-register-research/tree/main/receipts) and [Hugging Face](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts) with SHA-256 manifest (`PAPER_SHA256SUMS.txt`) |

| 48-File Audit at 128K | Warm Parked Sessions (RTX 3090) | Fixed-Budget GPQA-Diamond (4K) |
|---|---|---|
| **129.1 s → 63.0 s** (53.7 s w/ schema batch) | **3 → up to 1,093** (0.225 ms wake) | **2.5% → 70.7%** (frozen weights) |
| Late decode stays 130.0 tok/s vs 29.7 flat | Same 15.63 GiB pool fits up to 109 active 4K streams | Fixes thinking truncation; AIME 2025 rises 33.3% → 53.3% |

## Abstract

Every general-purpose computer since 1960 relies on five memory and control primitives: allocation (`malloc()`), reclamation (`free()`), a scoped call stack, exact CPU registers, and virtual memory. Modern LLM serving engines implement only allocation. Every tool output, compiler traceback, and abandoned reasoning branch stays resident in GPU memory until a session terminates, slowing decode and capping concurrency on single GPUs.

Omen–Minsky separates inference into three physical planes without retraining model weights: a rewindable GPU scratch stack (`push`, `pop`, `commit`), a monotonic CPU control plane (32 signed 64-bit registers and a lossless host-RAM archive), and a read-only weight trunk with swappable adapters. On a 48-file audit reaching 128K tokens on one RTX 3090, popping finished frames cuts wall time from 129.1 s to 63.0 s (53.7 s with batched schema prefill) and holds late-turn speed at 130.0 tok/s instead of 29.7 tok/s. Compressing paused recurrent state to 8-bit slabs expands RTX 3090 capacity from 3 flat 128K sessions to up to 1,093 warm parked sessions (or up to 109 active 4K streams from the same memory pool). Finally, counting token budgets in an exact CPU register stops fixed-cap thinking truncation on frozen Gemma-4 26B weights, raising GPQA-Diamond at a 4K cap from 2.5% to 70.7% (stock recovers with unbounded budgets) and AIME 2025 on Qwen4-35B from 33.3% to 53.3%.

We report four clear limits where this design does not win: prompts under 456 tokens lose memory to fixed snapshots, blind automatic rollback causes repeat retry loops in open-ended coding (7/20 down to 5/20 on Terminal-Bench 2.1 before selective gating), sequential repo reading caps out past 50K tokens without a search tool, and multi-generation self-training on a small 3B coder scored 7.8% against 11.7% for clean retries.

---

## 1. The Append-Only Memory Problem in LLM Serving

In 1960, Edsger Dijkstra showed how recursive procedures could run cleanly on finite hardware by giving every subroutine a private stack frame [1]. When a procedure finishes, the runtime pops its scratch variables and returns only a compact result to its caller. Eight years later, Peter Denning formalized the working-set model and virtual memory [3, 4], separating the small active set of pages executing on fast silicon from the much larger pool of paused processes parked in backing memory.

Modern LLM serving engines adopted only half of this operating-systems heritage. PagedAttention in vLLM [7] eliminated physical VRAM fragmentation by mapping key-value (KV) caches onto fixed-size blocks, much like a hardware page table. RadixAttention in SGLang [13] organized shared prefixes in a radix tree so independent requests reuse common system prompts and evict idle leaves under an LRU policy. Both systems solved allocator fragmentation and cross-request sharing, yet inside any single running agent trajectory they remain strictly append-only. Once a coding agent reads a 2,500-token error log or explores a dead-end proof, the server holds those KV blocks in active attention until the entire session exits.

Existing ways to shrink active context fall into two groups, each carrying a hard cost. Token-eviction methods such as StreamingLLM [12] and Heavy-Hitter Oracle (H2O) [8] drop older or low-attention KV entries to keep memory bounded, but eviction is lossy: once an exact variable name, line number, or constraint is dropped, the model cannot recover it verbatim. Prompt-level paging systems such as MemGPT [9] edit text out of the prompt into external storage, yet changing earlier text invalidates prefix KV caches and forces cold re-prefill.

| Primitive | Classical OS role | Existing LLM engines [7, 8, 9, 12, 13] | Omen–Minsky (unmodified weights) |
|---|---|---|---|
| `malloc()` | Claim working memory | Paged or contiguous KV allocation | Active frame allocation |
| `free()` | Reclaim finished scratch | Session end, LRU leaf, or lossy eviction | Lossless intra-turn `pop` (microseconds) |
| Call stack | Scoped `push`, `pop`, `commit` | Cross-request prefix trees only | LIFO GPU scratch stack + Rollback Wall |
| CPU registers | Exact integer limits | Simple host stop counter | 32 monotonic 64-bit registers (`DECJZ`) |
| Virtual memory | Park idle tasks compactly | Multi-GiB raw KV swap or cold reload | 14.25 MiB 8-bit slabs + Host RAM + NVMe |

The missing primitive is exact, lossless memory reclamation inside a live trajectory, paired with host-side integer control. The next four sections build that system one piece at a time—starting with why append-only KV caches stall long agents and how positional math lets us reclaim finished work in constant time.

---

## 2. Scoped Memory Reclamation via a GPU Call Stack

When an LLM generates one token at a time, speed is set by GPU memory bandwidth rather than compute. For every word it outputs, the GPU streams both the active model weights and the entire accumulated KV cache from VRAM into on-chip registers. At short context lengths, the weights dominate. As an agent audits dozens of files in sequence, reading dead history overtakes the weights and slows generation to a crawl.

We measured this slowdown directly on one RTX 3090 running Qwen4-35B-A3B across a 48-file code audit scaling from 4K to 128K tokens. On a standard append-only server, active KV grew to 126,775 tokens (3,249.8 MiB). Late-turn decode speed fell by 78%, from 132.7 tok/s at turn 4 down to 29.7 tok/s at turn 48, stretching total runtime to 129.1 s. Nearly every byte read on turn 48 belonged to file dumps the agent had already finished inspecting forty turns earlier.

Reclaiming finished file dumps without corrupting earlier context relies on Rotary Position Embeddings (RoPE) [6]. RoPE rotates each token's key and query vectors strictly by that token's own position index. Because causal attention masks future positions, appending tokens after position `p` never modifies the stored keys or values at positions `0` through `p - 1`. On global attention layers, `pop` copies zero bytes and runs zero math: the runtime moves the sequence cursor back to `p`, frees the blocks above `p`, and appends only a short verified summary (`commit`).

| Audit horizon | Flat server speed | Call stack speed | Flat wall time | Call stack wall time |
|---|---|---|---|---|
| 4K (4 turns) | 132.7 tok/s | 160.5 tok/s | 3.0 s | 2.8 s |
| 16K (8 turns) | 98.4 tok/s | 137.6 tok/s | 9.5 s | 8.4 s |
| 32K (16 turns) | 74.1 tok/s | 135.9 tok/s | 21.9 s | 17.1 s |
| 64K (32 turns) | 49.2 tok/s | 133.5 tok/s | 55.8 s | 34.4 s |
| 128K (48 turns) | 29.7 tok/s | 130.0 tok/s | 129.1 s | 63.0 s |

At 128K tokens, popping each finished file holds active KV at 4,269 tokens (173.7 MiB, a 29.7x reduction in tokens and an 18.7x reduction in total VRAM including Qwen4's fixed ~64 MiB recurrent buffer). Late-turn decode stays steady at 130.0 tok/s (4.4x faster), cutting total runtime in half from 129.1 s to 63.0 s. Pairing the call stack with batched schema prefill (Section 4) lifts late decode further to 205.9 tok/s and lowers total runtime to 53.7 s (4,262 active tokens, 29.75x fewer tokens than flat).

Popping GPU memory does not erase the original file. Before freeing GPU blocks, the runtime saves the raw frame text in host RAM and hands back an integer handle. On a 12-question exact-symbol recall benchmark where resting KV was folded 47.1x (from 17,364 down to 369 tokens), calling `LOAD` on the archived handle recovered every requested symbol verbatim (`12/12` exact recall, reloading a popped header in 415 ms). That safety carries a real latency trade-off: forcing 12 consecutive cache-miss reloads added +55% wall time compared to keeping all files permanently hot in VRAM.

---

## 3. Rewind and Virtual Residency Across Hybrid and Sliding-Window Models

Moving a cursor back works on pure Transformer attention layers, yet newer models from 2025 and 2026 replace most global attention layers with faster bounded-memory layers. Two designs dominate in practice: hybrid recurrent state-space models (such as Qwen3.5 and Qwen4) and sliding-window Mixture-of-Experts models (such as Gemma-4). Neither design can rewind by moving a pointer alone, and each requires an opposite hardware mechanism.

### 3.1 Hybrid State-Space Models: Bandwidth-Bound 8-Bit Compression

Hybrid models like Qwen3.5-9B interleave global attention with Gated DeltaNet layers [15]. Each DeltaNet layer maintains a fixed-size state matrix and updates it in place on every token. Advancing one token permanently overwrites the prior matrix, so rewinding the cursor cannot restore it; the runtime must save a snapshot at `push`.

On Qwen3.5-9B, one uncompressed 32-bit snapshot occupies 51.0 MiB, and copying it round-trip across GDDR6X on an RTX 3090 takes 412 us. Meanwhile, keeping full 128K contexts flat consumes 4.15 GiB per session, causing a 24 GB RTX 3090 (15.63 GiB free after loading weights) to run out of memory after just 3 sessions—and evicting a session forces roughly 37 seconds of cold re-prefill.

Because state switching is limited by memory bandwidth rather than GPU arithmetic, compressing inside on-chip registers before writing to VRAM makes switching both smaller and faster. Our symmetric 8-bit (`Q8_0`) kernel packs each 32-number block into one signed byte plus a shared scale on the fly, shrinking every parked snapshot 3.58x from 51.0 MiB down to 14.25 MiB. Moving 3.58x fewer bytes cuts RTX 3090 round-trip switch time from 412 us to 225 us—1.83x faster than raw uncompressed `cudaMemcpy` (4,446 switches per second)—while preserving 16/16 greedy replay parity. We tested 4-bit compression (`Q4_0`) and rejected it: DeltaNet state matrices carry 27.25x peak-to-average outliers, causing 4-bit rounding to alter next-token logits and break exact replay.

Following Denning's working-set distinction [3], warm parked sessions and simultaneous active decoders share the same free VRAM pool rather than adding together. On an RTX 3090 with 15.63 GiB free, the pool holds up to 1,093 warm parked sessions (14.25 MiB each, waking in 0.225 ms) or up to 109 active 4K decoders, trading roughly 10 parked sessions for every active 4K slot kept running (for example, 10 active streams alongside ~990 warm parked sessions). Beyond GPU memory, the same 14.25 MiB format parks 8,048 warm sessions in 112 GiB of host RAM (2.64 ms PCIe wake) and 73,584 sessions per terabyte of NVMe. Below 456 tokens, a 14.25 MiB snapshot takes more memory than flat KV, so short prompts stay flat.

| GPU (free VRAM) | Flat 128K max | Warm parked ceiling | Active 4K ceiling (same pool) | Wake time (`Q8_0`) |
|---|---|---|---|---|
| Tesla T4 16 GB (8.4 GiB) | 2 sessions | 584 sessions | 58 streams | 0.733 ms |
| RTX 3090 24 GB (15.6 GiB) | 3 sessions | 1,093 sessions | 109 streams | 0.225 ms |
| A100 40 GB (32.7 GiB) | 8 sessions | 2,334 sessions | 233 streams | 0.206 ms |
| A100 80 GB (~73 GiB) | 18 sessions | 4,096+ sessions | 400+ streams | 0.200 ms |

### 3.2 Sliding-Window MoE Models: Ring Doubling and Global Key Deletion

Gemma-4 26B-A4B has no recurrent matrices, so it needs no `Q8_0` snapshots. Instead, 25 of its 30 layers use sliding-window attention with a 1,024-token circular ring buffer. If an engine allocates a tight 1,024-slot ring, two bugs occur immediately. First, during chunked prefill of 512 tokens at a time, writing new entries modulo 1,024 overwrites earlier entries that queries inside the same chunk still attend to—our index check counted 130,816 corrupted key-query pairs. Second, running any subtask after `push` immediately overwrites the caller's sliding window.

Doubling the ring to 2,048 slots costs 200 MiB of VRAM and fixes both bugs at once. Chunked prefill collisions drop to zero, and the spare 1,024 slots act as an instant undo runway: popping any subtask within 1,024 tokens copies zero bytes and completes in 3.07 us on GPU (5.70 us p95 host wall). For deeper subtasks past 1,024 tokens, the runtime snapshots the 1,023-slot window at `push` and restores it on `pop`: on full BF16 weights on an A100, pushing at token 1,500, injecting 1,200 garbage tokens, and popping back produced zero KV error, 16/16 autoregressive match, and 0/18,960 MoE router flips.

On Gemma-4's remaining 5 global-attention layers, keys and values share the same projection and every key normalization vector (`k_norm`) in the shipping checkpoint is a single constant scalar across all 512 channels (`std = 0.0`, max FP64 score error `3.91e-14`). Because multiplying by a constant commutes with RoPE rotation, the kernel folds that scalar into the query, stores only the unrotated Global V cache, and rotates on the fly—deleting the entire Global K cache and cutting global KV memory in half (saving 1,280 MiB at 128K context). To prove no hidden kernel path still reads Global K, we filled the freed buffer with FP16 quiet NaN values (`0x7e00`) and decoded across 2,400 positions: zero NaNs appeared.

---

## 4. The Rollback Wall and Deterministic CPU Register Control

Once GPU `pop` runs in microseconds, one critical design rule becomes clear: `pop` must never rewind everything. Two failure modes appear immediately if it does. First, if an agent pushes a frame, reads a long crash traceback, patches a source file on disk, and pops the traceback, disk edits must survive `pop`. Second, if token budgets or retry limits lived inside GPU context, popping a failed attempt would reset the counter and create an infinite retry loop.

Omen–Minsky prevents both bugs with a hard boundary—the **Rollback Wall**—separating rewindable GPU scratch memory (Plane 1) from a **Monotonic CPU Control Plane** (Plane 2) modeled on Marvin Minsky's counter machine [2]. Plane 2 holds 32 signed 64-bit integer registers (`R[0]` through `R[31]`), a decrement-and-branch instruction (`DECJZ`), workspace disk state, and the host-RAM text archive. A GPU `pop` reclaims VRAM above the wall while never undoing anything below it.

Exact integer counters outside neural weights also stop fixed-budget truncation in reasoning models. Floating-point weights cannot count remaining tokens against a hard limit. Under a 2K or 4K token cap, reasoning models frequently derive the exact right answer inside their thought block, keep verifying arithmetic, hit the limit mid-sentence, and score zero. Prior work explored parts of this control problem: `s1` introduced test-time budget forcing by injecting stop or wait tokens [16], while Outlines [11] and XGrammar [14] sped up constrained output with finite-state grammars. Plane 2 unifies exact countdown budgets (`DECJZ R[0], wrapup`), batched schema prefill (skipping 30% to 47% of serial decode steps and lifting structured JSON speed +30.1% from 161.8 to 210.1 tok/s), and rollback-safe retry limits without changing a single model weight.

| Benchmark and token cap | Stock model | With CPU counter (`DECJZ`) | Why the score moved |
|---|---|---|---|
| GPQA-Diamond, 2K cap (Gemma-4 26B, n=198) | 0.5% | 66.7% | Closes thought block before 2K cutoff |
| GPQA-Diamond, 4K cap (Gemma-4 26B, n=198) | 2.5% | 70.7% | Same weights; stock recovers if uncapped |
| AIME 2025, 2K/branch (Qwen4-35B, n=30) | 33.3% | 53.3% | Cuts truncation 60% to 0%; beats flat 3-try (50.0%) |

One real trace from AIME 2025 (problem 26, gold answer 104) illustrates this directly. Inside its thought block, Qwen4-35B derived `area(BKLC) = 104√3`, wrote `So n = 104`, and then kept checking triangle coordinates numerically. Both single-shot stock and flat 3-attempt hit the 2,048-token cap mid-fraction and scored zero (flat 3-attempt burned 6,438 KV tokens and 35.3 s). With Plane 2 counting down, `R[0]` hit zero at token 2,020, `DECJZ` closed `</think>`, and nine tokens later the exact same weights emitted `Final Answer: \boxed{104}` using 2,258 peak KV tokens. On GPQA-Diamond, note the honest scope: stock Gemma-4 26B recovers naturally under unbounded token limits; `DECJZ` does not teach new science, it rescues answers that fixed budgets otherwise cut off.

---

## 5. Serving-Time Control Versus Learned Policies and Read-Only Adapters

Everything in Sections 2 through 4 runs on unmodified off-the-shelf weights. Serving-time control works cleanly whenever the runtime knows where a subtask starts and ends: finishing a file read, approaching a token cap, or parking an idle session. It reaches a clear boundary when the runtime guesses blindly inside open-ended debugging.

We measured that boundary on Terminal-Bench 2.1 (20 Docker coding tasks, 140 total runs). Stock Gemma-4 26B solved 6/20 tasks, and adding `DECJZ` plus `K=V` folding solved 7/20. Automatically popping GPU memory whenever a shell command failed dropped accuracy from 7/20 down to 5/20: erasing failed drafts erased the model's memory of what it had already tried, causing up to 10x identical repeat attempts. Switching to selective rollback—popping only oversized noisy logs while keeping short failure clues—restored 7/20 while trimming active KV.

To evaluate where training improves over serving-time rules, we ran two controlled studies. First, training Qwen3.5-9B with reinforcement learning (GRPO) to emit its own `push`, `pop`, and `commit` commands let it solve **66.7%** of buried-needle questions across a 50K-token codebase while keeping GPU memory under 4K tokens (3,405 peak tokens). A standard fine-tuned baseline scored **0%** on the same test even with a 128K window.

Second, we added Plane 3—a **Read-Only Weight Trunk with Swappable Task Adapters**—inspired by Marvin Minsky's K-line theory of memory [5], where activating a specialist does not overwrite shared long-term memory. On Gemma-4 26B (RTX 3090), rank-32 LoRA adapters load from host RAM in 5.8 ms (33.5 ms from NVMe), run batch-8 at 93.2% of base speed, and detach back to exact zero-difference identity. On Qwen3.5-9B, routing each frame with a zero-training probe on hidden layer `block_28` (99.3% accuracy across 586 held-out items) beat static TIES weight merging [10] on both STEM (**86.7% vs 75.0%**) and Blind-48 CLI/terminal/Python execution (**71.4% vs 62.5%**). On LiveCodeBench, routing to the **untouched base model with 4-attempt stack retry (82.5%)** beat every fine-tuned coding adapter (47.5% to 67.5%), showing why keeping base weights read-only protects general reasoning whenever specialist adapters overfit.

| Test setting | Baseline | Omen–Minsky | Plain takeaway |
|---|---|---|---|
| Terminal-Bench 2.1 (Gemma-4 26B, n=20) | 6/20 stock (5/20 blind pop) | 7/20 selective pop | Never blindly pop error clues |
| 50K repo in 4K KV cap (Qwen3.5-9B) | 0.0% flat SFT (128K cap) | 66.7% (3,405 peak KV) | Learned folding fits 50K in 4K |
| MMLU-STEM routing (Qwen3.5-9B) | 75.0% static TIES merge | 86.7% isolated adapter | Per-frame swap avoids merge interference |
| Blind-48 execution (Qwen3.5-9B) | 62.5% static TIES merge | 71.4% isolated adapter | Same 99.3% zero-train router |
| LiveCodeBench coding (Qwen3.5-9B) | 47.5%–67.5% coding LoRAs | 82.5% frozen base + retry | Immutable base beats overfit adapters |

---

## 6. Practical Implications and Technical Merits

Each primitive introduced in Sections 2 through 5 changes what a single GPU can run in production. Rather than treating these mechanisms as isolated micro-optimizations, Table 6 maps each technical property to the system capability it makes practical.

### 6.1 Long-horizon coding and auditing agents without speed collapse

On append-only servers, multi-file agents face an unpleasant choice: pay linearly worsening decode latency as context fills, or periodically wipe the session and lose exact details from earlier files. Scoped `push`, `pop`, and `commit` separates working-memory size from total episode length, holding late-turn decode steady at 130.0 to 205.9 tok/s at 128K instead of collapsing to 29.7 tok/s while keeping active KV 29.75x smaller in tokens (18.7x smaller in VRAM). Pairing `pop` with a lossless host-RAM archive preserves 12/12 exact symbol recall on demand. The practical consequence is that multi-hour repository audits, code migrations, and iterative test-fix loops can run locally on a single 24 GB GPU at constant throughput without forcing lossy eviction.

### 6.2 Always-warm multi-agent fleets on commodity GPUs

Compressing paused recurrent state into 14.25 MiB `Q8_0` slabs turns state switching into a bandwidth win: switching runs 1.83x faster than raw 32-bit copying (0.225 ms, or 4,446 switches per second) while expanding single-GPU residency from 3 flat 128K sessions to up to 1,093 warm parked sessions on one RTX 3090 (2,334 on A100-40GB; 4,096+ on A100-80GB). Just as an operating system keeps hundreds of browser tabs warm across eight CPU cores, an inference server can hold hundreds of per-repository watchers, customer support agents, PR reviewers, or paused search branches resident in VRAM and wake any one of them in a quarter millisecond—eliminating the 37-second cold re-prefill cliff while sharing active 4K decode slots out of the same memory pool.

### 6.3 Predictable reasoning under hard latency and cost budgets

Deploying reasoning models behind real API latency limits or per-request cost caps routinely fails because floating-point weights cannot count remaining tokens. Moving budget accounting, retry bounds, and schema-span batching into 64-bit CPU registers fixes both accuracy and efficiency with zero weight changes: GPQA-Diamond under a strict 4K cap rises from 2.5% to 70.7%, AIME 2025 truncation falls from 60% to 0% (lifting accuracy from 33.3% to 53.3%), and batched JSON prefill skips 30% to 47% of serial decode steps (+30.1% speed). Production services can enforce exact token ceilings and structured tool contracts deterministically without suffering silent mid-thought truncation or runaway retry bills.

### 6.4 Clean-slate backtracking without undoing real work

The Rollback Wall and Gemma-4's 2,048-slot ring buffer allow an agent to rewind a noisy scratchpad or failed hypothesis in 3.07 us copying zero bytes (with 0/18,960 MoE router flips) while keeping verified disk edits, decremented retry counters, and archived tracebacks intact below the wall. In practice, agents can inspect large crash dumps, patch source files, and drop the dead trace without erasing the fix—or abort a dead-end reasoning branch cleanly so failed attempt one does not pollute attempt two. At the same time, deleting Gemma-4's redundant Global K cache recovers 1,280 MiB of VRAM at 128K context for longer active sessions or larger batch sizes.

### 6.5 Modular domain specialization without catastrophic forgetting

Keeping base weights strictly read-only and hot-swapping isolated rank-32 adapters per frame (5.8 ms host-to-device on RTX 3090, exact zero-difference detach) avoids the cross-task sign interference of static weight merging, improving over TIES-Merging by +11.7 pp on STEM (86.7% vs 75.0%) and +8.9 pp on execution (71.4% vs 62.5%). Because the base trunk is never altered, teams can deploy, version, or remove domain specialists as plain files on disk—and route back to the untouched base model whenever base reasoning beats fine-tuned adapters, as on LiveCodeBench (82.5% vs 47.5%–67.5%).

| Primitive | Technical merit | Enabled system capability |
|---|---|---|
| Scoped GPU call stack + Host archive | Constant KV (29.75x fewer tokens), 4.4x–6.9x steady late decode, 12/12 exact recall | Multi-hour repo audits and coding loops on one GPU without speed decay or amnesia |
| 8-bit `Q8_0` virtual residency | 3.58x smaller snapshots, 1.83x faster switch than raw `memcpy` (0.225 ms) | Hundreds to thousands of always-warm background agents waking instantly without 37 s cold reloads |
| Monotonic CPU registers (`DECJZ`) | Exact integer caps, 0% thinking truncation, 30%–47% fewer JSON decode calls | Reasoning models running reliably under strict production latency SLAs and cost ceilings |
| Rollback Wall + doubled SWA ring | 3.07 us zero-copy GPU undo, monotonic disk/budget safety, 50% global KV cut | Safe debugging and clean-slate hypothesis retries without erasing files or cheating retry limits |
| Read-only trunk + isolated adapters | 5.8 ms per-frame swap, 99.3% zero-train routing, zero merge interference | Modular domain specialists that never degrade general reasoning and fall back cleanly to base |

---

## 7. Limitations and Negative Results

Every mechanism above has a measured limit. Stating those limits directly keeps the architecture from being applied where simpler serving wins.

1. **Short prompts under 456 tokens:** On Qwen3.5-9B, a fixed 14.25 MiB `Q8_0` snapshot uses more VRAM than holding a short flat KV cache. Short sequences should stay flat until they pass 456 tokens.
2. **Workloads that constantly re-read popped files:** Archiving popped files to host RAM cuts resting VRAM 47.1x, yet if every subsequent question targets a different archived file, reloading raw text adds +55% wall time over keeping everything resident.
3. **Warm residency versus simultaneous decoding:** On an RTX 3090, 1,093 warm parked sessions and 109 active 4K decoders are opposite ends of the same 15.63 GiB pool. Serving 1,000 tokens decoding on the exact same clock tick still requires multi-GPU memory bandwidth.
4. **Linear codebase reading without a search tool:** On 100K and 190K repositories, learned stack folding held GPU KV completely flat at 4,642 tokens, yet accuracy fell to 0% because scanning 69 files sequentially hit the 3,584-token output limit before reaching the answer. Constant KV memory does not replace `grep` or indexed search.
5. **Automated self-training on small 3B models:** We tested whether Qwen2.5-Coder-3B on a Tesla T4 could self-improve across three generations via snippet memory and 20-trace rank-32 LoRA updates under matched compute. The campaign failed its promotion gate—requiring a 3-generation survival multiplier `K_3 >= 1.0` against stock retries—returning `K_3 = 0.411`: the fine-tuned LoRA scored 7.8% versus 11.7% for clean stock retries, and our `v2core` KL-drift and regression-flip safety gate blocked promotion. Keeping weights read-only and applying deterministic serving control beat small-model weight rewrites.

---

## 8. References and Verification Receipts

### Primary Literature

1. Dijkstra, E. W. (1960). *Recursive Programming.* Numerische Mathematik, 2, 312–318.
2. Minsky, M. (1967). *Computation: Finite and Infinite Machines.* Prentice-Hall.
3. Denning, P. J. (1968). *The Working Set Model for Program Behavior.* Communications of the ACM, 11(5), 323–333.
4. Denning, P. J. (1970). *Virtual Memory.* ACM Computing Surveys, 2(3), 153–189.
5. Minsky, M. (1980). *K-Lines: A Theory of Memory.* Cognitive Science, 4(2), 117–133.
6. Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing, 568 (arXiv:2104.09864).
7. Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
8. Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* NeurIPS 2023.
9. Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., Stoica, I., & Gonzalez, J. E. (2023). *MemGPT: Towards LLMs as Operating Systems.* arXiv:2310.08560.
10. Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). *TIES-Merging: Resolving Interference When Merging Models.* NeurIPS 2023.
11. Willard, B. T., & Louf, R. (2023). *Efficient Guided Generation for Large Language Models.* arXiv:2307.09702.
12. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). *Efficient Streaming Language Models with Attention Sinks (StreamingLLM).* ICLR 2024.
13. Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., & Sheng, Y. (2024). *SGLang: Efficient Execution of Structured Language Model Programs.* NeurIPS 2024.
14. Dong, Y., Ruan, C. F., Cai, Y., Lai, R., Xu, Z., Zhao, Y., & Chen, T. (2024). *XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models.* arXiv:2411.15100.
15. Yang, S., Kautz, J., & Hatamizadeh, A. (2025). *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025.
16. Muennighoff, N., Yang, Z., Shi, W., Li, X. L., Fei-Fei, L., Hajishirzi, H., Zettlemoyer, L., Liang, P., Candès, E., & Hashimoto, T. (2025). *s1: Simple Test-Time Scaling.* EMNLP 2025 (arXiv:2501.19393).

### Verification Receipts

All 15 verbatim verification receipts (`1.77 MiB` total) and their cryptographic checksum manifest ([`PAPER_SHA256SUMS.txt` on GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/PAPER_SHA256SUMS.txt) · [Hugging Face](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/PAPER_SHA256SUMS.txt)) are published publicly on both GitHub (`phenomenon0/minsky-register-research`) and Hugging Face (`jethrovic/omen-minsky-receipts`).

| Result | Hardware & model | Public receipt links |
|---|---|---|
| 4K–128K 48-file audit sweep | RTX 3090, Qwen4-35B-A3B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/kv_sweep_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/kv_sweep_receipt.json) |
| 12/12 host-RAM recall (+55% miss cost) | RTX 3090, Qwen4-35B-A3B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/code_recall_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/code_recall_receipt.json) |
| Batched JSON schema prefill (+30.1%) | RTX 3090, Qwen4-35B-A3B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/d2_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/d2_receipt.json) |
| AIME 2025 (`n=30`, problem 26 trace) | RTX 3090, Qwen4-35B-A3B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/aime2025_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/aime2025_receipt.json) |
| 4-GPU `Q8_0` warm residency matrix | T4 / 3090 / A100, Qwen3.5-9B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cloud_matrix/CLOUD_MATRIX_VERIFICATION_REPORT.md) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cloud_matrix/CLOUD_MATRIX_VERIFICATION_REPORT.md) |
| Live `cuMemAlloc` slab scaling | RTX 3090, Qwen3.5-9B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/medium_9b_scaling_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/medium_9b_scaling_receipt.json) |
| `C=2,048` ring fix (`130,816 -> 0`) | RTX 3090, Gemma-4 26B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_gate0_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_gate0_receipt.json) |
| 3.07 us rollback & `0x7e00` NaN proof | RTX 3090, Gemma-4 26B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_e2e_qual_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/gemma4_minsky/eureka_26b_cuda_e2e_qual_receipt.json) |
| GPQA-Diamond (`n=198`) & BF16 MoE parity | A100-80G, Gemma-4 26B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/gemma4_26b_colab/colab_g4_26b_fullweight_step4a_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/gemma4_26b_colab/colab_g4_26b_fullweight_step4a_receipt.json) |
| Terminal-Bench 2.1 blind vs selective | RTX 3090, Gemma-4 26B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/gemma4_rollback_20task/ab_20task_run2_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/gemma4_rollback_20task/ab_20task_run2_receipt.json) |
| Trained stack 50K-in-4K sweep | Cloud GPU, Qwen3.5-9B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/supporting/context_cap_sweep_v3_128k_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/supporting/context_cap_sweep_v3_128k_receipt.json) |
| Zero-train `block_28` router (99.3%) | Cloud GPU, Qwen3.5-9B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/supporting/modal_frozen_router_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/supporting/modal_frozen_router_receipt.json) |
| Isolated adapters vs TIES & LiveCodeBench | Cloud GPU, Qwen3.5-9B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/supporting/modal_diamond_graph_eval_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/supporting/modal_diamond_graph_eval_receipt.json) |
| Rank-32 adapter swap & batch-8 speed | RTX 3090, Gemma-4 26B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/stage_bc/stage_b0_b1_rtx3090_receipt.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/stage_bc/stage_b0_b1_rtx3090_receipt.json) |
| 3B self-training negative result (`KILL`) | Tesla T4, Qwen2.5-Coder-3B | [GitHub](https://github.com/phenomenon0/minsky-register-research/blob/main/receipts/cross_geometry/stage_bc/stage_bc_master_summary.json) · [HF](https://huggingface.co/datasets/jethrovic/omen-minsky-receipts/blob/main/receipts/cross_geometry/stage_bc/stage_bc_master_summary.json) |
