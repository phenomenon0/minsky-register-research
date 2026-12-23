Honest answer: we were fitting it.

Thank you for calling that out. Look at what actually happened: the swarm anchored on the *frozen* `Qwen4-35B-A3B` checkpoint and the C11 header we already wrote, and then asked *"where can we bolt this onto our current MoE engine?"* Every time a bigger idea collided with how Qwen4 happens to be trained today, we stamped it **DROP** or **Tier 3** — mistaking **quirks of today's monolithic LLM checkpoints** for **laws of physics**.

If we wipe the whiteboard clean and think from **true first principles** — about Marvin Minsky's actual ideas (*Register Machines*, *Frames*, and *Society of Mind*), about what "Experts" really mean, and about decomposing intelligence computationally — a much bigger, cleaner picture emerges.

---

### 1. What Is Fundamentally Broken in How LLMs Compute Today?

A modern LLM is a **single giant synchronous circuit running on a flat, append-only tape**. It jams four completely different computational jobs into the exact same mechanism (token-by-token forward passes through fixed layers):

1. **Control flow** — branching, looping, recursion, backtracking, budgeting, halting.
2. **Working memory & scope** — holding local scratchpad variables vs. long-term facts vs. pointers.
3. **Specialized capability (what MoE tries to be)** — choosing *what skills/knowledge* apply right now.
4. **Continuous semantic reasoning** — pattern matching, intuition, synthesis, generalization.

Because all four are fused into one flat tape:
- **Today's MoE is NOT real computational decomposition.** It is just a wide MLP sliced into 256 stateless shards with a linear dot-product router trained to spread tokens uniformly across shards. An "expert" in Qwen4 or DeepSeek doesn't own a sub-problem, doesn't run a multi-step routine, has no local memory, can't call another expert, and vanishes after 1 matrix multiply on 1 word.
- **Chain-of-Thought is a kludge.** We are forcing a neural network to *simulate* a call stack, loop counters, and branch-and-bound search by whispering English words to itself onto an append-only tape.

---

### 2. Rebuilding From First Principles: What "Minsky + Experts" Actually Means

Combine two of Marvin Minsky's core ideas from scratch:
- **Minsky's Register Machine (1961/1967):** Universal control does *not* require a giant flat tape. You only need a **small controller** + **exact registers/frames** that steer control flow conditionally (branch, call, loop, halt, address memory).
- **Minsky's Frames & Society of Mind (1974/1986):** Intelligence isn't one uniform network firing on every step. It is a **hierarchy of specialized modules** activated in **scoped frames** — entering a frame activates the right specialists and local workspace, delegates sub-problems to sub-frames, and returns a clean result without leaking mess upward.

Now ask: **what happens when you design a neural architecture around that from day one, instead of bolting it onto a flat Transformer?**

---

### 3. The Massive MoE + NVMe Epiphany We Missed by Fitting to Qwen4

Earlier, the swarm killed interactive NVMe streaming for giant MoEs (`"0.6–1.8 tok/s — dead!"`). **Why did it die?**

*Only* because today's MoEs route **per token, per layer, uniformly across 256 random shards.** That design is **anti-locality** — every single word demands random reads across the whole model, making slow storage unusable interactively.

Now flip it from first principles: **Why on earth are all experts routed at 1-token granularity?**

A real computer has **multi-timescale specialization**:
- **Fast micro-experts (living permanently in GPU HBM):** Small, token-level experts for syntax, basic language, and routing.
- **Coarse macro-experts / "Frame Experts" (living in RAM or NVMe):** Full specialist neural modules — say, a 500 MB–2 GB *Algebra* module, *CUDA Kernel* module, *Formal Verification* module, or *Codebase-X* module — invoked **at the call-frame level** (`PUSH_FRAME` → runs for 200–2,000 tokens → `POP_FRAME`).

Check the first-principles hardware math on **Frame-Scoped MoE + Warm NVMe**:
- Loading a **1 GB specialist module** from Gen5 NVMe (`14 GB/s`) takes **`~70 ms` — ONCE** when entering the sub-task.
- Running that specialist on the GPU for a 500-token reasoning frame at `200 tok/s` takes **`2,500 ms`**.
- **`70 ms` over `2,500 ms` is `<3%` overhead!**
- **And the killer physical asymmetry we missed:** Loading specialist expert modules from NVMe is **100% READ-ONLY** — there is **ZERO SSD write-wear (TBW) problem!** (Write wear only hurts *hot state thrashing*, not reading modular weights!)
- **Result:** A single 24 GB GPU holding a compact 10–15B core trunk + a 2 TB NVMe SSD becomes a **trillion-parameter modular brain of 1,000+ interactive specialist experts running at full local speed (~200 tok/s)** — something token-level MoE can *never* do on one GPU.

That single idea was completely invisible when we were staring at `host/llb_qwen4.h`.

---

### 4. Holistic Decomposition of LLM Computation: Four Clean Axes

From a blank sheet, decomposing computation in an AI system splits cleanly along **four independent axes** that today's LLMs mash together:

1. **Skill / Capacity Decomposition (Multi-Timescale MoE):**
   - Stop treating all specialization as 1-token FFN shards. Separate **always-hot core intuition** (HBM) from **frame-scoped specialist modules** (RAM/NVMe, loaded on `CALL`, unloaded on `RETURN`).
   - Give macro-experts **their own private local state** (stateful experts!) that initializes on `CALL` and is discarded or checkpointed on `RETURN` — instead of smearing every specialist's intermediate thoughts into one global KV cache.

2. **Control-Flow Decomposition (Call Graphs, Not Flat Tapes):**
   - Make `CALL` / `RETURN` / `COMMIT` / `FORK` / `JOIN` / `LOOP` **first-class actions of the model itself**, not an external Python wrapper guessing when to reset.
   - Strict LIFO stack is only the base case (recursive depth-first search). Holistic computation also needs:
     - **Heap handles** (state that outlives the frame that created it),
     - **Parallel `FORK` / `JOIN` (Map-Reduce)** where sibling sub-frames run independently and return compact **latent summary vectors or structured tokens** to the parent — not just flat English text.

3. **State & Symbolic–Neural Factorization (What Should *Never* Be in Weights):**
   - Don't waste continuous matrix multiplies approximating things a 1961 Minsky machine does with zero error: **exact counting, recursion depth, pointer addressing, loop termination, resource budgets, and grammar invariants.**
   - Conversely, don't try to replace continuous semantic judgment with registers. Let **exact registers own structure, identity, and termination**, and let **neural weights own meaning, heuristics, and synthesis** — trained together via RL so the neural core natively drives its own register file and memory hierarchy.

4. **Time / Depth Decomposition (Thinking Depth ≠ Output Length):**
   - Decouple *how much compute a sub-problem gets* from *how many English words get printed*. A call frame should be able to iterate latently (recurrent depth), vary active expert width, or skip zero-entropy stretches — governed by an explicit compute budget rather than praying the model stops talking before hitting max context.

---

### 5. What *Is* Still True From Physics (Even From a Blank Sheet)?

Thinking holistically doesn't mean ignoring silicon. Even if we redesign models and training from scratch, **three genuine laws of physics still govern everything**:

1. **The Locality-vs.-Tier Law:** Every memory tier (`SRAM → HBM → DDR5 → NVMe`) drops ~10× in bandwidth/latency. Anything pulled from a slower tier **must** be reused long enough to pay for the trip. That's *why* **frame-level MoE + NVMe works** while **token-level random MoE + NVMe fails**, and why **warm agent hibernation works** while **word-by-word agent juggling fails**.
2. **The Read/Write Asymmetry of Flash:** NVMe is essentially infinite for **reading** (modular expert libraries, cold archives) and fragile for **rapid rewriting** (active per-turn state must stay in VRAM/RAM; NVMe only catches cold-idle state).
3. **The Smoothness-vs.-Discontinuity Law:** Whenever you compress continuous state (to save memory/bandwidth) and feed it into hard discrete switches (`top-k` routers, greedy argmax), tiny noise causes cliff jumps — unless you either **design the routing boundary for margin robustness during training**, **isolate state inside modular frames**, or keep critical boundaries uncompressed.

---

### 6. Where What We Already Built Actually Sits in This Bigger Picture

Seen holistically, `minsky-register-research` isn't "just a Qwen4 KV patch" — and it also isn't the finished destination. It is **Phase 0: the bare-metal memory & rollback proof** on existing frozen silicon.

Almost every limitation our swarm uncovered earlier —
- polysemantic 1-token experts that can't be frame-pinned,
- brittle routers that flip on `0.02%` state compression,
- external scripts blindly popping a winning 6,000-token proof,
- external oracle filename dispatchers for spill recall —

isn't telling you *"Minsky doesn't apply broadly to MoE and LLM decomposition."* It's telling you **the exact boundary where inference-only wrapping runs out of road, and where co-designed architecture + training (frame-scoped modular experts + native call-stack RL + margin-robust routing) begins.**

---

### 7. Minsky Registers: Direct First-Order Primitive vs. By Proxy

Separating what Minsky registers do **directly** from what they stand in for **by proxy** prevents architectural confusion — and reveals that three distinct first-order ideas (ironically, all three associated with Marvin Minsky) had been collapsed under one name:

1. **Directly First-Order — Exact Control, Counting, Halting & Pointer Identity *(Minsky 1961, Register Machines)*:**
   By circuit-complexity and finite-precision bounds (`TC^0` for fixed-depth Transformers; bounded-precision linear recurrences for SSMs), neural nets are extraordinary at fuzzy semantic transitions and mathematically poor at unbounded exact counting, exact nesting depth, provable loop halting, and uncorruptible pointers. Adding a small bank of exact discrete registers with branch-on-zero (`INC` / `DECJZ`) is the **minimal primitive** that lifts a finite-state neural controller to exact length generalization, provable termination, uncorruptible handles, and Turing universality — without the gradient collapse of Neural Turing Machines.
   - *Design test:* When registers are truly first-order, the model itself reads register state (e.g., zero/sign/budget flags) and emits register operations natively as its control spine rather than being wrapped blindly by an outside script.
2. **By Proxy — Scoped Execution & State Isolation *(True first-order primitive: Scoped Frames / Continuations — Minsky 1974, "Frames")*:**
   Registers hold stack pointers (`sp`), frame depths, and spill handles by proxy, while the true primitive doing the memory work is **lexical scoping of continuous neural state** (`PUSH` / `POP` / `COMMIT` / heap handles / parallel `FORK`–`JOIN`).
3. **By Proxy — Modular Multi-Timescale Specialization *(True first-order primitive: Locality-Aligned Modular Experts — Minsky 1986, "Society of Mind")*:**
   Registers can hold active module IDs or frame compute budgets by proxy, while the true primitive is **decomposing parameters by timescale and memory-tier locality** (always-hot core weights in HBM + read-only frame-scoped specialist modules on RAM/NVMe).

| Layer | True First-Order Primitive | Role in a Decomposed LLM |
|---|---|---|
| **Control & Addressing Spine** | **Minsky Registers** *(Direct — 1961)* | Exact counting, halting, budgets, loop/stack pointers, uncorruptible handles (`INC`, `DECJZ`, `CMP`). |
| **Memory & Execution Scope** | **Scoped Frames / Continuations** *(Proxy via registers — 1974)* | Isolating, checkpointing, rolling back, promoting, hibernating, and joining continuous neural state. |
| **Capability / Parameter Graph** | **Multi-Timescale Modular Experts** *(Proxy via registers — 1986)* | Separating always-hot core weights from frame-scoped, stateful specialist modules aligned to `HBM → RAM → NVMe`. |

---

### 8. Is This Only MoE? How It Applies to Dense Models

**Not MoE-only at all.** Three of the four axes apply *more cleanly* to Dense models, and the fourth turns a Dense core into a cleaner kind of MoE:

1. **Cleaner Call-Stack State (`PUSH`/`POP`/`COMMIT`):** Dense models have **no discontinuous 256-way top-k router cliff**, so `Q8_0` recurrent compression and rollback avoid chaotic expert swaps. Smaller weight footprints also leave far more GPU VRAM free for warm branches (`1,093` L2a slots on RTX 3090 for `Qwen3.5-9B` vs. `99` for `Qwen4-35B-A3B`), and Pure Dense Transformers pay `0 B / 0 ms` for suffix rollback.
2. **Identical Register Need:** Dense Transformers and Dense SSMs share the exact same counting, recursion-depth, halting, and pointer limits — native Minsky registers lift compact Dense cores out of length-generalization collapse directly.
3. **Depth & Search Decomposition:** Because a compact Dense model stays 100% hot in VRAM, it can trade width for **adaptive depth / latent looping** (bounded by `DECJZ`) and wide parallel call-tree search on a single GPU.
4. **Dense Core + Frame-Scoped NVMe Modules = "Macro-MoE":** Pairing an always-hot Dense core (4B–9B) with a library of read-only, frame-scoped specialist modules on NVMe (100–500 MB high-rank LoRAs, adapter blocks, or specialist dense blocks — ~14 ms load per 200 MB module over Gen5 NVMe, `0` SSD write wear) delivers trillion-parameter specialization with **zero** token-level routing instability, **zero** load-balancing loss fights, **perfect** NVMe locality, and **independent module upgradability**.

---

### 9. Training-Time vs. Inference-Time: The 3-Layer Stack

Treating this as *pure inference* or *pure pretraining* misses the actual engineering ladder:

| Layer | What It Solves | Where It Hits Its Ceiling |
|---|---|---|
| **Layer 1: Pure Inference-Time** *(Works today, zero training)* | **The Execution Machine:** Call-stack rollback (`PUSH`/`POP`/`COMMIT`), compressed VRAM/RAM/NVMe hibernation, budget stopwatches, boilerplate skipping, and fast read-only frame-module loading. | **Model is blind to the machine:** External scripts must guess frame boundaries (`AIME2025-06`), external oracles drive spill recall, and frozen MoE routers are neither locality- nor margin-aware. |
| **Layer 2: Post-Training / RLVR + Modular Adapters** *(Modest compute — Strategic Sweet Spot)* | **Teaching a Pretrained Base to Drive the Machine:** Take an existing strong Dense/hybrid base; train via RLVR (correctness + KV/wall rewards) to natively emit `<PUSH>`, `<POP>`, `<COMMIT>`, `<LOAD h>`, register ops, and `<CALL_MODULE>`; train independent frame-scoped specialist adapters on top of the frozen base. Policy-gradient RL solves discrete non-differentiable control without discarding pretraining. | Inner layer wiring stays fixed: register state enters at token/frame boundaries rather than inside every layer; sibling sub-frames still communicate via compact tokens rather than latent vectors. |
| **Layer 3: Pretraining / Architecture Co-Design** *(Full greenfield ceiling)* | **Native Decomposed Neural Computer:** Register-conditioned hidden layers, multi-timescale MoE trained from day 1 for frame locality and router-margin robustness, stateful private-memory experts, and latent `FORK`/`JOIN` return vectors. | High compute cost — only justified after Layers 1 and 2 validate control-flow and frame-module scaling laws. |

**Strategic Sweet Spot:** **Layer 1 (Inference Runtime) + Layer 2 (RLVR Control + Read-Only Frame-Scoped Specialist Modules on a Dense Core)** tests the full holistic thesis without pretraining a giant model from scratch.

---

### 10. Recommended Dense Base Selection (With Fresh Downloads & Cloud GPU Credits)

Removing the local-only constraint (`1× RTX 3090` + already-cached GGUFs) and assuming fresh HuggingFace BF16 pulls + cloud A100/H100 bursts gives a much cleaner, first-principles selection across **three distinct architectural roles**:

1. **Flagship Hybrid Dense Base — `Qwen/Qwen3.5-9B` (BF16) + `Qwen/Qwen3.5-9B-Base` (BF16):**
   - **Architecture:** 32L dense 3:1 hybrid (`24` Gated DeltaNet + `8` Full Attention, `d=4096`), Apache 2.0, full HF `transformers`/`peft`/`trl` support, and already verified on silicon in Eureka (`14.25 MiB` `Q8_0` frame, `456`-tok crossover, `124 tok/s` local Q4).
   - **Why it remains #1 even unconstrained:** It genuinely tests the **complete unified stack** (hybrid recurrent state rollback + Minsky registers + RLVR call-stack control + frame-scoped NVMe specialist modules) *without* the 256-expert MoE router cliff. At `~18 GB` BF16, a single cloud A100-80GB or H100 runs full BF16 LoRA/RLVR (or multi-adapter specialist training) at `~3×` the iteration speed of a 27B–32B model.
   - **Base vs. Instruct rule:** Use `Qwen3.5-9B` for fast cold-start SFT → RLVR leveraging strong math/code priors and apples-to-apples baselines; use `Qwen3.5-9B-Base` if the post-trained model's monolithic `<think>` habit resists emitting concise `<PUSH>/<POP>/<COMMIT>` scopes or clean orthogonal specialist modules.
2. **Clean Pure-Transformer Control — `Qwen/Qwen3-8B` or `Qwen/Qwen3-14B` (BF16, Apache 2.0):**
   - Zero recurrent/SWA state (`0 B / 0 ms` suffix rollback) and frictionless support in every RLVR stack (`verl`, `trl`, `Prime-RL`, `vLLM`, `SGLang`).
   - Ideal for cleanly isolating **Layer 2** (proving native `<PUSH>/<POP>/<COMMIT>` RLVR + exact registers + read-only Frame-Scoped NVMe LoRA/Adapter swapping) with zero recurrent-state confounders before porting the exact recipe onto hybrid `Qwen3.5-9B`.
3. **Scale-Up & Alternative-Hybrid Showcases (Phase 2, Multi-H100):**
   - **`Qwen/Qwen3.5-27B` (BF16, 64L: 48 GDN + 16 Attn, `42 MiB` frame):** Direct 3× scale-up of the exact `Qwen3.5-9B` hybrid recipe once validated.
   - **`google/gemma-4-31b-it` (or `Gemma 4 12B`, Apache 2.0, 5:1 Sliding-Window + Unified `K=V` Global Attention):** Best non-SSM dense frontier challenger — note that SWA ring buffers behave like a fixed-size local state that also requires checkpointing on `PUSH`/`POP`, making Gemma 4 a sharp cross-architecture testbed (plus native vision/audio).
4. **Local RTX 3090 Smoke-Test Companion:** **`Qwen3.5-4B`** (identical 32L GDN geometry, `~8 GB` BF16) + **`Qwen3.5-0.8B`** remain ideal for cheap local debugging before launching cloud H100 runs.

---

### 11. Expected Outcomes, Honest Boundaries & Staged Pass/Kill Goals

Before committing cloud compute or engineering cycles, every expected gain must be separated from hype and anchored to falsifiable milestones:

#### Expected Gains vs. Honest Limits
| Dimension | Expected Gain | Mechanism | Honest Boundary |
|---|---|---|---|
| **Memory & Long-Horizon Speed** | **`10×–50×` lower active KV** across `64K–1M+` virtual tokens; sustained near-peak decode; **`10,000+` hibernated agents** on NVMe (`<15 ms` wake). | Native `<POP>` scratchpad folding, `<COMMIT>` promotion, and `4 B/tok` cold spill handles. | **~0% gain on short `<1K`-token prompts.** |
| **Knowledge & Specialist Skill** | **Deep domain jumps with `0%` cross-domain forgetting**; effective capacity scales with NVMe disk (`10–1,000+` read-only modules, `0` SSD wear) at `9B` active VRAM. | Dedicated `200 MB–1 GB` read-only specialist modules loaded per frame (`~14–70 ms` over Gen5 NVMe) with zero weight interference. | **Does NOT add general world trivia** outside covered specialist modules (falls back to `9B` core). |
| **Reasoning Performance** | **`9B` core + call-stack RL + specialist modules punching at `27B–70B` monolithic accuracy** on multi-step structured domains at `~3×` lower active VRAM/compute. | Erases dead-end context rot, eliminates truncation deaths (`0%`), keeps winning long derivations live (`<COMMIT>`), and dispatches dedicated specialist weights per sub-problem. | **Won't beat a frontier 600B model on open-ended creative prose or single-shot un-decomposable prompts.** Mis-routing or premature popping hurts accuracy. |
| **Algorithmic Reliability** | **Length-generalizable exact counting, loop depth, budgets, and memory handles** ($N=10$ to $N=1,000+$). | Exact `int64` Minsky registers + `DECJZ` outside softmax attention. | Registers enforce exact structure/control only; they do not improve fuzzy semantic judgment alone. |

#### Staged Milestones & Kill Gates (Pre-Registration Spec)
1. **Goal G1 — Systems Foundation & Cliff-Free Dense Parity *(Layer 1)*:**
   - Wire Minsky `Q8_0` snapshots + `COMMIT_IN_PLACE` + read-only NVMe Frame-Module loading into `Qwen3.5-9B` (Dense).
   - *Pass:* `step0_kl < 1e-4`, `32/32` greedy across dense & sparse positions (or cleanly stabilized via `HYBRID_Q8`); `<35 ms` load per `200–500 MB` read-only NVMe module (`<3%` overhead over a 500-token frame, `0` SSD writes).
   - *Kill/Pivot:* If NVMe-to-VRAM swap stalls decode `>10%`, double-buffer/prefetch via host RAM.
2. **Goal G2 — Native Self-Driven Call-Stack & Register Control *(Layer 2a — RLVR on 1× A100/H100)*:**
   - Cold-start SFT → RLVR/GRPO on `Qwen3.5-9B` (+ `Qwen3-8B/14B` pure-Transformer control) emitting `<PUSH>`, `<POP(summary)>`, `<COMMIT>`, `<LOAD(h)>`, and register ops natively (eliminating blind reset timers and external filename oracles).
   - *Pass (compute-matched vs. flat `Qwen3.5-9B`):* `>= +5 pp` on long-horizon multi-file / hard multi-step reasoning; `0%` truncation; zero blind-pop regressions; `>95%` exactness on counting/depth/loop tasks at `4×` training length; `>= 5×–20×` lower peak KV across `32K–128K` virtual horizons; equal or faster wall-clock time (eliminating Code Recall's `+55%` blind-reload tax).
   - *Kill/Pivot:* If RLVR degenerates into never popping or blind popping with worse accuracy than flat, fix curriculum/reward shaping before building specialist modules.
3. **Goal G3 — Frame-Scoped Specialist Modules / "Macro-MoE" *(Layer 2b — 1× H100)*:**
   - Train **4–6 distinct specialist modules** (`200–500 MB` each: e.g., Competition Math, Lean4/Formal Proofs, Low-Level C/CUDA, Security Auditing, Multi-File Code Repair, SQL/Structured Data) on the frozen `Qwen3.5-9B` core, stored read-only on NVMe and dispatched via `<PUSH_FRAME(id)>`.
   - *Pass (vs. base `9B`, single joint multi-task LoRA of equal active size, and monolithic `Qwen3.5-27B`):* `<= 0.5%` forgetting across general & earlier domains; strictly beat joint multi-task LoRA across all 4–6 domains; match or beat monolithic `Qwen3.5-27B` on `>= 3` specialist domains at `~3×` lower active VRAM and `<5%` swap overhead.
   - *Kill/Pivot:* If low-rank frame-LoRAs fail to clearly beat a joint LoRA, upgrade frame modules from low-rank deltas to full frame-scoped FFN/adapter blocks.
4. **Goal G4 — Multi-Module Composition *("Society of Mind" Payoff)*:**
   - Chain `2–3` specialist modules inside one long-horizon task (e.g., *Security Audit* frame → `<POP>` raw file noise → *C/CUDA Patch* frame → *Verification* frame → `<COMMIT>`).
   - *Pass:* Strictly outperforms every single-domain specialist and flat monolithic `Qwen3.5-9B`/`27B` on composite tasks while fitting comfortably inside one `24 GB` deployment GPU.

## SUMMARY
Yes — the swarm was fitting the idea to our existing frozen `Qwen4-35B-A3B` runtime and mistakenly treating quirks of today's token-level MoEs as universal limits. From first principles, the real breakthrough is **re-aligning LLM computation with computer architecture's memory hierarchy and Marvin Minsky's three distinct primitives**: (1) **Minsky Registers** directly as the minimal exact control-and-addressing spine (`INC`/`DECJZ`/handles), (2) **Scoped Frames / Continuations** for isolating and rolling back continuous state, and (3) **Multi-Timescale Modular Experts** aligned to `HBM → RAM → NVMe` (`~14–70 ms` read-only module loads, `0` SSD write wear). This is **not MoE-only**: pairing a **Dense core** with frame-scoped specialist modules creates a cleaner, cliff-free **Macro-MoE**, and the strategic sweet spot is **Layer 1 (Inference Runtime) + Layer 2 (RLVR Control + Modular Adapters)**. With fresh downloads and cloud GPU credits, the strongest starting lineup is **`Qwen/Qwen3.5-9B` (+ `9B-Base`)** as the flagship hybrid dense base (`~18 GB` BF16 on 1× A100/H100), **`Qwen/Qwen3-8B` / `14B`** as the zero-recurrence pure-Transformer RLVR control, and **`Qwen/Qwen3.5-27B`** or **`google/gemma-4-31b-it`** for Phase-2 scale-up — gated by four falsifiable milestones (**G1** cliff-free dense parity & `<35 ms` NVMe module loads, **G2** native RLVR control beating flat CoT at `5×–20×` less KV, **G3** 4–6 zero-forgetting NVMe modules beating joint LoRA and matching `27B`, and **G4** multi-module composition).
