# The Minsky Modular Mind — First-Principles Architectural Vision

*A plain-English blueprint for turning a single GPU and an NVMe drive into a modular, self-verifying, continually learning intelligence.*

---

## 1. The Core Problem With Today's AI

A modern large language model is built like a **giant monolithic circuit reading a single endless scroll of paper**. Everything intelligence does is crammed into one mechanism:

- **Thinking and guessing** (continuous intuition)
- **Control and bookkeeping** (counting, tracking where you are, retrying when wrong)
- **Working memory** (everything you've read or tried so far, piled up forever)
- **Deep specialized knowledge** (math, systems engineering, chemistry, your personal projects)

Because all four live on the same flat scroll and inside the same giant block of frozen weights:
1. **Mistakes poison the mind forever.** If the model makes a wrong assumption on line 40, that garbage sits in its memory for the rest of the conversation.
2. **Context rots as it grows.** Reading a large codebase or long history slows the model down and blurs what actually matters.
3. **Scaling knowledge breaks locality.** Today's Mixture-of-Experts models scatter tiny shards randomly across every single word, so you can't keep specialists on fast SSD storage without grinding to a halt.
4. **Knowledge is frozen in concrete.** The model forgets your project the second the chat window closes, yet you can't easily teach it your world without risking damage to everything else it already knows.

---

## 2. The First-Principles Rebuild: Six Simple Ideas That Lock Together

Instead of making one giant flat scroll bigger, we separate intelligence into **six clean, physical building blocks** modeled directly on Marvin Minsky's *Register Machines*, *Frames*, *K-Lines*, and *Society of Mind*—and aligned with how real computer hardware works.

### Idea 1 — One Compact "Executive Core" Always Awake in Fast Memory
A single, capable core model lives permanently in GPU memory. Its job is **not** to memorize every niche field, every library, or your private files. Its job is **general fluid thought**: understanding your intent, breaking hard problems into clean sub-problems, steering the workspace, and combining answers from specialists.

### Idea 2 — Scoped Working Frames With True "Undo" (Exact Rollback)
Instead of writing onto an append-only scroll forever, the core thinks inside **bounded frames**—like opening a clean scratchpad for a sub-task and throwing the messy scratchpad away once you have the answer:
- **Open a frame (`PUSH`):** Snapshot the exact mental state of the core in a tiny compressed footprint (`~17–50 MB`).
- **Work cleanly inside it:** Read pages, explore a hypothesis, write code, or run a proof attempt.
- **Keep only the distilled truth (`POP`):** When finished—or when an attempt hits a dead end—**physically rewind the model's memory back to the snapshot**, erasing all the messy intermediate chatter and keeping only a crisp, compact result or lesson.
- **Keep exact pages on tap (`LOAD`):** Raw files and notes live safely in cheap host RAM, pulled back verbatim only when an exact quote or line of code is actually needed.

Because working memory stays small and spotless, a single machine can hold **hundreds of warm, paused minds simultaneously** instead of choking on one giant conversation.

### Idea 3 — Verified Search Instead of Blind Monologue
True rollback turns **verification** into raw intelligence. Instead of hoping a single stream of thought gets a hard problem right on the first try:
1. The model opens a frame, derives an answer or program, and tests it against reality (a compiler, unit tests, a math assertion script, a simulator, or a formal proof checker).
2. If the test passes, the frame commits.
3. If the test fails, the model **does not argue with its own broken attempt**—it physically erases the entire failed thought process, injects only the one-line error diagnosis into a clean slate, and tries a fresh path.

The result is deep, self-correcting reasoning without ever cluttering or poisoning working memory.

### Idea 4 — Universal, Architecture-Agnostic "Side-Brain" Specialists on Read-Only NVMe
Deep domain knowledge should **not** live as scattered per-word shards, nor as tiny linear steering patches that run out of room, nor as invasive surgery tied to one specific neural architecture.

Instead, every specialist is a **self-contained, parallel nonlinear module** that plugs cleanly alongside the core's main thought stream (adding fresh, private, non-interfering knowledge neurons in parallel without touching the core's internal wiring):
- **Architecture-agnostic:** It doesn't care whether the core underneath uses Attention, DeltaNet, Mamba, or a future architecture—it simply reads the core's thought stream and adds its specialized insight back into it.
- **One clean size dial:** The exact same module format scales smoothly from a tiny **`50 MB` personal/project specialist** all the way up to a **`1–2 GB` deep PhD-level domain specialist**.
- **Read-only NVMe physics:** Because a specialist is loaded **once** for a multi-second sub-task (not swapped randomly on every single word), streaming a specialist from NVMe takes milliseconds (`< 3%` overhead) with **zero SSD write wear**.
- **Zero forgetting, infinite growth:** Adding Specialist #501 never alters a single weight of Specialists #1 through #500. You can even snap **two specialists in at once**—for example, a *General Code Specialist* in Slot 1 plus *Your Private Codebase Specialist* in Slot 2.

### Idea 5 — Free "Latent-Trajectory" K-Lines (No Prompt Lists, No External Search Database)
How does a mind with hundreds or thousands of specialists know which one to wake up—without stuffing a giant menu into the prompt or maintaining an external database?

**It gets it for free from its own thoughts:**
- **The prompt is a starting coordinate.** The moment the core finishes reading your request, its internal hidden state already lands in a specific region of "thought-space."
- **Every generated word refines that coordinate.** As the core starts thinking through the problem, its internal position moves smoothly and sharpens onto the exact sub-problem.
- **A tiny resident map (`~5 MB` for 10,000 specialists):** Every specialist owns a small signature coordinate (its *K-Line*—simply the average place in thought-space where its expertise lives). Checking all 10,000 specialists takes **microseconds** inside the normal forward pass.
- **Speculative prefetch + calm latching:** From the initial prompt coordinate, the top few likely specialists start quietly pre-loading from NVMe in the background while the core plans. Nothing swaps prematurely on an ambiguous request; the moment the trajectory settles cleanly into one specialist's region, it latches in with virtually zero pause—and a stability guard (*hysteresis*) prevents noisy words from ever causing rapid back-and-forth swapping.
- **Instant plug-and-play:** Creating a brand-new specialist requires **zero router retraining**—just drop its single signature coordinate into the `5 MB` map, and the mind automatically discovers, prefetches, and activates it.

### Idea 6 — Living Memory: On-The-Fly Session & Personal Specialists (Not Frozen Knowledge)
Real intelligence doesn't stop learning the day training ends. Because our specialists are small, isolated, plug-in modules discovered automatically by the K-Line map, learning happens smoothly across **three natural timescales**:

1. **Seconds — Zero-Training "Warm Mind" Snapshot:**
   Read a new project, folder, or long conversation once and freeze the core's fast recurrent state plus its spill pages into a tiny `~50 MB` session file. Reopen that project next week and resume instantly in milliseconds—no re-reading, no training.
2. **Minutes — On-The-Fly Session or Project Specialist:**
   When a project, private codebase, or personal workflow matters beyond one chat, the core reads it once and **distills that context into a tiny private side-brain (`~40–85 MB`)** so the model now *knows* your APIs, rules, and style natively—spending **zero prompt tokens** to re-explain them on future turns, isolated cleanly in Slot 2 like a Git branch you can version or delete anytime. *(Longer-term, a pretrained hypernetwork can even synthesize that micro-specialist in under half a second with no gradient steps at all.)*
3. **Overnight — Sleep-Time Consolidation (With a Strict Truth Filter):**
   While you work during the day, the system quietly saves **only verified wins and explicit corrections**—code that passed tests after backtracking, edits you accepted, and rules you corrected—never raw unverified chatter. Overnight, those verified lessons consolidate into your persistent personal specialist so the system genuinely improves from experience without ever poisoning itself.

---

## 3. What Using This System Actually Looks Like

Imagine sitting down at a single workstation (one strong GPU + a fast NVMe drive):

1. You open a hard bug in a large private codebase you haven't touched in two weeks.
2. In **4 milliseconds**, the system wakes up your paused **Warm Mind** for that repo (zero re-reading of 150,000 tokens).
3. As the core reads your question and thinks for ten tokens, its **Latent-Trajectory K-Line** silently drifts into the intersection of *Systems Debugging* and *Your Private Repo*—pre-loading the frozen **Systems Specialist** into Slot 1 and your personal **Repo Side-Brain** into Slot 2 with zero perceptible stall.
4. It opens a clean **Frame**, proposes a fix, and runs the test suite. Test #4 fails.
5. Instead of spiraling into a confused 10,000-token apology loop, it **physically rewinds its memory** to before the failed attempt, keeps only the crisp 1-line assertion failure, explores a clean alternative, passes every test, and commits the patch.
6. That verified fix—and any preference correction you give it—quietly queues for **overnight consolidation** so tomorrow's specialist already knows the invariant by heart.

---

## 4. What Changes From Today's AI Paradigm

| Dimension | Today's Monolithic LLM | The Minsky Modular Mind |
|---|---|---|
| **Working Memory** | Endless append-only scroll; rots with length | Bounded frames with exact rollback & RAM spill pages |
| **Error Recovery** | Broken thoughts stay in context and poison retries | Failed branches physically erased; only 1-line lesson kept |
| **Knowledge Capacity** | All weights squeezed into GPU VRAM (or random per-word MoE shards) | Compact hot Executive Core + read-only NVMe library of nonlinear side-brains (`0 B` SSD writes) |
| **Specialist Dispatch** | Prompt menus or random per-token routers | Free continuous latent-trajectory K-Lines (`5 MB` map, speculative prefetch, hysteresis, zero-retrain plug-in) |
| **Personalization & Learning** | Frozen weights + expensive repetitive prompting | 3-timescale living memory: instant warm snapshots, 5-minute on-the-fly repo/session side-brains, verified overnight consolidation |
| **Adding a New Skill** | Retrain or risk catastrophic forgetting | Plug in one read-only module + append one coordinate row (`0` interference with existing skills) |

---

## 5. Future Horizon: The "Zero-Trivia" Cognitive Kernel (Shrinking the Core Itself)

Even a compact `9B` model (`Qwen3.5-9B`) spends **~76% of its weights on memorized trivia and giant multilingual vocabulary** rather than fluid reasoning:

```text
  Qwen3.5-9B (~9.0B total)
  ├── 4.8B (54%)  Fat Static FFNs        ──► Memorized world trivia (offload to NVMe Side-Brains)
  ├── 2.0B (22%)  248K Multilingual Vocab ──► 100+ languages (shrink/tie to ~0.3B core vocab)
  └── 2.1B (24%)  Attention + GDN Spine  ──► Pure working desk & sequence reasoning (KEEP)
```

Once knowledge lives in **NVMe Nonlinear Side-Brains** and exact control lives in a **0-parameter Symbolic Kernel** (registers, call stack, rollback, budgets, hysteresis), the hot neural center splits cleanly from fat monoliths into three clear sizing targets:

| Core Design | Size | VRAM (INT4) | Role | Verdict |
|---|---|---|---|---|
| **Off-the-Shelf Fast Spine (`Qwen3.5-9B`)** | `9B` (`d=4096`) | `~5 GB` | Proven consumer-GPU working desk | Ideal for proving the full stack today |
| **Off-the-Shelf High-Ceiling Spine (`Qwen3.5-27B`)** | `27B` (`d=5120`) | `~15 GB` | Frontier reasoning ceiling (matches `35B–120B` reasoning) | Strongest existing trunk before scaling Side-Brains |
| **Custom "Zero-Trivia" Cognitive Kernel (Future)** | **`~2B – 4B`** (`d=4096`, slim `1×` logic FFN, tied `64K` vocab) | **`~1–2 GB`** | Pure fluid logic, syntax, decomposition & K-Line steering (*zero* encyclopedic trivia) | **True first-principles ideal** — `300–500 tok/s` on laptop GPUs, leaving VRAM wide open for Side-Brains & hundreds of warm minds |

*(Hard physics floor: cutting below `~1B` / $d < 2048$ starves the working desk of enough residual width to hold multiple nested concepts or compose two Side-Brains cleanly. Alternative ultra-tiny option: a `1B–3B` neural switchboard + Symbolic Kernel that swaps whole standalone `9B` INT4 specialist models at `~320 ms` per frame.)*

---

## 6. Future Research Paths (Runtime Strategy Synthesis)

*Incorporated from the December 17, 2026 strategy review (`Minsky-Runtime-Strategy.docx`) and our empirical RTX 3090 `LoRA vs. SwiGLU` A/B receipt (`95.0%` vs `2.5%` unseen entity recall — keeping `Linear LoRA` + frame-entry `W += BA` merge as the active specialist format today while keeping nonlinear side-brains as a future initialized/pretrained path):*

1. **Core + Specialist Complementarity & Discriminative Selection:**
   - Even where Stock and Specialist tie on headline accuracy (`MATH-500: 27/40 vs 27/40`), they solve *different* problems (union coverage `30/40`; on `MMLU-Pro STEM`, `31/40` / `35/40` → `38/40` union).
   - Instead of treating specialists as replacements, run the core and specialist as complementary frames and pair them with a **discriminative verifier** ("write the minimal test or check that separates Branch A from Branch B").
2. **Two-Tier Checkpointing — Early Pre-Question Forks vs. Late Post-Question Retries:**
   - Rewinding to the end of a prompt only enables local retries inside an already-locked recurrent framing (explaining why `13/14` AIME 2025 misses had zero correct branches).
   - Maintain an **early checkpoint** after stable repo/system context (*before* the question) so parallel branches can read the question through genuinely distinct methods (e.g., *construct feasible solution* vs *prove lower bound* vs *find counterexample*), alongside a **late checkpoint** after the question for `0.22 ms` cheap local debugging.
   - *Next post-Crown study:* Equal-cost 4-way comparison of plain resampling vs post-question cue vs pre-question method cue vs routed specialist before training any counterfactual RL controller.
3. **Expert-Batched Warm Scheduling ("Bring the Work to the Loaded Expert"):**
   - Keep `100–1,000+` paused investigations warm as `14.25 MiB` Q8 frames sharing common prefixes, group ready frames by needed specialist, merge `W += BA` **once**, serve the batch at native zero-wrapper decode speed (`42.4 tok/s`), unmerge `W -= BA`, and wake the waiting parents.
4. **Three-Lifetime State Separation & External Truth Maintenance (TMS):**
   - Separate state strictly into: **(a) Working Frame** (KV + recurrent state — *rewindable*), **(b) Evidence Graph** (observations, version pins, tests, and claim dependencies stored *outside* the model — mark downstream conclusions stale when an assumption changes), and **(c) Action History** (compute spent, approvals, external side-effects — *append-only, never rewound*).
   - Always checkpoint *before* injecting uncertain facts or diagnoses.
5. **Verifier-Rich Proving Grounds & Differentiated Showcase:**
   - Use **Effortless Eureka** (compilers, test suites, kernel benchmarks, Lean 4 proofs) as the immediate verifier-rich proving ground for counterfactual branching and method-recall K-Lines.
   - Long-term differentiated showcase: provenance-bound offline counterfactual replay (`W-SHARD + Cowrie + Minsky`) for robotics failure diagnosis and air-gapped/on-prem engineering runners.
6. **Layer 2b — Reversible specialists with PTE-Tuning** (proposed 2026-12-18)
   - **Question.** Can a K-Line select a small map of weight swaps for a single frame, then return to the parent without changing the base weights? Keep LoRA as the baseline. Our [BF16 merge and unmerge test](../experiments/layer2c_crown_thinking/receipts/merge_and_chunk_4b_3090_receipt.json) failed to reproduce the original token sequence.
   - **CPU reference.** Reproduce [Alexey Fateev’s PTE-Tuning](https://github.com/alesha-pro/weird-silicon/tree/main/02-pte-tuning) on Qwen3-8B BF16. It learns which read-only `gate_proj` pages to swap. The [published measurements](https://github.com/alesha-pro/weird-silicon/blob/main/02-pte-tuning/metrics.json) used 4 KiB Linux pages and found a 2 MiB minimum CUDA mapping on the RTX 3090. Check the remapped output against an explicit copy of the same permutation.
   - **GPU experiment.** Prototype a CUDA kernel that looks up weight blocks through the swap map. Bind the map identity to the frame. Exercise `base → A → B → A → base` with nested `PUSH` and `POP`. Check the base checksum and compare each resumed parent’s logits and continuation with an uninterrupted control. Restore the matching KV and recurrent state on hybrid models.
   - **Decision.** Preregister tolerances before running. Compare stock, random swaps, learned swaps and LoRA on the same layers and held-out prompts. Score SQL/JSON and Style-Math separately from unseen API recall and composition. Report task accuracy alongside loss, general perplexity drift, adapter bytes, peak VRAM, switch latency and end-to-end frame time. Advance only for workloads where the storage or latency gain survives the quality and rollback checks.


7. **Artificial Analysis v5.1 evaluation readiness** (2026-12-18)
   - [December 19 results](../experiments/aa_v5_elite/recovery/REPORT.md) cover the public factual sample, V1 control, V3 and stock. Keep the base as default. Qualify the [action training data](../experiments/aa_v5_elite/recovery/TRAINING_DECISION.md) with independent replay before training.
   - Keep the v5.0.2 regression study frozen. [Track the nine v5.1 evaluations](AA_V51_READINESS.md), protect held-out data, and qualify the endpoint with unrelated fixtures before requesting a full evaluation.
   - [Track the headline gap and the 9B peer objective](AA_HEADLINE_GAP.md). Compare real terminal workflows against the larger Qwens before considering a larger base. Recompute priorities when AA changes its suite.
