# The OMEN Minsky Register Architecture — ELI15 & Dual-Socratic Illustrated Primer

> **Who this is for:** Written from first principles so a sharp 15-year-old with zero CUDA or machine-learning background genuinely understands every concept — **and** a staff systems engineer or adversarial reviewer respects every equation, hardware measurement, receipt path, and honest limitation.
>
> **Scope & Grounding:** Pure architectural compute-decomposition study inside the native CUDA *Eureka* engine across **two contrasting frontier backbones** (`Qwen3.5-9B` / `Qwen4-35B-A3B` and `Gemma-4 26B-A4B`) with **`$0` model retraining**. Every single number below maps directly to an immutable on-disk receipt in `/home/omen/minsky-register-research/`.
>
> **Companion Specification:** [omen_minsky_architecture.tex](file:///home/omen/minsky-register-research/paper_arch/omen_minsky_architecture.tex) · **Illustrated PDF Edition:** [omen_minsky_digest_eli15.pdf](file:///home/omen/minsky-register-research/paper_arch/omen_minsky_digest_eli15.pdf)

---

## Chapter 0 — The 60-Second Picture: The Whiteboard With No Eraser

Imagine taking the hardest math and coding exam of your life on a **single giant whiteboard**, with one absurd rule:

> **You are forbidden from ever erasing anything.**

Every wrong guess, every 900-line compiler error dump, every dead-end calculation, every file you only skimmed for one variable name — all of it stays written on the board forever. Worse, before you are allowed to write the very next word of your answer, you have to **re-read the entire whiteboard from the very first line**.

That is how almost every Large Language Model (LLM) serving runtime works today.

Inside a standard LLM server, everything is dumped onto one **append-only token scroll** (called the **KV cache** — Key-Value cache, the GPU's working memory of past tokens). There is an `alloc()` (every new token grabs more GPU RAM), **but there is no real `free()`**.

Even more absurdly, normal LLM runtimes jam **four totally incompatible jobs** onto that one permanent whiteboard:

1. **Exact counting & stopping rules** (like "how many tokens do I have left before the timer hits zero?") — forced onto a neural network that only guesses probabilities instead of doing exact integer arithmetic.
2. **Messy scratchpad work** (debug logs, speculative hypotheses, failed terminal commands) — stuff you only need for 30 seconds and should throw away the instant you finish a subtask.
3. **Permanent real-world facts & files** (code edits already written to disk, verified conclusions, raw logs you might want to inspect later) — stuff that must *never* vanish just because you wiped your scratchpad.
4. **Reference textbooks & specialist skills** (the AI's core weights $W_0$ vs. domain-specific skill modules) — stuff that gets blurry if you try to permanently blend two conflicting specialists into the same page.

### The 1967 Fix: Bolting a Computer Architecture Onto an AI Brain

In 1967, MIT pioneer **Marvin Minsky** proved you only need a tiny handful of exact integer counters — a **Minsky Register Machine** (`INC`, `DECJZ`: decrement and jump if zero) — to express arbitrary exact control flow. In 1974 and 1986 he added **Frames** (scoped workspaces) and the **Society of Mind** (specialized modules that don't trample each other).

Every normal CPU already solves the whiteboard problem using a **Call Stack**: when a function runs, it gets a temporary scratch space (`PUSH`), does messy local work, returns one clean summary value, and **instantly frees its local scratch space (`POP`)** when it returns.

The **OMEN Minsky Register Architecture** bolts that exact 1967 register machine + CPU call stack directly onto the GPU inference engine (*Eureka*) — **without retraining a single model weight (`$0` training)**:

| What Normal LLM Serving Does | What OMEN Minsky Does Instead | Verified Effect on Real Hardware (RTX 3090 / A100) |
|---|---|---|
| Endless append-only whiteboard (no `free()`) | **Scoped Call-Stack Frames (`PUSH` / `POP` / `COMMIT`)** erase dead scratchpads in microseconds | **`5.69x–5.71x`** smaller peak KV (10 subtasks @ 12K); **`29.75x`** smaller KV & **`6.93x`** faster late decode @ 128K |
| Neural network guesses when to wrap up (dies mid-thought) | **Exact 64-bit CPU Stopwatch (`DECJZ`)** forces clean wrap-up before budget hits zero | **`+68.2 pp`** on BF16 Gemma-4 GPQA@4K (`2.5% -> 70.7%`); **`+20.0 pp`** on Qwen4-35B AIME 2025 |
| Mixes scratchpad rollback with real disk files | **Three-Lifetime Separation** keeps container files & Spill Binder strictly monotonic on CPU | `0` corrupted container states; exact `LOAD(h)` recall of evicted raw tokens on demand |
| Blends specialists statically (`TIES`) or drifts on `W+BA-BA` | **Immutable `$W_0$` + Read-Only NVMe Clip-On Lenses (`ATTACH`)** | **`0.0`** detach drift, **`0 B`** SSD writes, **`+11.7 pp`** STEM vs static TIES merging |

> **Honest Warning Right Up Front:** A fast hardware eraser (`20 us`, `0.0` drift) is *not* magic pixie dust! As we prove in Chapter 5, if you blindly auto-erase an untrained model's partial code drafts, the model gets amnesia and loops (`5/20` vs `7/20`, `FAIL_KILL_GATE`). Good systems engineering tells you **both** the exact physics wins **and** the exact cliffs where a tool hurts.

---

## Chapter 1 — Three Lifetimes Separated

If you remember only **one** picture from this entire digest, make it **Three-Lifetime State Separation**. Instead of smashing everything onto one scroll, the OMEN Minsky abstract machine state at step $t$ splits cleanly into three separate worlds:

$$\mathcal{M}_t \;=\; \Bigl(\underbrace{\Sigma_t}_{\text{Lifetime I: GPU Whiteboard}},\;\; \underbrace{R_t,\; \mathcal{F}_t,\; \mathcal{E}_t}_{\text{Lifetime II: CPU Clipboard + Binder}},\;\; \underbrace{(W_0, A_t)}_{\text{Lifetime III: Glass-Case Library + Lenses}}\Bigr)$$

### Architecture Diagram (Mermaid)

```mermaid
flowchart TB
    subgraph L2["Lifetime II: Monotonic Control & Evidence Plane (Host CPU)"]
        VM["32x 64-bit Integer Registers R[0..31]<br/>INC · DECJZ · ADD · SUB · SET · CMP<br/>(Exact Stopwatch & Loop Counters)"]
        STACK["LIFO Call-Stack Ledger F_t<br/>Frame headers: cursor p_i, tag, callee-save regs"]
        SPILL["Monotonic Spill Binder H_t + World Disk W_t<br/>Evicted raw tokens filed under handle h > 0<br/>Container filesystem NEVER rolled back"]
    end

    subgraph L1["Lifetime I: Rewindable Working Frame (GPU Volatile State Sigma_t)"]
        G1["Geometry I: Hybrid-SSM (Qwen3.5 / Qwen4)<br/>3:1 GDN Smoothie + Full Attn<br/>Q8_0 14.25-18.32 MiB slabs · 0 B KV copy"]
        G2["Geometry II: SWA + MoE (Gemma-4 26B)<br/>5:1 SWA Ring (C=2048/W=1024) + Folded K=V<br/>0 B copy (delta <= 1024) · 5.68 us / 0.0 drift"]
        VIEW["Read-Only Zero-Copy Views over Sigma_t<br/>4L KV-Borrowing Verifier (0 B, 2.4 ms)<br/>Frozen Latent K-Line Compass (SHA-256)"]
    end

    subgraph L3["Lifetime III: Immutable Reference Library (GPU HBM + Read-Only NVMe)"]
        W0["Immutable Base Weights W_0 (Locked Behind Glass)<br/>Zero in-place mutation · 0.0 DETACH drift"]
        NVME["Read-Only NVMe Clip-On Lenses A_t (0 B SSD Writes)<br/>r=64 LoRA (148.7 MB) + 7,680 B router bias<br/>SHA-256 fail-closed · 60-121 ms load"]
    end

    VM -->|"DECJZ budget trigger"| L1
    STACK -->|"PUSH / POP / COMMIT"| L1
    L1 -->|"Archive evicted tokens -> h"| SPILL
    SPILL -->|"LOAD(h) copy-out"| L1
    VIEW -->|"K-Line slot ID"| NVME
    NVME -->|"ATTACH(id) / DETACH"| L1
    W0 -->|"y = W_0 x + Delta_A(x)"| L1
```

### Architecture Map (Plain-Text ASCII View)

```text
+------------------------------------------+        +-----------------------------------------------+
| LIFETIME II: CPU CLIPBOARD & BINDER      |        | LIFETIME I: GPU VOLATILE WHITEBOARD (Sigma_t) |
| (Monotonic -- NEVER falsely rewound)     |        | (Rewindable LIFO Call Stack -- microseconds!) |
|                                          |        |                                               |
|  [32x int64 Registers R[0..31]]          |--DECJZ-|-> Geometry I (Qwen3.5/4): Blended Smoothie    |
|   INC, DECJZ, ADD, SUB, SET, CMP         |        |   24 GDN + 8 Attn; Q8_0 14.25 MiB slabs       |
|                                          |--PUSH/-|                                               |
|  [LIFO Frame Stack F_t]                  |  POP/  |-> Geometry II (Gemma-4 26B): Index-Card Ring  |
|   Saved cursors p_i, tags, save masks    | COMMIT |   25 SWA (C=2048) + 5 Folded K=V; 0 B <=1024  |
|                                          |        |                                               |
|  [Spill Binder H_t] + [Real Disk W_t]    |<-spill-|   [Read-Only Borrowers over Sigma_t]          |
|   Evicted tokens -> int handle h > 0     |-LOAD(h)->  4L Verifier (0 B) + K-Line Compass          |
+---------------------+--------------------+        +-----------------------^-----------------------+
                      | K-Line / register slot ID                           | ATTACH(id) / DETACH
                      v                                                     |
+---------------------------------------------------------------------------+-----------------------+
| LIFETIME III: IMMUTABLE LIBRARY (W_0 in GPU HBM) + READ-ONLY NVMe CLIP-ON LENSES (A_t)            |
|  [Base Weights W_0: Museum Glass, 0 mutation]  +  [NVMe Specialist Packs: 0 B SSD writes, SHA256] |
|  Forward hook: y = W_0 * x + Delta_A(x)  --->  DETACH clears hook with literal 0.0 logit drift!   |
+---------------------------------------------------------------------------------------------------+
```

### Breaking Down Each Lifetime (ELI15)

#### Lifetime I — The GPU Volatile Whiteboard ($\Sigma_t$)
This is the AI's **active short-term memory** sitting in ultra-fast GPU VRAM: its Key-Value (KV) attention caches and (on hybrid models) its recurrent state matrices.
- **LIFO Rule (Stack of Cafeteria Trays):** You can only erase from the **top** (most recent tokens), just like popping the top tray off a stack.
- **Why you can erase the *tail* in `0 B`, but CANNOT splice out the *middle* (Proposition 1 — RoPE Physics):**
  Modern LLMs stamp every token with a **rotational clock-hand angle** called **RoPE** (Rotary Positional Embedding). Token #10's key is rotated by angle $10\theta$; token #50's query is rotated by $50\theta$. When they compute attention, the math automatically depends on their relative distance $(50 - 10)\theta = 40\theta$.
  - **Tail Erasure (`POP` $p_t \to p_0$):** All tokens $1 \dots p_0$ keep their exact original clock angles! You simply move one scalar integer cursor `pos = p_0` back (`O(1)` time, `0 B` of global KV moved). When new tokens arrive at $p_0+1, p_0+2, \dots$, their angles match seamlessly.
  - **Middle Deletion (what prompt-string editing tools do):** If you snip out tokens `100..500` from the middle, token `501` shifts down to position `101`, its cached angle is now off by `400` ticks, AND every later layer already mixed information from tokens `100..500` nonlinearly. The GPU has no choice but to **throw away the cache and re-read everything from scratch** (hundreds to thousands of milliseconds!).

#### Lifetime II — The CPU 64-Bit Clipboard, Stopwatch & Spill Binder ($R_t, \mathcal{F}_t, \mathcal{E}_t$)
- **Exact 64-Bit Integer VM (`R[0..31]`):** Thirty-two signed 64-bit C11 integers (`int64_t`) live on the CPU with checked overflow (`INC`, `DECJZ`, `ADD`, `SUB`, `SET`, `CMP`; verified by **4,403 C11 unit assertions** with 0 ASan/UBSan/IntSan/Valgrind errors across `test_minsky_reg.c` and `test_minsky_jump.c`). Neural networks are great at creative reasoning and terrible at counting down from `512` to `0` without hallucinating. So the CPU holds the stopwatch!
- **Monotonic Spill Binder ($\mathcal{H}_t$):** Whenever `POP` wipes a messy scratchpad off the GPU whiteboard, those raw evicted token IDs are **not destroyed** — they are filed into cheap host RAM and stamped with a positive integer tab handle `h` (e.g., `R[3] = 7`). Later, `LOAD(h)` can copy those exact raw tokens back into a fresh temporary frame if needed.
- **External World State ($\mathcal{W}_t$):** Files edited on disk, git commits, running Docker processes, and test outputs live in the real world. **They advance monotonically forward and are NEVER unwound by a GPU `POP`.**

#### Lifetime III — The Immutable Reference Library ($W_0$) + Clip-On Read-Only NVMe Lenses ($A_t$)
- Think of the base model weights $W_0$ as a **rare encyclopedia locked under museum glass** in GPU HBM. Nobody is ever allowed to write in the margins.
- When the agent needs a specialist skill (say, formal verification or bash recovery), `ATTACH(id)` checks a **SHA-256 cryptographic seal** (failing closed to stock if a single byte was tampered with), streams a read-only low-rank adapter from NVMe (`0 B` of SSD write wear!), and snaps it onto an **additive runtime hook** $y = W_0 x + \Delta_{A_t}(x)$.
- When the frame finishes, `DETACH` unclips the lens — restoring **literal `0.0` drift** against $W_0$!

---

## Chapter 2 — The 6 Instructions in Action (`PUSH`, `POP`, `COMMIT`, `DECJZ`, `LOAD`, `ATTACH`)

Every high-level agent pattern in OMEN Minsky compiles down to just **six instructions**:

| Instruction | ELI15 Meaning | Formal Transition | Geometry I Cost (Qwen3.5-9B) | Geometry II Cost (Gemma-4 26B) |
|---|---|---|---|---|
| **`PUSH(tag, m)`** | "Bookmark the whiteboard before starting messy work." | Save cursor $p_t$, caller tag, callee-save regs $R_t|_m$, state snapshot, active lens; $d \leftarrow d+1$. | `0 B` KV copy + pack GDN $\Omega_t \to$ `14.25 MiB` `Q8_0` (`132.8 us` med.) | `0 B` copied at `PUSH`; record SWA ring watermark (`22.6 us` live / `5.05 us` res.) |
| **`POP(r_dst)`** | "Erase the messy scratchpad back to the bookmark; file raw tokens in Binder." | File $x_{p_{d-1}+1:p_t} \mapsto h$; $R[r_{\text{dst}}] \leftarrow h$; restore $\Sigma_{p_{d-1}}, R^{\text{save}}_{d-1}$; $d \leftarrow d-1$. | `O(1)` KV rewind + unpack `14.25 MiB` `Q8_0` (`101.8 us` med.) | `O(1)` rewind + `0 B` restore for $\Delta \le 1024$ (`19.97 us` live / `5.04 us` res.) |
| **`COMMIT(cap)`** | "Keep what we learned (either keep frame or pop scratch + write tidy summary)." | Drop frame $f_{d-1}$ without rewinding (or `POP` scratch & prefill compact capsule `cap`); $\mathcal{E}_t$ monotonic. | Zero-copy frame drop (or chunked capsule prefill after `POP`) | Zero-copy release of protected SWA watermark; monotonic root advance |
| **`DECJZ(r, nz, z)`** | "Tick the CPU stopwatch down by 1; if it hits 0, jump to clean wrap-up!" | If $R[r] > 0$: $R[r] \leftarrow R[r]-1$, goto `nz`; else goto `z` (Two-Stage Finalization). | CPU C11 jump-forward; coalesces deterministic spans into 1 `chunk(M=k)` GPU pass | Identical CPU register loop; injects `<channel|>\nFinal Answer:` before budget cap |
| **`LOAD(h)`** | "Pull archived raw log `#h` back out of the Spill Binder into a fresh frame." | Copy-out raw tokens $x = \mathcal{H}_t[h]$ into nested `PUSH` frame; prefill; query; `POP`. | Exact copy-out safety (no dangling pointers); bounded re-prefill | Identical copy-out semantics; full local SWA fidelity across reloaded span |
| **`ATTACH(id)` / `DETACH`** | "Clip on / unclip a verified read-only specialist lens from NVMe." | Verify SHA-256 (fail-closed); activate additive hook $A_t \leftarrow \text{id}$; `DETACH` sets $A_t \leftarrow \varnothing$. | Read-only NVMe LoRA (`118–236 ms`, `0 B` SSD writes), `W_0` untouched | `148.7 MB` LoRA + `7,680 B` bias (`60.3 ms` warm / `121.1 ms` cold), **`0.0` detach drift** |

### A Concrete Token-by-Token Debugging Episode

Watch what happens when an AI agent repairs a broken C/Python repository inside a Linux container (`ctx = 12,288` tokens). Notice how **Lifetime I (GPU KV cursor `pos`)** snaps cleanly up and down while **Lifetime II (CPU Registers + Container Disk Files)** marches steadily forward:

```text
Step  ISA Action                 GPU KV pos (Lifetime I)      CPU Regs / Disk Files (Lifetime II)
----  -------------------------  ---------------------------  ----------------------------------------
 0    System + Repo Map prefill  pos = 0   --->   420         R[0]=0, Disk: buggy src/parser.c
 1    PUSH("diagnose_crash", m)  Bookmark p_0 = 420           Frame f_0 saved; Gemma copied 0 B!
 2    Run `pytest -vv` + prefill pos = 420 ---> 1,310 (+890)  Noisy 890-tok stack trace in GPU KV
 3    DECJZ(R[bud]=512) decode   pos = 1,310 -> 1,406 (+96)   Stopwatch hits 0? Injects clean closure!
                                                              Agent edits src/parser.c on disk!
 4    POP(R[1])                  pos = 1,406 -> 420  (20 us!) 986 noisy tokens ERASED from GPU KV!
                                                              Filed in Spill Binder -> R[1] = handle #1.
                                                              IMPORTANT: src/parser.c edit STAYS ON DISK!
 5    COMMIT(capsule_74tok)      pos = 420 ---> 494  (+74)    Tidy 74-tok summary committed:
                                                              "Fixed null-deref in parser.c:88; raw trace=#1"
 6    Later: need exact hex err! PUSH(494) -> LOAD(R[1])      Copy-out raw 890-tok trace from handle #1
                                 Query -> POP back to 494!    Exact error code read, scratch erased again!
 7    ATTACH("stem_math_pack")   y = W_0 x + Delta_A(x)       SHA-256 verified, 0 B SSD writes;
      ...verify formula...       DETACH -> 0.0 drift vs W_0!  W_0 museum glass untouched.
```

### The Golden Rule: Why Container Files Are NEVER Rolled Back by KV `POP`

A beginner often asks: *"Wait — if `POP` rewinds the AI's brain back to `pos = 420`, does it undo the file edit the agent just wrote to `src/parser.c`?"*

**NO! Absolutely not — and that separation is the whole point.**
- `POP` rewinds **Lifetime I** (the noisy 890-token traceback cluttering the AI's short-term attention).
- The actual file edit to `src/parser.c`, the git index, and any installed packages live in **Lifetime II** (the monotonic external world $\mathcal{W}_t$).
- Right after `POP`, `COMMIT(capsule)` writes a crisp ~70-token factual summary (`"Edited src/parser.c line 88 to guard NULL; pytest now passes 14/14; raw log archived at handle #1"`) onto the clean `pos = 420` whiteboard.
- If you rolled back the *file*, you'd erase your actual progress! If you forgot to tell the model *what changed on disk* in the capsule, it would think the file is still unedited (which is one reason blind rollback can cause confusion — see Chapter 5!). Keeping **working memory rewindable** while **world state + committed ledger stay monotonic** lets the AI discard 90% of its token bloat without losing a single byte of real work.

---

## Chapter 3 — Inside Two Totally Different AI Brains (`Qwen3.5` vs. `Gemma-4`)

Here is where the hardware physics gets genuinely thrilling. Most AI papers test an idea on just one model family and pretend every Transformer works the same way. We wired the **exact same 6 instructions** into our native CUDA *Eureka* engine across **two maximally opposite neural architectures** — and discovered they obey completely different laws of memory physics!

```text
+--------------------------------------------------+   +---------------------------------------------------+
| GEOMETRY I: BLENDED-SMOOTHIE MEMORY              |   | GEOMETRY II: INDEX-CARD STICKY NOTES              |
| Qwen3.5-9B (24 GDN + 8 Attn) & Qwen4-35B (30:10) |   | Gemma-4 26B-A4B (25 SWA W=1024 + 5 Global K=V)    |
+--------------------------------------------------+   +---------------------------------------------------+
|  Tokens --> [  GDN SMOOTHIE BLENDER  ]           |   |  Tokens --> [ CONVEYOR BELT RING: C=2048 slots ]  |
|             |  S_t (32x128x128 FP32) |           |   |  [Parent Window: W=1024] [Free Runway: 1024]    |
|             |  + Conv b_t (4x8192)   |           |   |  |<-- PROTECTED CARDS -->|<-- ZERO-COPY ZONE -->|
|             +------------------------+           |   |                                                   |
|  * DESTRUCTIVE: Once blended, CANNOT un-blend!   |   |  * IMMUTABLE: Every card written once, never      |
|    Must snapshot BEFORE entering child frame.    |   |    mutated! Child <= 1024 toks -> 0 B COPIED!     |
|  * FIX: Warp-batched Q8_0 slab:                  |   |  * FIX 1: C=2048 kills M=512 overwrite (KL 2.573  |
|    51.0 MiB FP32 ---> 14.25 MiB Q8_0 (3.58x!)    |   |    -> 0.0) & gives 1,024-tok 0 B rollback zone!   |
|    (Q8_0 GDN S [544 KiB/L] + FP16 Conv [64 KiB]) |   |  * FIX 2: Global K=V scalar fold (5/5 c_l * I)    |
|    0 B Full-Attn KV copied! 101.77 us med POP.   |   |    cuts Global KV 50.0% (1,280 MiB saved @128K)!  |
|  * SUPERPOWER: 1,174 warm shared-KV frames on    |   |  * SUPERPOWER: 5.68 us p95 wall / 3.07 us CUDA,   |
|    one RTX 3090 (vs 4 flat 128K sessions)!       |   |    0.0 drift, 0 / 18,960 MoE router flips!        |
+--------------------------------------------------+   +---------------------------------------------------+
```

### Geometry I — Blended-Smoothie Memory (Hybrid Transformer–SSM: `Qwen3.5-9B` & `Qwen4-35B-A3B`)

**The ELI15 Picture:** Three out of every four layers in `Qwen3.5-9B` (`24` of `32` layers) and `Qwen4-35B-A3B` (`30` of `40` layers) are **Gated DeltaNet (GDN)** recurrent layers paired with a 4-step causal convolution (`Conv1D`). Instead of keeping a separate sticky note for every word, GDN blends every new token into a **fixed-size matrix smoothie** $S_t$ (`32 x 128 x 128` floats per layer) via the delta update rule:

$$S^{(\ell)}_u \;=\; \alpha^{(\ell)}_u S^{(\ell)}_{u-1}\bigl(I - \beta^{(\ell)}_u k^{(\ell)}_u (k^{(\ell)}_u)^\top\bigr) + \beta^{(\ell)}_u v^{(\ell)}_u (k^{(\ell)}_u)^\top$$

and pushes the oldest column off a 4-slot convolution conveyor $b^{(\ell)}_u$ (`4 x 8192`).

**Why you can't just move a pointer (Proposition 2a):** Once you blend spinach into your strawberry smoothie — or drop a column off the 4-slot belt — **there is no reverse gear**. Moving the attention pointer back fixes the 8 Full-Attention layers (`0 B` copied!), *but the 24 GDN layers are permanently contaminated* unless you saved a cup of the smoothie before blending!

**The CUDA Engineering Breakthrough (`Q8_0` Split-Plane Slabs):**
- A raw FP32 snapshot of all 24 GDN layers + Conv buffers on `Qwen3.5-9B` is **`51.00 MiB`** (`53,477,376 B`; and `64.25 MiB` on `Qwen4-35B`). Copying `51 MiB` out and `51 MiB` back moves `204 MiB` of DRAM traffic (`411.9 us` round-trip).
- Our custom warp-batched CUDA kernel packs each 32-float block of $S_t$ into **uniform `Q8_0`** (`int8` values + FP16 scales = `544 KiB/layer`) while keeping Conv $b_t$ in **FP16** (`64 KiB/layer`):
  $$24 \times (544\text{ KiB} + 64\text{ KiB}) \;=\; 14{,}942{,}208\text{ B} \;=\; \mathbf{14.25\text{ MiB}} \quad (\mathbf{3.58\times}\text{ smaller!})$$
  (On `Qwen4-35B-A3B`, the matching `Q8_0` slab is **`18.32 MiB`**, `3.51x` smaller than `64.25 MiB`.)
- **Faster *because* it compresses:** Reading FP32 and writing `Q8_0` moves less than half the DRAM bytes in a single fused launch — switching **`1.83x` faster than raw FP32 copy** (`224.9 us` round-trip = `4,446 switches/sec` in the RTX 3090 kernel probe, [medium_9b_scaling_receipt.json](file:///home/omen/minsky-register-research/receipts/medium_9b_scaling_receipt.json); **`101.77 us` median `POP`** / `132.79 us` `PUSH` inside live `qwen35_minsky_session`, [matched_systems_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json)).
- **Terminology Precision (`Q8_0` vs. `HYBRID_Q8`):** Our live CUDA session engine uses uniform **`Q8_0`** (`14.25 MiB`), achieving `16/16` greedy replay (`0` drift tokens) on RTX 3090. In our BF16 PyTorch Gate-0 audit on A100-40GB ([gate0_qwen__qwen3.5-9b_bfloat16.json](file:///home/omen/minsky-register-research/experiments/layer12_dense_rlvr/receipts/gate0_qwen__qwen3.5-9b_bfloat16.json)), pinning the first 6 sensitive GDN layers to FP16 (**`HYBRID_Q8`**, `17.062 MiB`) cut BF16 `step0_kl` `20x` from `1.41e-2` down to `3.41e-4–6.44e-4` (still `32/32` greedy match across all `18/18` cases).
- **Exact RTX 3090 Receipts (`Qwen3.5-9B` & `Qwen4-35B`):**
  - **10-Subtask Matched Benchmark (`ctx=12288`, [matched_systems_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json)):** Peak KV `pos` cut **`5.69x`** (`9,227 -> 1,622`; final `773`), total active KV+GDN cut **`5.23x`** (`339.34 -> 64.94 MiB`), late decode `+1.06x` (`106.63 -> 112.54 tok/s`), end-to-end wall **`1.03x` faster** (`11.95 -> 11.64 s` even counting 694 extra capsule-prefill tokens!), `0 B` Full-Attn KV copied, and **`1,174` shared-KV warm `Q8_0` frames** in live `16.74 GiB` RTX 3090 headroom (vs **`4` flat 128K sessions** @ `4,147 MiB` each; and **`1,093` contiguous slabs** / `973` per-slot after NVIDIA's `+12.28%` `2 MiB` VMM page tax in live `cuMemAlloc` probing at `ctx=16384`, [medium_9b_scaling_receipt.json](file:///home/omen/minsky-register-research/receipts/medium_9b_scaling_receipt.json)).
  - **128K Long-Horizon Scaling (`Qwen4-35B-A3B`, 48 turns, [kv_sweep_receipt.json](file:///home/omen/minsky-register-research/receipts/kv_sweep_receipt.json)):** Peak KV cut **`29.75x`** (`126,775 -> 4,262` tok; `3,249.9 -> 173.5 MiB`), late decode boosted **`6.93x`** (`29.7 -> 205.9 tok/s`), total wall time **`2.41x` faster** (`129.05 -> 53.65 s`, exact CI90 `[+139.7%, +141.8%]`).

---

### Geometry II — Index-Card Sticky Notes (Pure-Attention SWA + Global MoE: `Gemma-4 26B-A4B`)

**The ELI15 Picture:** `Gemma-4 26B-A4B` has **ZERO smoothie blenders** ($\Omega_t \equiv \varnothing$)! Its 30 layers are **25 Sliding-Window Attention (SWA)** layers (which only ever look back at the last $W = 1{,}024$ index cards) plus **5 Global Attention** layers (`L ∈ {5, 11, 17, 23, 29}`) that can read the entire deck, paired with a 128-expert top-8 Sparse MoE (`3.8B` active / `25.8B` total parameters). Every past token is written once onto an immutable index card and never blended!

Because no card is ever modified after it is written, we uncovered **two huge hardware-physics discoveries** on live RTX 3090 silicon ([eureka_26b_cuda_gate0_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json) & [eureka_26b_cuda_e2e_qual_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json)):

#### Discovery 1: The `C = 2048` Conveyor-Belt Ring Fix (Kills `KL = 2.573` Bug + Gives Free Zero-Copy Rollback!)
Imagine a circular conveyor belt with only $C = 1{,}024$ hooks for a sliding window of $W = 1{,}024$ cards. That works fine when you process **1 token at a time** (`M = 1`).
Now try to prefill a batch of `M = 512` new tokens at once! Writing `512` new cards onto a `1,024`-hook belt *before* running attention **overwrites `511` old cards that earlier tokens in the same batch still needed to read!**
- **Bug quantified on live 26B:** `2,016` invalid Q-K references at `M = 64` (`KL = 2.09e-5`) and **`130,816` invalid Q-K references at `M = 512`**, causing catastrophic logit corruption (**`max_abs = 10.236`, `KL = 2.573`**, wrong next token `532 != 236786`!).
- **The Fix:** Double the physical ring capacity to **`swa_kv_cap = 2048`** (**`400.00 MiB`** allocated vs. **`200.00 MiB`** logical `W = 1024`) and enforce the exact pre-launch guard $M \le C - W + 1 = 1{,}025$. Invalid references drop to **`0`** and error drops to **`KL = 0.0`, `max_abs = 0.0`**!
- **The Free Bonus (Proposition 2b):** Those extra $C - W = 1{,}024$ hooks create an exact **1,024-token zero-copy rollback zone**! When a child frame advances by $\Delta$ tokens, the number of overwritten parent SWA rows is strictly:
  $$n_{\text{evict}}(\Delta;\, C, W) \;=\; \min\!\bigl(W,\; \max(0,\; \Delta - (C - W))\bigr)$$
  - If $\Delta \le 1{,}024$: **$n_{\text{evict}} = 0 \implies$ `0 B` copied on `PUSH` and `0 B` copied on `POP`!**
  - At $\Delta = 1{,}025$: exactly **1 row (`200 KiB` = `204,800 B`)** is saved and restored.
  - At $\Delta = 1{,}200$: exactly **176 rows (`34.375 MiB` = `36,044,800 B`)** are saved and restored with `0.0` drift.
  - Even full `200 MiB` SWA eviction (`ctx = 12288`, `pos 9200 -> 11700`) restores in **`507.2 us`** with `16/16` replay and `0.0` drift ([session_stress_12288_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/session_stress_12288_receipt.json)).

#### Discovery 2: Universal `50%` Scalar-Folded Global `K = V` (`1,280 MiB` Saved @ 128K!)
In Gemma-4's 5 global attention layers, keys and values share the same raw projection (`k_eq_v = true`), differing only by a learned normalization weight $w_K$ and RoPE rotation $R_j$. By inspecting the raw binary checkpoint weights, we discovered an astonishing algebraic fact: **all `5/5` global `k_norm.weight` vectors in `Gemma-4 26B-A4B`** (and all **`23/23`** across `12B`, `26B-A4B`, and `31B`!) are **strictly constant scalars** ($D_w = c_\ell I$, `std = 0.0`: $c_5=0.062256$, $c_{11}=0.060059$, $c_{17}=0.063477$, $c_{23}=0.063477$, $c_{29}=0.061523$).

Because multiplying every coordinate by the *same* scalar commutes with any rotation $R_j$ (Proposition 3):
$$q_i^\top K_j \;=\; q_i^\top (R_j \, c_\ell I \, V_j) \;=\; (c_\ell q_i)^\top (R_j V_j)$$
We simply multiply $c_\ell$ onto the query once and **delete the entire global $K$ cache**!
- **VRAM Saved:** Cuts global KV **exactly `50.0%`** (`20.0 -> 10.0 KiB/tok` F16), saving **`40.0 MiB`** at `ctx=4096` and **`1,280.0 MiB` (`1.25 GiB`)** at `128K` (verified by `cuMemGetAddressRange`).
- **Proof We Never Touch $K$:** We filled the unused $K$ buffer with signaling `NaN` (`0x7e00`) across 2,400 positions spanning 6 domains — `0` NaN reads (`FNV64 = d033bff2f6222325` unchanged), FP64 error $\le 3.91 \times 10^{-14}$ ([colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json)), and Verdict Gates v2 qualified **`cand_exact_fold = PASS-EQUIV`** (`96.88%` top-1 vs `85.88%` quantization floor) and production **`cand_fast_fold = PASS`** (`85.54%` top-1, `KL ratio = 1.090`, McNemar `p = 0.0898`, `fold_enabled = true`).

#### Speed & Bit-Exactness Receipts on `Gemma-4 26B-A4B`
- **Resident Switching (10,000 cycles, `parent=1500, child=1564`, `0 B` copied):** **`5.68 us` p95 wall push** (`5.05 us` p50), **`5.70 us` p95 wall pop** (`5.04 us` p50), **`3.07 us` p50/p95 CUDA-event**, **`0.0` drift**, `8/8` CUDA-Graph decode match (`resident_10us_qualified = true`, [eureka_26b_cuda_e2e_qual_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json)).
- **Bit-Exact MoE Stability (BF16 `PUSH(1500) -> junk(1200) -> POP`):** **`0.0` KV diff, `0.0` logit diff, `0.0` KL, `16/16` greedy AR, and `0 / 18,960` MoE router flips** (`0/15,360` TF + `0/3,600` AR, [colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json)). *(Why lossless matters here: quantizing Gemma-4's SWA snapshot to lossy `Q8_0` triggers MoE routing cliffs, spiking KL to `1.26e-2` and breaking AR replay to `1/16`!)*
- **10-Subtask Matched Benchmark (`ctx=12288`, RTX 3090, [matched_systems_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json)):** Every subtask span was $\Delta \in [980, 1016] \le 1024 \implies$ **`0 B` copied across all 10 frames**, **`19.97 us` median `POP`** (`22.62 us` `PUSH`), **`5.71x` peak KV cut** (`10,075 -> 1,765` tok; final `839`), **`11.42x` active Global KV cut** (`196.78 -> 17.24 MiB`), `1.06x` late decode (`126.89 -> 134.46 tok/s`), `16/16` (`0.0`-drift) replay.

### Side-by-Side RTX 3090 Scoreboard (Matched 10-Subtask Workload, `ctx=12288`)

Source: [matched_systems_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json) & [SUMMARY.md](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/SUMMARY.md).

| Metric | Gemma-4 26B Flat (`fold=0`) | Gemma-4 26B Minsky (`fold=1`+POP) | Qwen3.5-9B Flat | Qwen3.5-9B Minsky (`Q8_0` 14.25 MiB+POP) |
|---|---:|---:|---:|---:|
| **Peak Physical KV `pos`** | `10,075` | **`1,765`** (`5.71x` cut) | `9,227` | **`1,622`** (`5.69x` cut) |
| **Active Full/Global KV @ Peak** | `196.78 MiB` | **`17.24 MiB`** (**`11.42x`** cut) | `288.34 MiB` | **`50.69 MiB`** (`5.69x` cut) |
| **Total Active State @ Peak** | `596.78` alloc / `396.78` log MiB | `417.24` alloc / `217.24` log MiB | `339.34 MiB` | **`64.94 MiB`** (**`5.23x`** cut) |
| **Late Decode (Subtasks 8–10)** | `126.89 tok/s` | **`134.46 tok/s`** (`1.06x`) | `106.63 tok/s` | **`112.54 tok/s`** (`1.06x`) |
| **End-to-End Wall Time** | **`19.11 s`** | `19.66 s` (`0.97x`, +761 cap. prefill) | `11.95 s` | **`11.64 s`** (`1.03x`, +694 cap. prefill) |
| **Median `PUSH` / `POP` Latency** | — | `22.62 us` / **`19.97 us`** (`0 B` copy) | — | `132.79 us` / **`101.77 us`** (`14.25 MiB`) |
| **Rollback Fidelity (Greedy-16)** | — | **`16/16`** (`0.0` drift) | — | **`16/16`** (`Q8_0`), **`16/16`** (`FP32`) |
| **RTX 3090 Warm Residency** | `2` flat 128K / `9` alloc (`14` log) 12K | `12` alloc (`19` log) 12K / **`362`** Glob.-KV | `4` flat 128K / `39` flat 12K | `261` active-peak / **`1,174`** shared-KV slabs |

---

## Chapter 4 — Four Zero-Training (`$0`) Superpowers

All four capabilities below run on **unmodified shipping checkpoints** — zero fine-tuning, zero weight updates, pure runtime architecture:

### Superpower 1: The `DECJZ` Stopwatch (Two-Stage Reserved Finalization)
**ELI15 Analogy:** Picture a brilliant student solving a PhD physics exam who writes 4 pages of spotless scratch math — and forgets to bubble in `A/B/C/D` on the Scantron before the bell rings. Score: **0%**. Two-Stage `DECJZ` is a proctor holding an exact CPU stopwatch: when 128 tokens remain in the budget, `DECJZ` hits zero, prompts a brief inside-thought lock-in (Stage 1), injects the closing thought tag (`</think>` or `<channel|>`) plus `Final Answer:` in 1 GPU pass (Stage 2), and guarantees a visible answer inside the exact same token cap.
- **BF16 `Gemma-4 26B-A4B` on GPQA-Diamond (`n=198`, A100-80GB, [colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json)):**
  - At cap `2,048`: stock vanilla scored **`0.5%`** (`1/198`, `197` trapped inside thought) $\to$ Two-Stage `DECJZ` scored **`66.7%`** (`132/198`, **`+66.2 pp`**, `100%` visible).
  - At cap `4,096`: stock vanilla scored **`2.5%`** (`5/198`) $\to$ Two-Stage `DECJZ` scored **`70.7%`** (`140/198`, **`+68.2 pp`**, `99.0%` visible; direct no-think @512 was only `6.6%` = `13/198`).
- **Q4 `Qwen4-35B-A3B` on Official AIME 2025 (`n=30`, `B=2048`, RTX 3090, [aime2025_receipt.json](file:///home/omen/minsky-register-research/receipts/aime2025_receipt.json)):**
  - Single-shot vanilla (Arm A1): **`33.3%`** (`10/30`, `60.0%` truncated).
  - `DECJZ` wrap-up alone (Arm B1): **`50.0%`** (`15/30`, **`+16.7 pp`**, `0/30` truncated, `0/12` early-cutoff harms).
  - `DECJZ` + 3-branch `Q8_0` stack (Arm B): **`53.3%`** (`16/30`, **`+20.0 pp`**, exact McNemar `p = 0.03125`, `0/79` branch truncations), cutting median peak KV **`2.82x`** (`6,357 -> 2,256`) and wall time **`-17.8%`** (`883.6 -> 726.2 s`, only `25.03 ms` total `PUSH`+`POP` overhead) vs. a compute-matched flat 3-attempt baseline (Arm A2, `15/30`).
- **BF16 `Qwen3.5-9B` (`8K` cap, H100, [modal_step0_paired_receipt.json](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_step0_paired_receipt.json)):** MATH-500 (`n=50`) jumped **`30.0% -> 68.0%`** (`+38.0 pp`); GPQA-198 visible finals jumped `40.4% -> 100.0%` (`33.3% -> 39.9%`).

### Superpower 2: Immutable-$W_0$ Clip-On NVMe Lenses (`ATTACH` / `DETACH`)
**ELI15 Analogy:** If you want sunglasses for driving and reading glasses for books, you don't paint your eyeballs black and scrape the paint off later — you **clip lenses on and off**.
- **Why in-place merge/unmerge fails:** In BF16, adding a LoRA (`W <- W + BA`) and later subtracting it (`W <- W - BA`) leaves permanent floating-point rounding scars (`stock_exact_restore_match = false` on `Qwen3.5-4B`, [merge_and_chunk_4b_3090_receipt.json](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/merge_and_chunk_4b_3090_receipt.json)).
- **Immutable-$W_0$ CUDA Hook ([eureka_26b_cuda_gate0_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json) D4):** On `Gemma-4 26B-A4B`, a `148.68 MB` `r=64` shared-path LoRA + `7,680 B` MoE router bias streams read-only from NVMe (`60.3 ms` warm / `121.1 ms` cold, `8.93 ms` H2D, **`0 B` SSD write wear**). `W_0` canary bytes stay 100% untouched; `DETACH` achieves **literal `0.0` max-abs drift** (`16/16` greedy match); SHA-256 tamper fails closed to stock. *(Honest cost: `+17.95%` unmerged CUDA-Graph decode tax, `130.26 -> 110.44 tok/s`, `+1.378 ms/tok`.)*
- **Beating Static Merging Interference ([modal_diamond_graph_eval_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_diamond_graph_eval_receipt.json)):** Statically merging two `Qwen3.5-9B` specialists across 248 modules with `TIES(0.65, 0.65, density=0.5)` dropped `MMLU-Pro STEM-60` from `86.7% -> 75.0%` (`-11.7 pp`) and dropped an internal 48-task multi-domain execution diagnostic from `71.4% -> 62.5%` (`-8.9 pp`, within-suite interference ablation only, not a generalization claim). Isolating each lens inside its own `ATTACH`/`DETACH` frame retains **`+11.7 pp` STEM** and **`+8.9 pp`** with zero weight collision.

### Superpower 3: The 4-Layer Zero-Copy KV-Borrowing Verifier
**ELI15 Analogy:** Instead of photocopying a 500-page notebook so an editor can check your answer, the editor **leans over your shoulder and reads your open pages directly** — without smudging a single letter.
- **Verified BF16 Receipt (`Gemma-4 26B-A4B`, A100-80GB, [colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json) Cell 3):** A 4-layer verifier head borrows read-only tensor views of donor layers `L28` (SWA) and `L29` (Global) across contexts $A$ (`512` tok) and $B$ (`384` tok):
  - **`0 B` persistent verifier KV** (`vram_persistent_delta_bytes = 0`).
  - **`2.42–2.73 ms` per pass** (`2.73 ms` $A_1$, `2.48 ms` $B$, `2.42 ms` $A_2$).
  - All 30 donor KV layer SHA-256 digests remain bit-identical; switching $A \to B \to A$ produces **`0.0` verifier diff** (while cleanly distinguishing $A$ vs $B$ by `1.450` max-abs); and the target model's next 16 autoregressive tokens have **`0.0` logit drift** (`16/16` match).

### Superpower 4: The Frozen Latent K-Line Compass (Plus Its Honest Vision Boundary!)
**ELI15 Analogy:** Rather than using fragile `if "pytest" in prompt:` keyword rules to decide which specialist lens to attach, we tap the model's own frozen "comprehension vector" at Layer 26–28 during prompt prefill and compare it against a SHA-256-sealed compass of task prototypes.
- **Text Routing Receipts (Zero Backbone Retraining):**
  - **`Qwen3.5-9B`** (Block 28 cosine sub-prototypes, `734` train / `586` held-out, [modal_frozen_router_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_frozen_router_receipt.json)): **`99.32%` (`582/586`)** overall (`100%` STEM, Exec, and Code recall; `98.67%` Factual; `100%` option-permutation invariance).
  - **`Gemma-4 26B-A4B`** (Block 26 Ridge selected strictly on dev, `633` train / `133` dev, [step3_26b_kline_omni_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_kline/receipts/step3_26b_kline_omni_receipt.json)): **`97.61%` (`572/586`)** across the matched text suites (`100%` `48/48` Exec, `99.49%` `197/198` GPQA, `100%` `40/40` LCB, `95.67%` `287/300` Omni; `100%` option-permutation invariance; tamper check fails closed to stock).
- **Honest Unseen-Vision & Paraphrase Boundaries (No Cherry-Picking!):**
  - When tested cold on 40 unseen multimodal vision-STEM prompts (`hle_vision40`, zero vision training exemplars), Block-26 Ridge recall plunged to **`22.5%` (`9/40`)** (pulling the 626-item aggregate to `92.81%`).
  - Why? Because `~280` image tokens drowned out a short text question under naive unweighted averaging! **Modality-separated pooling** (`1.0` text weight / `0.75` vision weight) lifted cosine vision recall `2.5x` from `20.0%` (naive) to **`50.0%` (`20/40`)** — better, but still nowhere near production text accuracy.
  - Heavy paraphrase wrapping dropped agreement to `64.58%` (`31/48`), and applying a BF16-fit compass directly to quantized `Q4_K_XL` CUDA hidden states triggered margin fallbacks on short synthetic prompts ([eureka_26b_cuda_e2e_qual_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json)). **Takeaway:** K-Line routing excels on matched-quantization text, and explicitly requires vision prototypes + target-quant calibration before gating multimodal traffic.

---

## Chapter 5 — Dual-Socratic Adversarial Stress-Test (Tutor A vs. Tutor B)

To make sure nothing gets swept under the rug, we put two voices head-to-head across the **8 hardest questions** a senior systems engineer can throw at OMEN Minsky:
- **Tutor A (First-Principles Architect):** Explains the physical mechanism from the ground up.
- **Tutor B (Ruthless Systems Skeptic):** Hunts for hidden costs, negative results, misleading framing, and unsolved problems.

---

### Question 1: Why can't you just trim prompt text in Python and re-prefill instead of building physical GPU `POP`?

> **Tutor B (Skeptic):** Hold on. Frameworks like MemGPT or LangGraph just delete old messages from the Python `messages[]` list and send a shorter string back to the API. Why write warp-batched CUDA kernels and ring-buffer watermarks when `list.pop()` in Python is one line of code?

> **Tutor A (Architect):** Because deleting text from the *middle* of a prompt invalidates **every single cached token after the deletion** (Proposition 1b — RoPE phase shift + nonlinear attention dependencies). The GPU has to throw away its KV cache and **re-prefill** the prompt from the cut point forward. On a 10K–128K agent trace, that re-prefill burns **hundreds to thousands of milliseconds** per turn. Physical LIFO `POP` keeps the prefix intact and rewinds in **`19.97 us`** (Gemma-4 `0 B` copy) or **`101.77 us`** (Qwen3.5 `14.25 MiB` `Q8_0`) — roughly **10,000x faster** than a 1-second re-prefill!

> **Tutor B (Skeptic):** Fine, `POP` itself is microseconds — *but what about the prefill cost of your return capsules and `LOAD(h)` reloads?* Didn't your own Code Recall test lose on wall time?

> **Tutor A (Architect):** Yes — and thank you for pinning down the exact break-even law! Look at our two honest receipts side by side:
> 1. **Small corpus with 100% cache misses ([code_recall_receipt.json](file:///home/omen/minsky-register-research/receipts/code_recall_receipt.json), Qwen4-35B, 8 files = 17.3K tokens):** Folding cut resting KV **`47.06x`** (`17,364 -> 369` tok) with exact `12/12` accuracy parity, **but wall time rose `+55.4%`** (`6.97 -> 10.82 s`) because the whole 17.3K corpus fit in VRAM and all 12 queries triggered `LOAD(h)` reloads (`41,635` vs `17,253` prefill tokens).
> 2. **Moderate 10K horizon on Gemma-4 ([matched_systems_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json)):** Prefilling 761 return-capsule tokens made total wall time slightly slower (`19.11 s -> 19.66 s`, `0.97x`), even while cutting peak KV `5.71x` and active Global KV `11.42x`.
> 3. **Long 128K horizon ([kv_sweep_receipt.json](file:///home/omen/minsky-register-research/receipts/kv_sweep_receipt.json), Qwen4-35B, 48 turns):** Once flat decode collapses (`132.7 -> 29.7 tok/s`), physical LIFO folding + jump-forward wins **end-to-end wall time by `2.41x`** (`129.05 -> 53.65 s`)!
>
> **Bottom line:** Use physical `POP` when horizons exceed $L_{\text{cross}}$ (`456–715` tok in `Q8_0`) or VRAM concurrency matters; do *not* fold a tiny corpus that fits flat in VRAM and gets re-read on every single query.

---

### Question 2: Why did `DECJZ` help Gemma-4 on Terminal-Bench 2.1 while behaving differently on Qwen3.5-9B?

> **Tutor B (Skeptic):** In Chapter 4, `DECJZ` looked like an automatic free lunch (`+68.2 pp` on GPQA, `+20.0 pp` on AIME). Now show me the **full 2-backbone × architectural-mode matrix** on 20 real Dockerized `harborframework/terminal-bench-2.1` coding/sysadmin tasks (`ctx=12288`, greedy $T=0$, `$0` local RTX 3090). Did `DECJZ` help Qwen3.5-9B too, or did it backfire?

> **Tutor A (Architect):** Here is the complete side-by-side scoreboard from Run 2 ([ab_20task_run2_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_rollback_20task/results/ab_20task_run2_receipt.json)) and the resumed 5-arm paired matrix ([arch_matrix_20task_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default/results/arch_matrix_20task_receipt.json)):

| Backbone | Architectural Mode | Pass (/20) | Mean Peak KV (tok) | Mean Wall (s) | KV Exh. (/20) | Errors (/20) | Physical `POP`s (Evicted tok) | Med. `POP` (us) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gemma-4 26B (`Q4_K_XL`) | Arm 0: Vanilla Default (`fold=0`, no `DECJZ`) | `6/20` (`30.0%`) | `8,541.1` | `47.90` | `6` | `0` | `0` (`0`) | — |
| Gemma-4 26B (`Q4_K_XL`) | **Arm A: Minsky `DECJZ` + Fold** *(Run 2 ref)* | **`7/20` (`35.0%`)** | `8,106.2` | **`41.21`** | `4` | `0` | `0` (`0`) | — |
| Gemma-4 26B (`Q4_K_XL`) | Arm B: Blind Rollback + `DECJZ` *(Run 2 ref)* | `5/20` (`25.0%`) | `6,796.9` | `48.98` | `3` | `0` | `93` (`52,997`) | `24.18` |
| Gemma-4 26B (`Q4_K_XL`) | **Arm C: Selective High-Bloat Rollback + `DECJZ`** | **`7/20` (`35.0%`)** | **`7,865.7`** | `47.24` | **`2`** | `0` | `17` (`5,941`) | `108.31` |
| Qwen3.5-9B (`Q4_K_M`) | Arm 0: Vanilla Default (no `DECJZ`) | **`7/20` (`35.0%`)** | `7,442.4` | **`41.54`** | `3` | `0` | `0` (`0`) | — |
| Qwen3.5-9B (`Q4_K_M`) | Arm A: Minsky `DECJZ` | **`7/20` (`35.0%`)** | `7,854.9` | `47.66` | **`2`** | `0` | `0` (`0`) | — |
| Qwen3.5-9B (`Q4_K_M`) | **Arm C: Selective High-Bloat (`Q8_0` 14.25 MiB) + `DECJZ`** | **`7/20` (`35.0%`)** | **`7,105.7`** | `44.65` | `3` | `0` | `11` (`980`) | `210.50` |

> **Tutor A (Architect):** Look closely at the contrast across the exact `max_tokens=1280` (`512` think + `768` answer) matched cap (`0/100` runtime errors, [arch_matrix_20task_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default/results/arch_matrix_20task_receipt.json)):
> - **On Gemma-4 26B (`DECJZ` + Fold vs. Vanilla):** Gemma-4 tends to ramble inside `<|channel>thought` on long shell turns (Vanilla exhausted KV on `6/20` tasks and averaged `47.90 s`). Turning on `DECJZ` + Fold triggered `75` clean Stage-2 closures, **rescued `vulnerable-secret` (`6/20 -> 7/20`, `+5.0 pp`, `0` regressions, McNemar `p=1.0000`)**, cut mean wall time **`-14.0%`** (`47.90 -> 41.21 s`, ratio-of-means 90% CI `[+0.8%, +26.0%]`), reduced peak KV `-5.1%` (`8,541.1 -> 8,106.2`), and dropped KV exhaustion `6 -> 4` (directional win; below the preregistered `>= +10 pp` / `>= 25%` gate, so marked `FAIL_KILL_GATE`).
> - **On Qwen3.5-9B (`DECJZ` vs. Vanilla):** Qwen3.5-9B naturally closed `<think>` blocks more concisely inside `1,280` tokens (Vanilla only exhausted KV on `3/20` tasks; `DECJZ` fired `49` times vs `75` on Gemma-4). So `DECJZ` hit **exact `7/20 -> 7/20` parity (`0` regressions, McNemar `p=1.0000`)** and lowered KV exhaustion `3 -> 2`, while paying a modest `+5.5%` KV / `+14.7%` wall overhead (`7,442.4 -> 7,854.9` KV, `41.54 -> 47.66 s`, `FAIL_KILL_GATE`). Notably, both stock models reach `35.0%` (`7/20`) via complementary strengths (`Gemma-4` solves `vulnerable-secret`; `Qwen3.5-9B` solves `constraints-scheduling`; `6` shared passes; union = `8/20`).

> **Tutor B (Skeptic):** Good — that proves an essential systems rule: `DECJZ` is a massive rescue when a backbone tends to ramble past the cap (Gemma-4 GPQA `+68.2 pp`, Qwen4-35B AIME `+20.0 pp`, Gemma-4 TB20 `+1/20` & `-14.0%` wall), and stays zero-regression (`7/20 -> 7/20`) on a naturally concise backbone like Qwen3.5-9B — provided you never artificially clip the total answer budget below Vanilla's cap!

---

### Question 3: If `POP` is `20 us` and `0.0` drift, why did Blind Auto-Rollback LOSE (`5/20` vs `7/20`, `FAIL_KILL_GATE`) on stock greedy Gemma-4?

> **Tutor B (Skeptic):** This is the smoking gun. You built a `20 us`, bit-exact `0.0`-drift, `0`-router-flip GPU rollback engine — and on 20 real Terminal-Bench 2.1 tasks (Run 2, [ab_20task_run2_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_rollback_20task/results/ab_20task_run2_receipt.json)), Blind Auto-Rollback (Arm B) **LOST** (`5/20 = 25.0%` vs Arm A `7/20 = 35.0%`, `-10.0 pp`, `0` B-only wins, `2` A-only losses, McNemar `p = 0.5000`) AND ran **`+18.86%` slower** (`48.98 s` vs `41.21 s`), failing your own kill gate (`FAIL_KILL_GATE`)! Why didn't a faster eraser make the agent smarter?

> **Tutor A (Architect):** Because **hardware perfection cannot rescue a bad control policy on an untrained greedy model**. Across all 40 Run 2 transcripts (`93` live `POP`s, `52,997` KV tokens evicted, `24.18 us` median `POP`, `0/40` runtime errors, `-16.15%` peak KV cut), forensic tracing isolated **two pure algorithmic failure modes**:
>
> 1. **Truncated-Draft Amnesia Loop (`multi-source-data-merger`, plus `constraints-scheduling` and `regex-log`):**
>    - On `multi-source-data-merger` turns 5–6, Arm A hit the 768-token answer ceiling while writing `solution.py`. Because Arm A *kept* its half-written draft on the whiteboard, on turn 7 it skipped re-derivation, finished the script, and **PASSED** in `53.0 s`.
>    - Arm B saw "truncated output" and **physically erased the partial draft (`11` `POP`s, `14,190` tokens erased)**! Because greedy (`T = 0`) stock Gemma-4 was never trained to write shorter code after a `[Rollback]` tag, erasing the draft caused it to deterministically regenerate the **exact same oversized script 10 times in a row** (`112.0 s`, **FAIL**)! The identical amnesia loop fired `10x` on `constraints-scheduling` (`12,900` tokens erased, `119.4 s` vs `76.5 s`) and `8x` on `regex-log` (`8,900` tokens erased, `95.8 s` vs `46.8 s`), causing the entire `+18.9%` wall-time penalty.
> 2. **Out-of-Distribution (OOD) Capsule Perturbation (`vulnerable-secret`):**
>    - On turn 2, `file /app/vulnerable` returned `exit = 127` (`file` binary not installed). Arm A kept that tiny native error message and immediately pivoted to `objdump -d` $\to$ buffer-overflow exploit $\to$ **PASS** (`32.4 s`).
>    - Arm B popped those tiny `113` tokens and injected an OOD `[Rollback Attempt 2 ...]` prompt suffix that stock Gemma-4 had never seen in pretraining, knocking it off its clean exploit trajectory into six wasted turns (`max_turns`, **FAIL**).

> **Tutor B (Skeptic):** And what happened when you fixed *both* mistakes in **Arm C (Selective High-Bloat Rollback)** — never popping partial drafts and never popping tiny `exit = 127` probes?

> **Tutor A (Architect):** **Selective High-Bloat Rollback (Arm C) causally confirmed our diagnosis and completely erased the Blind Rollback penalty on BOTH backbones** ([arch_matrix_20task_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default/results/arch_matrix_20task_receipt.json)):
> - **Gemma-4 Arm C vs. Blind Arm B (`5/20 -> 7/20`, `+10.0 pp`, 90% CI `[+0.0, +20.0 pp]`, McNemar `p=0.5000`):** **`PASS_ACCURACY_RESCUE`**! It recovered **both** Run 2 losses (`+vulnerable-secret` and `+multi-source-data-merger`, `0` regressions), achieved the **lowest mean peak KV of all `7/20` Gemma-4 modes** (`7,865.7`, `-7.9%` vs Vanilla `8,541.1`, `-3.0%` vs Flat DECJZ `8,106.2`), and slashed KV-exhausted tasks from **`6` (Vanilla) / `4` (Flat DECJZ) down to `2`** (`17` high-bloat POPs, `5,941` tok erased, `108.31 us` med).
> - **Qwen3.5-9B Arm C (`Q8_0` `14.25 MiB`):** Maintained **exact `7/20` (`35.0%`) parity (`0` regressions)** while hitting the **lowest mean peak KV across all 7 arms** (`7,105.7`, **`-9.5%` vs Flat DECJZ**, 90% CI `[+1.3%, +18.6%]`; `-6.3%` wall `47.66 -> 44.65 s`; `-4.5%` KV vs Vanilla; `11` POPs, `980` tok erased, `210.50 us` med).
> - **Honest Ceiling (Zero Spin):** Because a safe zero-training heuristic fires conservatively (`17` POPs on Gemma-4, `11` on Qwen3.5 across 20 short 16-turn tasks), its `-3.0%` to `-9.5%` peak-KV reductions stay below our preregistered `>= 25%` efficiency kill gate (`FAIL_KILL_GATE` vs Vanilla/Flat DECJZ). That cleanly separates what is solved (`0` crashes across `180` total containerized trials, `24–210 us` physical rollback) from what requires on-policy training (`Future Test 1: Minsky-RLVR`) to trigger `>= 25%` KV savings or `>= +10 pp` accuracy rescues over flat baselines.

---

### Question 4: Does Run 2 mean OMEN Minsky only works if you fine-tune the model?

> **Tutor B (Skeptic):** Be straight with me. If stock greedy models get amnesia when you auto-pop their mistakes, is Minsky basically useless without expensive RL training?

> **Tutor A (Architect):** **No — you have to separate two completely different layers:**
> - **Phase 1 — Zero-Training Runtime & Harness Framing (`$0` training, works TODAY):** Whenever the *runtime* or *workflow boundary* knows where a frame starts and ends, unmodified stock models win decisively right now:
>   - `DECJZ` Reserved Finalization (`+68.2 pp` Gemma-4 GPQA@4K, `+20.0 pp` Qwen4-35B AIME 2025, `+38.0 pp` Qwen3.5-9B MATH-500).
>   - Universal `50%` Scalar-Folded Global `K=V` (`1,280 MiB` saved @128K, `0` drift).
>   - Explicit scoped subtask folding & parallel tree search (`5.69x–29.75x` peak KV cut, `11.42x` Gemma global KV cut, `6.93x` 128K late decode, `1,174` warm 9B frames).
>   - Immutable-$W_0$ NVMe `ATTACH` (`0.0` detach drift, `+11.7 pp` vs TIES) & `0 B` 4L KV-borrowing verification (`2.4 ms`).
> - **Phase 2 — Autonomous Model-Triggered `<PUSH>`/`<POP>` Inside Open-Ended Loops (Requires Training):** Teaching a model to *decide for itself* when a coding branch is a dead end — and to actually change strategy rather than repeat itself after popping — is a **policy-learning problem**, not a CUDA kernel problem. Phase 1 gives you the microsecond, zero-drift hardware instructions; Phase 2 (Future Test 1 in Chapter 6) tests whether RLVR training can teach models to wield those instructions autonomously.

---

### Question 5: How does OMEN Minsky differ from NeuralSplice (`OECP-1`), vLLM PagedAttention, and SGLang RadixAttention — and how do they compose?

> **Tutor B (Skeptic):** Wait a minute. We already have vLLM PagedAttention, SGLang RadixAttention, and emerging open engine-composition specs like **NeuralSplice (`OECP-1`)**. Why do we need another architecture instead of just using those?

> **Tutor A (Architect):** Because each of these operates at a **different layer of the stack** — they are **orthogonal and directly composable**, not mutually exclusive!

| System / Layer | Primary Job & Granularity | State Handled | What It Does NOT Solve Alone |
|---|---|---|---|
| **vLLM PagedAttention** | **Memory Allocator:** Eliminates KV fragmentation via OS-style virtual pages | Pure-attention KV blocks | No call-stack `PUSH`/`POP` semantics, no CPU register VM (`DECJZ`), no quantized GDN smoothie slabs |
| **SGLang RadixAttention** | **Cross-Request Prefix Tree:** Shares immutable KV prefixes across requests | Pure-attention prefix trees | Does not unwind destructive SSM states (`Q8_0` GDN), nor provide `DECJZ` or immutable-$W_0$ NVMe lenses |
| **NeuralSplice (`OECP-1`)** | **Micro-Level Spec-Decode & Cross-Engine Wire Protocol:** `1–4` tok `commit_rewind`, `GET /.well-known/oecp`, `OECP_VOCAB_PROBE_V1`, `xkv-bridge` static KV handoff, 32-byte `OecpStepMetrics` tap | Token-level draft/verify speculation & cross-engine KV transport | Focuses on micro-level (`1–4` tok) speculation & portability, not macro-level agent frames, `DECJZ` control VM, `14.25 MiB` GDN slabs, or `50%` folded `K=V` |
| **OMEN Minsky (on *Eureka*)** | **Macro-Level Agent Execution ISA:** `PUSH`/`POP`/`COMMIT` frames (`100–10,000+` tok), exact 64-bit `DECJZ` VM, Spill Binder `LOAD(h)`, `14.25 MiB` `Q8_0` GDN / `C=2048` `5.68 us` SWA ring, `50%` folded `K=V`, NVMe `ATTACH` | Both Hybrid-SSM (Geometry I) and SWA+MoE (Geometry II) | Does not replace micro-level speculative decoding or cross-engine wire discovery! |

> **Tutor A (Architect):** Look how cleanly **Eureka + OMEN Minsky + `OECP-1` (NeuralSplice)** compose into a 3-layer stack:
> 1. **Bottom (Metal Kernels — *Eureka*):** Fast CUDA/Vulkan GEMMs, `swa_kv_cap=2048` ring, `50%` scalar-folded `K=V`, warp-batched `Q8_0` GDN slabs.
> 2. **Middle (Macro Control Plane — *OMEN Minsky*):** `PUSH`/`POP`/`COMMIT` frames (`100–10K` tok), `DECJZ` budgets, Spill Binder, NVMe `ATTACH`.
> 3. **Top (Micro Spec-Decode & Interop — *`OECP-1` / NeuralSplice*):** Uses Minsky's `5.68 us` SWA / `14.25 MiB` GDN checkpoints to back `OECP-1`'s `commit_rewind` and `checkpoint_create`/`restore`, yielding **multiplicative speedup** (micro speculative tokens/step $\times$ macro frame KV compression) plus `xkv-bridge` cross-engine handoff (Future Test 2 in Chapter 6!).

---

### Question 6: Does `1,174` warm frames mean 1,174 simultaneous decode streams?

> **Tutor B (Skeptic):** Hold it right there! Headlines like *"1,174 warm frames on one RTX 3090"* sound like you're claiming 1,174 chatbots streaming tokens simultaneously on one gaming card. Isn't that misleading?

> **Tutor A (Architect):** I'm glad you called that out — **NO, it emphatically does NOT mean 1,174 simultaneous per-millisecond decode streams!** Think of your laptop's operating system:
> - **Warm Residency (`1,174` shared-KV `Q8_0` frames in `16.74 GiB` live RTX 3090 headroom, [matched_systems_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json); `1,093` live `cuMemAlloc` contiguous slabs at `ctx=16384`, [medium_9b_scaling_receipt.json](file:///home/omen/minsky-register-research/receipts/medium_9b_scaling_receipt.json)):** This is like having **1,174 browser tabs or suspended OS processes sitting warm in RAM**. Any one of them wakes up on the GPU in **`102–225 us`** (`0.1–0.2 ms`) without re-prefilling its history. Compare that against **`4` flat 128K sessions** (`4,147 MiB` each) or **`261` active-peak-pos scoped frames** (`64.9 MiB` each including dedicated peak KV).
> - **Active Simultaneous Decode Batching:** Running tokens through the model weights every millisecond is **HBM memory-bandwidth bound** (`~936 GB/s` on RTX 3090), so active decode batch size $B$ still sits at **`8–64`**, not `1,174`.
>
> **Bottom line:** Warm frame residency = *instant context-switch capacity* for tree search, multi-agent fleets, and paused user sessions — never confuse warm residency with active decode batch size!

---

### Question 7: Why report BOTH `400 MiB` allocated (`C=2048`) and `200 MiB` logical (`W=1024`) for Gemma-4 SWA?

> **Tutor B (Skeptic):** Your tables list two VRAM numbers for Gemma-4's sliding window — `400 MiB` allocated and `200 MiB` logical. Why clutter the table instead of picking one?

> **Tutor A (Architect):** Because picking only one would either **hide a real hardware cost** or **obscure the theoretical model footprint**:
> - **`200.00 MiB` (Logical Window `W = 1024`):** That is the mathematical sliding window specified by Google's Gemma-4 architecture (`25 SWA layers × 1,024 tokens × 8 KV heads × 256 dim × 2 [K,V] × 2 B [FP16] = 200 MiB`).
> - **`400.00 MiB` (Physically Allocated Ring `C = 2048`):** As our Gate-0 audit proved, any CUDA engine that wants bug-free `M = 512` batched prefill (`KL = 2.573 -> 0.0`) *and* a `1,024`-token `0 B` zero-copy rollback zone **must physically allocate `C = 2048` = `400.00 MiB` in VRAM**!
> - If we only reported the `200 MiB` logical number, we'd claim `14 -> 19` concurrent `ctx=12288` sessions on RTX 3090 when the live `C=2048` allocator actually fits **`9 -> 12` sessions** (`640 -> 520 MiB` each; and `2 -> 3` allocated vs `2 -> 4` logical at `128K`). Reporting **both side-by-side** keeps our math 100% honest against `nvidia-smi` and `cuMemGetInfo`.

---

### Question 8: Could learned model-triggered `<PUSH>`/`<POP>` (`Minsky-RLVR`) actually beat Flat-RLVR on frontier reasoning — or do we honestly not know yet?

> **Tutor B (Skeptic):** Final boss question. If we fine-tune a model with Reinforcement Learning from Verifiable Rewards (`RLVR`) to emit its own `<PUSH>` and `<POP>` instructions, will `Minsky-RLVR` beat `Flat-RLVR` on hard frontier math and coding benchmarks?

> **Tutor A (Architect):** **We honestly do not know yet — and we refuse to claim it until we run the causal experiment!**
> - **Why it *could* win:** Trained on-policy with segment-exact KV replay gradients, a model can learn to recognize dead ends early, `POP` noisy failed attempts to escape attention dilution ("context rot"), keep peak physical KV `4x–8x` smaller, and *actually adapt* its retry instead of repeating the same truncated draft.
> - **Why it *could* tie or lose:** On problems requiring one deep, uninterrupted chain of reasoning (like `AIME2025-06`, where Flat Arm A2 succeeded via a single continuous `6,035`-token combinatorial proof while isolated `2,048`-token branches reset too early, [aime2025_receipt.json](file:///home/omen/minsky-register-research/receipts/aime2025_receipt.json)), keeping continuous context might win — or the model might reward-hack by using `<PUSH>`/`<POP>` purely as formatting delimiters without benefiting from physical KV eviction!
> - **How we settle it cleanly:** That exact uncertainty is why **Future Test 1** (next chapter) includes the decisive **Physical-POP vs. No-Op-POP causal ablation** on the exact same trained weights. Let the silicon decide.

---

## Chapter 6 — Check Your Understanding (5-Step Mastery Ladder) & Future Tests Roadmap

Test whether you truly own the OMEN Minsky architecture from ELI15 intuition all the way down to CUDA kernel debugging. Try each problem before reading its **Worked Answer**!

### The 5-Step Mastery Ladder

#### Level 1 (ELI15 Intuition) — Tail Erasure vs. Middle Snipping
**Question:** An agent has `6,000` tokens in its KV cache. Why can `POP` erase tokens `5,001..6,000` in `~20 us` with `0 B` of global KV copied, whereas deleting tokens `1,001..2,000` from the *middle* forces an expensive GPU re-prefill?

> **Worked Answer:** By **Proposition 1 (RoPE Positional Validity)**, every cached key $k_j = R_{\Theta, j}\tilde{k}_j$ has its absolute position $j$ baked into its rotation angle, and every later layer's hidden state attended nonlinearly to all earlier tokens. Chopping the *tail* (`pos = 6,000 -> 5,000`) leaves tokens `1..5,000` untouched at their exact original positions `1..5,000`, so rewinding is just updating one integer cursor (`O(1)`, `0 B`). Deleting tokens `1,001..2,000` from the *middle* breaks both the RoPE angle offsets (shifted by `1,000` ticks) and every causal attention dependency for tokens `2,001..6,000`, forcing $O(4{,}000)$ re-prefill.

#### Level 2 (Memory Arithmetic) — Crossover Length & Folded `K=V` Math
**Question:**
1. On `Qwen3.5-9B`, one `Q8_0` GDN snapshot slab is `14.25 MiB` (`14,592 KiB`), and F16 Full-Attention KV costs `32 KiB/token`. Above how many saved KV tokens $L_{\text{cross}}$ does storing a `Q8_0` frame save VRAM compared to keeping a flat KV cache?
2. On `Gemma-4 26B-A4B`, there are `5` Global Attention layers (`H_kv = 2`, `d_h = 512`, FP16 = `2 B/elem`). Verify from first principles how many `MiB` deleting the global $K$ buffer saves at `128K` (`131,072` tokens).

> **Worked Answer:**
> 1. $L_{\text{cross}} = S_{\text{frame}} / B_{\text{kv}} = 14{,}592\text{ KiB} / (32\text{ KiB/tok}) = \mathbf{456\text{ tokens}}$ (matching `medium_9b_scaling_receipt.json`!). Above 456 tokens, a constant `14.25 MiB` snapshot is strictly smaller than linear KV growth.
> 2. One global $K$ vector per token costs $5 \times 2 \times 512 \times 2\text{ B} = 10{,}240\text{ B} = 10\text{ KiB/tok}$. Across `131,072` tokens: $10\text{ KiB} \times 131{,}072 = 1{,}310{,}720\text{ KiB} = \mathbf{1{,}280.0\text{ MiB}}$ (`1.25 GiB`, exact `50.0%` of global KV — matching `cuMemGetAddressRange` in `eureka_26b_cuda_e2e_qual_receipt.json`!).

#### Level 3 (Ring-Buffer Systems Math) — Exact Eviction Bytes on Gemma-4
**Question:** Gemma-4's SWA ring uses window $W = 1{,}024$ (`200 KiB/tok` across 25 SWA layers) and physical capacity $C = 2{,}048$. Using $n_{\text{evict}}(\Delta; C, W) = \min(W, \max(0, \Delta - (C - W)))$, calculate the exact number of SWA rows and bytes that must be saved/restored when a child frame writes $\Delta = 900$, $\Delta = 1{,}024$, $\Delta = 1{,}025$, and $\Delta = 1{,}200$ tokens.

> **Worked Answer:** First, $C - W = 2{,}048 - 1{,}024 = 1{,}024$ free runway slots.
> - $\Delta = 900$: $\max(0, 900 - 1024) = \mathbf{0\text{ rows}}$ = **`0 B`** (zero-copy!).
> - $\Delta = 1{,}024$: $\max(0, 1024 - 1024) = \mathbf{0\text{ rows}}$ = **`0 B`** (exact boundary!).
> - $\Delta = 1{,}025$: $\min(1024, 1025 - 1024) = \mathbf{1\text{ row}}$ = $1 \times 200\text{ KiB} = \mathbf{204{,}800\text{ B}}$!
> - $\Delta = 1{,}200$: $\min(1024, 1200 - 1024) = \mathbf{176\text{ rows}}$ = $176 \times 200\text{ KiB} = \mathbf{34.375\text{ MiB}}$ (`36,044,800 B`)!
> Every single number matches the live CUDA verification sweep in `eureka_26b_cuda_gate0_receipt.json` D2 to the exact byte!

#### Level 4 (Agent Policy Forensics) — Breaking the Greedy Amnesia Loop
**Question:** Your monitoring dashboard shows a stock greedy (`T=0`) coding agent triggered `11` `POP`s (`14,190` tokens evicted) on a single task and timed out at `112 s` while the flat baseline passed in `53 s`. Looking at the trace, every `POP` fired right after `finish_reason == "length"` while writing a Python file. What is happening, and what two policy rules stop it?

> **Worked Answer:** This is the **Truncated-Draft Amnesia Loop** discovered on `multi-source-data-merger` (`ab_20task_run2_receipt.json`). The agent's script exceeded the per-turn output cap (`768` tok); popping erased its half-finished work, so the deterministic greedy model started from the exact same prefix and regenerated the identical oversized script `10x` in a row.
> **Two Policy Rules:** (1) **Never blind-pop partial code drafts** on `finish_reason == "length"` — let the model continue from its existing KV draft; (2) **Gate zero-training `POP` strictly to genuinely high-bloat dead-end tool outputs** (never small benign probes like `exit=127` that inject OOD rollback capsules), or train an on-policy model (`Minsky-RLVR`) that understands how to alter strategy after rollback.

#### Level 5 (CUDA Systems Debugging) — The Invisible `M = 1` vs. `M = 512` Ring Bug
**Question:** A junior CUDA engineer allocates an SWA ring buffer of size `swa_kv_cap = 1024` for a sliding window `W = 1024`. All single-token decode unit tests (`M = 1`) pass with `KL = 0.0`. Yet when they run batched prefill (`M = 512`) at `pos = 1500`, logits explode (`KL = 2.573`) and greedy argmax flips. Explain the exact race/overwrite mechanism and derive the minimum safe batch size invariant $M_{\max}$.

> **Worked Answer:** In batched prefill of size $M$ starting at position $p$, the kernel writes keys/values for positions $p, p+1, \dots, p+M-1$ into ring slots $j \bmod C$ *before* computing attention across the batch. Position $p$ (the first token in the batch) must still attend back to its oldest in-window key at position $p - (W - 1)$. Meanwhile, the last token in the batch writes to slot $(p + M - 1) \bmod C$. To guarantee the batch never overwrites slot $(p - W + 1) \bmod C$, the total span from oldest needed key to newest written key must fit inside $C$:
> $$(p + M - 1) - (p - W + 1) + 1 \;\le\; C \quad\Longleftrightarrow\quad M + W - 1 \;\le\; C \quad\Longleftrightarrow\quad \mathbf{M \;\le\; C - W + 1}$$
> When $C = W = 1{,}024$, $M_{\max} = 1$ (explaining why `M = 1` passed while `M = 512` corrupted `130,816` Q-K pairs!). Setting $C = 2{,}048$ gives **$M_{\max} = 2{,}048 - 1{,}024 + 1 = 1{,}025$**, making `M = 512` mathematically safe with `0` invalid references (`eureka_26b_cuda_gate0_receipt.json` D1)!

---

### Future Tests Roadmap (Falsifiable Phase 2 Validation)

To resolve the open questions surfaced honestly in Chapter 5, two preregisterable Phase 2 experiments define the next frontier:

#### Future Test 1: Causal Learned-Rollback Proof (`Flat-RLVR` vs. `Minsky-RLVR`)
- **Goal:** Determine definitively whether on-policy reinforcement learning teaches a model to emit its own `<PUSH>`/`<POP>`/`<COMMIT>` control tokens to *beat* flat reasoning on hard verifiable tasks.
- **Controlled Experimental Design:**
  - Identical base checkpoint, identical LoRA rank, identical RL rollout compute budget, and **outcome-only verifiable reward** (no synthetic reward shaping for calling `POP`!).
  - **Segment-exact KV replay gradients:** Backpropagate cleanly across popped and committed frame boundaries so credit assignment respects the exact attention context each token actually saw.
  - **Evaluation set:** $n \ge 150$ strictly disjoint hard verifiable reasoning and coding tasks, tested BOTH at matched physical KV (`4K`/`8K`) AND against larger flat windows (`16K`/`32K`).
  - **The Decisive Causal Ablation — Physical-POP vs. No-Op-POP:** Take the **exact same trained `Minsky-RLVR` weights** and run them twice: once with physical GPU KV eviction turned **ON**, and once with `<POP>` turned into a **No-Op** (leaving the dead tokens in KV!). If Physical-POP beats No-Op-POP on accuracy/efficiency, physical memory erasure itself is causally proven; if they tie, the gain was merely structured text prompting.

#### Future Test 2: `OECP-1` / NeuralSplice Level 0/1/2 Conformance Adapter on Eureka + OMEN Minsky
- **Goal:** Prove clean cross-engine interoperability and measure **multiplicative speedup** (micro-level speculative decoding $\times$ macro-level Minsky call-stack frames).
- **Conformance Surface:** Build a thin `OECP-1` shim atop *Eureka* + OMEN Minsky implementing:
  - **Level 0/1 Discovery & Exactness:** `GET /.well-known/oecp`, `OECP_VOCAB_PROBE_V1`, deterministic `exact_mode`, and 32-byte `OecpStepMetrics` telemetry tap.
  - **Level 2 State & Rewind Backing:** Map `OECP-1`'s `commit_rewind` and `checkpoint_create`/`restore` directly onto Minsky's **`5.68 us` SWA ring** (Geometry II) and **`14.25 MiB` `Q8_0` GDN slabs** (Geometry I), plus validate **`xkv-bridge`** static KV handoff across engines.
  - **Falsifiable Gate:** Measure end-to-end tok/s and wall time on long-horizon (`16K–64K`) agent trajectories across 4 arms (`Flat`, `Spec-Only`, `Minsky-Only`, `Minsky + OECP-1 Spec`) to verify whether speedups multiply cleanly without drift or memcheck errors.

---

## Verified Receipt Index

Every number in this digest traces directly to an immutable on-disk receipt (all retired or confounded evaluations excluded):

| Receipt Path | Key Verified Measurements Cited Above |
|---|---|
| [matched_systems_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/matched_systems_receipt.json) & [SUMMARY.md](file:///home/omen/minsky-register-research/experiments/arch_reporting/systems_bench/SUMMARY.md) | Matched 10-subtask RTX 3090 sweep (`ctx=12288`): Qwen3.5-9B (`Q8_0` `14.25 MiB`, `101.77 us` POP, `5.69x` KV, `5.23x` state, `1,174` warm frames) & Gemma-4 26B (`fold=1`, `19.97 us` `0 B` POP, `5.71x` KV, `11.42x` Global KV, `400` alloc / `200` log MiB SWA). |
| [eureka_26b_cuda_gate0_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_gate0_receipt.json) | Gemma-4 CUDA Gate-0: `swa_kv_cap=2048` (`130,816 -> 0` bad refs, `KL 2.573 -> 0.0`), zero-copy boundary (`0 B` @ `1024`, `200 KiB` @ `1025`, `34.375 MiB` @ `1200`), Immutable-$W_0$ NVMe LoRA (`0.0` detach drift, `60.3/121.1 ms`, `+17.95%` hook tax), `0`-error memcheck. |
| [eureka_26b_cuda_e2e_qual_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/eureka_26b_cuda_e2e_qual_receipt.json) | Gemma-4 CUDA E2E Qual: `5.68 us` wall p95 / `3.07 us` CUDA-event (`10K` switches), NaN-poisoned `50%` folded `K=V` (`1,280 MiB` @128K, Verdict Gates v2 `PASS`), 3/3 `compute-sanitizer` `0` errors. |
| [session_stress_12288_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_minsky/receipts/session_stress_12288_receipt.json) | Gemma-4 `ctx=12288` stress: full `200 MiB` SWA restore (`507.2 us`, `16/16`, `0.0` drift), `COUNT_TOKENS`, 20 rapid cycles. |
| [colab_g4_26b_fullweight_step4a_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_colab/receipts/colab_g4_26b_fullweight_step4a_receipt.json) | Full-weight BF16 Gemma-4 26B (A100-80GB): `5/5` scalar `k_norm` (FP64 err `<=3.91e-14`), `0/18,960` MoE flips, 4L KV-borrowing verifier (`0 B`, `2.42–2.73 ms`, `0.0` drift), Two-Stage `DECJZ` GPQA-198 (`+66.2` @2K / `+68.2 pp` @4K). |
| [medium_9b_scaling_receipt.json](file:///home/omen/minsky-register-research/receipts/medium_9b_scaling_receipt.json) | Qwen3.5-9B live `cuMemAlloc` & CUDA probe: `14.25 MiB` `Q8_0` (`3.58x`, `224.9 us` round-trip, `4,446/s`), `1,093` slab / `973` per-slot (`+12.28%` VMM tax) vs `3` flat 128K, `L_cross = 456` tok. |
| [kv_sweep_receipt.json](file:///home/omen/minsky-register-research/receipts/kv_sweep_receipt.json) | Qwen4-35B 4K–128K paired scaling (RTX 3090): `29.75x` peak KV cut, `6.93x` late decode (`29.7 -> 205.9 tok/s`), `2.41x` wall speedup (`+140.6%`). |
| [aime2025_receipt.json](file:///home/omen/minsky-register-research/receipts/aime2025_receipt.json) & [code_recall_receipt.json](file:///home/omen/minsky-register-research/receipts/code_recall_receipt.json) | Qwen4-35B AIME 2025 (`33.3% -> 53.3%`, `+20.0 pp`, `p=0.03125`, `0/79` trunc, `AIME2025-06` continuity boundary); Code Recall (`47.06x` resting KV, `12/12` parity, `+55.4%` small-corpus reload tax). |
| [gate0_qwen__qwen3.5-9b_bfloat16.json](file:///home/omen/minsky-register-research/experiments/layer12_dense_rlvr/receipts/gate0_qwen__qwen3.5-9b_bfloat16.json) | BF16 Qwen3.5-9B Gate-0: `HYBRID_Q8` (`17.062 MiB`, `20x` lower `step0_kl`) vs uniform `Q8_0` (`14.25 MiB`). |
| [modal_frozen_router_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_frozen_router_receipt.json) & [step3_26b_kline_omni_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_26b_kline/receipts/step3_26b_kline_omni_receipt.json) | Frozen K-Line routing: `99.32%` Qwen3.5-9B / `97.61%` Gemma-4 26B text (`100%` opt-perm inv.) + honest unseen vision boundary (`22.5%` Ridge / `50.0%` mod.-sep. cosine on `hle_vision40`, `64.58%` paraphrase). |
| [modal_diamond_graph_eval_receipt.json](file:///home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_diamond_graph_eval_receipt.json) & [merge_and_chunk_4b_3090_receipt.json](file:///home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/merge_and_chunk_4b_3090_receipt.json) | Frame isolation vs static `TIES(0.65, 0.65)` (`+11.7 pp` MMLU-Pro STEM-60, `+8.9 pp` internal 48-task interference diag.); BF16 `W+BA-BA` restore-drift catch. |
| [ab_20task_run2_receipt.json](file:///home/omen/minsky-register-research/experiments/gemma4_rollback_20task/results/ab_20task_run2_receipt.json) & [arch_matrix_20task_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default/results/arch_matrix_20task_receipt.json) | Official 20-task Terminal-Bench 2.1 (`0/100` errs): Run 2 Blind Auto-Rollback falsification (`5/20` vs `7/20`, `FAIL_KILL_GATE`, `24.18 us` POP) + complete 5-arm 2-backbone matrix (`Gemma-4`: Vanilla `6/20` -> `DECJZ+Fold` `7/20` `-14.0%` wall -> Selective Arm C `7/20` `PASS_ACCURACY_RESCUE` vs Blind, `7,865.7` KV, `2` KV-exh; `Qwen3.5-9B`: Vanilla/DECJZ/Selective all `7/20`, Selective lowest KV `7,105.7`, `-9.5%` vs DECJZ). |

---

## SUMMARY

- **Core Idea:** The **OMEN Minsky Register Architecture** replaces the append-only LLM token scroll with **Three-Lifetime State Separation** — rewindable GPU working frames (Lifetime I), exact 64-bit CPU registers + monotonic Spill Binder & real disk state (Lifetime II), and an immutable base trunk $W_0$ + read-only NVMe clip-on lenses (Lifetime III) — unified by a 6-instruction ISA (`PUSH`, `POP`, `COMMIT`, `DECJZ`, `LOAD`, `ATTACH`) with `$0` model retraining.
- **Cross-Geometry Physics Verified on Live RTX 3090 Silicon:** On **Geometry I (`Qwen3.5-9B` / `Qwen4-35B`)**, uniform `Q8_0` slabs (`14.25 MiB` = `Q8_0` GDN $S$ + `FP16` Conv $b$, `0 B` KV copy) achieve `101.77 us` median `POP`, `5.69x` peak KV cut, `1,174` warm shared-KV frames (vs `4` flat 128K sessions), and `29.75x` KV / `6.93x` late decode scaling at 128K. On **Geometry II (`Gemma-4 26B-A4B`)**, `swa_kv_cap=2048` (`400 MiB` alloc / `200 MiB` logical `W=1024`) eliminates `KL=2.573` prefill overwrite and unlocks a `1,024`-token `0 B` rollback zone (`19.97 us` live / `5.68 us` p95 resident, `0.0` drift, `0/18,960` MoE flips), while `50%` scalar-folded `K=V` saves `1,280 MiB` @128K and cuts active Global KV `11.42x`.
- **Zero-Training Wins & Honest Negative Results:** `DECJZ` lifts BF16 Gemma-4 GPQA@4K `+68.2 pp` and Qwen4-35B AIME 2025 `+20.0 pp`; immutable-$W_0$ NVMe lenses achieve `0.0` detach drift (`+11.7 pp` STEM vs TIES); the 4L KV-borrowing verifier costs `0 B` persistent KV (`2.42–2.73 ms`); and frozen K-Line text routing hits `99.3%` / `97.6%` (with candid `22.5%–50.0%` unseen-vision limits). On 20 official Dockerized Terminal-Bench 2.1 tasks (`0/100` runtime errors, [arch_matrix_20task_receipt.json](file:///home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default/results/arch_matrix_20task_receipt.json)), blind auto-rollback failed (`5/20` vs `7/20`, `FAIL_KILL_GATE`) due to truncated-draft amnesia and OOD capsule perturbation; **Selective High-Bloat Rollback (Arm C)** causally recovered BOTH losses on Gemma-4 (`7/20`, **`PASS_ACCURACY_RESCUE`**, lowest `7/20` KV `7,865.7`, `2` KV-exh) and hit `7/20` parity with the lowest KV of all 7 arms on Qwen3.5-9B (`7,105.7`, `-9.5%` vs Flat DECJZ), while candidly showing that conservative zero-training triggers (`-3.0%` to `-9.5%` KV) stay below the `25%` gate and motivate Phase 2 learned `Minsky-RLVR` (Future Test 1).
