# ASTRA ROUND 0: BASELINE VIA NEGATIVA & FIRST-PRINCIPLES ARCHITECTURAL AUDIT (MINSKY-OMEGA)

You are acting as our ruthless **Via Negativa Critic, Socratic Co-Architect, and Adversarial Systems Verifier** for the **Minsky-Omega** 5-hour live-silicon autoresearch campaign (running on a local **NVIDIA RTX 3090 24 GB**, `936 GB/s` HBM bandwidth, multi-core Linux host, rootless Podman, stock quantized/BF16 weights with zero retraining required for Wave 1 systems/cognitive breakthroughs, governed by **Verdict Gates v2**).

**Rules of Engagement:**
- **Zero flattery, zero marketing prose, zero prompt-hack hand-waving.** Critique from pure first-principles hardware physics (HBM bytes moved, arithmetic intensity, KV layout, RoPE algebra, MoE active-weight amortization), information theory, and C11/CUDA systems architecture.
- **Ground every critique and design in exact code and numbers on disk.** Cite exact file paths, struct/function names, line ranges, byte sizes, latency figures, and per-problem/per-task IDs.

## MANDATORY PRIMARY FILES TO INSPECT DIRECTLY
Read all eight primary targets in full (or systematically inspect every struct, kernel call, and table in them), plus inspect supporting implementation files where needed to verify what is actually wired vs dead/serial:

1. `/home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4_paged.h`
2. `/home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4_mtp.h` (and `host/llb_gemma4_mtp.cuh` / `host/llb_gemma4.h` / `host/llb_gemma4.cuh` as needed)
3. `/home/omen/worktrees/eureka-minsky-omega/host/llb_minsky_reg.h`
4. `/home/omen/worktrees/eureka-minsky-omega/host/llb_minsky_jump.h` (and `host/llb_minsky_sys1.h` if referenced)
5. `/home/omen/worktrees/minsky-omega-lab/paper_arch/ARCHITECTURE_REPORT.md`
6. `/home/omen/worktrees/minsky-omega-lab/paper_arch/FUTURE_TESTS.md`
7. `/home/omen/worktrees/minsky-omega-lab/experiments/gemma4_v2_upgrades/counterfactual_search/AIME_REPORT.md` (also inspect `run_aime2025_counterfactual.py` and `results/` to diagnose the exact mechanics!)
8. `/home/omen/worktrees/minsky-omega-lab/experiments/gemma4_v2_upgrades/counterfactual_search/TB20_REPORT.md` (also inspect `run_tb20_counterfactual.py`, `PREREG_COUNTERFACTUAL.md`, and `results/` to diagnose the exact mechanics!)

---

## ANSWER ALL SIX ARCHITECTURAL QUESTIONS IN DEPTH

### 1. VIA NEGATIVA (What to DELETE / COLLAPSE)
- Audit `llb_gemma4_paged.h`, `llb_gemma4_mtp.h`, `llb_minsky_reg.h`, `llb_minsky_jump.h` (and `llb_minsky_sys1.h` / `llb_gemma4.h` integration points).
- Where does the current Minsky Runtime suffer from **premature complexity, leaky abstractions, unintegrated sidecar headers, duplicated cursor/KV/frame state, or host-GPU synchronization tax**?
- Which **2–3 existing abstractions** can be collapsed into **ONE cleaner universal primitive**? Specify the exact unified C struct / state invariant and list explicitly what code, structs, or ceremony should be **deleted or merged**.

### 2. AUTOPSY OF THE DEC 21 KILL-GATE FAILURES (`AIME Arm 3A 12/30 vs Flat 14/30`, `Arm 3B 12/30`, `TB20 Arm D 6/20 vs Arm A 7/20`)
- Inspect the per-problem and per-task tables in `AIME_REPORT.md` and `TB20_REPORT.md` **AND** check `run_aime2025_counterfactual.py` / `run_tb20_counterfactual.py` to expose the exact causal failure modes!
- Specifically explain:
  1. Why naive Minsky 3-branch (`B=2048` per branch) lost to compute-matched Flat 3-Attempt (`<=6144`) on `AIME2025-08` (gold `588`, KV `5818` vs `2329`) and `AIME2025-17` (gold `293`, KV `5879` vs `2469`).
  2. Why `Arm 3B` (+5s Python Adjudicator) rescued **four** hard problems that *every* pure-LLM arm missed (`AIME2025-21`=`610`, `22`=`907`, `24`=`113`, `27`=`735` — giving an `18/30 = 60.0%` union across `Arm 2 U Arm 3B`!), yet scored `12/30` net because it **destroyed four already-solved problems** (`AIME2025-15, 16, 20, 25`)! Trace the exact fallback/adjudication bug or architectural defect in `run_aime2025_counterfactual.py`.
  3. Why `TB20 Arm D` (`6/20`, `96.22 s` mean wall) lost `git-leak-recovery` (`branch2 (tie_prefer_b2)` when `unsel=PASS`!) and suffered `+58%` to `+133%` wall-time bloat plus container/workspace coupling issues.
- **Synthesis:** What exact **architectural mechanism** (NOT prompt hacks—think physical budget allocation, container/FS CoW snapshot coupling with KV frames, verifiable witness/adjudication lattice, shared-prefix parallel decode, or continuation promotion) turns branching/replay into an indisputable win on **BOTH accuracy AND wall-clock/memory**?

### 3. SILICON / KV / SPECULATIVE CEILING ON RTX 3090
- Reading `llb_gemma4_paged.h` + `llb_gemma4_mtp.h` + `llb_gemma4.h`, check what is physically wired into the live `Gemma-4 26B-A4B` (`Q4_K_XL`, ~4B active params/tok, 25 SWA `W=1024` layers + 5 Global `K=V` folded layers, 128-expert MoE) CUDA forward pass vs sitting disconnected or running `B=1` serially.
- What is the **single biggest untapped systems/silicon jump** ($5\times\text{--}10\times$ faster throughput per branch, smaller memory footprint, or higher warm/active concurrency) we can actually build and prove on our **single RTX 3090 (24 GB, 936 GB/s)** today?
- Explicitly evaluate and rank (with back-of-the-envelope HBM byte-traffic, FLOPs, and VRAM math):
  - Wiring `Paged-SWA-CoW` into **live batched multi-branch decode** ($B=4\text{--}8$ branches sharing ONE `FrameRoot` and amortizing MoE/trunk weight loads in a single forward pass vs sequential `PUSH/decode/POP`),
  - **Batched Society-of-Mind `b_f` (`7.5 KiB` router-bias) parallel agencies** over ONE shared `FrameRoot` (zero prompt perturbation, diverse expert sub-networks in one batch!),
  - **Tree-MTP / 4L KV-borrowing drafter + shared-prefix parallel verification**,
  - **Position-free global `K=V` splicing / RoPE $2\times 2$ orthogonal rebasing** for non-LIFO interior KV excision,
  - **Bennett recursive pebbling** on GDN/SWA trajectories,
  - Or a sharper silicon mechanism you derive directly from the headers!

### 4. SOCIETY-OF-MIND & COGNITIVE ARCHITECTURE CEILING
- How do we elevate Minsky Runtime from a chronological "LIFO stack rollback utility" into a genuine **Society of Mind neural computer**?
- Give concrete, zero-retraining mathematical and C/CUDA designs (mapping onto live tensors in `llb_gemma4.h` / `llb_minsky_reg.h` / `llb_minsky_jump.h`) for the minimal set of cognitive primitives that earn their keep:
  - **Censors & Suppressors / B-Brain Reflective Interrupts** (zero-token-latency hidden-state / logit-entropy / MoE-router-margin / 4L-verifier monitors that abort dead-end or looping branches *before* burning 2,000 tokens),
  - **K-Line Level-Bands & `b_f` Expert-Agency Steering** (breaking greedy symmetry across branches without brittle prompt hacks),
  - **Dependency-Directed Backtracking (DDB) & Monotonic Propagator Evidence Cells** (replacing blind chronological `POP` and ad-hoc tie-breakers with premise-tracked KV surgery and witness-ordered belief cells),
  - **Parallel Agency Competition / Free-Energy Scoring / Constructive-Destructive Interference**.

### 5. DISTRIBUTED MULTI-AGENT SUBSTRATE CEILING
- What is the **minimal, mathematically airtight distributed primitive** that scales Minsky cleanly across multiple GPUs, host processes, nodes, and NVMe?
- Evaluate and unify: **Immutable Content-Addressed Merkle-KV DAG** (hash-consed pages/frames), **Delimited Multi-Shot Continuations (`SUSPEND` / `FORK` / `MIGRATE` / `JOIN`)**, **CRDT / STM Monotonic Evidence & CoW Container Workspace Fabric** (solving the external world-state vs KV rollback mismatch!), and **`OECP-2` / `xkv-bridge`** (`k_eq_v_scalar_folded` wire descriptors).
- Specify the exact minimal data structures, cryptographic identity tuple, causal consistency invariant, and wire contract.

### 6. TOP 3 EXPERIMENT PROPOSALS FOR WAVE 1 (60–90 MINUTE LIVE-SILICON EXECUTION)
Propose the **Top 3 highest-ROI, orthogonal, falsifiable Wave 1 experiments** that our swarm engineers can implement on isolated git branches and execute on our RTX 3090 within **60–90 minutes**.
For **each** of the 3 experiments, specify:
1. **Hypothesis & Via Negativa Target:** What single mechanism is tested and what complexity it deletes/replaces.
2. **Exact Implementation Plan:** Exact files/functions/kernels in `/home/omen/worktrees/eureka-minsky-omega` and `/home/omen/worktrees/minsky-omega-lab` to edit, estimated LOC, and GPU lock / sanitizer hygiene.
3. **Experimental Protocol:** Exact baseline arm vs treatment arm(s), workload (`AIME 2025`, `TB20` subset/full, or microbenchmark + end-to-end gate), and confound controls.
4. **Pre-Registered Verdict Gates v2 Pass & Kill Thresholds:** Exact numerical pass criteria (accuracy/coverage, speedup, peak KV, drift/memcheck) and immediate kill conditions.
