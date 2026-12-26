# Minsky-Omega v1.0: Transactional Speculation, Shared-Prefix Branching, and Verified Proof Transfer for Hybrid and MoE Language Runtimes

| Provenance Field | Verified Artifact Binding |
|---|---|
| **Campaign Scope** | Five-wave autoresearch campaign across Eureka C11/CUDA (`sm_86`) and `minsky-omega-lab` (`2026-12-26`) |
| **Target Models** | `Gemma-4 26B-A4B-it` (`UD-Q4_K_XL`, 17.09 GB, 25 SWA + 5 folded `K=V` global layers, 128 experts top-8) and `Qwen3.5-9B` (`Q8_0`, 24 Gated DeltaNet layers, 768 value heads, 48.00 MiB FP32 state) |
| **Primary Branches** | `feat/minsky-omega-v1-unified` (`8cc5f3bc`, 13-header master integration), `exp/omega-w1-suffix-batch` (`2607ad63`), `exp/omega-w1-continuation-core-v2` (`f90969ed`), `exp/omega-w1-cognition-bench` (`c28f959`), `exp/omega-w2-turboquant-qjl` (`27f44f70`), `exp/omega-w2-retree-dualgate` (`22101eb1`), `exp/omega-w2-gdn-unroll-v2` (`aef18b27`), `exp/omega-w2-attention-matching` (`9f9f670`), `exp/omega-w3-gdn-deferred-commit` (`2a7bbdf4`), `exp/omega-w3-inv-q-rot` (`5e4b665b`), `exp/omega-w3-world-stm` (`3f7eaa8c`), `exp/omega-w3-proof-witnesses` (`d38dadd1`), `exp/omega-w4-unified-engine` (`3db3b607`) |
| **Primary Receipts** | `omega/receipts/{v1-unified,w1-suffix-batch,w1-continuation-core,w1-cognition,w2-turboquant-qjl,w2-retree-dualgate,w2-gdn-unroll,w2-attention-matching,w3-gdn-deferred,w3-join-hogwild,w3-world-stm,w3-proof-witnesses,w4-unified-engine}/` (17 JSON receipts, aggregate `sha256: 0d2550179757...`) and `omega/astra_reviews/round0..round4_final_signoff.md` (`sha256: 7ffd13355479...`) |
| **Hardware** | Local NVIDIA RTX 3090 (24 GB GDDR6X, 936 GB/s theoretical bandwidth, Ampere `sm_86`) and multi-process Linux (`tmpfs`, Btrfs `FICLONE`, `AF_UNIX`, POSIX `shm_open`) |

## Abstract

Stock language model runtimes treat speculative tokens, parallel reasoning branches, and external tool calls as in-place mutations of a single state buffer. When a draft token misses, a reasoning branch hits a contradiction, or a tool edit fails tests, the runtime either copies hundreds of megabytes of snapshot state or discards reusable intermediate work through blind restarts. We build Minsky-Omega v1.0 around one enforceable architectural invariant: speculation cannot mutate authoritative state until its acceptance condition has been established. On live RTX 3090 silicon (`Gemma-4 26B-A4B`), packing eight diverse branches into unused sliding-window ring slack raises decode throughput from 138.501 to 490.223 tok/s (3.539x, CI90 [3.536x, 3.545x]) with 0 B of added KV. All 8 of 8 preregistered `W1-A` silicon gates pass (`overall_pass: true`). Single-layer two-view inverse query rotation runs in 10.24 us (`2.421e-8` max error, 0 B SWA key writes). On 768 real `Qwen3.5-9B` Gated DeltaNet heads, deferring recurrent writes shrinks seven-step recurrent recovery storage from a 288.00 MiB snapshot ring to a 3.958 MiB rounded innovation log (72.76x smaller). Including retained convolution buffers, total GDN recovery storage is 12.208 MiB (23.59x smaller, 0 FP32 byte differences). On RTX 3090, that deferred log accelerates verification plus commit 2.27x over the snapshot ring (`0.4399` ratio) and 1.56x over backup-replay (`0.6417` ratio). Across Linux processes, checked 232 B proof witnesses discharge obligations at 59,577.74x lower wire traffic than `W1-B`'s 13.82 MB warm KV transfer in 11.62 us median `AF_UNIX` round-trip. Copy-on-write workspaces fork 50-file trees in 341.02 us on `tmpfs` and 1,523.96 us on Btrfs `FICLONE`. All 13 C11/CUDA engine headers co-compile in `feat/minsky-omega-v1-unified` (`8cc5f3bc`, 228,372/228,372 checks, 59/59 zero-spill `sm_86` kernels). Astra Round 4 certifies 11 banked components plus master while holding production solver certification for `W2-3` eight-suffix BPE repair, winner-bound cross-resource publication, and live 2,304-position and solver sessions.

## Contents

1. [The Governing Law of Transactional Speculation](#1-the-governing-law-of-transactional-speculation)
2. [Five-Ceiling Autoresearch Evolution and Eight Falsified Myths](#2-five-ceiling-autoresearch-evolution-and-eight-falsified-myths)
3. [Four Orthogonal Runtime Primitives and Three Ceiling 5.0 Mechanisms](#3-four-orthogonal-runtime-primitives-and-three-ceiling-50-mechanisms)
4. [Verified Silicon, Linux, and CPU-Oracle Scoreboard](#4-verified-silicon-linux-and-cpu-oracle-scoreboard)
5. [Unified Seven-Stage Multi-Process Execution Cycle](#5-unified-seven-stage-multi-process-execution-cycle)
6. [Killed Defaults, Open Boundaries, and Ceiling 6.0 Roadmap](#6-killed-defaults-open-boundaries-and-ceiling-60-roadmap)
7. [Astra Round 4 Final Certification and Artifact Index](#7-astra-round-4-final-certification-and-artifact-index)

---

## 1. The Governing Law of Transactional Speculation

Every rollback bug, memory spike, and wasted reasoning retry uncovered during this campaign traced back to premature mutation of authoritative state. In feed-forward attention, multi-token drafters overwrote base frame pointers on draft rejection (`host/llb_gemma4_mtp.h:1564`), breaking outer continuations. In hybrid recurrent models (`Qwen3.5-9B`), speculative verification overwrote the 48.00 MiB live FP32 matrix `S0` in place, forcing either a 288.00 MiB seven-slot snapshot ring or ill-conditioned inverse unrolling on rejection. In multi-branch agent loops, a challenger branch unconditionally popped a productive algebraic derivation back to token 48 or overwrote a passing workspace on a zero-evidence tie (`tie_prefer_b2`).

Minsky-Omega v1.0 enforces a single transactional law across silicon kernels, cognitive controllers, filesystem workspaces, and inter-process sockets:

> **Governing Law (Ceiling 5.0):** *Speculation cannot mutate authoritative state until its acceptance condition has been established.*

Under this rule, tentative work executes strictly inside unallocated ring slack, register-resident accumulators, immutable virtual KV views, copy-on-write filesystem overlays, or unverified candidate evidence cells. Authoritative state advances only through an atomic commit that checks generation-tagged lineage, numerical or cryptographic invariants, and partial-order evidence dominance. Rejected branches vanish in microseconds by releasing scratch descriptors, while any independently verified lemma or counterexample discovered inside an aborted branch survives inside the monotonic evidence store.

---

## 2. Five-Ceiling Autoresearch Evolution and Eight Falsified Myths

The architecture did not emerge from a single top-down specification. It evolved across five architectural ceilings driven by literature synthesis (`omega/dossiers/frontier_arxiv_twitter.md`), classical computer-science and physics structure (`omega/dossiers/classics_minsky_feynman_math.md`), eleven experimental implementation branches, and five adversarial Socratic audit rounds (`round0` through `round3b`) conducted by `gpt-6.3-astra` (`xhigh` read-only verification).

### 2.1 Eight Campaign Folklore Myths Falsified on Disk (Round 0)

Before writing new kernels, Round 0 audited the existing December 21 codebase (`cafba109`) and counterfactual receipts line by line, falsifying eight standing assumptions in `omega/AUTORESEARCH_LEDGER.md`.

| Standing Folklore Assumption | Verified Ground Truth in Source and Receipts | Architectural Consequence |
|---|---|---|
| Rigid 2,048-token caps killed unbroken proofs on `AIME2025-08` and `AIME2025-17` | Flat `Arm 2` enforced the exact same 2,048-token per-attempt cap and solved both in under 1,800 tokens (1,795 max); `Arm 3A` failed because unconditional `POP` to `pos=48` erased valid intermediate coordinate and area algebra | Replaced blind `POP` with incumbent-preserving selective continuation promotion (`W1-C`) |
| Python adjudication (`Arm 3B`) overwrote 4 valid consensus answers | On `AIME2025-15, 16, 25`, `Arm 3B` never ran alongside `B3A`; it displaced pure reasoning branch `B3A` (`106, 237, 19`). All 4 true Python rescues (`21, 22, 24, 27`) occurred where Flat exited early on wrong 2-of-2 agreement | Separated tool execution from branch displacement and isolated `EXEC_ERROR` from mathematical refutation (`W1-B`, `W1-C`) |
| The 18/30 (60%) AIME union is achievable within budget by naive composition | Replaying `Flat U Arm 3B` with shared Attempt 1 requires 241,002 generated tokens against the 184,320-token suite cap, exceeding 6,144 tokens on 21 of 30 problems | Introduced cost-aware backward proof-obligation pruning and checked lemma reuse (`W3-PIII`) |
| Physical `POP` latency is a runtime bottleneck and `pos=48` rollback copied 0 B | All 81 AIME `POP` calls took 9.23 ms total (0.0054% of extra wall time) while copying 723.56 MB (`73 x 9.83 MB`) of 48-token ring-eviction snapshots; 19 TB20 `POP` calls took 6.92 ms vs 706.24 s extra generation wall | Targeted avoidable branch escalations and shared-prefix MoE decode bandwidth rather than `POP` pointer latency (`W1-A`, `W1-C`) |
| `-52.2%` peak logical KV position on AIME saved `-52.2%` GPU VRAM | `gemma4_minsky_session.c:825` allocated a fixed 520.00 MiB flat buffer (400 MiB SWA ring + 120 MiB folded global KV) in both arms; paged allocation was inactive | Exploited the already-allocated `C - W = 1,024` SWA ring slack for 0 B eight-branch suffix batching (`W1-A`) |
| TB20 `Arm D` Branch 2 expanded task solve coverage | Branch 1 alone solved 7/20 tasks; Branch 2 burned 96,729 tokens across 19 tasks, added 0 unique solves, wasted 59,950 tokens escalating 13 clean `max_turns` stops, and lost `git-leak-recovery` via `tie_prefer_b2` | Enforced incumbent preservation on ties (`D2` recovers `7/20`) and live workspace-diff escalation (`W1-C`, `W3-2`) |
| `llb_gemma4_paged.h` and `llb_gemma4_mtp.h` compose directly | MTP kernels take raw flat `kv_k`/`kv_v` pointers without page-table indirection and hard-reset `frame_id=0` on draft rejection | Unified flat ring-slack, tree attention, and multi-segment views under explicit `LlbExecPlan` addressing (`W2-3`, `W3-PII`) |
| Folded global `K=V` + RoPE rebasing gives exact interior KV deletion | Scalar `attn_k_norm` (`0.06006..0.06348`) makes uniform phase shifts exact, but deleting interior span `B` from `A, B, C` leaves stale causal representations `h_C(A, B, C) != h_C(A, C)` | Restricted zero-error claims to uniform segment shifts (`W3-PII`) and gated lossy interior compaction by logit KL (`W2-5`) |

### 2.2 Trajectory Across the Five Architectural Ceilings

| Ceiling Stage | Architectural Focus | Key Breakthroughs Built | What Adversarial Review Broke or Demoted |
|---|---|---|---|
| **Ceiling 1.0 (Baseline Stack)** | LIFO `PUSH/POP/COMMIT` KV frames, folded `K=V` global cache, 4L MTP drafter, `DECJZ` register VM | Sub-millisecond LIFO rollback and 50% folded global KV footprint on `Gemma-4 26B-A4B` | Found `vm->R_taint_mask` rollback bug (`llb_minsky_jump.h:500`), 9 fragmented state structs, destructive `POP` on AIME, and `tie_prefer_b2` regression on TB20 |
| **Ceiling 2.0 (Wave 1 Foundation)** | Shared-prefix MoE silicon batching, sealed continuations, 4-state evidence lattice, `OECP-2` Merkle delta wire | `W1-A` (`2607ad63`) live RTX 3090 `8/8` gates PASS (`overall_pass: true`), 3.539x (`490.223 tok/s`) `B=8` diverse & 3.540x (`491.237 tok/s`) `G4AgencyBank` in `0 B` added KV; `W1-B` 128 B `LlbContinuation` + Belnap CvRDT + 94.52% `OECP-2` warm wire cut; `W1-C` zero-imputation forensic replay | Caught missing `disk_summary` imputation in historical TB20 logs (`33/39` branches kept `UNKNOWN`) and upgraded `W1-A` Run 1 convergent censor prompt + `B=1` `Q8_SPLIT` linear dispatch + matched `0.985x` fast-KL gate in `2607ad63` |
| **Ceiling 3.0 (Wave 2 Geometry & Algebra)** | Unbiased quantized KV, adaptive tree speculation, reversible recurrent unrolling, `K=V`-manifold compaction | `W2-2` `H-Q8_0+1b QJL` (`0/120` synthetic router flips) + `TQ-3.5` (`2.1875 KiB/tok`); `W2-3` `ReTree` (`18/18` zero-spill); `W2-4` selective GDN unroller; `W2-5` `COMMIT_COMPACT` (`+1` FP16 `beta_j`/slot) | Exposed 1-step condition estimator underestimate (`335` vs true `10,000` on alternating orthogonal keys) in `W2-4` v1, duplicate Python Belnap selector drift, `3.5-bit` active SWA router collapse (`92/120` flips), and `1.6905` KL at `m=64` in `W2-5` |
| **Ceiling 4.0 (Via Negativa Collapse)** | Collapse 11 subsystems into 4 orthogonal authorities | Sealed `LlbContinuation` (128 B), unified `LlbExecPlan` (408 B), single C11 `LlbEvidenceStore` (`ctypes` `.so` bridge), and atomic `PUBLISH_IF_CURRENT` + Linux CoW World STM (`W3-2`) | Identified remaining pre-commit mutations: `W2-4` inverse complexity vs forward logging, `37.50 MiB` physical SWA key writes during `JOIN`, and `13.82 MB` KV transfers for routine lemma sharing |
| **Ceiling 5.0 (Waves 3 & 4 Synthesis)** | Non-mutating speculation and verified proof transfer | **Primitive I:** Deferred GDN state commit (`3.958 MiB` recurrent log / `12.208 MiB` total GDN+conv, `2.27x` RTX 3090 speedup, `W3-PI`). **Primitive II:** Inverse query rotation (`0 B` SWA key writes, `W3-PII`). **Primitive III:** Backward proof DAG + `232 B` `OECP-2` proof witnesses (`11.62 us` RTT, `W3-PIII`). Unified in `feat/minsky-omega-v1-unified` (`8cc5f3bc`, `13/13` headers) | Round 3A/3B/4 verified 4 live RTX 3090 + 4 Linux + 3 CPU/armed banks (`8cc5f3bc`), while flagging `W2-3` leading-space BPE suffix collision (`sfx[0]==236743`) and `W4` (`3db3b607`) pre-Round-3B snapshot & cross-resource ownership scope for Ceiling 6.0 |

---

## 3. Four Orthogonal Runtime Primitives and Three Ceiling 5.0 Mechanisms

Rather than layering eleven separate controllers onto the engine, Ceiling 4.0 and Ceiling 5.0 factor the runtime into four non-overlapping state authorities and three zero-mutation execution mechanisms. Each component exists because a simpler design failed under a concrete physical or algebraic constraint.

### 3.1 Sealed 128-Byte Continuation Authority (`LlbContinuation`)

Previously, nine structs across four headers independently tracked KV cursors, recurrent slots, MTP draft anchors, register-VM state, and unconsumed next tokens. Partial errors during forced jump spans restored `vm->R` while leaking `vm->R_taint_mask` (`llb_minsky_jump.h:500`). `host/llb_continuation.h` replaces those scattered cursors with one 128-byte generation-checked `LlbContinuation` handle sealing `(kv, recurrent, tokens, program, vm, controller, anchor, policy, workspace, evidence, numeric_contract, logical_pos, next_token)` at the exact boundary where `KV(F) = Forward(x_0, ..., x_{p-1})` and `next_token` remains unconsumed. A monotonic external work meter charges every physical GPU token and rollback even after `llb_abort`, and 10,000 adversarial ABA stale-reference probes produce 0 dangling hits (`W1-B`).

### 3.2 Virtual Multi-Branch Execution Plan (`LlbExecPlan` and Ring-Slack Batching)

Decoding `Gemma-4 26B-A4B` (`Q4_K_XL`) at `B=1` streams 3.483 GB of active weights per token: 1.793 GB shared trunk, 0.784 GB `Q8_0` tied LM head (22.5%), and 0.906 GB for 8 of 128 experts. That single-branch pass achieves 2.34 FLOP/B against the RTX 3090's 936 GB/s ceiling. Meanwhile, the flat SWA ring already allocates 2,048 slots while attention reads a 1,024-token window, leaving 1,024 allocated ring slots idle behind any sealed prefix `p`.

`G4SuffixBatch` (`W1-A`) packs 8 concurrent branches of depth 64 (512 total tokens inside 1,024 slack slots) directly into that idle slack with 0 B of added KV. Exhaustive enumeration verified 46,340 of 46,340 `(B, D, p)` combinations overlap-free. To obtain greedy reasoning diversity without CUDA graph resets (`g4_rt_attach_lora`), `G4AgencyBank` applies a 61,440 B (7,680 B per lane) BF16 Hadamard `H_128` router bias across mid-band layers 6 through 24. Reprocessing the final prefix token diverges step-0 predictions across all 8 lanes. `LlbExecPlan` (408 B, wrapping the 320 B `LlbKvView` and 88 B `LlbFrontier`) unifies this addressing across suffix batches, ancestor-masked `ReTree` speculation (`W2-3`), and multi-segment `JOIN` views (`W3-PII`).

### 3.3 Ceiling 5.0 Primitive I: Deferred GDN Recurrent State Commitment

In hybrid recurrent-attention models (`Qwen3.5-9B`, 24 Gated DeltaNet layers, 32 value heads, 16 key heads, `hd = 128`), each token updates a 48.00 MiB FP32 state matrix via `S_{t+1} = alpha_t * S_t + delta_t * k_t^T`, where `delta_t = beta_t * (v_t - (alpha_t * S_t) * k_t)`. Retaining an FP32 snapshot ring across `M = 7` speculative steps consumes 288.00 MiB of extra VRAM and 384.00 MiB of full-accept state traffic. Conversely, unrolling `S_{t+1}` backward via Sherman-Morrison division by `(1 - beta_t * ||k_t||^2)` (`W2-4`) explodes numerically on real fast-decay eraser heads (`alpha = 0.000328`) and multi-step alternating orthogonal keys (`||L^{-1} D||_2 > 1.78e5` at `L = 7`), requiring a certified FP64 Gerschgorin QR upper-bound guard and `S0` fallback.

Ceiling 5.0 Primitive I (`host/llb_qwen_gdn_deferred.{h,cuh}`, `W3-PI`) inverts the dataflow. During `M`-step speculative verification, `q4_gdn_deferred_verify_cuda` treats `S0` as strictly read-only, evolves `S_t` in registers, and logs the rounded tuple `(k_t, alpha_t, delta_t)` at 592,896 B/tok (3.958 MiB at `M=7`). Once acceptance length `r` is known, `q4_gdn_deferred_commit_cuda` (580 B shared memory per block, 40 registers, 0 B spill) replays `r` steps into `S0` using identical `__fmul_rn` and `__fmaf_rn` rounding (0 B written on `r=0` abort). By induction on `t`, forward replay from `S0` produces 0 FP32 byte differences (`memcmp == 0`) with zero matrix inversions and zero condition-number sensitivity.

### 3.4 Ceiling 5.0 Primitive II: Inverse Query Rotation for Immutable Multi-Segment `JOIN`

Splicing `K` parallel branch suffixes into a shared arbiter view (`JOIN`) shifts each branch segment `s` by a uniform logical offset `Delta_s`. Physical key rebasing (`W2-1`) rewrites all relocated SWA keys in FP16 (39,321,600 B, or 37.50 MiB for 192 tokens across 25 SWA layers, costing 42.01 us of ideal HBM traffic). That in-place rewrite mutates shared buffers and prevents two concurrent arbiters from viewing the same branch at different offsets.

Ceiling 5.0 Primitive II (`host/llb_kv_view.h`, `host/llb_gemma4_join_hogwild.{h,cuh}`, `W3-PII`) exploits `SO(2)` orthogonality of rotary embeddings:

```text
Q^T (R_{Delta_s} K_j) = (R_{-Delta_s} Q)^T K_j
```

Instead of rewriting cached keys, `g4j_flash_decode_256_inv_qrot_b` (64 registers, 5,136 B shared memory, 0 B spill) counter-rotates the query vector by `-Delta_s` in SRAM. That transform costs 307,200 FLOP per segment per query while reading immutable SWA key pages with 0 B of SWA key writes. Folded global `K=V` layers already store unrotated normalized `V` and apply virtual logical positions on the fly. Both SWA and global KV segments therefore stay 100% read-only across concurrent multi-agency views, Attention Sink / Parallel Encoding (`APE`) alignment, 1-bit Portal masking, and lock-free Hogwild! ring publication.

### 3.5 Single C11 Evidence Lattice and Ceiling 5.0 Primitive III: `232 B` Transferable Proof Witnesses

When parallel agents collaborate or challenge an incumbent answer, naive voting and unverified self-reports fail in two opposite ways. Tool syntax failures (`EXEC_ERROR`) falsely refute valid math candidates, while unverified `print(x)` statements falsely claim `VERIFIED_SUPPORT`. Migrating warm KV state over `OECP-2` for a 64-token branch suffix still transmits 13,822,036 B (13.82 MB) in 41.838 ms median wall time (`W1-B`). That full KV transfer is unnecessary when a peer only needs a verified intermediate lemma or counterexample.

Minsky-Omega unifies Python and C11 cognition on a single C11 `LlbEvidenceStore` (`libllb_evidence.so`, `sha256: 9e2946b1...`) implementing a 4-state Belnap lattice (`UNKNOWN`, `SUPPORTED`, `REFUTED`, `CONFLICTED` -> `NO_WINNER`) and dependency-directed backtracking (`DDB`) nogood bitmasks. The C11 boundary enforces an unverified event allowlist (`{CANDIDATE_SUPPORT, MATH_REFUTATION, EXEC_ERROR}`), `problem_cid` goal binding, and a sparse-safe bijective `CanonicalWitnessRegistry` (0 through 63). Ceiling 5.0 Primitive III (`llb_proof_dag.h`, `W3-PIII`) adds an acyclic backward And-Or proof-obligation DAG (`LLB_PDAG_COST_OPTIMAL` vs `LLB_PDAG_COST_BOUND_EXHAUSTED`) and a fixed 232-byte `OECP-2` opcode-11 proof-witness frame:

```text
[32 B Oecp2Header] + [32 B goal_cid] + [32 B world_cid] + [32 B checker_cid]
+ [40 B LlbEvidenceEvent] + [48 B witness_body] + [16 B SHA-256 seal128] = 232 B
```

Only witnesses passing deterministic C11 `Check(goal_cid, world_cid, checker_cid, payload) == LLB_CHK_OK` (including problem-CID binding, UB-free checked 128-bit arithmetic, and independent expected-oracle binding in `LLB_CHK_PATCH_BUILD_TEST`) can mint `VERIFIED_SUPPORT`. Routine obligation discharge exchanges 232 B certificates in 11.62 us median `AF_UNIX` round-trip latency (59,568.88x smaller against the 13,819,980 B warm transfer baseline, or 59,577.74x against `W1-B`'s 13,822,036 B warm transfer). When prerequisites already exist at the receiver, certificates avoid full KV migration, reserving `OECP-2` Merkle-KV delta transfer strictly for genuine trajectory resumption.

### 3.6 Transactional Linux CoW Workspace STM (`llb_world_stm.h`)

Code-editing agents mutate real directories, compilers, and build artifacts alongside KV caches. `host/llb_world_stm.h` (`W3-2`) couples each `LlbContinuation` to an isolated Linux copy-on-write filesystem transaction (`tmpfs` hardlink CoW or Btrfs `FICLONE` reflink CoW). It enforces `O_NOFOLLOW` typed descriptor validation, reserved `.wstm*` metadata protection, and read-set, write-write, and phantom-directory conflict detection. Stale-world aborts automatically record `DDB` nogoods, and a durable pre-image undo journal recovers multi-file commits across mid-publication `SIGKILL` crashes.

---

## 4. Verified Silicon, Linux, and CPU-Oracle Scoreboard

To preserve strict epistemic clarity, the scoreboard separates **Live RTX 3090 Silicon** measurements, **Live Multi-Process Linux** measurements, and **CPU Oracle + NVCC `sm_86` Zero-Spill Armed-GPU** results. Every number below comes verbatim from its persisted JSON receipt under `omega/receipts/`.

### 4.1 Live RTX 3090 Silicon (`W1-A`, `W3-PI`, `W3-PII`, `W2-2` on `sm_86`)

All four live silicon suites executed under dual house locks (`flock /tmp/bend-bench.lock` + `/tmp/llb-gpu-bench.lock`) with `0` CUDA memory errors under `compute-sanitizer --tool memcheck`.

#### 4.1.1 `W1-A` Shared-Prefix Ring-Slack Suffix Batching (`Gemma-4 26B-A4B Q4_K_XL`, `2607ad63`, `8/8` Gates `PASS`)

Measured at `ctx = 4,096` (`D = 64`, 7 interleaved rounds, 4,000-resample paired block bootstrap, seed `20261016`, 0 B added KV, 8.185 MiB non-KV scratch, 61,440 B `G4AgencyBank`, 18/18 zero-spill `g4s_*` `sm_86` kernels; receipt `omega/receipts/w1-suffix-batch/w1_suffix_batch_receipt.json`, `overall_pass: true`).

| Arm (`ctx = 4,096`, `D = 64`) | Aggregate `tok/s` | Speedup vs Serial `B=1` | Paired CI90 | Mean Unique Experts `U_B` | Unique 64-Tok Trajectories (`div64`) | Gate Status |
|---|---:|---:|---|---:|---|---|
| Serial `B=1` baseline | 138.501 | 1.000x | Reference | 8.000 / 128 | 1 (`0.0000`) | Reference |
| Suffix `B=1` (`Q8_SPLIT` linear dispatch) | 136.843 | 0.988x | `[0.988x, 0.989x]` | 8.000 / 128 | 1 (`0.0000`) | PASS (`-1.18% <= 3.0%` limit) |
| Diverse `B=4` (`alpha = 0.00`) | 344.981 | 2.490x | `[2.489x, 2.495x]` | 22.215 / 128 | 4 / 4 (`0.9609`) | PASS (`>= 1.20x` gate) |
| Identical `B=8` (`alpha = 0.00`) | 538.760 | 3.890x | `[3.888x, 3.900x]` | 8.000 / 128 | 1 (`0.0000`) | PASS (roofline upper anchor) |
| **Diverse `B=8` (`alpha = 0.00`)** | **490.223** | **3.539x** | **`[3.536x, 3.545x]`** | **27.430 / 128** | **8 / 8 (`0.9308`)** | **PASS (`46.9%` below uniform `51.62` experts)** |
| **Agency `B=8` (`alpha = 0.35`, `H_128` `[6..24]`)** | **491.237** | **3.540x** | **`[3.532x, 3.542x]`** | **27.562 / 128** | **8 / 8 (`0.7651`)** | **PASS (`8/8` greedy diversity, `+0.13` experts)** |
| Agency `B=8` (`alpha = 0.15`, `H_128` `[6..24]`) | 503.171 | 3.632x | `[3.623x, 3.634x]` | 22.960 / 128 | 8 / 8 (`0.7015`) | PASS |
| Diverse `B=8` @ `ctx = 512` (vs `152.866`) | 520.987 | 3.408x | `[3.407x, 3.413x]` | 37.802 / 128 | 8 / 8 (`0.9693`) | PASS |
| Diverse `B=8` @ `ctx = 8,192` (vs `128.716`) | 423.579 | 3.288x | `[3.286x, 3.290x]` | 33.516 / 128 | 8 / 8 (`0.9721`) | PASS |

Exactness, censor, numerical parity, and lifecycle gates all passed (`8/8`). Twelve differential cases (420 transitions), lane permutation, and sibling token or `NaN` poison all recorded 0.000e+00 maximum logit error. Sixteen parent aborts copied 0 B in 18.836 us median, and 48 winner promotions across ring wrap matched bit-for-bit (18.706 us lane 0, 57.529 us lane 7 at depth 64). Compile-on-pop repulsive bias (`G4AgencyBank` on open-ended LRU prompt) passed with 0 CUDA graph resets, 0 of 32 tiny-eta flips (stability certificate), and 18 of 32 strong-eta greedy escapes (`step0_logit_shift = 2.140`, `step0_U_B = 9.533`). On the 32-position teacher-forced fast-mode diagnostic (distinct from the full 2,304-position `v2core.py` battery), KL ratio against the shipped fast floor measured 0.985x (`3.004e-2` vs `3.050e-2`, `<= 1.25x` gate).

#### 4.1.2 `W3-PI`, `W3-PII`, and `W2-2` Live RTX 3090 Silicon Proofs

| Silicon Suite & Commit | Live RTX 3090 Hardware Measurements | `compute-sanitizer` & Gate Verdict |
|---|---|---|
| **`W3-PI` Deferred GDN State Commit** (`exp/omega-w3-gdn-deferred-commit` @ `2a7bbdf4`, `w3_gdn_deferred_rtx3090_receipt.json`) | Live GPU Gate A: **8/8** prefixes (`r in {0..7}`) & **7/7** `out_seq` bit-exact (`0` FP32 byte diff), `2/2` GPU neg controls. Live GPU Gate C (`M=7`, `15` paired blocks; receipt stores derived block ratios): pooled vs Floor A (`288 MiB` `S_ring`) = **0.4399 (`2.27x` faster), CI90 `[0.4357, 0.4436]`** (`r=1: 0.3975`, `r=4: 0.4066`, `r=7: 0.5155`); pooled vs Floor B (`48 MiB` `S0` backup+replay) = **0.6417 (`1.56x` faster), CI90 `[0.6370, 0.6460]`** (`r=1: 0.4859`, `r=4: 0.4940`, `r=7: 0.9450`) | **`0` memcheck errors**; **`PASS_SPEED`** (**3.958 MiB** recurrent log = **72.76x** vs `S_ring`; **12.208 MiB** total GDN+conv recovery = **23.59x**) |
| **`W3-PII` Inverse Query Rotation** (`feat/minsky-omega-v1-unified` @ `ef188c83` / `8cc5f3bc`, `w3_inv_qrot_rtx3090_receipt.json`) | Live `15.91 GiB` `Gemma-4 26B-A4B-it` loaded (`0 B` added KV, `2,952 B` scratch): flat `LlbKvView` token check (`ref=100, view=100`); `B=2` concurrent MultiView (`Delta=+24, +96` on seeded layer-0 `1.50 MiB` immutable SWA keys, `8,192` outputs) **`max_err = 2.421e-8`**, `keys_imm=1` (`0 B` writes), single-layer flash-decode **`10.24 us`** (excluding reduction; separate scope from 25-layer `3x64` physical rebase **`55.30 us`** and `1024`-tok **`273.41 us`**) | **`0` memcheck errors**; **PASS** (unrotated neg-control diff `(7.331e-2, 5.123e-2)` caught; `VERIFIED-BANK`) |
| **`W2-2` `H-Q8_0+1b QJL` & `TQ-3.5`** (`exp/omega-w2-turboquant-qjl` @ `27f44f70`, `w2_qjl_rtx3090_receipt.json`) | Generated head-0 tensors on RTX 3090: SWA `H-Q8_0+1b QJL` (`W=1,024`) GPU-vs-CPU max diff **`1.257e-8`**; Global Folded `TQ-3.5` (`2.1875 KiB/tok`, `ctx=4,096`) GPU-vs-CPU max diff **`1.025e-5`**, split-K kernel mean **`341.67 us`** (100 launches, excluding host reduction) | **`0` memcheck errors**; **PASS** (`VERIFIED-BANK` optional codec; full 30L perplexity unmeasured) |

### 4.2 Live Multi-Process Linux Substrate (`W1-B`, `W3-2`, `W3-PIII`, `W4`)

All rows below executed as real multi-process Linux binaries (`fork()`, `AF_UNIX`, POSIX `shm_open`, `tmpfs`, Btrfs `FICLONE`, `gcc` child compilation) verified under Clang-21, GCC-15, `ASan+UBSan+LSan`, `Valgrind`, and `Cppcheck` with `0` GPU calls.

| Subsystem & Commit | Key Measured Outcomes (Live Linux) | Verification & Security Receipts |
|---|---|---|
| **`W3-PIII` Proof Witnesses & Backward DAG** (`d38dadd1`) | **232 B** wire envelope (**59,568.88x** vs `13,819,980 B` warm baseline, **59,577.74x** vs `W1-B` `13,822,036 B`, **1,085,117.98x** vs `251.75 MB` cold folded KV); live 3-process `AF_UNIX` RTT **p50 = 11.62 us** (`min 9.16 us`, `p95 14.62 us`, `mean 12.33 us`, `N = 1,000`); shared DAG work cut **6,500 -> 1,500 (-76.92%) -> 300 (-95.38%)**; Astra 17-goal DAG `BOUND_EXHAUSTED` (`7,200` @ `4,096` cap) vs `OPTIMAL` (**5,200** complete) | `1,856/1,856` (100%) 1-bit tamper rejected unmutated; `105/105` (100%) fake `print(x)` rejected; C11 allowlist + `problem_cid` + Round 3B §7 sparse-safe witness registry (`98/98` C11 + `16/16` Python tests PASS) |
| **`W1-B` `LlbContinuation`, Belnap CvRDT & `OECP-2`** (`f90969ed` + `8cc5f3bc`) | **128 B** `LlbContinuation`; cold `ctx=4,096` folded `K=V` cuts global KV payload **50.00%** (`83.89 MB -> 41.94 MB`, full wire `293.69 -> 251.75 MB`, `-14.28%`, `911.74 -> 769.46 ms`); warm `D=64` Merkle delta cuts wire **94.52%** (`252.40 -> 13.82 MB`, `9` objects, **41.838 ms** median); POSIX `shm_open` `42,980 B` control wire (`43.077 ms`) | `23,977/23,977` standalone (`f90969ed`) & `23,980/23,980` unified (`8cc5f3bc`, incl. Round 3B §1 `tx_spoof_conf`) PASS; `0/10,000` ABA hits; `100/100` CvRDT permutations; `30/30` tamper rejections |
| **`W3-2` Linux CoW World STM** (`3f7eaa8c` + `8cc5f3bc`) | 50-file (`5 MiB`) workspace fork: **`tmpfs` hardlink CoW p50 = 341.02 us** (**2,932.4x** vs `1,000 ms` container; write `24.97 us`, abort `231.11 us`, commit `14.70 ms`); **Btrfs `FICLONE` CoW p50 = 1,523.96 us** (**656.2x**; write `84.51 us`, abort `1,015.01 us`, commit `15.93 ms`); rootless `overlayfs` probed (`errno = 1 EPERM`) | `79/79` standalone (`3f7eaa8c`) & `83/83` unified (`8cc5f3bc`, Round 3B §6 `.wstm*` ban + startup journal replay + `fsync`) + `100/100` torture episodes PASS (`20/20` `SIGKILL` crash recoveries) |
| **`W4` Scoped 7-Stage Demo & `v1-unified` 13-Header Master** (`3db3b607` / `8cc5f3bc`) | `W4` (`3db3b607`, embedding pre-Round-3B snapshots `f90969ed/82d2f95f/5e4b665b/3f7eaa8c/f32a63bd` on constructed GDN/token fixtures) runs 7-stage loop across **4 `fork()`ed OS processes**; `feat/minsky-omega-v1-unified` (`8cc5f3bc`, `host/llb_minsky_omega.h`) co-compiles all **13/13 headers** (`51/51` umbrella checks) and **59/59 zero-spill `sm_86` CUDA kernels** | `W4`: `92/92` checks PASS (`Valgrind` + `ASan` 5-proc clean). `v1-unified`: **76,170/76,170** Clang-21 & GCC-15 + **75,981/75,981** `ASan+UBSan+LSan` (**228,372/228,372** total checks across `46/46` runs; `W2-3` 8-suffix BPE token fix remains open for GPU) |

### 4.3 CPU Oracles, Real-Weight Audits, and Zero-Spill Armed-GPU Builds (`W3-PI`, `W3-PII`, `W2-2..5`, `W1-C`)

| Deliverable & Branch | Verified Mechanism & CPU / Real-Weight Numbers | NVCC `sm_86` Spill & Silicon Queue Status |
|---|---|---|
| **`W3-PI` Deferred GDN State Commit** (`exp/omega-w3-gdn-deferred-commit` @ `2a7bbdf4`) | `592,896 B/tok` rounded `(k_t, alpha_t, delta_t)` log; at `M=7`: **3.958 MiB** log (**72.76x** smaller than `288.00 MiB` `S_ring`), `12.208 MiB` total recovery (`<= 13 MiB` gate), **-55.27%** modeled full-accept state traffic (`171.75` vs `384.00 MiB`); **0 FP32 byte diffs (`memcmp == 0`)** across `17/17` CPU prefixes & `8/8` GPU prefixes on all `768` real `Qwen3.5-9B` heads + `128` `alpha=0.000328` erasers (`59/59` CPU checks PASS) | **7/7 zero-spill `sm_86` kernels**; **LIVE RTX 3090 `PASS_SPEED` (`2.27x` vs Ring, `1.56x` vs Backup-Replay, `0` memcheck errors)** |
| **`W3-PII` Inverse Query Rotation & `LlbExecPlan`** (`exp/omega-w3-inv-q-rot` @ `5e4b665b` / `ef188c83`) | **0 B** SWA key writes (eliminating `37.50 MiB` / `55.30 us` measured 192-tok key rebase); `408 B` `LlbExecPlan`; 3-branch APE `JOIN` CPU max err **3.350e-5**; 4-worker Hogwild! **1.824e-5** (`0` partial reads); 1-bit Portal poison **0.0** (`55/55` CPU checks PASS) | **9/9 zero-spill `sm_86` kernels**; **LIVE RTX 3090 `B=2` MultiView `10.24 us/layer`, `max_err = 2.421e-8`, `0 B` writes, `0` memcheck errors** |
| **`W2-4` Selective GDN Unroller Comparator** (`exp/omega-w2-gdn-unroll-v2` @ `aef18b27`) | Certified FP64 + Gerschgorin + Householder QR upper-bound guard catches 3-key counterexample (`1000.00008859 >= 1000.00008853` true `||L^{-1}D||_2`), spills fast-decay heads (`20.496 MB` @ 96-cap = `14.73x` vs `301.99 MB` live-6 ring), exact `S0` fallback when `>96` heads exceed threshold (`468/468` checks PASS) | **4/4 zero-spill `sm_86` kernels**; Astra Round 3B **`VERIFIED-BANK (CPU/Armed-GPU)`** as certified mathematical comparator (retired as default in favor of `W3-PI`) |
| **`W2-3` Cost-Aware `ReTree` & Keyed `DualGate`** (`exp/omega-w2-retree-dualgate` @ `22101eb1` / `8cc5f3bc`) | Kraft-Bayes selector `argmax_j [E_j(x) - rho * T_j]` with `LIN4`/`LIN6` escape routes (`+23.81%` Monte Carlo emit vs `LIN4`); continuation-keyed `DualGate` (`0 B` target KV writes); `83/83` CPU checks + Astra independent `59,392/59,392` topology/ring & `1,218/1,218` full-width attention checks PASS | **18/18 zero-spill `sm_86` kernels**; **`VERIFIED-BANK (CPU / ARMED-GPU)`** (GPU clearance held for 1-line `gemma4_retree_bench.c:1397` leading-space BPE token `236743` fix) |
| **`W2-2` `H-Q8_0+1b QJL` SWA & Block `TQ-3.5` Global** (`exp/omega-w2-turboquant-qjl` @ `27f44f7`) | `H-Q8_0+1b QJL` SWA (`114.063 MiB` vs `200.000 MiB` FP16 @ `W=1,024`): **0/120** synthetic 128-expert top-8 MoE router flips, **144.8x** lower step-0 KL (`2.567e-5` vs `3.718e-3` unrotated `Q8_0`); block `TQ-3.5` folded global KV: **2.1875 KiB/tok** (**9.14x** vs dual FP16, **4.57x** vs folded FP16, `280.00 MiB` @ `128k` ctx) (`27/27` CPU checks PASS) | **3/3 zero-spill `sm_86` kernels**; **LIVE RTX 3090 parity (`1.257e-8` SWA, `1.025e-5` `TQ-3.5`, `341.67 us/layer`, `0` memcheck errors)** |
| **`W2-5` `K=V`-Manifold `COMMIT_COMPACT`** (`exp/omega-w2-attention-matching` @ `9f9f670`) | Adds `1` FP16 mass bias `beta_j` per folded `K=V` anchor (`+64 B` @ `m=32`, `31.94x` byte cut): wins all 3 iso-byte budgets in `hd=512` Suite 1 (**1.53x, 1.54x, 3.50x** lower OOD L2 error vs decoupled AM) and wins live CPU `Gemma4ForCausalLM` at `32.1 KiB` (**KL 2.3537** vs `5.4561` H2O & `3.3853` decoupled AM, **16/16** clues vs `7/16` decoupled AM @ `16.0 KiB`) | Optional extreme-context eviction operator (`0` GPU calls; demoted from default due to `1.6905` downstream logit KL at `m=64`) |
| **`W1-C` Belnap & De-Anchoring Cognition Harness** (`exp/omega-w1-cognition-bench` @ `c28f959`) | Zero-imputation forensic replay (`33/39` missing TB20 `disk_summary` kept `UNKNOWN` -> `0.0%` strict offline `D1` savings; `D2` incumbent-preserving tie rule rescues `git-leak-recovery` **6/20 -> 7/20**); isolated physical `POP` breaks **9/12 (75.00%)** wrong Flat early-exit AIME consensuses (incl. **4/4** Python rescues) while preserving **6/7 (85.71%)** true early exits | Astra Round 1D **`APPROVED-FOR-GPU`** (banked for dedicated follow-on RTX 3090 `W1B` AIME & TB4 Podman run) |

---

## 5. Unified Seven-Stage Multi-Process Execution Cycle

Wave 4 (`omega/w4_unified_engine/llb_minsky_omega_v1.h` and `test_minsky_omega_v1_e2e.c` on `exp/omega-w4-unified-engine` @ `3db3b607`) provides a scoped four-process integration demonstration across seven embedded pre-Round-3B header snapshots (`f90969ed`, `82d2f95f`, `5e4b665b`, `3f7eaa8c`, `f32a63bd`), while `feat/minsky-omega-v1-unified` (`8cc5f3bc`) unifies all 13 hardened engine headers in one translation unit.

```text
[1. RESERVE]   Seal 128 B LlbContinuation + 408 B LlbExecPlan (ring-wrap guard) + CoW World STM fork (117..223 us)
      |
      v
[2. EXECUTE]   3 forked OS workers run M=8 deferred GDN verify on seeded 48 MiB S0 (0 B mutated) + branch CoW edits
      |
      v
[3. INTERRUPT] Supplied low margin (0.042 at step 5) -> 0 B SWA write Inv-Q-Rot multi-view (err <= 4.29e-6) + 1b Portal mute
      |
      v
[4. PROPAGATE] 232 B AF_UNIX proof witnesses (696 B) -> 10/10 fake/tampered rejected; DAG cost cut 6,500 -> 300 (-95.38%)
      |
      v
[5. SELECT]    C11 Belnap selector picks verified claim 1337, excludes CONFLICTED 777, charges 840 accounting tok
      |
      v
[6. PUBLISH]   Bit-exact r=5 48 MiB GDN commit (memcmp == 0) + FAST/MERGED CoW commits + WW conflict -> DDB nogood 0x4
      |
      v
[7. MIGRATE]   0 B routine KV moved by design; on-demand OECP-2 Merkle delta (3.45 MB) restores fixture at pos=48, tok=1337
```

Each transition in `omega/receipts/w4-unified-engine/w4_unified_e2e_receipt.json` (`92/92` checks PASS) exercises real OS processes alongside explicit scope boundaries identified in Astra Round 4 §6:

1. **Stage 1 (`RESERVE`):** Forks three child continuations (128 B each), rejects an overlapping modulo-ring Hogwild! reservation (`(64, 4, 672, 2047)`), and snapshots three CoW sandboxes in 223.36 us, 141.11 us, and 117.16 us.
2. **Stage 2 (`EXECUTE`):** Runs three concurrent `fork()`ed OS workers across a seeded 768-head `Qwen3.5-9B` GDN fixture (128 forced `alpha=0.000328` erasers, 8 steps) while mutating 0 B of `S0` and 0 B of the base workspace.
3. **Stage 3 (`INTERRUPT`):** Evaluates a harness-supplied low margin (0.042 at step 5) across two simultaneous `Inv-Q-Rot` views (`Delta=16` err 4.292e-6, `Delta=48` err 3.625e-6, 0 B SWA writes). A 1-bit Portal mask mutes 16 poisoned Worker 3 tokens.
4. **Stage 4 (`PROPAGATE`):** Exchanges three 232 B `OECP-2` witness frames (696 B, while Worker 1 also sends 4,743,168 B of deferred GDN log data over its worker socket). The verifier rejects 10 of 10 fake-`print(x)` or 1-bit tampered frames and a piecewise `9999` wrong-oracle patch. Refuting conjecture 777 records `DDB` nogood `0x1`, and two verified lemmas cut remaining optimal DAG work from 6,500 to 1,500 to 300 (-95.3846%).
5. **Stage 5 (`SELECT`):** Queries the C11 Belnap selector (`CONFLICTED` claim 777 excluded, verified claim 1337 selected) while the monotonic work meter retains 544 aborted accounting tokens inside the 840-token total (2 rollbacks).
6. **Stage 6 (`PUBLISH`):** Materializes the `r=5` GDN prefix into 48.00 MiB `S0` (`memcmp == 0` over 50,331,648 B) and commits Worker 2 (`LLB_WSTM_COMMIT_FAST`) plus a disjoint sibling (`LLB_WSTM_COMMIT_MERGED`) with a real `gcc` build. Stale Worker 3 aborts (`LLB_WSTM_ABORT_WW_CONFLICT` -> `DDB` nogood `0x4`). Because `W4` commits Worker 2's filesystem alongside Worker 1's GDN log before continuation publication, binding all resources to one winning `branch_id` under crash-recoverable cross-resource commit is scheduled for Ceiling 6.0.
7. **Stage 7 (`MIGRATE ON DEMAND`):** Routine cooperation moves 0 B of KV by construction. On-demand resumption forks a remote daemon, deduplicates 4 shared prefix pages, transfers 3 wanted Merkle delta objects (3,446,214 B wire), and rejects a spoofed `0x0`-premise `PUBLISH_IF_CURRENT`. The remote store restores the KV fixture bit-exactly at `logical_pos=48` (`next_token=1337`, without subsequent live LLM decode).

---

## 6. Killed Defaults, Open Boundaries, and Ceiling 6.0 Roadmap

Under Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`), negative results and bounded demotions carry equal architectural weight with kept mechanisms.

### 6.1 Retired Defaults and Demoted Mechanisms

| Retired or Demoted Idea | Quantitative Evidence for Retirement or Demotion | Final Disposition |
|---|---|---|
| **Selective Inverse GDN Unrolling as Default Rollback (`W2-4`)** | V1 1-step condition proxy underestimated multi-step alternating orthogonal blowup (`335` vs true `10,000` at `L=7`, `1.79e5` unguarded); V2 (`aef18b27`) fixes soundness via certified FP64 Gerschgorin QR upper bound, but `W3-PI` achieves `0` FP32 byte diff in `3.958 MiB` log (`12.208 MiB` total) at `2.27x` RTX 3090 speedup | **`VERIFIED-BANK (CPU / ARMED-GPU)` comparator**; **`KILLED AS DEFAULT`** in favor of `W3-PI` |
| **`3.5-bit` TurboQuant on Active SWA Window (`W2-2` Ablation)** | Forcing `TQ-3.5` onto the `W = 1,024` active SWA cache triggers **92/120 (76.67%)** top-8 MoE router flips (`step-0 KL = 0.1918`, greedy match `3/16`), whereas `H-Q8_0+1b QJL` on SWA + `TQ-3.5` on global KV gives **0/120 (0.00%)** flips (`step-0 KL = 2.68e-5`, greedy `16/16`) | **`KILLED AS DEFAULT` on active SWA**; hybrid codec banked as optional long-context policy |
| **Folded `COMMIT_COMPACT` as Lossless Default Compactor (`W2-5`)** | Although `+1` FP16 `beta_j` beats H2O (`2.3537` vs `5.4561` KL at `m=32`) and beats iso-byte decoupled AM (`16/16` vs `7/16` clues at `16.0 KiB`), downstream logit KL at `m=64` (`16x` compression) remains **1.6905** (and `8.8749` at `m=16`) | **`DEMOTED (EXPERIMENTAL / OPTIONAL POLICY)`** for extreme-context global KV eviction |
| **Duplicate Python Belnap Authority (`W1-C` Legacy Path)** | Duplicate Python logic risked diverging from C11 `llb_ev_select_winner`; `W3-PIII` (`d38dadd1`) establishes the single C11 `LlbEvidenceStore` `ctypes` bridge (`16/16` Python + `98/98` C11 PASS), while pinned `W1-C` (`c28f959:minsky_cognition.py`) still carries its standalone Python selector | **Collapsed in `W3-PIII` (`d38dadd1`)**; wiring `W1-C` runner directly onto `libllb_evidence.so` is queued for Ceiling 6.0 |
| **Pure `0`-Tool `W1A`, Unconditional `POP` (`Arm 3A`) & `tie_prefer_b2` (`Arm D`)** | Unconditional `POP` erased winning algebra on `AIME2025-08, 17`; pure `0`-tool `W1A` (`14/30`) hit `+15.23%` wall (`FAIL_KILL_GATE`); `tie_prefer_b2` discarded `5/5` passing `B1` workspace on `git-leak-recovery` and wasted `59,950` tokens across `13` `max_turns` tasks | **`KILLED AS DEFAULT`**; replaced by incumbent-preserving tie selection (`D2` `7/20`), live workspace-diff escalation, and Belnap-gated `W1B` |

### 6.2 Open Verification Boundaries (Astra Round 4 Audit)

1. **`W2-3` Eight-Lane Suffix BPE Tokenization (`tests/gemma4_retree_bench.c:1397`):** `W2-3` (`22101eb1` + `8cc5f3bc`) is certified `VERIFIED-BANK (CPU / ARMED-GPU)` (`83/83` CPU checks, `1,218/1,218` full-width attention comparisons, `18/18` zero-spill `sm_86` kernels). In the GPU `DualGate` harness, `" 1".." 8"` all tokenize to leading space `236743` at `sfx[0]`, so repairing `sfx[0]` to eight distinct non-space tokens (`"1".."8"` or explicit token IDs) is required before live GPU `ReTree` clearance.
2. **Receipt Granularity and Full Quality Batteries:** `W3-PI`'s live RTX 3090 receipt saved derived paired block statistics rather than all 135 raw timing samples. `W1-A` measured a 32-position teacher-forced KL ratio (`0.985x`) and 3-lane wrap promotion (`{0, 3, 7}`) rather than the full 2,304-position `v2core.py` battery and 8-lane EOS sweep. Similarly, `W2-2` and `W3-PII` GPU timings measured kernel scopes rather than full 30-layer perplexity or end-to-end `JOIN` sessions.
3. **Live Solver Sessions (`W1-C`):** `exp/omega-w1-cognition-bench` (`c28f959`) is certified `VERIFIED-BANK (CPU / ARMED-GPU)` for offline forensic replay (`6/20 -> 7/20` `D2`), while live `W1B` AIME 2025, 4-task Podman smoke, full TB20, and SWE-bench execution remain open for Ceiling 6.0.

### 6.3 Ceiling 6.0 Roadmap: Three Highest-Leverage Next Steps

1. **Single-Branch Cross-Domain Resource Ownership:** Rebuild `W4` directly against `feat/minsky-omega-v1-unified` (`8cc5f3bc`) and `c11_evidence_bridge.py` (`d38dadd1`). Bind `LlbContinuation`, `LlbExecPlan`, GDN logs, `LlbEvidenceStore` roots, and `LlbWorldStm` transactions to one winning `branch_id`, `world_epoch`, and accepted prefix `r`, with fault-injected crash-recoverable multi-resource commit and repaired 8-token `DualGate` suffixes.
2. **Complete Live 30-Layer and 24-Layer Solving Sessions Under Frozen Gates:** Wire `G4SuffixBatch` plus `Inv-Q-Rot` into the live 30-layer `Gemma-4 26B-A4B` loop and `Deferred GDN` into the live 24-layer `Qwen3.5-9B` loop. Retain raw per-block timings, run the complete 2,304-position `v2core.py` quality gate, and benchmark matched-budget `AIME 2025`, `TB20`, and `SWE-bench` solving under Verdict Gates v2.
3. **Outcome-RLVR Policies Over Verified Execution:** Train branching, early stopping, witness transfer, and tool-escalation policies on disjoint development tasks under physical work-meter accounting (charging every token, tool call, rejected branch, and second). Keep proof checking and STM publication deterministic while holding out all evaluation benchmarks.

---

## 7. Astra Round 4 Final Certification and Artifact Index

All C11 and CUDA builds run strictly in `/tmp/minsky-omega-build/` outside source worktrees, and all live GPU executions acquire both house locks (`flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock`). Astra Round 4 (`omega/astra_reviews/round4_final_signoff.md`, `sha256: 7ffd13355479...`) independently verified all 83 unified digests and all 17 JSON receipts (`sha256: 0d2550179757...`). It certified 4 Live RTX 3090 banks, 4 Multi-Process Linux banks, 3 CPU/Armed-GPU banks plus Master `8cc5f3bc`, and 1 Demoted optional policy (`BANK COMPONENTS` while holding production certification for Ceiling 6.0 solver integration).

| Deliverable | Branch & Commit | Primary Receipt (`sha256` prefix) | Astra Round 4 Earned Tier |
|---|---|---|---|
| **Wave 0 Frontier & Classics Dossiers** | `feat/minsky-omega-autoresearch` @ `bd29153` | `omega/dossiers/{frontier_arxiv_twitter,classics_minsky_feynman_math}.md` | `round0_summary.md` (Baseline Grounding) |
| **`W1-A` Ring-Slack Suffix Batch & AgencyBank** | `exp/omega-w1-suffix-batch` @ `2607ad63` | `w1_suffix_batch_receipt.json` (`b86fd75d6f57`) | **`VERIFIED-BANK (LIVE RTX 3090)`** (`8/8` PASS, `3.539x` / `3.540x`) |
| **`W1-B` `LlbContinuation`, CvRDT & `OECP-2`** | `exp/omega-w1-continuation-core-v2` @ `f90969ed` + `8cc5f3bc` | `w1_continuation_oecp2_receipt.json` (`6a9edb4ce368`) | **`VERIFIED-BANK (MULTI-PROCESS LINUX)`** (`94.52%` warm cut) |
| **`W1-C` Forensic Replay & Live Cognition Bench** | `exp/omega-w1-cognition-bench` @ `c28f959` | `offline_forensic_replay.json` (`9900f8a0c1f3`) | **`VERIFIED-BANK (CPU / ARMED-GPU)`** (live solving open) |
| **`W2-2` `H-Q8_0+1b QJL` & Block `TQ-3.5`** | `exp/omega-w2-turboquant-qjl` @ `27f44f70` | `w2_qjl_rtx3090_receipt.json` (`d4d2249a7a9a`) | **`VERIFIED-BANK (LIVE RTX 3090)`** (optional codec) |
| **`W2-3` Cost-Aware `ReTree` & `DualGate`** | `exp/omega-w2-retree-dualgate` @ `22101eb1` + `8cc5f3bc` | `w2_retree_cpu_receipt.json` (`6b1129598ae2`) | **`VERIFIED-BANK (CPU / ARMED-GPU)`** (`sfx[0]` GPU fix open) |
| **`W2-4` Certified Selective GDN Unroller** | `exp/omega-w2-gdn-unroll-v2` @ `aef18b27` | `w2_gdn_unroll_cpu_receipt.json` (`ee7a5fbb0726`) | **`VERIFIED-BANK (CPU / ARMED-GPU)`** (comparator; retired default) |
| **`W2-5` `K=V`-Manifold `COMMIT_COMPACT`** | `exp/omega-w2-attention-matching` @ `9f9f670` | `w2_am_cpu_receipt.json` (`db54264f207e`) | **`DEMOTED (EXPERIMENTAL / OPTIONAL POLICY)`** (`KL 1.6905 @ m=64`) |
| **`W3-PI` Deferred GDN State Commit** | `exp/omega-w3-gdn-deferred-commit` @ `2a7bbdf4` | `w3_gdn_deferred_rtx3090_receipt.json` (`a9904eff5a26`) | **`VERIFIED-BANK (LIVE RTX 3090)`** (`PASS_SPEED` `2.27x` / `1.56x`) |
| **`W3-PII` Inverse Query Rotation & `LlbExecPlan`** | `feat/minsky-omega-v1-unified` @ `ef188c83` + `8cc5f3bc` | `w3_inv_qrot_rtx3090_receipt.json` (`5a815894ec33`) | **`VERIFIED-BANK (LIVE RTX 3090)`** (`max_err 2.421e-8`, `0 B` wr) |
| **`W3-2` Linux CoW World STM** | `exp/omega-w3-world-stm` @ `3f7eaa8c` + `8cc5f3bc` | `w3_world_stm_receipt.json` (`4d60977acd67`) | **`VERIFIED-BANK (MULTI-PROCESS LINUX)`** (`341 us` / `1,524 us` CoW) |
| **`W3-PIII` Backward Proof DAG & `232 B` Witnesses** | `exp/omega-w3-proof-witnesses` @ `d38dadd1` | `w3_proof_witnesses_receipt.json` (`a3610043ddf6`) | **`VERIFIED-BANK (MULTI-PROCESS LINUX)`** (`16/16` Py + `98/98` C11) |
| **`W4` Scoped 7-Stage Multi-Process Demo** | `exp/omega-w4-unified-engine` @ `3db3b607` | `w4_unified_e2e_receipt.json` (`68a01978784b`) | **`VERIFIED-BANK (MULTI-PROCESS LINUX)`** (`92/92` on pre-R3B snaps) |
| **Master 13-Header Unified Engine (`v1-unified`)** | `feat/minsky-omega-v1-unified` @ `8cc5f3bc` | `v1_unified_integration_receipt.json` (`0b59e63ba81a`) | **`VERIFIED-BANK (CPU / ARMED-GPU)`** (`13/13` hdrs, `228,372` checks) |

## SUMMARY

Minsky-Omega v1.0 enforces a single transactional law across inference kernels, multi-branch controllers, copy-on-write Linux workspaces, and distributed multi-process sockets: speculation cannot mutate authoritative state until its acceptance condition has been established. Across five waves, twelve branches, and five Astra audit rounds (`round0` through `round4_final_signoff.md`), nine fragmented structs collapsed into four authorities: 128 B `LlbContinuation`, 408 B `LlbExecPlan`, single C11 `LlbEvidenceStore`, and Linux CoW World STM. Ceiling 5.0 adds deferred GDN recurrent state commitment: 3.958 MiB recurrent log (72.76x vs `S_ring`) and 12.208 MiB total GDN+conv recovery (23.59x). On RTX 3090, deferred GDN runs 2.27x faster than `S_ring` and 1.56x faster than backup-replay with 0 FP32 byte differences across 768 `Qwen3.5-9B` heads. Ceiling 5.0 also adds single-layer 10.24 us two-view inverse query rotation (0 B SWA key writes, `2.421e-8` max error). For obligation discharge, 232 B `OECP-2` proof witnesses cut wire traffic 59,577.74x vs `W1-B`'s 13.82 MB warm KV transfer (11.62 us median `AF_UNIX` round-trip, 95.38% DAG work saved). Live RTX 3090 silicon (`Gemma-4 26B-A4B`, `2607ad63`) passes 8 of 8 gates (`overall_pass: true`) at 3.539x (490.223 tok/s) eight-branch diverse suffix batching and 3.540x (491.237 tok/s, 8 of 8 unique greedy trajectories) `G4AgencyBank` steering in 0 B of added KV. All 13 C11 and CUDA headers co-compile in `feat/minsky-omega-v1-unified` (`8cc5f3bc`, 228,372/228,372 checks, 59/59 zero-spill `sm_86` kernels), banking 11 verified components plus master for Ceiling 6.0 live solver integration.
