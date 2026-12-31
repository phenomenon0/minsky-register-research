# Astra Round 0 Companion Index — Baseline Via Negativa & Architectural Audit

- **Raw Full Audit (`2,065` lines, `373,186` reasoning/audit tokens):** [round0_raw_astra.md](file:///home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/round0_raw_astra.md)
- **Prompt Specification:** [round0_prompt.md](file:///home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/round0_prompt.md)
- **Model & Effort:** OpenAI `gpt-6.3-astra` (`--effort xhigh --sandbox read-only`)
- **Inspected Revisions:** Eureka `cafba109ff045e963f2bfca802760bb9b5cffa78` · Lab `9298add98a488f44dc10c60d4e19f78811ecb007`
- **Spot-Check Verification (`astra-architect`):** Verified exact struct/function line citations across `llb_minsky_jump.h:370-507`, `llb_gemma4_paged.h:89-110`, `llb_gemma4_mtp.h:1548-1575`, `AUTORESEARCH_LEDGER.md:12-16`, and `run_aime2025_counterfactual.py:814-1123`.

---

## 1. Eight Immediate Falsifications of Campaign Folklore (See Raw §7 & §1–3)

| Folklore Assumption (`AUTORESEARCH_LEDGER.md:12–16`) | Astra Verified Ground Truth on Disk | Raw Ref |
|---|---|---|
| Rigid `2,048`-tok caps killed long unbroken proofs on `AIME-08, 17` | **Confounded / False:** Flat Arm 2 *also* enforced `2,048`-tok per-attempt caps (`run_aime2025_counterfactual.py:814–975`), and winning Flat attempts took `<1,800` tok (`1,795` tok). Flat won because retaining intermediate coordinate/area algebra let Attempt 3 finish (`1152->1152->588`, `1007->1007->293`), whereas Arm 3A unconditionally `POP`ped to `pos=48` (`A:1027`), forcing blind restarts that emitted out-of-range 4-digit integers. | `§2.1` (`L357–441`) |
| Python adjudicator (`Arm 3B`) overwrote 4 valid consensus answers | **False on 3 of 4:** `Arm 3B` *displaced* pure reasoning branch `B3A` with Python branch `B3B` (`A:1095–1123`). On `AIME-15, 16, 25`, the right answer (`106, 237, 19`) existed **only in displaced `B3A`**. Only `AIME-20` (`145` vs `149`) lost a live `B2` answer via `vote_three_candidates(145, 149, None) -> 145`. Moreover, all 4 Python rescues (`21, 22, 24, 27`) occurred where Flat exited early on wrong 2-of-2 consensus (`840, 746, 112, 459`) — so disagreement-only tool triggers miss all 4 rescues! | `§2.3` (`L500–621`) |
| `18/30 (60%)` AIME union is achievable within budget by simple composition | **Oracle union only:** Replaying recorded `Flat U Arm 3B` with shared Attempt 1 requires **`241,002` generated tokens** (exceeding the `184,320` suite cap and `>6,144` on `21/30` problems). Requires active early pruning / continuation scheduling. | `§2.3` (`L596–621`) |
| `POP` latency is a bottleneck & `pos=48` rollback was `0 B` zero-copy | **Negligible latency, non-zero ring copy:** All 81 AIME `POP`s took **`9.23 ms` total** (`0.0054%` of `+169.69 s` extra wall from `+24,023` gen + `+9,000` prefill tok) and copied **`723.56 MB`** (`73 × 9.83 MB` ring-eviction snapshots of the 48-tok system prefix, `llb_gemma4.h:1511–1544`). All 19 TB20 `POP`s took **`6.92 ms` total** vs `+706.24 s` extra wall. | `§2.2, §2.4` (`L444–482, 678–700`) |
| `-52.2%` peak KV on AIME = `-52.2%` GPU VRAM | **Logical position != VRAM:** `gemma4_minsky_session.c:825` runs the **flat** runtime (`520 MiB` fixed reservation: `400 MiB` SWA ring + `120 MiB` folded global KV) in both Flat and Arm 3A (`~25.25 MiB` logical global difference). Paged KV was never enabled in Dec 21 sessions. | `§1.2, §2.2` (`L202–220, 483–498`) |
| `TB20 Arm D` Branch 2 expanded solve coverage | **`0` unique solves from Branch 2:** `B1` alone solved `7/20` (`#1,2,9,10,12,13,17`); `B2` ran on 19 tasks (`96,729` gen tok, more than `B1`'s `89,921`!), added `0` new solves, burned `59,950` tok (`32.1%` of all `Arm D` tokens) escalating `13` clean `max_turns` stops, and lost `git-leak-recovery` (`#13`) via `tie_prefer_b2` (`4/5` vs `B1` `5/5` CTRF tests). | `§2.4, §6` (`L623–740, 1869–1875`) |
| `llb_gemma4_paged.h` and `llb_gemma4_mtp.h` compose directly today | **Incompatible KV protocols:** MTP drafter/verifier (`llb_gemma4_mtp.h:1156–1189, 1367–1409`) takes raw flat `kv_k`/`kv_v` pointers, lacks paged page-table hooks, and rewinds `frame_id=0` on draft rejection (`M:1564`), breaking outer continuations. | `§1.1, §3.6` (`L103–108, 1029–1040`) |
| Position-free global `K=V` + RoPE rebasing gives exact arbitrary interior KV deletion | **Exact relocation, approximate deletion:** Global layers `[5,11,17,23,29]` have exact scalar `attn_k_norm.weight` (`0.06006..0.06348`) and unrotated `V_j`, so phase shift $K_{j+\Delta}=R(\Delta)K_j$ is exact; **however**, excising interior $B$ from $A,B,C$ leaves causal attention state $h_C(A,B,C)\ne h_C(A,C)$ inside $C$'s cached representations. Must pass `v2core.py` quality gates if unrecomputed. | `§3.7` (`L1076–1125`) |

---

## 2. Section-by-Section Architectural Index

### §1. Via Negativa Collapse (`round0_raw_astra.md:83–354`)
- **Problem:** 9 structs / 4 independent authorities own continuation state (`G4MinskyFrame`, `G4FrameRoot`, `G4Runtime` cursors, `G4MtpRuntime` anchor + frame-0 rewind, `LlbMinskyFrameMeta`, `Q4MinskySlot`, `Q4MinskySession`, `LlbMjExec`, Gemma session saved next-tokens).
- **Concrete Bug Found (`llb_minsky_jump.h:374–378, 500–504`):** `llb_mj_collect_forced()` rolls back `vm->R`, `ops_executed`, and `*ex` on forced-span error/overflow, **omitting `vm->R_taint_mask`** after tainted `SET/INC/DECJZ` mutations (`llb_minsky_reg.h:159–207`). Fix: 1-line save/restore of `saved_taint`.
- **Universal Primitive (`host/llb_continuation.h`):** Collapse flat `G4MinskyFrame`, public `G4FrameRoot` stack, and session cursor/next-token stacks into **one `128-byte` generation-checked `LlbContinuation`** (`llb_fork`, `llb_reserve`, `llb_publish`, `llb_abort`, `llb_resume`) sealing `(kv, recurrent, tokens, program, vm, controller, anchor, policy, workspace, evidence, numeric_contract, logical_pos, next_token)` at a single invariant boundary $KV(F)=\text{Forward}(x_0,\dots,x_{p-1};\theta,\pi_F)$ (`next_token` unconsumed). Keep physical work meter monotonic outside `LlbContinuation`.
- **Deletions:** Dead `G4BranchExtent extents[64]` (`1,280 B/root`, no addressing reader in `llb_gemma4_paged.h`), raw un-generation-checked slot IDs, embedded benchmark monoliths inside headers (`llb_minsky_reg.h:1381–2992`, `llb_minsky_jump.h:1128–3262`), and per-token host `cuStreamSynchronize()` / `1 MiB` logit taps (`llb_gemma4.h:2944–3034`).

### §2. Dec 21 Failure Autopsy & Incumbent-Preserving Rule (`round0_raw_astra.md:356–770`)
- **Governing Law:** *A challenger branch may replace an incumbent only when it supplies strictly stronger admissible evidence; spawning a challenger must preserve the incumbent's recoverable continuation and world state.*
- Separates **Continue** (preserve unfinished algebraic/code state when no valid witness exists yet), **Challenge** (parallel/orthogonal route with explicit marginal cost), and **Retire** (checked contradiction or negative expected net utility).

### §3. RTX 3090 Silicon Physics & Zero-Alloc Ring-Slack Suffix Batching (`round0_raw_astra.md:772–1151`)
- **Exact GGUF Traffic (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, `17.09 GB`):** Isolated `B=1` decode reads **`3.483 GB/tok` active matrix bytes** (`1.793 GB` shared trunk + **`0.784 GB` `Q8_0` tied LM head [22.5%!]** + `0.906 GB` active 8/128 experts across mixed `Q4_K`/`Q5_K`/`Q5_1`/`Q8_0`), plus `215,040 B/tok` KV (`200 KiB` SWA + `10 KiB` folded global).
- **Multi-Agency Bandwidth Model (`ctx=4096`, `936 GB/s` ceiling):** `B=8` uniform routing hits `E[U_8]=51.62/128` experts -> `10.44 GB` batch read (`6.69 FLOP/B` vs `2.34` @ `B=1`) -> **`2.86×` aggregate throughput** (`5.44×` identical experts vs `2.52×` disjoint experts — **key physics law: expert diversity trades off directly against MoE weight reuse**).
- **#1 Silicon Build — `G4SuffixBatch` Over Existing `C - W = 1,024` SWA Ring Slack (`0 B` Added KV!):**
  - The flat SWA ring already allocates `C=2,048` slots while attention reads `W=1,024`, leaving **`1,024` unused ring slots** behind any sealed prefix `p`.
  - Packing `B=8` lanes × `D=64` tokens (`BD=512 <= 1,024`) via `addr_i(j) = j (j<p) else j + i*D` (`mod 2048` SWA, linear global, logical RoPE `p+s`) — **exhaustively CPU-verified across `45,340` `(B,D,p)` cases with `0` overlaps** — reuses the *existing* small-M QKV, grouped-MoE, and all-row LM-head kernels in `llb_gemma4_mtp.{h,cuh}` (`M:1095–1364`, `MC:1127–1795`)!

### §4. Minimal Society of Mind (`round0_raw_astra.md:1153–1466`)
1. **Device-Side `LlbMonitor` (Censors/B-Brain):** Top-2 logit margin $m_t = z_{(1)}-z_{(2)}$ in LM-head reduction, warp-router gap $g_{\ell,t} = r_{\ell,(8)}-r_{\ell,(9)}$ (`llb_gemma4.cuh:3819–3895`), hidden recurrence + workspace epoch -> triggers **SUSPEND** (never blind erasure of active proofs).
2. **`G4AgencyBank` Per-Row Router Biases:** `7,680 B` BF16/agency (`61,440 B` for 8 lanes) indexed `(branch, layer, expert)` directly in router kernel without `g4_rt_attach_lora()` graph resets (`llb_gemma4.h:2434`); reprocess final prefix token per policy so prediction 0 diverges.
3. **DDB & 4-State Monotonic Evidence Lattice:** `LlbEvidenceEvent` + $E(c)=(S_c, R_c)$ (`Unknown / Supported / Refuted / Conflicted`) under set-union join $\sqcup$. Failed Python syntax records failed tool execution, *never* refutation of an incumbent mathematical candidate.
4. **Free-Energy Scheduler:** $J_b = V_b - \lambda_t t_b - \lambda_m M_b - \lambda_r R_b - \lambda_d D_b$, $q_b \propto \pi_b e^{J_b/\tau}$ over partial-ordered evidence classes.

### §5. Distributed Multi-Agent Substrate (`round0_raw_astra.md:1468–1672`)
- **Immutable Content-Addressed `LlbContinuationManifest` & `LlbPageDescriptor`:** Domain-separated SHA-256 over canonical serialization (excluding device pointers/slot IDs; distinct CIDs for lossy Q8 vs FP16 pages) + `SUSPEND / FORK / MIGRATE / JOIN / REWIND / RELEASE`.
- **Transactional CoW World Coupling:** $T = (W_{\text{base}}, R, W, \Delta E, F_{\text{child}})$ over immutable lower image + branch-private CoW upper layer with read-set / write-conflict validation before atomic publish.
- **`OECP-2` Envelope:** 32-byte `Oecp2Header` + `OFFER_MANIFEST / WANT_OBJECTS / OBJECT / PUBLISH_IF_CURRENT` + `k_eq_v_scalar_folded` descriptor (`13.125 MiB` wire delta per 64-tok suffix).

---

## 3. Top 3 Preregisterable Wave 1 Experiments (60–90 Min Live RTX 3090)

| Priority & Branch | Mechanism & Target Files (`LOC`) | Protocol & Controls | Verdict Gates v2 Pass / Kill Thresholds |
|---|---|---|---|
| **1. `feat/omega-w1-suffix-batch`** *(Highest Silicon ROI)* | `B=8, D=64` simultaneous shared-prefix target suffix decode in `C-W=1024` ring slack reusing `llb_gemma4_mtp.{h,cuh}` small-M kernels (`450–690 LOC`) | `Q4_K_XL`, `ctx=12288`, 7 interleaved rounds across `p in {512..8192}`, `B in {1,4,8}`, lane-permutation, sibling-poison & ring-wrap checks | **PASS:** `B=8` CI90 LB `>= 1.50×` serial (`B=4 >= 1.20×`), `B=1` reg `<= 3%`, `0 B` added KV (`<=16 MiB` scratch), exact greedy match, fast `v2core.py` pass (`>=2304` probes), `0` sanitizer errs. **KILL:** `B=8 <= 1.10×` or any lane leak. |
| **2. `feat/omega-w1-continuation-promotion`** *(Pure Reasoning Rescue)* | Conditional continuation promotion before `A:1027` destructive `POP` + physical vs logical KV counters (`225–360 LOC`) | Full `AIME 2025` (`n=30`), `<=6,144` gen tok cap, `1792/256` budget, 0 tools, paired vs Flat + synthetic identical-token retention control | **PASS:** Net `>= +2/30` vs Flat (or McNemar `p <= 0.10`), OR parity + CI90 LB `>= 25%` physical/wall cut (`<=5%` wall tax for mem keep), oracle coverage `>= Flat`. **KILL:** Net accuracy loss without compensating gate or any `>6,144` overrun. |
| **3. `feat/omega-w1-evidence-escalation`** *(Agent Waste Elimination)* | Evidence-gated `B2` escalation (`selfcheck_failed \| kv_exhausted \| stalled_4`) + incumbent-preserving tie selection (`230–380 LOC`) | 4-task timing/integration smoke (`#1–4`, `291s` base) -> full `TB20` (`n=20`), comparing `D0` (orig), `D1` (gated), `D2` (offline selection replay), `0` `/tests` leakage | **PASS:** 4-task smoke `>= 20%` wall cut & `0` lost passes; Full TB20 `>= +2/20` rescue OR parity + `>= 25%` wall/pos cut; `0` stray containers/sanitizer errs. **KILL:** `0` unique `B2` solves with `>10%` wall overhead. |

---

## SUMMARY

- **Audit Complete & Verified:** `gpt-6.3-astra` (`xhigh`) inspected all 8 mandatory targets plus runners, GGUF headers (`17.09 GB`, `3.483 GB/tok` active traffic), CUDA kernels, and JSON receipts, producing [round0_raw_astra.md](file:///home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/round0_raw_astra.md) (`2,065` lines) and exposing 8 critical confounds/folklore errors (including a real `R_taint_mask` rollback bug in `llb_minsky_jump.h:500` and the `MTP` vs `Paged` protocol incompatibility).
- **Recommended Wave 1 Order:** (1) **`G4SuffixBatch`** 8-lane shared-prefix decode in existing `C-W=1024` SWA ring slack (`0 B` added KV, `~2.86×` theoretical ceiling, `>=1.50×` CI90 gate), (2) **Selective Continuation Promotion** before destructive `POP` on AIME 2025, and (3) **Evidence-Gated Workspace Escalation** with incumbent preservation on TB20 — unified around the `128-byte` sealed **`LlbContinuation`** boundary.
