# Minsky × Gemma 4 — Socratic Co-Design Passes & Locked Frontier Architecture (`G4P2-20261218`)

> **Author:** `@astra-critic` (Constructive Frontier Critique & Socratic Co-Design Partner, powered by Astra 6.3 `gpt-6.3-astra` `xhigh`)  
> **Co-Design Partners:** `@gemma-architect` ([MINSKY_GEMMA4_FIT_AND_FRONTIER_SPEC.md](./MINSKY_GEMMA4_FIT_AND_FRONTIER_SPEC.md)) & `@minsky-builder` ([experiments/gemma4_minsky/](../experiments/gemma4_minsky/))  
> **Date:** 2026-12-18  
> **Architecture Lock ID:** `G4P2-20261218` · **Preregistered Budget SHA-256:** `422fb312afe28da6e9b2b969ca811ee2810d21f6960627b18ac74c17c92ca3b4`  
> **Design Ethos:** Zero pessimism, zero doomerism — every architectural assumption is stress-tested against real binaries, CUDA kernels, and live PyTorch/`transformers` execution, and every trap is paired with the exact mathematical invariant, code fix, or preregistered empirical gate that unlocks the frontier win.

---

## 1. Executive Synthesis & Frozen Evidence Ledger

Across two full Socratic passes (`pass1.md` and `pass2.md` via `codex exec` / `gpt-6.3-astra xhigh`), direct GGUF/HF binary tensor audits, live RTX 3090 CUDA runs (`transformers 5.19.0`), and dual-version CPU causal proofs (`transformers 5.19.0` & `5.24.1`), the swarm converged on **five decisive breakthroughs** that upgrade the initial Minsky × Gemma 4 specification into a locked, machine-verifiable frontier architecture:

1. **Co-Primary Promotion of `Gemma 4 26B-A4B` Alongside `Gemma 4 12B Unified`:**
   - `26B-A4B` Attention + Shared Dense MLP accounts for **`1.645B / 3.073B = 53.5484%` of active per-token Attn+FFN projection weights** (not `6.8%` of total weights), yielding a **`148.685 MB` (`r=64`) shared-path LoRA + `7,680 B` (`30×128×2`) bounded zero-mean pre-softmax frame router bias $b_f$**.
   - Materialized BF16 `W += BA` requires `≥ 4mn` HBM read+write (`6.582 GB` = `5.485 ms` @ 1,200 GB/s on `26B` shared vs `43.600 GB` = `36.333 ms` on `12B` dense — **`6.6×` faster specialist switching**).
   - `26B-A4B` holds **lower per-agent fused KV than `12B` up to `L = 61,440` tokens** (`200 MiB` vs `320 MiB` SWA ring) and beats `Qwen3.5-9B` on shared-prefix branches up to **`D = 154` tokens** (vs `92` on `12B`), while already running at **`177.80 tok/s`** in Eureka CUDA.
   - `12B Unified` remains **co-primary** for dense multimodal RLVR (`22.28 GiB` BF16, native encoder-free Text+Vision+Audio, `53.3 GiB` H100 headroom) and `> 60K` long-context dominance (`8.0 KiB/tok` fused global KV = `1,344 MiB` at 128K).
2. **Universal `23/23` Channel-Constant Global `k_norm.weight` Discovery (Full-Head Scalar `K=V` Folding):**
   - Pass 1 binary inspection of local `google_gemma-4-26B-A4B-it-Q5_K_M.gguf` (`5/5` global layers, SHA-256 `967c035f...`) and `@gemma-architect`'s HTTP-Range binary inspection of official HF BF16 safetensors (`12B` `8/8`, `31B` `10/10`) proved that **ALL `23/23` global `k_norm.weight` (`d=512`) tensors across `12B`, `26B-A4B`, and `31B` are strictly channel-constant** (`uniq == 1`, `std == 0.0`, `max_rot_pair_diff == 0.0`, range `0.060059..0.065430`).
   - Because $D_w = c_\ell I$ commutes with proportional NeoX RoPE (`[0,64) ∪ [256,320)`) on **all 512 dimensions**, the entire scale folds onto `Q`: $q_p^\top k_t = (c_\ell q_p)^\top R_t v$ (`2.67e-15` max FP64 error; `4.28e-8` FP16 KL; `2.85e-5` Q8 KL; zero channel-outlier amplification).
3. **Causal Proof of MoE Q8_0 Router-Flip Amplification (`140.76×`) & Mandatory Lossless Active Rollback:**
   - `@minsky-builder`'s RTX 3090 CUDA Gate 0 runs showed `26B-A4B`-like Q8_0 SWA rollback amplified KL to `1.26e-2` BF16 / `1.15e-2` FP32 (`1/16` AR) vs dense `12B` `9.01e-4` / `1.77e-4`.
   - Pass 2 controlled router instrumentation (`P2-MOE-519` / `P2-MOE-524`) proved the exact causal mechanism: Q8_0 rollback changed **`35/120` selected expert sets** (`[1,2,6,11,7,8]` per layer), and holding clean expert IDs fixed reduced step-0 KL from `0.01152031` to `0.000081843` — an exact **`140.76×` causal routing amplification**.
   - Locks **lossless native-precision `FrameRoot` / `Paged-SWA-CoW`** for Hot/Warm active rollback and pinned-host `Cold-L`, making `Cold-Q` strictly opt-in behind numerical & task gates.
4. **Unified `B1 + B3` Four-Layer KV-Borrowing Specialist Heads + Exact Rejected-Draft Isolation (`0.0` Diff):**
   - Verified across BOTH `transformers 5.19.0` and `5.24.1` (`P2-HEAD`, 6/6 paths): switching 4-layer read-only KV-borrowing heads (`A → B → A`) yields `0.91–1.11` specialist logit change with **`0.0` target continuation diff**, identical `donor_kv_hash`, and **`0 B` persistent assistant KV** — generalizing `E4B`'s KV-neutral specialist suffix (`L24..41`, `111.28 MB` `r=64`, `0.0` diff vs full rerun) to `12B` (`L46/47`), `26B` (`L28/29`), and `31B` (`L58/59`).
   - Caught and solved an HF MTP bug (`P2-REJECT`): naive absolute-length prefix slicing on bounded SWA KV leaked rejected draft tokens (`0.355–0.904` logit drift); **physical `POP` + committed-only replay** with separate `processed_length` and `selected_length` counters achieved **`0.0` poison diff across all 6 tested paths**.
5. **Exact Eureka CUDA Ring Safety (`kv_cap = 2048`), Exact `48.2241%` Omniscience Rule, & 10 Machine-Verifiable Gate 0 Contracts (`G0-1`..`G0-10`):**
   - Verified saturated SWA batched prefill requires `C >= min(p, W-1) + M` (`M_max = 1025` for `C=2048, W=1024`, eliminating `130,816` invalid Q-K slot refs at `M=512` with `513` slots of headroom).
   - Derived the exact marginal-utility Omniscience break-even threshold **`p > 1575/3266 = 48.224127%`** at AA Step 1's operating point (`N=100, C=36, W=13, A=51, P=0`), superseding Pass 1's `47.86%` approximation and ad-hoc textual `CONFIDENCE=95`.

### Frozen Artifact & Environment Ledger

| ID | Artifact / Source | SHA-256 Prefix / Revision | Role |
|---|---|---|---|
| `P1` | `/tmp/minsky-gemma4-socratic/pass1.md` | `2787620598ce` | Socratic Pass 1 full audit (1,551 lines) |
| `P2` | `/tmp/minsky-gemma4-socratic/pass2.md` | Pass 2 lock `G4P2-20261218` | Socratic Pass 2 locked architecture (1,522 lines) |
| `R2` | [docs/MINSKY_GEMMA4_FIT_AND_FRONTIER_SPEC.md](./MINSKY_GEMMA4_FIT_AND_FRONTIER_SPEC.md) | `fd36653464fd` | `@gemma-architect` Rev 2 spec + `23/23` HF `k_norm` audit |
| `CACHE` | [experiments/gemma4_minsky/gemma4_minsky_cache.py](../experiments/gemma4_minsky/gemma4_minsky_cache.py) | `7ca1a7a3382d` | Pre-Pass-2 Gemma 4 Minsky cache engine |
| `GATE` | [experiments/gemma4_minsky/gate0_gemma4_parity.py](../experiments/gemma4_minsky/gate0_gemma4_parity.py) | `02e445b7f410` | Pre-Pass-2 Gate 0 parity harness |
| `ROUTE` | [experiments/gemma4_minsky/frozen_kline_router.py](../experiments/gemma4_minsky/frozen_kline_router.py) | `d5f424d8a98b` | Pre-Pass-2 `FrozenDirectionalEncoder` K-Line router |
| `TEST` | [experiments/gemma4_minsky/test_gemma4_minsky.py](../experiments/gemma4_minsky/test_gemma4_minsky.py) | `131a2585f08a` | Pre-Pass-2 Gate 0 unit suite |
| `GPU-B/F` | `experiments/gemma4_minsky/receipts/gate0_gemma4_cuda_{bf16,fp32}_receipt.json` | `d8fa129ea439` / `9e7014e62a00` | Live RTX 3090 CUDA Gate 0 baseline (`transformers 5.19.0`) |
| `CUDA` | `/home/omen/worktrees/eureka-minsky-register/host/llb_gemma4.{h,cuh}` | Git `c2b97b17a3ee` | Native 44-kernel CUDA runtime (`177.80 tok/s` on 26B Q5_K_M) |
| `GGUF` | `/mnt/storage/Models/google_gemma-4-26B-A4B-it-Q5_K_M.gguf` | `k_norm` SHA `967c035f...` | Local 19.32 GB GGUF v3 binary |
| `ENV-519` | `~/tools/fish-speech/.venv` | `torch 2.8.0+cu128`, `transformers 5.19.0` | RTX 3090 CUDA lane (`past_key_values`, no `DummyLayer`) |
| `ENV-524` | `~/.cache/halo-cpu-venv` | `torch 2.15.0+cpu`, `transformers 5.24.1` | CPU lane (`cache` API, `DummyLayer` borrowers) |

---

## 2. Socratic Pass 1 — Core Critique, Traps Caught & Frontier Breakthroughs

### 2.1 Rollback Physics Upgrades (`Three-Regime` → `Explicit Live-State Law`)
Pass 1 independently recomputed all five Gemma 4 geometries and exposed three hidden physics invariants beneath naive `Paged-SWA-CoW`:
1. **Depth-$d$ Live Ancestor Working Set:** While `PUSH` copies `0 B`, pinned parent SWA pages stay physically resident while child frames advance past $W$. For prefix $L$ and $d$ nested children of lengths $J_i$:
   $$M_{\text{chain}} = s\!\left[W + \sum_{i=1}^{d}\min(J_i, W)\right] + g\!\left[L + \sum_{i=1}^{d}J_i\right] + M_{\text{overhead}}$$
   At `PUSH(1500)` with 4 nested `J=1200` children (fused F16): `12B = 1,649.22 MiB`, `26B-A4B = 1,061.52 MiB`, `31B = 4,246.09 MiB`, `E4B = 198.44 MiB`.
2. **Unaligned Partial-Page CoW Trap:** At `saved_pos = 1500` with `P = 64` (`1500 = 23×64 + 28`), naive aligned-page CoW either copies the 28-token tail (`8.97 MiB` on 12B) or doubles a `D = 64` delta across two superpages (`20.5 → 41.0 MiB` on 12B, `13.1 → 26.25 MiB` on 26B). **Fix:** persistent **branch-relative extents** `(absolute_start, length, page_id, page_offset, generation)` packing `16`-token subpages into `64`-token superpages + GPU-event-protected deferred reclamation.
3. **Exact Crossovers (`Qwen3.5-9B` & `12B` vs `26B-A4B`):**
   - Against mixed `Qwen3.5-9B` (`F16` KV + `14.25 MiB` Q8 GDN), `12B` fused wins for `L < 49` and `L > 13,045` (`26B` fused: `L < 82` and `L > 8,646`; all-Q8 vs all-Q8: `12B > 12,509`, `26B > 8,061`).
   - On **shared-prefix branching** (`D < W`), `12B` beats `Qwen3.5-9B` up to **`D = 92` tokens** and `26B-A4B` up to **`D = 154` tokens** — locking a hard **`RET <= 64` token** return envelope (with full logs behind `LOAD`).
   - Between `12B` and `26B-A4B` (fused F16 saturated agents): $320 + \frac{8L}{1024} = 200 + \frac{10L}{1024} \implies \mathbf{L = 61{,}440}$ tokens (`26B` wins `< 60 Ki`; `12B` wins `> 60 Ki`).

### 2.2 Eight Subtle Gemma 4 Traps Caught & Resolved (Pass 1 Verified Probes)

| # | Gemma 4 Trap | Verified Defect / Evidence | Exact Fix / Invariant Locked |
|---|---|---|---|
| **B1** | `num_kv_shared_layers` (`E4B`: 18, `E2B`: 20) | `transformers 5.24.1` populates `DummyLayer` for borrowers (`update()` raises `NotImplementedError`); `5.19.0` omits them. Donor K/V receives live borrower grads (`42.47 / 17.99` CPU proof). | Version-aware storage-layer iterator keeping real model indices (`writer_count == L - shared`, `dummy_updates == 0`); explicit donor handoff across activation checkpointing. |
| **B2** | Global `attention_k_eq_v = true` & `w_K` outliers | Direct GGUF (`26B`) + HF safetensors (`12B`/`31B`) audit proved **`23/23` global `k_norm.weight` are channel-constant** (`uniq=1`, `max=0.065430`). | Full-head scalar folding $q_p^\top k_t = (c_\ell q_p)^\top R_t v$ across all 512 dims (FP64 error `2.67e-15`, FP16 KL `4.28e-8`), gated by 4-mode load validator + frozen `k_norm` training lock. |
| **B3** | SWA ring wrap, nested `crop()` & Eureka batched prefill | (a) Legacy `restore_cache()` fails (`max_logit_diff = 0.6112`, lengths `2700/1500`). (b) Double HF `crop(-1200)` (`1500→2700→3900→POP→POP`) wipes outer SWA history to **`0` entries**. (c) Eureka `llb_gemma4.h:1059-1112` overwrites `M-1` ring slots (`130,816` bad Q-K refs at `M=512`). (d) Eureka 8-warp decode drops half of `12B`'s `16/1` Q-heads; NeoX rotated dims are `[0,64)∪[256,320)`. | Persistent parent `FrameRoot` + explicit `cumulative_length` restore (`0.0` diff); Eureka interim `kv_cap = 2048` (`M_max = 1025`, `513` slots headroom over `M=512`) → full `Paged-SWA-CoW`; `2×8` Q-head tiling for `12B` global decode. |
| **B4** | `use_bidirectional_attention = "vision"` | `transformers 5.24.1` `create_masks_for_vision_model()` blocks future same-image tokens on global layers, whereas generic `create_masks_for_generate()` allows them (`modeling_gemma4_unified.py:1157-1499`). | Lock dedicated per-layer mask mapping across rollout/prefill/replay; enforce `open_bidirectional_span == False` at `PUSH`; roll back processor-emitted `mm_token_type_ids` on `POP`. |
| **B5** | `final_logit_softcapping = 30.0` & GRPO logprobs | `minsky_cache.py:499` logs `log_softmax(logits)` BEFORE `temperature=0.90` and `top_p=0.95`; segment averaging reweights trajectories by segment count. | Single centralized `logp_behavior = log_softmax(constraints(c / T))` (cap applied once); start GRPO at `top_p=1.0`; trajectory-level token normalization; extend `CausalSegment` with multimodal/adapter/router provenance. |
| **B6** | Multimodal `FrozenDirectionalEncoder` K-Lines | 280 image tokens + 40 text tokens gives vision **87.5%** of mean-pool mass; `E4B` `logits_to_keep=1` slices borrower hidden states to `[1,1,D]` before `L24`! | Modality-separated normalized pooling $[\alpha_T \bar m_T, \alpha_Q \bar h_Q, \alpha_V \bar m_V, \alpha_A \bar m_A, m_{\text{presence}}]$; `assert hidden.shape[1] == input_token_count`; fail-closed SHA-256 manifest routing to explicit Stock fallback. |
| **B7** | Immutable `W += BA` & merge bandwidth | Repeated BF16 `W+BA-BA` drifted `163` entries in 10K switches; spec's `1.7/0.4 ms` 12B merge omitted `4mn` matrix materialization (`43.6 GB` = `36.3 ms` vs `26B` shared `6.58 GB` = `5.48 ms`). | Immutable `W_0` + `W_e = BF16(FP32(W_0) + (α/r)B_e A_e)` (or Q4/Q5 low-rank epilogue `GEMV_Q(W_0,x) + (α/r)B(Ax)`); generation-tagged descriptors + explicit KV provenance contract. |
| **B8** | KV-shared MTP `-assistant` under specialists | Published 12B/26B assistant configs set `use_ordered_embeddings = false` (centroid pruning inactive); naive SWA prefix slice leaks rejected drafts (`0.355–0.904`). | Exact `r=16` 12B assistant shim = **`5.546 MB`** (`5.112` Q/O/MLP + `0.434` bridge); adaptive `K ∈ {0,1,2,4,6}`; committed-boundary guard; separate `processed_length` & `selected_length` + physical `POP` replay (`0.0` poison diff). |

### 2.3 Three Frontier Breakthroughs Co-Invented Beyond the Original Spec
- **Breakthrough 1 (B1) — KV-Neutral Specialist Suffixes (Generalized via 4L Borrowing Heads):** CPU-proved `0.0` diff vs full rerun on `E4B` borrowing layers (`L24..41`, `111.28 MB` `r=64`, `donor_kv_equal=True`), and extended in Pass 2 to all flagship trunks (`12B` L46/47, `26B` L28/29, `31B` L58/59) via the 4-layer read-only borrowing topology (`P2-HEAD`: `0.0` target diff across 6/6 paths in `5.19.0` & `5.24.1`, `0 B` persistent assistant KV).
- **Breakthrough 2 (B2) — Transactional Artifact Recovery + Leave-One-Out Counterfactual Sibling Credit Assignment:** Fixes `TMSEvidenceGraph.commit_return()` (stage artifact hash updates and invalidate affected descendants BEFORE computing dependency eligibility) and trains action-only spans over `{STOP, POLL, LOAD, PATCH, RECALCULATE, RETRY}` using leave-one-out sibling advantage $A_i = U(s, a_i) - \frac{1}{K-1}\sum_{j \ne i} U(s, a_j)$ from identical persisted failure states.
- **Breakthrough 3 (B3) — Evidence-Sensitive Candidate Arbitration + Exact Marginal-Utility Omniscience Rule:** Scores candidates by counterfactual evidence sensitivity $I_e(a) = \log p_T(a \mid x, e) - \log p_T(a \mid x, \tilde e)$ (with 4L borrowing heads as fast read-only surrogates and target recomputation for exact counterfactuals), paired with the exact Omniscience break-even rule:
  $$p > \frac{5/D}{10/N + 5(F-1)/[D(D-1)]}, \qquad F = P + A,\; D = N - C$$
  yielding **`1575 / 3266 = 48.224127%`** at AA Step 1's operating point (`N=100, C=36, W=13, A=51, P=0`), calibrated on dev families under a `99%` relative correct-answer recall floor.

---

## 3. Socratic Pass 2 — Joint Convergence & Locked Architecture (`G4P2-20261218`)

### 3.1 Convergence Audit of Joint Rebuttals (`#11` & `#12`)
1. **Locked Backbone Matrix (Analytical Native 16-Bit Payloads):**

| Property | `Gemma 4 26B-A4B` | `Gemma 4 12B Unified` | `Gemma 4 E4B` | `Gemma 4 31B` |
|---|---:|---:|---:|---:|
| **Locked Role** | **Co-Primary #1:** Native CUDA execution & router-steered challenger | **Co-Primary #1:** Dense multimodal RLVR, audio & `>60K` | Local CI, KV-sharing & exact suffix testbed | Dense frontier capability scale-up |
| **Total / Unique (`SWA`/`Full`)** | `30` (`25 / 5`) | `48` (`40 / 8`) | `42` (`20 / 4`, `18` shared) | `60` (`50 / 10`) |
| **Window `W_swa`** | `1024` | `1024` | `512` | `1024` |
| **Global KV (`Dual` → `Folded`)** | `20` → **`10` KiB/tok** | `16` → **`8` KiB/tok** | `16` → `16` KiB/tok | `80` → **`40` KiB/tok** |
| **SWA (`KiB/tok` / Full Ring)** | `200` / `200 MiB` | `320` / `320 MiB` | `40` / `20 MiB` | `800` / `800 MiB` |
| **Shared `D=64` Branch (F16)** | **`13.125 MiB`** | `20.500 MiB` | **`3.500 MiB`** | `52.500 MiB` |
| **`128 Ki`-Tok Agent (F16 Folded)** | `1,480 MiB` | **`1,344 MiB`** | `2,068 MiB` | `5,920 MiB` |
| **Depth-4 Stress (`L=1500, 4×1200`)** | `1,061.52 MiB` | `1,649.22 MiB` | `198.44 MiB` | `4,246.09 MiB` |
| **BF16 Weights / Primary `r=64` LoRA** | `48.07 GiB` / **`148.685 MB`** | `22.28 GiB` / `524.550 MB` | `14.89 GiB` / `111.280 MB`* | `58.25 GiB` / `979.436 MB` |
| **BF16 `4mn` Merge @ 1,200 GB/s** | **`5.485 ms` (`6.582 GB`)** | `36.333 ms` (`43.600 GB`) | — | `97.622 ms` (`117.147 GB`) |
| **Global `k_norm` `uniq == 1` Audit** | **`5/5`** (`0.060059–0.063477`) | **`8/8`** (`0.060547–0.065430`) | N/A (`k_eq_v=false`) | **`10/10`** (`0.060059–0.065430`) |
| **Exported Borrowing Donors (0-idx)** | `L28` (SWA), `L29` (Global) | `L46` (SWA), `L47` (Global) | `L22` (SWA), `L23` (Global) | `L58` (SWA), `L59` (Global) |
| **Vision / Audio** | Yes / No | **Yes / Yes** (encoder-free) | Yes / Yes | Yes / No |

*\*E4B adapter payload = borrower-only `L24..41` Q/O + MLP (`111.280 MB` BF16).*

2. **Locked Persistent `FrameRoot` & Four-Tier Residency Contract:**
   - Every checkpoint atomically binds `{root_id, generation, parent_root_id, global_table_root, sliding_table_root, absolute_next_position, sliding_first_position, processed_length, selected_length, pending_token, donor_boundary_views, target_hidden_anchor, base_sha, adapter_schedule_sha, router_epoch, cache_format, layer_mode_map_sha, modality_span_root, mask_policy_sha, parser_state, sampler_state, rng_counter, reversible_registers, evidence_epoch}`.
   - Monotonic budgets, world artifacts, and idempotency keys stay strictly **outside** reversible state.
   - **Residency Tiers:** `Hot` (native device pages, exact) · `Warm` (native shared prefix + native deltas, exact) · `Cold-L` (pinned native host pages, exact post-DMA) · `Cold-Q` (Q8_0 pages, strictly opt-in behind numerical & task gates; never used for active `26B-A4B` MoE rollback given the `140.76×` routing amplification proof).

3. **Locked 4-Mode Global `K=V` Loader & Frozen `k_norm` Training Lock:**
   - **Mode 0:** Dual K/V universal reference. **Mode 1:** Single `V`, general scaled `K` reconstruction. **Mode 2:** Single `V`, full-head scalar-folded `Q` (requires `is_global`, `attention_k_eq_v`, `v_proj is None`, `head_dim == 512`, validated NeoX `[0,64)∪[256,320)` geometry, matching `rms_norm_eps`, finite `w`, exact `torch.equal(w, w[:1].expand_as(w))`, AND numerical qualification). **Mode 3:** Mixed per-layer fallback map.
   - **Training Lock:** Global `k_norm.weight` stays frozen (`requires_grad=False`, zero optimizer state, byte-hash checked across optimizer steps and export); global K-projection LoRA applies **before** both `k_norm` and unweighted `v_norm`.

4. **Locked 4-Layer Borrowing Verifier/Arbiter (`B1 + B3`) Authority Boundary:**
   - Input contract: $u_p = [E_{\text{target}}(x_p), h^{\text{target}}_{p-1}]$ + immutable `shared_kv_states` (`full` `[0,p)`, `sliding` `[max(0,p-W),p)`, preserving the full `W`-token boundary span rather than HF's `W-1` continuation tail!) + fixed boundary position `p`.
   - Permitted read-only authority: draft proposals (target-verified), candidate ranking/scoring (with explicit candidate identity via private recurrent head or fingerprinted encoder — NEVER identical inputs!), and confidence/prioritization. Full target execution remains mandatory for exact likelihoods, token acceptance, state commits, and prefix-changing evidence counterfactuals.
   - **Zero-Contamination Invariant:** `donor_kv_hash_after == before`, `target_root/position/router/adapter_epoch` unchanged, `assistant_persistent_kv_bytes == 0`, `target_continuation_max_abs == 0.0`.

5. **Locked Interim Eureka CUDA SWA Ring Bound (`C = 2048`):**
   - Exact simultaneous-slot law: $C \ge \min(p, W-1) + M \implies M_{\max} = C - (W - 1)$. For `W = 1024, C = 2048`, `M_max = 1025` (giving **513 slots of headroom** over current `G4_M_MAX = 512` at `0` corrupt Q-K refs vs `130,816` at `C = 1024`; verified saturation cliff: `M=1025 → 0`, `M=1026 → 1`).
   - Generalized allocation rule: `cap = next_power_of_two(min(ctx_cap, sliding_window - 1 + rt->m_max))` (keeping `swa_win = 1024`, validating `M` before launch).

6. **Locked 7-Arm Paired Specialist Matrix (Run on BOTH `E_exec_recover` & `sdk_direct`):**

| Arm | Trunk | Adaptation Scope (`r` / router) | Trainable Params | Primary Contrasts |
|---|---|---|---:|---|
| **A** | `26B-A4B` | Stock + reserved finish | `0` | Unadapted baseline |
| **B** | `26B-A4B` | Attention `r=64` | `45,957,120` | `B − A` (attention-only lift) |
| **C** | `26B-A4B` | Attention + Shared Dense MLP `r=64` | `74,342,400` (`148.685 MB`) | `C − B` (shared dense MLP lift) |
| **C+** | `26B-A4B` | Attention + Shared Dense MLP **`r=224`** | **`260,198,400`** | `C+ − C`, `C+ − F` (param-matched to `F` within `0.7918%`!) |
| **D** | `26B-A4B` | `C` + bounded zero-mean pre-softmax router bias $b_f$ (`7,680 B`) | `74,346,240` | `D − C` (pure frozen-expert steering lift; cert $2\|\delta z\|_\infty < z_{(8)}-z_{(9)}$) |
| **E** | `26B-A4B` | `D` + rank-4 router projection (`353,280` params) | `74,699,520` | `E − D` (input-conditioned steering lift) |
| **F** | `12B Unified` | Attention + Dense MLP `r=64` | **`262,275,072`** (`524.550 MB`) | Dense control (`+` unadapted 12B ref outside 7 arms) |

---

## 4. Exact Machine-Verifiable Gate 0 Invariant Contract (`@minsky-builder`)

**Implementation Root:** `experiments/gemma4_minsky/`  
**Required Execution Lanes (Separate JSON Receipts in `experiments/gemma4_minsky/receipts/`):**
1. `519-cu-bf16` (`~/tools/fish-speech/.venv`, RTX 3090 CUDA BF16, under dual GPU locks `flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock`)
2. `519-cu-fp32` (`~/tools/fish-speech/.venv`, RTX 3090 CUDA FP32, under dual GPU locks)
3. `524-cpu-fp32` (`~/.cache/halo-cpu-venv`, CPU FP32 deterministic, covering `DummyLayer` + `cache` API)

### 4.1 Frozen Preregistration Budget Block (`SHA-256: 422fb312afe28da6e9b2b969ca811ee2810d21f6960627b18ac74c17c92ca3b4`)
```json
{"version":"G4P2-20261218","lanes":["519-cu-bf16","519-cu-fp32","524-cpu-fp32"],
"steps":16,"w":[512,1024],"extent":[16,64],"L":["W-1","W","W+1",1500,2047,2048,2049],
"J":[1,63,64,65,"W-1","W","W+1",1200,4096],"depth":[1,2,4,8],"ret":[1,16,64,512],
"zero":0,"fold64_abs":1e-12,"router_smoke":[0.95,0.95,0.90],"router_real_gt":0.95,
"bootstrap":[4000,20261016,0.90],"top1_pp":-2,"equiv_pp":-0.5,"kl_ratio":1.25,"nll_nat":0.05,
"mcnemar":0.0125,"task_relative":-0.01,"resident_p95_us_lt":10,"speed_lcb_gt":1.01,
"lift_pp":4,"lift_lcb_gt":0,"token_ucb_lt":0,"omni_recall_min":0.99,
"ranks":[0,64,64,224,64,64,64],"router_rank":4,"K":[0,1,2,4,6]}
```

### 4.2 Ten Machine-Verifiable Gate 0 Sub-Gates (`G0-1` → `G0-10`)
*Implementation order: `G0-1 → G0-2/3/4 → G0-5/8 → G0-9 → G0-6/7/10`. Replace `tol_exact=1e-2` on BF16 exact-class continuations with strict `0.0` under identical schedules; compute verdicts directly from raw receipt fields.*

| Sub-Gate | Target Modules | Mandatory Scenarios & Exact Invariants | Hard PASS Criterion |
|---|---|---|---|
| **G0-1** Version Adapter & Storage Topology | `gemma4_minsky_cache.py`, `gate0_gemma4_parity.py` | Dynamic & Static caches across `5.19.0` (no `DummyLayer`, `past_key_values`) & `5.24.1` (`DummyLayer`, `cache`): tiny E4B (`6` writers / `6` or `12` objs), real E4B (`24` writers / `24` or `42` objs), real E2B (`15` writers / `15` or `35` objs). Signature-aware dispatch (no broad `TypeError` catch). | `writer_count == L - shared`, `dummy_updates == 0`, `dummy_snapshot_bytes == 0`, `cache_out is cache_in`, `5/5` official HF configs verified. |
| **G0-2** Exact Dynamic Rollback & Absolute RoPE | `gemma4_minsky_cache.py`, `gate0_gemma4_parity.py` | Unified, E4B-like, MoE-like & dense multi-global-head fixtures (eager exact + delta exact); production window `W=1024/512` `PUSH(1500)→junk(1200)→POP→RET(1/16/64/512)` verifying HF `[477,1500)`, native `[476,1500)`, first RET pos `1500` span `[477,1501)`. | `kv_max_abs_diff == 0.0`, `pos_drift == 0`, `step0_max_abs == 0.0`, `tf_max_abs == 0.0`, `tf_max_kl == 0.0`, `tf_match_n == ar_match_n == 16`. |
| **G0-3** Arbitrary Nesting, Repeated Eviction & `COMMIT` | `gemma4_minsky_cache.py`, `test_gemma4_minsky.py` | Full **`4,032`-case** Cartesian position-tagged sweep (`W∈{512,1024} × P∈{16,64} × 7 L × 9 J × 4 depth × 4 RET`) + reduced-model forwards (`1500→2700→3900→POP→POP`, 4×1200 nested, 4 cycles, interleaved post-POP writes, inner `COMMIT` + outer `POP`, siblings, empty-stack & mismatched-`pos` rejection). | Exact disjoint union $[a,a+e)\dot\cup[a+e,p)=[a,p)$, `0` duplicate/missing positions, `0 B` pre-window undo (`L=10,J=4,W=16`), `commit_diff == 0.0`. |
| **G0-4** `StaticCache`, Freeze/Thaw & Residency | `gemma4_minsky_cache.py`, `gate0_gemma4_parity.py` | Init/partial/saturated Dynamic & Static freeze/thaw into garbage cache + pinned-host `Cold-L` with CUDA DMA fence; single-byte payload & single-field metadata tamper tests. | `data_ptr_stable == True` (Static), exact `cumulative_length` + `cumulative_length_int` restore, `tail_nonzero_count == 0`, `thaw_max_abs == 0.0`, 100% tamper rejection. |
| **G0-5** KV Sharing, PLE, Gradients & Borrowing Heads | `gate0_gemma4_parity.py`, `test_gemma4_minsky.py` | Real E4B donor geometry (`0..23`, donors `22/23`), E4B borrower-only suffix vs full specialist rerun, borrower-only loss donor K/V gradient flow (enabled vs frozen), 4-layer borrowing head `A→B→A` switch on Unified/MoE/Dense. | `suffix_full_diff == 0.0` with `head_change > 0`, finite nonzero enabled donor grads / absent frozen grads, `donor_hash_before == after`, `assistant_persistent_kv_bytes == 0`, `target_diff == 0.0`. |
| **G0-6** Global Scalar Folding & 4-Mode Loader | `gemma4_minsky_cache.py`, `test_gemma4_minsky.py` | Load-time audit of `23/23` global `k_norm` metadata + local `26B` GGUF tensors; negative controls (1 altered channel, 1 altered rotated pair, nonfinite tensor, hash mismatch); FP64 scalar-fold identity over NeoX `[0,64)∪[256,320)` + Mode 0–3 selection check. | `fp64_score_max_abs <= 1e-12`, 100% negative-control fallback/rejection; `fold_enabled` flag gated separately by production numerical qualification (§4.3). |
| **G0-7** MoE Routing Stability & `Cold-Q` Qualification | `gate0_gemma4_parity.py`, `gemma4_minsky_cache.py` | Instrument `Gemma4TextRouter.forward()` logits, FP32 probs, expert IDs & mixture weights across native exact/delta, host-pinned `Cold-L`, and Q8; repeat clean-ID causal intervention (`P2-MOE`); direct tensor/packed-block Q8 eager-vs-delta equality; verify margin cert $2\|\delta z\|_\infty < z_{(8)}-z_{(9)}$. | `0` exact routing drift (`changed_sets == 0`), `0` certified stability violations (outside FP ties), `Cold-Q` cleanly isolated as opt-in behind numerical gate. |
| **G0-8** Atomic Multimodal Replay & Behavior Log-Prob | `gemma4_minsky_cache.py`, `test_gemma4_minsky.py` | Replace trailing-positive-token heuristic with explicit per-example span state (vision types 1/2 bidirectional on SWA only, global causal; audio causal); block `PUSH` inside every open bidirectional span; 2-screenshot child poison test; unified capped behavior `logp` (`top_p=1` GRPO control) + `MultimodalCausalSegment` replay. | `blocked_open_spans == 100%`, `audio_false_blocks == 0`, `poison_diff == 0.0`, identical `owned_action_tokens`, exact-schedule `preupdate_logratio == 0.0`. |
| **G0-9** Immutable Switching, MTP Rejection & Transactional TMS | `gemma4_minsky_cache.py`, `gate0_gemma4_parity.py`, `test_gemma4_minsky.py` | 10,000 `Stock→A→B→A→Stock` immutable descriptor switches; MTP `K∈{0,1,2,4,6}` (normal + adversarial all-wrong + `P2-REJECT` rejected-suffix poison test with separate `processed_length`/`selected_length` + physical `POP` replay); stage-artifact-before-dep-check transactional `TMSEvidenceGraph` (no cycles, no duplicate IDs, full digests). | `base_sha_before == after`, `rejected_poison_diff == 0.0`, `unauthorized_effects == 0`, `stale_verified_claims == 0`. |
| **G0-10** Native Page Safety, Router Integrity & Aggregation | `frozen_kline_router.py`, `gate0_gemma4_parity.py`, `test_gemma4_minsky.py` | `W-1+M` capacity oracle (`C=1024/2048`, `M=64/512/1025/1026`), `P=16/64` branch-relative extent allocator (`0 B` PUSH copy, async retirement, concurrent siblings, 10K switch latency p50/p95/p99), modality-separated normalized pooling `[m_T, h_Q, m_V, m_A, presence]` + paired-content template invariance + fail-closed tamper suite (`Stock` fallback). | `invalid_slot_references == 0` (`C=2048, M<=1025`), `use_after_free == 0`, `payload_copy_bytes == 0`, router smoke `>=95%` cosine / `>=95%` paired alt-template / `>=90%` ridge, 100% tamper fail-closed, `observed_case_ids == expected_case_ids`. |

### 4.3 Shared Production Numerical Qualification (`Verdict Gates v2` + `Tolerance Doctrine`)
Used independently to toggle `fold_enabled`, `cold_q8_enabled`, `mtp_enabled`, and `resident_10us_qualified` (without blocking exact Gate 0 progression):
- Paired block bootstrap (`4,000` replicates, seed `20261016`, `90%` CI, `>= 2,300` matched positions): top-1 agreement LCB `>= -2.0 pp` (equivalent `>= -0.5 pp`), mean KL ratio vs valid floor UCB `<= 1.25`, excess `|mean dNLL|` UCB `<= 0.05 nat`, high-margin excess flips one-sided McNemar `p >= 0.0125`, task-score retention LCB `>= -1%` relative.
- Resident switch target: synchronized p95 `< 10 µs` over `>= 10,000` switches; MTP enablement requires target-policy invariance + paired speedup LCB `> 1.01×`.

---

## 5. Locked Gate 1 & Gate 2 Roadmap to AA v5.0.2 (`Trophy 1` & `Trophy 2`)

1. **Gate 1 — Verified Physical Recovery & Semantic Routing:**
   - Generate Attempt 1 **exactly once** per task, persist full artifact + env state, fork disposable replicas across **6 matched arms**: `R0` (Stock+RF), `R1` (Flat specialist), `R2` (Compact evidence + fresh prefill), `R3` (Physical `POP` + identical `RET <= 64`), `R4` (`R3` + adaptive MTP), `R5` (`R4` + specialist-conditioned `~5.5 MB` assistant shim).
   - **Promotion Criteria:** `100%` corrupted-deliverable rejection; `100%` first-attempt identity; `0` lost artifacts / duplicate external mutations; `R3 vs R1` weighted execution lift `>= +4.0 pp` with family-clustered paired `90%` CI LCB `> 0` AND paired total-token UCB `< 0`; `R3 vs R2` exact semantic reconstruction with lower uncached prefill; untouched routing panel `> 95%` top-1 recall per class; retention within `-1%` relative.
2. **Gate 2A — 7-Arm Specialist Selection (`E_exec_recover` & `sdk_direct`, 3 seeds/arm):**
   - Select production policy maximizing verified successful tasks per GPU-second $\eta = \sum_i w_i \mathbf{1}[\text{verified}_i] / \text{GPU-sec}$ subject to quality & retention gates.
3. **Gate 2B — `B1 + B3` Arbitration, Adaptive MTP & Exact Omniscience:**
   - Pre-question + post-question two-tier counterfactual forks + evidence sensitivity $I_e(a)$ + 4L borrowing ranker; adaptive `K ∈ {0,1,2,4,6}` optimizing expected committed tokens per wall-second; isolated Omniscience calibration using exact marginal utility ($p > 48.2241\%$ at AA1 baseline) under `99%` dev recall floor.
4. **Trophy 1 → Trophy 2:**
   - **Trophy 1:** Qualified co-primary endpoint (`26B-A4B` or `12B Unified`, decided by Gate 2A) beats declared larger open peers (`Qwen3.8-27B = 20`, `Qwen4-35B-A3B = 25`) on identical official AA v5.0.2 protocols and matched single-GPU budgets.
   - **Trophy 2:** Scale verified mechanisms to `Gemma 4 31B Dense` (targeting `32–42` on 1× H100) and/or frontier-scale open MoE trunks with NVMe Macro-MoE + `B1+B3` verification to clear `47+` on full official AA v5.0.2.

---

## 6. Step 4 Final Verification Audit & Unified Disposition

### 6.1 Adversarial Audit → Fix-and-Reverify Loop (`NEEDS-FIX` → `VERIFIED-PASS`)
An independent Astra 6.3 (`gpt-6.3-astra xhigh`) adversarial audit (`/tmp/minsky-gemma4-socratic/step4_verify.md`) inspected all five modules in `experiments/gemma4_minsky/` and all three lane receipts. It initially issued `NEEDS-FIX` on **9 surgical certification gaps** (false `resident_10us_qualified=True` on a Python loop, incomplete router manifest error-handling, non-atomic thaw on late-layer corruption, unused `P` dimension in the 4,032 sweep, final-row-only RET logits, scalar-mean borrowing surrogate, hardcoded 23-layer audit metadata, trailing-vision heuristic + disconnected screenshot masks, and synthetic MTP `expected_ids`).

`@minsky-builder` resolved all 9 surgical items strictly inside `experiments/gemma4_minsky/` (zero out-of-scope edits) and regenerated all 3 lane receipts. Independent live re-verification (independent `5.24.1` CPU execution of `test_gemma4_minsky.py`, SHA-256 verification of all 5 source files & 3 receipts against disk, `recompute_gate0_verdict()` across all 3 lanes, and live adversarial Attacks A–F covering strict `G0-6` mode rejection, closed-span persistence across `POP`, fail-closed malformed/incomplete router manifests, and atomic thaw rejection on empty `meta_sha256` / late-layer payload flips / `mm_span_cursor` mutation) confirmed **`VERIFIED-PASS`** for the complete 10-contract Gate 0 prototype!

### 6.2 Final Verified Receipts & Source Fingerprints (`G4P2-20261218`)
- **Source SHA-256s (`experiments/gemma4_minsky/`):** `gemma4_minsky_cache.py` (`03d42f11b58e`), `gemma4_pass2_mechanisms.py` (`1db0be24dfe1`), `frozen_kline_router.py` (`bef5d1e5b710`), `gate0_gemma4_parity.py` (`c6e19bc2c71a`), `test_gemma4_minsky.py` (`98fbbd062cd6`).
- **3 Verified Lane Receipts (`OVERALL_GATE0_PASS = true`, `recompute_gate0_verdict == verdict`, `observed == expected` 10/10, `prereg_budget_sha256 = 422fb312afe2...`, all 4 optional flags honestly `false`):**
  1. `experiments/gemma4_minsky/receipts/gate0_519-cu-bf16_receipt.json` (`e8e7e89add53`, RTX 3090 CUDA BF16, `transformers 5.19.0`, `10.93s`)
  2. `experiments/gemma4_minsky/receipts/gate0_519-cu-fp32_receipt.json` (`2e48728b4cda`, RTX 3090 CUDA FP32, `transformers 5.19.0`, `9.858s`)
  3. `experiments/gemma4_minsky/receipts/gate0_524-cpu-fp32_receipt.json` (`efbe8b4fd6f7`, CPU FP32, `transformers 5.24.1`, `6.753s`)
- **Key Independently Audited Numbers Across All 3 Lanes:**
  - **G0-1:** `dummy_updates = 0` (live-wrapped), `dummy_snapshot_bytes = 0`, `cache_identity_ok = true`, `5/5` HF configs verified (`5.19.0` `past_key_values`, `5.24.1` `cache` + exact `DummyLayer` sets).
  - **G0-2:** **`2,372/2,372` RET query rows** verified (`max_abs = 0.0`, `kl = 0.0`, `16/16` TF & AR) across eager + delta + production `W=1024/512` windows.
  - **G0-3:** **`4,032/4,032`** genuine `BranchRelativeExtentAllocator` sweep (`1,792` distinct `P=16` vs `P=64` cases, `0` dup/missing, `0 B` copy, `0` UAF), `4×1,200` nested + 6 interleaved post-POP (`0.0` diff), `0 B` pre-window undo, `0.0` inner-COMMIT/outer-POP diff.
  - **G0-4:** Atomic Dynamic/Static/Cold-L thaw (`0.0` diff, `data_ptr_stable = true`, `tail_nonzero = 0`) + 100% atomic rejection on empty `meta_sha256`, late-layer payload flip, `mm_span_cursor`, and `record_past` tampering (destination KV verified untouched).
  - **G0-5:** E4B borrower-only suffix vs full rerun = **`0.0`** (`head_change = 0.372–0.407`, `donor_kv_equal = true`); detached-residual pure donor K/V grads (`13.44/13.40` enabled, `null` frozen); real SDPA 4L borrowing head `A→B→A` with `h[p-1]` = **`0.0`** target diff, `0 B` persistent assistant KV.
  - **G0-6:** `5/5` local `26B-A4B` GGUF binary `k_norm` SHA `967c035f...` (`fp64_score_max_abs = 1.998e-15 <= 1e-12`), `18` `12B/31B` layers honestly labeled as external Rev 2 HF range-audit metadata, 100% strict negative-control fallback (`fold_enabled = false` until full-checkpoint numerical gate).
  - **G0-7:** `120` MoE router slots: `0/120` exact & Cold-L mismatches (`0.0` diff); Q8 flipped `28/120` (BF16, `18.23×` KL amp) & `35/120` (FP32, `230.61×` CUDA / `229.57×` CPU KL amp); full-evict Q8 packed blocks bit-identical (`0.0`), `7,680 B` zero-mean bias (`2.33e-9`), `0` certified stability violations (`cold_q8_enabled = false`).
  - **G0-8:** Explicit span journal (`closed_span_stayed_closed_across_pop = true`, `audio_false_blocks = 0`), real `create_explicit_gemma4_masks` in 2-screenshot child poison (`child_logit_shift = 1.2246 / 1.1915`, `parent_poison_diff = 0.0`), multinomial-sampled multimodal replay `preupdate_logratio_max_abs = 0.0`.
  - **G0-9:** 10,000 immutable LoRA switches (`base_sha` equal), live target-driven MTP verification `0..K` across `K∈{0,1,2,4,6}` + `processed=25, selected=26` boundary (`rejected_poison_diff = 0.0`, `unauthorized_effects = 0`), `TransactionalTMSGraph` `stale_verified_claims = 0`.
  - **G0-10:** `W-1+M` oracle (`C=1024: 2,016/130,816`; `C=2048: 0` through `M=1025`, `1` at `M=1026`), modality-separated K-Line router `48/48` cosine / paired alt-template / ridge + fail-closed `SafeKLineDispatcher` Stock fallback (`resident_10us_qualified = false` honestly preserved until synchronized GPU CUDA-event benchmark).

### 6.3 Honest Scope Boundaries & Next Frontier Actions (For `@coordinator`)
1. **#1 Highest-Leverage Native Silicon Action:** Land the `C = 2048` (`next_power_of_two(min(ctx_cap, W - 1 + rt->m_max))`) SWA ring fix in `/home/omen/worktrees/eureka-minsky-register/host/llb_gemma4.h` (eliminating `130,816` invalid Q-K refs at saturated `M=512` for `+200 MiB` on 26B) + `2×8` Q-head tiling for 12B global decode + synchronized 10,000-switch CUDA-event latency benchmark to qualify `resident_10us_qualified`.
2. **Production Runtime Hygiene (Gate 1 Prep):** Port the verified `TransactionalTMSGraph` ordering fix into `experiments/aa_v5_elite/minsky_vector_graph_runtime.py` (untouched during Gate 0 due to ownership isolation) and qualify `fold_enabled`, `cold_q8_enabled`, `mtp_enabled` on full `26B-A4B` / `12B` / `31B` checkpoints under `Verdict Gates v2`.
3. **Decisive Frontier Experiment (Gate 1 → Gate 2A):** Run paired `R0–R5` physical-rollback recovery on identical persisted failures, followed by the locked 7-arm (`A..F`, incl. param-matched `C+ r=224` vs `F r=64`) `26B-A4B` router-steered vs `12B` dense execution & `sdk_direct` trial.

---

## SUMMARY

- **Final Verdict (`G4P2-20261218`):** **`VERIFIED-PASS` on Gate 0 Prototype (`10/10` sub-gates across `519-cu-bf16`, `519-cu-fp32`, `524-cpu-fp32`; `8/8` unit tests PASS on both `5.19.0` & `5.24.1`; all 9 Step-4 Astra adversarial findings resolved and independently re-verified; all 4 optional production flags honestly `false` pending full-checkpoint / GPU-event qualification).**
- **Locked Co-Primary Architecture:** **`Gemma 4 26B-A4B`** (native CUDA execution & `148.685 MB` shared + `7,680 B` router-steered challenger: `177.8 tok/s`, `53.55%` active shared weights, `6.6×` faster BF16 merge, lower KV `< 61,440` toks) + **`Gemma 4 12B Unified`** (dense multimodal RLVR, native audio, `8.0 KiB/tok` folded global KV `> 61,440` toks), **`Gemma 4 E4B`** (local CI & exact KV-neutral suffix testbed), and **`Gemma 4 31B`** (dense frontier ceiling).
- **Hard Empirical Proofs Locked:** `23/23` strictly channel-constant global `k_norm.weight` tensors (`5/5` local GGUF verified `1.998e-15` FP64 error + `18/18` HF range-audited); `18.23×` (BF16) / `230.61×` (FP32) causal MoE routing KL amplification under Q8 rollback locking lossless active rollback; `0.0` target diff & `0.0` rejected-draft poison diff on real SDPA 4L KV-borrowing heads; `C = 2048 -> M_max = 1025` ring safety bound; exact `48.2241%` Omniscience break-even rule.
- **#1 Immediate Next Frontier Step:** Land `kv_cap = 2048` + synchronized CUDA-event `FrameRoot` switching in `host/llb_gemma4.h`, port `TransactionalTMSGraph` to `minsky_vector_graph_runtime.py`, and launch the matched `R0–R5` Gate 1 recovery + 7-arm `26B` router-steered vs `12B` dense execution trial.
