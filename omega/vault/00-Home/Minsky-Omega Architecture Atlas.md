---
zoom_level: 0
parent: ""
prerequisites: []
children:
  - "[[Shared-Prefix Batched MoE Decoding]]"
  - "[[Reversible Recurrent State and Deferred Commit]]"
  - "[[Transactional Multi-Process Agency]]"
  - "[[Orthogonal MoE Steering and Budgeted Search]]"
sources:
  - classics
  - receipts
  - c6-tx
  - c6-silicon
  - c6-arena
takeaway: "Minsky-Omega treats multi-agent LLM inference as a transactional, reversible computer architecture spanning GPU memory hierarchy, recurrent state algebra, POSIX 2PC, and Minskyan cognitive control."
epistemic_tier: "SYSTEM-MAP"
---

# Minsky-Omega Architecture Atlas

Standard inference runtimes treat language model decoding as an append-only token stream (`B = 1`, linear KV growth, irreversible state mutation, and unmanaged external tool processes). When parallel reasoning agents branch from a shared context, execute speculative edits against a real filesystem, verify algebraic subgoals, and roll back failed trajectories, that flat abstraction breaks along four distinct hardware and theoretical fault lines: GDDR6X memory-bandwidth starvation on single-stream Mixture-of-Experts (MoE) decoding, destructive in-place matrix overwrite in linear-recurrent hybrid layers, cross-branch state splicing across unsynchronized OS processes, and unbilled compute confounds when comparing search algorithms.

![[Minsky-Omega Architecture Atlas.svg]]

*The four-layer Minsky-Omega systems stack connects sm_86 GPU memory geometry (Gemma-4 SWA slack and Qwen3.5 GDN register replay) through zero-pointer POSIX 2PC and 232 B OECP-2 witnesses to Minskyan router steering and dual-budget Knuth 0-1 verification.*

## Mechanism & Formal Model

Minsky-Omega unifies four classical computer science substrates directly onto two concrete local transformer/hybrid silicon geometries measured on an NVIDIA RTX 3090 (`sm_86`, 24,576 MiB GDDR6X, 936 GB/s peak bandwidth).

| Silicon Geometry | Layer Split & Routing | Destructive Recurrent State | Global KV Geometry | Local SWA Geometry |
|---|---|---|---|---|
| `Gemma-4 26B-A4B` (`Q4_K_XL`, 15.917 GiB) | 25 SWA : 5 Global (`L = 30`), 128 MoE top-8 | None ($\Omega_t = \emptyset$) | 10,240 B/tok folded `K=V` (unrotated; 128/512 RoPE on read) | 200 KiB/tok, `W = 1,024`, circular runway `C = 2,048` (1,024 slack) |
| `Qwen3.5-9B` (`Q8_0`) | 24 Gated DeltaNet : 8 Attention (`L = 32`) | 48.000 MiB FP32 `S0` (24 × 32 × 128 × 128) + 8.250 MiB conv1d | 32.0 KiB/tok | N/A |

Every speculative search round is modeled as a delimited multi-shot continuation (`LlbContinuation`, 128 B; Danvy & Filinski 1990) executing inside an optimistic transaction (`LlbOmegaTx`) over six coupled state domains: continuation frames, execution plans (`LlbExecPlan`, 408 B), non-mutating KV views (`LlbKvView`, 320 B), recurrent GDN logs (`592,896 B/tok`), POSIX workspace overlays (`LlbWorldStm`), and cryptographic proof witnesses (`OECP-2`, 232 B). All speculative tokens—accepted, rejected, or padded—advance one non-refundable physical compute odometer (`LlbWorkMeter`) before GPU kernel launch so search wins cannot hide behind unbilled parallel work.

Four architectural pillars partition the design space, each zooming down into concrete CUDA/C11 mechanisms (`Level 2`), first-principles CS and physics theorems (`Level 3`), and empirical falsifications (`Level 4`):

1. **Silicon Memory & Batched Attention:** [[Shared-Prefix Batched MoE Decoding]] amortizes shared trunk (1.795 GB) and LM-head (0.784 GB) weight reads across eight parallel branches inside Gemma-4's existing 1,024-slot SWA ring slack with 0 B added KV allocation, coupled with $SO(2)$ inverse-query RoPE views, two-tier `H-Q8_0+1b QJL` / `TQ-3.5` quantization, and read-only `DualGate` probing.
2. **Reversible Recurrent Memory:** [[Reversible Recurrent State and Deferred Commit]] solves destructive matrix overwrite in Gated DeltaNet ($S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$) by keeping the 48.000 MiB base state `S0` read-only in HBM and evolving seven provisional steps in `sm_86` registers (0 B spills) with compact rank-1 forward replay instead of unstable backward inversion ($\kappa \approx 3,049$/step).
3. **Transactional Multi-Process Agency:** [[Transactional Multi-Process Agency]] binds all six staged resources to one `(boot_id, generation, slot)` owner via domain-separated SHA-256 seals, replaces megabyte KV transfers with 232 B checked `OECP-2` lemmas merged in a Belnap four-valued lattice, and linearizes publication through a single no-replace POSIX `link()` + `unlink()` + `fsync(commits/)` commit point.
4. **Minskyan Cognitive Control & Verification:** [[Orthogonal MoE Steering and Budgeted Search]] translates Minsky's K-lines (AIM-516) and Censors (SoM Ch. 27) into a 61,440 B orthogonal Walsh-Hadamard router-logit bias table (`G4AgencyBank`), evaluated on a 20-task Knuth 0-1 comparator-network synthesis arena under matched physical-row (4,096 rows) and wall-clock (24.0 s) budgets.

## Empirical Measurements & Receipts

| Subsystem | Epistemic Status | Verified Primary Measurement | Primary Receipt |
|---|---|---|---|
| `G4SuffixBatch` (`B = 8`, `ctx = 4,096`) | Live RTX 3090 | 490.223 vs 138.501 tok/s (3.539×, CI90 3.536–3.545×), 0 B KV added, `v2core` 2,304/2,304 PASS | [`w1_suffix_batch_receipt.json`](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json), [`w1a_v2core_rtx3090_receipt.json`](../../receipts/c6-silicon/w1a-v2core/w1a_v2core_rtx3090_receipt.json) |
| `W1-A` 2,304-Pos `v2core` Quality | Live RTX 3090 | 2,304/2,304 native-vs-full top-1, 0.0 repeat drift, 4/4 gates PASS (`kl_ratio 1.0151`) | [`w1a_v2core_rtx3090_receipt.json`](../../receipts/c6-silicon/w1a-v2core/w1a_v2core_rtx3090_receipt.json) |
| `DualGate` + `ReTree` (`793ba6ce`) | Live RTX 3090 | 512/512 exact, 128/128 unprobed match, 4.41–4.81 ms probe, 240.89 vs 239.30 `linear_k4` tok/s | [`w2_3_retree_bench_rtx3090_receipt.json`](../../receipts/c6-silicon/w2-3-retree/w2_3_retree_bench_rtx3090_receipt.json) |
| Deferred GDN Commit (`2a7bbdf4`) | Live RTX 3090 | 12.208 MiB vs 288.000 MiB (23.59×), 2.25–2.27× kernel speedup, 8/8 GPU exact, 135-sample replay `ok: true` | [`w3_gdn_deferred_rtx3090_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json), [`w3_pi_gdn_raw135_rtx3090_receipt.json`](../../receipts/c6-silicon/w3-pi-gdn/w3_pi_gdn_raw135_rtx3090_receipt.json) |
| `Inv-Q-Rot` (`ef188c83`) | Live RTX 3090 | 2.42e-8 max drift across 1,572,864 B bit-identical keys, 0 B KV copy | [`w3_inv_qrot_rtx3090_receipt.json`](../../receipts/w3-join-hogwild/w3_inv_qrot_rtx3090_receipt.json) |
| `LlbOmegaTx` 2PC (`282288d2`) | Multi-Process Linux | 293/293 Clang, 44/44 `fork()+SIGKILL` (`tmpfs` + Btrfs), 14/14 `sm_86` 0 B spills | [`c6_tx_receipt.json`](../../receipts/c6-tx/c6_tx_receipt.json) |
| `OECP-2` Proof Witnesses (`d38dadd1`) | Multi-Process Linux | 232 B wire, 11.62 µs IPC, 1,856/1,856 tamper rejects, 95.38% DAG work saved | [`w3_proof_witnesses_receipt.json`](../../receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json) |
| `C6-ARENA` Mini-Canary (`7535edf8`) | Live RTX 3090 Diagnostic | 14 live 232 B witnesses on `sort_n8`, `verify 0.018%` wall; 0 solves under 128-tok horizon | [`raw_t_arm2_omega.json`](../../receipts/c6-arena/mini-canary/raw_t_arm2_omega.json) |

## Failure Boundaries & Scope Limits

Five candidate ideas failed preregistered gates and remain documented as permanent negative results rather than hidden regressions: active-SWA `TQ-3.5` (92/120 synthetic MoE router flips), `COMMIT_COMPACT` manifold compaction (1.69048 nats KL), backward Sherman-Morrison GDN unrolling (retired despite certified FP64 guard because forward replay is simpler and faster), tool-free unconditional rewind (+15.23% AIME wall time for 0 net solve gain), and synthetic library synthesis (beaten 16.18× by fresh bidirectional search). Additionally, formal Lean 4 proof authoring for the Omega headers (`C6-LEAN`) was cut by via negativa after an independent coverage audit ([`lean_coverage_review.md`](../../astra_reviews/lean_coverage_review.md)) verified that 0 of 13 Omega headers had end-to-end Lean coverage, preserving the existing 536-theorem `effortless-eureka/lean` library untouched.

## Primary Sources & Evidence

- Mathematical classics & silicon mapping: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md), [`frontier_arxiv_twitter.md`](../../dossiers/frontier_arxiv_twitter.md), [`ceiling6_power_research_arenas.md`](../../dossiers/ceiling6_power_research_arenas.md)
- Adversarial audits & preregistrations: [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md), [`c6_round2e_micro_stamp.md`](../../astra_reviews/c6_round2e_micro_stamp.md), [`lean_coverage_review.md`](../../astra_reviews/lean_coverage_review.md), [`2026-12-26-c6-power-arena.md`](../../prereg/2026-12-26-c6-power-arena.md)

## Zoom in

- [[Shared-Prefix Batched MoE Decoding]]
- [[Reversible Recurrent State and Deferred Commit]]
- [[Transactional Multi-Process Agency]]
- [[Orthogonal MoE Steering and Budgeted Search]]

> **Up** · Vault root
> **Prerequisites** · Start here
> **Built From** · [[Shared-Prefix Batched MoE Decoding]], [[Transactional Multi-Process Agency]]
> **Next** · [[Shared-Prefix Batched MoE Decoding]]
