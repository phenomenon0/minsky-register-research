---
zoom_level: 1
parent: "[[Minsky-Omega Architecture Atlas]]"
prerequisites:
  - "[[Minsky-Omega Architecture Atlas]]"
children:
  - "[[Register-Only Deferred GDN Commit]]"
sources:
  - save
  - inverse
  - classics
takeaway: "Deferred register-only verification plus compact rank-1 forward replay gives bit-exact speculative rollback on 48 MiB Gated DeltaNet states at 12.208 MiB total recovery (23.59x cut) and 2.27x GPU kernel speedup."
epistemic_tier: "LIVE RTX 3090"
---

# Reversible Recurrent State and Deferred Commit

Pure attention transformers make speculative rollback trivial: appending tokens never mutates historical key-value rows, so rejecting tokens after prefix index $r$ reduces to decrementing a cursor pointer in $O(1)$ time and 0 B extra storage. Hybrid linear-attention architectures such as `Qwen3.5-9B` destroy that invariant. Across 24 Gated DeltaNet (GDN) layers, 32 value heads per layer maintain a dense $128 \times 128$ FP32 associative memory matrix $S_t \in \mathbb{R}^{128 \times 128}$, totaling $24 \times 32 \times 128^2 \times 4 = 50,331,648\text{ B}$ (48.000 MiB) of mutable state alongside an 8,650,752 B (8.250 MiB) short causal convolution buffer. Because every speculative step overwrites $S_{t-1}$ in place, verifying an $M = 7$ token draft forces a choice between three fundamental mechanisms: full snapshot rings, algebraic backward inversion, or register-resident deferred forward replay.

![[Reversible Recurrent State and Deferred Commit.svg]]

*Three rollback regimes for a 48.000 MiB Gated DeltaNet state across M = 7 draft steps: 6-slot snapshot ring writes 288.000 MiB (384.0 MiB HBM traffic); backward inversion amplifies noise by kappa ~ 3,049 per step; deferred register verify plus forward log replay keeps S0 read-only in HBM at 12.208 MiB total recovery and 2.27x kernel speedup.*

## Mechanism & Formal Model

At each token step $t \in \{1,\dots,M\}$, each Gated DeltaNet head updates its matrix state via a decayed rank-1 Householder-like delta rule:

$$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t$$

where $\alpha_t \in (0, 1]$ is the learned scalar forget gate, $\beta_t \in (0, 2)$ is the step size, and $k_t, v_t, q_t \in \mathbb{R}^{128}$ are normalized key, value, and query vectors.

Comparing the three rollback architectures exposes why deferred forward replay dominates both alternatives:

1. **Snapshot Ring (Floor A — Brute-Force Persistence):** Saving $S_1,\dots,S_{M-1}$ prior to verification allocates $(M - 1) \times 48.000\text{ MiB} = 288.000\text{ MiB}$ (301,989,888 B) beyond `S0`. Worse, writing six 48 MiB matrices during verification drives total HBM read/write traffic to `384.0 MiB` per 7-token speculative burst, saturating GDDR6X bandwidth even when only $r = 1$ token is accepted.
2. **Sherman-Morrison Backward Unrolling (Demoted):** Because $I - \beta_t k_t k_t^\top$ has explicit rank-1 inverse $I + \frac{\beta_t}{1 - \beta_t \|k_t\|^2} k_t k_t^\top$, one can attempt to invert $S_M \mapsto S_r$ algebraically. However, auditing all 768 real `Qwen3.5-9B` heads revealed minimum decay $\alpha_0 = 0.000328$, so dividing by $\alpha_t$ magnifies FP32 rounding noise by $\kappa \approx 1/\alpha_0 \approx 3,049\times$ per step, reaching $4.26 \times 10^{10}$ max error across $L = 4$ unguarded steps ([[Falsification — Backward Sherman-Morrison GDN Unrolling]]).
3. **Register-Only Deferred Commit (Production Path):** Inspired by Bennett (1973) and Griewank (2000) forward checkpoint-replay ([[Reversible Computing, Pebbling and Landauer Conditioning]]), `host/llb_qwen_gdn_deferred.cuh` (`2a7bbdf4`) splits speculative execution into two kernels. During `q4_gdn_deferred_verify_cuda` (69 registers/thread, 0 B stack, 0 spills, 0 B shared memory), each CUDA block loads its slice of `S0` **read-only** from HBM into thread registers, advances provisional state strictly inside registers across all $M = 7$ steps to emit draft outputs $o_1,\dots,o_7$, and appends only the compact per-step update tuple $(\alpha_t, \beta_t, k_t, v_t)$ (`592,896 B/tok`) to a tiny log. Once acceptance length $r \in \{0,\dots,7\}$ is known, `q4_gdn_deferred_commit_cuda` (40 registers/thread, 0 spills) replays strictly steps $1 \dots r$ into `S0` in one coalesced pass. If $r = 0$, the commit kernel is skipped entirely and `S0` remains untouched at zero HBM write cost.

## Empirical Measurements & Receipts

Full memory accounting separates the recurrent rank-1 update log from the companion short causal convolution state so compression ratios are never overstated (`w3_gdn_deferred_cpu_receipt.json`, `round4_final_signoff.md`):

- **Recurrent update log ($M = 7$):** $7 \times 592,896\text{ B} = 4,150,272\text{ B}$ (3.958 MiB — 72.76× smaller than the 288.000 MiB snapshot ring on recurrent bytes alone).
- **Short causal convolution recovery buffer:** $8,650,752\text{ B}$ (8.250 MiB).
- **Complete deferred recovery storage:** $12,801,024\text{ B}$ (12.208 MiB — **23.59× reduction** vs. 288.000 MiB while the 48.000 MiB `S0` base matrix remains resident).
- **HBM traffic:** `171.747 MiB` deferred vs. `384.0 MiB` snapshot ring (**55.27% HBM traffic reduction**).

On live RTX 3090 (`w3_gdn_deferred_rtx3090_receipt.json`, `compute-sanitizer --tool memcheck`: 0 memory errors), bit-exactness passed on **8/8 GPU** and **17/17 CPU** prefix lengths (`0` FP32 byte diffs, `4/4` CPU and `2/2` GPU single-bit corruption negative controls caught). Pooled verify+commit latency achieved **0.4399×** of the snapshot ring (**2.27× faster**, CI90 `[0.4357, 0.4436]`) and **0.6417×** of full-backup replay (**1.56× faster**, CI90 `[0.6370, 0.6460]`), scaling cleanly across acceptance lengths: `r = 1` ran at `0.3975×` vs. ring (`0.4859×` vs. backup), `r = 4` at `0.4066×`, and `r = 7` at `0.5155×` (`0.9450×` vs. backup).

## Failure Boundaries & Scope Limits

Two boundaries bound this proof. First, the 2.27× speedup measures the isolated GDN verify-and-commit CUDA kernel pair across $r \in \{1, 4, 7\}$, not full 32-layer end-to-end `Qwen3.5-9B` decoding throughput (where attention, dense SwiGLU FFN, and LM-head layers dilute the kernel share). Second, while the initial RTX 3090 receipt omitted raw block timings, Ceiling 6.0 Unit 2B-2 closed offline auditability cleanly ([`w3_pi_gdn_raw135_rtx3090_receipt.json`](../../receipts/c6-silicon/w3-pi-gdn/w3_pi_gdn_raw135_rtx3090_receipt.json), `compute-sanitizer --tool memcheck`: 0 errors): all 135 counterbalanced `cudaEventElapsedTime` microsecond samples (`3` regimes × `15` blocks × `3` arms) reproduced pooled `0.44404` (`2.252×` vs. ring, CI90 `[0.43973, 0.44797]`) and `0.64794` (`1.543×` vs. backup, CI90 `[0.64317, 0.65308]`), with `replay_gdn.py` verifying 100% bit-identical CI90 reconstruction (`mismatches: []`, `ok: true`). For million-token horizons ($M \gg 7$), flat per-step logs scale as $O(M)$ and must nest inside Griewank binomial pebble intervals.

## Primary Sources & Evidence

- Live RTX 3090 & CPU receipts: [`w3_gdn_deferred_rtx3090_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json), [`w3_pi_gdn_raw135_rtx3090_receipt.json`](../../receipts/c6-silicon/w3-pi-gdn/w3_pi_gdn_raw135_rtx3090_receipt.json), [`w3_gdn_deferred_cpu_receipt.json`](../../receipts/w3-gdn-deferred/w3_gdn_deferred_cpu_receipt.json) (`2a7bbdf4:host/llb_qwen_gdn_deferred.cuh`, `tests/test_qwen_gdn_unroll.c`)
- Full storage audit & classical foundations: [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md), [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§§2.1–2.2)

## Zoom in

- [[Register-Only Deferred GDN Commit]]

> **Up** · [[Minsky-Omega Architecture Atlas]]
> **Prerequisites** · [[Minsky-Omega Architecture Atlas]]
> **Built From** · [[Register-Only Deferred GDN Commit]]
> **Next** · [[Register-Only Deferred GDN Commit]]
