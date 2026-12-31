---
zoom_level: 1
parent: "[[Minsky-Omega Architecture Atlas]]"
prerequisites:
  - "[[Minsky-Omega Architecture Atlas]]"
children:
  - "[[Dual-Budget Metering and Knuth 0-1 Arena]]"
sources:
  - batch
  - arena
  - classics
takeaway: "Zero-sum Walsh-Hadamard router-logit steering (61,440 B across middle MoE layers 6..24) induces 8/8 unique deterministic trajectories at 491.237 tok/s, but routing diversity alone does not guarantee verified solve gains without budget-matched evaluation."
epistemic_tier: "LIVE RTX 3090"
---

# Orthogonal MoE Steering and Budgeted Search

Under deterministic greedy decoding (`T = 0`), spawning eight parallel branches from a single prompt yields zero search value: every lane selects the identical top-8 experts out of 128 at all 30 layers and emits eight byte-identical copies of one token stream. Conventional fixes inject high-temperature sampling noise at the output vocabulary softmax—which corrupts syntax and JSON/code formatting uniformly across layers—or maintain multiple LoRA adapters in VRAM. Minsky-Omega instead operationalizes Minsky's K-line Level-Band Principle (AIM-516) and Censors (SoM Ch. 27) directly inside Gemma-4's MoE router logits using an orthogonal 61,440-byte Walsh-Hadamard bias bank (`G4AgencyBank`), paired with a strict dual-budget verification arena that refuses to confuse trajectory diversity with actual problem solving.

![[Orthogonal MoE Steering and Budgeted Search.svg]]

*G4AgencyBank applies an 8-lane x 128-expert zero-sum Walsh-Hadamard bias table modulated by a Gaussian middle-layer envelope (layers 6 to 24, centered at 15), leaving input parsing (0..5) and output syntax (25..29) unsteered while exhibiting an inverted-U diversity curve peaking at alpha = 0.35 (8/8 unique trajectories, collapsing to 4/8 at alpha = 0.70).*

## Mechanism & Formal Model

In `Gemma-4 26B-A4B`, each layer $\ell \in \{0,\dots,29\}$ computes pre-softmax router logits $\mathbf{r}_{\ell,t} \in \mathbb{R}^{128}$ before selecting the top-8 experts (`g4_router_topk8_bias_w32`). `G4AgencyBank` (`2607ad63:host/llb_gemma4_suffix_batch.h`) precomputes an $8 \times 30 \times 128$ BF16 steering tensor ($61,440\text{ B}$ total, $7,680\text{ B/lane}$, `0` weight fine-tuning):

$$\tilde{r}_{\ell,t}^{(i)}(e) = r_{\ell,t}^{(i)}(e) + \alpha \cdot w(\ell) \cdot H_{i,\pi_\ell(e)}, \qquad \sum_{e=0}^{127} H_{i,\pi_\ell(e)} = 0$$

where $H_i \in \{\pm 1\}^{128}$ are mutually orthogonal rows of a $128 \times 128$ Walsh-Hadamard matrix ($H_i^\top H_j = 0$ for $i \neq j$, excluding the constant row $H_0$ so every lane has exact zero mean across experts, verified via Shewchuk exact summation in `unit2c`), $\pi_\ell$ is a deterministic layer-seeded permutation, and $w(\ell)$ is Minsky's **Level-Band Gaussian envelope** centered at layer 15 with width $\sigma = 4$ and clamped to zero outside $\ell \in [6, 24]$. Keeping early layers ($0 \dots 5$) and late layers ($25 \dots 29$) strictly unsteered ($w(\ell) = 0$) preserves prompt tokenization comprehension and surface output grammar while biasing intermediate reasoning coalitions into orthogonal expert subspaces.

Complementing positive K-line steering, `LlbMonitor` (`72 B`) extracts zero-weight-read B-Brain telemetry at every step—measuring mid-band router margin $m_{\text{route}} = r^{(8)} - r^{(9)}$ and entropy $H_{\text{route}}$—and supports a **repulsive censor bias** that penalizes the specific expert coalition active during a failed branch so retries do not repeat identical dead ends ([[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]).

## Empirical Measurements & Receipts

Live RTX 3090 telemetry on `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`ctx = 4,096`, `B = 8`, `D = 64` greedy steps, `w1_suffix_batch_receipt.json`) reveals a sharp **inverted-U steering curve**:

| Steering Arm (`ctx = 4,096`, `T = 0`) | $\alpha$ | Unique Traj. (of 8) | `div_step8` | `div_step32` | `div_step64` | Mean Unique Experts $u(8)$ | Agg. tok/s (Speedup) | `LlbMonitor` ms/step |
|---|---|---|---|---|---|---|---|---|
| `treat_d_agency_a000_ctx4096` | 0.00 | 1 / 8 | 0.0000 | 0.0000 | 0.0000 | 8.00 | 539.104 (3.893×) | 0.176 |
| `treat_d_agency_a015_ctx4096` | 0.15 | 8 / 8 | 0.0000 | 0.5402 | 0.7015 | 22.96 | 503.171 (3.632×) | 0.225 |
| `treat_d_agency_a035_ctx4096` | 0.35 | 8 / 8 | 0.0000 | 0.6027 | 0.7651 | 27.56 | 491.237 (3.540×) | 0.259 |
| `treat_d_agency_a070_ctx4096` | 0.70 | 4 / 8 | 0.0000 | 0.4710 | 0.5971 | 22.91 | 503.996 (3.630×) | 0.257 |

At $\alpha = 0.35$, deterministic greedy lanes stay aligned during initial framing (`div_step8 = 0.0000`) and then smoothly diverge across all 8 trajectories (`div_step32 = 0.6027`, `div_step64 = 0.7651`) while expanding active experts from 8.0 to 27.56/layer at 491.237 tok/s. Pushing $\alpha$ to `0.70` over-saturates the router and collapses diversity back down to 4/8 unique trajectories (`div_step64 = 0.5971`). In the separate repulsive-censor test, stable low-gain steering produced 0/32 flips (`repulsive_stable_flips = 0`) while strong repulsive gain flipped 18 tokens (`step0_logit_shift = 2.140`, `u_b = 9.533`, `0` CUDA graph resets).

## Failure Boundaries & Scope Limits

Orthogonal routing diversity is a **substrate capability**, not a benchmark win. Two empirical gates enforce that distinction:

1. **Over-steering grammar collapse:** Excessive bias ($\alpha \ge 0.70$) narrows rather than broadens trajectory diversity and degrades syntax, while tiny stability-certificate repulsive bias (`eta = 1e-4`, `max_abs = 1e-4`, $2\|b\|_\infty \le 2\times 10^{-4}$) left 32/32 diagnostic tokens unchanged.
2. **Live mini-canary reality check:** In the three-task Knuth 0-1 comparator-network mini-canary (`raw_t_arm0_flat.json`, `raw_t_arm1_bon.json`, `raw_t_arm2_omega.json`), all three arms hit a 128-token formatting horizon before producing valid shrinking edits (`arm0_flat`: 96/96 `finish=length`, 0 parses; `arm1_bon`: 95/96 parse failures, 1 refuted on mask 1; `arm2_omega`: 14 live 232 B witnesses verified on `sort_n8`, `verify 0.018%` / `tx 0.006%` wall, 0 improvements). Whether `G4AgencyBank` + transactional ratcheting beats matched-budget baselines on verified solves remains strictly undecided until prompt framing is tightened and the frozen 20-task dual-budget sweep completes ([[Dual-Budget Metering and Knuth 0-1 Arena]]).

## Primary Sources & Evidence

- Live RTX 3090 router-steering sweep: [`w1_suffix_batch_receipt.json`](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) (`2607ad63:host/llb_gemma4_suffix_batch.h`, `tests/gemma4_suffix_batch.c`)
- Live 3-arm mini-canary receipts: [`raw_t_arm0_flat.json`](../../receipts/c6-arena/mini-canary/raw_t_arm0_flat.json), [`raw_t_arm1_bon.json`](../../receipts/c6-arena/mini-canary/raw_t_arm1_bon.json), [`raw_t_arm2_omega.json`](../../receipts/c6-arena/mini-canary/raw_t_arm2_omega.json)
- Classical K-line & Censor synthesis: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§§1.1–1.3, 4.2)

## Zoom in

- [[Dual-Budget Metering and Knuth 0-1 Arena]]

> **Up** · [[Minsky-Omega Architecture Atlas]]
> **Prerequisites** · [[Minsky-Omega Architecture Atlas]]
> **Built From** · [[Minsky Society of Mind — K-Lines, Level-Bands and Censors]]
> **Next** · [[Dual-Budget Metering and Knuth 0-1 Arena]]
