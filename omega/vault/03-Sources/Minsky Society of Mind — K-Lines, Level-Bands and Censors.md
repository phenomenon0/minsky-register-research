---
zoom_level: 3
parent: "[[Dual-Budget Metering and Knuth 0-1 Arena]]"
prerequisites:
  - "[[Dual-Budget Metering and Knuth 0-1 Arena]]"
children:
  - "[[Falsification — Tool-Free Rewind on AIME and TB20]]"
sources:
  - classics
  - suffix-batch
  - unit2c-smoke
takeaway: "Minsky's AIM-516 Level-Band Principle and SoM Ch. 27 pre-emptive Censors map directly onto zero-mean Sylvester-Hadamard MoE router biases across intermediate layers 6..24 and Shewchuk-exact BF16 repulsive router projections."
epistemic_tier: "THEORY-SOURCE"
---

# Minsky Society of Mind — K-Lines, Level-Bands and Censors

Forking $B = 8$ parallel continuations from a shared prompt prefix yields zero effective exploration if deterministic or low-temperature decoding collapses every lane onto the same Mixture-of-Experts routing trajectory, or if popping a failed branch causes the retry to regenerate the identical error loop ten times in succession. Conversely, perturbing expert routing uniformly across all thirty layers of a sparse MoE transformer corrupts early lexical perception and late surface syntax. Marvin Minsky solved both control problems fifty years ago in *A Framework for Representing Knowledge* (MIT AI Memo 306, 1974), *K-Lines: A Theory of Memory* (MIT AI Memo 516, 1979), and *The Society of Mind* (1986, Ch. 6 & Ch. 27).

![[Minsky Society of Mind — K-Lines, Level-Bands and Censors.svg]]

*Level-banded Walsh-Hadamard K-lines steer intermediate MoE layers 6..24 while clamping perceptual and lexical fringes to zero, paired with pre-emptive repulsive censor projections that displace failed expert coalitions.*

## Mechanism & Formal Model

In AIM-516 (pp. 8–9, 19–21), Minsky formulates the **Level-Band Principle**: a K-line reinstating a problem-solving disposition $P_K$ must enforce a *Lower Band-Limit* (never overriding low-level perceptual agents, which would conceal present input details) and an *Upper Band-Limit* (never clamping top-level terminal actuators, which would hallucinate memorized surface outputs), while leaving band fringes softly weighted (Note 9, p. 20) and superposing dispositions linearly via Mooers Zatocoding / Willshaw M-lines (Note 10, p. 21). In *The Society of Mind* (Ch. 6 *B-Brains* and Ch. 27 *Censors and Suppressors*; AIM-306 §3.2 *Complaints*, p. 45), Minsky further distinguishes reactive **Suppressors** (which abort an action only after wasted execution) from pre-emptive **Censors** (which recognize precursor states and deflect routing before failure repeats).

*(Provenance note, `classics_minsky_feynman_math.md` §0.1: the local disk PDF `minsky_1977_society_of_mind_plain_talk_IJCAI77_AIM430.pdf` contains the adjacent IJCAI-77 Speech Panel pp. 970–974; all citations here trace to verified AIM-516 pages and canonical 1986 SoM chapters.)*

Because Gemma-4 26B-A4B routes each token across $E = 128 = 2^7$ experts per layer (`L = 30`, top-8 softmax via `g4_router_topk8_bias_w32` in `llb_gemma4.cuh:3819`), `G4AgencyBank` (`793ba6ce:host/llb_gemma4_suffix_batch.h:81-285`, `61,440 B` device BF16 for 8 policies × `7,680 B/lane`) maps AIM-516 directly onto silicon with zero extra weight reads:

1. **Level-Banded Sylvester-Hadamard K-Lines:** Excluding the constant row $H_0$, rows $i \in \{1, \dots, 7\}$ of the $128 \times 128$ Walsh-Hadamard matrix $H_{128} \in \{\pm 1\}^{128 \times 128}$ satisfy exact zero mean ($\sum_{e=0}^{127} H_{i,e} = 0$) and pairwise orthogonality ($\langle H_i, H_j \rangle = 0$ for $i \neq j$). Modulated by `g4_agency_band_weight(layer, 6, 24, 15.0f, 4.0f)`:

$$\tilde{b}_i(\ell, e) = \alpha \cdot \exp\!\left(-\frac{(\ell - 15)^2}{2 \cdot 4^2}\right)\mathbf{1}_{\ell \in [6, 24]} \cdot H_{i, \pi_\ell(e)}, \qquad m_{\text{route}}(\ell, t) = r_{\ell,t}^{(8)} - r_{\ell,t}^{(9)}$$

At the soft fringes ($\ell \in \{6, 7, 23, 24\}$, $w(\ell) \approx 0.080\text{–}0.135$), any bottom-up expert decision whose top-8/9 router gap exceeds $2|\tilde{b}_i(\ell, e)|$ remains strictly invariant, realizing AIM-516 Note 9's loosely bound default assignment.
2. **B-Brain Telemetry (`LlbMonitor`, `72 B`):** `llb_gemma4_suffix_batch.h:38-52` tracks `entropy_ema`, `margin_ema`, `router_gap_ema`, `hidden_change_ema`, `recent_hash[4]`, and `LLB_MON_FLAG_{LOW_MARGIN, LOW_ROUTE_GAP, REPEATED_SPAN}` directly from in-flight activations.
3. **Shewchuk-Exact BF16 Repulsive Censor Projection:** When steered lane $j$ fails verification while unbiased lane $0$ remains active at capture step $t_{\text{cap}} = 4$, `g4_agency_project_repulsive_layer_bf16_cpu()` compiles AIM-516 Note 11's prevention pointer from captured pre-softmax router logits:

$$\mathbf{v}_\ell = -\eta \cdot w(\ell)\big(\mathbf{r}_\ell^{(j)} - \mathbf{r}_\ell^{(0)} - \lambda^*\mathbf{1}\big), \qquad \left|\operatorname{bf16}(v_{\ell,e})\right| \le \operatorname{bf16}(B_{\max}), \qquad \sum_{e=0}^{127} \operatorname{bf16}(v_{\ell,e}) = 0$$

using 60-iteration FP64 bisection for $\lambda^*$ followed by discrete BF16 ULP balancing verified via Shewchuk's exact floating-point expansion `g4_suffix_exact_bf16_sum()` (`0/12,291` non-zero exact sums across `12,288` random vectors and `3` symmetric ties at $2^{-133}$ precision).
4. **$P = 2$ Tag-System Universality on Bounded SWA Streams (Cocke & Minsky 1963, MIT AI Memo 52):** Alone, a sliding-window attention cache (`W = 1,024`) deletes tokens at the front ($t - W$) and appends at the tail ($t$), collapsing to a finite-horizon Markov transducer once early context evicts. By Cocke and Minsky's monogenic $P = 2$ tag-system construction $(Q_i, M, N) \mapsto (Q_j, 2M + s_i, \lfloor N/2 \rfloor)$, pairing a front-deleting, back-appending queue with exact finite integer registers (`LlbMinskyVM::R[0..31]` in `llb_minsky_reg.h`) and tail-appended `RET` capsules restores full Turing universality in $O(W)$ constant GPU memory.

## Empirical Measurements & Receipts

Live RTX 3090 experiments on `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` (`w1_suffix_batch_receipt.json` and `unit2c_smoke_batch_rtx3090_receipt.json`) measure both K-line trajectory decorrelation and repulsive censor deflection:

| Experiment / Control (`RTX 3090`, `ctx = 4,096`, `B = 8`) | Configuration | Measured Routing & Token Outcome | Throughput / Overhead |
|---|---|---|---|
| Unsteered greedy batch (`treat_d_agency_a000`) | $\alpha = 0.00$, $T = 0$ | `1/8` unique trajectories (`div_step64 = 0.0000`), `u(8) = 8.00` experts | `539.104 tok/s` (`3.893×`) |
| Optimal AIM-516 band (`treat_d_agency_a035`) | $\alpha = 0.35$, $\ell \in [6,24]$ | `8/8` unique trajectories (`div_step64 = 0.7651`), `u(8) = 27.56` experts | `491.237 tok/s` (`3.540×`, monitor `0.259 ms/step`) |
| Over-steered saturation (`treat_d_agency_a070`) | $\alpha = 0.70$, $\ell \in [6,24]$ | Collapses to `4/8` unique trajectories (`div_step64 = 0.5971`), `u(8) = 22.91` | `503.996 tok/s` (`3.630×`) |
| Repulsive censor deflection (`D = 32` greedy) | Strong vs tiny $\eta$ | `18/32` token flips (`2.140024` step-0 logit shift, `u_b = 9.533`) vs `0/32` stable; `0` graph resets | In-place `61,440 B` HtoD upload |
| Handler-routed transactional smoke (`unit2c`) | Ring wrap `pos = 2,047` | `5/5` repulsive binding guards, `8/8` nested & tx rejects, `0.0` abort logit diff, `7` promoted (`28/28` cont) | `0 B` added KV (`1,075,200 B` 5-row copy) |

## Failure Boundaries & Scope Limits

1. **Operator mechanics vs task-level problem solving:** Demonstrating `8/8` trajectory divergence at $T = 0$ and `18/32` repulsive token flips proves that `G4AgencyBank` controllably perturbs MoE routing without weight reloads or CUDA graph resets. It does *not* by itself prove higher accuracy on downstream reasoning benchmarks.
2. **Non-periodic Unit 2C lane-promotion boundary:** In the live RTX 3090 non-periodic ring-wrap smoke receipt (`unit2c_smoke_batch_rtx3090_receipt.json`, `pos = 2,047 -> 2,048`), lanes `0..6` (`7/8`) promoted cleanly with `28/28` exact 4-step serial continuation matches (`1,075,200 B` 5-row KV copy, `0.0` abort logit diff), while lane `7` diverged by one adjacent token ID (`135208` vs `135209`) at stochastic step 4 between fast batched BF16 and serial `M = 1` CDF rounding (`ok: false` on the strict 8-lane bit-identity assertion; natural-corpus `W1-A` `v2core` quality independently passed `2,304/2,304` top-1 native-vs-full parity, `kl_ratio = 1.0151`, `VERDICT: PASS` in `w1a_v2core_rtx3090_receipt.json`).
3. **Formal proof gap:** `Hadamard.lean` proves exact Sylvester orthogonality (`hadamard_sq`), whereas `llb_gemma4_suffix_batch.h` has `PARTIAL` Lean 4 coverage with zero formal theorems over `G4AgencyBank` level-band modulation or BF16 discrete sum balancing (`lean_coverage_review.md` §4).

## Primary Sources & Evidence

- Minsky AIM-52 (1963), AIM-306 (1974), AIM-516 (1979), SoM (1986), and Hadamard/JL theory: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§0.1, §1.1–§1.4, §4.2)
- Live RTX 3090 `G4AgencyBank` & repulsive censor receipt: [`w1_suffix_batch_receipt.json`](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) (`793ba6ce:host/llb_gemma4_suffix_batch.h`)
- Live RTX 3090 Unit 2C session smoke & `W1-A` 2,304-position `v2core` quality receipts: [`unit2c_smoke_batch_rtx3090_receipt.json`](../../receipts/c6-silicon/unit2c-smoke/unit2c_smoke_batch_rtx3090_receipt.json) and [`w1a_v2core_rtx3090_receipt.json`](../../receipts/c6-silicon/w1a-v2core/w1a_v2core_rtx3090_receipt.json)
- Round 2D Shewchuk BF16 exact-sum verification: [`c6_round2d_final_pregpu_stamp.md`](../../astra_reviews/c6_round2d_final_pregpu_stamp.md) (§3 Unit 2C)

## Zoom in

- [[Falsification — Tool-Free Rewind on AIME and TB20]]

> **Up** · [[Dual-Budget Metering and Knuth 0-1 Arena]]
> **Prerequisites** · [[Dual-Budget Metering and Knuth 0-1 Arena]]
> **Built From** · [[Orthogonal MoE Steering and Budgeted Search]]
> **Next** · [[Falsification — Tool-Free Rewind on AIME and TB20]]
