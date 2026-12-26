---
zoom_level: 2
parent: "[[Shared-Prefix Batched MoE Decoding]]"
prerequisites:
  - "[[Shared-Prefix Batched MoE Decoding]]"
children: []
sources:
  - batch
  - smoke
takeaway: "Power-of-two SWA circular ring slack (C - W = 1,024 already-allocated physical slots) packs B = 8 concurrent D = 128 speculative suffix lanes with 0 B of added KV VRAM and prefix-safe winner promotion."
epistemic_tier: "LIVE RTX 3090"
---

# Zero-VRAM SWA Ring-Buffer Packing

Branching a shared prompt of length $p$ into $B = 8$ concurrent decode trajectories on `Gemma-4 26B-A4B` (`25` SWA layers: $W = 1{,}024$, $C = 2{,}048$, $n_{\text{kv}} = 8$, $d_h = 256$; `5` folded global $K = V$ layers: $n_{\text{kv}} = 2$, $d_h = 512$, `ctx_cap = 12,288`) normally forces a memory-vs-indirection trade-off. Cloning the `545,259,520 B` (`520.0 MiB`) flat KV cache across eight workers costs $7 \times 520.0\text{ MiB} = 3.555\text{ GiB}$ of extra VRAM (consuming 76% of the $4.685\text{ GiB}$ free headroom on a $24\text{ GiB}$ RTX 3090 alongside $15.92\text{ GiB}$ `Q4_K_XL` weights), whereas PagedAttention block tables inject pointer indirection into every inner `sm_86` FlashDecode warp loop.

![[Zero-VRAM SWA Ring-Buffer Packing.svg]]

*Modulo-2048 circular ring addressing maps eight concurrent branch suffixes into the 1,024 unreachable slack slots outside the active 1,024-token sliding window while `g4_suffix_promote_prefix` copies strictly the accepted prefix rows back to canonical lane 0.*

## Mechanism & Formal Model

In flat ring-buffered sliding-window attention (`host/llb_gemma4_suffix_batch.h`), bitmask wraparound (`slot = pos & 2047`) requires allocating a power-of-two capacity $C = 2{,}048$ even though causal SWA masking at frontier position $p + t$ only reads the $W = 1{,}024$ most recent keys $[p + t - W + 1, p + t]$. Consequently, at branch fork point $p$, the complementary physical semicircle $[p, p + C - W) \pmod{2048}$ holds $C - W = 1{,}024$ allocated, quiescent KV rows that no active token in $[p - W + t, p)$ aliases provided total speculative excursion satisfies two admission inequalities (`llb_gemma4_suffix_batch.h:525-550`):

$$B \cdot D \le C - W = 1{,}024, \qquad p + B \cdot D \le \text{ctx\_cap} = 12{,}288$$

Under these bounds, `G4SuffixBatch` maps lane $m \in \{0, \dots, B - 1\}$ at local suffix offset $u = j - p \in \{0, \dots, D - 1\}$ without dynamic allocation or block tables:

$$\operatorname{slot}_{\text{SWA}}(m, j) = \begin{cases} j \ \& \ 2047, & p - W + t < j < p \\ (p + m D + u) \ \& \ 2047, & p \le j \le p + t \end{cases}, \qquad \operatorname{slot}_{\text{glob}}(m, j) = \begin{cases} j, & 0 \le j < p \\ p + m D + u, & p \le j \le p + t \end{cases}$$

Across all 30 layers, one physical token row spans $25 \times 2 \times 8 \times 256 \times 2\text{ B} = 204{,}800\text{ B}$ (`200.0 KiB`) of FP16 SWA KV plus $5 \times 1 \times 2 \times 512 \times 2\text{ B} = 10{,}240\text{ B}$ (`10.0 KiB`) of folded global FP16 $K = V$, totaling $215{,}040\text{ B/row}$ (`210.0 KiB/row`). Notice that lane $m = 0$ writes directly into canonical positions $[p, p + D)$, requiring zero KV movement when lane 0 wins.

When a winning lane stops early at token $r < D$ (emitting `\nEND` at step $r = 5$ while peers run to step $8$), promoting all $D$ steps would append $D - r$ padding rows (`c6_round1_socratic_architecture.md` Section 11.6). `G4LaneTerminal` (`llb_gemma4_suffix_batch.h:63-70`) therefore saves `(batch_gen, rng_state, lane, accepted, next_token, hidden_dim, monitor)` plus pre/post-RMSNorm hidden vectors `h_x` and `h_x_norm` ($2 \times 2{,}816 \times 4\text{ B} = 22{,}528\text{ B}$/lane; $180{,}224\text{ B}$ across 8 lanes plus $22{,}528\text{ B}$ parent anchor = $202{,}752\text{ B}$ host scratch). On commit, `g4_suffix_promote_prefix` (`:1311-1369`) copies strictly $r \times 215{,}040\text{ B}$ of KV rows for $m > 0$ (`0 B` for $m = 0$), restores `h_x` and `h_x_norm`, and sets `rt->pos = p + r`.

## Empirical Measurements & Receipts

Live RTX 3090 verification in `w1_suffix_batch_receipt.json` (`2607ad63:tests/gemma4_suffix_batch.c`, `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, `ctx_cap = 12,288`) confirmed `added_kv_bytes = 0` above the `545,259,520 B` flat KV pool and `8,582,488 B` (`8.185 MiB`) of device scratch (`61,440 B` `G4AgencyBank`, `32 B` policy indices, and split-K/LM accumulators). All `12/12` exact differentials (`420` steps) matched serial decoding (`0` greedy mismatches, `0.000e+00` max abs logit drift). Lane-permutation, sibling-token-poisoning, and sibling-`NaN`-poisoning probes recorded `0.000e+00` cross-lane leakage. Parent abort restored `16/16` continuation tokens with `0 B` KV copied (`18.836 us` at $D = 64$), and all `3/3` (`48/48` steps) wraparound promotions across `2,047 -> 2,048` matched serial state (`57.529 us` lane-7 promote, `18.706 us` zero-copy lane-0 promote), sustaining `490.223 tok/s` (`3.539x` over `138.501 tok/s` serial at `4,096` context).

In the handler-routed transactional session test (`unit2c_smoke_batch_rtx3090_receipt.json`, `793ba6ce` / `ea57aeb3`) at `ring_wrap_pos = 2,047` with staggered prefix $r = 5 < 8$, the RTX 3090 verified `added_kv_bytes = 0`, `host_anchor_bytes = 202,752`, `expected_5row_kv_copy_bytes = 1,075,200`, `8/8` nested-command rejections, `5/5` repulsive guards, `8/8` `OMCM0002` negative commit rejections, `abort_logit_diff = 0.0`, and `28/28` post-promotion continuation matches across `7` promoted lanes. In the frozen 288-block (`2,304`-position) Verdict Gates v2 quality battery (`w1a_v2core_rtx3090_receipt.json`, `tapes.bin` `34078f5c...`), fast `B = 8` `G4SuffixBatch` achieved `VERDICT: PASS` across all four gates (`2,304/2,304` native-vs-full top-1 matches, `repeat_mean_kl = 0.0`, `agree_C = 87.847%` vs `agree_F = 88.021%`, `kl_ratio = 1.0151` CI90 `[0.9445, 1.0965]`, `nll_excess = -0.01638` nat, McNemar `p = 0.1055`, `calibration_gate_pass = true`).

## Failure Boundaries & Scope Limits

1. **Fixed Slack Product (`B * D <= 1,024`):** At default $C = 2{,}048$, $B = 8$ cannot exceed $D = 128$ steps per burst ($B = 4$ caps at $D = 256$) without reallocating `--swa-cap 4096` (`+400 MiB` VRAM), and linear global addressing restricts fork position $p \le 12{,}288 - B D$ (`11,264` at $B D = 1{,}024$).
2. **Mutual Exclusion With Stack & Paged Modes:** `G4SuffixBatch` requires flat contiguous ring storage (`paged_enabled == 0`) and `minsky_depth == 0`, rejecting nested `DECJZ` stack frames while `OPEN_BATCH` is active.
3. **Stochastic CDF Boundary Flip in Session Smoke (`7/8` Lanes):** `unit2c_smoke_batch_rtx3090_receipt.json` records `ok: false` (`promoted_lanes_ok: 7`, `28/28` continuations on lanes `0..6`) because at stochastic `T = 0.7` step 4, lane 7 flipped one adjacent CDF boundary token (`135208` vs `135209`) between fast `M = 8` BF16 batch GEMM and serial `M = 1` reference rounding (a shipped-fast tolerance class rather than bit-exact `--exact` parity, while `judge_quality.py:387` returned CLI `rc = 1` on `PASS` vs `PASS-EQUIV`).

## Primary Sources & Evidence

- Suffix-batch ring geometry and `G4LaneTerminal` prefix promotion: `793ba6ce:host/llb_gemma4_suffix_batch.h` (lines 55-70, 525-565, 1311-1369)
- Live RTX 3090 throughput, `2,304`-position `v2core`, and wraparound receipts: [`w1_suffix_batch_receipt.json`](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) (`2607ad63`), [`w1a_v2core_rtx3090_receipt.json`](../../receipts/c6-silicon/w1a-v2core/w1a_v2core_rtx3090_receipt.json), [`unit2c_smoke_batch_rtx3090_receipt.json`](../../receipts/c6-silicon/unit2c-smoke/unit2c_smoke_batch_rtx3090_receipt.json)
- Architectural audit of early-stop prefix promotion: [`c6_round1_socratic_architecture.md`](../../astra_reviews/c6_round1_socratic_architecture.md) (Section 11.6), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md)

> **Up** · [[Shared-Prefix Batched MoE Decoding]]
> **Prerequisites** · [[Shared-Prefix Batched MoE Decoding]]
> **Built From** · [[Shared-Prefix Batched MoE Decoding]]
> **Next** · [[Inverse-Query RoPE Rotation]]
