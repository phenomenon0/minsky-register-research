---
zoom_level: 2
parent: "[[Shared-Prefix Batched MoE Decoding]]"
prerequisites:
  - "[[Zero-VRAM SWA Ring-Buffer Packing]]"
children: []
sources:
  - tree
takeaway: "Read-only DualGate two-token probing verifies 30-layer target state immutability across 28 distinct suffix pairs (128/128 exact continuations in 4.41-4.81 ms), while cost-aware Kraft-Bayes ReTree routing avoids the -6% to -13.5% throughput penalty of fixed M = 8 trees (240.89 vs 239.30 tok/s linear K = 4)."
epistemic_tier: "LIVE RTX 3090"
---

# Read-Only DualGate Probing and Adaptive ReTree

Pairing a `15.92 GiB` MoE target (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`) with an `800.5 MiB` 4-layer KV-borrowing MTP assistant (`/var/tmp/gemma4-assistant/model.safetensors`, `425.3 MiB` in `q8_all`) introduces two speculative hazards. First, verifying an $M = 8$ token tree (`Medusa` / `EAGLE-3` / `DFlash`) widens active MoE expert unions and raises RTX 3090 verification latency from `12.68 ms` (`K = 4` chain, 5 positions) to `15.88-16.03 ms` plus `175-209 us` of KV compaction, causing fixed $M = 8$ trees to lose throughput (`206.94-224.89` vs `239.30 tok/s`). Second, read-only `DualGate` lookahead must guarantee zero target KV side effects and distinct BPE branch suffixes.

![[Read-Only DualGate Probing and Adaptive ReTree.svg]]

*Read-only `DualGate` probing validates 28 pairwise-distinct two-token suffixes with 0 B target KV writes and 30-layer state-hash preservation, while the Kraft-Bayes selector escapes to `LIN4` unless marginal tree acceptance exceeds `rho * dT`.*

## Mechanism & Formal Model

`host/llb_gemma4_retree.h` combines bitmask-packed tree verification, cost-aware topology selection, and state-hashed read-only probing:

### 1. Bitmask Causal Tree Verification & Kraft-Bayes Cost Selector

`G4ReTreeDesc` (`llb_gemma4_retree.h:40-50`) parameterizes five candidate topologies (`LIN4`, `LIN6`, `TREE4_2_1`, `TREE5_2`, `TREE6_1`, $1 \le M \le 8$) via `uint8_t parent[8]`, RoPE depth offsets `uint8_t depth[8]` (`packed_depths`), and an 8-bit intra-frontier ancestor mask `uint8_t anc_mask[8]` (`packed_anc`, where bit $r$ of `anc_mask[m]` is `1` iff node $r$ is an ancestor-or-self of node $m$). Target verification evaluates all $M$ tree nodes in one causal frontier pass (`minsky_depth == 0`, `paged_enabled == 0` enforced by `g4_retree_check_admission_info`). Under greedy target verification, `G4ReTreeAcceptResult` traces `accepted_path[0..L_acc]` from root `0`; whenever a non-primary child matches target argmax (`salvaged_sibling = 1`, `needs_compaction = 1`), the runtime compacts the winning ancestor chain into contiguous canonical KV slots before advancing `d_anchor`.

To prevent fixed-tree slowdown, `G4ReTreePolicy` (`llb_gemma4_retree.h:68-78`, `cost_aware = 1`) models step-0 top-1 logit margin $m_0 = z_{(1)} - z_{(2)}$ and conditional continuation prior $q \in (0, 1)$ against reference linear throughput $\rho$ (`tok/ms`, calibrated at `0.254305 tok/ms`) and per-topology round latency $T_j$:

$$\pi^*(x) = \arg\max_{j \in \{\text{LIN4},\,\text{LIN6},\,\text{TREE4\_2\_1},\,\text{TREE5\_2},\,\text{TREE6\_1}\}} \Big[\,\widehat{E}_j(m_0, q, \varepsilon_{\text{rej}0}) - \rho \, T_j\,\Big]$$

An $M = 8$ branched topology is dispatched only when its salvaged-branch emission gain $\Delta \widehat{E} = \widehat{E}_{\text{tree}} - \widehat{E}_{\text{LIN4}}$ strictly pays for its extra draft, verify, and compaction latency $\rho(T_{\text{tree}} - T_{\text{LIN4}})$.

### 2. Keyed Read-Only `DualGate` Probe & Two-Token BPE Repair

`G4DualGateState` (`llb_gemma4_retree.h:81-107`) gates convergence strictly on `(continuation_id, cue_hash, lane_id, last_probe_pos)` with `min_pos_separation >= 1` so stale probes across rollbacks or sibling lanes never false-trigger, while `G4DualGateProbeResult` enforces read-only borrowing over the target's 30-layer KV cache. During Ceiling 5.0 review (`round4_final_signoff.md` L60), Astra caught a BPE truncation flaw at `8cc5f3bc:tests/gemma4_retree_bench.c:1397`: encoding `{" 1".." 8"}` with `max_tokens = 1` emitted only the shared space token `236743` across all 8 lanes (`0/28` distinct pairs). The repaired `dg_inputs()` (`793ba6ce:tests/gemma4_retree_bench.c:1048-1091`) runs a pre-CUDA `g4_model_open()` check enforcing exact 2-token encodings `[(236743, 236770), (236743, 236778), (236743, 236800), (236743, 236812), (236743, 236810), (236743, 236825), (236743, 236832), (236743, 236828)]` and `28/28` pairwise token-array inequalities before `g4_rt_init_ex()`.

## Empirical Measurements & Receipts

Across `w2_retree_cpu_receipt.json` (`83/83` CPU oracle checks) and the live RTX 3090 receipts `w2_3_retree_exact_rtx3090_receipt.json` and `w2_3_retree_bench_rtx3090_receipt.json` (`793ba6ce`, `compute-sanitizer --tool memcheck` = `0 errors`, `0 B` extra KV allocation):

1. **10-Point `DualGate` Non-Interference Proof (`dualgate_10point_pass = true`):** Verified `8/8` two-token suffixes, `28/28` pairwise token and initial-state hash (`H0`) inequalities, `8/8` control-vs-treatment `H0` and post-probe `H0` equality across all 30 target layers (`observed_30layer_state_preserved = true`, `reported_probe_kv_bytes_written = 0`), **`128/128`** (`8` lanes x `16` tokens) exact post-probe target continuation IDs, `8/8` terminal `H16` hash matches, `0.0` sibling corruption diff, injected hash corruption fail-closed rejection, and **`512/512`** exact greedy token parity across code, math, JSON, and prose (`4.4100 ms` exact probe median; `4.8117 ms` bench probe median).
2. **Live RTX 3090 Speculative Throughput (`3,556` useful tokens across 4 domains):**

| Mode | Median Useful `tok/s` | Emit / Round | Draft `ms` | Verify `ms` | Compact `us` | Sibling Salvages |
|---|---:|---:|---:|---:|---:|---:|
| `plain_b1` | 133.362 | 1.0000 | 0.000 | 0.000 | 0.0 | 0 |
| `linear_k4` | 239.304 | 3.8195 | 2.993 | 12.677 | 0.0 | 0 |
| `linear_k6` | 230.456 | 4.5766 | 4.333 | 15.401 | 0.0 | 0 |
| `retree_tree4_2_1` | 206.937 | 4.0000 | 3.300 | 16.026 | 209.4 | 91 |
| `retree_tree5_2` | 222.464 | 4.4956 | 4.112 | 15.877 | 197.1 | 56 |
| `retree_tree6_1` | 224.892 | 4.7037 | 4.773 | 15.924 | 175.1 | 49 |
| `retree_adaptive` | 240.889 | 3.8195 | 2.977 | 12.622 | 68.3 | 0 |

## Failure Boundaries & Scope Limits

1. **Near-Tie Against `linear_k4` (`1.0015x`):** Under Verdict Gates v2, `retree_adaptive` (`240.889 tok/s`, peaking at `298.686` JSON and `282.830` Math) avoids the `-6.0%` to `-13.5%` slowdown of fixed `M = 8` trees by routing confident steps to `LIN4`, but its ratio over `linear_k4` (`1.0015x`, CI90 `[0.9965, 1.0068]`, `0` tree salvages on 4 greedy prompts) is an `EQUIV` tie rather than a net speedup over `K = 4` MTP.
2. **Provenance Qualifications:** `reported_probe_kv_bytes_written` is a static zero invariant (`llb_gemma4_retree.h:2039`) backed by `observed_30layer_state_preserved` and `128/128` continuation matches; the ReTree JSON payload omits internal `commit_sha` and GPU strings (bound via Burst C6-1's `793ba6ce` binary digest `130bbed1...`).

## Primary Sources & Evidence

- ReTree topology bitmasks, Kraft-Bayes selector, and `DualGate` structs: `793ba6ce:host/llb_gemma4_retree.h` (lines 40-155, 2020-2053) and `tests/gemma4_retree_bench.c` (lines 1048-1091, 1499-1758)
- CPU oracle and live RTX 3090 exact/bench receipts: [`w2_retree_cpu_receipt.json`](../../receipts/w2-retree-dualgate/w2_retree_cpu_receipt.json), [`w2_3_retree_exact_rtx3090_receipt.json`](../../receipts/c6-silicon/w2-3-retree/w2_3_retree_exact_rtx3090_receipt.json), [`w2_3_retree_bench_rtx3090_receipt.json`](../../receipts/c6-silicon/w2-3-retree/w2_3_retree_bench_rtx3090_receipt.json)
- Suffix-truncation catch and Round 2B pre-GPU certification: [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md) (line 60), [`c6_round2b_pregpu_signoff.md`](../../astra_reviews/c6_round2b_pregpu_signoff.md) (Section 3.1)

> **Up** · [[Shared-Prefix Batched MoE Decoding]]
> **Prerequisites** · [[Zero-VRAM SWA Ring-Buffer Packing]]
> **Built From** · [[Zero-VRAM SWA Ring-Buffer Packing]]
> **Next** · [[Two-Tier Hybrid KV Quantization]]
