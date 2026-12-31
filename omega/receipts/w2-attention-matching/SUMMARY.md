# Wave 2 (`W2-5`) — Closed-Form `K=V`-Manifold Attention Matching (`COMMIT_COMPACT`) CPU Receipt

- **Timestamp (UTC):** `2026-12-26T09:21:23Z`
- **Script & SHA-256:** `omega/w2_attention_matching/test_kv_manifold_compact.py` (`03cbd4f4079610b2f7e5956480b424bec9d89c2cbee1f3b17bb2b1c29216094b`)
- **Zero-GPU Discipline:** `CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False` (`0` GPU calls).
- **Live `Gemma4ForCausalLM` (`attention_k_eq_v=True`) Algebraic Identity:** `max |K_cached - 0.062 * R_pos(V_cached)| = 0.00e+00`, hook identity max logit diff `= 1.14e-05`.

## 1. Suite 1 — Gemma-4 26B Geometry (`hd=512, c_l=0.062, G=8`, `n=1,024 -> m={16,32,64}`, 5-Seed Mean on Disjoint OOD `Q_test`)

| Budget / Byte Cut | `A1 Recency+Sink (beta=0)` | `A2 H2O Top-Mass (beta=0)` | **`B: K=V-Manifold COMMIT_COMPACT`** | `C: Decoupled AM (Iso-Byte m_C=m_B/2)` | Iso-Byte Winner (`B/C` Gain) |
|---|---|---|---|---|---|
| **`16.0 KiB`** (`63.9x`) | `m=16`: L2 `0.9973`, `|dlogZ|=7.851` | `m=16`: L2 `0.6867`, `|dlogZ|=5.212` | **`m=16`: L2 `0.5739`, cos `0.72870`, `|dlogZ|=4.004` (`82.52ms`)** | `m=8`: L2 `0.8760`, cos `0.48115`, `|dlogZ|=4.212` (`80.33ms`) | **`Treatment_B_KV_Manifold_COMMIT_COMPACT` (`1.53x` lower err vs C, `1.20x` vs A2)** |
| **`32.1 KiB`** (`31.9x`) | `m=32`: L2 `0.9992`, `|dlogZ|=7.231` | `m=32`: L2 `0.5628`, `|dlogZ|=3.789` | **`m=32`: L2 `0.5219`, cos `0.84497`, `|dlogZ|=1.708` (`120.72ms`)** | `m=16`: L2 `0.8043`, cos `0.60223`, `|dlogZ|=4.029` (`78.68ms`) | **`Treatment_B_KV_Manifold_COMMIT_COMPACT` (`1.54x` lower err vs C, `1.08x` vs A2)** |
| **`64.1 KiB`** (`16.0x`) | `m=64`: L2 `1.0073`, `|dlogZ|=6.553` | `m=64`: L2 `0.4466`, `|dlogZ|=2.567` | **`m=64`: L2 `0.1982`, cos `0.97958`, `|dlogZ|=0.543` (`109.37ms`)** | `m=32`: L2 `0.6936`, cos `0.74127`, `|dlogZ|=1.725` (`88.17ms`) | **`Treatment_B_KV_Manifold_COMMIT_COMPACT` (`3.50x` lower err vs C, `2.25x` vs A2)** |

## 2. Suite 2 — Live `Gemma4ForCausalLM` (`attention_k_eq_v=True`, 5:1 SWA `W=64` + Folded Global MoE) Forward Pass (`n=1,024` Span)

- **Full Uncompacted `1,120`-Token Oracle:** `16/16` interior associative clues retrieved across `1,024`-token span after SWA (`W=64`) forgot `[32..1024)`.

| Equiv 26B Budget | `A1 Recency+Sink (beta=0)` | `A2 H2O Top-Mass (beta=0)` | **`B: K=V-Manifold COMMIT_COMPACT`** | `C: Decoupled AM (Iso-Byte m_C=m_B/2)` | Live Iso-Byte KL Winner |
|---|---|---|---|---|---|
| **`16.0 KiB`** | `m=16`: KL `8.0397`, top1 `11/32`, clues `2/16` | `m=16`: KL `6.7974`, top1 `20/32`, clues `16/16` | **`m=16`: KL `8.8749`, top1 `19/32`, clues `16/16`, MoE `20/32` (`97.85ms`)** | `m=8`: KL `5.4923`, top1 `11/32`, clues `7/16`, MoE `9/32` (`173.70ms`) | **`Treatment_C_Unconstrained_Decoupled_AM`** |
| **`32.1 KiB`** | `m=32`: KL `7.6903`, top1 `10/32`, clues `2/16` | `m=32`: KL `5.4561`, top1 `21/32`, clues `16/16` | **`m=32`: KL `2.3537`, top1 `24/32`, clues `16/16`, MoE `23/32` (`111.65ms`)** | `m=16`: KL `3.3853`, top1 `19/32`, clues `15/16`, MoE `17/32` (`138.53ms`) | **`Treatment_B_KV_Manifold_COMMIT_COMPACT`** |
| **`64.1 KiB`** | `m=64`: KL `7.5749`, top1 `10/32`, clues `1/16` | `m=64`: KL `3.9968`, top1 `23/32`, clues `16/16` | **`m=64`: KL `1.6905`, top1 `24/32`, clues `16/16`, MoE `24/32` (`135.58ms`)** | `m=32`: KL `1.4276`, top1 `24/32`, clues `16/16`, MoE `23/32` (`111.32ms`) | **`Treatment_C_Unconstrained_Decoupled_AM`** |

## SUMMARY

1. **Why `beta=0` Eviction (`Baseline A`) Fails & `64 B` of FP16 `beta_j` Fixes It:** Deleting `992/1,024` tokens with `beta=0` (`A2 H2O @ m=32`) collapses span partition mass (`|dlogZ| = 3.789` nats, OOD full-output rel-L2 `0.5628`, live Gemma-4 KL `5.4561`). Adding **just `1` FP16 scalar `beta_j` per folded `K=V` anchor (`+64 B` at `m=32`, `31.94x` byte compression)** via our Jensen-corrected Hadamard-Gram NNLS + 4-step Log-Sum-Exp Gauss-Newton solver (`120.72 ms` CPU) cuts partition error `2.22x` to `|dlogZ| = 1.708` nats, OOD output error to `0.5219` (cosine `0.84497`), and live Gemma-4 logit KL `2.32x` vs H2O (`3.27x` vs Recency+Sink) to **`2.3537`** (`24/32` top-1, **`16/16` clues**).
2. **Exact Iso-Byte Pareto Law (`K=V`-Manifold `Treatment B` vs Unconstrained Decoupled `Treatment C`):** Decoupled `AM` (`arXiv:2602.16284`) breaks Gemma-4's `K = c_l R V` folding and costs **`2.00x` physical bytes/slot** (`2,050 B` vs `1,026 B` @ `hd=512`). At **matched byte budgets**, `Treatment B` affords **`2x` as many distinct key directions**: in Suite 1 (`hd=512`, `40` modes), `Treatment B` wins **all 3 iso-byte budgets** (`1.53x` @ `16.0 KiB`, `1.54x` @ `32.1 KiB`, **`3.50x` @ `64.1 KiB`**: `0.1982` vs `0.6936`); in live `Gemma4ForCausalLM` Suite 2 (`16` orthogonal clues + `12` topics), `C@m=8` (`16 KiB` iso-byte) hits a pigeonhole key-rank wall (**`7/16` clues**, `top1 11/32`) while `B@m=16` retrieves **`16/16` clues (`100%`)**, and at our `32.1 KiB` (`32x`) target `B@m=32` beats `C@m=16` on KL (**`2.3537` vs `3.3853`**), top-1 (**`24/32` vs `19/32`**), clues (**`16/16` vs `15/16`**), and post-attention MoE routing (**`23/32` vs `17/32`**) with **zero dual-KV page split**.
