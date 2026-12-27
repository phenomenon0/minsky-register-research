# Minsky-Omega Engine V2.1 Specification: Unbounded-Horizon O(B * W) Per-Lane Circular SWA Rings

## Decision & Architecture Summary

Minsky-Omega Engine V2.1 adds an optional constant-VRAM sliding-window suffix mode (`--unbounded-swa B_max`, with `B_max` in `1..8`) that decouples sliding-window attention (SWA) memory from speculative horizon depth `D`. At `HEAD` (`2256efff0a9d604fbae48f684cfc3a2a95d0c924` on `feat/minsky-omega-v2-unified`), flat SWA ring-slack packing requires `B * D <= C - W` (`host/llb_gemma4_suffix_batch.h:736`), forcing power-of-two ring capacity `C >= next_pow2(W + B * D)`. On Gemma-4 26B-A4B (`25` SWA layers, `W = 1,024`, `204,800 B` per SWA token slot), `B = 4, D = 1,792` needs `C = 8,192` (`1,600.000 MiB` = `1.5625 GiB`). Raising horizon depth to `B = 4, D = 4,096` forces `C = 32,768` (`6,400.000 MiB` = `6.2500 GiB`), which OOMs a 24 GiB RTX 3090 holding `15.91 GiB` of `Q4_K_XL` weights.

Because Gemma-4 SWA layers attend strictly over the latest `W = 1,024` logical positions `[max(0, qpos - W + 1), qpos]` (`host/llb_gemma4.cuh:1079`, `host/llb_gemma4_mtp.cuh:1994`), retaining more than `W` speculative SWA rows per lane stores evicted tokens that no future query or Minsky frame snapshot can ever read. This specification incorporates both the systems design and the Socratic adversarial audit (verified against source bundle SHA-256 `ff81038ef68fe8f5099798a27ae6621960d4fe41769fac503f156995a9b68d4b` and `3,932,160` modeled split-K partitions). V2.1 ships with **four mandatory P0 correctness closures**:

1. **Canonical SWA Immutability & Promotion Failure Atomicity:** Canonical SWA rings `L->kv_k` and `L->kv_v` remain at `C = 2,048` (`400.000 MiB` total). Conflicting `--swa-cap != 2048` overrides are rejected in V2.1. Canonical SWA receives **zero writes** during speculative steps across all lanes `m in [0..B-1]`, **including Lane 0**, so `ABORT_BATCH` copies `0 B` (`0` KV-restore kernels) at arbitrary `D`. Because promoting `accepted > C - W = 1,024` overwrites canonical rows inside `[root_pos - W, root_pos)`, all host, terminal, and `LlbOmegaTx` checks must finish before the first promotion kernel launches. Any mid-promotion CUDA failure transitions the runtime to `ERROR_REQUIRES_RECOVERY` (requiring `RESET`) rather than permitting an unsound `ABORT_BATCH`.
2. **Contiguous `O(B_max * W)` Per-Lane Circular Slabs Indexed by `L->swa_idx`:** `G4SuffixRuntime` allocates two zero-initialized contiguous FP16 slabs (`d_unb_swa_k`, `d_unb_swa_v`) of shape `[25, B_max, 1024, 8, 256]`. Allocation cost is `B_max * 200.000 MiB` (`800.000 MiB` = `838,860,800 B` at `B_max = 4`; `1,600.000 MiB` = `1,677,721,600 B` at `B_max = 8`), constant for all `D`. Per-layer pointers resolve via compact SWA index `L->swa_idx` (`0..24` at `host/llb_gemma4.h:1170-1202`), never raw layer index `il` (`0..29`, where global layers occupy `{5, 11, 17, 23, 29}`).
3. **Device-Resident Lane Retirement (`META_ACTIVE`) with Cooperative FlashDecode Barriers:** Extending `d_step_meta` from `int32_t[4]` to `int32_t[5]` (`{root_pos, depth, step, lanes, live_mask}`) freezes KV writes on retired lanes (`((live_mask >> m) & 1u) == 0u`) across all 30 layers with zero CUDA Graph resets. Without freezing, the exact first destructive padding step is `s_bad = max(accepted, W)`; when `accepted >= W`, **a single trailing padding step (`s = accepted`)** overwrites `root_pos + accepted - W` and breaks post-promotion `Minsky PUSH`. Inside SWA FlashDecode (`le4` and `gt4`), retired warps participate in Phase A cooperative shared-memory loads and `__syncthreads()` barriers. Those retired warps skip private-ring reads and emit neutral partials (`part_o = 0.0f`, `part_mx = -3.4e38f`, `part_ls = 0.0f`), keeping `initcheck` and `synccheck` clean.
4. **Universal Winner SWA Promotion (`winner == 0` Included) & Layer-Class Separation:** `PROMOTE_LANE(winner, accepted)` requires `accepted == sb->written[winner]` and launches `g4s_promote_swa_kv_unb` for **every** `winner in [0..B-1]` (including `winner == 0`) whenever `accepted > 0`. It copies `n_copy = min(accepted, W) <= 1,024` tail rows (`<= 200.000 MiB`, `~0.40-0.52 ms`). Both folded (`use_fold == 1`) and unfolded (`L->is_swa == 0 && !use_fold`) global layers retain linear packing (`root_pos + B * D <= rt->ctx_cap`, copying `accepted` rows only when `winner > 0`). When `--unbounded-swa` is omitted, V2.0 flat ring-slack behavior (`0 B` added KV) remains unchanged.

---

## 1. Exact Hardware & Tensor Geometry (`Gemma-4 26B-A4B`)

All byte counts derive directly from `host/llb_gemma4.h:1123-1202` and `host/llb_gemma4_suffix_batch.h:505-568` on `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`:

- **SWA layers (`n_swa_layers = 25`):** `n_head = 16`, `n_kv = 8`, `head_dim = 256`, `sliding_window = W = 1,024` (`w_mask = 1,023`).
  - Per-layer K or V row: `rt->swa_row_bytes = 8 * 256 * 2 = 4,096 B` (`row_u4 = 256` `uint4` elements).
  - Per-slot SWA total across 25 layers (K + V): `S = 25 * 2 * 4,096 B = 204,800 B` (`200.000 KiB/slot`).
  - Canonical SWA ring (`C = 2,048`, `swa_kv_mask = 2,047`): `2,048 * 204,800 B = 419,430,400 B` (`400.000 MiB`).
  - Private `W = 1,024` per-lane SWA ring across 25 layers: `1,024 * 204,800 B = 209,715,200 B` (`200.000 MiB/lane`; `4.000 MiB` K + `4.000 MiB` V per layer per lane).
- **Global full-attention layers (`n_glob_layers = 5`):** `n_head = 16`, `n_kv = 2`, `head_dim = 512`.
  - Folded (`--fold`, `kv_k == 0`, scalar-folded `kv_v`): `rt->glob_row_bytes = 2,048 B` (`row_u4 = 128`), `G_f = 5 * 2,048 B = 10,240 B/slot` (`10.000 KiB/slot`).
  - Unfolded (`--fold` omitted, dual `kv_k` + `kv_v`): `G_u = 5 * 2 * 2,048 B = 20,480 B/slot` (`20.000 KiB/slot`).

### RTX 3090 VRAM Scaling Table (`24,576 MiB` physical / `22,347 MiB` usable, `16,292 MiB` weights)

| Workload `(B, D)` | `B * D` rows | V2.0 Flat `--swa-cap C` | V2.0 Flat SWA VRAM | V2.1 Unbounded SWA (`C=2048` + `B_max*W`) | Folded Global KV (`--ctx`, `root_pos <= 4096`) | V2.1 Total KV (`SWA + Global`) | RTX 3090 Fit (`~5,895 MiB` KV budget) |
|---|---:|---:|---:|---:|---:|---:|---|
| `B=8, D=128` | `1,024` | `2,048` | `400.0 MiB` (`0.391 GiB`) | `400.0 MiB` (flat default) | `120.0 MiB` (`ctx=12288`) | `520.0 MiB` | Fits (`+5.25 GiB` free) |
| `B=4, D=1,024` | `4,096` | `8,192` | `1,600.0 MiB` (`1.563 GiB`) | `1,200.0 MiB` (`B_max=4`, `-25.00%`) | `120.0 MiB` (`ctx=12288`) | `1,320.0 MiB` | Fits (`+4.47 GiB` free) |
| `B=4, D=2,048` | `8,192` | `16,384` | `3,200.0 MiB` (`3.125 GiB`) | `1,200.0 MiB` (`B_max=4`, `-62.50%`) | `160.0 MiB` (`ctx=16384`) | `1,360.0 MiB` | Fits (`+4.43 GiB` free) |
| `B=4, D=4,096` | `16,384` | `32,768` | `6,400.0 MiB` (`6.250 GiB`, **OOM**) | `1,200.0 MiB` (`B_max=4`, `-81.25%`) | `240.0 MiB` (`ctx=24576`) | `1,440.0 MiB` | Fits (`+4.35 GiB` free) |
| `B=4, D=8,192` | `32,768` | `65,536` | `12,800.0 MiB` (`12.500 GiB`, **OOM**) | `1,200.0 MiB` (`B_max=4`, `-90.63%`) | `360.0 MiB` (`ctx=36864`) | `1,560.0 MiB` | Fits (`+4.23 GiB` free) |
| `B=8, D=4,096` | `32,768` | `65,536` | `12,800.0 MiB` (`12.500 GiB`, **OOM**) | `2,000.0 MiB` (`B_max=8`, `-84.38%`) | `400.0 MiB` (`ctx=40960`) | `2,400.0 MiB` | Fits (`+3.41 GiB` free) |
| `B=8, D=8,192` | `65,536` | `131,072` | `25,600.0 MiB` (`25.000 GiB`, **OOM**) | `2,000.0 MiB` (`B_max=8`, `-92.19%`) | `680.0 MiB` (`ctx=69632`) | `2,680.0 MiB` | Fits (`+3.14 GiB` free) |

---

## 2. Address Maps, First-Destructive-Step Proof & Cooperative Retirement

### 2.1 Active-Step SWA Bijection (`step < W` and `step >= W`)

Let `R = root_pos`, `s in [0, D - 1]`, and `qpos = R + s`. Every live lane `m in [0, B - 1]` applies NeoX RoPE at logical `qpos`:

1. **SWA KV Scatter (`Step 2c`):** For SWA layer `si = L->swa_idx` (`0..24`), live lane `m` writes normalized, RoPE-rotated K and normalized V for `qpos` into `d_unb_swa_{k,v}` at layer offset `si * B_max * W` and per-layer slot:
   $$\text{lane\_slot}(m, \text{qpos}) = m \cdot W + (\text{qpos} \mathbin{\&} (W - 1))$$
   When `s >= W`, `qpos & (W - 1) == (qpos - W) & (W - 1)`, evicting `qpos - W` strictly after it leaves the sliding window `[qpos - W + 1, qpos]`.
2. **Split-K SWA FlashDecode (`Step 2d`, `K_s = 16` splits):** With `k_start = (qpos >= W) ? (qpos - W + 1) : 0` and `n_steps = qpos - k_start + 1 <= W`, split `sk` covers `[s0, s1)`:
   - **Phase A (Canonical Prefix `[s0, min(s1, R))`):** Reads `N_A = min(R, max(0, W - 1 - s))` total tokens across splits from untouched canonical `L->kv_{k,v}[kpos & (C - 1)]` once per CTA into `sk_buf[4][256]` and `sv_buf[4][256]`. At `s = W - 1` (`s = 1,023`, one step before the first private wrap at `s = 1,024`), `k_start = R`, so `min(s1, R) <= s0` and Phase A executes `0` loop iterations.
   - **Phase B (Private Ring `[max(s0, R), s1)`):** Reads `N_B = min(W, s + 1)` total tokens across splits from `m * W + (kpos & (W - 1))`. For any two distinct tokens `x, y` in `[max(R, qpos - W + 1), qpos]`, `0 < |x - y| <= W - 1`, so `W` cannot divide `x - y`; no two live positions ever alias modulo `W`.

### 2.2 Staggered Early-Stop First-Destructive-Step Theorem (`META_ACTIVE`)

In `ses_handle_generate_batch` (`tests/gemma4_minsky_session.c:1278-1327`), when lane `m` finishes early at accepted length `a = acc_len[m]` (`stop_seq` or predicted EOG) while sibling lanes execute `T > a` total steps, subsequent steps feed `pad_id` to lane `m`.

- **Exact corruption boundary without write-freezing:** Promotion of `a > 0` requires private-ring interval `I_a = [R + a - min(a, W), R + a)`. Unguarded padding step `s >= a` writes `(R + s) & (W - 1)`.
  - If `a >= W`, the **first** padding step `s = a` writes `(R + a) & (W - 1) == (R + a - W) & (W - 1)`, immediately destroying `R + a - W` (`1` lost row at `a = 1,024, T = 1,025`). Ordinary decode at `q = R + a` reads `[R + a - W + 1, R + a]` and masks the bug, whereas `Minsky PUSH` at `P = R + a` snapshots `[P - W, P)` and silently captures corrupted KV.
  - If `0 < a < W`, padding steps `s = a .. W - 1` fill unused slots, and step `s = W` overwrites `(R + W) & (W - 1) == R & (W - 1)`.
  - Across all `a > 0`, the exact first destructive step and destroyed row count are:
    $$s_{\mathrm{bad}} = \max(a, W), \qquad N_{\mathrm{lost}} = \min\!\left(\min(a, W),\ \max(0,\ T - \max(a, W))\right)$$
- **Device-resident `META_ACTIVE` write-freeze:** `d_step_meta` expands from `4` to `5` `int32_t` words (`{root_pos, depth, step, lanes, live_mask}`). At `g4_suffix_begin`, `live_mask = (1u << B) - 1u` (`written[m] = 0`). Before each step in `g4_suffix_step`, if `live_mask` changed, `cuMemcpyHtoDAsync(d_step_meta + 16, &live_mask, 4, st)` updates word `4` on-stream (`0` graph recaptures), and `sb->written[m]` increments only for bits set in `live_mask`. Both `g4s_qkv_norm_rope_kv_suffix` (covering SWA and unfolded global layers) and `g4s_qkv_norm_rope_kv_folded_suffix` check `if (((uint32_t)step_meta[4] & (1u << m)) == 0u) return;` on KV-store blocks (`blk >= n_head`; `m = blockIdx.y` is uniform across the entire CTA).

### 2.3 Cooperative CUDA Barriers & Neutral Partials for Retired Lanes

Suppressing KV writes on retired lanes introduces two secondary GPU hazards because `g4_dalloc` (`host/llb_gemma4.h:392-396`) calls raw `cuMemAlloc` without zeroing memory and `g4s_flash_decode_256_suffix_{le4,gt4}` shares `__syncthreads()` across warps of different lanes (`host/llb_gemma4_mtp.cuh:2016-2052, 2140-2185`):

1. **Slab zero-initialization:** `g4_suffix_enable_unbounded_swa` calls `cuMemsetD8(d_unb_swa_k, 0, slab_bytes)` and `cuMemsetD8(d_unb_swa_v, 0, slab_bytes)` at allocation so no private slot ever holds residual `FP16 NaN/Inf` bits.
2. **Barrier-safe predicate split in SWA & Global FlashDecode:**
   - Define `bool exists = (m < B);` and `bool live = exists && (((uint32_t)step_meta[4] >> m) & 1u) != 0u;`.
   - In `le4` (`m = w >> 1`) and `gt4` (`m = w`), **every warp in the CTA** executes Phase A cooperative shared-memory loads (`sk_buf`, `sv_buf`) and every `__syncthreads()` barrier unconditionally. Only `live` warps load `q`, accumulate Phase A dot products, or execute Phase B private-ring loads.
   - Every retired warp (`exists && !live`) writes finite neutral reduction partials (`part_o = 0.0f`, `part_mx = -3.4e38f`, `part_ls = 0.0f`), matching `g4s_flash_reduce_q8_batch` (`host/llb_gemma4_mtp.cuh:2440-2469`) without `-Inf - (-Inf)` NaNs or uninitialized HBM reads.
   - In `g4s_flash_decode_512_{folded_,}suffix` (`m = blockIdx.x`, single lane per CTA), a retired CTA (`!live`) writes neutral partials (`0.0f`, `-3.4e38f`, `0.0f`) and returns before the KV loop.

### 2.4 Terminal Ownership & Rejection of Unfrozen Retrospective Truncation

In private SWA mode, `g4_suffix_promote_prefix` enforces:
$$0 \le \text{accepted} \le \text{batch.step} \quad \land \quad \text{accepted} == \text{sb->written}[\text{winner}]$$
Arbitrary retrospective truncation (`accepted < sb->written[winner]`) is rejected (`return -1`) because un-frozen generation past `W` steps overwrites earlier ring slots and lacks a step-matched `G4LaneTerminal`. When `accepted == 0` (e.g., immediate step-0 EOG or zero-step budget), promotion always restores `sb->h_parent_x` and `sb->h_parent_x_norm` captured at `g4_suffix_begin`, never reading `rt->d_x + winner * H`.

---

## 3. `PROMOTE_LANE`, Failure Atomicity, and `Minsky PUSH/POP`

On `g4_suffix_promote_prefix(sb, rt, winner, accepted, terminal, &copied)` with `P = R + accepted` and `n_copy = min(accepted, W)`:

1. **Mandatory Lane-0 SWA Inclusion vs Winner-Only Global Copy:**
   - **Private SWA (`accepted > 0`, all `winner in [0..B-1]`):** Launches `g4s_promote_swa_kv_unb` over `n_copy` rows `kpos in [P - n_copy, P)` from `((uint64_t)si * B_max + winner) * W + (kpos & (W - 1))` into canonical `kpos & (C - 1)`. Because `n_copy <= W = 1,024 <= C = 2,048`, all destination slots modulo `C` are pairwise distinct across arbitrary multi-wrap jumps, and for `accepted < W` they remain disjoint from retained canonical prefix `[max(0, P - W), R)`.
   - **Linear Global (`accepted > 0 && winner > 0`):** Launches `g4s_promote_glob_kv` over `[R, P)` (`winner == 0` already occupies `[R, P)` in place; on `ABORT_BATCH`, resetting `rt->pos = R` leaves `[0, R)` untouched with `0 B` copied).
   - **Exact `copied_bytes` formula (`G` counted from actual non-null `L->kv_{k,v}` pointers as at `host/llb_gemma4_suffix_batch.h:1341-1347`):**
     $$\text{copied\_bytes}_{V2.1} = \min(\text{accepted}, W) \cdot 204{,}800 + \mathbf{1}_{[\text{winner} > 0]} \cdot \text{accepted} \cdot G$$
     In `ses_run_smoke_batch` (`accepted = 5` at `tests/gemma4_minsky_session.c:2195-2255`), expected `copied_bytes` in unbounded mode is `1,024,000 B` for `winner == 0` and `1,075,200 B` (folded, `G = 10,240`) or `1,126,400 B` (unfolded, `G = 20,480`) for `winner in 1..7`.
2. **Promotion Failure Atomicity (`PROMOTING -> ERROR_REQUIRES_RECOVERY`):**
   When `accepted > C - W = 1,024` and `R >= W`, promoted row `R + 1,024` maps to `(R + 1024) & 2047 == (R - 1024) & 2047`, overwriting the parent's canonical `[R - W, R)` window. Therefore:
   - Validate `winner`, `accepted == sb->written[winner]`, `terminal`, and `LlbOmegaTx` commit artifacts **before** launching `g4s_promote_swa_kv_unb`.
   - Set `sb->batch.active = 0` and `sb->promotion_poisoned = 1` immediately upon entering destructive canonical writes; clear `sb->promotion_poisoned = 0` only after `g4_minsky_set_device_state` and `cuStreamSynchronize` succeed. Any subsequent RPC other than `RESET` / `QUIT` fails closed while `promotion_poisoned == 1`.
3. **Why `n_copy = min(accepted, W)` (`1,024`, Not `1,023`) Is Necessary & Sufficient for `Minsky PUSH/POP`:**
   - Ordinary decode at `q = P` reads `[max(0, P - W + 1), P)` (`<= 1,023` prior tokens), and chunked prefill (`M <= 512`) requires `W - 1 + M = 1,535 <= C = 2,048` (`host/llb_gemma4.h:1393-1407`).
   - However, `g4_minsky_push` at `saved_pos = P` (`host/llb_gemma4.h:1473-1482`) protects `[max(0, P - W), P)` (`1,024` full tokens, including `P - W`). Copying `n_copy = min(accepted, W)` populates `P - W`, making immediate post-promotion eager or lazy `PUSH -> decode/prefill -> POP` exact.
   - V2.1 retains `rt->minsky_depth == 0` during `GENERATE_BATCH` (`host/llb_gemma4_suffix_batch.h:727`). If nested suffix batches (`minsky_depth > 0`) are enabled in a future release, `PROMOTE_LANE` must call `g4_minsky_on_pre_write(rt, R, accepted)` (passing full `(R, accepted)` rather than `(P - n_copy, n_copy)` so `host/llb_gemma4.h:1524` never trips a delta-eviction gap) before `g4s_promote_swa_kv_unb`, and pass top-of-stack `rt->minsky_stack[rt->minsky_depth - 1].frame_id` to `g4_minsky_set_device_state`.

---

## 4. Layer-Class Dispatch, Exact-Parity FMA Order & CUDA Graph Telemetry

### 4.1 Three-Way Layer Dispatch (`SWA` vs `Folded Global` vs `Unfolded Global`)

In `g4_suffix_emit_step` (`host/llb_gemma4_suffix_batch.h:824-912`), `g4s_qkv_norm_rope_kv_suffix` serves both SWA layers (`L->is_swa == 1, hd = 256`) and unfolded global layers (`L->is_swa == 0, hd = 512, !use_fold`, default when `--fold` is omitted). Circular addressing must key strictly on `const int use_unb_swa = (sb->unbounded_swa_max_lanes > 0 && L->is_swa);`:

| Layer Class | Predicate | KV Store Kernel & Address Space | FlashDecode Kernel & Address Space |
|---|---|---|---|
| Folded Global (`hd = 512`) | `!L->is_swa && use_fold` | `g4s_qkv_norm_rope_kv_folded_suffix` on linear `L->kv_v` (`pos + m * depth`), gated by `step_meta[4]` | `g4s_flash_decode_512_folded_suffix` on linear `L->kv_v` |
| Unbounded SWA (`hd = 256`) | `L->is_swa && unbounded_swa` | `g4s_qkv_norm_rope_kv_suffix_unb` on `d_unb_swa_{k,v}[L->swa_idx]` (`m * W + (pos & 1023)`), gated by `step_meta[4]` | `g4s_flash_decode_256_suffix_{le4,gt4}_unb` (Phase A canonical `L->kv_{k,v}`; Phase B private `unb_{k,v}`) |
| Unfolded Global (`hd = 512`) | `!L->is_swa && !use_fold` | `g4s_qkv_norm_rope_kv_suffix` on linear `L->kv_{k,v}` (`kv_cap_mask == 0`, `pos + m * depth`), gated by `step_meta[4]` | `g4s_flash_decode_512_suffix` on linear `L->kv_{k,v}` (never masked modulo `W`) |

Existing `g4s_flash_decode_512_suffix` (`host/llb_gemma4_mtp.cuh:2400-2403`) interleaves `fmaf(qa[i], ka[i], fmaf(qb[i], kb[i], dot))` for `i = 0..7`. By contrast, serial `g4_flash_decode_512` (`host/llb_gemma4.cuh:1197-1205`) accumulates `qa[7..0]` in reverse nested-FMA order followed by `qb[7..0]` (diverging on `[1, -1, 2^-26, 0, ...]`: `0.0f` vs `2^-26`). V2.1 aligns `g4s_flash_decode_512_suffix` with `host/llb_gemma4.cuh:1197-1205` so unfolded `--exact` serial parity holds identically alongside folded `--exact`.

### 4.2 Exact Struct Extensions, Kernel Signatures & Real Graph Counters

```c
// d_step_meta word layout (5 x int32_t = 20 B, 32 B allocated):
enum { G4S_META_ROOT = 0, G4S_META_DEPTH = 1, G4S_META_STEP = 2, G4S_META_LANES = 3, G4S_META_ACTIVE = 4 };

// Added to G4SuffixRuntime:
int         unbounded_swa_max_lanes;   // 0 = V2.0 flat slack; 1..8 = O(B_max * W) private SWA
int         unbounded_swa_win;         // W = 1024
int         unbounded_swa_mask;        // W - 1 = 1023
int         promotion_poisoned;        // 1 if mid-promotion CUDA failure occurred before sync
uint32_t    live_mask;                 // host mirror of step_meta[G4S_META_ACTIVE]
int32_t     written[G4_SUFFIX_MAX_LANES]; // active KV rows written per lane in current batch
uint64_t    unb_layer_stride_bytes;    // B_max * W * swa_row_bytes (constant across B <= B_max)
CUdeviceptr d_unb_swa_k;               // zeroed FP16 [25, B_max, W, 8, 256]
CUdeviceptr d_unb_swa_v;               // zeroed FP16 [25, B_max, W, 8, 256]
int         graph_unb_key;             // invalidates step_graph[B] if unbounded mode toggles
uint64_t    graph_capture_count;       // real capture counter (replaces hardcoded literal 0)
uint64_t    graph_reset_count;         // real invalidation counter exposed in STATS / SET_AGENCY_BANK
uint64_t    graph_launch_count;        // real graph replay counter
```

```cuda
// Single-slab 1-launch private SWA promotion kernel: Grid (n_copy, n_swa, 1), Block (256, 1, 1)
extern "C" __global__ void __launch_bounds__(256) g4s_promote_swa_kv_unb(
    const u64* __restrict__ canon_k_ptrs, const u64* __restrict__ canon_v_ptrs,
    const u16* __restrict__ unb_swa_k,    const u16* __restrict__ unb_swa_v,
    int n_swa, int b_max, int swa_win, int swa_win_mask,
    int winner_lane, int start_pos, int n_copy, int canon_kv_mask, int row_u4) {
  int t = blockIdx.x, si = blockIdx.y, tid = threadIdx.x;
  if (t >= n_copy || si >= n_swa) return;
  int kpos = start_pos + t;
  u64 dst_slot = (u64)(kpos & canon_kv_mask);
  u64 src_slot = ((u64)si * (u64)b_max + (u64)winner_lane) * (u64)swa_win + (u64)(kpos & swa_win_mask);
  uint4* dk = ((uint4*)canon_k_ptrs[si]) + dst_slot * (u64)row_u4;
  uint4* dv = ((uint4*)canon_v_ptrs[si]) + dst_slot * (u64)row_u4;
  const uint4* sk = ((const uint4*)unb_swa_k) + src_slot * (u64)row_u4;
  const uint4* sv = ((const uint4*)unb_swa_v) + src_slot * (u64)row_u4;
  for (int i = tid; i < row_u4; i += blockDim.x) {
    dk[i] = sk[i];
    dv[i] = sv[i];
  }
}
```

- **CUDA Graph stability & honest telemetry:** All kernel node pointers, grid/block shapes, and `unb_layer_stride_bytes` (`B_max * W * 4,096 B`) depend only on `(B, B_max)` and static model geometry, never on `R`, `D`, `step`, or `live_mask`. `GENERATE_BATCH` and `STATS` (`tests/gemma4_minsky_session.c:1185, 1381, 1659, 2251, 2298`) replace hardcoded `"added_kv_bytes":0` and `"graph_resets":0` with `sbr->added_kv_bytes` (`0` in flat mode, `B_max * 209,715,200` in unbounded mode) and `sbr->graph_reset_count`.

---

## 5. System Boundaries: Global `ctx_cap`, Dynamic Session Tape, and `LlbOmegaTx`

### 5.1 Global KV Scaling (`Option G1` Packed Linear vs `Option G2` Detached Nonzero Lanes)

Gemma-4's `5` global layers (`swa_win = 0`) attend over `[0, R + s]`, requiring $\Omega(B \cdot D)$ storage across unshared suffixes (`10.000 KiB/tok` folded):

- **Exact `G1` vs `G2` VRAM equivalence:** For canonical limit `C_g = R + D` (`12,288` at `R = 4,096, D = 8,192`), detached nonzero-lane `G2` allocates `G * (C_g + (B_max - 1) * D) = 36,864` slots (`360.0 MiB` folded at `B_max = 4`). That slot count equals `G1`'s packed allocation `R + B_max * D` byte-for-byte (`69,632` slots = `680.0 MiB` at `B_max = 8`) while avoiding global kernel changes. V2.1 uses `G1` (`R + B * D <= rt->ctx_cap`, validated against post-clamp `rt->ctx_cap` at `host/llb_gemma4.h:942-950`) and emits an explicit required-`--ctx` diagnostic on overflow. Separating logical `R + D <= C_logical` from physical `R + B * D <= C_physical` remains a clean V2.2 follow-up.

### 5.2 Dynamic Session Tape & Router-Capture Horizon (`tests/gemma4_minsky_session.c`)

1. **Dynamic `batch_lane_ids` stride (`lines 1202, 1258, 1347, 1416-1417, 2404`):** Remove hardcoded `D <= 4096` and fixed `4096u` copy/read strides. Validate `(size_t)D <= SIZE_MAX / sizeof(int32_t) / (size_t)B` (with policy cap `#define G4_SESSION_MAX_BATCH_D 16384`), allocate `lids` as `B * D`, and transfer ownership of `lids` and `bufs->batch_lane_stride = (size_t)D` into `SessionBufs` until `PROMOTE_LANE` or `ABORT_BATCH` (even when `return_ids=false`).
2. **Router-logit capture consumer (`lines 367, 1291-1300`):** Replace `jstep->num > 1024.0` in `ses_validate_repulsive_req_cpu` with `0 <= step < st->batch_steps` (`step == bufs->last_rlog_step`), distinguish malformed JSON values from omitted `capture_rlog_step`, and clear `bufs->last_rlog_valid = 0` whenever `GENERATE_BATCH` fails or terminates before `cap_step`.

### 5.3 `LlbOmegaTx` Heap Refactor, ABI Stability & Planner Masks (`host/llb_omega_tx.h`)

Raising long-horizon transactional capacity exposes **three** distinct limits in `host/llb_omega_tx.h`:

1. **Cumulative history + inline struct & stack arrays (`lines 60-61, 360-364, 424-425, 1296, 2500-2506, 2655-2657, 2834-2835`):**
   - `llb_omega_tx_freeze` checks cumulative `new_kv_len = c->kv_len + accepted_prefix <= LLB_OMEGA_TX_MAX_TOKENS` (`2,048`), failing even at `D = 1,792` on Round 2 (`2 * 1,100 = 2,200 > 2,048`).
   - Each `LlbOmegaTx` slot embeds `112 * L` bytes across `16` slots plus `68 * L` bytes in `LlbOmegaCoordinator` (`1,860 * L` total inline bytes = `58.125 MiB` at `L = 32,768`). Four functions (`lines 1296, 2505, 2656, 2834`) also allocate `full_tok` and `full_kv` (`68 * L` bytes = `2.125 MiB`/frame) on the C stack.
   - **Mandatory V2.1 refactor:** Move both the per-slot/coordinator arrays and the four temporary buffers to `calloc`/`free` heap storage with separate `branch_token_cap` (`16,384`) and `history_token_cap` (`65,536`). Size KV buffers by `c->kv_row_stride` (`0 B` when `kv_row_stride == 0`) with overflow-checked `8 + length * (4 + row_stride)` (`lines 1263-1312`) under `-Wframe-larger-than=16384`.
   - **`1,360 B` `OMCM0002` ABI invariance:** `LlbOmegaCommitRecord` (`lines 204-251`) hashes variable-length tapes into `tape_cid` (`offset 304`), `accepted_prefix` (`offset 268`), and `record_cid` (`offset 1328`). Verified with Clang 21 across `L in {2048, 16384, 262144}`, `sizeof(LlbOmegaCommitRecord)` remains `1,360 B`; enforce via `_Static_assert(sizeof(LlbOmegaCommitRecord) == 1360, "OMCM0002 ABI")`.
2. **Hardcoded `2,048`-slot Hogwild planner mask (`host/llb_omega_tx.h:1802-1805, 2016, 2193-2221`, `host/llb_kv_view.h:488-500`):** `llb_hogwild_init` passes `depth = 64, mask = 2047`, rejecting `initial_pos + 64 * n_workers > 2,048` (`initial_pos > 1,792` at 4 workers). In Gemma-4 token-tape mode (`backend == LLB_TX_BACKEND_GEMMA_KV`), record logical unmasked token positions in `step_plan_trace` and bypass the `2,048`-slot physical ring constraint in `llb_hogwild_init`.

---

## 6. Mandatory V2.1 Verification & Sanitizer Gate Plan

All V2.1 builds execute in `/tmp/minsky-omega-build/v21-unbounded-swa` under dual GPU locks (`flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock`) and must pass:

1. **Compiler, Stack-Frame & Host Sanitizer Gate (`0` warnings / `0` leaks):**
   - `clang-21` and `gcc-15` (`-O2 -std=c11 -Wall -Wextra -Werror -Wshorten-64-to-32 -Wframe-larger-than=16384 -ffp-contract=off`), `clang-21 -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1`), and `valgrind --leak-check=full` across CPU self-tests and `test_omega_tx_e2e` (`16,384`-token single commit, `65,536`-token multi-round cumulative history, `44/44` `SIGKILL` recovery).
   - `nvcc -arch=sm_86 -Xptxas -v`: `0 B` local stack frame and `0` register spills across all new `*_unb` kernels.
2. **Four-Tool NVIDIA Compute Sanitizer Matrix (`0` errors across `memcheck`, `initcheck`, `synccheck`, `racecheck`):**
   - Run on Gemma-4 26B-A4B `Q4_K_XL` (`--ctx 69632 --unbounded-swa 8`) across `B = 4` (`le4`) and `B = 8` (`gt4`), with `--fold` enabled/omitted and graphs enabled/`--no-graph`. Pre-fill unused private slots with `0x7E00` NaN patterns to verify retired warps in `gt4` never read poisoned suffix slots or diverge at `__syncthreads()`.
3. **Single-Token Serial Decode Oracle (`g4_forward_decode_dpos`) & Long-Horizon Matrix:**
   1. **Multi-wrap bit parity:** Compare every lane against an independent `G4Runtime` running uninterrupted single-token `g4_forward_decode_dpos` (`host/llb_gemma4.h:3044-3074`, not `g4_forward_chunk`) in `--exact` mode (folded and unfolded). Test `R in {1023, 1024, 2047, 2048, 4096}`, `B in {1, 4, 8}`, and `D in {64, 1024, 1025, 2048, 4097, 8192}`, requiring `0` token mismatches, `0.000e+00` logit diff, and logical KV bit-equality on `[0, P)` and `[max(0, P - W), P)`.
   2. **Single-step wrap & deep staggered retirement (`V07/V08`):** Test `a = 1024, T = 1025` (proving oldest `P - W` token survives for immediate `Minsky PUSH`) and `a_1 = 300, a_2 = 1200, T = 4096` across all `winner in 0..7`, plus fail-closed rejection (`rc = -1`) of `accepted = 900 < written[2] = 1200`.
   3. **Forced-recompute `ABORT_BATCH` after `T > 2,048` (`V10`):** Run `B = 4, D = 2,500` and verify SHA-256 of all `419,430,400 B` of canonical SWA KV is unchanged before promotion. Execute `ABORT_BATCH`, clear `parent_logits_valid = 0` to force GPU logit recomputation from restored `d_x`/`d_x_norm`, verify `0.000e+00` FP32 drift, and decode `32` tokens across the next `C = 2,048` wrap.
   4. **Post-promotion `PUSH/POP` & CUDA Graph reuse (`V12/V18`):** Promote `a in {5, 1024, 1025, 4096}` on `winner in {0, 3}`, execute eager and lazy `PUSH -> 1,100 decode steps -> POP`, verify `16/16` restored continuation parity, and assert `graph_reset_count == 0` across varying `(R, D, live_mask, agency_policy)`.

---

## Evidence & Code References

- Flat suffix-batch geometry, CUDA Graph capture, and promotion host runtime: [llb_gemma4_suffix_batch.h](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4_suffix_batch.h#L315-L1392) (`feat/minsky-omega-v2-unified` @ `2256efff0a9d604fbae48f684cfc3a2a95d0c924`).
- Suffix KV scatter, cooperative Split-K SWA/Global FlashDecode, unfolded FMA order, and promotion CUDA kernels: [llb_gemma4_mtp.cuh](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4_mtp.cuh#L1834-L3061).
- Raw `g4_dalloc`, compact `swa_idx`, single-token `g4_forward_decode_dpos`, and `Minsky PUSH/POP` `[saved_pos - W, saved_pos)` window contract: [llb_gemma4.h](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4.h#L392-L1591), [llb_gemma4.h](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4.h#L3044-L3074), and [llb_gemma4.cuh](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4.cuh#L1069-L1205).
- `LlbOmegaTx` `LLB_OMEGA_TX_MAX_TOKENS`, `1,860 * L` inline struct arrays, four stack buffers, `1,360 B` `OMCM0002` ABI, and `2,048`-slot Hogwild planner mask: [llb_omega_tx.h](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_omega_tx.h#L55-L61), [llb_omega_tx.h](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_omega_tx.h#L204-L426), [llb_omega_tx.h](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_omega_tx.h#L1802-L2836), and [llb_kv_view.h](file:///home/omen/worktrees/eureka-minsky-omega/host/llb_kv_view.h#L488-L500).
- JSONL session `GENERATE_BATCH`, `PROMOTE_LANE`, `batch_lane_ids`, `capture_rlog_step`, and telemetry counters: [gemma4_minsky_session.c](file:///home/omen/worktrees/eureka-minsky-omega/tests/gemma4_minsky_session.c#L356-L375), [gemma4_minsky_session.c](file:///home/omen/worktrees/eureka-minsky-omega/tests/gemma4_minsky_session.c#L1185-L1485), and [gemma4_minsky_session.c](file:///home/omen/worktrees/eureka-minsky-omega/tests/gemma4_minsky_session.c#L2195-L2410).
- Measured baseline receipts: [w1_suffix_batch_receipt.json](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-suffix-batch/w1_suffix_batch_receipt.json), [w1a_v2core_rtx3090_receipt.json](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-silicon/w1a-v2core/w1a_v2core_rtx3090_receipt.json), and [unit2c_smoke_batch_rtx3090_receipt.json](file:///home/omen/worktrees/minsky-omega-lab/omega/receipts/c6-silicon/unit2c-smoke/unit2c_smoke_batch_rtx3090_receipt.json).

## SUMMARY

`--unbounded-swa B_max` replaces `O(B * D)` SWA expansion (`6.250 GiB` OOM at `B = 4, D = 4,096`) with zero-initialized `[25, B_max, 1024, 8, 256]` FP16 circular slabs (`1,200.0 MiB` total SWA at `B_max = 4`, constant for arbitrary `D`). Retired lanes freeze KV writes via `step_meta[4]` (`s_bad = max(a, W)`), participate in cooperative FlashDecode `__syncthreads()` barriers, and emit finite neutral partials. `g4s_promote_swa_kv_unb` executes for `winner == 0` as well as `winner > 0` (`accepted == written[winner]`), copying `n_copy = min(accepted, W)` (`<= 200.0 MiB`) to populate both `flash_decode` (`P - W + 1`) and `g4_minsky_push` (`P - W`) with atomic `ERROR_REQUIRES_RECOVERY` poisoning on mid-promotion failure. Circular addressing keys strictly on `L->is_swa` (`L->swa_idx` `0..24`), while unfolded globals preserve linear addressing and serial-aligned FP32 FMA order. `SessionBufs` adopts dynamic `B * D` tape strides, lifts the `1,024`-step router-capture cap, and reports real `added_kv_bytes` and `graph_reset_count` metrics. Finally, `LlbOmegaTx` moves its `1,860 * L` inline/stack arrays and `2,048`-slot Hogwild mask to heap storage without altering the `1,360 B` `OMCM0002` commit record.
