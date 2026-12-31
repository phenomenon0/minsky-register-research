# Astra — Minsky-Omega V2.1 pre-silicon audit

## 1. Executive verdict

**`BLOCKED_P0_FIX_FIRST`**

The private SWA ring arithmetic and cooperative attention kernels look structurally sound. I found release-blocking defects in recovery handling, host memory lifetime, and CUDA graph reconfiguration. The certification harness can also report success without exercising its advertised horizons.

**Audit provenance.** I inspected all six requested files at `88829d13be4ac65de5c99edede998cbdea815938` against the supplied specification. The saved [implementation diff](</tmp/minsky-omega-build/astra-reviews/v21_impl.diff>) matches `git diff HEAD^ HEAD` byte for byte, with SHA-256 `7ee01da1e68a78405e33d9b6594aee04743770d9c12bc3017008fef7e11b57e2`.

Strictly read-only. No files changed, builds executed, or GPU commands issued. CUDA runtime behavior remains uncertified.

## 2. P0 findings

### P0-01 — Use-after-free in poisoned-session dispatch

**`tests/gemma4_minsky_session.c:1791–1803`**

```c
json_free(req);
ses_error(cmd, "ERROR_REQUIRES_RECOVERY: ...");
```

`cmd` aliases request-owned storage through `g4_req_str()` at `host/llb_gemma4.h:4215–4217`. `json_free()` releases that string at `tools/clef3/json.c:164–167`. `ses_error()` subsequently dereferences it at session lines 458–460.

Any prohibited RPC following a poisoned promotion can crash or corrupt the error response.

**Fix:** Call `ses_error()` before `json_free(req)`.

### P0-02 — Failed promotion can permanently wedge the session

**`host/llb_gemma4_suffix_batch.h:1537–1538,1583–1603`**
**`tests/gemma4_minsky_session.c:608–610,1470–1477,1512`**

```c
sb->batch.active = 0;
if (unb_on && accepted > 0) sb->promotion_poisoned = 1;
```

A failed zero-acceptance anchor restoration or flat-mode promotion leaves the following state.

| State | Value |
|---|---:|
| Runtime batch active | 0 |
| Session batch open | 1 |
| Promotion poisoned | 0 |

`RESET` refuses the open batch. `ABORT_BATCH` and subsequent promotion refuse the inactive runtime. Only process termination remains.

**Fix:** Poison every promotion entering the mutation region, including zero acceptance and flat mode. Clear poison exclusively after successful device-state installation and synchronization.

Additionally, session line 1375 discards the result of `g4_suffix_abort()`. A failed rollback must also enter recovery, preventing subsequent generation against potentially inconsistent hidden state.

### P0-03 — `META_ACTIVE` asynchronous source lifetime

**`host/llb_gemma4_suffix_batch.h:947–953`**

The asynchronous upload takes the address of a function-local `int32_t iv`. Its lifetime ends before the step synchronization at line 1430.

Same-stream ordering protects device operations. The implementation nevertheless depends on CUDA completing pageable-host staging before that local variable expires. NVIDIA documents that asynchronous copies involving pageable memory *may* synchronize with the host. This is a portability and correctness risk, not a reproduced hardware failure. [CUDA synchronization behavior](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html)

A stale active bit at `a=1024,T=1025` can overwrite exactly the oldest required row, while host-side `written[]` still reports success.

**Fix:** Eliminate the host pointer entirely.

```c
if (cuMemsetD32Async(
        sb->d_step_meta + 4u * G4S_META_ACTIVE,
        new_mask, 1, rt->gc.stream) != CUDA_SUCCESS)
    return -1;
```

### P0-04 — Unordered redundant slab initialization

**`host/llb_gemma4_suffix_batch.h:706,717–720`**
**`host/llb_gemma4.h:392–408,670`**

`g4_dalloc()` already zeroes allocations and synchronizes the default stream. The new code subsequently issues two additional `cuMemsetD8()` operations on the default stream without establishing completion before use on the nonblocking engine stream.

The earlier synchronization at line 706 cannot order later clears. A late clear could erase newly scattered KV. [CUDA stream ordering](https://docs.nvidia.com/cuda/cuda-driver-api/stream-sync-behavior.html)

**Fix:** Remove both redundant memsets. The actual allocator already provides synchronized zero initialization.

### P0-05 — Re-enabling identical `B_max` preserves stale graph pointers

**`host/llb_gemma4_suffix_batch.h:707–712,726–731,1041–1043,1364–1399`**

Reconfiguration frees both private slabs unconditionally. Graph invalidation happens only when `B_max` changes.

Calling enable twice with the same capacity after graph capture can replay kernels holding freed device addresses if allocation addresses change.

**Fix:** Make identical configurations idempotent, or invalidate all captured graphs before replacing their backing allocations.

This is a runtime API defect. The current session CLI enables the feature once during initialization.

### P0-06 — Late terminal capture can promote padding hidden state

**`host/llb_gemma4_suffix_batch.h:1253–1261,1495–1509,1588–1591`**

For a retired lane, terminal capture labels the snapshot with `written[lane]` while copying the current `d_x` and `d_x_norm`. Those buffers continue to be recomputed for padded lanes.

A late capture can therefore pair valid accepted KV with invalid hidden state and pass promotion validation.

**Fix:** Reject positive-length capture when `written[lane] != batch.step`, or preserve the terminal automatically at retirement.

The JSONL implementation captures at retirement correctly at session lines 1362–1369. Direct runtime callers remain exposed.

### P0-07 — Coordinator initialization failure leaks allocated resources

**`host/llb_omega_tx.h:1985–1992,2010,2026,2035–2053,2074–2089,2139–2142`**
**`tests/test_omega_tx_e2e.c:2096–2097`**

Late initialization failures return without consistently releasing the continuation pool, proof DAG, allocated slots, GDN storage, or new heap-backed history.

The trace test explicitly frees only the outer coordinator on failed initialization. Failed genesis persistence after history allocation therefore leaks memory.

**Fix:** Consolidate initialization failures through one cleanup path that releases held locks and calls `llb_omega_coord_close()` before returning. Add allocation and persistence failure injection.

### P0-08 — Undefined numeric conversion in router-capture validation

**`tests/gemma4_minsky_session.c:1215–1220`**

The code casts a JSON number to `int` before checking its upper bound. A finite value outside the representable integer range invokes undefined behavior.

**Fix:** Validate `jcap->num < (double)D` before conversion, or use the existing bounded `g4_req_count()` helper.

The neighboring agency handler also needs a null check before `strcasecmp(mode, ...)` at line 1160 and range checks before policy casts at lines 1186–1188.

## 3. P0 invariant verification

These findings are based on the actual implementation, with the blockers above explicitly excluded from clearance.

| Invariant | Result | Source evidence |
|---|---|---|
| Compact `swa_idx`, independent of `il` | PASS | `suffix_batch.h:699–704,1041–1043` |
| Constant `B_max` slab stride | PASS | `suffix_batch.h:715–731` |
| Uniform KV-store retirement guards | PASS | `mtp.cuh:1886,1962,2036` |
| `le4` cooperative barriers | PASS | `mtp.cuh:2186–2190,2216–2227,2250–2256` |
| `gt4` barriers including nonexistent warps | PASS | `mtp.cuh:2451–2454,2490–2502,2534–2540` |
| Retired global CTA neutral partials | PASS | `mtp.cuh:2600–2612,2715–2727` |
| Unfolded FMA ordering | PASS, static | `mtp.cuh:2775–2784`, `llb_gemma4.cuh:1197–1205` |
| Winner zero receives private SWA | PASS | `suffix_batch.h:1540–1555` |
| Global copy only for nonzero winners | PASS | `suffix_batch.h:1567–1581` |
| Zero acceptance restores parent anchors | PASS on successful copies | `suffix_batch.h:1583–1587` |
| Retrospective truncation rejected | PASS | `suffix_batch.h:91–102` |
| Full `W` promotion including `P-W` | PASS | `suffix_batch.h:1545–1546`, `mtp.cuh:3455–3464` |
| Dynamic session tape ownership and indexing | PASS | `session.c:1227–1228,1294,1348,1384–1386,1458–1459,1480,1515` |
| TX allocation bounds and snapshot overflow | PASS on normal paths | `omega_tx.h:1262–1297,1354–1379,2399–2418` |
| Zero-stride KV storage | PASS | `omega_tx.h:1274–1282,1457–1482` |
| `OMCM0002` record ABI | PASS | `omega_tx.h:257–268`, `session.c:188–230` |
| Accepted tape digest serialization | PASS | `omega_tx.h:691–697`, `session.c:158–173` |

**Independent arithmetic cross-check.** I mirrored the implemented split-K and promotion address equations in memory across all five specified roots and every accepted length from zero through 16,384. The resulting 81,925 cases and 1,310,720 split intervals produced zero mapping discrepancies with correct retirement. All five roots reproduced the predicted first-padding alias at `a=1024`.

This establishes the indexing arithmetic. Device execution and mask delivery still require certification.

## 4. P1 findings and certification gaps

### P1-01 — Harness defaults to the wrong transaction engine

[Certification harness](</tmp/minsky-omega-build/astra-reviews/certify_v21_unbounded.py>) lines 28–35 import dependencies absent from the supplied scratch directory.

The corresponding lab bridge at `omega/c7_code_arena/c7_tx_bridge.py:19–21,60` defaults to the separate `eureka-minsky-omega` checkout at `2256eff`, whose `host/llb_omega_tx.h:60` retains the 2,048-token limit.

`c7_tx_exports.c:216–217` also conflates branch capacity and cumulative history capacity.

**Required:** Pin the audited V2.1 host directory, verify the loaded bridge digest and capacity, and separate branch and history checks.

### P1-02 — The harness can certify an unexecuted horizon

| Harness lines | False-positive condition |
|---|---|
| 64–73 | Early serial termination silently reduces the requested wrap horizon. |
| 91–104 | Short or empty continuation lists can compare equal. |
| 106–124 | Abort step count is recorded without being asserted. |
| 156–167,205 | A 1,025-step transactional burst can satisfy the advertised 4,096-token certification. |
| 113–138,203–225 | Graph counters are collected without enforcing reuse. |
| 180–184 | Synthetic successful witness results are supplied without executing the represented tests. |

Require exact executed horizons, full continuation lengths, `winner_accepted_tokens == 4096`, `physical_decode_rows == 16384`, correct promotion position and copy accounting, and positive graph replay evidence.

### P1-03 — Missing mandatory silicon matrix

The [specification, §6](</home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/unbounded_swa_ring_spec.md>) requires substantially broader coverage.

| Required certification | Current harness |
|---|---|
| `memcheck`, `initcheck`, `synccheck`, `racecheck` | Missing |
| Poison unused private slots with `0x7E00` | Missing |
| `B=1,4,8`, folded/unfolded, graph on/off | Only folded `B=4` |
| Independent `g4_forward_decode_dpos` oracle | Missing |
| Exact logits and logical KV comparison | Missing |
| Deterministic `a=1024,T=1025` retirement | Missing |
| `a=300,1200,T=4096` across winners 0–7 | Missing |
| Immediate zero-acceptance promotion | Missing |
| Live rejection of `900 < written=1200` | Missing |
| Canonical SWA SHA-256 before/after 2,500-step abort | Missing |
| Forced parent-logit recomputation | Missing |
| Post-promotion eager/lazy `PUSH → 1100 decode → POP` | Missing |
| Graph reuse across changing masks and policies | Missing |

The imported client also explicitly rejects unfolded mode in `omega/c6_arena/run.py:327–332`.

**Critical detail:** Ordinary continuation parity cannot prove preservation of `P-W`. Compare that KV row directly before and after snapshot restoration.

### P1-04 — Transaction verification does not establish session-position equivalence

`certify_v21_unbounded.py:151,175` prefills the GPU session but initializes the transaction coordinator at position zero.

`tests/gemma4_minsky_session.c:299–315` verifies the tape using the artifact's own `prev_pos`. It does not bind that position to the session root or check predecessor-position continuity.

The wire ABI matches. The harness still needs an explicit mapping between coordinator-relative and GPU-session positions before claiming equivalent continuation state.

### P1-05 — Recovery and host coverage remain incomplete

- `tests/test_omega_tx_e2e.c:2453–2457,2475–2487` simulates the long-history crash with `fault_sigkill=0` and samples every 257th row. Add actual process-death recovery and complete byte comparison.
- `tests/test_omega_tx_e2e.c:38–44,2319–2339` continues after failed initialization assertions, potentially dereferencing partially initialized slots.
- `host/llb_omega_tx.h:1943–1949,1451` changes Gemma's implicit stride from 16 bytes to zero. Existing snapshots created under the previous default can fail recovery. Add a migration fixture.
- `tests/gemma4_minsky_session.c:2001` retains a 32,768-byte automatic `fill_ids` array, exceeding the specified 16,384-byte source-level frame budget before other locals. Verify the compiled frame gate.

## SUMMARY

**`BLOCKED_P0_FIX_FIRST`**

The SWA indexing, barrier placement, winner-zero promotion, normal heap bounds, and commit-record layout survive static inspection.

Fix the poisoned-session use-after-free, recovery-state inconsistencies, asynchronous ordering hazards, stale graph pointers, terminal capture ownership, coordinator cleanup, and unsafe numeric conversions before silicon certification.

The current Python harness is suitable for preliminary smoke testing after dependency correction. Its success flag is insufficient for V2.1 certification.
