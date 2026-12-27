# Astra — Round 2 verification

**Round 2 Verdict: `CLEAR_FOR_SILICON`**

All eight Round 1 P0 findings are closed for the V2.1 unbounded implementation. I found no new P0 introduced by `fa0ccd5`. The certification harness still has material P1 gaps.

## 1. Verification provenance

- **Branch** `feat/minsky-omega-v2.1-unbounded`
- **Verified HEAD** `fa0ccd564b5db6bcd2c5c88d1322e135068a23fc`
- **Parent** `88829d13be4ac65de5c99edede998cbdea815938`
- **Fix diff** [v21_p0_fixes.diff](/tmp/minsky-omega-build/astra-reviews/v21_p0_fixes.diff) matches the committed diff byte for byte using `cmp`.
- **Diff SHA-256** `96a679a9404335f098240cc6288b9b8036c69deb0ee8621b9f56de9cdda5bb82`
- **Live certification script SHA-256** `27ca931f389d967cbbada247630786c4e798c7d85cefae0c856054a5f66563de`

I inspected committed source directly using `git show fa0ccd5:<path>` and cross-checked the live Python dependencies.

## 2. P0 closure verification

| Finding | Verdict | Direct committed evidence |
|---|---|---|
| P0-01 | **CLOSED** | `session.c:1811–1815` emits `ses_error(cmd, ...)` before freeing the request. |
| P0-02 | **CLOSED** | `suffix_batch.h:1537–1540,1603–1607` poisons every mutation path, including zero acceptance and flat mode. Poison clears after successful installation and synchronization. `session.c:1377–1385,1477–1484,1519–1524` handles rollback and promotion failures. RESET remains reachable at `607–630`. |
| P0-03 | **CLOSED** | `suffix_batch.h:942–952` uses `cuMemsetD32Async(..., new_mask, 1u, rt->gc.stream)`. No temporary host source remains. |
| P0-04 | **CLOSED** | `suffix_batch.h:716–725` removes redundant clears. `llb_gemma4.h:392–408` confirms synchronized allocator initialization. |
| P0-05 | **CLOSED** | `suffix_batch.h:706–714` returns immediately for identical valid configurations and destroys captured graphs before replacing allocations. Graph cleanup confirmed at `449–459`. |
| P0-06 | **CLOSED** | `suffix_batch.h:1494–1506` rejects late positive-length unbounded capture when `written[lane] != batch.step`. Zero acceptance uses parent anchors. |
| P0-07 | **CLOSED** | `omega_tx.h:1985–2054,2140–2164` routes allocation, locking, recovery and genesis failures through coordinator cleanup. Partial slot allocation is handled through null-checked cleanup. |
| P0-08 | **CLOSED** | `session.c:1213–1228` validates dimensions and capture bounds before integer conversion. Agency mode and policy guards are present at `1151–1152,1186–1190`. |

**P0 closure count — 8/8. New P0 findings — 0.**

Source references correspond to [session.c](tests/gemma4_minsky_session.c), [suffix_batch.h](host/llb_gemma4_suffix_batch.h), [omega_tx.h](host/llb_omega_tx.h), and [llb_gemma4.h](host/llb_gemma4.h).

## 3. Hardened certification harness

I reviewed the [live certification script](/home/omen/worktrees/minsky-omega-lab/omega/c7_code_arena/certify_v21_unbounded.py) against the [Round 1 findings](/home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/v21_impl_code_audit.md) and [specification §6](/home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/unbounded_swa_ring_spec.md).

| Finding | Round 2 status | Remaining gap |
|---|---|---|
| P1-01 | **PARTIAL** | V2.1 host directory is pinned before import and capacity is checked. The bridge digest is recorded without comparison against an expected digest. `c7_tx_exports.c:216–217` still conflates branch and cumulative history capacity. |
| P1-02 | **PARTIAL** | Exact serial and continuation lengths, copy accounting and graph telemetry improved. Lines `131,197–198,246` still permit shortened abort and transactional horizons. Lines `213–217` supply synthetic successful witness results. |
| P1-03 | **OPEN** | The mandatory silicon matrix remains incomplete. The optional sanitizer invocation also has a deterministic configuration mismatch. |
| P1-04 | **PARTIAL** | Line `207` initializes the coordinator at the session root and next token. `session.c:299–315` still lacks explicit predecessor-position continuity and session-root binding. |

### Three corrections before trusting certification results

**1. Sanitizer smoke configuration is incompatible.**

The script at lines `283–287` specifies `--unbounded-swa 4`. The committed smoke handler requests `B=8` at `session.c:2077–2082`. Geometry validation rejects this at `suffix_batch.h:885–886`.

Use `--unbounded-swa 8` for the existing smoke handler. Add `racecheck` and the remaining required configurations separately.

**2. Advertised horizons remain unenforced.**

The current acceptance predicates permit the following shorter executions.

| Test | Advertised | Minimum currently accepted |
|---|---:|---:|
| Abort | 2,048 steps | 1,025 |
| Transactional winner | 4,096 tokens | 2,048 |
| Transactional physical rows | 16,384 | 8,192 |

These limits follow directly from script lines `129–131,186–198,238–246` and the client's `physical_decode_rows == B * steps` validation at `c6_arena/run.py:253–260`.

**3. PUSH/POP does not establish preservation of `P-W`.**

Script line `107` sends `lazy=False`, while `session.c:994` reads `eager`, defaulting to zero. The subsequent 64-token generation cannot reach the lazy snapshot eviction boundary for `C=2048, W=1024`, as established by `llb_gemma4.h:1519–1537`.

The required eager/lazy 1,100-step test and direct logical KV comparison remain outstanding. The greedy serial oracle also follows `g4_forward_chunk` at `session.c:919`.

## SUMMARY

**`CLEAR_FOR_SILICON`**

- **8/8 P0 findings closed.**
- **0 new P0 findings identified in the fix diff.**
- **P1 certification gaps remain.** Correct the sanitizer configuration and horizon assertions before treating the harness's `ok=true` as certification evidence.
- GPU execution, fault injection and numerical parity remain unverified.

Strictly read-only throughout. No edits, builds or GPU commands issued.
