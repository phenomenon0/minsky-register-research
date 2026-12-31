# HOLD_FIX_FIRST

Re-audited the full `git diff 646d4d6`. **Three findings are closed. One P0 and one P1 remain partially open.**

| Finding | Verdict | Independent verification |
|---|---|---|
| P0 — Scratch-directory cleanup | **OPEN** | Child-path failure still reaches cleanup |
| P1 — Mid-batch accounting | **CLOSED** | 245 paired CPU comparisons passed |
| P1 — Loop retirement | **CLOSED** | 243 detector checks passed |
| P1 — Pre-apply expiry | **CLOSED** | No UNDO before application, verified with mocked filesystem operations |
| P1 — Deadline receipts | **PARTIAL** | Timestamp and lateness logic passes. Cleanup gap remains |

### P0 — Child-path failure still continues

[tests/test_omega_tx_e2e.c:230–236](tests/test_omega_tx_e2e.c#L230)

`TX_CHECK` records failure but continues execution. A 493-byte base produces a 504-byte temporary root. Appending `/w4_base` exceeds the 512-byte buffer, leaving `base_d` uninitialized before `llb_wstm_rm_rf(base_d)`.

Confirmed with an instrumented cleanup stub. The 514-byte rejection works correctly.

**Minimal fix:** Preflight sufficient path capacity before running any suite and return immediately on every failed child-path construction. Apply Suite 6's guard consistently.

### P1 — Incomplete temporary-commit cleanup

[host/llb_omega_tx.h:3387–3391](host/llb_omega_tx.h#L3387)

The deadline and failed-link branches correctly check `unlink`. The write, file-fsync and close failure branches still ignore its result.

Injected combined I/O and unlink failures produced:

- `LLB_TX_ERR_IO`
- `in_doubt = 0`
- Temporary commit retained
- Same-epoch retry failed through `O_EXCL`

This behavior also exists in `646d4d6`. It remains an incomplete closure of the original finding.

**Minimal fix:** Centralize checked pre-decision temporary-file removal, fence cleanup failures with `in_doubt`, and avoid retrying a failed `close`.

### Confirmed accounting repair

Replayed the original three-lane step-514 logits failure using mocked CUDA operations.

| Execution | Meter | Physical | Rejected | Rollbacks |
|---|---:|---:|---:|---:|
| Uninterrupted | 1,542 | 1,542 | 1,542 | 1 |
| Split at 512 | 1,542 | 1,542 | 1,542 | 1 |

Both restored the saved root state. Late-fsync-only and post-decision receipt preservation controls also passed.

## SUMMARY

**HOLD_FIX_FIRST.** Close the two remaining paths before silicon certification.

`git diff --check` passed. Both compilers passed the session frame gate. The E2E and umbrella translation units reproduced identical pre-existing oversized-frame diagnostics on base and candidate.

Sandbox approval failed for scratch writes, so I used in-memory Clang/LLVM probes and could not independently rerun the full filesystem, sanitizer or Valgrind suites. The worktree remains unchanged.