# HOLD_FIX_FIRST

Inspected the full `git diff 646d4d6` and surrounding runtime invariants. Found reproducible correctness defects despite the passing CPU suites.

### P0 — Unsafe test-directory cleanup

**`tests/test_omega_tx_e2e.c:2693–2695`** — Unchecked `snprintf` truncation can turn the generated scratch path into the supplied `--tmp-root` itself. The subsequent recursive deletion targets that path. Confirmed with a 511-byte base string. Downstream path-construction failures also continue through nonfatal `TX_CHECK`.

**Fix:** Reject oversized paths before cleanup, use `mkdtemp`, and return immediately on child-path construction failure.

### P1 — Failed continuation diverges from uninterrupted execution

**`tests/gemma4_minsky_session.c:1325–1327,1408–1432`** — The meter charges immediately, but session counters update only after a successful chunk. Automatic rollback also omits rejected-row and rollback accounting.

CPU probe with mocked CUDA operations, `B=3`, injected logits failure at step 514:

| Execution | Meter | Physical | Rejected | Rollbacks |
|---|---:|---:|---:|---:|
| Uninterrupted | 1542 | 0 | 0 | 0 |
| Split at 512 | 1542 | 1536 | 0 | 0 |

**Fix:** Account charged work consistently on error, classify the entire aborted batch as rejected, and record exactly one successful rollback.

### P1 — False-positive loop retirement

**`tests/gemma4_minsky_session.c:133–149`** — Blank and whitespace-only lines preserve `consec`. Three `=======` lines, one blank line, then three more incorrectly return `loop_marker`. Reproduced against the actual detector.

**Fix:** Break the consecutive run whenever `b == a`. Add blank-line and whitespace-separated negative controls. Rule 2 passed the tested boundary controls.

### P1 — Pre-apply expiry mutates the supposedly untouched workspace

**`host/llb_omega_tx.h:3277–3279,3592–3594`** → **`host/llb_world_stm.h:2241–2244,1221–1223`**

An already-expired transaction executes full journal restoration despite never applying writes. Existing regular files are replaced through atomic copy and rename, changing inode identity and potentially losing other metadata. Suite 6B checks contents only.

**Fix:** Separate prepared-only cancellation from rollback after application begins. Durably retire the unapplied journal without reinstalling preimages.

### P1 — Deadline and receipt semantics are incomplete

**`host/llb_omega_tx.h:3399–3425,3568–3569,3622–3627`**

- The deadline is a pre-link admission check. Delayed `link()` or directory `fsync()` can still produce a late successful commit.
- Post-decision errors discard already-observed timestamps.
- Failed pre-link `unlink(tmp_cpath)` is ignored, potentially blocking subsequent same-epoch publication through `O_EXCL`.
- **`tests/test_omega_tx_e2e.c:2573–2577`** claims a directory-fsync deadline assertion that it never evaluates.

**Fix:** Explicitly report late committed outcomes, preserve timestamps immediately after each successful milestone, check temporary-file cleanup, and add delayed-link/fsync controls. Never UNDO after successful publication.

## SUMMARY

Successful split execution matched uninterrupted execution in CPU probes covering RNG, token tapes, monitor EMA, cross-chunk stops, router capture, padding and EOG. No yielded-specific transactional verification bypass, double-free, or missing nested-command guard was found.

**Hold silicon certification until the findings above are resolved.** Actual CUDA ring and graph parity remain unverified. I ran in-memory Clang/LLVM probes with mocked device and filesystem operations. Sandbox approval failed for saving the standalone receipt. The worktree remains unchanged.