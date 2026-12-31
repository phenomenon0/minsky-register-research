# APPROVED-FOR-GPU

**W1-C @ `c28f959` — zero remaining P0 blockers identified in the live execution paths.**

All **14/14 tests passed** using an in-memory filesystem adaptation. Independent CPU recomputation reproduced both forensic result sections and all trajectory hashes exactly.

No files modified, GPU accessed, or Podman containers launched.

### Native RPC verification

Cross-checked `gemma4_minsky_session.c:218–305,310–316,420–430,452–459,496–510`.

- `GENERATE` accepts Boolean `return_ids` and returns integer `ids[]`, stage counts, Boolean trigger flags, `pos` and `next_token`.
- `PREFILL` accepts nonempty integer ID arrays and advances position by the supplied token count.
- Forced suffix replay correctly inserts `G4_TB_RF_SUFFIX` between generated stages using the same native tokenizer settings (`add_bos=false`, `parse_special=true`). The suffix itself is re-encoded separately because native generated IDs exclude it.

### Nonblocking observations

- `run_w1_aime_live.py:630` can attribute an incumbent reversion to prose fallback when no prose answer exists. This affects attribution only, without changing selection or gate eligibility.
- `run_w1_tb4_smoke.py:1048,1065–1076` retains permissive defaults for incomplete externally supplied rows. The live runner supplies and validates these fields before evaluation. Approval applies to that live path.

## SUMMARY

| Round 1C finding | Round 1D result |
|---|---|
| C2 cohort and resume | **PASS** — official IDs, both dataset digests, model SHA and provenance |
| P1 executable evidence | **PASS** — oversized rejection, complete stream comparison, W1A comparison |
| C3 physical accounting | **PASS** — isolated peaks, native zero preserved, recon COMMIT accounting |
| C4 strict D2 | **PASS** — 7/20, including `git-leak-recovery` |
| C5–C6 continuation | **PASS** — exact generated IDs, suffix boundary, B2 stall disabled, seals |
| TB4 verifier and wall | **PASS** — 232.832 s accepted, 232.846 s rejected, standard configuration enforced |
| Offline W1A lazy SWA | **549.414 MiB** — 576,102,400 bytes independently reproduced |
| Unit suite | **14/14 PASS** |
| **GPU allocation** | **APPROVED-FOR-GPU** |