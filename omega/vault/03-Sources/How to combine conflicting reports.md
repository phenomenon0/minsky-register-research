---
zoom_level: 3
parent: "[[Send a checked result to another worker]]"
prerequisites:
  - "[[Send a checked result to another worker]]"
children: []
sources:
  - logic
  - proof
  - demo
takeaway: "Recording support and objections separately keeps a conflict visible whichever report arrives first."
epistemic_tier: "THEORY-SOURCE"
---

# How to combine conflicting reports

Suppose Worker A verifies support for an answer, Worker B discovers a counterexample to a related conjecture, and Worker C's helper script exits with a syntax error — and those three messages arrive in different orders across peers. If a shared table stores one mutable status per claim, the last packet overwrites earlier evidence, and a crashed tool can erase a valid solution.

![[How to combine conflicting reports.svg]]

*Two independent stamp arms mark support and refutation separately on each claim card, keeping disputed claim 777 visibly conflicted while a guard rail deflects tool execution errors away from refutation.*

## Worked example

Combining Belnap's four-valued logic with Radul and Sussman's propagator join-semilattices and Shapiro's state-based CvRDTs, `LlbEvidenceStore` gives every claim two grow-only sets `(support_set, refute_set)` merged by set union. Two independent presence bits produce 2 × 2 = 4 states: `UNKNOWN` (0, 0), `SUPPORTED` (1, 0), `REFUTED` (0, 1), and `CONFLICTED` (1, 1).

Because set union is associative, commutative, and idempotent, replaying 64 support, refutation, and error events across 100 random arrival permutations produced 100 of 100 bit-identical final stores and winner selections. Crucially, `LLB_EV_EXEC_ERROR` is separated from `LLB_EV_MATH_REFUTATION`: a crashed script or timeout never enters `refute_set` against an incumbent answer, preventing the earlier AIME failure mode where nonzero Python exits overwrote four sound symbolic answers. In the seven-stage integration test, a counterexample moved conjecture 777 into `CONFLICTED` and recorded premise nogood `0x1` while preserving independent sibling premise `0x2`, allowing adjudication to exclude 777 and select verified claim 1337.

## Where it breaks

Monotonic set union gives lock-free convergence for evidence, not for mutable files or world epochs: publishing a workspace change still requires conflict-rejecting optimistic transactions (`PUBLISH_IF_CURRENT` and `WorldSTM`). Furthermore, the lattice is only as trustworthy as its admission gate — without deterministic checker validation (105 of 105 fake `print(x)` self-assertions blocked), bogus claims could pollute `support_set` permanently.

## Evidence

- Propagator, Belnap, and transactional theory: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§§3.1–3.3) and [`frontier_arxiv_twitter.md`](../../dossiers/frontier_arxiv_twitter.md) (§5.2)
- Permutation invariance and multi-process adjudication receipts: [`w1_continuation_oecp2_receipt.json`](../../receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json), [`w3_proof_witnesses_receipt.json`](../../receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json), and [`w4_unified_e2e_receipt.json`](../../receipts/w4-unified-engine/w4_unified_e2e_receipt.json)

> **Up** · [[Send a checked result to another worker]]
> **Prerequisites** · [[Send a checked result to another worker]]
> **Built From** · [[Send a checked result to another worker]]
> **Next** · [[Keep file edits private until they agree]]
