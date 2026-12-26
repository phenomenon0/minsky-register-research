---
zoom_level: 0
parent: null
prerequisites: []
children:
  - "[[Share the start of eight drafts]]"
  - "[[Keep a safe way back]]"
  - "[[Publish changes from one worker]]"
  - "[[Get different drafts from one prompt]]"
sources:
  - law
  - demo
  - build
  - tree
  - tx
  - flat
takeaway: "A branch can try a change while the last accepted state stays available for recovery."
epistemic_tier: "THEORY-SOURCE"
---

# Atlas

If a parallel worker loses a speculative search round, what must survive and what must never leak into the accepted state? When multiple workers propose code edits, token drafts, and recurrent memory updates from one shared starting point, discarding a losing draft requires preserving the prior accepted checkpoint intact while still charging every rejected token to the physical compute budget.

![[Atlas.svg]]

*A locked accepted ledger remains untouched at lower left while a losing 544-token speculative draft is discarded without splicing into the winner, even as the mechanical work odometer advances to 840 total tokens.*

## Worked example

In the seven-stage multi-process integration run (`w4_unified_e2e_receipt.json`), three forked workers proposed competing continuations. The work meter (`LlbWorkMeter`) charged 840 GPU tokens across the round, retaining 544 tokens spent by an aborted worker (`work_meter_aborted_worker3_tokens_retained = 544`) alongside 296 tokens from surviving paths. Yet passing 92 checks in that early harness hid a deeper flaw: Worker 2 published its winning filesystem patch while importing aborted Worker 1's recurrent update log (`test_minsky_omega_v1_e2e.c:951-980`). The hardened Linux transaction coordinator (`host/llb_omega_tx.h` at `282288d2`) seals all six resource kinds to one owning branch handle, rejecting cross-worker state splicing across 293 Clang checks and 44 process-kill recovery runs.

## Where it breaks

Sound components and fast batch kernels do not automatically yield a winning end-to-end solver. In the live three-task comparator-network mini-canary on RTX 3090 (`raw_t_arm0_flat.json`), the flat solver hit its 128-token length limit on 32 of 32 attempts per task across `sort_n8`, `median_n9`, and `extrema_n10` (96 of 96 unterminated proposals, 0 successful parses; raw flat text was not retained, so verbose prose remains a plausible hypothesis). In the parallel eight-lane diagnostic (`raw_t_arm1_bon.json`), only 1 of 96 attempts parsed (`sort_n8`, round 2, lane 6), and that network failed Knuth 0-1 verification. Separately, the repaired speculative tree probe (`w2_3_retree_exact_rtx3090_receipt.json`) verified 512 of 512 exact tokens across 28 distinct two-token suffix pairs, whereas integrated session promotion smoke (`unit2c_smoke_batch_rtx3090_receipt.json`) still awaits clean end-to-end promotion closure. Superior solver performance under matched budgets remains an open empirical question.

## Four reading paths

### Executive tour (15 minutes)

[[Atlas]] → [[Share the start of eight drafts]] → [[Keep a safe way back]] → [[Publish changes from one worker]] → [[Get different drafts from one prompt]]

**Exit question.** Which results could you responsibly quote to someone deciding whether the whole solver is ready?

### Silicon kernel deep-dive (36 minutes)

[[Atlas]] → [[Share the start of eight drafts]] → [[Fit drafts into unused cache slots]] → [[Turn the query and leave the keys still]] → [[Why moving text differs from deleting it]] → [[Check that a probe leaves the draft intact]] → [[Spend more bits on recent tokens]] → [[When compression changes predictions]] → [[Keep a safe way back]] → [[Replay only the accepted steps]] → [[What a checkpoint must remember]] → [[Why the team stopped reversing updates]]

**Exit question.** Which writes disappeared, which allocations remained, and which measurements used different workloads?

### Distributed and transactional systems (21 minutes)

[[Atlas]] → [[Publish changes from one worker]] → [[Resume at the first unread token]] → [[Send a checked result to another worker]] → [[How to combine conflicting reports]] → [[Keep file edits private until they agree]] → [[Recover a decision after a crash]]

**Exit question.** When can another worker rely on the published result after the publishing process dies?

### Society of Mind and sources (24 minutes)

[[Atlas]] → [[Get different drafts from one prompt]] → [[Compare solvers on equal budgets]] → [[How a reminder can guide a choice]] → [[When a fresh start throws away good work]] → [[Can the best answers fit the budget]] → [[When every flat proposal hit the limit]] → [[When starting from scratch won]]

**Exit question.** What distinguishes a different answer, a complete proposal, and a verified improvement?

## Evidence

- System architecture and ledger: [`MINSKY_OMEGA_ARCHITECTURE.md`](../../MINSKY_OMEGA_ARCHITECTURE.md), [`AUTORESEARCH_LEDGER.md`](../../AUTORESEARCH_LEDGER.md), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md)
- Unified umbrella build: [`v1_unified_integration_receipt.json`](../../receipts/v1-unified/v1_unified_integration_receipt.json) (`8cc5f3bc:host/llb_minsky_omega.h`)
- Early seven-stage demo and repaired Linux transaction coordinator: [`w4_unified_e2e_receipt.json`](../../receipts/w4-unified-engine/w4_unified_e2e_receipt.json) (`3db3b607`), [`c6_tx_receipt.json`](../../receipts/c6-tx/c6_tx_receipt.json) (`282288d2:host/llb_omega_tx.h`), [`c6_round2e_micro_stamp.md`](../../astra_reviews/c6_round2e_micro_stamp.md)
- Repaired speculative tree probe: [`w2_3_retree_exact_rtx3090_receipt.json`](../../receipts/c6-silicon/w2-3-retree/w2_3_retree_exact_rtx3090_receipt.json) (`793ba6ce:tests/gemma4_retree_bench.c`)
- Live mini-canary diagnostics: [`raw_t_arm0_flat.json`](../../receipts/c6-arena/mini-canary/raw_t_arm0_flat.json), [`raw_t_arm1_bon.json`](../../receipts/c6-arena/mini-canary/raw_t_arm1_bon.json), [`burst_c6_2b.log`](../../receipts/c6-arena/mini-canary/burst_c6_2b.log)

## Zoom in

- [[Share the start of eight drafts]]
- [[Keep a safe way back]]
- [[Publish changes from one worker]]
- [[Get different drafts from one prompt]]

> **Up** · Vault root
> **Prerequisites** · Start here
> **Built From** · [[Share the start of eight drafts]], [[Publish changes from one worker]]
> **Next** · [[Share the start of eight drafts]]
