---
zoom_level: 4
parent: "[[Can the best answers fit the budget]]"
prerequisites:
  - "[[Can the best answers fit the budget]]"
children: []
sources:
  - fresh
takeaway: "A stronger search that started from scratch solved the same test cases with less work."
epistemic_tier: "DEMOTED-KILLED"
---

# When starting from scratch won

Suppose a system discovers reusable bytecode subroutines during an upfront exploration phase and then solves 64 held-out instruction-synthesis tasks quickly. How do you test whether the stored library genuinely earned its keep?

![[When starting from scratch won.svg]]

*Charging upfront discovery alongside evaluation exposes when a clean bidirectional search from scratch reaches the same 64-of-64 finish line in a sixteenth of the total work.*

You compare total end-to-end work—discovery plus application—against a strong algorithm that starts from an empty library on the exact same tasks. In the synthetic C11 instruction-set synthesis benchmark (`test_c7_stage_a.c`), the library-building method solved all 64 held-out tasks while spending 449,535 total work units once its 436,619 upfront discovery units were charged alongside 12,916 evaluation units. An independent zero-library control using bidirectional meet-in-the-middle search with exact verification solved the same 64 of 64 tasks from scratch in 27,783 work units—roughly 16.18 times less aggregate work. A second independent control on 256 symbolic ring-rewriting tasks showed the same inversion: fresh directed search spent 1,136 work units to solve 256 of 256 tasks versus 2,649 units for the inherited library method (and 299 units across 64 out-of-distribution rewrite tasks).

Under the preregistered falsification rule, beating a weak forward-only enumerator was insufficient once a stronger standard search outperformed the learned library. The synthetic discovery-advantage claim was permanently withdrawn (`WITHDRAWN_STRONG_FRESH_CONTROL`) and accepted as withdrawn in independent review.

What survived was strictly the verified 80-byte decoded bytecode execution fixture (40 of 40 replay checks) as deterministic plumbing, not a self-improving discovery result. Even that surrounding Stage A substrate remains a separate engineering track, where independent review noted six structural and cross-language C11-versus-Lean blockers still open before bank certification, showing why strong zero-library baselines must run before any discovery claim ships.

## Evidence

- `fresh` · [stage_a_c11_receipt.json](../../c7_rsi_roof/prototypes/stage_a_c11_receipt.json), [round3_final_signoff.md](../../c7_rsi_roof/astra_reviews/round3_final_signoff.md), [round3_raw_astra.md](../../c7_rsi_roof/astra_reviews/round3_raw_astra.md#L507) ([test_c7_stage_a.c](../../c7_rsi_roof/prototypes/test_c7_stage_a.c#L2998) lines 2998 and 3730)

> **Up** · [[Can the best answers fit the budget]]
> **Prerequisites** · [[Can the best answers fit the budget]]
> **Built From** · [[Can the best answers fit the budget]]
> **Next** · [[Atlas]]
