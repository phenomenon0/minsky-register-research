---
id: c7-l1-killed-myths
title: "The Twenty Killed Myths (Via Negativa)"
level: 1
parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"
children: []
related:
  - "[[02_Verification_Bottleneck]]"
  - "[[10_Specialist_From_Docs]]"
  - "[[12_Specialist_From_Verified_Traces]]"
  - "[[15_Six_Seals_Single_Materializer]]"
sources:
  - "[[24_Lineage_Frontier_Specialists_TTT]]"
  - "[[25_Lineage_Frontier_RSI_AntiCollapse]]"
things:
  - "specs/MINSKY_C7_MASTER_BLUEPRINT.md"
  - "astra_reviews/round0_summary.md"
  - "astra_reviews/round1_summary.md"
epistemic_tag: RECORDED-RECEIPT
tags:
  - c7/level-1
  - c7/via-negativa
---

# The Twenty Killed Myths (Via Negativa)

Durable systems architecture starts by permanently banning seductive shortcuts that break under formal proof, crash injection, or multi-document interference.

**Zoom Navigation:** `Parent: [[00_MOC_Minsky_Ceiling_7_Roof]]` · `Children: none` · `Related: [[02_Verification_Bottleneck]], [[10_Specialist_From_Docs]], [[12_Specialist_From_Verified_Traces]], [[15_Six_Seals_Single_Materializer]]`.

```text
KILLED MYTH (BANNED)                      REQUIRED REPLACEMENT
------------------------------------      ---------------------------------------
1. Universal non-Goodhartable RSI    ==>  Bounded K_g over frozen workload P
2. Expanding 6 seals -> 9 seals      ==>  Bind closure inside existing 6 seals
3. Overloading rec.problem_cid       ==>  Keep problem_cid solely for LlbProofDag
4. Universal Doc-to-LoRA > KV        ==>  Exact N_eff(N,m)*D > H break-even gate
5. Naive multi-doc LoRA stacking     ==>  KV / Cartridges++ or Latent Merger
6. KV_NEUTRAL_T0_BIAS on trunk       ==>  b_f is CAUSAL; only 4L borrower is 0-KV
7. Hot W += BA trunk swaps in V1     ==>  Immutable W_0 + epoch-boundary overlays
8. Unanchored nightly OPSD / SDPO    ==>  Belnap + RLVR direction anchor (RLSD)
9. Self-authorizing LLM verifiers    ==>  Frozen L1/L2 TCB + anchored holdouts
10. Refunding rolled-back branch cost ==> Atomic additive work ledger (0 refunds)
```

## Full 20-Item Delete List (Grouped by Failure Class)

- **ABI & Transaction Bloat (1–4):** No `6→9` seal expansion, no mutating any of the 8 locked Omega ABIs, no overloading `problem_cid`, no mutable certification registries outside `A_0`.
- **Specialist & Weight Hype (5–11):** No universal Doc-to-LoRA replacement of KV caches (`2611.30825`), no naive multi-doc hypernet weight stacking (`2611.33048`), no claiming `W_0` immutability alone guarantees zero behavioral forgetting, no `KV_NEUTRAL_T0_BIAS` mislabeling, no hot `W ± BA` rounding drift, no hot trunk swaps in V1, no live 26B QLoRA training on 24 GB RTX 3090 (`20,722 MiB` fragile peak).
- **RSI & Anti-Collapse Traps (12–17):** No self-authorizing verifiers (`2610.11464`), no unanchored nightly `OPSD`/`SDPO` (`2610.18613`), no self-graded experience stores (`Echo Gap`, `2608.00017`), no memoryless local self-play (`2611.40652`), no unverified lemma libraries (`LEGO-Prover`, `2504.03048`), no cost refunds on rollback.
- **Premature Scope Claims (18–20):** No `10K` predeployment claims, no `2B` zero-trivia claims, and no keeping synthetic discovery gate `A11` after a stronger fresh control beat it (`WITHDRAWN_STRONG_FRESH_CONTROL`).

## Sources → Ideas → Mechanisms → Things

| Stage | Grounding |
|---|---|
| **Sources** | `[[24_Lineage_Frontier_Specialists_TTT]]` (`2611.30825`, `2611.33048`, `2610.18613`), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (`2504.03048`, `2608.00017`, `2610.11464`). |
| **Ideas** | Explicitly encode banned design shortcuts so later iterations cannot reintroduce falsified assumptions. |
| **Mechanisms** | Locked 8-ABI assertions, `7×6` effect matrix, `A_0`-anchored registry, and `A11` withdrawal. |
| **Things** | `specs/MINSKY_C7_MASTER_BLUEPRINT.md` (§3.2), `astra_reviews/round0_summary.md`, `astra_reviews/round1_summary.md`. |
