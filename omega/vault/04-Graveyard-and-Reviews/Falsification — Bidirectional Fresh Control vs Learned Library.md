---
zoom_level: 4
parent: "[[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]"
prerequisites:
  - "[[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]"
children: []
sources:
  - fresh
takeaway: "Charging upfront discovery alongside evaluation proved a zero-library bidirectional meet-in-the-middle solver beat library-amortized synthesis 16.18x (27,783 vs 449,535 work units across 64/64 tasks), forcing permanent withdrawal of the discovery-advantage claim."
epistemic_tier: "DEMOTED-KILLED"
---

# Falsification — Bidirectional Fresh Control vs Learned Library

A recurring methodological trap in recursive self-improvement (RSI) and library-learning benchmarks is measuring only **post-training evaluation cost** against a weak forward-only enumerator while omitting the upfront search work spent discovering the reusable library. Under Minsky-Omega's non-refundable physical compute law, every candidate mechanism must beat a **strong zero-library classical control** on total end-to-end work (`discovery + evaluation`). When that control was applied to the Stage A C11 instruction-set synthesis benchmark (`test_c7_stage_a.c`), the fresh bidirectional control won decisively, forcing permanent withdrawal of the synthetic discovery-advantage claim (`WITHDRAWN_STRONG_FRESH_CONTROL`).

![[Falsification — Bidirectional Fresh Control vs Learned Library.svg]]

*End-to-end work accounting across 64/64 C11 ISA tasks and 256/256 ring-rewrite tasks: charging 436,619 discovery units alongside 12,916 evaluation units (449,535 total) exposes a 16.18x inversion against fresh bidirectional meet-in-the-middle search (27,783 units), leaving only the 80 B decoded bytecode VM as verified plumbing.*

## Mechanism & Formal Model

Consider a discrete synthesis domain of depth $d$ over branching factor $b$ (such as short C11 bitwise/register instruction sequences or algebraic ring rewrites):

- **Naive forward enumeration (weak baseline):** Explores $O(b^d)$ states from scratch, making almost any cached macro library appear dramatically faster at evaluation time.
- **Amortized library synthesis (`C7MB`):** Spends upfront exploration work $W_{\text{disc}}$ extracting recurring subroutines into an 80-byte decoded bytecode bank, then solves $N$ held-out tasks using $W_{\text{eval}}$ search units. Total physical work is $W_{\text{total}} = W_{\text{disc}} + W_{\text{eval}}$.
- **Bidirectional meet-in-the-middle control (strong classical baseline):** Expands forward from the input state to depth $\lfloor d/2 \rfloor$ and backward (or via exact canonical inversion/hash tables) from the target specification to depth $\lceil d/2 \rceil$, reducing complexity from $O(b^d)$ to $O(b^{d/2})$ with **zero library discovery cost** ($W_{\text{disc}} = 0$).

Whenever $W_{\text{MITM}} < W_{\text{disc}} + W_{\text{eval}}$, the learned library has negative net return on compute unless amortized across vastly more tasks or deployed on non-invertible domains where backward expansion is impossible.

## Empirical Measurements & Receipts

C11 ISA figures come from the sealed Pass 4 C11 verification receipt (`stage_a_c11_receipt.json`, schema `c7.stage_a.c11_receipt.v4`), while the companion symbolic ring-rewriting fresh-control rows come from the Astra Round 3 audit (`round3_raw_astra.md#L507`, `round3_final_signoff.md`, which audited Pass 3 and accepted withdrawal of Gate `A11`):

| Benchmark Family (`test_c7_stage_a.c`) | Tasks Solved | Library Method (`C7MB`) Work Breakdown | Strong Fresh Control Work | Fresh Advantage Ratio |
|---|---|---|---|---|
| C11 ISA Synthesis (`L2998, L3730`) | 64 / 64 | **449,535 total** (436,619 discovery + 12,916 eval) | **27,783** (bidirectional MITM) | **16.18× less work** |
| Symbolic Ring Rewriting (in-dist.) | 256 / 256 | **2,649 total** (inherited library) | **1,136** (fresh directed search) | **2.33× less work** |
| Symbolic Ring Rewriting (OOD) | 64 / 64 | — | **299** (fresh directed search) | Fresh control baseline |

Under the frozen Stage A preregistration falsification rule (`R:45, 65`), beating a weak forward-only enumerator was explicitly disqualified once a stronger standard algorithm outperformed the library end-to-end. Gate `A11` was therefore permanently recorded as **`WITHDRAWN_STRONG_FRESH_CONTROL`**, while the 10 deterministic systems gates (`A1`–`A10`: locked C11 ABI, `tmpfs`+`Btrfs` fresh `execv` crash/ABA tests, atomic additive work rollover, lossless DDB compaction, 5-scanner Clang-21/GCC-15/ASan/Valgrind/cppcheck parity, and 22/22 C11-vs-Lean shared-corpus differential parity) passed (`10/10`) strictly as **verified execution plumbing**—preserving the 80-byte decoded bytecode VM (40/40 replay checks) with zero self-improvement claim attached.

## Failure Boundaries & Scope Limits

This falsification generalizes directly to every LLM and agent search benchmark in Minsky-Omega:

1. **Always charge upfront search:** Any library, prompt-tuning, or memory-consolidation loop must book its discovery tokens/wall time into the exact same odometer as its held-out test run.
2. **Always build the strongest classical zero-library control first:** In small discrete synthesis spaces, classical meet-in-the-middle or branch-and-bound dominates neural or library-amortized search; neural search provides positive value only on high-depth, non-invertible, or combinatorially asymmetric domains (such as multi-stage comparator network optimization at $n \ge 8$ or multi-file C systems repair) where exact MITM cannot span the gap.
3. **Separate plumbing from discovery:** Keeping deterministic runtime infrastructure (the 80 B bytecode VM, `LlbOmegaTx`, `LlbWorkMeter`) strictly decoupled from unverified discovery claims prevents false positives from contaminating production code. Note also that independent Round 3 review (`round3_final_signoff.md` §2; `round3_raw_astra.md` §§3–4, 8) flagged six structural and cross-language C11-versus-Lean blockers on Pass 3 prior to Pass 4 remediation (`pass4_remediation_closure`).

## Primary Sources & Evidence

- Sealed Stage A receipt & Astra Round 3 signoff: [`stage_a_c11_receipt.json`](../../c7_rsi_roof/prototypes/stage_a_c11_receipt.json), [`round3_final_signoff.md`](../../c7_rsi_roof/astra_reviews/round3_final_signoff.md), [`round3_raw_astra.md`](../../c7_rsi_roof/astra_reviews/round3_raw_astra.md#L507) ([`test_c7_stage_a.c`](../../c7_rsi_roof/prototypes/test_c7_stage_a.c#L2998))

> **Up** · [[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]
> **Prerequisites** · [[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]
> **Built From** · [[Knuth 0-1 Principle, Kraft-Kelly Scaling and Free Energy]]
> **Next** · [[Minsky-Omega Architecture Atlas]]
