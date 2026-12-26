---
zoom_level: 3
parent: "[[232-Byte Checked Proof Witnesses]]"
prerequisites:
  - "[[232-Byte Checked Proof Witnesses]]"
children: []
sources:
  - classics
  - proof-witnesses
  - continuation-core
takeaway: "Modeling multi-agent evidence as a state-based CvRDT over Belnap's four-valued information lattice guarantees order-independent Strong Eventual Consistency while isolating tool execution crashes from mathematical refutations."
epistemic_tier: "THEORY-SOURCE"
---

# Belnap Four-Valued Lattice, Propagators and CRDTs

When concurrent reasoning workers evaluate candidate hypotheses asynchronously across separate OS processes or GPUs, last-writer-wins shared memory and naive Boolean flags fail in two ways. First, out-of-order network arrival causes transient divergence when one worker reports heuristic support for a claim while another delivers a formal counterexample. Second, conflating an interpreter syntax error or timeout with mathematical falsification causes crashed verification scripts to overwrite valid symbolic consensus—the exact failure mode that erased four solved AIME 2025 problems (`AIME2025-15, 16, 20, 25`) in the December 21 `Arm 3B` baseline.

![[Belnap Four-Valued Lattice, Propagators and CRDTs.svg]]

*Belnap's four-valued information Hasse diamond joins support and refutation bitsets monotonically while routing execution errors to an orthogonal side channel and pruning nogood premise supersets.*

## Mechanism & Formal Model

Minsky-Omega grounds its distributed evidence plane in three classical algebraic structures implemented directly in pure C11 (`282288d2:host/llb_continuation.h:805-1190` and `host/llb_proof_dag.h:388-520`):

1. **Belnap's Four-Valued Information Lattice $\mathbf{FOUR}_2$ (Belnap 1977):** Rather than ordering truth values only along $F \le_t T$, Belnap's bilattice orders epistemic states by *information content* $\sqsubseteq_k$ across pairs $(S \neq \emptyset,\; R \neq \emptyset) \in \{0, 1\}^2$:
   - `LLB_BELNAP_UNKNOWN = 0` ($\bot_k = (0, 0)$: neither supported nor refuted)
   - `LLB_BELNAP_SUPPORTED = 1` ($(1, 0)$: non-empty active `support_set`, empty `refute_set`)
   - `LLB_BELNAP_REFUTED = 2` ($(0, 1)$: empty `support_set`, non-empty `refute_set`)
   - `LLB_BELNAP_CONFLICTED = 3` ($\top_k = (1, 1)$: both `support_set` and `refute_set` non-empty)
   In `llb_belnap_join(a, b)` (`llb_continuation.h:879-881`), the knowledge join $a \sqcup_k b$ reduces to a single branchless bitwise OR `(a | b) & 3u`, which is associative, commutative, and idempotent ($a \sqcup_k a = a$).
2. **Orthogonal Isolation of Tool Execution Failures:** `LlbEvidenceKind` separates `LLB_EV_CANDIDATE_SUPPORT (1)`, `LLB_EV_VERIFIED_SUPPORT (2)`, `LLB_EV_MATH_REFUTATION (3)`, and `LLB_EV_EXEC_ERROR (4)`. During `LlbClaimCell` projection (`llb_continuation.h:965-985`), `LLB_EV_EXEC_ERROR` updates `exec_error_set` and `exec_error_count` exclusively, leaving `support_set` and `refute_set` untouched (`0` refutation power). Only checked counterexamples produced by deterministic C11 verifiers (`LLB_CHK_COUNTEREXAMPLE_REFUTE = 3u` or `LLB_CHK_NETWORK_COUNTEREXAMPLE = 5u`) enter `refute_set`.
3. **Propagator Cells, State-Based CvRDT Normal Form & DDB Antichain (Stallman & Sussman 1977; Radul & Sussman 2009; Shapiro et al. 2011):** Each `LlbEvidenceEvent` (`40 B` canonical OECP-2 wire encoding inside the `232 B` `OECP-2` opcode-11 proof witness envelope: `32 B` `Oecp2Header` + `96 B` `(goal_cid, world_cid, checker_cid)` + `40 B` `LlbEvidenceEvent` + `48 B` witness body + `16 B` truncated SHA-256 seal) carries a 64-bit assumption bitmask `uint64_t premise_mask`. `LlbEvidenceStore` maintains a canonical state-based Convergent Replicated Data Type (CvRDT) over $(A, \mathcal{G})$:
   - `atoms[256]` is sorted and deduplicated under total lexicographic order `llb_ev_atom_cmp`;
   - `nogoods[64]` stores inconsistent premise masks $\mathcal{G}$ in minimal sorted antichain normal form under bitwise subset inclusion ($g_1 \subseteq g_2 \iff (g_1 \mathbin{\&} g_2) == g_1$):

$$\operatorname{Join}\big((A_1, \mathcal{G}_1),\; (A_2, \mathcal{G}_2)\big) = \Big(A_1 \cup A_2,\; \min_{\subseteq}(\mathcal{G}_1 \cup \mathcal{G}_2)\Big)$$

Any atom whose `premise_mask` is a superset of any $g \in \mathcal{G}$ (`(ev->premise_mask & g) == g`) is deterministically deactivated (`invalidated_count++`) while preserving sibling continuations whose premise masks are disjoint from $g$. Coupling this store with first-class multi-shot delimited continuations (`shift`/`reset`, Danvy & Filinski 1990; `sizeof(LlbContinuation) == 128` B with generation-checked 8-byte `LlbRef {slot, generation}`, `10,000` stale-reference ABA probes with `0` dangling hits in `llb_continuation.h:188-312`) enables non-chronological Dependency-Directed Backtracking via `llb_ev_find_valid_ancestor()` without destroying independent intermediate work.

## Empirical Measurements & Receipts

Multi-process Linux and sanitizer batteries (`w1_continuation_oecp2_receipt.json` and `w3_proof_witnesses_receipt.json`, Clang 21 ASan+UBSan+LSan, GCC 15.2.1 `-Werror`, Valgrind `0` leaks) verify algebraic convergence, cross-process `AF_UNIX` witness latency, and DAG work pruning:

| Verification Dimension | Measured Outcome | Source Receipt |
|---|---|---|
| CvRDT permutation invariance (`64` mixed events × `100` random permutations) | `100/100` (`100.0%`) bit-identical `LlbEvidenceStore` memory | `w1_continuation_oecp2_receipt.json` |
| `LLB_EV_EXEC_ERROR` isolation & sibling DDB survival | `exec_error_never_refutes_incumbent = true`; sibling preserved | `w1_continuation_oecp2_receipt.json` |
| `232 B` `OECP-2` witness wire ratio vs warm KV delta (`13,822,036 B` latest / `13,819,980 B` W3) | `59,577.74×` (`59,568.88×` vs earlier W3 denominator; `1,085,117.98×` vs `251.75 MB` cold KV) | `w3_proof_witnesses_receipt.json`, `round4_final_signoff.md` |
| 3-process heterogeneous `AF_UNIX SOCK_STREAM` witness transfer (`1,000` trials) | `p50 = 11.62 µs`, `p95 = 14.62 µs`, `p99 = 22.94 µs` (`1,003` valid) | `w3_proof_witnesses_receipt.json` |
| Single-bit wire corruption & fake `print(x)` self-assertion controls | `1,856/1,856` (`100%`) bit-flips & `105/105` fake prints rejected (`0` store mutation) | `w3_proof_witnesses_receipt.json` |
| Backward `LlbProofDag` lemma sharing (`6,500` cost post-refutation) | `6,500 -> 1,500` (`76.92%` saved, 1 lemma) -> `300` (`95.38%` saved, 2 lemmas) | `w3_proof_witnesses_receipt.json` |

Note the epistemic scope distinction on the `59,577.74×` (`59,568.88×` earlier denominator) ratio: a `232 B` witness transfers a machine-checkable theorem or counterexample across heterogeneous models without importing hidden states, rather than serializing neural KV continuation context.

## Failure Boundaries & Scope Limits

1. **Bounded-capacity pairwise non-associativity:** Under finite static arrays (`LLB_EV_MAX_ATOMS = 256`, `LLB_EV_MAX_CLAIMS = 64`, `LLB_EV_MAX_NOGOODS = 64`), an intermediate pairwise join $\mathcal{G}_1 \cup \mathcal{G}_2$ can transiently exceed `64` maximal antichain elements before a third peer's smaller nogood $g_3 \subset g_i$ collapses the antichain below `64`. Pairwise `llb_ev_merge()` fails closed with `LLB_CONT_ERR_CAPACITY` (zero destination mutation), requiring $N$-way batch minimization via `llb_ev_merge_batch()` (`llb_continuation.h:854-863`).
2. **Branch-and-bound DAG node cap:** On Astra's 17-goal counterexample DAG, capping `LlbProofDag` search at `4,096` nodes stops at upper bound `7,200` and must explicitly report `LLB_PDAG_COST_BOUND_EXHAUSTED` rather than `LLB_PDAG_COST_OPTIMAL` (exact optimum `5,200`).
3. **Formal proof gap:** Per `lean_coverage_review.md` §4, `llb_continuation.h` and `llb_proof_dag.h` currently have `ZERO` Lean 4 theorems establishing Belnap CvRDT convergence or `omega_evidence_ingest_authorized`.

## Primary Sources & Evidence

- Belnap (1977), Stallman & Sussman (1977), Radul & Sussman (2009), Shapiro et al. (2011) synthesis: [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§2.3, §3.1, §3.3)
- Belnap CvRDT & OECP-2 multi-process receipt: [`w1_continuation_oecp2_receipt.json`](../../receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json) (`282288d2:host/llb_continuation.h`)
- 232-byte proof witness & `LlbProofDag` receipt: [`w3_proof_witnesses_receipt.json`](../../receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json) (`282288d2:host/llb_proof_dag.h`)
- Formal verification audit: [`lean_coverage_review.md`](../../astra_reviews/lean_coverage_review.md) (§4, §5.4)

> **Up** · [[232-Byte Checked Proof Witnesses]]
> **Prerequisites** · [[232-Byte Checked Proof Witnesses]]
> **Built From** · [[232-Byte Checked Proof Witnesses]]
> **Next** · [[Optimistic Filesystem STM]]
