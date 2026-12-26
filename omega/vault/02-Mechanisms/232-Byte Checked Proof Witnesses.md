---
zoom_level: 2
parent: "[[Transactional Multi-Process Agency]]"
prerequisites:
  - "[[Delimited Continuations and OECP-2 Migration]]"
children:
  - "[[Belnap Four-Valued Lattice, Propagators and CRDTs]]"
sources:
  - proof
  - resume
takeaway: "A 232-byte domain-sealed OECP-2 proof witness transfers machine-checkable lemmas or counterexamples across heterogeneous workers in 11.62 us without migrating KV state."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# 232-Byte Checked Proof Witnesses

Migrating neural KV state across workers (`13.82 MB` even for a 64-token warm delta) couples cooperating agents to identical model weights, quantization contracts, and RoPE geometries, and still fails to establish whether a peer's claimed subgoal solution is mathematically sound. Conversely, passing unverified natural-language summaries or trusting model-authored `print(x)` self-assertions allows hallucinated or crashing tool outputs to corrupt shared search state. Cooperating branches need a proof-carrying wire primitive (Necula 1997) whose verification cost is microseconds on CPU, independent of the proposer's neural cache.

![[232-Byte Checked Proof Witnesses.svg]]

*Exact 232-byte `OECP-2` Opcode 11 wire layout (`[0..231]`), deterministic C11 checker admission gate, and shared subgoal Bellman cost collapse across a three-process obligation DAG.*

## Mechanism & Formal Model

`host/llb_proof_dag.h` models multi-agent decomposition as an explicit acyclic AND/OR **Backward Proof Obligation DAG** $G = (V, E)$, where cycle insertion (`u -> ... -> u`) is rejected eagerly (`LLB_PDAG_ERR_CYCLE`). Each open goal $g \in V$ carries direct solving cost $c_{\text{direct}}(g)$ and optional decomposition rules $r \in \mathcal{R}(g)$ with child subgoals $S_r \subseteq V$ and synthesis overhead $c_{\text{synth}}(r)$. Tree-unshared Bellman derivation cost satisfies:

$$C_{\text{tree}}(g) = \min\!\left(c_{\text{direct}}(g),\; \min_{r \in \mathcal{R}(g)} \left[c_{\text{synth}}(r) + \sum_{h \in S_r} C_{\text{tree}}(h)\right]\right)$$

Because diamond subgoals shared across multiple parents only need to be proved once, `llb_pdag_min_shared_work()` solves the exact deduplicated set-cover DAG objective over active subgoal subsets via branch-and-bound, returning explicit termination status `LLB_PDAG_COST_OPTIMAL`, `LLB_PDAG_COST_INFEASIBLE`, or `LLB_PDAG_COST_BOUND_EXHAUSTED` (preventing node-cap truncation from masquerading as an optimal plan). When a subgoal discharges, $O(|V| + |E|)$ monotonic ready-queue propagation updates ancestor availability with zero GPU FLOPs.

Cross-process lemma transfer uses `OECP-2` `opcode = 11` (`OECP2_OP_PROOF_WITNESS`) with a fixed $168 + n$ byte layout (`232 B` for the standard $n = 64\text{ B}$ certificate, `LLB_PWIT_DEFAULT_WIRE_BYTES`):

| Byte Range | Size | Wire Field | Cryptographic / Semantic Role |
|---|---:|---|---|
| `[0..31]` | `32 B` | `Oecp2Header` | `"ECP2"`, `version = 2`, `opcode = 11`, `request_id`, `payload_bytes = 200`, `epoch` |
| `[32..63]` | `32 B` | `goal_cid` | Domain-separated SHA-256 of canonical obligation specification (`oecp2.proof_goal.*`) |
| `[64..95]` | `32 B` | `world_cid` | Pinned immutable workspace Merkle root (`oecp2.world_snapshot.v1` / `WSTM_MERKLE_V2`) |
| `[96..127]` | `32 B` | `checker_cid` | `(checker_kind, schema_version, tag)` digest (`oecp2.proof_checker.v1`) |
| `[128..167]` | `40 B` | `LlbEvidenceEvent` | Little-endian `(claim_id, witness_id, premise_mask, world_id, kind, weight_q16)` |
| `[168..215]` | `48 B` | `witness_body` | Algebraic recurrence vector, patch digest, polynomial point, or comparator-network mask tuple |
| `[216..231]` | `16 B` | `seal128` | Truncated 128-bit SHA-256(`"LLB-PWIT-SEAL-v1"` $\|$ `wire[0..215]`) integrity seal |

On receipt, `llb_pwit_verify_and_ingest()` enforces four sequential gates before mutating the C11 `LlbEvidenceStore`: (1) header and `seal128` verification over `wire[0..215]`; (2) strict `(goal_cid, world_cid, world_epoch)` partition lookup (`oecp2.proof_goal.network.v2` hashes full comparator byte arrays `comps_ij[0..2*n_comps-1]` so distinct networks cannot alias); (3) deterministic C11 checker execution $\operatorname{Check}(g, W, C, w) = 1$ using checked 128-bit `__int128` arithmetic (`LLB_CHK_ERR_OVERFLOW` on overflow); and (4) sparse-safe lowest-unused `witness_id` reservation (`c11_evidence_bridge.py:174-201`) across five checker families: `LLB_CHK_RECURRENCE_CERT (1)`, `LLB_CHK_PATCH_BUILD_TEST (2)`, `LLB_CHK_COUNTEREXAMPLE_REFUTE (3)`, `LLB_CHK_NETWORK_CORRECT (4)`, and `LLB_CHK_NETWORK_COUNTEREXAMPLE (5)`.

## Empirical Measurements & Receipts

Verified across three forked OS processes (`coordinator`, `proposer`, `refuter`) with distinct `model_cid` digests over `AF_UNIX` `SOCK_STREAM` (`w3_proof_witnesses_receipt.json`, `98/98` C11 checks + `16/16` Python `ctypes` bridge checks, `0` ASan/UBSan/Valgrind errors; `d38dadd1:omega/w3_proof_witnesses/llb_proof_dag.h`, `829267eb:host/llb_proof_dag.h`):

Across 1,000 live `AF_UNIX` round-trips (`1,003` cross-model transfers), 232 B witness ingestion measured **11.62 µs median** (`min = 9.16 µs`, `p95 = 14.62 µs`, `p99 = 22.94 µs`, `mean = 12.33 µs`). Against the latest `13,822,036 B` warm 64-token KV migration (`w1_continuation_oecp2_receipt.json`), the wire payload is **59,577.74× smaller** (`59,568.88×` vs. the earlier `13,819,980 B` warm baseline, and `1,085,117.98×` vs. `251,747,372 B` cold folded KV).

On the diamond obligation benchmark, tree cost `9,200` collapsed to exact shared cost `5,200` before lemma arrival and `1,200` after; on the 17-goal counterexample, a 4,096-node budget correctly reported `LLB_PDAG_COST_BOUND_EXHAUSTED` (`upper_bound = 7,200`) while unconstrained solve certified `LLB_PDAG_COST_OPTIMAL` at `5,200`. In the 3-process society run, refuting conjecture `777` raised remaining cost from `1,700` to `6,500`; importing two checked Worker B witnesses reduced remaining work to `1,500` (`76.92%` saved) and `300` (**95.3846% cumulative work saved**).

Exhaustive single-bit flipping across all $232 \times 8 = 1{,}856$ wire bits achieved **1,856/1,856 fail-closed rejections** (`0` store mutations), and **105/105** fake `print(x)` self-assertion probes (`100` batch + `5` live socket) plus piecewise wrong-oracle patch `9999` vs. `1337` were rejected (`0` false `VERIFIED_SUPPORT`). In live RTX 3090 `C6-ARENA` (`raw_t_arm2_omega.json`), `sort_n8` accepted `14` live 232 B network witnesses into `libllb_evidence` in `4.11 ms` total verification time.

## Failure Boundaries & Scope Limits

1. **Conclusion transfer, not continuation state:** As audited in `round4_final_signoff.md` (§6), the `59,577.74×` ratio compares message sizes for *different* operations. A 232 B witness discharges a logical obligation inside `LlbProofDag`; it cannot resume autoregressive token generation without the recipient already holding its own prefix KV cache and matching `(goal_cid, world_cid, world_epoch)` registration.
2. **Full communication accounting:** In the historical seven-stage demo (`w4_unified_e2e_receipt.json`), routine witness traffic was `3 × 232 = 696 B`, while Worker 1 separately transmitted `4,743,168 B` of deferred GDN recurrent log over its worker socket.
3. **Cryptographic threat model:** `seal128` is an unkeyed 128-bit domain-separated SHA-256 transport integrity check (not an asymmetric signature); untrusted peers are constrained because the receiver independently re-executes the pinned deterministic C11 checker `Check(...)` rather than trusting the sender's seal.

## Primary Sources & Evidence

- **Classical foundations:** G. C. Necula, *Proof-Carrying Code* (POPL 1997); R. Bellman, *Dynamic Programming* (1957); A. Radul and G. J. Sussman, *The Art of the Propagator* (MIT CSAIL TR-2009-002) — [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§3.1).
- **Receipts & implementation:** [`w3_proof_witnesses_receipt.json`](../../receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json), [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md) (§6), [`raw_t_arm2_omega.json`](../../receipts/c6-arena/mini-canary/raw_t_arm2_omega.json) (`d38dadd1:omega/w3_proof_witnesses/llb_proof_dag.h`, `282288d2:host/llb_proof_dag.h`).

## Zoom in

- [[Belnap Four-Valued Lattice, Propagators and CRDTs]]

> **Up** · [[Transactional Multi-Process Agency]]
>
> **Prerequisites** · [[Delimited Continuations and OECP-2 Migration]]
>
> **Built From** · [[Belnap Four-Valued Lattice, Propagators and CRDTs]]
>
> **Next** · [[Belnap Four-Valued Lattice, Propagators and CRDTs]]
