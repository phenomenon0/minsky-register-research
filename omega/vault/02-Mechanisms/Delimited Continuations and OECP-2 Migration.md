---
zoom_level: 2
parent: "[[Transactional Multi-Process Agency]]"
prerequisites:
  - "[[Transactional Multi-Process Agency]]"
children: []
sources:
  - resume
  - demo
takeaway: "A 128-byte generation-guarded continuation decouples multi-shot branch state from an 80-byte external work meter and migrates across processes via OECP-2 Merkle set-difference."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Delimited Continuations and OECP-2 Migration

Multi-branch inference runtimes routinely conflate three distinct state lifetimes: mutable call-stack frames (`PUSH`/`POP`), physical resource consumption (burned GPU decode rows and wall-clock time), and transferable key-value cache pages. Representing speculative search as an in-place LIFO stack prevents non-chronological Dependency-Directed Backtracking (Stallman and Sussman 1977), exposes slot indices to ABA reuse bugs when branches abort, and creates an off-by-one boundary ambiguity during cross-process migration unless the descriptor separates tokens already projected into KV storage from the sampled lookahead token still awaiting its forward pass.

![[Delimited Continuations and OECP-2 Migration.svg]]

*Memory layout of the 128-byte `LlbContinuation` isolated from the 80-byte monotonic `LlbWorkMeter`, paired with `OECP-2` Merkle set-difference migration pulling 9 delta objects (13.82 MB) over a shared 4,096-token prefix.*

## Mechanism & Formal Model

Following Danvy and Filinski's delimited continuations (`shift`/`reset`, 1990) and Driscoll, Sarnak, Sleator, and Tarjan's path-copying persistent data structures (1989), `host/llb_continuation.h` collapses stack frames, forked branches, and migratable checkpoints into one immutable value addressed by an 8-byte generation-checked handle `LlbRef { uint32_t slot; uint32_t generation; }`. Reclaiming a pool slot increments `generation` monotonically ($\ge 1$), turning dangling handles into deterministic `LLB_CONT_ERR_STALE_GEN` errors in $O(1)$ time without garbage-collection pauses.

The compile-time-verified 128-byte `LlbContinuation` (`_Static_assert(sizeof(LlbContinuation) == 128)`) partitions into twelve 8-byte `LlbRef` subsystem pointers (`96 B`: `parent`, `kv`, `recurrent`, `tokens`, `program`, `vm`, `controller`, `anchor`, `policy`, `workspace`, `evidence`, `numeric_contract`), three 64-bit cursors (`24 B`: `logical_pos`, `commit_epoch`, `rng_counter`), and an 8-byte boundary tail (`int32_t next_token`, `uint32_t flags`). Storing `next_token` explicitly resolves the resume boundary invariant: tokens $[0, \text{logical\_pos})$ are already materialized in KV/recurrent storage, whereas `next_token` is the exact input token for the next forward step. Five algebraic primitives govern slot state transitions: `llb_fork`, `llb_reserve` (issuing a monotonic `write_ticket` into a private `LlbWrite` staging buffer), `llb_publish`, `llb_abort`, and `llb_resume` (which pins the target ancestor *before* unpinning the active slot so resuming an ownerless DDB ancestor never self-reclaims). Legacy LIFO `PUSH`, `POP`, and `COMMIT` reduce to thin macros over `LlbLifoStack`.

Crucially, physical cost lives outside `LlbContinuation` in an 80-byte `LlbWorkMeter` (`10 × uint64_t`: `gpu_prefill_tokens`, `gpu_decode_tokens`, `draft_tokens`, `tool_calls`, `wall_ns`, `bytes_copied`, `rollbacks_recorded`, plus three hard caps) updated with saturating 64-bit addition. Rolling back or dropping a continuation cannot decrement `LlbWorkMeter`.

For cross-process transfer, `host/llb_oecp2.h` serializes state into explicit little-endian wire frames with zero ABI padding, anchored by length-delimited domain-separated FIPS 180-4 SHA-256 content identifiers:

$$\operatorname{CID}(d, P) = \operatorname{SHA256}\!\left(\texttt{"LLB-OECP2-CID-v1"} \,\|\, \operatorname{u32_{le}}(|d|) \,\|\, d \,\|\, \operatorname{u64_{le}}(|P|) \,\|\, P\right)$$

Every frame begins with a 32-byte `Oecp2Header` (`magic = "ECP2"`, `version = 2`, `opcode`, `request_id`, `payload_bytes`, `epoch`). A continuation serializes as a 408-byte `LlbContinuationManifest` (`12 × 32 B` root CIDs plus 24 B cursor tail), referencing 120-byte `LlbPageDescriptor` nodes and a 1,120-byte `LlbKvSemanticContract`. For Gemma-4 26B (`5` global layers `[5, 11, 17, 23, 29]`, `kv_heads = 2`, `head_dim = 512`, `25` SWA layers with window $W = 1{,}024$, `kv_heads = 8`, `head_dim = 256`), the contract binds exact `k_eq_v_scalar_folded` `attn_k_norm` scalars $c_\ell$ and active NeoX RoPE pairs $[0, 64)$, cutting global payload bytes by exactly 50%:

$$B_{\text{global}}^{\text{folded}}(T) = 5 \times 2 \times 512 \times 2\text{ B} \times T = 10{,}240\,T\text{ B} \quad \text{vs.} \quad 20{,}480\,T\text{ B (dual KV)}$$

Over the 10-opcode `OECP-2` state machine (`HELLO`, `CAPABILITIES`, `OFFER_MANIFEST`, `WANT_OBJECTS`, `OBJECT`, `SEAL`, `RESUME`, `VERIFY_PREFIX`, `PUBLISH_IF_CURRENT`, `RELEASE`), a warm peer holding prefix set $\mathcal{H}_{\text{local}}$ requests only $\Delta = \mathcal{M}_{\text{child}} \setminus \mathcal{H}_{\text{local}}$, reducing wire complexity from $O(T_{\text{prefix}} + D)$ to $O(D)$. Bulk `/dev/shm` mode (`OECP2_CAP_SHM_ZEROCOPY`) copies shared-memory pages into private destination buffers *before* SHA-256 verification to defeat concurrent shared-memory TOCTOU mutation.

## Empirical Measurements & Receipts

All invariants were verified across two forked Linux processes communicating over `AF_UNIX` `SOCK_STREAM` sockets (`w1_continuation_oecp2_receipt.json`, `23,977/23,977` checks passed; `f90969ed:host/llb_continuation.h`, `8cc5f3bc:host/llb_oecp2.h:315-610`):

Across 10,000 adversarial slot recycle probes, `LlbRef` recorded `0` ABA dangling-reference hits, and `LlbWorkMeter` retained 100% of aborted branch charges across rollbacks (for example, `840` total tokens including `544` from aborted Worker 3 in `w4_unified_e2e_receipt.json`).

At 4,096 cold context (`256` global 16-token pages + `64` live SWA pages), dual KV required `293,601,280 B` payload (`293,692,468 B` wire, `911.742 ms`), whereas scalar-folded KV transmitted `251,658,240 B` payload (`251,749,428 B` wire, `769.456 ms`) — an exact `50.00%` global KV cut (`83,886,080 -> 41,943,040 B`) and `14.29%` full live cache cut. Forking a 64-token child (`logical_pos = 4,160`) atop a warm 4,096-token worker pulled `9` missing objects (`13,762,560 B` payload, `13,822,036 B` `AF_UNIX` wire) versus `252,403,884 B` cold-equivalent wire — a **94.5238% wire reduction** at **41.838 ms** median wall latency (`[44.900, 41.344, 42.149, 41.838, 41.730] ms`) with bit-exact SHA-256 reconstruction (`9e81902a...`), while POSIX `/dev/shm` mode reduced socket control traffic to `42,980 B` (`13,779,200 B` mapped payload, `43.077 ms`).

All 30 single-bit flips across payloads, manifests, and numeric contracts were rejected (`100%`), and 10 of 10 concurrent `PUBLISH_IF_CURRENT` writer races admitted exactly 1 winner while aborting the stale sibling and recording a DDB nogood.

## Failure Boundaries & Scope Limits

1. **Pointer-only handle semantics:** `LlbContinuation` (`128 B`) and `LlbContinuationManifest` (`408 B`) do not compress underlying activations; if referenced CAS objects have been evicted and no peer holds them, `SEAL` fails closed with `OECP2_ERR_MISSING_OBJECT`.
2. **Strict numeric-contract coupling:** Cross-architecture resume requires byte-identical `LlbKvSemanticContract` digests (`1,120 B`, including exact IEEE-754 `c_l` scalars and RoPE frequency weights computed via libm-free `oecp2_pow_pos_f64`); heterogeneous model weights cannot share KV pages and must communicate via [[232-Byte Checked Proof Witnesses]] instead.
3. **Host-memory benchmark scope:** The `41.838 ms` warm migration measurement exercises real multi-process Linux sockets and SHA-256 verification over host RAM pages (`0` GPU calls); PCIe DMA upload into GPU HBM and subsequent live token decoding were not timed inside `w1_continuation_oecp2_receipt.json` (and the `logical_pos = 48`, `next_token = 1337` resume in `w4_unified_e2e_receipt.json` used synthetic harness tensors).

## Primary Sources & Evidence

- **Classical foundations:** O. Danvy and A. Filinski, *Abstracting Control* (LFP 1990); J. R. Driscoll, N. Sarnak, D. D. Sleator, and R. E. Tarjan, *Making Data Structures Persistent* (JCSS 1989); R. C. Merkle, *A Digital Signature Based on a Conventional Encryption Function* (CRYPTO 1987); R. M. Stallman and G. J. Sussman, *Forward Reasoning and Dependency-Directed Backtracking* (AIJ 1977) — synthesized in [`classics_minsky_feynman_math.md`](../../dossiers/classics_minsky_feynman_math.md) (§§3.1–3.3).
- **Receipts & implementation:** [`w1_continuation_oecp2_receipt.json`](../../receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json), [`w4_unified_e2e_receipt.json`](../../receipts/w4-unified-engine/w4_unified_e2e_receipt.json), and [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md) (`f90969ed:host/llb_continuation.h`, `8cc5f3bc:host/llb_oecp2.h`).

> **Up** · [[Transactional Multi-Process Agency]]
>
> **Prerequisites** · [[Transactional Multi-Process Agency]]
>
> **Built From** · [[Transactional Multi-Process Agency]]
>
> **Next** · [[232-Byte Checked Proof Witnesses]]
