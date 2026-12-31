# ASTRA CEILING 6.0 — Socratic Pass 1

**Architectural verdict — APPROVE the three-track build. HOLD production certification and any claim of superior research capability until the corresponding experiments pass.**

The most important change is to make a verified state transition the unit of progress. A branch earns publication by establishing a checked improvement over its parent. Every resource associated with that improvement must survive publication and recovery together.

I recommend one primary research arena today. **Verified comparator-network optimization, with independently checked counterexamples and executable C11 export.** It combines the strongest properties of Arenas B and D, has a complete mathematical correctness oracle, and admits genuinely incremental improvements within the available suffix-batch geometry.

I independently checked the feasibility of all 20 proposed optimization targets using exhaustive CPU evaluation. I also exercised the actual `v2core.py` calibration interface and measured local Lean verification latency.

No files were modified. No GPU calls or GPU locks were made. The proposed C11 transaction declarations and suffix repair below passed in-memory GCC and Clang C11 syntax checks. They have not been integrated or executed as Ceiling 6.0.

---

## 0. Evidence baseline and corrections

I inspected the clean integration tree at `8cc5f3bc4249d59f618c7488b86f66095a531e8f`, both requested historical Git objects, the current architecture and ledger, the supplied silicon receipts, both TB20 reports, and the house verdict documents.

The architecture and ledger have been amended since Round 4. Their current versions explicitly acknowledge several of the original qualifications.

| Artifact | SHA-256 prefix or Git commit |
|---|---|
| [Round 4 certification](/home/omen/worktrees/minsky-omega-lab/omega/astra_reviews/round4_final_signoff.md) | `7ffd13355479` |
| [Current architecture](/home/omen/worktrees/minsky-omega-lab/omega/MINSKY_OMEGA_ARCHITECTURE.md) | `3f63a3d92a5c` |
| [Current ledger](/home/omen/worktrees/minsky-omega-lab/omega/AUTORESEARCH_LEDGER.md) | `5b64a9ff9b30` |
| [Master umbrella](host/llb_minsky_omega.h) | `8cc5f3bc` |
| W4 integration fixture | `3db3b6075de9d835e84890b6ae7d870a5af7182f` |
| C11 evidence bridge | `d38dadd1e102a9144a269cada7b75c25f80d2bfc` |
| [v2core.py](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/tools/v2core.py) | `284d86f3f56b` |

### Six findings that affect the blueprint

| Finding | Consequence for Ceiling 6.0 |
|---|---|
| W4 contains **two** resource-splicing paths | Reject foreign GDN logs and foreign filesystem transactions. |
| Existing OECP-2 publication authenticates a branch evidence delta separately from its merged store | Persist both CIDs and make their relationship explicit. |
| `g4_suffix_promote_lane()` promotes the common batch step count | An early-stopped lane requires special handling. Otherwise padding becomes committed history. |
| `g4_suffix_abort()` restores position but leaves hidden-state scratch overwritten | Preserve the parent anchor and sampling state explicitly. |
| `g4_suffix_step()` produces greedy IDs and top-two statistics | Stochastic Best-of-N requires full logits or an additional sampling kernel. Its cost must enter the experiment. |
| Both `/tmp` and `/dev/shm` are tmpfs on this machine | They can establish process-crash recovery. Persistent storage is necessary for restart durability across power loss. |

The last point comes from the current `df -Th` inspection. `/var/tmp` is Btrfs on this host. Keep compilation in `/tmp` under the house rules and place persistent recovery fixtures on Btrfs.

---

# TRACK 1 — C6-TX

## 1. The fundamental publication error

**What establishes that the winning trajectory produced the recurrent state being committed?**

Nothing in the present publication interface establishes that fact.

At `3db3b607:omega/w4_unified/llb_minsky_omega_v1.h:253–319`, the publisher independently accepts:

- A reservation.
- An accepted token count.
- A winning next token.
- An arbitrary `LlbGdnDeferredLog*`.
- An expected GDN epoch.
- A second accepted-prefix count.

A caller can assemble these arguments from unrelated workers.

The historical integration test does exactly that.

| Historical test location | Behavior |
|---|---|
| `test_minsky_omega_v1_e2e.c:455–489` | Worker 1 constructs and sends the GDN innovations. |
| `:639–653` | Coordinator reconstructs the log and assigns epoch 101. |
| `:952–964` | Worker 1 is aborted. Worker 2 publishes using the reconstructed log. |
| `:974–981` | The purported corruption test flips the expected state. |
| `:987–997` | A newly reserved continuation has its filesystem transaction replaced by the older `txn_doc_w1`. |
| `:1140–1173` | Migration constructs another manifest at position 48 and hashes only 4,096 bytes of recurrent state. |

The last issue is independently consequential. A transaction cannot certify a 50,331,648-byte recurrent state using a digest of its first 4,096 bytes.

### Decision

**Eliminate the public API that accepts independently selected publication resources.**

The coordinator creates the transaction. Workers receive capabilities for their assigned resources. Publication accepts one transaction handle. The coordinator derives the entire committed state from that handle.

---

## 2. Exact C11 transaction representation

**New master file:** `host/llb_omega_tx.h`

Preserve the existing ABIs.

| Existing type | Size | Source |
|---|---:|---|
| `LlbRef` | 8 B | `llb_continuation.h:48–51` |
| `LlbContinuation` | 128 B | `llb_continuation.h:73–93` |
| `LlbKvView` | 320 B | `llb_kv_view.h:61–72` |
| `LlbFrontier` | 88 B | `llb_kv_view.h:84–91` |
| `LlbExecPlan` | 408 B | `llb_kv_view.h:93–96` |
| OECP-2 continuation manifest | 408 B wire | `llb_oecp2.h:441–461` |
| `LlbMonitor` | 72 B | `llb_minsky_omega.h:65–75` |

Branch ownership belongs in the new transaction layer. There is no reason to enlarge every existing continuation or GPU descriptor.

### Proposed private representation

The following declarations passed both compiler syntax checks against the pinned umbrella.

```c
#include <llb_minsky_omega.h>

typedef enum {
  TX_FREE, TX_OPEN, TX_FROZEN, TX_PREPARED, TX_APPLYING,
  TX_DECIDED, TX_READY, TX_ABORTED, TX_RECOVERING
} TxState;

typedef struct {
  LlbCid tx_id, branch_id, parent_cont_cid, base_world_cid;
  uint64_t world_epoch, generation;
  uint32_t worker, lane;
} TxOwner;

typedef struct {
  TxOwner owner;
  uint32_t accepted_prefix;
  LlbCid tape_cid;
} TxKey;

typedef struct {
  TxKey key;
  uint32_t kind;
  uint64_t length;
  LlbCid payload_cid, seal;
} TxSeal;

typedef struct {
  LlbCid boot_id;
  uint64_t generation;
  uint32_t slot;
} TxHandle;

typedef struct LlbOmegaTx {
  TxState state;
  TxKey key;

  LlbRef parent, child;
  LlbWrite write;
  LlbExecPlan plan;
  LlbWorldTxn world;

  LlbGdnDeferredConfig cfg;
  LlbGdnDeferredLog log;

  LlbEvidenceStore delta, next;
  LlbContinuationManifest manifest;

  TxSeal cont_s, plan_s, kv_s, gdn_s, world_s, ev_s;

  LlbCid prev_commit, problem, registry, new_world, next_ev;
  LlbCid plan_trace, kv_root, gdn_base, log_prefix;
  LlbCid gdn_after, manifest_cid;

  uint64_t premise_mask, batch_gen;
  uint32_t backend, recorded, capacity;
  int kv_fd, log_fd, branch_fd;
} LlbOmegaTx;
```

Keep this definition private to the coordinator implementation through an implementation guard. External callers see the opaque type and `TxHandle`.

Allocate transaction slots on the heap. `LlbWorldTxn` already contains bounded arrays of 256 reads and 256 writes. Replicating the complete transaction on every worker stack or sending the native structure over a socket would be wasteful.

### Public interface

```c
int llb_omega_tx_begin(
    LlbOmegaCoordinator *c,
    const LlbOmegaBranchSpec *spec,
    TxHandle *out);

int llb_omega_tx_freeze(
    LlbOmegaCoordinator *c,
    TxHandle h,
    uint32_t accepted_prefix);

int llb_omega_tx_prepare(
    LlbOmegaCoordinator *c,
    TxHandle h);

int llb_omega_tx_publish(
    LlbOmegaCoordinator *c,
    TxHandle h,
    LlbOmegaReceipt *out);

int llb_omega_tx_abort(
    LlbOmegaCoordinator *c,
    TxHandle h);

int llb_omega_tx_recover(
    LlbOmegaCoordinator *c);
```

`publish()` receives no GDN pointer, world transaction, next-token override, evidence pointer, lane override, or second prefix length.

The accepted prefix becomes immutable at `freeze()`.

### Ownership protocol

Use the existing domain-separated SHA-256 implementation in `llb_oecp2.h:235–306`.

Define canonical little-endian encodings using the existing OECP-2 integer helpers. Never hash native C structure padding, pointer addresses, file-descriptor integers, or uninitialized capacity.

```text
tx_id =
    H("omega.tx.v1",
      coordinator_boot_nonce, persistent_sequence)

branch_id =
    H("omega.branch.v1",
      tx_id, parent_cont_cid, base_world_cid,
      world_epoch, worker, lane, generation)

tape_cid =
    H("omega.accepted_tape.v1",
      parent_token_prefix, accepted_prefix, accepted_token_ids)

resource_seal =
    H("omega.resource.v1",
      canonical_TxKey, resource_kind,
      payload_length, payload_cid)
```

The complete tuple is authoritative. The human-readable worker number is insufficient.

There are two distinct protections here.

1. **Generation-checked ownership.** Bind each resource at allocation to its owning transaction and expected producer. Workers cannot submit a replacement pointer, pathname, or arbitrary file descriptor.
2. **Content integrity.** Recompute resource digests from immutable bytes at prepare and recovery.

An unkeyed hash alone cannot authenticate a worker that is allowed to rewrite both its payload and its ownership label. The coordinator must retain the original ownership record outside worker-controlled memory.

For genuinely untrusted producers, the coordinator must independently reproduce or verify the resource computation. Branch seals establish provenance under the coordinator's allocation and process-isolation contract.

### Per-resource obligations

| Resource | Required binding before prepare |
|---|---|
| Continuation | Exact parent manifest CID, valid parent and child generations, current `LlbWrite.ticket`, reservation extent and immutable lineage. |
| Execution plan | Canonical plan digest, lane, root position, frontier positions, causal masks, numerical contract and batch generation. |
| KV | Allocator-owned lane and permitted physical slots, GPU completion fence, accepted page descriptors and page-content digests. |
| GDN | Exact owner, starting recurrent-state CID, configuration, recorded length, accepted innovation prefix, resulting full-state digest. |
| WorldSTM | Coordinator-owned branch directory and transaction ID, original epoch and root, canonical typed read/write sets, staged contents and resultant workspace Merkle root. |
| Evidence | Problem CID, goal, checker, world partition, witness registry, premises, checked delta and merged evidence root. |

For the execution plan, `llb_exec_plan_validate()` at `llb_kv_view.h:191–197` establishes structural validity. Add transaction-specific checks that the rows actually belong to the reserved lane and write extent.

The frontier holds at most eight rows. A 128-token suffix therefore needs a digest of the sequence of execution plans or an equivalent deterministic plan generator and trace. A single final 408-byte descriptor cannot establish the preceding 127 steps.

---

## 3. One prefix across heterogeneous backbones

A necessary correction to the proposed universal architecture is that Gemma and Qwen have different recurrent-state requirements.

[llb_qwen_gdn_deferred.h](host/llb_qwen_gdn_deferred.h) declares:

```c
#define LLB_GDN_DEF_Q35_LAYERS    24u
#define LLB_GDN_DEF_Q35_K_HEADS   16u
#define LLB_GDN_DEF_Q35_V_HEADS   32u
#define LLB_GDN_DEF_Q35_HEAD_DIM  128u
#define LLB_GDN_DEF_MAX_M         8u
```

| Execution profile | Accepted prefix contract |
|---|---|
| Gemma suffix | `r ≤ generated_depth`, with the GDN component explicitly absent under a canonical backend-specific empty root. |
| Qwen deferred | `r ≤ recorded_m ≤ max_m ≤ 8` for one innovation log. Include convolution history in full-session recovery. |
| W4 cross-resource fixture | Exercise both KV and recurrent participants with one common `r`, initially `M=8, r=5`. |

Do not manufacture a Qwen recurrent state during Gemma arena execution.

For a future Qwen transaction accepting more than eight tokens, concatenate consecutively authenticated innovation segments. Each segment must name the immediately preceding recurrent root. Defer that extension today.

The required equation is

\[
p_{\mathrm{child}}=p_{\mathrm{parent}}+r.
\]

The new KV extent, committed token tape, and any active recurrent innovation extent must describe that same transition.

The `next_token` must be derived from the recorded boundary output, with the correct RNG counter. A prediction for an unconsumed token cannot become an additional committed KV row.

An acceptance of zero tokens is a branch abort in this first implementation. World-only administrative transactions should have a separate explicit operation if later required.

---

## 4. Evidence authority and bridge integration

There is an important distinction in the current OECP-2 implementation.

- `llb_oecp2.h:2313–2326` checks `manifest.evidence_root` against the branch evidence delta.
- `:2352–2388` constructs a merged evidence store.
- `:2417–2435` installs the merged evidence CID as current authority.

Consequently, Ceiling 6.0 should persist both `delta_evidence_cid` and `merged_evidence_cid`.

Preserve the existing manifest wire semantics for compatibility. The coordinator commit record binds the delta, previous store and merged result.

### Bridge requirements

At `d38dadd1:omega/w3_proof_witnesses/c11_evidence_bridge.py`:

- Lines 161–234 implement the sparse-safe canonical witness registry.
- Lines 264–296 build and load the shared library.
- Lines 467–504 allocate the authoritative C11 store.
- Lines 552–643 distinguish raw ingestion from checked recurrence ingestion.
- Lines 689–777 validate registry compatibility and merge stores.
- Lines 809 onward expose C11 winner selection.

There are three required amendments.

**First, remove the second header authority.** The bridge build presently supplies `-I{THIS_DIR}`, and `llb_evidence_exports.c:19` includes a sibling header by quoted name. An additional master include directory alone will not override that sibling.

Change the export compilation unit to use:

```c
#include <llb_minsky_omega.h>
```

Build it with the master host directory as its engine include root. Key the `.so` cache by the relevant source and header digests. Verify the actual loaded library digest before creating stores.

Replace the duplicate evidence-CID implementation in `llb_evidence_exports.c:118–149` with a wrapper around the master's `llb_compute_evidence_store_cid()`.

**Second, persist the registry.** Python's shared registry is process-local. Record its bijection and reserved raw IDs as a canonical object. Restore it before accepting new evidence.

The existing C11 limits in `llb_continuation.h:845–848` are:

| Capacity | Limit |
|---|---:|
| Evidence atoms | 256 |
| Claims | 64 |
| Nogoods | 64 |
| Witness identifiers | 64 |

Never recycle a live witness bit across branches or use modulo allocation.

Use goal- and candidate-scoped evidence partitions for the arena. Persist references to earlier checked partitions through the proof DAG. Do not accumulate the whole experiment in one 64-witness store.

**Third, prevent premature authority mutation.** The current stale-world path in `llb_oecp2.h:2330–2350` can update nogoods and the evidence root independently.

For transactional execution, stage newly checked nogoods and counterexamples privately. Include them in a subsequent authorized commit. A failed transaction must leave the previously published evidence root unchanged.

Candidate support alone is insufficient for acceptance. `llb_ev_select_winner()` accepts a supported claim without independently requiring a verified witness. The arena's publication predicate must additionally require verified support, the correct checker and no active refutation.

---

## 5. Crash-recoverable publication

### 5.1 The existing durability defect

The current [WorldSTM implementation](host/llb_world_stm.h) contains useful recovery machinery. Its remaining gaps are precise.

| Location | Required modification |
|---|---|
| `:331–350` | Synchronize the parent directory after creating each missing path component. |
| `:1043–1053` | Validate state length, version and integrity. Distinguish absent state from unreadable or corrupt state. |
| `:1056–1145` | Synchronize parent directories after rollback deletes and directory removals. Propagate unexpected resolution failures. |
| `:1148–1205` | Give coordinated recovery priority over standalone journal recovery. |
| `:1241–1277` | Preserve an existing validated world epoch and counters on initialization. |
| `:1742–1744` | Consider both epoch and CID when establishing the fast path. |
| `:1804–1894` | Durably prepare the journal directory, preimages and journal record. |
| `:1980–2006` | Separate filesystem application from the global commit decision and journal retirement. |

The current `is_fast` check compares only the world CID. A workspace can return to identical file content at a later epoch. That is an ABA case, and a stale neural continuation cannot use the shortcut.

### 5.2 Monotonic initialization

Split initialization into path setup, explicit genesis creation, and reopening.

```text
open with existing state
    acquire raw world.lock
    locate coordinator decision and pending journal
    recover the indicated generation
    validate all persisted roots
    preserve world_epoch and counters
    release

create a genuinely new workspace
    acquire raw world.lock
    establish absence of prior authoritative state
    compute initial world Merkle root
    initialize epoch 1 exactly once
    persist genesis
    release

missing state for an existing workspace
    recover from an authenticated coordinator record
    otherwise refuse service
```

Reject `UINT64_MAX` epoch advancement. Fail closed on malformed state, mismatched roots or ambiguous journal ownership.

Do not silently reinterpret a missing or corrupt state file as a new workspace.

### 5.3 Single authoritative coordinator record

Use an immutable commit chain under the WorldSTM metadata directory.

```text
meta/
    world.lock
    world_state.bin
    commits/
        00000000000000000001.commit
        00000000000000000002.commit
    objects/
        <content-cid>
    prepared/
        <tx-id>/
            prepare.bin
            undo/
            redo/
            journal.bin
```

`world_state.bin` becomes a reconstructible participant cache in coordinated mode. The immutable coordinator decision determines its correct contents.

Each commit record contains the following canonical fields.

| Group | Payload |
|---|---|
| Record | Magic, version, encoded length, previous commit CID, record digest. |
| Ownership | Transaction CID, branch CID, parent continuation CID, generation, worker and lane. |
| World | Previous epoch, next epoch, base world CID, new world CID, read/write-set CID, undo and redo manifest CIDs. |
| Neural | Model, tokenizer, numerical contract, backend, execution trace, previous KV root, accepted KV root, tape CID, accepted prefix, position, boundary next token and RNG counter. |
| Recurrent | Previous state digest, accepted innovation-log CID, resulting recurrent digest and convolution-state root where applicable. |
| Continuation | Exact serialized continuation manifest and manifest CID. |
| Evidence | Problem, premise, registry, previous evidence, checked delta, merged evidence and proof-root CIDs. |

Encode integers explicitly. Use the existing 408-byte manifest serializer and `llb_manifest_compute_cid()`. Bind premises using `llb_bind_manifest_premises()`.

Persist sufficient content for reconstruction. Hashes alone cannot recreate the lost state after the process dies.

For W4, persist the initial recurrent checkpoint plus accepted innovation segments. For live Gemma, persist accepted KV page deltas or a fully specified replay recipe, including the original numerical route, agency policies, batch geometry and branch inputs. Validate reconstructed roots before exposing the result.

A replay recipe that cannot reproduce the required state digest is a recovery failure.

### 5.4 State machine

| State | Permitted transition | Invariant |
|---|---|---|
| `FREE` | `OPEN` | New slot generation and coordinator-issued owner. |
| `OPEN` | `FROZEN` or `ABORTED` | Workers can mutate only private resources. |
| `FROZEN` | `PREPARED` or `ABORTED` | Prefix, ownership and payloads are immutable. |
| `PREPARED` | `APPLYING` or `ABORTED` | All recovery material is durable. |
| `APPLYING` | `DECIDED` or rollback | Reader exclusion is held. Filesystem changes remain recoverable. |
| `DECIDED` | `READY` or `RECOVERING` | The durable commit exists. Rollforward is mandatory. |
| `READY` | Retirement | One complete published generation is visible. |
| `ABORTED` | Retirement | No authoritative resource changed. |
| `RECOVERING` | `READY` or fail closed | No externally visible partial generation. |

### 5.5 Phase one — prepare

Under the coordinator's exclusive publication gate and raw WorldSTM lock:

1. Resolve the exact transaction handle and verify every resource owner.
2. Recheck active parent, epoch, base world CID and reservation ticket.
3. Validate all execution plans, accepted slots, recorded tokens and GPU fences.
4. Revalidate the typed read/write sets and immutable staged workspace.
5. Compute the expected post-commit workspace Merkle root.
6. Verify the GDN innovation prefix against its starting state and compute the resulting full-state digest.
7. Independently verify witness frames, merge evidence into private storage and derive the next manifest.
8. Reserve all capacity needed for installation, including continuation slots, evidence capacity and durable objects.
9. Persist immutable redo objects, undo preimages, journal and `prepare.bin`.
10. Require every participant to vote prepared before entering `APPLYING`.

Prepare may use a private CPU verification buffer or streaming state-digest computation. Charge its actual storage separately from the existing deferred GPU memory result.

The current GDN memory result is:

\[
7(592{,}896)+3{,}145{,}728+5{,}505{,}024
=12{,}801{,}024\text{ bytes}.
\]

That is 12.208 MiB of existing recovery allocation. The numeric comment `12,801,280` in the header is inconsistent with the formula. Preserve the computed value.

### 5.6 Phase two — decide and install

Keep the exclusive gate held.

1. Apply the verified filesystem write set using the existing anchored operations.
2. Synchronize every affected directory and recompute the actual Merkle root.
3. Compare it with the prepared target root.
4. Write the coordinator commit record to a temporary file, synchronize it, and close it successfully.
5. Atomically rename it into the unused `commits/<next_epoch>.commit` location.
6. Synchronize the `commits/` directory.
7. Install `world_state.bin` from the durable decision.
8. Materialize the accepted recurrent prefix, KV promotion and continuation into private installation state.
9. Install the verified evidence store and registry.
10. Compare every resulting resource root with the decision.
11. Expose one complete generation and acknowledge the publisher.
12. Retire the obsolete preparation journal.

**The coordinator commit record is the only decision point.**

Before that decision, failure requires undo. After that decision, failure requires redo.

Do not call the present `llb_wstm_validate_and_commit()` unchanged inside this sequence. It independently increments the epoch, retires the journal and releases the lock.

Factor its current implementation into internal locked operations for validation, journal preparation, application, restoration and retirement. Preserve the standalone wrapper for its existing tests.

### 5.7 Exact directory durability ordering

Linux requires directory synchronization to establish durability of directory-entry changes. Atomic rename and durable persistence are separate properties. [Linux fsync(2)](https://man7.org/linux/man-pages/man2/fsync.2.html) · [Linux rename(2)](https://man7.org/linux/man-pages/man2/rename.2.html)

| Operation | Required ordering |
|---|---|
| Create metadata or journal directory | `mkdirat`, open directory, synchronize its parent. |
| Create regular undo/redo object | Write fully, set final mode, synchronize file, close, rename, synchronize containing directory. |
| Create hardlink or symlink preimage | Establish the entry, synchronize its directory, ensure referenced contents are immutable and durable. |
| Activate journal | Persist all preimages first, synchronize the journal directory, atomically install journal metadata, synchronize its parent. |
| Create nested workspace directory | Synchronize each newly modified parent before relying on descendants. |
| Apply file replacement | Synchronize new contents before rename, then synchronize the target parent. |
| Apply deletion | `unlinkat` followed by parent `fsync`. |
| Roll back file | Copy from an intact preimage using temporary file, synchronization and rename. Preserve the original undo material. |
| Roll back creation | Delete the created entry and synchronize its parent. |
| Roll back directory | Remove deepest-first and synchronize its parent after each removal. |
| Retire journal | Atomically detach the completed journal, synchronize the metadata parent, then reclaim detached contents with checked directory synchronization. |

An unexpected synchronization failure following the decision-file rename creates an uncertain durability outcome. Return `IN_DOUBT`, fence readers, and reconcile the surviving decision. Never assume that the rename failed or immediately execute an ordinary abort.

### 5.8 Reader visibility

This is essential to the atomicity claim.

All coordinated readers, including OECP-2 serving, active continuation lookup, workspace opens and evidence retrieval, must participate in the same visibility protocol.

For the initial implementation, use one exclusive cross-process world lock during installation and recovery, plus a coordinator-local mutex for runtime objects. Acquire them in one documented order.

Readers obtain a complete pinned generation or wait.

The guarantee does not extend to arbitrary external processes reading the in-place workspace without acquiring the lock. Supporting those readers would require immutable workspace generations and a separate atomic directory-root switch. Cut that extension today.

---

## 6. Crash matrix and recovery oracle

Construct two clean independently generated golden states.

\[
A_e=(W_e,K_e,G_e,C_e,E_e)
\]

\[
A_{e+1}=(W_{e+1},K_{e+1},G_{e+1},C_{e+1},E_{e+1})
\]

The admission criterion is

\[
A_{\mathrm{reopened}}\in\{A_e,A_{e+1}\}.
\]

Compare the complete tuple. Five independent membership checks would incorrectly permit mixed epochs.

### Mandatory fault boundaries

| Injection | Expected recovered generation |
|---|---|
| `AFTER_PREPARE` | `e` |
| `AFTER_WSTM_STAGE` | `e` |
| `MID_WSTM_APPLY`, after every individual write | `e` |
| `AFTER_WSTM_APPLY_BEFORE_DECISION` | `e` |
| `AFTER_COMMIT_FILE_FSYNC_BEFORE_RENAME` | `e` |
| `AFTER_COMMIT_RENAME_BEFORE_DIR_FSYNC` | Surviving valid decision determines the result. No mixed state. |
| `AFTER_COMMIT_DIR_FSYNC` | `e+1` |
| `AFTER_WSTM_COMMIT_BEFORE_GDN` | `e+1` |
| `MID_GDN_COMMIT`, after partial state materialization | `e+1` |
| `AFTER_GDN_BEFORE_KV` | `e+1` |
| `MID_KV_PROMOTION` | `e+1` |
| `AFTER_GDN_BEFORE_CONT` | `e+1` |
| `AFTER_CONT_BEFORE_EVIDENCE` | `e+1` |
| `AFTER_EVIDENCE_BEFORE_READY` | `e+1` |
| `BEFORE_JOURNAL_CLEANUP` | `e+1` |
| `MID_JOURNAL_CLEANUP` | `e+1` |
| `AFTER_READY_BEFORE_ACK` | `e+1`, with idempotent retry acknowledgement. |
| Real `SIGKILL` during commit | According to the surviving decision. |
| Real `SIGKILL` during undo recovery | Eventually `e`. |
| Real `SIGKILL` during redo recovery | Eventually `e+1`. |

### Idempotence requirements

- Reopen the same workspace at least twice after each fault.
- Restart the coordinator with a new boot identity.
- Reject every outstanding pre-crash handle.
- Reconstruct GDN from the immutable prior state or a verified checkpoint. Never replay the prefix on an already partially updated `S0`.
- Restore the canonical committed continuation and semantic references. Reallocate process-local handles as needed.
- Reconstruct evidence with deterministic set union and canonical registry bindings.
- Verify that retries do not increment the epoch, duplicate evidence or charge a second publication.
- Retain recovery objects whenever validation fails.
- Verify a continuation differential after recovery, beyond checking stored CIDs.

The existing work meter remains monotonic outside transactional rollback. For experiment accounting, persist consumed work or invalidate the entire paired trial after a crash.

**Freeze the structural gate at zero mixed generations, zero stale-handle admissions, zero incorrect roots and zero repeated-publication effects.**

This is an exact integrity contract under the house tolerance doctrine.

A process `SIGKILL` campaign earns process-crash certification. Power-loss certification additionally requires storage-level fault evidence. Do not silently promote one tier into the other.

---

## 7. W4 v2 — one master source and genuine resource ownership

**Files to amend on the W4 branch**

```text
omega/w4_unified/llb_minsky_omega_v1.h
omega/w4_unified/test_minsky_omega_v1_e2e.c
omega/w3_proof_witnesses/llb_evidence_exports.c
omega/w3_proof_witnesses/c11_evidence_bridge.py
```

Remove all seven historical snapshots from `omega/w4_unified/include/`:

```text
llb_continuation.h
llb_gemma4_join_hogwild.h
llb_kv_view.h
llb_oecp2.h
llb_proof_dag.h
llb_qwen_gdn_deferred.h
llb_world_stm.h
```

The W4 wrapper should include the master umbrella and transaction layer directly.

```c
#include <llb_minsky_omega.h>
#include <llb_omega_tx.h>
```

The intended CPU build contract is:

```bash
clang-21 -std=c11 -O2 -D_GNU_SOURCE \
  -Wall -Wextra -Werror -Wshorten-64-to-32 \
  -I/home/omen/worktrees/eureka-minsky-omega-join/host \
  -MMD -MF /tmp/minsky-omega-build/c6-tx/w4.d \
  omega/w4_unified/test_minsky_omega_v1_e2e.c \
  -pthread -lm \
  -o /tmp/minsky-omega-build/c6-tx/w4
```

This is a proposed builder command. Use the dependency file to prove that every engine header resolves from the master worktree. Repeat the existing GCC and sanitizer configurations.

### Zero-copy transfer contract

The historical W4 worker sends 4,743,168 bytes of GDN innovations through the socket. The witness traffic is separately 696 bytes.

W4 v2 should allocate the log in a coordinator-issued shared-memory object, with separate regions for `k_log`, `delta_log` and `alpha_log`. Workers write directly into their assigned regions.

After production:

1. Complete the worker's writes.
2. Revoke writable mappings and seal the object where supported.
3. Validate the original object identity, ownership and length.
4. Map read-only in the coordinator.
5. Exchange only the branch-bound descriptor through `AF_UNIX`.
6. Persist the accepted recovery data before deciding commit.

The existing heap allocation and free helpers cannot own shared mappings unchanged. Introduce an explicit storage-ownership adapter.

Report these bytes separately:

- Socket descriptors and witness frames.
- Shared-memory payloads.
- Durable recovery writes.
- GPU copies and winner-promotion bytes.
- On-demand migration bytes.

Zero copied header snapshots and zero bulk socket transmission are both attainable. Durable recovery still incurs storage traffic.

### Genuine one-bit corruption

The proper injection pattern already exists in `tests/test_qwen_gdn_unroll.c:2479–2499`.

For W4's `M=8, r=5` fixture, target the final accepted innovation at layer 12, value head 0, coordinate 0.

```c
size_t idx = (((size_t)4 * 24 + 12) * 32 + 0) * 128;

uint32_t original, corrupted;
memcpy(&original, &log.delta_log[idx], sizeof original);

corrupted = original ^ UINT32_C(0x80000000);

memcpy(&log.delta_log[idx], &corrupted, sizeof corrupted);

CHECK_TRUE(__builtin_popcount(original ^ corrupted) == 1,
           "exactly one innovation bit changed");
```

Run two independent negative controls.

1. Corrupt the received log after its expected seal is established. Prepare must reject it without changing any authority.
2. In a private arithmetic differential, commit the corrupted log into a disposable copy of the original state. Require a difference from the untouched independent forward reference.

Require the chosen fixture element to be finite and nonzero. Verify the arithmetic mutant actually changes the output before treating that control as effective.

Also corrupt the first rejected innovation at `t=r`. Its inclusion must have no effect on the accepted arithmetic result.

### W4 v2 acceptance matrix

- Worker 2 produces its **own** distinct GDN tape and innovations.
- Worker 1's log offered to Worker 2 is rejected, even with matching shape and epoch.
- Foreign KV, world, evidence and plan substitutions are independently rejected.
- The historical stale sibling transaction replacement is rejected.
- A disjoint sibling patch can be replayed into a fresh reservation after its dependencies are revalidated.
- Worker 3's stale conflicting patch remains rejected.
- The `r=5` fixture advances position 32 to 37.
- The full 50,331,648-byte recurrent result matches the independent reference.
- Migration resumes the actual committed manifest rather than synthesizing another position or token.
- All existing applicable W4 checks are retained, with obsolete expectations explicitly amended.

---

# TRACK 2 — C6-SILICON

## 8. Exact W2-3 suffix repair

The defect at [gemma4_retree_bench.c:1397](tests/gemma4_retree_bench.c#L1397) is confirmed.

Round 4 recorded the actual tokenizer result:

| Lane | Encoded suffix |
|---:|---|
| 0 | `236743, 236770` |
| 1 | `236743, 236778` |
| 2 | `236743, 236800` |
| 3 | `236743, 236812` |
| 4 | `236743, 236810` |
| 5 | `236743, 236825` |
| 6 | `236743, 236832` |
| 7 | `236743, 236828` |

The first token is the common space token.

### Proposed replacement helper

```c
static int dg_inputs(const G4Tokenizer *tok, const int32_t *p,
                     int np, int lanes,
                     int32_t s[8][128], int len[8]) {
  static const char *const text[8] =
    {" 1"," 2"," 3"," 4"," 5"," 6"," 7"," 8"};

  if (!tok || !p || np <= 0 || np > 128 ||
      (lanes != 1 && lanes != 8)) return -1;

  for (int l = 0; l < lanes; ++l) {
    memcpy(s[l], p, (size_t)np * sizeof *p);
    len[l] = np;

    if (lanes == 1) continue;

    int32_t sfx[4];
    int nsfx = g4_tok_encode_ex(tok, text[l], 0, 0, sfx, 4);

    if (nsfx != 2 || nsfx > 128 - np) return -1;

    memcpy(s[l] + np, sfx, (size_t)nsfx * sizeof *sfx);
    len[l] += nsfx;

    for (int j = 0; j < l; ++j)
      if (len[j] == len[l] &&
          memcmp(s[j], s[l],
                 (size_t)len[l] * sizeof *p) == 0)
        return -1;
  }
  return 0;
}
```

The two-token requirement is deliberate for this pinned GGUF and these eight fixed strings. The encoder can return a bounded result, so fail closed if the recorded tokenizer contract changes.

Replace the old lane construction at lines 1387–1398 with:

```c
int32_t lane_inputs[8][128];
int lane_lengths[8];

if (dg_inputs(&rt->meta.tok, prompt, np, lanes,
              lane_inputs, lane_lengths) != 0)
  return -1;

for (int l = 0; l < lanes; ++l) {
  const int32_t *lane_prompt = lane_inputs[l];
  int np_l = lane_lengths[l];

  /* Existing control and treatment logic follows. */
```

### Genuine pre-GPU guard

Place a metadata-only invocation in `main()` before `g4_rt_init_ex()`.

Use `g4_model_open()` and `g4_model_close()` from `llb_gemma4_fmt.h:1334–1425`. Refactor the existing domain encoder to accept `G4ModelMeta` or its tokenizer and BOS ID.

Construct the exact benchmark and smoke prompts and run `dg_inputs()` before any CUDA initialization. Retain the same guard inside the differential.

**Frozen gate**

- Eight complete suffix encodings.
- All 28 pairwise token-array inequalities.
- All 28 pairwise initial-state hash inequalities.
- Eight matching control/treatment initial hashes.
- Eight unchanged post-probe state hashes.
- 128/128 matching continuation IDs.
- Eight matching terminal hashes.
- Zero reported target KV writes.
- Injected hash failure rejected.
- Existing sibling-isolation and single-lane controls pass.

The local target GGUF and the 839,427,840-byte `/var/tmp/gemma4-assistant/model.safetensors` both exist. No model execution occurred during this review.

---

## 9. Exact W1-A numerical-quality battery

The current [suffix-batch receipt](/home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) establishes a useful preliminary diagnostic.

| Metric | Existing result |
|---|---:|
| Matched positions | 32 |
| Candidate exact agreement | 30/32 |
| Serial fast exact agreement | 30/32 |
| Candidate mean KL | 0.03004207412 nat |
| Floor mean KL | 0.03049742270 nat |
| Ratio | 0.985069 |
| Maximum fast candidate versus serial logit difference | 8.265595 |

That last value reinforces the need for a distributional battery.

### 9.1 The exact `v2core.py` interface

I inspected all 87 lines of [v2core.py](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/tools/v2core.py).

```python
def _ci(a):
def boot_idx(blk, B, seed):
def binom_sf(b, n):
def tri(point, lo, hi, lim, op):
def judge(r, B=4000, seed=20261016,
          m_override=None, delta_pt=None):
```

There is no built-in logits loader, repeat-noise gate or model runner. The adapter must supply those.

All ten input arrays below have shape **`(2304,)`**.

| Key | Recommended dtype | Exact semantics |
|---|---|---|
| `blk` | `int64` | Block identifier 0 through 287, eight contiguous positions apiece. |
| `agree_C` | `uint8` | Candidate top-1 equals exact reference top-1. |
| `agree_F` | `uint8` | Floor alternative top-1 equals floor reference top-1. |
| `marg_C` | `float64` | Reference probability margin for candidate comparison. |
| `marg_F` | `float64` | Floor reference probability margin. |
| `marg_Fa` | `float64` | Floor alternative's own probability margin. |
| `kl_C` | `float64` | Per-position `KL(R‖C)` in nats. |
| `kl_F` | `float64` | Per-position `KL(F_ref‖F_alt)` in nats. |
| `dnll_C` | `float64` | Candidate minus reference next-token NLL in nats. |
| `dnll_F` | `float64` | Floor alternative minus reference next-token NLL in nats. |

Use the actual GGUF vocabulary size `rt->meta.hp.n_vocab`. The existing Gemma format header documents 262,144. The example SI extractor uses 248,320 for another model and must not be copied literally.

For full softcapped logits \(z_X\), compute in float64:

\[
\ell_X=z_X-\operatorname{logsumexp}(z_X),
\qquad p_X=\exp(\ell_X).
\]

\[
m_X=p_{X,(1)}-p_{X,(2)}.
\]

\[
KL(R\Vert X)=\sum_v p_R(v)(\ell_R(v)-\ell_X(v)).
\]

\[
dNLL_X=\ell_R(y)-\ell_X(y).
\]

Here \(y\) is the teacher-forced next token.

**Do not supply `LlbMonitor.margin_ema` to `v2core`.** The monitor measures a logit gap. The verdict engine requires a probability gap.

### 9.2 Four required routes

| Route | Exact implementation |
|---|---|
| `R` | Exact serial Gemma using `g4_rt_set_exact_mode(...,1,...)` and `g4_forward_decode_dpos()` with full logits. |
| `F` | Shipped fast serial `B=1`, identical GGUF and positions, exact mode disabled. |
| `C` | Fast `G4SuffixBatch`, `B=8`, no agency bias, same forced contexts, full lane logits. |
| `F_repeat` | Fresh-process repetition of `F`, identical settings and tapes. |

Set `F_ref=R`, `F_alt=F`.

This is a named shipped-fast implementation floor. Any pass qualifies that route and numerical contract. It does not independently establish exact-class equivalence.

The existing implementation template is `tests/gemma4_suffix_batch.c:862–938`.

### 9.3 Build 288 real blocks without pseudoreplication

My proposed preregistration uses **288 distinct source documents or disjoint document regions**, each providing one eight-position contiguous block.

Use the pinned engine's eligible C, C++, CUDA, Python, Rust and engineering-text corpus, excluding TDB, benchmark answer material, copied dependencies and generated receipts. The integration commit contains sufficient candidate source volume for an offline corpus-construction pass.

Freeze the document list, byte ranges, tokenizer, source hashes and resulting token tapes before evaluating any route.

| Root depth | Blocks | Scored positions |
|---|---:|---:|
| 512 | 256 | 2,048 |
| 11,264 | 32 | 256 |
| **Total** | **288** | **2,304** |

The second depth is the deepest legal root for a full 1,024-slot burst at the existing `ctx_cap=12288`.

Every block uses `B=8,D=128`. Rotate the designated measured lane by `block_id % 8`, yielding 36 blocks per lane. Supply seven distinct deterministic distractor trajectories.

For representative suffix-depth coverage, assign 144 blocks to positions 1–8 and 144 to positions 121–128, balanced within each root-depth group. Preserve the complete forced continuation and next-token IDs.

The alternative of 36 shared roots times eight lanes is cheaper, but those eight sibling blocks share substantial context. The single-focal-lane design avoids treating them as independent observations.

Use token-exact contexts across arms. Do not substitute generated greedy alternatives into the teacher-forced stream. Do not cycle the existing eight short prompts to manufacture 288 nominally independent documents.

If the corpus constructor cannot supply the frozen population, stop before model evaluation and amend the preregistration.

### 9.4 Adapter and controls

```python
result = v2core.judge(
    records,
    B=4000,
    seed=20261016,
    m_override=None,
    delta_pt=None,
)
```

Check all arrays for exact shape, finite values, valid indicators and normalized probabilities before invoking the function.

The core's optional-data detection does not independently validate every candidate array. Require a complete, non-partial result externally.

Repeat validity follows [P2PRIME's preregistration](/home/omen/lab/fabric/runs/wave-best/P2PRIME/PREREG.md):

\[
\overline{KL(F\Vert F_{\mathrm{repeat}})}
\leq 0.1\,\overline{KL(R\Vert F)}.
\]

Require a nondegenerate floor. The exact implementation permits either at least 1% disagreement, or positive mean KL with at least five flips. Also require a positive finite KL denominator for the complete battery.

| Calibration | Required result |
|---|---|
| Perfect, `C=R` | `PASS-EQUIV` |
| Identical floor, `C=F` | `PASS-EQUIV` |
| Deterministically scrambled vocabulary | `FAIL` |
| Degenerate floor | `NO-FLOOR` |
| Missing KL or NLL | Reject complete-quality certification. |
| Excessive repeat noise | `INVALID` |

I executed the actual module in memory with NumPy 2.3.5, 2,304 synthetic records, 288 blocks and its default 4,000 resamples. The first three control classes returned `PASS-EQUIV`, `PASS-EQUIV`, and `FAIL`. The garbage fixture failed all four checks.

That is an adapter-level calibration. The real-logit controls remain mandatory.

### 9.5 Frozen numerical verdict

These thresholds come directly from [VERDICT-RULES-V2.md](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/VERDICT-RULES-V2.md).

| Test | PASS | FAIL |
|---|---|---|
| V-T1 | Paired CI90 lower bound ≥ −2.0 pp. Label EQUIV at ≥ −0.5 pp. | Point difference < −2.0 pp. |
| V-KL | CI90 upper bound of ratio of mean KL ≤ 1.25. | Point > 1.25. |
| V-NLL | CI90 upper bound of absolute-mean NLL excess ≤ 0.05 nat. | Point > 0.05 nat. |
| V-FLIP | Exact one-sided McNemar `p ≥ 0.0125`. | `p < 0.0125`. |

For V-FLIP:

\[
m=2\sqrt{\operatorname{mean}((m_F-m_R)^2)}.
\]

Count high-margin disagreements and form the discordant cells exactly as the module does.

The bootstrap uses `np.random.default_rng(20261016)`, resamples the 288 block IDs with replacement, and uses NumPy's 5th and 95th percentiles.

Any unresolved check prevents a full keep. Report `n_needed_T1` where available. A single near-tie flip is diagnostic evidence.

Archive the actual records, tapes, native and full-logit top-1 IDs, repeat results, route configuration, calibration output and immutable receipt hashes. Stream the full-vocabulary comparisons or use bounded chunks. Four complete float32 logit matrices at this vocabulary would occupy **9 GiB**, exceeding the currently observed free `/tmp` capacity.

**Receipt destination:** `omega/receipts/c6-silicon/w1a-v2core/`.

---

## 10. W3-PI — retain all 135 timing samples

The source line references in the request belong to an earlier source layout.

At `8cc5f3bc`, the correct integration points in [test_qwen_gdn_unroll.c](tests/test_qwen_gdn_unroll.c) are:

| Lines | Purpose |
|---|---|
| `2026–2054` | Per-regime paired bootstrap. |
| `2059–2096` | Equal-weight pooled bootstrap. |
| `2502–2537` | The three timing arrays and CUDA event collection. |
| `2539–2579` | Confidence intervals and the Gate C decision. |
| `2585–2607` | Native JSON emission. |

The raw measurements already exist in memory.

```c
double us_def[3][15];
double us_ring[3][15];
double us_bak[3][15];
```

Add the following fields inside the existing `benchmark` object of `w3_gdn_deferred_rtx3090_receipt.json`.

```json
{
  "raw_timing_schema": "gdn-paired-blocks-v1",
  "timing_unit": "us",
  "timing_source": "cudaEventElapsedTime",
  "M": 7,
  "r_order": [1, 4, 7],
  "blocks_per_regime": 15,
  "arm_order": ["deferred", "ring", "backup_replay"],
  "execution_order": "(block + turn) % 3",
  "bootstrap": {
    "rng": "splitmix64",
    "seed": 20261016,
    "resamples": 4000,
    "order_stat_indices": [200, 3800],
    "index_base": 0
  },
  "raw_us": {
    "deferred": [],
    "ring": [],
    "backup_replay": []
  }
}
```

Each displayed empty array is a schema placeholder. The actual receipt must contain three rows of fifteen strictly positive finite numbers per arm.

Emit the existing doubles with `%.17g`. The recorded measurements originate from float milliseconds multiplied by 1,000. Optionally preserve the original float bit patterns for exact auditability.

### Offline reconstruction

For each regime and control \(X\):

\[
R_{X,r}=
\frac{\sum_{i=1}^{15}T_{\mathrm{def},r,i}}
     {\sum_{i=1}^{15}T_{X,r,i}}.
\]

For the pooled point:

\[
R_X=\frac{R_{X,1}+R_{X,4}+R_{X,7}}{3}.
\]

Reproduce the actual C implementation:

- Initialize SplitMix64 to `20261016` separately for each bootstrap function invocation.
- Use `splitmix64_next(&rng) % 15`.
- Resample paired numerator and denominator entries together.
- For pooled estimates, independently draw 15 indices within each regime per replicate.
- Average the three replicate ratios.
- Sort all 4,000 results and select zero-based entries 200 and 3800.

This differs from both the W1-A throughput bootstrap and `v2core.py`. Preserve the three methods.

### Gate C remains unchanged

| Verdict | Exact condition |
|---|---|
| `KILL` | Pooled point against the faster control > 1.05, or any principal point against the faster control > 1.10. |
| `PASS_SPEED` | Both pooled upper bounds ≤ 0.95 and every principal upper bound ≤ 1.05. |
| `KEEP_MEMORY` | Remaining cases with the larger pooled upper bound ≤ 1.01. |
| `UNRESOLVED` | Remaining valid cases. |

Gate A exactness and successful bootstrap computation remain prerequisites.

The [historical live receipt](/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/w3_gdn_deferred_rtx3090_receipt.json) reports `0.4399 [0.4357, 0.4436]` and `0.6417 [0.6370, 0.6460]`.

Those are historical results. The missing measurements cannot be reconstructed retrospectively. Require a fresh native run and an independent offline reproduction of its result before closing the receipt gap.

---

## 11. Live `GENERATE_BATCH` bridge

### 11.1 The actual silicon budget

The existing W1-A receipt records:

| Route | Aggregate tok/s | Speedup |
|---|---:|---:|
| Serial | 138.501 | 1.000× |
| Suffix B=4 diverse | 344.981 | 2.490× |
| Suffix B=8 diverse | 490.223 | 3.539× |
| Agency B=8, α=0.35 | 491.237 | 3.540× |

These are seven-round, `D=64`, context-4096 aggregate measurements.

The same receipt records 8,582,488 bytes of scratch, 61,440 bytes of agency-bank weights and zero added KV allocation.

The geometry in `llb_gemma4_suffix_batch.h:525–550` enforces both:

\[
BD\leq C-W=1024
\]

and

\[
root\_pos+BD\leq ctx\_cap.
\]

The second inequality is essential.

| Configuration | Physical positions | Maximum root at `ctx_cap=12288` |
|---|---:|---:|
| B=8, D=64 | 512 | 11,776 |
| B=8, D=128 | 1,024 | 11,264 |
| B=4, D=256 | 1,024 | 11,264 |

Promotion consumes `r` canonical positions. Abort returns to the original root. Both operations make the branch slack available again, subject to the remaining global capacity.

The historical lifecycle measurements of 18.706 µs, 57.529 µs and 18.836 µs were measured at `D=64`. Remeasure the longer depths.

### 11.2 Minimal implementation choice

Extend [tests/gemma4_minsky_session.c](tests/gemma4_minsky_session.c).

The copy in the original worktree and the integration worktree have identical SHA-256:

`bfc52823a72fb66669523f5e85a21124824cb6e81b12e08b2b9c3c12d0254977`.

Reuse its parser, token-piece conversion, stop detection, error reporting, prefill and lifecycle.

Enable the appropriate master CUDA-driver include configuration. Do not introduce a second JSON parser or another persistent model loader.

### Commands

```json
{"cmd":"SET_AGENCY_BANK","B":8,"alpha":0.35,"seed":1365246248}
```

```json
{"cmd":"GENERATE_BATCH","batch_id":"b17","B":8,"D":128,"temperature":[0.7,0.7,0.7,0.7,0.7,0.7,0.7,0.7],"seed":20261016,"stop_seqs":["\nEND"],"return_ids":true}
```

```json
{"cmd":"PROMOTE_LANE","batch_id":"b17","lane":3,"accepted_prefix":79}
```

```json
{"cmd":"ABORT_BATCH","batch_id":"b17"}
```

`PROMOTE_LANE` must require an authorized coordinator decision in transactional mode. The standalone benchmark may use it directly for isolated differentials.

Use the existing AIM-516 helper's actual default seed `0x51600128` as the canonical bank setting.

### 11.3 Lifecycle

```text
IDLE
  PREFILL → retain root position, next-token/logits and anchor
  SET_AGENCY_BANK
  GENERATE_BATCH → OPEN_BATCH

OPEN_BATCH
  PROMOTE_LANE → IDLE at root + accepted_prefix
  ABORT_BATCH  → IDLE at original root
  QUIT         → abort and release
```

Reject nested generation, `PUSH`, `POP`, `COMMIT`, root-changing `PREFILL`, bank changes and `RESET` while an unresolved batch exists.

The header already rejects nonzero Minsky depth and paged KV. Return an explicit error instead of silently falling back.

### 11.4 Correct first-token semantics

The existing session maintains `st->next_tok`. Its ordinary generation path consumes that token and computes the next prediction at lines 415–458.

For batch generation:

1. During prefill, optionally retain the final full-logit vector using the existing `g4_prefill_ids(..., &next, logits_h)` interface.
2. Choose the first generated token of each lane from the same parent distribution using an independent stream. Greedy lanes may initially agree.
3. Feed those generated IDs into `g4_suffix_step()`.
4. Record the consumption of those IDs.
5. Derive the next prediction from each lane's resulting state.

This avoids consuming the final prompt token twice and allows each of the 128 suffix positions to correspond to an actual generated token.

In greedy mode, the returned IDs suffice. In stochastic mode, call `g4_suffix_compute_lane_logits()` at `llb_gemma4_suffix_batch.h:1057–1075`, then apply a numerically stable, seeded categorical sampler.

Use independent deterministic RNG streams keyed by task, trial, generation, proposal index and lane. Commit the winner's RNG state with the continuation.

The full-logit helper performs an additional projection and synchronization for a lane. It may materially reduce stochastic throughput. Measure this before treating the W1-A speedup as a live Best-of-N speedup.

### 11.5 EOS and stop clipping

The existing runtime processes all `B` rows until the common step ends. It has no physical per-row termination mask.

The smallest correct bridge therefore maintains:

```text
finished[lane]
accepted_length[lane]
finish_reason[lane]
visible_text_length[lane]
generated_ids[lane]
terminal_next_id[lane]
terminal_rng[lane]
terminal_hidden[lane]
terminal_monitor[lane]
```

Once a lane stops, freeze its terminal record. Subsequent physical rows may use deterministic padding. Their outputs cannot enter the accepted continuation.

Use `ses_find_stop()` from session lines 92–116 to handle stop strings that cross token boundaries.

If a stop ends in the middle of a token piece, distinguish display clipping from model history. Commit complete token IDs only. The arena should preferentially use an unambiguous token-boundary terminator.

### 11.6 Early winner promotion

This requires a small modification in the suffix header.

At `llb_gemma4_suffix_batch.h:1083`, the current implementation takes:

```c
int n_tok = sb->batch.step;
```

A winner that stopped at token 79 while peers ran to 128 would otherwise publish 49 unwanted rows.

Factor the current implementation into a checked prefix helper:

```c
int g4_suffix_promote_prefix(
    G4SuffixRuntime *sb,
    G4Runtime *rt,
    int lane,
    int accepted,
    const G4LaneTerminal *terminal,
    uint64_t *copied);
```

Require the terminal's batch generation, lane and length to match. Copy exactly `accepted` KV rows. Restore the pre-normalization and normalized hidden rows saved at the terminal boundary, including for lane zero. Restore the next-token cursor and sampling state.

Keep `g4_suffix_promote_lane()` as the full-depth wrapper.

Two saved float hidden rows per lane at the recorded 2,816-dimensional hidden width require 22,528 bytes per lane, or **180,224 bytes for eight terminal anchors**, before optional logit storage.

This adds host scratch, with zero additional KV allocation. Report it.

The fallback is to abort and replay the winning prefix using its recorded policy. Charge every replayed physical row. I prefer the terminal-anchor implementation because replay introduces budget and latency complications.

### 11.7 Telemetry

The existing monitor update uses EMA coefficient 0.25. Preserve it.

| Telemetry | Meaning |
|---|---|
| `margin_ema[l]` | Lane-specific top-two logit separation. |
| `router_gap_ema[l]` | Lane-specific mean router gap over layers 6–24. |
| `flags[l]` | Existing low-margin, low-route-gap and repeated-span indicators. |
| `mean_unique_experts` | Unique expert count across the physical batch. |
| `byte_weighted_u_b` | Byte-weighted batch expert utilization. |
| `active_expert_bytes` | Aggregate expert bytes selected by the batch. |

**\(U_B\) is a batch statistic.** The current interface does not produce individual per-lane \(U_B\). Keep the measured aggregate and, if later necessary, separately compute a lane's marginal contribution using its expert set.

`g4_suffix_update_monitors()` currently hashes greedy next IDs. In stochastic mode adapt the history update to the actual sampled trajectory.

For repulsive steering, preserve a router-logit sample at a predefined checkpoint for the failed trajectory and its baseline. `capture_rlog_dst` disables CUDA graph execution for the captured step. Charge it and retain its timing.

### 11.8 Physical accounting

The actual work-meter implementation appears at `llb_continuation.h:711–802`.

Before launching a batch step:

```c
if (!llb_work_can_afford_tokens(meter, (uint64_t)B))
    return BUDGET_EXHAUSTED;
```

Then reserve or charge the full launched width:

```c
llb_work_charge_tokens(meter, 0, (uint64_t)B, 0);
```

Track failed or uncertain launches conservatively. Never refund a charge because the branch is aborted.

A `B=8`, `D=128` burst costs 1,024 physical decode positions even if the winning answer contains only 79 useful tokens.

Record all of:

- Physical decode rows.
- Useful sampled tokens.
- Padding rows.
- EOS and stop rows.
- Rejected rows.
- Promoted rows.
- Prefill and feedback tokens.
- Replay tokens.
- Draft tokens when active.
- Tool calls, transferred bytes and monotonic elapsed time.

`llb_work_total_gpu_tokens()` currently adds prefill and decode. Maintain a separate generated-token cap using the decode counter for the requested matched-generation comparison.

Avoid double-counting concurrent verification time. Add elapsed wall time from the parent monotonic clock, with tool counts recorded independently.

### LOC budget

| Change | Added LOC cap |
|---|---:|
| Session state and lifecycle | 25 |
| Bank command | 25 |
| Sampling helper | 32 |
| Batch generation and stop handling | 83 |
| Promotion/abort dispatch | 30 |
| Telemetry and response serialization | 35 |
| Initialization and cleanup | 20 |
| **Session extension** | **250** |
| Separate suffix-prefix promotion helper and terminal capture | **85** |

The 250-line ceiling is reasonable for the session adapter when the reusable runtime helper is counted separately. A complete production transaction coordinator inside the same 250 lines would be an artificial constraint.

---

# TRACK 3 — C6-ARENA

## 12. Which problem actually rewards the architecture?

The relevant physical quantity is the time between independently verifiable improvements.

For a batch proposing \(B\) alternatives of depth \(D\),

\[
T_{\mathrm{round}}=
\frac{BD}{Q_B}
+T_{\mathrm{verification}}
+T_{\mathrm{selection}}
+T_{\mathrm{publication}}
+T_{\mathrm{feedback}}.
\]

Using the existing `D=64` throughput as an explicitly extrapolated estimate:

| Burst | Estimated GPU decode time |
|---|---:|
| B=8, D=64 | 1.04 s |
| B=8, D=128 | 2.08 s |
| B=4, D=256 | 2.97 s |
| Serial, 1,024 tokens | 7.39 s |

Short verified updates can turn these bursts into a repeated search process. A verifier requiring several seconds per proposal could consume the entire silicon advantage.

### 12.1 Arena A — Lean theorem proving

The inspected machine contains:

- `~/.elan/toolchains/leanprover--lean4---v4.16.0`
- `~/.elan/toolchains/leanprover--lean4---v4.37.1`
- Lean 4.16 `Init`, `Std`, `Lean` and `Lake` compiled libraries.
- A local `effortless-eureka/lean/lean-toolchain` selecting **4.37.1**.
- A project `lake-manifest.json` containing no external packages.

I found no Mathlib installation in those toolchain library directories or that project's package directory. I did not establish that Mathlib is absent from every other worktree on the machine.

The 4.16 executable reports release commit `128a1e6b0a82`.

#### Independent CPU timing probe

I used an in-memory `Nat.add_comm` proof through stdin and a persistent Lean LSP process. The server test alternated valid proof bodies and submitted an invalid final proof to verify diagnostic delivery.

| Verification path | First observed time | Median of next five |
|---|---:|---:|
| Lean 4.16 stdin, core | 104.26 ms | 101.97 ms |
| Lean 4.16 stdin, `import Std` | 320.49 ms | 101.45 ms |
| Persistent server, default diagnostics | 245.40 ms | 201.28 ms |
| Persistent server, reporting delay disabled | 130.59 ms | **1.32 ms** |

The reason is explicit in the installed `Lean/Server/FileWorker.lean:135–142`. `server.reportDelayMs` defaults to 200.

Use:

```text
lean --server -Dserver.reportDelayMs=0
```

Synchronize through `textDocument/waitForDiagnostics`, with the exact document version.

These are small-proof microbenchmarks, with warm OS caches possible. The measurements are recorded here because the requested read-only constraint precluded writing receipts.

**Assessment:** Lean is a strong second arena. Its persistent verification latency is excellent for small proofs, and theorem dependencies map naturally onto the proof DAG.

The uncertain variable is Gemma's proof-generation competence. I found no paired local receipt establishing its Lean syntax success relative to C11.

Do not assume syntax competency from general mathematics performance. Require a disjoint development smoke containing 12 core Lean obligations and 12 equivalent C-style transformations before promoting Lean to the primary research suite.

For a later Lean arena, allow only proof-term or tactic-body insertion into trusted theorem statements, reject placeholders and new axioms, and independently check the final theorem and its axiom dependencies.

### 12.2 Arena B — C11 kernel discovery

The available machine is indeed a Ryzen 7 7700X with eight cores, two threads per core, and sixteen logical CPUs. I found GCC 15.2.1 and Clang 21.1.8.

I measured a representative 12-wire, 66-comparator C11 function through stdin to assembly on stdout, without creating files.

| Compiler route | Warm median, five runs |
|---|---:|
| GCC `-O3` | 16.48 ms |
| Clang `-O3` | 22.18 ms |
| GCC `-O1` with ASan/UBSan | 28.80 ms |
| Clang `-O1` with ASan/UBSan | 51.63 ms |

These measurements exclude linking, process execution and correctness testing. They establish a plausible compilation budget for small kernels.

The historical [WorldSTM receipt](/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-world-stm/w3_world_stm_receipt.json) records:

| 50-file, 5 MiB operation | tmpfs | Btrfs |
|---|---:|---:|
| Fork p50 | 341.02 µs | 1,523.96 µs |
| Write p50 | 24.97 µs | 84.51 µs |
| Abort p50 | 231.11 µs | 1,015.01 µs |
| Commit p50 | 14.70 ms | 15.93 ms |

The 0.34 ms number is a fork measurement. It cannot represent the entire verification and publication round.

Arena B has the right granularity, with two qualifications:

1. Hidden cases and sanitizers provide finite empirical assurance for arbitrary C. They cannot certify universal correctness.
2. Cycle and nanosecond timings are noisy. Deterministic operation counts and latency measurements should have separate verdicts.

The strongest design is a constrained algorithm family that allows exact correctness checking and faithful C11 generation.

### 12.3 Arena C — multi-file maintenance and TB20

The existing evidence is sobering.

| Existing Gemma comparison | Result |
|---|---|
| Vanilla versus DECJZ + Fold | 6/20 → 7/20 |
| Flat DECJZ versus selective rollback | 7/20 → 7/20 |
| Flat 28-turn versus counterfactual 28-turn | 7/20 → 6/20 |
| Counterfactual wall penalty against matched 28-turn | +58.0% |
| Counterfactual McNemar | 1.0000 |

Sources are the [architecture matrix](/home/omen/worktrees/minsky-omega-lab/experiments/arch_reporting/tb20_vs_default/REPORT.md) and [counterfactual report](/home/omen/worktrees/minsky-omega-lab/experiments/gemma4_v2_upgrades/counterfactual_search/TB20_REPORT.md), backed by their JSON comparison receipts.

Eight speculative workspace clones do not automatically produce eight useful repairs. The prior search repeatedly discarded useful incumbents.

The reports establish complete task-level wall costs. They do not isolate a measured 1–3 second container-startup distribution. The WorldSTM comparison used a 1,000 ms reference denominator.

**Assessment:** Keep benign multi-file functional maintenance and official TB20 as external-validity follow-ups. Avoid developing another multi-file benchmark during today's first pass. Preserve official evaluation isolation and routing.

### 12.4 Arena D — conjecture and refutation

This is architecturally attractive because falsification can be cheaper than invention.

However, the present `llb_proof_dag.h:388–393` implements only three concrete checker kinds:

```c
LLB_CHK_RECURRENCE_CERT
LLB_CHK_PATCH_BUILD_TEST
LLB_CHK_COUNTEREXAMPLE_REFUTE
```

The patch witness accepts at most 38 inserted bytes. It is not a general proof format for arbitrary C kernels.

The 232-byte envelope is reusable. The checker must be appropriate to the new problem.

**Assessment:** Integrate counterexample generation and verification into Arena B. Avoid creating a second unconstrained mathematical-discovery campaign.

---

## 13. Selected primary arena — verified comparator-network optimization

A candidate is a sequence of compare-exchange operations on numbered wires.

A compare-exchange on wires \(i<j\) sends the lesser value to \(i\) and the greater value to \(j\).

A candidate can remove unnecessary comparisons, reorder independent comparisons, substitute a smaller subnetwork, or replace the whole algorithm.

### Why this problem is unusually suitable

The entire specification is executable.

The zero-one principle establishes that a comparison network sorting every binary input sorts arbitrary totally ordered values. The proof relies on monotone threshold functions commuting with every min/max operation. The same reasoning applies to selected output ranks. [University of Illinois sorting-network notes](https://courses.grainger.illinois.edu/cs473/fa2021/lec/notes/09_sortnet.pdf#page=3)

For twelve inputs there are only

\[
2^{12}=4096
\]

binary cases.

Represent all cases simultaneously using one bit vector per wire. A compare-exchange becomes:

```text
low  = left AND right
high = left OR right
```

The verifier can evaluate every case exactly.

I independently measured this simple bit-parallel calculation in Python, with precomputed input and reference bit vectors, using the proposed starting networks. The median of 100 timed executions was 4.228 µs at eight wires and 20.128 µs at twelve wires.

These measurements exclude JSON, compilation, proof wrapping and filesystem work. They establish the underlying oracle's scale.

### Why the architecture earns its keep

| Primitive | Necessary role in this arena | How it could fail to earn its cost |
|---|---|---|
| `G4SuffixBatch` | Parallel short edits to the same incumbent and specification. | Full-logit sampling or short answers erase the throughput advantage. |
| `G4AgencyBank` | Explore distinct structural mutations from the same context. | Different token sequences produce the same network or equally bad networks. |
| Repulsive censor | Direct subsequent proposals away from repeated failed routing trajectories. | Increased diversity fails to improve verified proposal yield. |
| WorldSTM | Atomically stage candidate representation, generated C, cost and verification manifest. | A tiny immutable candidate record outperforms filesystem staging. |
| Proof DAG | Reuse independently verified obligations for unchanged subnetworks and output requirements. | Full rechecking is so inexpensive that caching costs more. |
| Evidence store | Retain checked counterexamples and invalidate incompatible claims. | Repeating the same counterexample adds no information. |
| OmegaTx | Preserve the best verified incumbent and its exact neural continuation across generations. | Publication overhead consumes the improvement in search quality. |

The inexpensive complete oracle is also a challenge to the architecture. It may demonstrate that elaborate proof caching or workspace management is unnecessary for this particular workload. That is an important experimental result.

### Why AIME was the wrong first arena

AIME's answer oracle is sparse. A correct intermediate derivation and an attractive incorrect derivation frequently remain indistinguishable until near the end.

A 1,800-token derivation spans approximately fifteen depth-128 bursts. A single complete best-of-eight expansion of those paths consumes roughly 14,400 generated tokens, well above the historical 6,144-token per-item budget.

The [W1-C forensic replay](/home/omen/worktrees/minsky-omega-lab/omega/receipts/w1-cognition/OFFLINE_FORENSIC_SUMMARY.md) already records:

- 14/30 flat.
- 14/30 selective pure continuation.
- +15.23% wall time.
- 12/30 for the earlier unconditional rollback route.

Comparator-network search supplies an exact outcome after each short mutation. The incumbent can improve repeatedly, and every negative result can provide a concrete counterexample.

That is the property the previous AIME experiments lacked.

---

## 14. Frozen 20-task construction

Use five network widths:

\[
n\in\{8,9,10,11,12\}.
\]

Cross each width with four fixed output specifications.

| Family | Required ascending output ranks, zero-based |
|---|---|
| `sort` | All ranks. |
| `low3` | 0, 1, 2. |
| `median` | \(\lfloor(n-1)/2\rfloor\). |
| `extrema` | 0 and \(n-1\). |

The starting network is odd-even transposition sort with `n` alternating adjacent-comparison passes, beginning with pairs `(0,1),(2,3),…`.

Its comparator count is

\[
C_0(n)=n(n-1)/2.
\]

### Binary solve thresholds

| Width | Starting cost | Sort ≤ | Low 3 ≤ | Median ≤ | Extrema ≤ |
|---:|---:|---:|---:|---:|---:|
| 8 | 28 | 23 | 21 | 19 | 16 |
| 9 | 36 | 30 | 27 | 25 | 21 |
| 10 | 45 | 38 | 33 | 31 | 27 |
| 11 | 55 | 46 | 41 | 38 | 33 |
| 12 | 66 | 56 | 49 | 46 | 39 |

The thresholds correspond to reductions of at least 15%, 25%, 30% and 40%, with integer flooring.

These are **proposed experimental thresholds**, selected before any model evaluation. They are not inherited house thresholds.

### Independent feasibility check

I constructed deterministic Batcher odd-even merge networks, removed permanently unused padded wires and pruned irrelevant compare-exchanges through backward dependency analysis. For extrema I used a direct min/max construction.

I exhaustively verified the required output ranks on all binary inputs.

| Width | Sort | Low 3 | Median | Extrema |
|---:|---:|---:|---:|---:|
| 8 | 19 | 15 | 17 | 13 |
| 9 | 28 | 22 | 24 | 15 |
| 10 | 32 | 24 | 27 | 17 |
| 11 | 38 | 28 | 32 | 19 |
| 12 | 42 | 30 | 35 | 21 |

**All 20 targets are feasible.**

These are sufficient constructions. I make no optimality claim.

This also creates a necessary fourth, non-model reference. A deterministic algorithm already clears every proposed threshold. Therefore a strong result over the three model arms demonstrates superior *model-guided search under budget*. A research-discovery claim additionally requires improvements over competent algorithmic baselines.

Keep these construction details out of all model prompts.

### Task manifest commitment

I computed the following SHA-256 in memory for the proposed task definitions:

```text
3c4eda73f741c69cba20547da5001129b8e6f9b8255f9a38c1c6973be128bb83
```

The canonical text is UTF-8, one LF-terminated row per task, ordered by ascending width and then `sort`, `low3`, `median`, `extrema`.

```text
family|width|comma-separated-output-ranks|network|target
```

Encode each comparison using two lowercase hexadecimal wire digits, with no separators inside the network. Generate the starting network from the alternating passes described above.

For example, the first canonical row is:

```text
sort|8|0,1,2,3,4,5,6,7|01234567123456012345671234560123456712345601234567123456|23
```

The builder must reproduce that digest before running a model. Separately commit the checker, prompt, sampler, hidden test seeds, compiler options and experimental protocol.

This hash fixes the task definitions only. A complete preregistration has not been written to disk during this review.

---

## 15. Proposal language, oracle and ratchet

### 15.1 Proposal format

Use a compact, bounded network-edit language. Permit complete replacement so the parallel baseline can discover a solution in one proposal.

```text
DELETE 4 8
REPLACE 12 16 02132546
INSERT 7 0314
END
```

Or:

```text
FULL 0123456702143657...
END
```

An edit range uses half-open comparator indices. Apply commands in order to the current candidate.

Freeze limits before the first run:

- At most eight edit commands per proposal.
- At most 96 comparators after application.
- Wire IDs must be in range and strictly ordered within a pair.
- No arbitrary source-code execution from model text.
- Reject malformed commands without changing the incumbent.
- Preserve the complete proposed output and parser failure reason.

Use the real tokenizer to measure the format distribution on disjoint development examples.

The 64–128 token target is an engineering hypothesis until measured. If full replacements require more room, freeze `B=4,D=256` uniformly for the affected predefined task class before the campaign.

### 15.2 Public oracle

For each well-formed candidate:

1. Evaluate all binary inputs bit-parallel.
2. Compare each required rank to the independently constructed threshold truth table.
3. If incorrect, return one deterministic failing input and the expected and observed output mask.
4. Compute total comparators and dependency depth.
5. Reject any operation beyond the declared grammar.
6. Generate canonical C11 using a trusted emitter.

For the first version, the objective is comparator count. Network depth is a tie-breaker, followed by the incumbent and then canonical candidate CID.

Treat execution errors as `LLB_EV_EXEC_ERROR`. An invalid parser response or compiler failure does not mathematically refute a different candidate's correctness.

### 15.3 Hidden oracle

The complete binary specification remains public. It already establishes abstract comparison-network correctness.

The hidden evaluation independently validates implementation fidelity:

- Frozen unsigned 16-bit edge-case vectors.
- All-equal, duplicate-heavy, ascending and reversed vectors.
- Extreme values and alternating patterns.
- 4,096 further deterministic nonbinary test vectors per task from a hidden seed.
- Independent scalar order-statistic reference.
- GCC `-O3` executable output.
- Clang ASan/UBSan executable output.
- Independent cost reconstruction from the parsed canonical network.

Prepare and hash the hidden vectors before model execution. Keep them inaccessible throughout search.

The public and hidden input sets are disjoint by construction. Require the hidden generator to exclude all-binary vectors.

Evaluate the frozen incumbent history after all arms finish. Never replace a failed hidden evaluation with another candidate.

If the abstract checker and compiled export disagree, classify the run as an implementation-integrity failure and investigate before making an architectural claim.

### 15.4 Two complementary checker kinds

Extend `llb_proof_dag.h` with:

```c
LLB_CHK_NETWORK_CORRECT = 4u
LLB_CHK_NETWORK_COUNTEREXAMPLE = 5u
```

Keep the existing 232-byte wire envelope.

| Witness-body component | Bytes |
|---|---:|
| Canonical candidate CID | 32 |
| Binary input mask | 2 |
| Expected output mask | 2 |
| Observed output mask | 2 |
| Required rank mask | 2 |
| Comparator count | 2 |
| Dependency depth | 2 |
| Schema flags | 4 |
| **Total body** | **48** |

The existing envelope contributes 168 bytes, and the integrity seal contributes 16 bytes.

A success witness resolves the candidate by CID and independently reruns the complete oracle. A refutation witness resolves the same candidate and reproduces the stated failing input.

A receiver lacking the candidate object must obtain it before verification. The 232-byte frame cannot convey an arbitrary network and an independently verified proof by itself.

### 15.5 Ratchet invariant

Define:

\[
C_{t+1}=\min(C_t,\min_{j\in V_t}C_{t,j}),
\]

where \(V_t\) contains only independently verified legal proposals.

For the first campaign, accept strictly lower comparator count. Preserve the incumbent on equal count. Record depth improvements separately, avoiding neutral-cost cycling.

When all candidates fail:

- Abort the suffix batch.
- Preserve the incumbent.
- Retain checked counterexamples in the appropriate private evidence partition.
- Compile the preregistered repulsive policy for the next generation.
- Charge the entire failed generation.

When one wins:

- Revalidate its candidate and current parent.
- Prepare the owning Omega transaction.
- Commit the updated workspace, proof and actual neural continuation.
- Append exact public feedback.
- Start the next burst from that committed state.

Do not splice edits from two siblings into a winning continuation. A composed patch becomes a fresh proposal with its own verification and transaction.

---

## 16. Anti-gaming rules

1. Freeze the complete 20-task suite and all evaluation code before the first scored model call.
2. Keep tuning to disjoint development widths and tasks. Do not tune after inspecting scored output.
3. Use the identical model, tokenizer, context cap, numerical mode, feedback specification and candidate grammar in every arm.
4. Preserve the public incumbent if no proposal passes.
5. No task-specific prompts, seeds, hardcoded solutions or model-visible reference constructions.
6. No TDB training, policy selection or prompt optimization.
7. No hidden test feedback, including aggregate pass rates, during search.
8. No excluding difficult tasks, failed generations, timeouts or malformed outputs.
9. No early termination after the first research-friendly result.
10. Record every attempted candidate, verified improvement, counterexample, rejected publication and budget charge.
11. Report the deterministic algorithmic control independently.
12. Hash the preregistration and append dated amendments before further execution whenever its contract changes.

The original proposed `1–3 s` Podman comparison and `0.34 ms` fork measurement cannot form an arena speedup claim. Time the complete tested systems.

---

# 17. Exact three-arm experiment

## 17.1 Common configuration

| Parameter | Proposed frozen value |
|---|---|
| Model | `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf` |
| File size | 17,090,276,672 bytes |
| GGUF metadata digest | `87121467dee16160e5678be823187079784ccda8f20d3ad2f77a77739581a148` |
| GPU | Existing single RTX 3090 |
| Context | 12,288 |
| KV | Flat, folded global |
| Training | None |
| Primary sampling temperature | 0.7, all arms |
| Primary burst | `B=8,D=128` for parallel arms |
| Bootstrap | 4,000 paired resamples |
| Bootstrap seed | 20261016 |
| Task unit | One complete frozen task |
| Default CPU verification concurrency | Eight workers |

The GGUF digest above is from the local Hugging Face metadata file. I did not independently read and hash the 17 GB model under the requested metadata-only inspection constraint. Require file-digest verification at campaign preparation.

### Arm 0 — Flat sequential refinement

`B=1`, using the same session, sampler and public oracle.

The model receives:

- The task specification.
- Current best candidate.
- Public verification outcome.
- A bounded, deterministic amount of recent failure feedback.

Allow ordinary sequential improvement and incumbent preservation. A baseline denied feedback would be unnecessarily weak.

Use a bounded flat context with the same deterministic context-renewal rule as the other arms. Count all resulting prefills.

### Arm 1 — Naive parallel Best-of-N

`B=8`, stock routing, independent sampling streams, temperature 0.7.

Generate complete candidate edits from the unchanged original task and starting network. Verify every candidate. Preserve the best verified candidate seen for scoring.

Do not condition subsequent generations on the best candidate or propagate failed-branch evidence.

This isolates parallel sampling while preserving the ability to produce any valid solution in one response.

### Arm 2 — Full Minsky-Omega

`B=8`, using the same stochastic sampling implementation for the primary experiment.

- Lane 0 uses the unbiased policy.
- Lanes 1–7 use the existing orthogonal AIM-516 bank.
- Initial `alpha=0.35`.
- Layer band 6–24, `mu=15`, `sigma=4`.
- Preserve an unbiased lane throughout.
- Record failed-route samples and compile a repulsive policy at a preregistered generation boundary.
- Use the C11 evidence store, checked counterexamples and proof obligations.
- Publish one strictly improved candidate through `LlbOmegaTx`.

For a first fixed repulsive condition, reuse the existing strong-censor diagnostic parameters `eta=4.0`, `max_abs=2.0`. Treat this as an aggressive experimental policy requiring its own ablation. The W1-A receipt measured 18/32 changed greedy outputs, not a corresponding gain in solve rate.

### Why the primary temperature is matched

Comparing deterministic Agency generation against a stochastic baseline that performs eight extra full-vocabulary projections would confound search quality with sampler implementation.

Use the common temperature-0.7 route for the primary three-arm comparison. Evaluate the pure greedy Agency proposal separately.

---

## 17.2 Two independently matched budgets

Run the same 20 tasks under both conditions.

| Campaign | Per-task budget | Primary purpose |
|---|---:|---|
| **T — generated work** | 4,096 physical decode rows | Does the architecture extract more value per generated token? |
| **W — elapsed time** | 24.000 seconds | Does the complete system solve more within real time? |

These are proposed engineering budgets for this campaign.

Under the token condition, all three arms may use the complete 4,096-row allowance. A full-width burst costs 1,024 rows. Shorter bursts and early global termination release only work that was never launched.

Do not treat an inactive lane's physically executed row as free.

Under the wall condition, include:

- Task prefill.
- Sampling and synchronization.
- Verification.
- Workspace preparation.
- Policy updates and feedback.
- Transaction preparation and commit.
- Any recovery, replay or context renewal.

Warm the common model and compile the runtime before starting scored tasks. Report cold-start time separately.

Only a complete verified publication acknowledged by the deadline counts. Discard the result of an unfinished batch while retaining its consumed work in the receipt.

If an arm exhausts the context, reconstruct the same canonical current problem record according to a frozen policy. Charge the prefill. The remaining physical ring slack does not eliminate global context exhaustion.

---

## 18. Verdict Gates v2 for the arena

The house's [Verdict Gates v2](/home/omen/agent-lib/entries/verdict-gates-v2.md), [tolerance doctrine](/home/omen/agent-lib/TOLERANCE-DOCTRINE.md) and [ELPIS-MARGINS.md](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md) establish paired testing, numerical quality classes, practical margins and a documented flip policy.

They do not specify an existing universal superiority threshold for novel algorithm-discovery tasks. The following are my proposed preregistered extensions.

### 18.1 Primary outcomes

Define a binary solve for task \(i\):

\[
S_i =
1[\text{complete verification passes and }C_i\le T_i].
\]

Define normalized optimization gain:

\[
G_i=\frac{C_{0,i}-C_i}{C_{0,i}}.
\]

The unchanged valid starting network scores zero gain. An invalid proposal cannot displace it.

Maintain an independent hidden audit of the exact incumbent history.

Report:

- Verified solve rate.
- Mean normalized comparator reduction.
- Median and mean final comparator cost.
- Depth of final verified networks.
- Percentage beating the deterministic construction.
- Public-versus-hidden disagreement count.
- Physical tokens per verified solve.
- Wall time per verified solve.
- Time and generated tokens to first threshold-reaching verified incumbent.

### 18.2 Paired statistics

For each baseline \(A\in\{0,1\}\) and each budget:

\[
\Delta_S=\operatorname{mean}(S_2-S_A),
\qquad
\Delta_G=\operatorname{mean}(G_2-G_A).
\]

Resample the same 20 task indices across every arm and metric. Preserve paired observations, including failures.

Report both ordinary paired intervals and a sensitivity analysis resampling width groups. Five related network widths are a weak basis for claims of broad cross-domain generalization.

For solve-rate superiority:

- \(w\) is the number solved only by Arm 2.
- \(l\) is the number solved only by the comparator.

\[
p=P[\operatorname{Bin}(w+l,0.5)\ge w].
\]

Use exact one-sided McNemar for the preregistered directional superiority claim. Also print the two-sided value for comparison with historical TB20 reports.

### 18.3 Proposed decision table

| Outcome | Strong PASS | KILL or integrity failure |
|---|---|---|
| Structural legality | All transaction, proof and accounting invariants pass. | Any accepted invalid result, mixed generation, foreign resource or budget overrun. |
| Verified solves | Net improvement ≥2/20, paired CI90 lower bound >0, one-sided McNemar `p<0.0125`. | Paired upper bound <0 with significant reverse-direction loss. |
| Optimization gain | Paired CI90 lower bound of \(\Delta_G\) ≥0.05, meaning five additional percentage points of starting comparator cost saved. | Paired upper bound ≤−0.05. |
| Task quality preservation | V-G4 paired relative score CI90 lower bound ≥−1% against each applicable baseline. | V-G4 point outside the declared tolerance. |
| Time efficiency | Upper CI90 of time-to-solution ratio ≤0.90. | Point ratio >1.15 without a verified quality advantage. |
| Token efficiency | Upper CI90 of physical generated tokens per solve ratio ≤0.90. | Point ratio >1.15 without a verified quality advantage. |
| Certified default eligibility | No structural failure and all predeclared primary conditions pass. | Any structural failure. |

The proposed 10% efficiency target is materially above the ≤1% gains that the [elpis margin evidence](/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md) treats as insufficient to justify instability. The 15% regression boundary follows the existing cognition campaign's wall safeguard.

Apply V-G4 only to a meaningful nonnegative task score with a nonzero comparator denominator. For zero-baseline cases, report the paired absolute difference and mark the relative statistic undefined.

Separate **quality preservation** from **superiority**. A floor-identical candidate must pass the quality control. It cannot earn a superiority claim by tying.

### 18.4 Avoid survivor bias

Do not calculate efficiency solely over tasks that happened to solve.

For token-budget time-to-solve, censor unsolved tasks at 4,096 generated rows. For wall-budget time-to-solve, censor unsolved tasks at 24 seconds.

Report restricted mean time or work to solution over the entire paired cohort.

Also compute:

\[
\text{physical tokens per solve}
=
\frac{\sum_i\text{all charged generated tokens}_i}
     {\sum_i S_i}.
\]

Use the same definition for wall seconds per solve. If an arm obtains zero solves, the corresponding efficiency ratio is undefined or infinite. Never turn it into zero.

### 18.5 Overall architectural classification

| Verdict | Required evidence |
|---|---|
| `PASS_POWER` | Strong solve and optimization advantage over both baselines under both budgets, with valid structural gates. |
| `PASS_SEARCH_EFFICIENCY` | Quality preservation against both controls and strong efficiency improvement under the registered conditions. |
| `PASS_SILICON_ONLY` | Parallel generation wins against flat execution, with no established structured-search advantage over Best-of-N. |
| `UNRESOLVED` | Valid experiment with insufficient paired evidence. |
| `KILL_POLICY` | Confirmed quality, cost or integrity failure for a particular policy. |
| `INVALID` | Broken oracle, incomplete accounting, hidden leakage, uncontrolled route changes or incomplete task pairing. |

### 18.6 The statistical limitation of 20 tasks

With zero losses, the exact test gives:

| Arm 2 exclusive wins | One-sided McNemar |
|---:|---:|
| 2 | 0.250000 |
| 4 | 0.062500 |
| 5 | 0.031250 |
| 6 | 0.015625 |
| 7 | **0.0078125** |

At the proposed familywise threshold, seven exclusive wins with zero losses are sufficient. Six are insufficient.

Even if the true probability of a treatment-only win were 30% and losses were impossible, the probability of observing at least seven wins in 20 tasks would be approximately 39.2%.

I calculated that probability directly from the binomial distribution.

**Today's 20-task campaign is a discovery experiment for substantial effects.** A modest genuine architectural improvement may remain unresolved. It cannot support an unconditional claim of general research superiority.

Predeclare an independent follow-up population before expanding the campaign. Repeated stochastic seeds improve within-task measurement but do not create additional independent problem classes.

---

## 19. Ablations that establish causality

The three primary arms answer whether the complete architecture is useful. They cannot identify the cause of a win.

Run the following ablations in the specified order when the primary campaign is complete.

| Ablation | Change | Question answered |
|---|---|---|
| `A2-R` | Retain transactional ratchet and feedback, disable AgencyBank. | Does stateful refinement alone explain the gain? |
| `A2-H` | Retain Hadamard routing, disable repulsive updates. | Does negative routing feedback add value? |
| `A2-G` | Use greedy Agency generation. | Can structured routing replace sampling cost? |
| `A2-E` | Retain incumbent state, omit historical counterexample propagation. | Does checked negative evidence improve search? |
| `A2-T` | Keep the same search decisions with a transient, non-durable local state implementation for timing only. | What does durable publication cost? |
| `A2-B4` | Use B=4, D=256 under identical physical budgets. | Is proposal completeness worth reduced width? |

Do not remove correctness checks from any scored arm.

For each ablation, record:

- Distinct token trajectories.
- Distinct canonical networks.
- Distinct verified networks.
- Verified improvements per 1,024 charged rows.
- Repeated failure rate.
- Counterexamples reused.
- Transaction and verification wall fractions.
- Cost of the best independently verified incumbent.

Eight unique trajectories that produce eight equivalent algorithms establish linguistic diversity only.

---

# 20. Three-builder execution plan

## Builder 1 — `builder-distributed`

**Own C6-TX.**

| File | Deliverable | Added LOC cap |
|---|---|---:|
| `host/llb_omega_tx.h` | Ownership, state machine, recovery records, coordinator API. | 750 |
| `host/llb_world_stm.h` | Locked phase extraction, monotonic reopening, synchronization ordering. | 300 |
| `host/llb_oecp2.h` | Coordinated publication entry points and evidence binding. | 120 |
| W4 orchestration wrapper | Remove snapshots and wire master transaction API. | 220 |
| W4 E2E and recovery tests | Ownership swaps, corruption, crash and restart matrix. | 650 |
| Bridge exports and loader | Master header authority and digest-pinned `.so`. | 100 |

First milestone is a working single-winner `M=8,r=5` CPU transaction. Then crash recovery. Then zero-copy transfer.

Use the existing 13-header compilation and W4 fixture as the starting point.

## Builder 2 — `builder-silicon`

**Own C6-SILICON and all GPU scheduling.**

| File | Deliverable | Added LOC cap |
|---|---|---:|
| `tests/gemma4_retree_bench.c` | CPU suffix preflight and exact differential repair. | 65 |
| `tests/test_qwen_gdn_unroll.c` | Raw event persistence. | 55 |
| `tests/gemma4_suffix_batch.c` | Teacher-forced full-logit probe route. | 220 |
| `tests/gemma4_minsky_session.c` | Batch JSONL extension. | 250 |
| `host/llb_gemma4_suffix_batch.h` | Prefix-safe promotion and anchor restoration. | 85 |
| `omega/c6_silicon/judge_quality.py` | Full v2 adapter, calibration and receipt emission. | 200 |
| `omega/c6_silicon/replay_gdn.py` | Native bootstrap reconstruction. | 100 |

Run GPU experiments serially under both house locks, using the blocking 30-second acquisition pattern. Do not interfere with other lanes.

Prove all eight winner promotions, staggered stops, ring wrap, immediate new burst, abort restoration and independent sampling before delivering the session to the arena.

## Builder 3 — `scholar-classics` with `scout-frontier`

**Own C6-ARENA.**

| File | Deliverable | Added LOC cap |
|---|---|---:|
| `omega/c6_arena/tasks.py` | Frozen task manifest and construction digest. | 120 |
| `omega/c6_arena/network_oracle.py` | Exact bit-parallel verifier and counterexamples. | 180 |
| `omega/c6_arena/export_c11.py` | Canonical C emitter and independent held-out grader. | 180 |
| `host/llb_proof_dag.h` | Two network checker kinds and dispatch. | 180 |
| `omega/c6_arena/run.py` | Three arms, budgets, immutable event receipts. | 350 |
| `omega/c6_arena/judge.py` | Paired outcomes, confidence intervals and verdicts. | 220 |
| `omega/c6_arena/PREREG.md` | Frozen thresholds, task and tool commitments. | 100 |

The scholar owns the exact oracle and proof semantics. The scout independently checks the baseline constructions, experimental design and failure attribution.

Do not let the model controller author its own verifier.

---

## 21. Execution timeline

These are planning estimates. They are not commitments based on measured Ceiling 6.0 throughput.

| Elapsed | Distributed | Silicon | Arena |
|---|---|---|---|
| 0–20 min | Ownership and publication API | ReTree fix and raw timing writer | Manifest, baseline and exact oracle |
| 20–55 min | WorldSTM phase split and decision record | Batch bridge and terminal anchors | Three-arm harness and deterministic grader |
| 55–90 min | W4 swaps, recovery and crash tests | CPU differential, GPU smoke and quality collection | Synthetic controls and frozen preregistration |
| 90–120 min | Cross-resource retests | Numerical verdict, GDN and lifecycle receipts | Live session integration |
| 120–180 min | Independent recovery review | Exclusive GPU campaign | Primary paired runs and verdict |

### Physical runtime estimate

Using historical aggregate throughput alone, the 4,096-row campaign across all 20 tasks and three arms requires approximately

\[
20(4096)
\left(
\frac1{138.501}
+\frac1{490.223}
+\frac1{491.237}
\right)
=925.35\text{ seconds}.
\]

That is approximately 15.4 minutes of idealized generation.

The wall-matched campaign contributes another 24 minutes for 60 task-arm executions at 24 seconds apiece.

**The idealized combined arena duration is approximately 39.4 minutes**, excluding model startup, sampling overhead, quality batteries, verification and scheduling.

The full three-hour schedule is aggressive. A true durable coordinator, checked proof integration and quality collection may exceed it.

If time runs short, complete and certify the individual components, run the preregistered development smoke, and leave the full campaign pending. Do not compress the task suite after seeing results.

---

## 22. Ruthless Via Negativa cuts

Do not build any of the following during this pass.

| Cut | Reason |
|---|---|
| New speculative KV allocator | The existing 1,024-slot slack supports the target bursts. |
| Generalized distributed consensus | One local coordinator and one durable decision suffice for this deployment. |
| Neural-state merge of independently generated siblings | Conflicts with the single-trajectory ownership invariant. |
| Full Qwen innovation chains beyond M=8 | Unnecessary for the first transaction fixture or Gemma arena. |
| Learned branch selection or RLVR | No trustworthy live policy dataset exists yet. |
| A new general-purpose agent framework | The existing session server and C11 interfaces provide the required substrate. |
| General C compiler sandbox for arbitrary model programs | A bounded edit grammar and trusted C emitter give a stronger executable correctness contract. |
| New proof-assistant installation or Mathlib campaign | Lean 4.16 core is already usable for a future controlled experiment. |
| Arbitrary network-discovery novelty claims | Competent deterministic constructions already meet the proposed solve thresholds. |
| Full TB20, SWE-bench and AIME reruns during initial closure | They consume the window without isolating the intended mechanism. |
| A new CUDA sampling kernel before measuring the existing route | First establish the actual projection and host-sampling cost. |
| Dashboard, visualization or polished publication | The immediate deliverables are working code, immutable receipts and a defensible ledger. |

One additional cut deserves emphasis.

**Do not make every primitive mandatory for a positive result.** If the exact verifier renders a proof cache redundant, remove that cache from the shipping policy and retain its measured negative ablation. If world durability costs more than it saves for tiny networks, keep the exact transaction primitive for workloads that require it and report its real cost here.

That is the purpose of the experiment.

---

## SUMMARY

| Track | Architectural decision | Exact primary files | Proposed added LOC cap | Frozen acceptance |
|---|---|---|---:|---|
| **C6-TX** | Coordinator-owned branch capability, immutable resource seals, single durable commit decision, recoverable installation. | `host/llb_omega_tx.h`, `llb_world_stm.h`, `llb_oecp2.h`, W4 wrapper/E2E, evidence exports. | 2,140 including tests | Zero cross-worker substitutions, zero mixed epochs, monotonic restart, repeated recovery, genuine one-bit detection, no copied W4 headers. |
| **C6-SILICON** | Full suffix encoding, paired numerical battery, raw GDN timings and prefix-safe persistent generation. | `gemma4_retree_bench.c`, `test_qwen_gdn_unroll.c`, `gemma4_suffix_batch.c`, `gemma4_minsky_session.c`, suffix header and judges. | 975 including adapters | 8/8 distinct states, 128/128 continuation IDs, 2,304-position complete v2 PASS, 135 raw samples independently reconstructed, all-lane EOS/promotion, exact physical charging. |
| **C6-ARENA** | Verified comparator-network optimization with checked counterexamples, C11 export and monotonic incumbent improvement. | `omega/c6_arena/{tasks,network_oracle,export_c11,run,judge}.py`, `llb_proof_dag.h`, `PREREG.md`. | 1,330 including preregistration | 20 frozen tasks, three arms, 4,096 physical decode rows and 24-second campaigns, paired CI90, exact McNemar, no hidden feedback, independent algorithmic control. |

**Release the builders against these interfaces.**

The decisive experiment is whether retaining and improving verified state produces more solved tasks per physical budget than independent parallel sampling on the same silicon.

The existing engine has already demonstrated aggregate throughput. Ceiling 6.0 must demonstrate that it can reliably convert that throughput into better verified outcomes.