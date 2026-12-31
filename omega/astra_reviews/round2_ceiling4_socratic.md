# ASTRA ROUND 2 — Pre-GPU audit and architectural inversion

**Verdict on `W2-3 @ 3589fa4` — `NEEDS-FIX`.**

The most important CUDA mechanisms survive the audit. The ancestor masks are correct, RoPE uses logical depth, the compactor is race-free under the current allocation contract, and the winning hidden-state row is selected correctly.

The blocking defects are in verification, runtime-state contracts, and performance accounting. The current benchmark can return success after a failed sibling-isolation check or a detected DualGate KV mutation. Its throughput experiment also cannot establish the claimed break-even advantage.

**My Wave 3 recommendation is deferred GDN state commitment.** Preserve the original recurrent state, record the rounded rank-one updates already computed during verification, and materialize only the accepted prefix. This eliminates inverse conditioning, sparse checkpoint selection, and full-state speculative snapshots from the same mechanism.

I modified no files, ran no GPU commands, and acquired no GPU locks. All additional experiments below were CPU-only and executed in memory.

---

## 1. Evidence and reproducibility

I verified the requested checkout at `3589fa4bc18444627ac8b160e0695c15318cb5c3`. The source and scratch-binary hashes match the recorded receipt.

For compact, precise references throughout this review, I use these path abbreviations.

| Reference | Exact path |
|---|---|
| `T` | `/home/omen/worktrees/eureka-minsky-omega-mtp` |
| `H` | [T/host/llb_gemma4_retree.h](./host/llb_gemma4_retree.h) |
| `K` | [T/host/llb_gemma4_retree.cuh](./host/llb_gemma4_retree.cuh) |
| `B` | [T/tests/gemma4_retree_bench.c](./tests/gemma4_retree_bench.c) |
| `M`, `MC` | [T/host/llb_gemma4_mtp.h](./host/llb_gemma4_mtp.h), [T/host/llb_gemma4_mtp.cuh](./host/llb_gemma4_mtp.cuh) |
| `G`, `GC` | [T/host/llb_gemma4.h](./host/llb_gemma4.h), [T/host/llb_gemma4.cuh](./host/llb_gemma4.cuh) |
| `S` | `/home/omen/worktrees/eureka-minsky-omega/host/llb_gemma4_suffix_batch.h` |
| `D` | `/home/omen/worktrees/eureka-minsky-omega-dist` |
| `J` | `/home/omen/worktrees/eureka-minsky-omega-join/host/llb_kv_view.h` |
| `L` | `/home/omen/worktrees/minsky-omega-lab/omega` |
| `R` | [L/receipts/w2-retree-dualgate/w2_retree_cpu_receipt.json](../minsky-omega-lab/omega/receipts/w2-retree-dualgate/w2_retree_cpu_receipt.json) |
| `U` | [minsky-omega-lab/experiments/gemma4_v2_upgrades/receipts/gemma4_mtp_receipt.json](../minsky-omega-lab/experiments/gemma4_v2_upgrades/receipts/gemma4_mtp_receipt.json) |
| `BP` | [L/dossiers/wave2_ceiling3_blueprints.md](../minsky-omega-lab/omega/dossiers/wave2_ceiling3_blueprints.md) |

### Independent verification results

| Check | Result | Method and evidence |
|---|---:|---|
| Recorded source hashes | 6/6 match | SHA-256 against `R:283–290` |
| Recorded scratch artifacts | 8/8 match | SHA-256 against `R:291–300` |
| Existing C11 CPU suite | **49/49 PASS** | Re-executed `/tmp/minsky-omega-build/w2-retree-dualgate/gemma4_retree_cpu_clang --cpu-test` |
| Recorded offline CUDA compilation | 18/18 zero spill | `R:25–213`, maximum 80 registers and 20,544 B shared memory |
| Independent topology and ring enumeration | **59,392/59,392 PASS** | Parsed `H:121–156`, enumerated every possible winner and ring residue |
| Independent full-width attention | **1,218/1,218 PASS** | FP16 KV storage, FP64 attention arithmetic, actual GGUF frequencies and scalar weights |
| Deliberately incorrect query position | **756/756 detected** | Replaced logical depth with physical row wherever they differ |
| Proposed GDN update-log differential | **576/576 bit-identical** | CPU emulation of eight-lane reduction, rounded multiplication and `fmaf`, 73,728 scalar comparisons |

The last four results are read-only diagnostic experiments reported here. They have no newly persisted receipts because of your explicit filesystem restriction. They are independent corroboration, not preregistered promotion results.

The governing verdict rules are `~/agent-lib/entries/verdict-gates-v2.md:21–33`, `~/agent-lib/TOLERANCE-DOCTRINE.md:9–24`, and `~/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md:13–31`.

---

# MISSION A — W2-3

## 2. Ancestor-masked attention and positional algebra

### 2.1 The actual GGUF confirms the assumed geometry

I read the tensor directory and relevant FP32 values directly from `/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, without loading the model runtime.

The file contains 658 tensor descriptors. Its metadata confirms 30 layers, 16 query heads, 25 SWA layers with eight KV heads, and five global layers with two KV heads.

| Global layer | Exact scalar \(c_\ell\) | GGUF tensor byte offset |
|---|---:|---:|
| 5 | 0.062255859375 | 3,611,214,880 |
| 11 | 0.06005859375 | 6,824,829,152 |
| 17 | 0.0634765625 | 10,038,443,424 |
| 23 | 0.0634765625 | 13,252,057,696 |
| 29 | 0.0615234375 | 16,465,671,968 |

All 512 coordinates of each respective `attn_k_norm.weight` have the same value.

The `rope_freqs.weight` tensor at byte offset 15,833,472 contains 64 leading ones and 192 values approximately equal to \(10^{30}\). `G:1024–1046` converts those latter entries to zero inverse frequency.

Consequently, the actual global rotation operates on NeoX coordinate pairs

\[
(p,p+256),\quad 0\le p<64.
\]

That is precisely 128 of 512 dimensions, or **25%**.

One qualification matters for future model support. The loader defaults to unit frequency multipliers if the tensor is missing. The 25% property is established for this GGUF, and should be asserted before activating a specialized 64-pair kernel.

### 2.2 All four topology descriptors are mathematically correct

`H:93–118` computes

\[
d_0=0,\qquad A_0=1,
\]

\[
d_m=d_{\operatorname{parent}(m)}+1,\qquad
A_m=A_{\operatorname{parent}(m)}\lor 2^m.
\]

Every parent precedes its child. Induction gives exactly the ancestor chain including the node itself.

I reconstructed the canonical descriptors directly from `H:121–156`.

| Topology | Depths, in row order | Ancestor mask bytes, hexadecimal |
|---|---|---|
| `LIN4` | `0 1 2 3 4` | `01 03 07 0F 1F` |
| `TREE5_2` | `0 1 1 2 2 3 4 5` | `01 03 05 0B 15 2B 6B EB` |
| `TREE6_1` | `0 1 1 2 3 4 5 6` | `01 03 05 0B 1B 3B 7B FB` |
| `TREE4_2_1` | `0 1 1 2 2 3 2 4` | `01 03 05 0B 15 2B 43 AB` |

For example, `TREE5_2` node 7 has mask `0xEB`. The visible rows are exactly \(0,1,3,5,6,7\). Both alternative-branch rows 2 and 4 are excluded.

**PASS for all canonical topologies.**

### 2.3 SWA rotation, storage and cutoff

Let \(P=\texttt{pos0}\). Node \(m\) has logical position \(p_m=P+d_m\) and physical scratch slot \(s_m=(P+m)\bmod2048\).

The expected equations are

\[
Q_m=R_{p_m}\operatorname{RMSNorm}_Q(q_m),
\]

\[
K[s_m]=\operatorname{FP16}
\left(R_{p_m}\operatorname{RMSNorm}_K(k_m)\right).
\]

The implementation follows them.

| Operation | Source | Verdict |
|---|---|---|
| Logical depth extraction | `K:675–678` | PASS |
| Query rotation | `K:683–695` | PASS |
| Stored SWA key rotation | `K:703–713` | PASS |
| Unrotated normalized V | `K:716–723` | PASS |
| SWA lower cutoff | `K:777–780` | PASS |
| Mask before tree KV loads | `K:813–818` | PASS |
| Host dispatch and window argument | `H:1074–1104` | PASS |

Specifically,

\[
k_{\min}(m)=\max(0,P+d_m-1023).
\]

At a mature context, the prefix contributes \(1023-d_m\) rows and the ancestor chain contributes \(d_m+1\). Their sum is exactly 1024.

There is no missing SWA cutoff inside the tree loop. The maximum canonical depth is six, so every admitted tree ancestor necessarily lies inside the 1024-token window.

### 2.4 Folded global attention

Let \(v_r\) denote the normalized, unrotated FP16 value. The folded score is

\[
\begin{aligned}
s_{mr}
&=(c_\ell R_{p_m}q_m)^\top R_{p_r}v_r\\
&=c_\ell q_m^\top R_{p_r-p_m}v_r.
\end{aligned}
\]

The corresponding output is

\[
o_m=
\frac{\sum_{r\in\mathcal V_m}e^{s_{mr}}v_r}
{\sum_{r\in\mathcal V_m}e^{s_{mr}}}.
\]

`K:725–763` rotates Q at \(P+d_m\), multiplies by the verified layer scalar, and writes unrotated V.

`K:894–917` rotates prefix keys at their original logical positions.

`K:919–944` first tests the ancestor bit, then loads the physical tree row \(P+r\), and rotates its reconstructed K at \(P+d_r\).

The four-warp online-softmax merge at `K:830–846,947–966` rescales partial numerators and denominators by their respective maxima. This is the correct stable reduction.

**PASS for folded positional algebra and mask ordering.**

### 2.5 Independent numerical check and remaining exactness issue

The recorded CPU oracle at `B:319–337,353–475` uses `HD=64`, \(P=12\), and 16 rotating pairs out of 32. That exercises **50%** rotary coverage. It also reuses the same rotated query in both comparison arms.

I independently tested the actual 256-dimensional SWA geometry and all five 512-dimensional folded scalar configurations at

\[
P\in\{1,1023,1024,2046,2047,2048,4088\}.
\]

The 29 possible canonical rows across four topologies yield

\[
29\times7\times6=1,218
\]

comparisons. Every masked result matched its independently assembled serial ancestor path. The wrong-position negative control changed every applicable result.

**One floating-point distinction remains.** `K:798,814,895,920` restarts the tree-key enumeration using warp \(r\bmod4\). The linear baseline at `MC:1698,1776` assigns keys continuously from the beginning of the attention interval.

For identical reduction ordering relative to linear FlashPrefill, the tree phase should assign each visible row to

\[
w=(P+d_r-k_{\min})\bmod4
\]

and process matching rows in increasing logical order.

The current code preserves the mathematical attention function. Floating-point addition is nonassociative, making strict logit equality across topologies unproven. Even the linear verifier and single-token split-K decoder have distinct reduction structures.

**Recommendation:** add a reduction-order-matched diagnostic implementation. Keep structural sibling independence exact. Evaluate other numerical differences under the class-specific tolerance rules.

---

## 3. Winner-path KV compaction

### 3.1 Critical concurrency finding — PASS

I examined the CUDA compactor at `K:976–995` against its launch at `H:1443–1449`.

The launch uses

\[
\operatorname{gridDim}=(N_{\rm buffers},1,1),\qquad
\operatorname{blockDim}=(256,1,1).
\]

Each block owns an entire independent KV allocation.

| Allocation | Buffers | Bytes per row per buffer | `uint4` elements |
|---|---:|---:|---:|
| SWA K | 25 | 4,096 | 256 |
| SWA V | 25 | 4,096 | 256 |
| Folded global V | 5 | 2,048 | 128 |
| **Total** | **55** | **215,040** | **13,440** |

The buffer table is assembled at `H:579–620`. Distinct flat allocations originate at `G:1145–1166`.

The crucial kernel structure is

```cpp
int bi = blockIdx.x;
int tid = threadIdx.x;

for (int k = 1; k < path_len; k++) {
    int src_idx = ...;
    if (src_idx == k) continue;

    // Resolve source and destination.
    for (int i = tid; i < ru4; i += 256)
        dst[i] = src[i];

    __syncthreads();
}
```

| Lines | Concurrency interpretation |
|---|---|
| `K:981–984` | Block selects its unique buffer |
| `K:985` | Every thread executes path positions sequentially |
| `K:986–987` | Skip condition is block-uniform |
| `K:988–989` | Physical wrap is applied separately to source and destination |
| `K:990–992` | Each thread exclusively owns its vector columns |
| `K:993` | All reads and writes of the current move complete before the next move |

The dangerous example \(0\rightarrow2\rightarrow4\) executes as follows.

| Step | Operation |
|---|---|
| \(k=1\) | Read row 2, write row 1 |
| Barrier | All threads have completed the row-2 read |
| \(k=2\) | Read row 4, write row 2 |

No cross-block ordering is required because blocks operate on distinct allocations.

### 3.2 Ring-wrap proof

For any future move \(j>k\),

\[
\operatorname{path}[j]\ge j>k.
\]

Therefore, the current destination \(k\) cannot equal an unread future source.

Modulo addressing preserves this ordering argument over the active scratch interval because \(M\le8<2048\). Two distinct offsets within that interval cannot alias modulo 2048.

For \(P=2047\), the same example becomes

\[
1\rightarrow0,\quad 3\rightarrow1
\]

in physical ring slots. The intervening barrier protects slot 1.

The earliest live prefix and latest speculative write span

\[
(W-1)+M=1023+8=1031\le2048.
\]

`G:1385–1399` enforces the applicable ring-capacity condition. `H:1269–1276` validates the global context bound.

My independent enumeration covered every ring residue and every possible winning row across all four descriptors.

**No inter-block, inter-warp or wrap-induced compaction race exists under the current flat, nonaliasing allocation contract.**

### 3.3 Physical cost

Each moved folded row generates

\[
2(215040)=430080\text{ B}
\]

of logical read-plus-write traffic.

| Topology | Maximum moved rows | Maximum traffic | Ideal time at 936 GB/s |
|---|---:|---:|---:|
| `LIN4` | 0 | 0 B | 0 |
| `TREE4_2_1` | 3 | 1,290,240 B | 1.38 µs |
| `TREE5_2` | 4 | 1,720,320 B | 1.84 µs |
| `TREE6_1` | 5 | 2,150,400 B | 2.30 µs |

The bandwidth ceiling follows `L/astra_reviews/round0_raw_astra.md:741`. Launch overhead, barriers, low grid occupancy and synchronization remain additional costs.

The compactor requires zero temporary KV storage. The full ReTree runtime nevertheless allocates **452,520 B** of additional folded-mode device scratch, summed from `H:549–569,607–620`. The existing MTP assistant has another 1,277,152 B of scratch according to `U:12–15`.

These are separate accounting categories.

---

## 4. Winning hidden state, B=2 drafting and graph capture

### 4.1 The hidden-state anchor is correct

`H:196–240` walks verified predictions down the actual child edges. It stores the final tree row in `winner_node`.

`H:1451–1457` performs

\[
P'=P+a+1,
\]

\[
h_{\rm anchor}'=
\texttt{hidden}[\,\texttt{winner\_node}\,].
\]

The default hidden convention is post-output-normalization, established at `M:577`. The copy size is

\[
2816\times4=11264\text{ B}.
\]

Two concrete examples settle the issue.

| Accepted path | Accepted drafts | Winning row | Correct byte offset |
|---|---:|---:|---:|
| `0 → 2 → 4` | 2 | 4 | 45,056 |
| `0 → 1 → 6` | 2 | 6 | 67,584 |

A clarification to the proposed adversarial example is useful. In the implemented descriptors, node 4 is the depth-two continuation of `b1`. Node 6 is `c2`, the secondary depth-two child of `a1` in `TREE4_2_1`. See `H:1377–1386,1409–1419`.

Both cases use the correct source row.

The bonus is the token predicted by that winning row. It becomes the pending input for the next verification step.

**PASS.**

### 4.2 B=2 assistant isolation

`M:577–602,697–702` establishes the fixed-position borrower convention. The first three assistant layers read target SWA layer 28, and the fourth reads global layer 29.

The assistant uses the pair

\[
(p_q,p_{\rm lastKV})=(P-1+\texttt{offset},P-1),
\]

with default offset zero. `H:1349–1350` follows the baseline at `M:1034–1043`.

This is intentionally different from target verification. The assistant advances through feedback, without appending its own KV.

| Resource | Isolation mechanism | Source |
|---|---|---|
| Input tokens | Two distinct `int32` entries | `H:844–855` |
| Combined embedding and feedback | 22,528 B stride | `H:848–862,972–978` |
| Hidden states and normalization | Separate batch rows | `K:303–429` |
| GEMV and MLP | Shared weight loads, independent accumulators | `K:148–169,431–548` |
| Attention Q | Per-branch Q offset | `H:881–883` |
| FlashDecode temporary storage | Ordered decode and reduction on the same stream | `H:881–903` |
| Top-two logits | Separate partial arrays and merges | `K:552–657`, `H:940–958` |
| Feedback | Separate destination slots | `H:1006–1010,1382–1386` |

The two branches deliberately share `fb0` as their parent feedback. Neither writes the other's hidden-state row.

The largest B=2 Q buffer is \(2\times8192\times4=65,536\) B. The largest Q8 activation buffer is \(2\times256\times40=20,480\) B. Both agree with `H:559–562`.

**PASS for serialized use of one runtime and stream.** Concurrent external callers sharing the same `G4MtpRuntime` are unsupported.

One numerical distinction deserves a differential test. `K:121–135` and `K:154–167` accumulate Q8 terms in different FMA orders. B=2 may therefore draft slightly different tokens from two B=1 calls. This is acceptable under the draft-only contract once target independence is demonstrated.

### 4.3 Graph capture

The position and token values are staged outside the captured graphs. The graph kernels consume persistent device pointers.

- B=1 uses `H:767–815`.
- B=2 uses `H:963–1011`.
- The four target topologies use `H:1277–1317`.
- Target verification checks packed depths and masks before reusing a captured graph at `H:1284–1289`.

Unlike the linear verifier at `M:1358–1363,1400–1408`, ReTree leaves the target cursor unchanged during verification. It commits the new cursor after acceptance through `H:1451–1452` and `G:1450–1458`.

That distinction is correct.

**The graph-key contract is incomplete**, as detailed below.

---

## 5. Blocking defects and required fixes

I would withhold GPU promotion until the following defects are addressed.

### P0 — The benchmark can falsely certify sibling isolation

**Locations:** `B:868–894,921–923,1003,1020`, `H:1223–1255`.

The test compares six maximum values and six winning token IDs for one `TREE5_2` mutation.

`B:894` correctly returns failure if either the IDs differ or the maximum-value differences are nonzero.

`B:1003` discards that return code.

A counterexample is immediate.

| Quantity | Original | Poisoned |
|---|---:|---:|
| Winning token | 100 | 101 |
| Maximum logit | 12.0 | 12.0 |
| Reported difference | | 0.0 |

The isolation function fails. Stage A can still pass because `sib_diff == 0`.

Furthermore, `fabsf(NaN)` followed by `if (d > max_d)` can leave `max_d` unchanged.

**Required fix**

1. Propagate the function return value explicitly.
2. Reject nonfinite values before computing differences.
3. Compare every unaffected row for every topology and corruption direction.
4. Expose diagnostic full logits or compare complete final hidden rows before the LM head.

Six full FP32 logit rows cost

\[
6\times262144\times4=6,291,456\text{ B}
\]

per captured diagnostic result. That is entirely affordable in an untimed verification arm.

### P0 — DualGate mutation or execution failure does not fail `--bench`

**Locations:** `B:724–748,927–943,1081–1148`.

Stage C ignores the return codes from reset, prefill and every call to `g4_dualgate_probe_readonly`.

`B:1093–1095` can read an uninitialized probe result.

`B:1098` computes `dg_kv_ok`. `B:1148` returns zero regardless of that value.

The hash routine also ignores synchronization failures and silently skips failed copies. Its allocation-failure sentinel is zero, allowing two failed hashes to compare equal.

**Required fix**

- Return status and hash through separate arguments.
- Reject every failed CUDA copy, reset, prefill, encoding or probe.
- Initialize result structures.
- Fail the benchmark when the state comparison fails.
- Treat requested JSON creation, writing and closing failures as failures.
- Add failure-injection controls for each error path.

### P0 — The published DualGate contract is untested

**Locations:** `H:1484–1545`, `B:925–964,1081–1103`, `BP:251–262,309–313`.

The implemented probe processes one flat continuation. The blueprint requires up to eight isolated suffix-lane views, unchanged target state and 16-token continuation parity after probing.

The current smoke test hashes only L28 and L29, checks the host cursor, and then performs a fresh reset and prefill for its separate parity test.

That sequence cannot establish post-probe continuation equivalence.

The necessary differential is

\[
\operatorname{decode}_{16}(S)
=
\operatorname{decode}_{16}(\operatorname{probe}(S)).
\]

Both arms must start from equivalent captured continuations, and the treatment must continue directly after probing.

Compare all 30 target KV allocations, the 11,264 B hidden anchor, host and device positions, frame metadata, pending token and subsequent target output. Exercise one and eight lanes separately.

A flat folded runtime at `ctx=4096` reserves 400 MiB of SWA ring and 40 MiB of global KV. A complete before/after comparison can stream through host chunks. It does not require another 440 MiB device allocation.

### P0 — Unsupported runtime layouts have no admission guard

**Locations:** `H:535–545,579–607,1266–1277,1325–1359,1488–1496`, `G:1145–1165,1450–1458`.

The ReTree initializer accepts a runtime with paged KV enabled or missing flat allocations. The draft and verify kernels subsequently dereference flat KV pointers.

The commit path also hardcodes frame ID zero.

`S:518–537` already provides the appropriate precedent by rejecting paged mode and nested snapshots.

**Required fix:** centralize an admission check before initialization and execution. Reject unsupported paged, nested, missing-buffer and stale-runtime configurations. Validate the pending anchor token before the first embedding launch at `H:1360`. Its existing validation at `H:1272` occurs after drafting.

The same check should validate the runtime's numeric mode and allocation generation.

### P1 — Fold-mode changes can invalidate the borrower and captured graphs

**Locations:** `G:1368–1381`, `H:634–642,683–697,875–890,1045–1047`, `M:1027–1032,1375–1380`.

The target verifier selects folded operation using the effective runtime fold flag or the allocation flag.

The borrower and graph key inspect only `L->kv_folded`.

A runtime originally allocated with separate K/V can enable folded operation while leaving the allocation flag false. The resulting borrower can consume stale K, and the graph key can remain unchanged.

**Required fix:** either freeze fold configuration for the lifetime of the MTP/ReTree runtime or use one effective folding predicate everywhere. Rebuild the descriptor table and graphs following a layout change, and regenerate any incompatible cached state.

Exact-mode transitions must likewise synchronize all three module families. The benchmark already explicitly does this at `B:998–1000,1029–1031`.

### P1 — Probe convergence has no continuation identity

**Locations:** `H:65–71,259–289,1503–1544`.

The convergence state contains the last token sequence and length. It has no lane, epoch, cue, policy, world or previous position.

Two unrelated continuations can produce the same answer and satisfy the convergence predicate.

The smoke test asks the same deterministic question twice at the same position with zero margin threshold.

**Required fix:** key probe history by continuation identity, lane, numeric contract and cue. Require the scheduled separation in logical positions, and reset history on fork, rollback, migration and incompatible policy changes.

Also clarify the cue semantics. When `n_cue > 0`, the implementation begins with `cue_ids[0]` and bypasses the pending `anchor_tok`. This is correct only if the cue replaces that pending token. An append-style probe must consume the pending anchor first.

At `H:776,810–815`, nonfinal cue steps enqueue a copy from a stack token and return without an explicit synchronization. Use persistent staging for outstanding cue inputs or a single device-side cue array to remove the host-lifetime dependency.

### P1 — Tail and descriptor contracts need hardening

**Locations:** `H:93–118,159–179,182–190,1266–1289,1329–1344`, `M:1504–1515`.

- The final-slot fallback advances the target cursor without refreshing the stored assistant anchor. Refresh or invalidate it.
- Populate `packed_path` during the linear fallback.
- Reconstruct and validate externally supplied descriptors before eager verification. The graph compatibility check alone does not establish descriptor correctness.
- Require finite, ordered thresholds. A caller supplying `tau_wide=2` and an invalid `tau_deep` currently falls back to 1.6, producing inconsistent intervals.

These are small fixes, but they matter once the runtime becomes composable.

---

## 6. What the three GPU modes actually enforce

| Mode | Enforced today | Missing or misleading |
|---|---|---|
| `--memcheck-smoke` | Initialization status, one `TREE5_2` sibling test, limited hash and host-position checks, repeated probe convergence, separate 16-token exact test. Accumulated failure returns 1. | No all-layer state comparison, no continuation directly after probing, no eight-lane test, no forced wrap or salvage matrix. Some error paths read uninitialized results. |
| `--exact-parity` | Four adaptive prompt comparisons, default 128 tokens each. Returns 1 for generation failure or aggregate mismatch. | Discards sibling-test status. Four tokens are prefill outputs, leaving 508 generated transitions. Returns before DualGate and JSON reporting. |
| `--bench` | Stage A, then five fixed-order fast modes, then one-lane probe timing. Timed generation failures return 1. | No fast-output quality comparison, no CI, no per-domain speed gate, no forced-wide timed arm, no failing exit on DualGate mutation or inadequate speed. |

Sources: `B:774–864,897–967,973–974,995–1148,1163–1210`.

Additional corrections are necessary.

- Reject invalid or vacuous token and round counts. `n_gen=0` can produce a meaningless exact comparison.
- Count requested useful tokens separately from executed tokens. `B:815–823,850–861` credits speculative overshoot.
- Drain equivalent pending work before stopping each timer. Linear MTP pipelines its anchor copy at `M:1557–1573`, whereas ReTree synchronizes its commit at `H:1458–1459`.
- Alternate execution order. `B:1053–1061` always runs the same five modes in the same sequence.
- Fail failed warmups and record every per-domain, per-round measurement.
- Give Compute Sanitizer a nonzero error-exit code in the eventual run command. The armed command at `L/receipts/w2-retree-dualgate/SUMMARY.md:16–17` omits it.

**The current receipt establishes successful compilation and CPU verification. It cannot certify GPU correctness or speed.**

---

## 7. DualGate — the actual read-only contract

The static dataflow is favorable.

`H:645–711,1484–1545` reads the target embedding and borrowed KV, copies feedback, and runs the assistant in its scratch buffers.

| State | Static effect |
|---|---|
| Target KV | **0 B written** under the supported flat layout |
| `rt->pos` | Unchanged |
| `rt->d_pos` | Unchanged |
| `mtp->d_anchor_h` | Read only |
| ReTree feedback slots 6 and 7 | Written |
| Assistant token, activations, partial attention and combined feedback | Written |
| ReTree position pair, top-two results, convergence state | Written |

Subsequent MTP and ReTree operations restage the inputs at `M:1034–1043` and `H:774–779,970–978,1349–1350`.

I found no successful-path corruption of the next serialized target operation. The counters at `H:265,1544` assign zero by construction. They are assertions of the intended contract, with no independent measurement.

### The latency problem is substantial

From the actual assistant tensor dimensions and the Q8 row rule at `K:87–90`, the LM head requires

\[
262144(1024+64)=285212672\text{ B}.
\]

The body matrices require 160,710,656 B per full pass. This agrees with the recorded total assistant allocation of 445,960,704 B including norms, `U:12`.

For \(C>0\) cue tokens and \(N\) answers, `H:1512–1537` executes \(C+N-1\) body passes and \(N\) LM heads.

At \(C=4,N=8\),

\[
W=11(160710656)+8(285212672)
=4,049,518,592\text{ B}.
\]

The associated matrix arithmetic is approximately 7.623 GFLOP.

At 936 GB/s, the ideal streaming weight time is **4.33 ms** before target-KV reads, launches, host synchronization and normalization.

This makes the specified **2 ms per lane** plausible only with effective multi-lane weight sharing or a substantially cheaper readout. The existing B=1 probe does not implement the blueprint's amortization.

**Demote DualGate to telemetry until its inference and stopping-policy contracts are separately established.**

---

## 8. Kraft-Bayes — derive the actual decision law

### 8.1 The Monte Carlo is internally consistent

Define

- \(a\) as the probability of accepting the primary first token.
- \(b\) as the probability of accepting the alternate first token.
- \(q\) as conditional continuation acceptance along a spine.
- \(c\) as the conditional probability of accepting `c2` after `a1`.

Under the synthetic model at `B:498–546`,

\[
E_4=1+a(1+q+q^2+q^3),
\]

\[
E_{421}=E_4+b(1+q)+ac,
\]

\[
E_{52}=E_4+aq^4+b(1+q),
\]

\[
E_{61}=E_4+a(q^4+q^5)+b.
\]

Using the exact synthetic mixture probabilities from `B:502–504`, I obtain

| Policy | Analytic expectation | Recorded 50,000-trial result |
|---|---:|---:|
| `LIN4` | 2.9290 | 2.9340 |
| `TREE5_2` | 3.4936 | 3.4895 |
| `TREE6_1` | 3.5664 | 3.5653 |
| Adaptive | 3.6356 | 3.6325 |

Receipt: `R:272–279`.

The simulation correctly estimates its constructed distribution.

### 8.2 The selector lacks a calibrated decision boundary

The difference between medium and deep trees is

\[
E_{52}-E_{61}=bq-aq^5.
\]

At equal cost, choose `TREE5_2` when

\[
\frac ba>q^4.
\]

Assuming calibrated assistant odds \(b/a=e^{-m}\) gives

\[
m<-4\log q.
\]

The programmed threshold \(1.6\) implies

\[
q=e^{-0.4}=0.67032.
\]

The blueprint's mixed continuation estimate \(q=0.873\) would instead imply a threshold of approximately 0.543.

The second boundary is even less justified.

\[
E_{421}-E_{52}=a(c-q^4).
\]

Choosing the wide tree requires information about second-step alternate acceptance. The first-step margin alone does not determine \(c\).

`H:182–190` has a further structural weakness. Adaptive mode always selects an eight-row tree. It has no linear escape route.

The relevant objective is

\[
\boxed{
\pi^*(x)=\arg\max_j\left[E_j(x)-\rho T_j(x)\right]
}
\]

where \(\rho\) is the current achievable throughput in tokens per millisecond, and \(j\) includes linear MTP.

Choose the more expensive topology only when

\[
\Delta E>\rho\Delta T.
\]

This is the minimal cost-aware selector. The current thresholds remain hypotheses until calibrated on independent development contexts.

### 8.3 The Round 0 receipt changes the performance conclusion

The actual interleaved 3090 measurements are in `U:86–157`.

| Draft K | Verify M | Draft ms | Verify ms | Wall ms | Emitted | Mixed tok/s | Prose tok/s | Math tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 5 | 2.8867 | 12.1758 | 15.2561 | 3.8797 | 254.145 | 197.476 | 302.084 |
| 5 | 6 | 3.5512 | 13.3960 | 17.1001 | 4.2645 | 249.536 | 191.964 | 309.186 |
| 6 | 7 | 4.2151 | 14.8752 | 19.2391 | 4.6486 | 241.382 | 172.589 | 326.857 |

The mixed K=4 ratio-of-means is

\[
\rho_4=\frac{3.8797}{15.2561}
=0.2543048354\text{ tok/ms}.
\]

Three contradictions follow.

1. `BP:277–284` assumes \(V_8=13.3\) ms. Measured \(V_6=13.3960\) ms and \(V_7=14.8752\) ms already exceed that assumption.
2. Math actually runs at 302.084 tok/s for K=4, considerably above the blueprint's modeled 273.8 tok/s.
3. `TREE6_1` executes six B=1 assistant passes at `H:1397–1408`. The blueprint budgets five B=1 and one B=2.

The measured K=6 math rate of **326.857 tok/s** is particularly important. A math-specific adaptive optimizer must eventually compete with that existing arm.

### 8.4 A deliberately favorable eight-row projection

I extrapolated one additional verify row using the last observed increment.

\[
\widehat V_8=14.8752+(14.8752-13.3960)=16.3544\text{ ms}.
\]

This is a planning scenario, not a measured lower bound.

I retained the optimistic blueprint B=2 estimate of 0.80 ms, the observed B=1 cost of 0.721675 ms, and the K=4 residual overhead of 0.1936 ms.

| Topology | Actual schedule | Projected wall ms | Mixed break-even emission | Mixed emission for 1.04× |
|---|---|---:|---:|---:|
| `TREE4_2_1` | 3 B1 + 1 B2 | 19.513 | 4.962 | **5.161** |
| `TREE5_2` | 4 B1 + 1 B2 | 20.235 | 5.146 | **5.352** |
| `TREE6_1` | 6 B1 | 20.878 | 5.309 | **5.522** |

The wide tree has a maximum of five emitted tokens. Under this timing scenario, **even perfect acceptance cannot earn the mixed 1.04× gate**.

The benchmark's simulated adaptive rate of 3.6325 emitted tokens would need a wall time below

\[
3.6325/\rho_4=14.2840\text{ ms}
\]

merely to equal the measured K=4 mixed baseline.

### 8.5 Domain-specific reality check

To avoid handicapping ReTree with its weak synthetic baseline, I transported the measured K=4, K=5 and K=6 domain-specific spine emissions into the corresponding trees.

I then added hypothetical branch salvage using the blueprint probabilities and assumed \(c=b\). This assumption is favorable and unverified.

| Domain | Measured linear K4 | Wide projection | Medium projection | Deep projection |
|---|---:|---:|---:|---:|
| Prose | 197.48 | 172.73 | 175.12 | 166.78 |
| Mixed | 254.30 | 210.79 | 218.62 | 226.73 |
| Math | 302.08 | 244.05 | 266.71 | 303.70 |

All rates are tokens/s. Source spine emissions are `U:103–107,127–131,151–155`. Branch probabilities are `BP:279–284`.

The deepest math treatment reaches approximately 303.70 tok/s under this scenario, a gain of only 0.54% over K4 and a loss of approximately 7.1% against K6.

There is another penalty absent from the projection.

`H:810–814,1008–1010,1314–1316,1458–1459` synchronizes after drafting, verification and commitment.

| Execution | Round D2H payload | Host completion waits in normal steady state |
|---|---:|---:|
| Linear K4 | 36 B | 1 |
| Wide | 132 B | 6 |
| Medium | 152 B | 7 |
| Deep | 152 B | 8 |

The linear baseline's asynchronous draft graph is at `M:1522–1536`.

The bytes are negligible. The repeated synchronization boundaries are expensive.

**Performance disposition:** retain K4 as the mixed control. Retain K6 as an existing math comparator. Keep ReTree experimental until the repaired harness produces paired evidence.

I would investigate moving the selected topology's remaining draft chain entirely onto the device before investing in additional tree shapes.

---

## 9. Strict W2-3 verdict

| Subsystem | Verdict |
|---|---|
| Canonical ancestor masks | PASS |
| Logical Q/K RoPE and SWA cutoff | PASS |
| Folded global scalar and 25% RoPE | PASS |
| Parallel in-place compaction | PASS |
| Ring-wrap safety | PASS |
| Winning hidden row | PASS |
| B=2 scratch isolation | PASS under serialized runtime ownership |
| Graph replay under fixed configuration | Conditional PASS |
| Graph layout and unsupported-mode admission | NEEDS-FIX |
| DualGate static target write set | PASS under supported flat layout |
| DualGate empirical state preservation | UNPROVEN |
| GPU benchmark failure propagation | **FAIL** |
| Kraft-Bayes calibration | UNPROVEN |
| Throughput superiority | UNPROVEN, unfavorable projection |
| **Overall `3589fa4`** | **NEEDS-FIX** |

The eventual acceptance gate should preserve `BP:309–313`, including 512/512 exact-mode parity, full sibling isolation, the eight-lane probe differential and seven alternating performance rounds with CI90 lower bound at least 1.04×.

Fast-mode evaluation additionally needs matched-context floor comparisons. The existing baseline itself records only 298/512 fast autoregressive matches despite 512/512 exact-mode agreement, `U:20–26,100–101`.

That is precisely why the house distinguishes the exact oracle from the shipping numerical contract.

---

# MISSION B — CEILING 4.0

## 10. Via Negativa cull

The campaign's strongest finding is already in `L/AUTORESEARCH_LEDGER.md:12–19`.

Physical POP consumed only 9.23 ms against 169.69 seconds of AIME wall regression. The dominant costs came from extra generation and sequential branch execution.

The recorded 420 warm branches establish residency. They do not establish 420 simultaneous active decoders.

The next architecture should consequently optimize useful accepted work, preserve verified evidence and reduce the number of independent owners of state.

### 10.1 Prototype-by-prototype disposition

| Prototype | Decision | Evidence and reason |
|---|---|---|
| Wave 0 folded global K=V | **KEEP** | Exact scalar identity on the inspected GGUF. Saves 10,240 B per global-context token. `G:1024–1046,1145–1157`. |
| Linear K4 MTP | **KEEP** | Measured 254.145 tok/s mixed, 1.801× plain. `U:86–107`. |
| W1-A ring-slack suffix batching | **COLLAPSE** | Keep the reservation and shared-prefix execution mechanism. Merge its target traversal into the unified verifier. `S:518–554,584–901`. |
| W1-A AgencyBank | **DEMOTE** | An eight-policy BF16 bank costs only 61,440 B, plus 32 B lane indices. Router perturbations change model behavior and expert locality. No paired quality receipt establishes a default benefit. `S:60–66,322–337`. |
| W1-A Monitor | **COLLAPSE** | Keep measured margins and router gaps as telemetry. Its cumulative hash does not reliably recognize repeated fixed-length spans. `S:902–932`. |
| W1-B continuation and taint restoration | **KEEP** | 128 B continuation, generation-checked references, transactional publication, monotonic work accounting. `D/host/llb_continuation.h:73–98,350–441,711–788`, `D/host/llb_minsky_jump.h:374–377,503`. |
| W1-B C11 Belnap/Propagator | **KEEP** | Canonical event union, premise invalidation and incumbent preservation. 100/100 tested permutation convergence. |
| W1-C duplicate Python lattice | **COLLAPSE** | Route decisions through the C11 implementation. Retain Python as an orchestration and differential-testing layer. |
| W1-C default selective continuation | **DEMOTE** | 14/30 versus 14/30, wall +15.23%, peak reduction CI90 LB 23.98%. `L/receipts/w1-cognition/OFFLINE_FORENSIC_SUMMARY.md:18–20`. |
| W1-C unconditional POP and consensus | **KILL** | POP broke 9/12 wrong consensuses while preserving 6/7 correct ones. Useful intervention, unreliable default. Same receipt. |
| W1-B OECP-2 | **KEEP** | Exact object migration and transactional publication are useful infrastructure. Make migration demand-driven. |
| W2-1 JOIN/KvView | **COLLAPSE** | Keep the position and visibility descriptor. Merge into target execution. Treat parallel-context synthesis as a distinct causal mode. `J:50–73,227–313`. |
| Hogwild shared KV | **DEMOTE** | Immutable block publication is useful. Current fixed segment capacity and publication ordering constrain concurrent scaling. `J:394–468`. |
| APE temperature and sink correction | **DEMOTE** | Synthetic sink mass moves from 0.634 to 0.941 against serial 0.878. Calibration overshoots. `L/receipts/w3-join-hogwild/SUMMARY.md:14–17`. |
| W2-2 H-Q8 plus QJL | **DEMOTE to optional codec** | Promising synthetic evidence. Requires matched full-model and decode-throughput gates. |
| W2-2 forced 3.5-bit SWA | **KILL** | 92/120 router flips, KL 0.19177, 3/16 greedy matches. |
| W2-2 cold folded-global compression | **KEEP as experimental storage tier** | 280 MiB at 128K versus 1,280 MiB FP16 global. No active-decoder promotion yet. |
| W2-3 ReTree verifier | **COLLAPSE** | Keep the ancestor-mask executor and compactor. Remove its independent 30-layer target implementation. |
| W2-3 adaptive tree policy | **DEMOTE** | No measured eight-row timing, no calibration, no linear escape, unfavorable break-even projection. |
| W2-3 DualGate | **COLLAPSE** | A read-only assistant request with a different output policy. Eliminate separate authority over stopping decisions. |
| W2-4 selective inverse | **KILL as default** | Unbounded conditioning heuristic and capacity-dependent correctness. Preserve it as a research comparator. |
| W2-5 attention matching | **DEMOTE** | Useful approximation experiment with sharply nonmonotonic downstream quality. |

### 10.2 The Python and C evidence engines disagree semantically

This duplication is already consequential.

`L/w1_cognition/minsky_cognition.py:288–348` considers any cell with support events and ranks by epistemic rank, tier, distinct branches, order and string representation.

`D/host/llb_continuation.h:1195–1240` admits only `LLB_BELNAP_SUPPORTED`, prioritizes verified witnesses and preserves a supported incumbent unless a challenger is strictly stronger.

A single conflicted claim can remain selectable in Python while C returns no admissible winner.

There is a second problem at `minsky_cognition.py:844–878,906–917`. Reproducible execution of a Python program that prints an integer becomes `VERIFIED_SUPPORT`.

For any incorrect integer \(x\), the program `print(x)` can reproduce its output perfectly.

Execution determinism proves reproducibility. Mathematical verification requires a checker for the actual obligation.

**Collapse the decision engine into C11.** Expose a narrow event-ingestion and winner-selection API to Python. Version the policy change and retain the historical Python implementation only as an oracle for reproducing earlier experiments.

The live AIME harness at `run_w1_aime_live.py:564–582,689–734` and TB harness at `run_w1_tb4_smoke.py:1321–1354` remain valuable. They exercise checked restoration, physical workspace selection and replay boundaries.

### 10.3 W2-2 — the Colab and native representations differ

The QJL checkout was at `a78db5a` when inspected. I obtained the implemented native header directly from the local Git object at `27f44f7`, matching the recorded header digest at `L/receipts/w2-turboquant-qjl/SUMMARY.md:11`.

The native format at `host/llb_gemma4_qjl.h:124–155` uses

\[
B_{\rm SWA}=(312+272)\times8\times25\times1024
=114.0625\text{ MiB}.
\]

The global record uses four 56-byte blocks.

\[
B_{\rm global}=224\times2\times5=2240\text{ B/token}.
\]

The full-weight script at `/home/omen/worktrees/minsky-omega-lab-w2/omega/w2_colab/run_gemma4_26b_omega_proofs.py:294–328,440–516` implements another packing model.

| Representation | Native | Colab modeled payload |
|---|---:|---:|
| SWA key | 312 B | 296 B |
| SWA value | 272 B | 260 B |
| Folded global vector | 224 B | 240 B |
| Folded global effective bits/component | 3.50 | 3.75 |

The global Colab path averages 2.5 centroid bits, adds one residual sign bit per component, and includes four bytes of metadata per 128-dimensional block. It also retains reconstructed tensors internally.

A successful Colab quality result would therefore establish evidence for that approximation, with a separate native-format interoperability experiment still required. I found no completed full-weight receipt in the requested W2 Colab receipt directory.

The native CPU evidence is more nuanced than the headline.

`L/receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json:42–57` reports:

- SWA varied-pair RMSE improves from 0.003746 to 0.002881 with QJL.
- Global TQ RMSE worsens from 0.3603 to 0.5329 while mean bias improves.
- The hybrid synthetic router test achieves 0/120 flips, KL \(2.684\times10^{-5}\) and 16/16 greedy matches.
- Forced TQ on SWA produces 92/120 flips.

The unbiasedness argument also requires care. The spherical expectation at native header lines 77–84 assumes an appropriate rotational distribution. A finite signed Hadamard transform does not automatically inherit the corresponding Haar identity for every fixed query and residual.

Retain the codec boundary. Keep FP16 as the reference storage contract.

### 10.4 W2-5 — more attention anchors can make quality worse

The current receipt at `L/receipts/w2-attention-matching/SUMMARY.md:12–24` contains an especially useful negative result.

| Anchor count | Manifold output relative L2 | Live logit KL | Live top-1 |
|---:|---:|---:|---:|
| 16 | 0.9664 | 0.1334 | 26/32 |
| 32 | 0.7831 | 0.0148 | 30/32 |
| 64 | 0.2081 | **1.7159** | 25/32 |

The 64-anchor treatment substantially improves the synthetic attention-vector error and simultaneously produces a severe downstream KL regression.

The live model is a constructed six-layer, 64-dimensional global-head fixture, documented at `w2_am_cpu_receipt.json:529–547` and `/home/omen/worktrees/minsky-omega-lab-w3/omega/w2_attention_matching/test_kv_manifold_compact.py:899–966`.

This is sufficient evidence to reject automatic attention-compaction promotion based on local L2 alone.

---

## 11. W2-4 — retire inverse recovery as the default

Define

- `Z` = `D/host/llb_qwen_gdn_unroll.h`
- `Q` = `D/host/llb_qwen4.h`
- `QC` = `D/host/llb_qwen4.cuh`

For one value row \(s\), the implemented GDN transition is

\[
s'=\alpha s+\beta(v-\alpha sk)k^\top.
\]

Equivalently,

\[
s'=\alpha s(I-\beta kk^\top)+\beta vk^\top.
\]

The exact inverse amplification along the key direction contains

\[
\sigma=\frac1{1-\beta\|k\|^2}.
\]

### 11.1 A counterexample to the selective guard

`Z:471–519` estimates cumulative inverse amplification using

\[
\widehat\kappa=
\prod_t
\frac{1+c_t(\sigma_t-1)}{\alpha_t},
\]

where \(c_0=1\) and

\[
c_t=\max\left(\frac1{\sqrt{128}},
|\langle k_t,k_{t-1}\rangle|\right).
\]

Choose seven alternating keys along \(e_1,e_2,e_1,e_2,e_1,e_2,e_1\), each scaled by \(\sqrt{0.999}\). Set \(\beta=0.9/0.999\) and \(\alpha=1\).

Every individual inverse expands its key direction by ten.

The exact product has gain

\[
\kappa_{\rm true}=10^4=10000
\]

along \(e_1\).

The implemented proxy gives

\[
\widehat\kappa=
10\left(1+\frac9{\sqrt{128}}\right)^6
=335.0467.
\]

The configured threshold is 1,000.

**The guard admits a sequence whose actual inverse amplification exceeds its threshold by 10×.**

The failure arises because adjacent coherence misses nonadjacent recurrence of a dangerous direction.

There are two additional failure regimes.

- `Z:528–549` prioritizes the highest-ranked 96 candidates when more heads require protection.
- `Z:783–802` can allocate a CUDA spill index beyond the pool and leave that head without a saved state. The streaming CPU implementation at `Z:597–609` can return after earlier state mutations.

The CPU receipt remains useful. `L/receipts/w2-gdn-unroll/w2_gdn_unroll_cpu_receipt.json:28–39` records a naive L4 maximum error of \(4.26\times10^{10}\), and a selective L7 maximum head-relative error of \(1.261\times10^{-5}\) with 67 protected heads.

Those measurements establish success on the tested fixture. The counterexample defeats the claimed general guard.

### 11.2 The stable fallback already exists

`Q:4323–4347,4366–4423` already implements the natural recovery path.

1. Save the pre-round recurrent state.
2. Run verification.
3. Restore the pre-round state after partial acceptance.
4. Replay the first \(r=a+1\) target inputs.
5. Restore convolution and PLE histories consistently.

The recurrence at `QC:1655–1678` is forward-only.

The full state occupies

\[
24\times32\times128^2\times4
=50,331,648\text{ B}=48\text{ MiB}.
\]

One important baseline correction follows from `Q:950,1536–1547,1805–1827`. Shipping Qwen currently sets `Q4_MTP_MAX_K=6`, hence \(M\le7\). Its largest six-slot extra state ring is 288 MiB. The 384 MiB eight-state comparison in the W2 receipt belongs to the experimental fixture.

The existing backup path additionally allocates 13.541 MiB of GDN convolution and replay buffers at maximum configured M, excluding PLE and other assistant state.

**Ceiling 4.0 decision:** use the stable forward-replay route wherever a full state ring is unaffordable.

An exact small-subspace inverse guard remains mathematically possible. Form an orthonormal basis \(U\) for the span of the \(L\le8\) keys, compute the restricted inverse product in at most eight dimensions, and include the orthogonal gain \(\prod_t\alpha_t^{-1}\). This captures the alternating-direction counterexample. It still requires thresholding, fallback and numerical-error management.

The next section removes that need entirely.

---

## 12. Minimal Minsky-Omega v1.0 — four core abstractions

I would freeze the architecture around four independently testable C11/CUDA interfaces.

| Primitive | Sole responsibility | Existing implementation to retain |
|---|---|---|
| **1. `LlbContinuation`** | Committed execution state and lineage | `D/host/llb_continuation.h:73–98,350–441` |
| **2. `LlbExecPlan`** | Temporary addresses, logical positions, visibility and batched computation | `S:518–901`, `H:1014–1317`, `J:50–73` |
| **3. `LlbEvidenceStore`** | Canonical evidence, premises, conflicts and admissible winners | `D/host/llb_continuation.h:818–848,916–975,1004–1168,1195–1275` |
| **4. `LlbCommit`** | Atomic publication of continuation, workspace and evidence, with optional migration | `D/host/llb_oecp2.h:1942–2110,2245–2511` |

Everything else becomes an implementation choice, policy or codec underneath these interfaces.

### 12.1 One execution plan for MTP, suffix batching and JOIN

The universal attention equation should be

\[
o_i=
\frac{
\sum_{j\in\mathcal V_i}
\exp(q_i^\top K[\phi_i(j)]+\gamma_{ij})
V[\phi_i(j)]
}{
\sum_{j\in\mathcal V_i}
\exp(q_i^\top K[\phi_i(j)]+\gamma_{ij})
}.
\]

The executor needs three independent pieces of information.

1. Logical position for RoPE and windowing.
2. Physical location for memory access.
3. Visibility for causal semantics.

| Operation | Physical mapping | Visibility |
|---|---|---|
| Linear decode | Contiguous or ring | Causal prefix |
| Suffix batching | \(P+bD+t\) | Shared prefix and own suffix |
| ReTree | \(P+m\) | Shared prefix and ancestors |
| JOIN | Piecewise segment mapping | Explicit parallel-context view |
| Paged decode | Page-table translation | Causal prefix and selected pages |

The existing 320 B `LlbKvView` at `J:50–73` supplies the segment mapping. It cannot alone represent two sibling keys occupying the same logical depth.

Add an explicit eight-row frontier.

```c
typedef struct {
    int32_t logical_pos[8];
    int32_t physical_slot[8];
    uint8_t visible_rows[8];
    uint8_t lane_id[8];
    uint32_t flags;
    uint32_t nrows;
} LlbFrontier;
```

This proposed layout is 88 B. One shared 320 B view plus the frontier requires 408 B. Eight independent views plus the frontier require 2,648 B.

The target can specialize this representation into existing fast kernels. The common graph builder should own the 30-layer projections, attention dispatch, router, MoE and LM head.

The specialized suffix kernel should remain available where shared-prefix execution reduces memory traffic. Unification of semantics does not require replacing every optimized implementation with a generic segment loop.

### 12.2 Three corrections to the current JOIN design

The newer `a66b2c0` JOIN worktree now has its own CPU receipt at `L/receipts/w3-join-hogwild/SUMMARY.md:3–18`. It records 35/35 CPU checks and 10,000 randomized ring trials.

I would retain it with three restrictions.

**Visibility must fail closed.** `J:150–155` and `host/llb_gemma4_join_hogwild.cuh:94–99` treat portal positions outside the inline mask as visible. `J:177–183` allows paged resolution to fall through when the page table is absent. Require explicit validated coverage or an extended mask.

**Publication must follow completion.** `J:402–421` increments the published block count and produces a rebase job. A genuinely concurrent reader needs a ready epoch published after the associated CUDA work completes. A host-side increment alone cannot establish that ordering.

**The maximum block count exceeds the segment representation.** `J:24–28` permits 64 committed blocks but only 16 segments. Alternating physical lanes prevent coalescing at `J:447–462`. A prefix plus private tail leaves room for 14 disjoint peer segments. Enforce that limit or support a second-level descriptor.

Finally, JOIN represents independently generated parallel contexts. If serial execution would produce

\[
h_B=f(P,A,B),
\]

the stored independent state is

\[
\widetilde h_B=f(P,B).
\]

Position relocation cannot reconstruct the missing dependence on \(A\). The serial re-prefill comparison remains a quality benchmark for this distinct causal mode.

### 12.3 One evidence authority

For evidence atoms \(E\) and minimized invalid premise sets \(N\), define the merge

\[
(E_1,N_1)\sqcup(E_2,N_2)=
(E_1\cup E_2,\min_{\subseteq}(N_1\cup N_2)).
\]

An atom is active exactly when none of the invalid premise masks is contained in its premise mask.

Project active evidence onto the four Belnap states

\[
(\text{support},\text{refutation})\in
\{(0,0),(1,0),(0,1),(1,1)\}.
\]

Execution failure updates diagnostics and contributes neither support nor refutation.

Three implementation constraints follow from `D/host/llb_continuation.h:818–848,921–975`.

- Partition by problem and immutable world identity. The current projection groups by `claim_id`.
- Allocate witness bits bijectively within the active problem. `witness_id & 63` can otherwise merge independent sources.
- Treat capacity exhaustion as an explicit failed transaction. The fixed limits are 256 atoms, 64 claims and 64 nogoods.

The accumulated work meter remains outside rollback. A rejected branch cannot refund already consumed compute.

### 12.4 Exact execution cycle

1. **Reserve.** Fork a sealed continuation. Reserve a private scratch interval and a copy-on-write workspace. The continuation remains the sole committed cursor and anchor authority.

2. **Execute.** Compile the frontier into the applicable target graph. GPU warps execute shared projections and grouped experts, write tentative KV and return selected token IDs, margins and router gaps.

3. **Interrupt.** The B-Brain policy consumes telemetry. A low-margin or stability trigger can request a read-only 4L probe. A probe produces candidate evidence. It has no independent right to terminate the target.

4. **Propagate.** Checked tool results, claims, counterexamples and workspace observations enter the canonical evidence store. Invalid premises deactivate dependent derivations while preserving independent siblings.

5. **Select.** Choose the admissible winner, compact its KV path and capture its actual winning hidden row. Bind the pending token, RNG counter, numeric contract, recurrent state and workspace root into the child continuation.

6. **Publish.** Validate the workspace read set and base world. Seal the continuation and atomically advance the authoritative world, continuation and evidence versions. A stale write aborts the transaction and invalidates the relevant contextual premise.

7. **Migrate only on demand.** Resolve missing content-addressed objects through OECP-2 when another executor requires an exact resumption.

The current OECP-2 manifest at `D/host/llb_oecp2.h:440–460` is 408 B. It needs an explicit portable encoding of the anchor, VM and RNG state under its object roots. `:2063–2092` currently materializes a local root from position and next token before publication. True cross-process model resumption requires hydration and continuation parity for the remaining state.

That is an integration requirement, not an established capability of the existing CPU receipt.

---

# MISSION B — CEILING 5.0

## 13. Three remaining fundamental walls

### Wall 1 — Weight reuse saturates at the union of routed experts

Round 0's actual tensor accounting at `L/astra_reviews/round0_raw_astra.md:741–769` gives

\[
W_1=3,483,054,080\text{ B/token}.
\]

The active matrix arithmetic is

\[
F_1=2(3,821,830,144)
=7.644\text{ GFLOP/token}.
\]

The isolated matrix-only bandwidth ceiling is approximately

\[
936\times10^9/W_1=268.7\text{ tok/s}.
\]

Its boundary changes under batching.

Let \(U_\ell\) be the unique experts touched in layer \(\ell\), and \(e_\ell\) the packed bytes of one expert in that layer. Ideal shared matrix traffic becomes

\[
W(B)=2,576,887,808+\sum_{\ell=1}^{30}U_\ell e_\ell.
\]

For independent uniformly distributed top-eight routing,

\[
\mathbb E[U_\ell]
=128\left(1-\left(\frac{15}{16}\right)^B\right).
\]

At B=8, this predicts 51.62 distinct experts and **8.424 GB** of matrix traffic under ideal intra-batch weight reuse.

That directly contradicts the assumption at `BP:28` that eight diverse agents always share one 3.483 GB matrix pass.

Long-context KV adds another independent constraint.

At \(P=131072\),

\[
W_{\rm KV}=204800(1024)+10240P
=1,551,892,480\text{ B}
\]

for one ideal folded live-cache read across the model.

The corresponding logical attention arithmetic per query is approximately

\[
4(16)(25\cdot256\cdot1024+5\cdot512P)
=21.894\text{ GFLOP}.
\]

Each independent query must perform its own attention arithmetic. Physical KV traffic depends on prefix reuse and kernel tiling. ReTree's current `grid=(n_head,M)` supplies no explicit inter-row prefix sharing.

Thirty sequential transformer layers and autoregressive token dependencies remain after all header consolidation.

### Wall 2 — The controller learns too little from completed work

The current AIME controller mostly allocates its remaining budget according to answer availability and disagreement.

The historical ledger at `L/AUTORESEARCH_LEDGER.md:12–15` establishes that four Python rescues occurred on cases where the original Flat policy had already reached incorrect agreement.

The combined oracle consumed 241,002 generated tokens against a 184,320-token cap.

The system therefore needs a way to transfer **checked intermediate results** between attempts, estimate remaining obligations, and reuse successful derivations without repeating the entire reasoning transcript.

An answer-level lattice alone cannot perform backward goal regression.

### Wall 3 — Exact continuation transfer is too expensive for routine collaboration

The existing multi-process experiment is at `L/receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json:23–65`.

| Transfer | Payload or wire traffic | Measured wall |
|---|---:|---:|
| Cold dual KV, 4096 tokens | 293,690,412 B wire | 898.063 ms |
| Cold folded KV | 251,747,372 B wire | 762.888 ms |
| Warm shared prefix, 64-token suffix | 13,819,980 B wire | 40.906 ms median |
| Shared-memory suffix | 13,779,200 B mapped | 43.385 ms |

The folded global representation halves the global payload. It reduces the complete live KV payload by only 14.2857%, because SWA remains dominant.

The shared-memory result also demonstrates that eliminating socket payload copies alone does not guarantee lower wall time.

Routine agent cooperation should exchange independently verifiable information. Exact continuation migration should serve the smaller set of operations that genuinely require model-state resumption.

---

## 14. Three Ceiling 5.0 primitives

### Primitive I — Deferred GDN state commitment

**The central inversion is to preserve the state we may need and discard the speculative state we can reconstruct cheaply.**

`QC:3622–3649` already computes every quantity needed for exact accepted-prefix reconstruction.

For each token \(t\) and value row \(j\), let

\[
u_{tji}=\operatorname{RN}_{32}(\alpha_tS_{tji}),
\]

\[
\delta_{tj}=
\operatorname{RN}_{32}
\left[\beta_t\left(v_{tj}-\operatorname{dot}_{32}(u_{tj},k_t)\right)\right],
\]

\[
S_{t+1,ji}=\operatorname{fma}_{32}(\delta_{tj},k_{ti},u_{tji}).
\]

During verification, keep \(S_t\) in registers as the existing kernel does. Record the actual rounded \(k_t,\alpha_t,\delta_t\). Suppress the final speculative store into the original state allocation.

After the target accepts \(r=a+1\) inputs, reconstruct only that prefix.

```cpp
float s = S0[j][i];

for (int t = 0; t < accepted_inputs; ++t) {
    float decayed = __fmul_rn(s, alpha[t]);
    s = __fmaf_rn(delta[t][j], key[t][i], decayed);
}

S[j][i] = s;
```

The multiplication and FMA contracts must match the verifier, including denormal handling.

#### Proof

At \(t=0\), the reconstruction starts from the identical original state.

If the reconstructed \(S_t\) equals the verifier's \(S_t\), both compute the same rounded multiplication by \(\alpha_t\). The log supplies the exact rounded innovation and key consumed by verification. The same FMA therefore produces the same \(S_{t+1}\).

Induction proves equality for every accepted prefix.

There is no inverse, division by \(1-\beta\|k\|^2\), or accumulated inverse condition number.

#### Hardware accounting

From `Z:31–44`,

\[
B_{\rm log/token}
=24(16\cdot128+32\cdot128+32)4
=\boxed{592,896\text{ B}}.
\]

| Quantity | Shipping M=7 | Experimental M=8 |
|---|---:|---:|
| Existing live state | 48 MiB | 48 MiB |
| Extra intermediate FP32 snapshot slots | 288 MiB | 336 MiB |
| Deferred innovation log | **3.958 MiB** | **4.523 MiB** |
| Additional state copy | 0 B | 0 B |
| Maximum commit arithmetic | 264.24 MFLOP | 301.99 MFLOP |

The log uses one shared key per key head, one innovation per value row and one decay per value head.

The GPU implementation can preserve the current `QC:3583–3597` block geometry. One eight-lane group owns a value row. Lane zero records its rounded innovation. A designated value head and row record each shared key exactly once.

For the commit kernel, 6,144 blocks across 24 layers each handle 16 rows. Staging 128 keys, 16 innovations and one decay requires 580 B per block per committed token.

At M=7 and full acceptance, the resulting logical state-and-log traffic budget is

\[
3(48\text{ MiB})
+7(592896)
+7(6144)(580)
=171.747\text{ MiB}.
\]

The existing ring reads the initial state once and writes seven states, costing 384 MiB before a partial-acceptance restoration.

The modeled reduction is **55.27%** even under full acceptance. For a partial acceptance, the ring additionally incurs a state restoration.

This is a logical load/store model. Actual DRAM transactions, caching, register pressure and runtime remain measurable quantities.

#### A necessary accounting qualification

Convolution and PLE rollback still exist.

Retaining the current 3 MiB convolution backup and 5.25 MiB raw pre-convolution sequence at M=7 brings the proposed GDN recovery storage to approximately **12.208 MiB**, excluding PLE. Remove the obsolete saved recurrence-input arrays before claiming that allocation saving.

A shared immutable parent also needs copy-on-write ownership before the final state write. The zero-additional-state result assumes exclusive ownership of the live destination.

The in-memory CPU differential used 64 seeded initial rows, 512 transitions, alternating and random keys, decays including 0.000328, and acceptance lengths zero through eight. All 576 reconstructed prefixes matched their forward-state FP32 bytes.

**This is my Wave 3 selection.**

---

### Primitive II — Inverse query rotation for immutable JOIN

The current JOIN design physically rebases every relocated SWA key. `BP:40–48` and `J:394–421` expose this operation.

For a segment uniformly shifted by \(\Delta\),

\[
K'_j=R_\Delta K_j.
\]

Orthogonality gives

\[
\boxed{
Q^\top K'_j=(R_{-\Delta}Q)^\top K_j
}.
\]

Rotate the query once for each distinct segment shift. Leave every shared key allocation untouched.

The query remains logically positioned in the arbiter's virtual context. Only the local attention evaluation changes coordinates.

For 25 SWA layers, 16 query heads, 128 rotary pairs and six arithmetic operations per pair,

\[
F_{\rm segment/query}=25(16)(128)(6)
=307,200\text{ FLOP}.
\]

For three shifted segments,

\[
F_{\rm query}=921,600\text{ FLOP}.
\]

At 128 arbiter tokens, this totals 117.965 MFLOP, excluding angle preparation and any duplicated per-tile work.

The current 192-token key-rebase prepass costs

\[
2(25)(8)(256)(2)(192)
=39,321,600\text{ B}.
\]

At 936 GB/s, that is **42.01 µs** of ideal traffic time. The blueprint's 40.1 µs estimate mixes binary MiB and decimal bandwidth units.

A 128-pair FP32 sine/cosine table requires 1,024 B per distinct shift. Three shifts require 3,072 B if shared across the SWA layers using the same frequencies.

The advantages are specific.

- The same immutable KV segment can appear in several differently positioned views.
- There is no repeated FP16 materialization of relocated keys.
- Publication no longer depends on a separate physical rebase completion event.
- Folded global V already supports virtual positions through its existing on-the-fly rotation.

The limitation is equally specific. Query transformation is repeated for every arbiter token. A long-lived view may favor one-time materialization. Measure total setup plus attention wall time across the complete arbiter horizon.

This mechanism preserves the selected parallel-context semantics. It cannot synthesize missing causal history.

---

### Primitive III — Backward proof obligations with transferable witnesses

The distributed architecture should distinguish an execution continuation from a reusable mathematical or programmatic result.

Represent a goal \(g\) by admissible checked rules

\[
g_1\land g_2\land\cdots\land g_k\Rightarrow g.
\]

The controller expands goals backward into subgoals and propagates checked results forward.

For an acyclic rule graph, define the minimum remaining cost of an individual derivation tree as

\[
C(g)=
\min_{r:\operatorname{head}(r)=g}
\left[
c_r+\sum_{u\in\operatorname{premises}(r)}C(u)
\right].
\]

Verified facts have cost zero. Unreachable obligations have infinite cost. Shared subgoals should be memoized and charged once when computing the actual work budget.

A candidate witness is reusable under

\[
\operatorname{Check}
(g,\text{world root},\text{checker version},w)=1.
\]

This gives the agent a concrete mechanism for episode-local learning. A checked lemma, executable transformation or counterexample can discharge a future obligation without regenerating the search that discovered it.

#### Linux transport budget

The existing OECP-2 header is 32 B. Its evidence wire event is 40 B, `D/host/llb_oecp2.h:401–410,2474–2508`.

A proposed witness envelope can use

| Field | Bytes |
|---|---:|
| OECP header | 32 |
| Goal content ID | 32 |
| World content ID | 32 |
| Checker and schema content ID | 32 |
| Evidence event | 40 |
| Witness payload | \(n\) |
| **Total** | **\(168+n\)** |

A 64-byte certificate costs 232 B before transport framing.

Against the recorded warm continuation transfer of 13,819,980 B, the envelope is approximately **59,569× smaller**. Against the cold folded transfer it is approximately **1.085 million× smaller**.

The comparison concerns wire bytes for a task that can be discharged by a certificate. It does not claim equivalent model resumption.

A ready queue can process checked incoming results asynchronously. With indexed premise edges, a monotonic round of propagation requires \(O(|V|+|E|)\) host operations and zero GPU FLOPs. Checker execution has its own explicit cost. For example, checking a supplied length-\(n\) arithmetic recurrence requires \(O(n)\) arithmetic operations.

This simultaneously addresses three weaknesses.

- Heterogeneous models can share certificates under a common checker.
- A straggler need not delay an independently discharged goal.
- A failed branch can preserve its valid intermediate results.

Use the existing canonical event store to transport the resulting evidence. Request Merkle-KV migration only when another process must resume the original model trajectory.

---

# 15. Killer Wave 3 prototype — deferred GDN commit

## 15.1 Proposed implementation

**Branch:** `exp/omega-w3-gdn-deferred-commit`

**Base:** `D @ afe34cc1a452994e5c00027f79963f53dba75c0a`

**Scope:** standalone C11 differential and CUDA microbenchmark, preserving the existing shipping engine during the experiment.

| Proposed file | LOC cap | Purpose |
|---|---:|---|
| `host/llb_qwen_gdn_deferred.h` | 85 | Log geometry, CPU forward logger, accepted-prefix materializer |
| `host/llb_qwen_gdn_deferred.cuh` | 125 | Register-resident verifier and tiled commit |
| `tests/test_qwen_gdn_unroll.c` | 145 | Reuse existing fixtures, controls, timings and receipt generation |
| `omega/prereg/2026-12-26-w3-gdn-deferred.md` | 35 | Frozen comparator, seeds, gates and accounting |
| **Total** | **390** | Within the requested 400 LOC |

The preregistration belongs in the lab repository. The implementation belongs in the engine worktree.

The existing fixture generator at `D/tests/test_qwen_gdn_unroll.c:608–700` already obtains real Qwen3.5 decay parameters and generates a prewarmed 768-head state. Existing GPU benchmark infrastructure is at `:933–1003`.

The 60-minute estimate assumes reuse of those facilities and an available GPU slot for the future microbenchmark. The CPU mechanism proof can proceed independently. A full production integration and end-to-end model acceptance campaign is outside this time box.

### Implementation schedule

| Minutes | Work |
|---:|---|
| 0–5 | Freeze preregistration, byte accounting, fixtures and comparator identities |
| 5–15 | Implement CPU innovation log and materializer |
| 15–25 | Run accepted-prefix differentials, adversarial keys, corrupted-log controls |
| 25–40 | Adapt the existing recurrence and add GPU commit kernel |
| 40–50 | Compile and exercise paired ring, backup-replay and deferred controls |
| 50–58 | Generate paired statistics, resource accounting and disposition |

No such implementation or GPU execution was performed during this review.

## 15.2 Controls and treatments

Use one identical rounded input sequence across all arms.

| Arm | Operation |
|---|---|
| Reference | FP64 forward recurrence evaluated on the same stored FP32 inputs |
| Floor A | Existing FP32 snapshot ring |
| Floor B | Existing FP32 pre-round backup and accepted-prefix forward replay |
| Treatment | Preserve original state, log rounded innovations, commit accepted prefix |
| Negative control | Perturb one recorded innovation or use the wrong accepted length |

Primary geometry is M=7, matching `Q4_MTP_MAX_K=6`. M=8 is a separately reported stress fixture.

Exercise

\[
r\in\{0,1,\dots,M\}.
\]

Here \(r=0\) means explicit abort. Normal speculative execution commits \(r=a+1\).

Use all 768 heads, random normalized keys, repeated collinear keys, the alternating orthogonal counterexample, observed decay extremes and a forced 97-plus endangered-head case.

Include normal, capped and all-wrong draft paths as required by `ELPIS-MARGINS.md:15–23`.

## 15.3 Proposed frozen verdict gates

These are prospective thresholds for the new experiment. They have not been persisted or presented as completed preregistration.

### Gate A — Exact structural correctness

The treatment claims identical rounded state transitions, placing it in the output-neutral class.

**PASS requires**

- Identical FP32 state for every head and accepted prefix against the same-order FP32 reference.
- Zero mutation of the original state before commit.
- Identical abort state at \(r=0\).
- Identical verification outputs.
- Zero new nonfinite values.
- Correct stale-log rejection and no out-of-range accesses.
- An unchanged control and an identical-floor control both pass.
- Every deliberately corrupted control is detected.

**KILL** the exact implementation on a reproducible state discrepancy or pre-commit mutation.

A genuine change of numerical contract must be separately preregistered as such. A near-tie task flip alone does not establish a structural failure.

### Gate B — Memory

For the \(24\times32\times128^2\) geometry,

\[
B_{\rm recurrent\ log}\le592896M.
\]

At M=7, require at most 4,150,272 B of recurrence-log payload plus explicitly declared alignment and descriptor overhead.

Require total incremental GDN recovery storage, including retained convolution rollback buffers, **≤13 MiB** at M=7.

At M=8, require **≤14 MiB**.

**KILL** if the treatment requires a second full 48 MiB recurrent-state copy, an unreported snapshot pool, or an undeclared acceptance-dependent allocation.

Report live, reserved and peak allocated VRAM separately.

### Gate C — Hardware throughput

Measure the entire recurrence verification and commitment interval. Include snapshot writes, restoration, log generation, accepted-prefix materialization and required synchronization.

The existing W2 benchmark's isolated inverse timing is insufficient for this comparison.

Use a fixed schedule of 15 paired blocks for each principal acceptance regime, alternating arm order. Keep M=7 and \(r\in\{1,4,7\}\) as the principal regimes, with every other prefix reported diagnostically.

Define

\[
R_{X,r}=
\frac{T_{\rm deferred,r}}{T_{X,r}},
\qquad X\in\{\text{ring},\text{backup replay}\}.
\]

Use the paired block bootstrap with 4,000 resamples, seed `20261016`, percentile CI90, following `VERDICT-RULES-V2.md:18–43`.

| Decision | Proposed timing criterion |
|---|---|
| **PASS for speed** | Equal-weight pooled CI90 upper bound ≤0.95 against both controls, and no principal regime has CI90 upper bound above 1.05 |
| **KEEP for memory only** | Exactness and storage pass, with pooled CI90 upper bound ≤1.01 against the faster control |
| **KILL for latency** | Pooled point ratio >1.05 against the faster control, or a principal regime regresses by more than 10% |
| **UNRESOLVED** | Intermediate results or intervals crossing the specified limits |

The 5% speed threshold is my proposed engineering margin. It exceeds the ≤1% gain-risk caution recorded at `ELPIS-MARGINS.md:13–14`.

The eventual model integration must additionally demonstrate exact continuation behavior across convolution, PLE, hidden anchor and target tokens. Preserve the W2 16-token continuation diagnostic in `BP:441–443`, then run the house draft-invariance battery.

### Gate D — Receipt

The proposed receipt destination is

`/home/omen/worktrees/minsky-omega-lab/omega/receipts/w3-gdn-deferred/w3_gdn_deferred_receipt.json`

Record source hashes, compiler flags, FP32 arithmetic contract, fixture identity, all raw paired measurements, each buffer allocation, maximum per-head error, continuation differentials, negative controls and the kept or rejected disposition.

The future GPU lane must use both house locks with the required bounded acquisition pattern and scratch-only builds.

---

## 16. Final architectural judgment

The strongest architecture is the one that makes rejected work cheap while preserving its useful information.

ReTree already demonstrates this principle for feed-forward KV state. Tentative rows occupy unused space, and the winning path becomes authoritative after selection.

The recurrent-state equivalent is to retain the original state and record the smaller update sufficient to reconstruct the winner.

Its cognitive equivalent is to retain independently checked intermediate conclusions.

Its distributed equivalent is to transmit the smallest sufficient witness and reserve complete state migration for genuine resumption.

These three mechanisms share one enforceable rule. **Speculation cannot mutate authoritative state until its acceptance condition has been established.**

That is the principle I would carry into Minsky-Omega v1.0 and Wave 3.

## SUMMARY

| Item | Final disposition | Decisive evidence |
|---|---|---|
| **W2-3 `3589fa4`** | **NEEDS-FIX** | Benchmark can falsely pass isolation and KV mutation checks |
| Tree positional algebra | KEEP | 1,218 independent full-width comparisons passed |
| Winner-path compaction | KEEP | 59,392 enumerated cases, sequential block-owned path loop |
| Winner hidden anchor | KEEP | Correct physical winner-row addressing |
| B=2 assistant | KEEP conditionally | Isolated activations and ordered shared scratch |
| DualGate | DEMOTE | Static zero target KV writes, incomplete continuation and lane verification |
| Adaptive ReTree | DEMOTE | Projected mixed 211–227 tok/s against measured K4 254.145 |
| W1-A suffix batch + JOIN + ReTree | **COLLAPSE** | One execution plan with explicit positions, addresses and visibility |
| AgencyBank and monitor | DEMOTE / COLLAPSE | Optional policy and shared telemetry |
| Continuation and C11 evidence | **KEEP** | 128 B root, 100/100 convergence |
| Duplicate Python evidence authority | **COLLAPSE** | Conflicting winner-selection semantics |
| OECP-2 | KEEP on demand | Warm 64-token migration costs 13.82 MB wire and 40.906 ms |
| W2-2 QJL/TurboQuant | Optional codec | Promising synthetic results, native and Colab packing differ |
| W2-4 selective inverse | **KILL as default** | Estimated condition 335 versus true 10,000 |
| W2-5 attention matching | DEMOTE | 64-anchor downstream KL 1.7159 |
| **Ceiling 4.0** | **Four primitives** | Continuation, execution plan, evidence, atomic commit |
| **Ceiling 5.0** | **Three mechanisms** | Deferred recurrent commit, inverse query rotation, transferable proof witnesses |
| **Killer Wave 3** | **`exp/omega-w3-gdn-deferred-commit`** | 390 proposed LOC, 3.958 MiB M7 recurrence log, 576/576 CPU prefix differentials, projected 55.27% state-traffic reduction |
| Audit discipline | COMPLETE | Read-only, CPU-only, no files changed, no GPU touched |