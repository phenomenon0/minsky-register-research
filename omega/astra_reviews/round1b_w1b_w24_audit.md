# ASTRA ROUND 1B — Systems and mathematical verification

| Candidate | Strict verdict | Decisive finding |
|---|---|---|
| W1-B `a78db5ac` | **NEEDS-FIX** | Publication succeeds atomically, but subsequent operations can destroy the published continuation while retaining its world and manifest identity. |
| W2-4 `afe34cc1` | **NEEDS-FIX** | The coherence guard admits numerically unstable inversions. Pool overflow silently leaves dangerous heads unprotected. The GPU harness cannot enforce the specified acceptance gates. |

**Do not bank W1-B or allocate GPU Slot #3 to the current W2-4 benchmark.**

All experiments below were CPU-only, using anonymous in-memory compilation and execution. No source files, receipts, or ledgers were modified. No GPU operations were performed.

## 1. Provenance and verification method

The following path abbreviations apply throughout.

| Symbol | Absolute path |
|---|---|
| `E` | `/home/omen/worktrees/eureka-minsky-omega-dist` |
| `L` | `/home/omen/worktrees/minsky-omega-lab/omega` |
| `R1` | `L/receipts/w1-continuation-core` |
| `R2` | `L/receipts/w2-gdn-unroll` |
| `B` | `/tmp/minsky-omega-build` |

Verified Git ancestry directly.

```text
afe34cc1a452994e5c00027f79963f53dba75c0a
└── a78db5ace51900e49a0262b2911a5396ec8c9751
    └── 89877cbf72b8f1f37ecc275be57c918847b9519c
```

`git diff a78db5ac..afe34cc1 --stat` produced exactly:

```text
host/llb_qwen_gdn_unroll.h   |  985 +
tests/test_qwen_gdn_unroll.c | 1172 +
2 files changed, 2157 insertions(+)
```

**Zero W1-B files changed.** The engine worktree remained clean throughout verification.

I applied the existing verdict gates, tolerance doctrine and `ELPIS-MARGINS.md`. The numerical thresholds below are the existing campaign thresholds. I introduced no replacement acceptance budgets.

Both receipt directories remain untracked in the lab worktree at `e2649510733d7d60144650c8a4fb68bf7e2ce6eb`. Their reviewed contents are therefore identified separately from the Git commits.

---

# 2. W1-B — `a78db5ac`

## 2.1 B1 — Continuation lifetime and ancestor pinning

**PASS. The original use-after-reclaim failure is fixed.**

`E/host/llb_continuation.h:462–494` now establishes the correct ordering.

1. Resolve and validate the destination.
2. Handle self-resume by establishing exactly one active pin.
3. Acquire the destination pin at line 480.
4. Publish `pool->active` at line 482.
5. Validate the old generation, release its pin and cascade reclamation at lines 484–490.

The reclamation predicate at lines 272–278 stops whenever the destination has an active pin. Consequently, reclaiming an ownerless descendant cannot cross the newly established authority.

### Independent in-memory C verification

I exercised the actual header with repeated fork, reserve, publish, resume, ownership-drop, DDB lookup and rewind operations.

| Scenario | Result |
|---|---|
| Two-slot ownerless ancestor | PASS |
| Four-level ownerless ancestor | PASS |
| Self-resume | PASS, active pin remains one |
| Initially nil authority | PASS |
| Stale authority referencing a reused physical slot | PASS |
| 1,000 consecutive two-slot rewinds | PASS, 1,000 descendant reclaims |
| 1,000 consecutive four-slot rewinds | PASS, 3,000 descendant reclaims |

After every rewind, the root remained resolvable, with `live_count == 1`, `active_pin == 1`, `child_pins == 0` and `owner_alive == 0`.

The committed regressions at `E/tests/test_oecp2_distributed.c:1876–1956` genuinely cover both ownerless-chain failures.

**Bank this individual repair.**

## 2.2 B2 — Canonical evidence join

**The two original capacity counterexamples are fixed. The unconditional associativity claim remains too broad.**

### What is correct

`E/host/llb_continuation.h:1004–1138` stages the complete union before installation.

- Lines 1012–1058 minimize the combined nogood antichain.
- Lines 1060–1099 normalize, sort and deduplicate atoms.
- Lines 1101–1112 count distinct claims.
- Lines 1114–1138 construct the private projection and install it only after successful recomputation.

For representable intermediate states, the operation implements

\[
(A,G)\sqcup(B,H)=
\left(A\cup B,\operatorname{Min}_{\subseteq}(G\cup H)\right).
\]

The identity

\[
\operatorname{Min}(\operatorname{Min}(G)\cup H)
=\operatorname{Min}(G\cup H)
\]

establishes associativity whenever both evaluation orders are defined.

I reproduced the committed regression suite, including all 263 Round 1A regression checks, with zero failures.

| Capacity test | Result |
|---|---|
| 63 claims plus two distinct new claims | `-15`, destination unchanged |
| 256 atoms plus one distinct atom | `-15`, destination unchanged |
| 64 supersets plus subsuming premises, both orders | PASS, two canonical nogoods |
| Associative groupings with representable intermediates | PASS |
| 64 incomparable nogoods plus one incomparable nogood | `-15`, destination unchanged |

Committed tests are at `E/tests/test_oecp2_distributed.c:1958–2031`.

### Remaining defect — bounded associativity

The statement at `E/host/llb_continuation.h:849–854,1156–1157` promises convergence for any permutation.

I constructed three valid stores:

- \(A\) contains 64 distinct three-bit masks, each including bit zero.
- \(B=\{2\}\) contains the independent bit-one premise.
- \(C=\{1\}\) contains the bit-zero premise subsuming every member of \(A\).

The independent C result was:

```text
merge(A,B) = -15
destination unchanged = 1
merge(A,merge(B,C)) = success
resulting nogoods = 2
```

The left grouping requires temporarily representing 65 incomparable nogoods. The right grouping requires only two.

The committed associativity test deliberately starts with 63 nogoods at lines 2011–2030, so both intermediate joins fit.

**Required correction:** restrict the convergence guarantee to successful representable joins and define retry or batch reconciliation for capacity failures. If unconditional bounded convergence is required, the representation needs an overflow strategy.

### Witness accounting

`E/host/llb_continuation.h:933–955,1185–1217` now clearly prioritizes distinct verified witnesses, then distinct supporting witnesses, followed by cumulative atom weights and counts.

That addresses the original repeated-witness example.

One unresolved issue remains. Line 933 maps a 64-bit witness identifier through `witness_id & 63`. Neither ingestion nor transport enforces the documented 0–63 domain.

I reproduced:

```text
Claim 10: three atoms from witness 2
Claim 20: independent witnesses 1 and 65

Claim 20 distinct witness popcount = 1
Winner = 10
```

The distinct witnesses collide in the same bit.

**Required correction:** validate witness identifiers before ingestion or introduce a collision-free witness mapping. Explicitly name the existing count fields as atom counts in the documentation.

## 2.3 B3 — Atomic publication and authority lifecycle

**The publication transaction itself is substantially repaired. The published-authority invariant still fails.**

### Verified repairs

| Mechanism | Source | Result |
|---|---|---|
| Fail-closed 64-key world setter | `E/host/llb_oecp2.h:1172–1191` | PASS |
| Existing sealed manifest validation | `:2013–2018` | PASS |
| Workspace CID equality | `:2016–2017` | PASS |
| Private world staging | `:2020–2035` | PASS |
| Private evidence staging and error propagation | `:2037–2061` | PASS |
| Continuation authority switch | `:2063–2083` | PASS |
| Final installation under the same mutex | `:2085–2100` | PASS |

I independently submitted a transaction containing 65 distinct evidence claims through the actual OECP-2 server dispatch.

```text
return code       -7
world_epoch        0
live continuations 0
world keys         0
evidence atoms     0
original world     preserved
active authority   nil
```

A subsequent valid transaction succeeded with epoch one, one evidence atom, the correct child authority and premise mask eight.

This closes the original partial-commit failure.

### BLOCKER B3.1 — `RELEASE` can destroy the published continuation

**Locations:** `E/host/llb_oecp2.h:1833–1834,2085–2092,2136–2166`.

`SEAL` establishes one manifest reference. Successful publication does not acquire an independent reference for the published world.

`RELEASE` can subsequently consume the last reference, clear the active pin, drop the continuation and free its manifest. The published world CID, manifest CID and epoch remain unchanged.

I reproduced the complete sequence through an in-memory OECP-2 server and client.

```text
PUBLISH_IF_CURRENT: success
world_epoch: 1
published child active: yes

RELEASE(published_child): success
active continuation nil: yes
published manifest CID unchanged: yes
published manifest still exists: no
world_epoch: 1
```

This violates the required invariant

\[
\mathrm{published}(W,F)
\Rightarrow
\mathrm{exists}(F)\land\mathrm{sealed}(F)
\land F.\mathrm{workspace}=W.
\]

**Required correction:** give the committed world its own manifest and continuation ownership reference. Transfer that reference during successful publication and release the previous committed reference afterward.

### BLOCKER B3.2 — Standalone resume can diverge from published authority

`E/host/llb_oecp2.h:1889–1924` accepts any sealed manifest and switches the shared `cont_pool.active` authority without updating the identified committed world.

My independent replay produced:

```text
Published winner token: 5000
RESUME(other sealed manifest): success
Active continuation token: 5001
Published manifest CID: still winner
```

There is a related premise-lifetime defect. Standalone resume creates a root with zero premises at lines 1908–1910. Later publication reuses the existing root at lines 2065–2076 without reconciling the transaction's premise mask.

```text
Previously resumed child
Publish premise mask = 16
Publish result = success
Active slot premise mask = 0
```

The published branch consequently escapes its intended DDB dependency.

**Required correction:** separate private session resume from committed authority, or enforce a coupled transition for every operation capable of replacing shared authority. Validate the existing continuation's premises during publication.

### B3.3 — Evidence-world consistency

The server decodes `ev.world_id` at line 2050 and ingests it at line 2054 without establishing its relationship to the selected world.

I successfully committed an evidence event carrying `world_id = 999` into epoch two.

Round 0 explicitly requires accepted tool results to belong to the selected world at `L/astra_reviews/round0_raw_astra.md:1600–1607`.

The manifest's `evidence_root` is also a fixed synthetic identity in `E/tests/test_oecp2_distributed.c:1080–1084`. The race does not establish that the committed evidence projection corresponds to that root.

Define and enforce the world-to-evidence identity contract before banking this as a complete transaction.

### Does the 20-process race genuinely migrate continuations?

**Yes, within its synthetic fixture scope.**

`E/tests/test_oecp2_distributed.c:848–879,1110–1142,1621–1668` demonstrates that each racer constructs an actual 16-token package, binds its workspace root, offers the manifest, transfers requested objects and seals it before reaching the barrier.

There are ten rounds of two fresh racer processes, for 20 racer executions.

The race establishes real serialized competition. However, lines 1678–1685 call `RESUME` to verify the winner. That operation can itself install the expected authority, masking an incorrect publication switch.

My separate inspection verified the authority immediately after successful publication, before any subsequent resume.

The migration remains a synthetic KV fixture. `llb_cont_create_root()` reconstructs cursor and premise metadata at `E/host/llb_continuation.h:311–330`. It does not populate the complete runtime object handles enumerated at lines 73–85.

## 2.4 B4 — Source, executable, receipt and taint verification

### Digest parity

**PASS for every recorded W1-B artifact digest.**

I compared each source against `git show a78db5ac:<path>`, hashed the recorded scratch executables and independently rebuilt the executables in anonymous memory.

| Artifact | SHA-256 prefix | Result |
|---|---|---|
| `host/llb_minsky_jump.h` | `fa88d4b9b903` | Match |
| `host/llb_continuation.h` | `9b2fcd9b3f80` | Match |
| `host/llb_oecp2.h` | `43fd99e7f8b9` | Match |
| `tests/test_minsky_jump.c` | `a67d0a767ecb` | Match |
| `tests/test_oecp2_distributed.c` | `0777360ccb8e` | Match |
| Distributed Clang executable | `20663ae03336` | Exact rebuild |
| Distributed GCC executable | `bdca3745f783` | Exact rebuild |
| Distributed ASan executable | `46ac32b28d10` | Exact rebuild |

All **nine** W1-B CPU executables, including the register and jump suites, reproduced byte for byte.

Receipt reference `R1/SUMMARY.md:19–34`.

Both logical-state SHA-256 values in `R1/w1_continuation_oecp2_receipt.json:41,58` also reproduced exactly.

### Assertion counts

| Tier | Register | Jump | Distributed | Total |
|---|---:|---:|---:|---:|
| Clang | 3,403 | 1,237 | 23,743 | 28,383 |
| GCC | 3,403 | 1,237 | 23,742 | 28,382 |
| ASan + UBSan | 3,403 | 1,237 | 23,742 | 28,382 |

The additional Clang assertion comes from the receipt-write check at `E/tests/test_oecp2_distributed.c:2080–2082`. The macro increments its counter before evaluating the expression.

The distributed replay used anonymous socket pairs, inherited memory descriptors and the transport's `write()` fallback because the sandbox prohibits named socket binding and socket `send()`. It preserved worker and racer `execv`, protocol framing, transaction dispatch and assertions.

LeakSanitizer could not run under the sandbox's tracing restrictions. The sanitizer rerun used `detect_leaks=0`. The historical leak-free result remains independently unconfirmed, although its executable digest reproduced.

### Expanded transactional taint tests

**PASS.**

- `E/tests/test_minsky_jump.c:622–644` genuinely taints a register before triggering `INT64_MAX + 1`.
- Lines 646–660 execute a tainted increment loop against a 16-step limit.
- Both compare the complete VM and executor snapshots.
- `E/host/llb_minsky_jump.h:374–379,500–506` restores registers, taint mask, operation count and executor state.

### BLOCKER B4.1 — RoPE frequency identity remains incomplete

`E/host/llb_oecp2.h:815–832` hashes the head dimension, pairing, theta, active interval and one active/inactive byte per pair.

The live implementation at `E/host/llb_gemma4.h:1013–1046` computes

\[
\omega_r=
\frac{\theta^{-2r/d_{\mathrm{rope}}}}
{\texttt{rope\_freqs.weight}[r]}
\]

for active pairs, subject to the inactive-frequency convention.

Two schedules can share the current encoded fields while differing in an active frequency multiplier.

The new CID therefore establishes mask and parameter identity. It does not explicitly establish the frequency-vector identity required at `L/astra_reviews/round0_raw_astra.md:1673`.

**Required correction:** bind the canonical effective frequency vector, or all inputs and the exact derivation convention, into the numerical contract. Add a regression changing one active multiplier while preserving the active mask.

### Outstanding wire gate

The recorded arithmetic is correct.

\[
100\frac{41,943,040}
{83,886,080+256(120+68)}
=49.9713299\%.
\]

`E/tests/test_oecp2_distributed.c:1352–1363` calculates framed global wire reduction but asserts 50% only for payload.

`L/AUTORESEARCH_LEDGER.md:31` still specifies a 50% global wire cut. The measured result misses by **0.02867 percentage points**. The warm migration achieves the required reduction at **94.5247%**.

This remains a gate-definition discrepancy requiring explicit resolution.

### W1-B verdict

**NEEDS-FIX.** The lifecycle repair, canonical two-store join, transactional staging, taint coverage and artifact parity are substantial successes. Published-authority lifetime and frequency identity remain blocking defects.

---

# 3. W2-4 — `afe34cc1`

## 3.1 Forward and inverse algebra

**PASS in real arithmetic.**

The state layout is

\[
S_t\in\mathbb R^{128_v\times128_k}.
\]

Each row represents one value dimension. The columns represent key dimensions.

| Operation | Live engine `E/host/llb_qwen4.cuh` | Candidate `E/host/llb_qwen_gdn_unroll.h` |
|---|---|---|
| Four-tap causal convolution | 1565–1587 | 194–216 |
| Sigmoid and decay | 1591–1600 | 139–157 |
| Key normalization | 1604–1615 | 179–185 |
| Modulo key-head broadcast | 1622–1626 | 237–244, 561–566 |
| Decay before dot product | 1655–1661 | 380–389 |
| Delta computation | 1669 | 390 |
| Rank-one update | 1670–1674 | 391–393 |
| Query readout | 1675 | 394–396 |
| CUDA forward recurrence | 1655–1674 | 834–859 |

The exact forward equation is

\[
S_t=\alpha_t S_{t-1}
+\beta_t(v_t-\alpha_t S_{t-1}k_t)k_t^\top.
\]

Equivalently,

\[
S_t=\alpha_t S_{t-1}(I-\beta_t k_tk_t^\top)
+\beta_t v_tk_t^\top.
\]

Let \(\delta_t=\beta_t(v_t-\alpha_t S_{t-1}k_t)\). Multiplying the update by \(k_t\) gives

\[
S_tk_t=\alpha_tS_{t-1}k_t+\delta_t\|k_t\|^2.
\]

Consequently,

\[
\boxed{\delta_t=
\frac{\beta_t(v_t-S_tk_t)}
{1-\beta_t\|k_t\|^2}}
\]

and

\[
\boxed{S_{t-1}=
\frac{S_t-\delta_tk_t^\top}{\alpha_t}}.
\]

The CPU implementation at lines 404–423 and CUDA implementation at lines 889–916 use the correct non-unit-key denominator.

The CPU reverse traversal at lines 675–682 and CUDA traversal at lines 889–891 correctly reverse chronological order.

### FP32 qualification

The claim of guaranteed strict positivity at candidate lines 179 and 401 is false in floating-point arithmetic.

My CPU check produced:

```text
L2 normalization of 8e₁ with epsilon 1e-6: k[0] = 1
sigmoid(20): beta = 1
denominator = 0
```

This is why classification must remain fail-closed even for mathematically normalized keys.

The CPU convolution also uses ordinary expressions at line 208, while the engine uses nested FMAs at `llb_qwen4.cuh:1577`. CPU and CUDA normalization reductions differ. Algebraic correspondence is established. Bit-identical arithmetic across these paths is unproven.

## 3.2 BLOCKER W2-A — The coherence-adjusted guard is unsound

The actual implementation at `E/host/llb_qwen_gdn_unroll.h:471–525,571–595,751–782` computes

\[
\sigma_t=\frac1{1-\beta_t\|k_t\|^2},
\]

\[
c_0=1,\qquad
c_t=\max(128^{-1/2},|k_t^\top k_{t-1}|),
\]

with coherence clipped to one, followed by

\[
\widehat\kappa_L=
\prod_{t=0}^{L-1}
\frac{1+c_t(\sigma_t-1)}{\alpha_t}.
\]

This differs from the product specified in `L/dossiers/wave2_ceiling3_blueprints.md:367–369` and advertised in the candidate header at line 9.

### The proposed constant-beta counterexample

There is an important qualification. The implementation sets \(c_0=1\), even for alternating orthogonal keys.

For unit keys alternating between \(e_1,e_2\),

\[
\widehat\kappa_L=
\alpha^{-L}\sigma
[1+128^{-1/2}(\sigma-1)]^{L-1}.
\]

At sufficiently high constant beta, the guard still triggers.

Independent C runs with \(\alpha=0.95\) produced:

| Beta | Horizon | Computed guard | Spilled |
|---:|---:|---:|---|
| 0.99 | 4 | \(1.1377\times10^5\) | Yes |
| 0.999 | 4 | \(8.7104\times10^8\) | Yes |
| 0.99 | 7 | \(1.2298\times10^8\) | Yes |
| 0.999 | 7 | \(7.2146\times10^{14}\) | Yes |

**The specific constant high-beta sequence does not bypass this implementation.**

### A stronger counterexample

Keep the alternating keys. Assign a low beta to even steps and a high beta to odd steps.

\[
k_{2m}=e_1,\quad k_{2m+1}=e_2,
\qquad
\beta_{2m}=0.1.
\]

Every high-beta step repeatedly contracts the same \(e_2\) direction. Adjacent coherence never detects that repetition.

The true inverse amplification along that direction is

\[
\kappa_{e_2}=
\alpha^{-L}
\left(1-\beta_{\mathrm{odd}}\|k\|^2\right)^{-\lfloor L/2\rfloor}.
\]

I compiled the actual committed C header in memory. The test used 128-dimensional normalized basis keys, \(\alpha=0.95\), \(v_j=1\), and initial rows \(0.125e_2^\top\).

| Horizon | Odd beta | Guard | Actual directional amplification | Spilled | Measured relative Frobenius error | Gate |
|---:|---:|---:|---:|---|---:|---:|
| 4 | 0.996 | 728.940 | 76,696.9 | No | **0.0102465** | 0.00025 |
| 7 | 0.980 | 248.204 | 178,972 | No | **0.0540050** | 0.001 |

The violations are **40.99× and 54.01×**.

I repeated both experiments with every initial matrix element equal to 0.125. The corresponding errors remained above their gates at \(9.0567\times10^{-4}\) and \(4.7734\times10^{-3}\).

This failure survives a dense initial state.

### Why the proof fails

Define the inverse linear operator

\[
B_t=\alpha_t^{-1}
\left(I+\frac{\beta_t}{1-\beta_t\|k_t\|^2}
k_tk_t^\top\right).
\]

The relevant amplification is

\[
\left\|B_{L-1}B_{L-2}\cdots B_0\right\|_2.
\]

A valid conservative bound is

\[
\left\|\prod B_t\right\|_2
\leq
\prod_t\frac1{\alpha_t(1-\beta_t\|k_t\|^2)}
\]

in the positive-denominator regime.

Adjacent coherence alone cannot bound this product. It discards information about directions encountered two or more steps earlier.

Furthermore, the estimate \(10^3\sqrt7\,2^{-24}\) at blueprint line 376 assumes a rounding-error model that has not been established. It omits correlated errors, dot-product accumulation, denominator sensitivity and cancellation relative to the reference state.

**The guard is a heuristic. It cannot support the advertised error guarantee.**

## 3.3 Real GGUF gates and eraser occupancy

### Receipt reproduction

I independently rebuilt all three CPU executables byte for byte and verified the CUDA binary's recorded digest without executing it.

The Clang CPU run regenerated `R2/w2_gdn_unroll_cpu_receipt.json` **byte for byte**, with 242 checks and zero failures.

The GCC and sanitizer CPU runs produced 241 checks each and zero failures, subject to the previously stated LSan limitation.

However, `E/tests/test_qwen_gdn_unroll.c:224–245,642–695` loads real `ssm_a` and `ssm_dt.bias`, then randomly generates the initial state, queries, keys, values and both gate preactivations.

In particular, line 685 generates

\[
b_{\rm raw}\sim\mathcal N(-0.5,1).
\]

The receipt fixture's measured beta range was **0.0156343–0.9558263**, with zero values at or above 0.99 across 6,144 observations.

### Independent model-derived CPU probe

I read the actual tensors from:

`/mnt/storage/models/qwen3.5-9b/Qwen3.5-9B-Q8_0.gguf`

I performed an independent CPU-only FP32 forward calculation with dequantized Q8_0 weights, causal convolution, recurrent updates, attention, normalization and feed-forward layers. The 18-token input was `The quick brown fox jumps over the lazy dog. What is 2+2?\n`.

I evaluated both relevant downstream gating conventions.

| Reference convention | Measured beta range | Beta ≥ 0.99 | Beta ≥ 0.999 |
|---|---:|---:|---:|
| Qwen3.5 SiLU gated RMSNorm | 0.010169–0.999622 | 105 | 3 |
| Q4 sigmoid gated RMSNorm | 0.000001911–0.999974 | 150 | 20 |

Each row contains 13,824 gate observations.

The conventions are grounded in `E/host/llb_pf.cuh:175–205`, `/home/omen/llama-d1-src/src/models/qwen35.cpp:257–265,372–387` and `E/host/llb_qwen4.cuh:1681–1694`. The actual beta projection is visible at `E/host/llb_qwen4.h:3685–3692`.

These are short CPU reference probes. They do not establish the exact deployed CUDA activation distribution. They do establish that the receipt's synthetic beta distribution misses a materially important regime.

### Occupancy comparison

I recomputed both classifiers on identical logged inputs, preserving the existing \(\alpha<0.15\) guard.

| Input | Horizon | Coherence guard | Conservative product |
|---|---:|---:|---:|
| Receipt simulation | 4 | 43 | 52 |
| Receipt simulation | 7 | 67 | **149** |
| Receipt simulation | 8 | **85** | **192** |
| Qwen3.5 CPU reference, positions 10 onward | 4 | **159** | **210** |
| Same | 7 | **285** | **382** |
| Same | 8 | **324** | **445** |
| Q4 CPU reference, positions 10 onward | 4 | **203** | **229** |
| Same | 7 | **290** | **334** |
| Same | 8 | **328** | **361** |

Counts are distinct heads out of 768, before pool truncation.

The actual eight-step synthetic fixture uses **85 heads**, correcting the approximately 71 reported at `R2/SUMMARY.md:63`.

I also fed the Q4 CPU reference activations directly into the committed C unroller, starting from the state after ten prefix tokens.

| Horizon | Requested | Saved | Worst-head relative Frobenius error | Heads exceeding gate |
|---:|---:|---:|---:|---:|
| 4 | 203 | 96 | **0.0598639** | 89 |
| 7 | 290 | 96 | **126.419** | 146 |

Both forward and rollback returned success. At four steps, a head with guard at or below 1,000 independently reached \(5.6622\times10^{-4}\).

The blueprint's live four-step kill threshold is greater than 25% of heads, or more than 192 heads. The Q4 CPU probe exceeds that threshold. The formal live-GPU kill decision remains unmeasured.

## 3.4 Eraser pool and partial acceptance

### One anchor per head is sufficient

**PASS for the actual snapshot mechanism.**

The implementation allocates 96 total head matrices across the entire round.

`E/host/llb_qwen_gdn_unroll.h:284–295,317–323,528–552` establishes a single pool index per head.

For batch classification, an eraser saves one pre-round matrix \(S_0^{(h)}\).

For \(M=8\) and four accepted transitions,

\[
S_4^{(h)}
=F_3(F_2(F_1(F_0(S_0^{(h)})))).
\]

The corresponding implementation is:

- CPU restore and replay at lines 650–663.
- CUDA restore and replay at lines 939–980.

Therefore 43 repeatedly triggering heads require 43 snapshots, not 344. The replay cost is \(O(a d^2)\) per saved head.

I independently compared all 85 saved heads in the synthetic eight-step fixture against clean four-step FP32 execution.

```text
Spilled heads:             85
Partial replay mismatches:  0
```

The online implementation additionally supports a mid-round spill anchor and inverse traversal of the earlier prefix at lines 664–672. Its explanatory comment at lines 620–625 incorrectly describes parts of this branch.

### Memory arithmetic

`E/host/llb_qwen_gdn_unroll.h:99–132` and `E/host/llb_q35_minsky.h:293–326` support the following calculations.

\[
S_{\rm head}=128^2(4)=65,536\text{ B}.
\]

\[
S_{\rm all}=24(32)(65,536)=48\text{ MiB}.
\]

\[
\text{Log/token}=24(16\cdot128+32\cdot128+64)4
=595,968\text{ B}.
\]

| Component | 96-cap | 64-cap |
|---|---:|---:|
| Eight-step log | 4.546875 MiB | 4.546875 MiB |
| Sparse anchors | 6 MiB | 4 MiB |
| Additional convolution history | 9 MiB | 9 MiB |
| **Total payload** | **19.546875 MiB** | **17.546875 MiB** |
| Reduction against 384 MiB | 19.6451× | 21.8842× |
| Reduction against 114 MiB | 5.8321× | 6.4969× |

The payload arithmetic is correct. These totals exclude auxiliary mappings and counters.

For the synthetic eight-step fixture, 85 snapshots plus the log require **9.859375 MiB** of incremental snapshot/log writes. At full 96-head occupancy, this becomes **10.546875 MiB**. The reported 5.80–8.73 MiB range at `R2/SUMMARY.md:41` does not cover the measured eight-step case.

### Important live-engine baseline discrepancy

`E/host/llb_qwen4.h:950,1810–1825,4261–4264,4323–4325` establishes:

```text
Q4_MTP_MAX_K = 6
B = k_actual + 1
maximum current verification batch = 7
maximum current S_ring allocation = 6 × 48 MiB
```

The live maximum under this configuration is **288 MiB**, giving a 14.73× comparison against the proposed 96-cap payload.

The 384 MiB comparison is valid for the hypothetical eight-slot design. It is not the current maximum allocation of this engine.

There is also an integration-sensitive offset. The engine sets `n_emit = n_accept + 1` at line 4368 and indexes `S_ring[n_accept]` at line 4417. A future integration must translate accepted draft count into retained state transitions correctly.

## 3.5 BLOCKER W2-B — Pool overflow is unsafe

### Batch CPU

At `E/host/llb_qwen_gdn_unroll.h:528–553`, excess candidates are silently discarded after selecting the largest 96 guard values.

The function nevertheless returns success at line 614.

The test at `E/tests/test_qwen_gdn_unroll.c:753` checks `erasers_used <= max_erasers`. This condition is guaranteed by truncation and cannot detect excess demand.

### Streaming CPU

Line 598 returns `LLB_GDN_ERR_POOL_EXCEED` after preceding heads may already have mutated their matrices. The completed-step counter advances only at line 612.

### CUDA

Lines 786–793 increment the allocator beyond capacity and assign `-1` to rejected heads. Their eraser bits remain clear. They subsequently enter the inverse kernel.

The CUDA benchmark reads the resulting count at `E/tests/test_qwen_gdn_unroll.c:948` but proceeds without checking overflow.

### Independent 97-head reproducer

I used 97 fast-decay heads, a 96-slot pool, \(\alpha=10^{-4}\), \(\beta=0.5\) and four transitions.

| Mode | Forward result | Observed failure |
|---|---|---|
| Batch | Success | Unprotected head restored to approximately \(-4.30462\times10^9\), expected 1 |
| Streaming | `-3` | Earlier head already mutated, `steps_logged == 0`, rollback returns `-4` |
| Batch with zero decay | Success | Unprotected inverse produced NaN |

**Required correction:** count required anchors before mutation. If the count exceeds capacity, reject the round or choose a safe fallback. Never route discarded erasers through the inverse kernel.

### Additional classification defect

Batch classification executes only when `t_base == 0` at line 477. Online classification executes only when `!preclassify_batch` at line 571.

Consequently, a second batch-mode forward call within a round bypasses both guards.

I reproduced the following using the same eight transitions.

| Invocation | Guard | Saved heads | Restored scalar |
|---|---:|---:|---:|
| One eight-step call | \(2.56\times10^{18}\) | 1 | 1 |
| Two four-step calls | 16 | 0 | \(-4.30462\times10^9\) |

Both invocations returned success.

Reject appended batch calls or implement cumulative classification and transactional spill handling.

## 3.6 Multi-round convolution history

**PASS for the standalone CPU ring.**

`E/host/llb_qwen_gdn_unroll.h:197–216` reads the preceding three raw inputs and writes each new input modulo 16.

After rolling back \(L\) speculative positions, the oldest required raw input is \(L+3\) positions behind the speculative cursor. For the declared \(L\le12\),

\[
L+3\le15<16.
\]

The prior three inputs therefore survive.

I independently executed five consecutive eight-step speculative rounds at the full 8,192-channel width, accepting `[4,7,3,6,4]` transitions. I compared outputs and retained history against an unbounded linear-history reference.

```text
Final committed position: 24
History/output mismatches: 0
```

The committed test at `E/tests/test_qwen_gdn_unroll.c:430–470` independently resets its ring for each horizon. My additional test covers consecutive partial acceptance and wrapping.

**CUDA integration remains absent.** Existing convolution paths at `E/host/llb_qwen4.cuh:1572–1579,5001,5020,7106–7115` still use four-slot indexing. The benchmark does not allocate or exercise the proposed expanded ring.

## 3.7 CUDA kernel audit

All four kernels reside in `E/host/llb_qwen_gdn_unroll.h`. The test file launches them and defines no additional CUDA kernels.

| Kernel | Geometry | Static assessment |
|---|---|---|
| `q4_gdn_classify_and_spill_cuda`, 732–811 | Grid `(32,24,1)`, 256 threads | Bounds and synchronization sound for fixed geometry. Overflow semantics fail. |
| `q4_gdn_forward_logged_cuda`, 815–862 | Grid `(32,8,24)`, 128 threads | Correct row ownership, modulo broadcast, FP32 state update. |
| `q4_gdn_unroll_sm`, 867–920 | Same | Correct inverse and reverse traversal for protected inputs. |
| `q4_gdn_restore_erasers_cuda`, 924–981 | Same | Correct single-anchor restore and optional prefix replay. |

### Geometry and synchronization

For each recurrence block,

\[
j=16\,\mathrm{blockIdx.y}+
\lfloor\mathrm{threadIdx.x}/8\rfloor.
\]

The eight lanes assigned to one row access four `float4` elements each.

\[
s_8+8i\in[0,31].
\]

This covers exactly 128 scalar columns without overlap.

The shuffle reductions use `__shfl_xor_sync`, with offsets 4, 2 and 1. XOR with those offsets preserves the higher lane bits, giving four independent eight-lane reductions per warp.

At the fixed launch geometry, the full mask is valid. Eraser skips are uniform within the head block.

The classifier uses two shared scalars and a block-wide barrier at line 799. Its classification branch is completed before other threads consume the shared decision. I found no shared-memory bank or synchronization defect at the specified dimensions.

The state contains 12,582,912 floats. Its largest valid scalar index is 12,582,911. The pointer expressions use `size_t` before the relevant products.

### Remaining CUDA concerns

1. The CPU classifier uses double-precision accumulation and a denominator threshold of \(10^{-7}\). CUDA uses FP32 and \(10^{-6}\) at lines 760–765.
2. The CUDA classifier computes the key norm serially, while the inverse kernel uses an eight-lane reduction. Classification and inversion can therefore evaluate different rounded denominators.
3. The fixed vector layout requires `head_dim == 128` and at most 32 value heads. The kernel interface accepts broader dimensions without enforcing those requirements.
4. The classifier assigns overflowing candidates by atomic arrival order. Which heads lose protection can vary between executions.
5. The classifier performs its cumulative norm and coherence work in thread zero. Its cost is excluded from the reported benchmark timing.

These are static findings. No CUDA execution or compute-sanitizer result is claimed.

## 3.8 BLOCKER W2-C — `--gpu-bench` cannot establish the required verdict

The frozen harness requirements are at `L/dossiers/wave2_ceiling3_blueprints.md:438–443`.

| Required measurement | Current implementation | Result |
|---|---|---|
| Real Q4_K_M model, 256-token prefill | Q8_0 decay parameters plus synthetic simulation, lines 873–886 | Missing |
| Live activation logging | Host-generated arrays copied to device, 916–920 | Missing |
| FP32 clean model-state reference | Random initial state widened to FP64, 642–651 | Incomplete |
| Selective rollback L=1,2,4,7 | 932–967 | Present |
| GPU partial MTP rollback | Restore always receives `t_after=0` | Missing |
| Expanded convolution ring | No device allocation or test | Missing |
| 16/16 greedy continuation | No decoding | Missing |
| Step-zero KL below \(10^{-6}\) | No logits | Missing |
| Five-prompt occupancy | One simulation | Missing |
| Four-step latency below 180 µs | Median measured, no threshold enforcement | Incomplete |
| Overflow rejection | Count read without enforcement | Missing |
| Numerical failure exit status | Returns zero at line 1042 | Missing |

The timing loop at lines 969–999 contains 16 warmups and 101 measured samples. CUDA events isolate the inverse and restore kernels appropriately for a microbenchmark.

It excludes log generation, classification, spilling and the state reset. Those exclusions must be disclosed separately from end-to-end rollback cost.

More seriously, `measure_error_vs_f64()` skips non-finite elements at lines 339–343. The GPU harness merely prints their count. A numerically failed run can still exit successfully.

The GPU receipt at lines 1005–1025 reports calculated memory accounting rather than measured device allocation and contains no enforceable overall verdict.

**The current command can produce a successful process exit while violating every numerical and occupancy gate.**

---

# 4. Recommended remediation

## W1-B

1. Pin the published manifest independently of client ownership.
2. Isolate private resume authority from committed authority.
3. Bind existing continuation premises and incoming evidence to the selected world.
4. Encode effective RoPE frequency-vector identity.
5. Specify bounded-join failure semantics and validate witness identity.
6. Resolve the 49.9713% framed-wire result against the existing ledger requirement.

## W2-4

1. Replace adjacent coherence as the sole safety certificate.
2. Make pool capacity failure transactional in both CPU modes and CUDA.
3. Reject or correctly classify appended batch calls.
4. Integrate the expanded convolution history and live per-layer memory layout.
5. Replace the synthetic-only GPU gate with the specified real-model differential harness.
6. Require nonzero failure exits before generating a passing receipt.

### A tighter mathematical alternative worth testing

The inverse operators differ from isotropic scaling only inside

\[
\mathcal K=\operatorname{span}\{k_0,\ldots,k_{L-1}\},
\qquad \dim\mathcal K\le L.
\]

For an eight-step window, one can evaluate the operator product on an orthonormal basis of at most eight dimensions. The orthogonal complement contributes only the scalar decay amplification.

I independently evaluated this construction using FP64 QR and singular-value decomposition on the existing receipt simulation.

| Horizon | Current coherence classifier | Conservative product | Exact restricted operator norm |
|---:|---:|---:|---:|
| 4 | 43 | 52 | 42 |
| 7 | 67 | 149 | 74 |
| 8 | 85 | 192 | 83 |

All counts include the existing fast-decay guard.

At seven steps, the adjacent-coherence classifier missed seven heads whose actual inverse operator norm exceeded 1,000.

This provides a promising direction for retaining the sparse pool on the synthetic fixture. It still requires live activation occupancy tests, a rounding-error analysis and performance measurements. I would not preregister it as an accepted replacement yet.

The original numerical gates should remain unchanged.

## SUMMARY

| Candidate | Verified | Remaining blockers | Strict verdict |
|---|---|---|---|
| **W1-B `a78db5ac`** | Ancestor pinning, atomic two-store merge, staged publication, expanded taint rollback, all recorded digests, nine reproducible CPU executables, ten single-winner races | Published manifest can be reclaimed, resume can diverge from committed authority, premise/evidence binding, incomplete RoPE identity, bounded convergence qualification, wire gate discrepancy | **NEEDS-FIX** |
| **W2-4 `afe34cc1`** | Forward/inverse algebra, single-anchor replay, five-round CPU convolution history, payload arithmetic, fixed-shape CUDA indexing, reproducible CPU receipt | Guard violations of **40.99× / 54.01×**, unsafe pool overflow, skipped batch classification, model-derived occupancy above capacity, incomplete GPU acceptance harness | **NEEDS-FIX** |

**Coordinator recommendation:** retain the existing rollback path. Hold GPU Slot #3 until W2-A, W2-B and W2-C are repaired. The present CPU evidence already establishes correctness failures that GPU timing cannot resolve.