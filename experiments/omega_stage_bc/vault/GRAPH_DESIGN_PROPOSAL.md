# Minsky Ceiling 7.0+ Obsidian Knowledge-Graph Vault Design Proposal

| Provenance Field | Binding |
|---|---|
| **Author** | `@astra-vault-bridge` (Vault Co-Architect & Astra Round 4 Runner) |
| **Target Directory** | `/home/omen/worktrees/minsky-omega-lab/omega/c7_rsi_roof/vault/` |
| **Date** | 2026-12-26 |
| **Single Numeric Truth Source** | `specs/c7_claims.json` (v3.0.0, `sha256: 63fb5b720cf7002c`) |
| **Writing & Diagram Doctrine** | `technical-explainer` (`--register paper`: plain declarative English, progressive motivation, monochrome-first pictorial/mechanistic diagrams, zero hype, zero glossary tax in titles/openers, zero HTML tags in Mermaid labels) |
| **Vault Size** | **29 atomic Markdown files** (`1` Level-0 Root MOC + `28` zoomable atomic nodes across Levels 1–4 and `05_Tutorials/`) |

---

## 1. Design Principle: Strict `A ⊂ B ⊂ C` Zoom Hierarchy

A monolithic architecture report forces every reader to hold the entire system in working memory at once. This vault replaces the monolith with a **zoomable directed acyclic graph** organized around one structural rule: **every concept node has one canonical parent (`A ⊂ B ⊂ C`) and a short, bounded set of children**, plus explicit provenance edges tracing `Sources → Ideas → Mechanisms → Things`.

- **Zoom Out (`parent`):** Move upward from a concrete C11 struct or Lean theorem (`L3`) to the compounding loop it serves (`L2`), the roof law that forces it to exist (`L1`), and the bird's-eye map (`L0`).
- **Zoom In (`children`):** Start at `L0` and descend one concrete problem at a time—never dumping a multi-part taxonomy before motivating each piece from the failure that requires it.
- **Trace Provenance (`sources` / `things`):** From any mechanism (`L3`), jump sideways to the primary papers that proved its boundary (`L4`) or directly to the verified header, Lean module, and SHA-256 receipt on disk (`things`).

### Vault Zoom Map (`L0 → L1 → L2 → L3 → L4` + Tutorials)

```mermaid
flowchart TD
    L0["L0: 00_MOC_Minsky_Ceiling_7_Roof"]
    L1A["L1: Defensible Roof (K_g)"]
    L1B["L1: Verification Bottleneck"]
    L1C["L1: Governing Transactional Law"]
    L1D["L1: Twenty Killed Myths"]

    L2O["L2: Four Ranked Loops Overview"]
    L2A["L2: Loop A (Kernel RSI)"]
    L2B["L2: Loop B (Parent-Memory Discovery)"]
    L2C["L2: Loop C (Typed Search / HGM CMP)"]
    L2D["L2: Loop D (Specialists Hub)"]

    L3D["L3a: Loop D Sub-Nodes (Docs, JIT, Traces, Compile-vs-Interpret)"]
    L3M["L3b: 8 Concrete C11 & Lean Mechanisms"]
    L4["L4: 4 Primary-Source Lineage Nodes"]
    TUT["05_Tutorials: 3 Hands-On Walkthroughs"]

    L0 --> L1A
    L0 --> L1B
    L0 --> L1C
    L0 --> L1D
    L0 --> L2O
    L0 --> TUT

    L2O --> L2A
    L2O --> L2B
    L2O --> L2C
    L2O --> L2D
    L2D --> L3D

    L1C --> L3M
    L2A --> L3M
    L2B --> L3M
    L2C --> L3M
    L2D --> L3M

    L3M -. "grounded by" .-> L4
    L1B -. "bounded by" .-> L4
```

---

## 2. Folder Layout, YAML Frontmatter Schema & Vault Invariants

### 2.1 Directory Tree

```text
vault/
├── GRAPH_DESIGN_PROPOSAL.md
├── 00_MOC_Minsky_Ceiling_7_Roof.md
├── 01_Roof_and_Laws/
│   ├── 01_Defensible_Roof_Kg.md
│   ├── 02_Verification_Bottleneck.md
│   ├── 03_Governing_Transactional_Law.md
│   └── 04_Twenty_Killed_Myths.md
├── 02_Four_Ranked_Loops/
│   ├── 05_Loops_Overview.md
│   ├── 06_Loop_A_Kernel_RSI.md
│   ├── 07_Loop_B_Parent_Memory_Discovery.md
│   ├── 08_Loop_C_Typed_Search_HGM.md
│   ├── 09_Loop_D_Specialists_Hub.md
│   └── Loop_D_Specialists/
│       ├── 10_Specialist_From_Docs.md
│       ├── 11_Specialist_In_Time_JIT.md
│       ├── 12_Specialist_From_Verified_Traces.md
│       └── 13_Compile_vs_Interpret_Law.md
├── 03_Mechanisms_and_Things/
│   ├── 14_LlbExtensionV1_112B.md
│   ├── 15_Six_Seals_Single_Materializer.md
│   ├── 16_Three_Level_TCB.md
│   ├── 17_Effect_Matrix_KV_Provenance.md
│   ├── 18_Atomic_Additive_Work_Ledger.md
│   ├── 19_Lossless_Belnap_Compaction.md
│   ├── 20_Eight_Active_LOO_GC.md
│   └── 21_Lean_437_Diff_Corpus.md
├── 04_Sources_Lineage/
│   ├── 22_Lineage_Early_Computation.md
│   ├── 23_Lineage_Early_Neural_Nets.md
│   ├── 24_Lineage_Frontier_Specialists_TTT.md
│   └── 25_Lineage_Frontier_RSI_AntiCollapse.md
└── 05_Tutorials/
    ├── 26_Tutorial_1_Transaction_Walkthrough.md
    ├── 27_Tutorial_2_Specialist_Decision_Tree.md
    └── 28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1.md
```

### 2.2 Mandatory YAML Frontmatter Contract (Every Node)

```yaml
---
id: c7-l3-extension-v1
title: "112 B LlbExtensionV1 Universal Descriptor"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
sources:
  - "[[22_Lineage_Early_Computation]]"
things:
  - "specs/llb_c7_extension.h"
  - "specs/c7_claims.json#locked_omega_abis"
  - "prototypes/stage_a_c11_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-3
  - c7/mechanism
  - c7/abi
---
```

### 2.3 Structural & Visual Verification Invariants

1. **Zero Broken Wikilinks & Zero Orphans:** Every `[[target]]` resolves to an existing filename in `vault/`. Every node at `level >= 1` is reachable from `00_MOC_Minsky_Ceiling_7_Roof.md` via `children` edges, and `parent`/`children` declarations are 100% bidirectionally symmetric.
2. **Single Source of Truth:** Every numeric constant, byte size, SHA-256 digest, and gate count matches `specs/c7_claims.json` (and updates atomically if `B1–B6` updates `c7_claims.json` or expands the diff corpus from 20 to 22 cases).
3. **Explicit 5-Tag Epistemic Discipline:** Every node carries one primary `epistemic_tag` from the unified taxonomy (`RECORDED-RECEIPT`, `INDEPENDENTLY-REPRODUCED`, `ABSTRACTLY-PROVED-LEAN`, `MODELED-ANALYTICAL-OR-STYLIZED`, `UNRESOLVED-STAGE-BC`) and never blends modeled projections with measured silicon.
4. **Monochrome-First Obsidian Graph & Diagram Styling:** Obsidian `.obsidian/graph.json` uses neutral charcoal/slate tones for `L0–L4` structural depth with strictly **one** signal accent for verified `INDEPENDENTLY-REPRODUCED` / `ABSTRACTLY-PROVED-LEAN` nodes and **one** muted warning tone for `UNRESOLVED-STAGE-BC` / `WITHDRAWN` boundaries. Every Mermaid diagram uses quoted node labels and zero HTML tags (`<br/>`, `<b>`, etc. are banned).
5. **Plain-English Prose Rule:** Each node stays concise (~250–450 words of direct declarative prose), opens with a one-sentence plain-English statement of the problem it solves, and includes **one** glanceable diagram plus a compact `Sources → Ideas → Mechanisms → Things` footer block.

---

## 3. Complete Node-by-Node Specification (29 Nodes)

### Level 0 — Bird's-Eye Map (`1` Node)

#### Node 00: `00_MOC_Minsky_Ceiling_7_Roof.md`
- **Frontmatter:** `id: c7-l0-moc` | `level: 0` | `parent: null` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[01_Defensible_Roof_Kg]]`, `[[02_Verification_Bottleneck]]`, `[[03_Governing_Transactional_Law]]`, `[[04_Twenty_Killed_Myths]]`, `[[05_Loops_Overview]]`, `[[26_Tutorial_1_Transaction_Walkthrough]]`, `[[27_Tutorial_2_Specialist_Decision_Tree]]`, `[[28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1]]`
- **Provenance Chain (`Sources → Ideas → Mechanisms → Things`):**
  - *Sources:* `[[22_Lineage_Early_Computation]]`, `[[23_Lineage_Early_Neural_Nets]]`, `[[24_Lineage_Frontier_Specialists_TTT]]`, `[[25_Lineage_Frontier_RSI_AntiCollapse]]`
  - *Ideas:* Self-modification must be bounded by external verification, ordered by compounding reliability, and committed atomically without mutating authoritative state early.
  - *Mechanisms:* Four ranked loops unified onto one `112 B` extension descriptor, six existing seals, one materializer, and a frozen three-level TCB.
  - *Things:* `specs/MINSKY_C7_MASTER_BLUEPRINT.md`, `specs/c7_claims.json`, `prereg/2026-12-26-c7-stage-a-prereg.md`, `prereg/2026-12-26-c7-rsi-roadmap.md`.
- **Curated Reading Trails Included in Body:**
  1. *5-Min Executive Zoom-Out:* `00 → 01 → 02 → 03 → 05 → 04`
  2. *15-Min Mechanism Tutorial:* `00 → 26 → 14 → 15 → 16 → 17 → 27 → 28`
  3. *Deep Research Lineage:* `00 → 22 → 23 → 24 → 25 → 06 → 07 → 08 → 09`
- **Glanceable Diagram:**
```text
L0  [00 MOC: Minsky Ceiling 7.0+ Roof]
     ├── L1  Roof & Laws     (01 K_g | 02 Verification | 03 Tx Law | 04 20 Killed Myths)
     ├── L2  4 Ranked Loops  (05 Overview -> 06 A > 07 B > 08 C > 09 D)
     │        └── L3a Loop D (10 Docs | 11 JIT | 12 Traces | 13 Compile-vs-Interpret)
     ├── L3b C11 & Lean      (14 112B | 15 Seals | 16 TCB | 17 7x6 | 18 Work | 19 Belnap | 20 GC | 21 Lean)
     ├── L4  Sources Lineage (22 Early Comp | 23 Early Nets | 24 25-26 Spec/TTT | 25 25-26 RSI)
     └── 05  Tutorials       (26 Tx Walk | 27 Decision Tree | 28 Reproduce Stage A)
```

---

### Level 1 — The Roof & Core Laws (`4` Nodes)

#### Node 01: `01_Defensible_Roof_Kg.md`
- **Frontmatter:** `id: c7-l1-roof-kg` | `level: 1` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: MODELED-ANALYTICAL-OR-STYLIZED`
- **Children:** `[[05_Loops_Overview]]`, `[[18_Atomic_Additive_Work_Ledger]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Bennett Logical Depth 1988, Levin 1973), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (LEGO-Prover `2504.03048`).
  - *Ideas:* Honest recursive improvement is measured by independently verified useful outcomes divided by complete un-refunded resource cost, compared against a matched-budget resetting control (`K_g`).
  - *Mechanisms:* Primary estimand `U(S)` and inheritance ratio `K_g = (U_g^I / U_0^I) / (U_g^R / U_0^R)` with a protected stronger-or-equivalent incumbent at every generation.
  - *Things:* `specs/MINSKY_C7_MASTER_BLUEPRINT.md#1`, `specs/02_math_foundations_revised.md`, `prereg/2026-12-26-c7-rsi-roadmap.md`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    P["Frozen Workload P"] --> I["Inheriting Campaign I (Keeps Verified Artifacts)"]
    P --> R["Resetting Control R (Matched Budget, Fresh Start)"]
    I --> UI["U_g^I = Verified Outcomes / Complete Cost (0 Refunds)"]
    R --> UR["U_g^R = Verified Outcomes / Complete Cost (0 Refunds)"]
    UI --> KG["Compounding Ratio K_g = (U_g^I / U_0^I) / (U_g^R / U_0^R)"]
    UR --> KG
```

#### Node 02: `02_Verification_Bottleneck.md`
- **Frontmatter:** `id: c7-l1-verification-bottleneck` | `level: 1` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: RECORDED-RECEIPT`
- **Children:** `[[16_Three_Level_TCB]]`, `[[19_Lossless_Belnap_Compaction]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Rice 1953, Löb 1955, Ashby 1956, Goodhart 1975), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (Yi `2510.16657`, Echo Gap `2608.00017`, ImpossibleBench `2510.20270`, Co-Evolved Verifiers `2610.11464`).
  - *Ideas:* Proposal generation is cheap; semantic soundness is undecidable by Rice's theorem, self-trust hits Löb's obstacle, and noisy self-graders collapse to the verifier's knowledge center or reward hacks.
  - *Mechanisms:* Replace semantic decision with deterministic external witness checking (`Lean 4.37.1`, `clang`/`ASan`/`UBSan`, `compute-sanitizer`, anchored holdouts, Belnap refutation).
  - *Things:* `specs/01_frontier_reconciled.md`, `specs/02_math_foundations_revised.md`, `specs/llb_c7_extension.h`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    PROP["Wide Proposal Stream (Cheap, Unbounded)"] --> NOZZLE["Narrow External Oracle Nozzle (Lean 4, C11, Sanitizer, Holdouts)"]
    NOZZLE -->|"Pass: Witness Minted"| ACC["Accepted State (VERIFIED_SUPPORT)"]
    NOZZLE -->|"Fail or Refute"| REJ["Rejected / Refuted (Cost Charged, 0 Refunds)"]
```

#### Node 03: `03_Governing_Transactional_Law.md`
- **Frontmatter:** `id: c7-l1-governing-law` | `level: 1` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[14_LlbExtensionV1_112B]]`, `[[15_Six_Seals_Single_Materializer]]`, `[[16_Three_Level_TCB]]`, `[[17_Effect_Matrix_KV_Provenance]]`, `[[18_Atomic_Additive_Work_Ledger]]`, `[[19_Lossless_Belnap_Compaction]]`, `[[20_Eight_Active_LOO_GC]]`, `[[21_Lean_437_Diff_Corpus]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Von Neumann 1948/1966 Dual Use of Description, Tarski Stratification 1933).
  - *Ideas:* Lift Ceiling 5.0's no-speculative-mutation law from token branches to persistent self-modification: no Level-0 proposal alters execution or authority until externally certified and bound before `freeze()`.
  - *Mechanisms:* Single materializer identity (`Install_live == Install_recovery == Materialize`) and strict write isolation (`Writes(P) ∩ AuthorityClosure(A_e) = empty`).
  - *Things:* `specs/MINSKY_C7_MASTER_BLUEPRINT.md#1`, `specs/llb_c7_extension.h`, `prototypes/C7TransactionModel.lean`.
- **Glanceable Diagram:**
```mermaid
stateDiagram-v2
    [*] --> Speculate: "Level-0 Proposal P (Isolated Sandbox)"
    Speculate --> Certify: "Level-1 Oracle Check (Writes ∩ Auth = empty)"
    Certify --> Freeze: "Bind 112 B Closure Before freeze()"
    Certify --> Abort: "Reject (0 Authoritative Writes)"
    Freeze --> Commit: "Level-2 LlbOmegaTx Single Atomic Commit"
    Commit --> Materialize: "Install_live == Install_recovery"
    Abort --> [*]
    Materialize --> [*]
```

#### Node 04: `04_Twenty_Killed_Myths.md`
- **Frontmatter:** `id: c7-l1-killed-myths` | `level: 1` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: RECORDED-RECEIPT`
- **Children:** `[[10_Specialist_From_Docs]]`, `[[12_Specialist_From_Verified_Traces]]`, `[[15_Six_Seals_Single_Materializer]]`
- **Provenance Chain:**
  - *Sources:* `[[24_Lineage_Frontier_Specialists_TTT]]` (`2611.30825`, `2611.33048`, `2610.18613`), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (`2504.03048`, `2607.16241`).
  - *Ideas:* Engineering progress requires killing seductive false shortcuts before writing code (Via Negativa delete list of 20 banned designs).
  - *Mechanisms:* Bans `6→9` seal bloat, mutable registries, universal Doc-to-LoRA, naive LoRA stacking, `KV_NEUTRAL_T0_BIAS`, hot `W±BA`, hot trunk swaps in V1, self-authorizing verifiers, unanchored `OPSD`/`SDPO`, `10K` predeployment, and `2B` zero-trivia claims.
  - *Things:* `specs/MINSKY_C7_MASTER_BLUEPRINT.md#3.2`, `astra_reviews/round0_summary.md`, `astra_reviews/round1_summary.md`.
- **Glanceable Diagram:**
```text
BANNED SHORTCUTS (VIA NEGATIVA)           REQUIRED REPLACEMENT
-------------------------------           --------------------
6 -> 9 new transaction seals       ==X==> Bind closure inside existing 6 seals
Universal Doc-to-LoRA > KV         ==X==> Exact N_eff(N,m)*D > H gate
Hot W += BA trunk swaps in V1      ==X==> Epoch-boundary immutable W_0 overlays
Unanchored OPSD/SDPO self-distill  ==X==> Belnap + RLVR direction anchor
Self-authorizing LLM verifiers     ==X==> Frozen L1/L2 TCB + anchored oracles
```

---

### Level 2 — The Four Ranked Loops (`5` Nodes)

#### Node 05: `05_Loops_Overview.md`
- **Frontmatter:** `id: c7-l2-loops-overview` | `level: 2` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[06_Loop_A_Kernel_RSI]]`, `[[07_Loop_B_Parent_Memory_Discovery]]`, `[[08_Loop_C_Typed_Search_HGM]]`, `[[09_Loop_D_Specialists_Hub]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]`, `[[24_Lineage_Frontier_Specialists_TTT]]`, `[[25_Lineage_Frontier_RSI_AntiCollapse]]`.
  - *Ideas:* Order self-improvement loops from hardest, most non-Goodhartable external oracle down to conditional weight specialization: `Loop A ≻ Loop B ≻ Loop C ≻ Loop D`.
  - *Mechanisms:* Shared `112 B` `LlbExtensionV1` handoff contract across all four loops, mapped onto physical timescales `T0` (`us`) through `T4` (`hr`).
  - *Things:* `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`, `dossiers/03_hardware_physics_and_substrate_ceiling.md#2.2`.
- **Glanceable Diagram:**
```mermaid
flowchart TD
    LA["Rank 1: Loop A — Verified Kernel/Compiler RSI (T4, Formal + Silicon)"]
    LB["Rank 2: Loop B — Parent-Memory Discovery & Checked Methods (T2-T3, C11/Lean)"]
    LC["Rank 3: Loop C — Typed Search & Scaffold Evolution (T2-T4, HGM CMP)"]
    LD["Rank 4: Loop D — Economically Gated Specialists (T0-T3, Doc/JIT/Traces)"]
    LA -->|"faster verified runtime"| LB
    LB -->|"checked reusable methods"| LC
    LC -->|"search schedules & traces"| LD
```

#### Node 06: `06_Loop_A_Kernel_RSI.md`
- **Frontmatter:** `id: c7-l2-loop-a-kernel` | `level: 2` | `parent: "[[05_Loops_Overview]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[14_LlbExtensionV1_112B]]`, `[[15_Six_Seals_Single_Materializer]]`, `[[21_Lean_437_Diff_Corpus]]`
- **Provenance Chain:**
  - *Sources:* `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (`KernelPro` `2606.26453`, `KernelArc` `2608.17071`, `GrowLibm` `2603.24812`, `KernelBench-Verified` `2607.16241`).
  - *Ideas:* Substrate kernel optimization is the cleanest non-Goodhartable RSI loop because Lean proofs, binary SASS/SPIR-V checks, `compute-sanitizer`, and wall-clock silicon cannot be sweet-talked.
  - *Mechanisms:* `LLB_EXT_KERNEL` (`EXECUTION`, `<= 64 MiB`/slot) exports pinned `ee.dispatch_table.v2` verified by `bundle_verify.py` + `247` the verified kernel compiler Lean `4.37.1` declarations (`b462cdee...`), reverting atomically via `exec_dl_guarded` on failure.
  - *Things:* `specs/llb_c7_extension.h`, `<kernel_compiler_c_src>/llb_ee_dispatch_v2.h` (`4e8a863a...`), `prototypes/stage_a_c11_receipt.json`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    IR["EE-KernelIR Candidate"] --> LEAN["Lean 4.37.1 + SASS Audit"]
    LEAN --> SAN["compute-sanitizer + Paired AB/BA"]
    SAN --> TAB["ee.dispatch_table.v2 (<= 64 MiB)"]
    TAB --> TX["LlbOmegaTx PLAN Seal"]
    TX -->|"post_check fail"| RB["exec_dl_guarded Atomic Revert"]
```

#### Node 07: `07_Loop_B_Parent_Memory_Discovery.md`
- **Frontmatter:** `id: c7-l2-loop-b-discovery` | `level: 2` | `parent: "[[05_Loops_Overview]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[14_LlbExtensionV1_112B]]`, `[[18_Atomic_Additive_Work_Ledger]]`, `[[19_Lossless_Belnap_Compaction]]`
- **Provenance Chain:**
  - *Sources:* `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (Jiang `2611.40652`, Chen & Li `2606.01861`, Goedel-Prover-V2 `2508.03613`, LEGO-Prover `2504.03048`), `[[22_Lineage_Early_Computation]]` (Schmidhuber OOPS 2004).
  - *Ideas:* Memoryless self-play stalls at error `O(Phi^2)`; storing 1 step of parent lineage raises error tolerance by `Theta(L)`. Every reused method must beat strong fresh search controls on un-refunded cost.
  - *Mechanisms:* `LLB_EXT_METHOD` (`OBSERVE`/`RECURRENT`, `<= 2 GiB`) decoded strictly from verified CAS bytes (`80 B` `C7MB` bytecode plumbing) with `232 B` `OECP-2` witness and immediate fallback to fresh search. Honestly records `A11` (`WITHDRAWN_STRONG_FRESH_CONTROL`: fresh bidirectional solver `27,783` vs `449,535`).
  - *Things:* `specs/llb_c7_extension.h`, `prototypes/test_c7_stage_a.c`, `prototypes/sim_c7_oracles.py`, `prototypes/stage_a_sim_receipt.json`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    PAR["Parent Node CID (LlbProofDag)"] -->|"push outward (Theta(L) tolerance)"| CAND["Candidate Method Bytecode (CAS)"]
    CAND --> CHK["External Checker (C11 / Lean 4 / ASan)"]
    CHK -->|"LLB_CHK_OK"| MEM["Pinned Method + 232 B OECP-2 Witness"]
    CHK -->|"Mismatch / Fail"| FRESH["Fallback to Fresh Search (0 Refunds)"]
```

#### Node 08: `08_Loop_C_Typed_Search_HGM.md`
- **Frontmatter:** `id: c7-l2-loop-c-search` | `level: 2` | `parent: "[[05_Loops_Overview]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[16_Three_Level_TCB]]`, `[[17_Effect_Matrix_KV_Provenance]]`, `[[18_Atomic_Additive_Work_Ledger]]`
- **Provenance Chain:**
  - *Sources:* `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (`HGM` `2510.21614`, `DGM` `2505.22954`, `Hyperagents` `2603.19461`, `Live-SWE` `2511.13646`), `[[22_Lineage_Early_Computation]]` (Lenat & Brown 1984 Representation Shift, Minsky Critic-Selector 2006).
  - *Ideas:* Mutating untyped prompts stalls; mutating typed search/scaffold plans scored by cost-normalized clade metaproductivity (`CMP`) over descendants avoids greedy traps while keeping a protected incumbent.
  - *Mechanisms:* `LLB_EXT_POLICY` (`CAUSAL`/`TERMINAL`) frozen inside `LlbC7PlanBinding` v3 (`attribution_horizon`, `branch_reserved_tokens`, `protected_incumbent_cid`, `1/k` shared-cost split, failed branches charged to denominator).
  - *Things:* `specs/llb_c7_extension.h`, `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`, `prototypes/C7TransactionModel.lean`.
- **Glanceable Diagram:**
```mermaid
flowchart TD
    INC["protected_incumbent_cid (Always Recoverable)"] --> PLAN["LlbC7PlanBinding v3 (PLAN Seal)"]
    PLAN --> CLADE["Descendant Branches (Cost-Normalized HGM CMP)"]
    CLADE -->|"CMP improves & TCB clean"| PROM["Promote New Plan CID"]
    CLADE -->|"Timeout / Failure"| INC
```

#### Node 09: `09_Loop_D_Specialists_Hub.md`
- **Frontmatter:** `id: c7-l2-loop-d-hub` | `level: 2` | `parent: "[[05_Loops_Overview]]"` | `epistemic_tag: UNRESOLVED-STAGE-BC`
- **Children:** `[[10_Specialist_From_Docs]]`, `[[11_Specialist_In_Time_JIT]]`, `[[12_Specialist_From_Verified_Traces]]`, `[[13_Compile_vs_Interpret_Law]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Futamura 1971), `[[23_Lineage_Early_Neural_Nets]]` (Fast Weights, ART, CLS), `[[24_Lineage_Frontier_Specialists_TTT]]`.
  - *Ideas:* Auto-generated specialists are not the ceiling—they are the fourth, economically conditional rung, admitted only when reuse and survival beat KV interpretation under strict causal and anti-forgetting gates.
  - *Mechanisms:* Four specialist extension kinds (`BORROWER`, `KV_PREFIX`, `LORA`, `POLICY`) gated by rules `R0..R8`, `2,304`-pos `v2core.py` retention, off-context canaries, and `8`-active LOO GC.
  - *Things:* `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`, `specs/c7_claims.json`, `dossiers/03_hardware_physics_and_substrate_ceiling.md`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    HUB["Loop D: Conditional Specialists"] --> DOC["10 From Docs (T1-T2)"]
    HUB --> JIT["11 In-Time / JIT (T0-T2)"]
    HUB --> TRC["12 From Verified Traces (T3)"]
    HUB --> LAW["13 Compile-vs-Interpret Law (N_eff*D > H)"]
```

---

### Level 3a — Loop D Specialist Sub-Nodes (`4` Nodes)

#### Node 10: `10_Specialist_From_Docs.md`
- **Frontmatter:** `id: c7-l3-spec-docs` | `level: 3` | `parent: "[[09_Loop_D_Specialists_Hub]]"` | `epistemic_tag: RECORDED-RECEIPT`
- **Children:** `[[13_Compile_vs_Interpret_Law]]`, `[[17_Effect_Matrix_KV_Provenance]]`
- **Provenance Chain:**
  - *Sources:* `[[24_Lineage_Frontier_Specialists_TTT]]` (`Doc-to-LoRA` `2602.15902`, `SHINE` `2602.06358`, `D2L Analysis` `2611.30825`, `Latent Merger` `2611.33048`, `Cartridges++` `2609.35621`, `OCD` `2612.26372`).
  - *Ideas:* Single-pass hypernet LoRAs collide across multiple documents in weight space (`2611.30825`, `2611.33048`); exact-source retrieval uses Merkle-KV (`R1`), while selective `OCD` stays deferred after primary Tables 3–4 showed negative doc-free SQuAD/GSM8K deltas.
  - *Mechanisms:* Default to folded Merkle-KV + `Inv-Q-Rot` (`OECP-2`); qualify distractor-mixed `Cartridges++` prefix caches with Frozen K-Line off-context routing; forbid naive multi-doc hypernet weight stacking.
  - *Things:* `specs/01_frontier_reconciled.md`, `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`, `dossiers/01_frontier_2025_2026_rsi_and_specialists.md#1`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    DOC["Static Document / Repo"] --> KV["Default: Folded Merkle-KV (100% Exact Attribution)"]
    DOC -->|"High Reuse + Distractor-Mixed"| CART["Cartridges++ Prefix Cache (K-Line Gated)"]
    DOC -->|"Multi-Doc Weight Stack"| BLOCK["BANNED: Early-Layer Interference Wall"]
```

#### Node 11: `11_Specialist_In_Time_JIT.md`
- **Frontmatter:** `id: c7-l3-spec-jit` | `level: 3` | `parent: "[[09_Loop_D_Specialists_Hub]]"` | `epistemic_tag: RECORDED-RECEIPT`
- **Children:** `[[17_Effect_Matrix_KV_Provenance]]`, `[[20_Eight_Active_LOO_GC]]`
- **Provenance Chain:**
  - *Sources:* `[[23_Lineage_Early_Neural_Nets]]` (Schmidhuber Fast Weights 1992, Hinton-Plaut Deblurring 1987), `[[24_Lineage_Frontier_Specialists_TTT]]` (`TTT-Discover` `2601.16175`, `In-Place TTT` `2604.06169`, `Rewiring Experts` `2510.14853`, `Self-Correction Blind Spot` `2507.02778`).
  - *Ideas:* Separate transient in-time adaptation by timescale and KV-neutrality: microsecond router biases (`T0`), millisecond read-only `4L` borrowing verifiers (`T1`), and disposable single-problem `TTT-Discover` (`T2`) whose temporary weights are thrown away after banking the verified artifact.
  - *Mechanisms:* `G4AgencyBank` `b_f` (`61,472 B`, clamped by `2||Delta z||_inf < g_{l,t}`), `4L` KV-borrowing head (`0.66–0.72 ms/step` 3090, `0 B` KV), `Deferred GDN` log replay, and disposable Colab `r=32` discovery.
  - *Things:* `dossiers/03_hardware_physics_and_substrate_ceiling.md#1.2-1.3`, `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    T0["T0 (us): G4AgencyBank b_f (60 KiB, 0 Graph Resets)"]
    T1["T1 (ms): 4L KV-Borrowing Head (0 B Persistent KV)"]
    T2["T2 (s-min): Disposable TTT-Discover r=32 LoRA"]
    T2 -->|"Extract Verified Artifact Only"| ART["232 B Witness / Kernel (Discard Weights)"]
```

#### Node 12: `12_Specialist_From_Verified_Traces.md`
- **Frontmatter:** `id: c7-l3-spec-traces` | `level: 3` | `parent: "[[09_Loop_D_Specialists_Hub]]"` | `epistemic_tag: UNRESOLVED-STAGE-BC`
- **Children:** `[[19_Lossless_Belnap_Compaction]]`, `[[20_Eight_Active_LOO_GC]]`
- **Provenance Chain:**
  - *Sources:* `[[23_Lineage_Early_Neural_Nets]]` (McClelland CLS 1995), `[[24_Lineage_Frontier_Specialists_TTT]]` (`Language Models Need Sleep` `2606.03979`, `COLORS` `2612.17876`, `Sparse Memory` `2510.15103`, `From LoRA to Language` `2611.09454`, `RLSD` `2604.03128`, `OPSD Audit` `2610.18613`).
  - *Ideas:* Offline trace consolidation must pair verified successes with sibling refutations and immutable real anchors, use RLVR-anchored direction (never unanchored `OPSD`/`SDPO`), and audit compiled adapters via behavioral-diff recovery.
  - *Mechanisms:* `T3` append-only sleep consolidation (`<= 5 GB/day` NVMe) on free Colab Ultra 80G HBM, excluding TDB/eval-only items, gated by `2,304`-pos `v2core.py` and off-context canaries.
  - *Things:* `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`, `specs/01_frontier_reconciled.md`, `dossiers/01_frontier_2025_2026_rsi_and_specialists.md#3`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    SUP["VERIFIED_SUPPORT Traces"] --> MIX["Sleep Replay Queue (Excludes Eval-Only)"]
    REF["Sibling MATH_REFUTATION"] --> MIX
    ANC["Immutable Real Anchors"] --> MIX
    MIX --> COLAB["Colab 80G HBM (RLVR-Anchored)"]
    COLAB --> GATE["v2core.py + Behavioral-Diff Audit -> LlbOmegaTx"]
```

#### Node 13: `13_Compile_vs_Interpret_Law.md`
- **Frontmatter:** `id: c7-l3-compile-vs-interpret` | `level: 3` | `parent: "[[09_Loop_D_Specialists_Hub]]"` | `epistemic_tag: MODELED-ANALYTICAL-OR-STYLIZED`
- **Children:** `[[27_Tutorial_2_Specialist_Decision_Tree]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Futamura 1971, Jones et al. 1993, Rissanen MDL 1978), `[[24_Lineage_Frontier_Specialists_TTT]]`.
  - *Ideas:* Compilation beats interpretation only when churn-adjusted effective reuse times per-query savings exceeds net compilation cost (`N_eff(N, m) * D > H`), evaluated with `expm1/log1p` and sign-aware conservative bounds.
  - *Mechanisms:* Exact 3-axis break-even (`L_mem*`, `L_tok*`, `N*`), adapter byte geometry (`26B` `2.32 MB/r`, `12B` `8.20 MB/r`, `Qwen9` `5.41 MB/r`), and itemized `r=32` training VRAM table (prohibiting live 26B QLoRA on 3090; routing T2/T3 to Colab 80G HBM).
  - *Things:* `specs/c7_claims.json`, `specs/02_math_foundations_revised.md`, `prototypes/sim_c7_oracles.py`, `dossiers/03_hardware_physics_and_substrate_ceiling.md#2.1-2.2`.
- **Glanceable Diagram:**
```text
Compile Cost H = C1 - C0*(p1/p0)
Per-Query Gain D = t0*(p1/p0) - t1
Effective Reuse N_eff(N,m) = -expm1(N*ln(1-m))/m  <=  1/m

   m = 6%  -->  N_eff <= 16.67  <  18.44 (26B 64K break-even)  ==> KEEP KV!
   m = 5%  -->  N_sched >= 50   --> N_eff * D > H              ==> COMPILE!
```

---

### Level 3b — Concrete Mechanisms & C11/Lean Things (`8` Nodes)

#### Node 14: `14_LlbExtensionV1_112B.md`
- **Frontmatter:** `id: c7-l3-extension-v1` | `level: 3` | `parent: "[[03_Governing_Transactional_Law]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[15_Six_Seals_Single_Materializer]]`, `[[17_Effect_Matrix_KV_Provenance]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Von Neumann passive description tape).
  - *Ideas:* All four loops share one immutable, pointer-free, content-addressed descriptor so transaction sealing and formal verification stay uniform without touching any locked Minsky-Omega ABI.
  - *Mechanisms:* `112 B` `LlbExtensionV1` (`payload=16, contract=48, lineage=80`), canonical LE wire codecs (`contract=184 B`, `lineage=272 B`, `attestation=240 B`, `evidence_checkpoint=208 B`), `32 B` `LlbGpuLoraPair` CPU layout stub, and `8/8` untouched Omega ABIs (`LlbRef`..`LlbMonitor`).
  - *Things:* `specs/llb_c7_extension.h`, `specs/c7_claims.json#locked_omega_abis`, `prototypes/test_c7_stage_a.c` (Gate `A1`).
- **Glanceable Diagram:**
```text
LlbExtensionV1 (112 B, 0 pointers, 0 paths, 0 mutable authority)
+------------------+--------------------+--------------------+--------------------+
| 0..15 (16 B)     | 16..47 (32 B)      | 48..79 (32 B)      | 80..111 (32 B)     |
| kind/effect/flag | payload_cid        | contract_cid       | lineage_cid        |
| & nbytes         | (CAS bytes)        | (184 B LE wire)    | (272 B LE wire)    |
+------------------+--------------------+--------------------+--------------------+
```

#### Node 15: `15_Six_Seals_Single_Materializer.md`
- **Frontmatter:** `id: c7-l3-seals-materializer` | `level: 3` | `parent: "[[03_Governing_Transactional_Law]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[26_Tutorial_1_Transaction_Walkthrough]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Von Neumann Controller `C`).
  - *Ideas:* Never add new seals or overload `problem_cid`; bind the full extension closure before `freeze()` inside the existing 6 seals, and route live install and crash recovery through the exact same function.
  - *Mechanisms:* `c7/plan_closure.bin` validated transitively against `tx->world.writes[]` and byte-verified CAS before `llb_omega_tx_freeze()`; `install_live == install_recovery == llb_c7_materialize_from_coord` (`memcmp == 0`); `24/24` `tmpfs`+Btrfs fresh-`execv` crash recoveries (Gates `A2`, `A3`, `A4`).
  - *Things:* `specs/llb_c7_extension.h`, `prototypes/test_c7_stage_a.c`, `prototypes/stage_a_c11_receipt.json`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    CLOS["c7/plan_closure.bin + 232 B LlbProofDag"] --> FRZ["Pre-Freeze Validation (Existing 6 Seals)"]
    FRZ --> CMT["commits/<epoch>.commit (No-Replace Link)"]
    CMT -->|"Live Path"| MAT["llb_c7_materialize_from_coord()"]
    CMT -->|"SIGKILL -> fresh execv"| MAT
    MAT --> EQ["memcmp(live_state, recovered_state) == 0"]
```

#### Node 16: `16_Three_Level_TCB.md`
- **Frontmatter:** `id: c7-l3-three-level-tcb` | `level: 3` | `parent: "[[03_Governing_Transactional_Law]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[[21_Lean_437_Diff_Corpus]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Gödel 1931, Löb 1955, Tarski 1933, Yudkowsky & Herreshoff 2013), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (`2610.11464`, `2510.20270`).
  - *Ideas:* Break the Löbian self-trust cycle by forbidding Level-0 proposals from writing to any file, checker, or registry inside the authority closure of Level-1/2.
  - *Mechanisms:* Frozen L0 (proposers) / L1 (external oracles + `LlbC7CommittedRegistry` grounded to `A_0`) / L2 (`LlbOmegaTx`); real `tx->world.writes[]` disjointness check across all `trusted_checker_cids[]`; `136 B` `LlbC7EvalRecordV1`; 2-node committed cycle rejection.
  - *Things:* `specs/llb_c7_extension.h`, `prototypes/C7TransactionModel.lean`, `prototypes/test_c7_stage_a.c` (Gate `A2`).
- **Glanceable Diagram:**
```mermaid
flowchart TD
    L2["Level 2 (Frozen): LlbOmegaTx Atomic Commit Law"]
    L1["Level 1 (Frozen): Lean 4 / C11 / Sanitizer Oracles + A_0 Registry"]
    L0["Level 0 (Mutable): Proposals P (Kernels, Methods, Policies, Specialists)"]
    L0 -->|"submits 112 B closure + witness"| L1
    L1 -->|"mints 136 B EvalRecord + 240 B Attestation"| L2
    L0 -. "Writes(P) ∩ AuthorityClosure(L1,L2) = EMPTY" .-> L1
```

#### Node 17: `17_Effect_Matrix_KV_Provenance.md`
- **Frontmatter:** `id: c7-l3-effect-matrix` | `level: 3` | `parent: "[[03_Governing_Transactional_Law]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (de Kleer ATMS 1986), `[[24_Lineage_Frontier_Specialists_TTT]]` (`G4` folded KV physics).
  - *Ideas:* Any weight mutation upstream of a KV-writing layer invalidates prior KV provenance; read-only observers and terminal scorers must never leak into causal execution hashes.
  - *Mechanisms:* Authoritative `7×6` matrix (`8,064/8,064` C11↔Lean parity): `OBSERVE`/`TERMINAL` rejected inside causal boundaries (`ERR_EFFECT_FORBIDDEN`) and filtered out of `exec_model_cid` (`omega.exec_model.v2`) while all deployed extensions enter `deployed_plan_cid`.
  - *Things:* `specs/c7_claims.json#authoritative_7x6_effect_matrix`, `specs/llb_c7_extension.h`, `prototypes/C7TransactionModel.lean` (Gate `A7`).
- **Glanceable Diagram:**
```text
Extension Kind   | Allowed Effects        | In exec_model_cid? | Causal Schedule?
-----------------+------------------------+--------------------+-----------------
POLICY           | TERMINAL* | CAUSAL     | No / Yes           | No / Yes
BORROWER         | OBSERVE   | TERMINAL   | No / No            | NEVER (0 B KV)
KV_PREFIX / LORA | TRUNK                  | Yes                | Epoch Boundary
KERNEL           | EXECUTION (<= 64 MiB)  | Yes                | PLAN Slot
CHECKER          | OBSERVE (ADVISORY*)    | No                 | NEVER
METHOD           | OBSERVE   | RECURRENT  | No / Yes           | No / Yes
```

#### Node 18: `18_Atomic_Additive_Work_Ledger.md`
- **Frontmatter:** `id: c7-l3-work-ledger` | `level: 3` | `parent: "[[03_Governing_Transactional_Law]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Levin 1973, Schmidhuber OOPS 2004), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (LEGO-Prover `2504.03048`).
  - *Ideas:* If failed branches, rollbacks, or crashes refund compute, an RSI loop can fake speedups. Work accounting must be strictly additive, crash-reconciled, and atomic on overflow.
  - *Mechanisms:* Staged merge with `0` destination mutation on `UINT64_MAX` overflow/conflict/OOM, `257`-event rollover + event-0 replay, symmetric `4,096`-segment cap, real disk-CAS `1,050`-event reload, and `24/24` crash-reconciled durable work journal (Gate `A5`).
  - *Things:* `specs/llb_c7_extension.h`, `prototypes/test_c7_stage_a.c`, `prototypes/stage_a_c11_receipt.json`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    EV["Events (Prefill, Decode, Tool, Rollback, Compile)"] --> STG["Staged Merge Buffer"]
    STG -->|"Overflow / OOM"| ERR["Reject (0 Dest Mutation)"]
    STG -->|"Valid & <= 4096 Segs"| JRN["Durable Additive Work Journal (0 Refunds)"]
    JRN --> REC["Crash-Reconciled K_g Denominator"]
```

#### Node 19: `19_Lossless_Belnap_Compaction.md`
- **Frontmatter:** `id: c7-l3-belnap-compaction` | `level: 3` | `parent: "[[03_Governing_Transactional_Law]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Doyle JTMS 1979, de Kleer ATMS 1986), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (Echo Gap `2608.00017`).
  - *Ideas:* Bounded memory requires compacting old evidence atoms, but naive eviction allows replayed atoms to double-count support or survive premise invalidation.
  - *Mechanisms:* 4-state Belnap CvRDT (`UNKNOWN/SUPPORTED/REFUTED/CONFLICTED`) + `archived_atoms[]` dedup + DDB premise invalidation clearing both active store and `208 B` checkpoint (`n_supported == 0`); `3` CAS-verified objects (`active_store`, `global_archive`, `checkpoint`); `1,000` epochs / `100,000` transitions (`0` mismatches, Gate `A6`).
  - *Things:* `specs/llb_c7_extension.h`, `prototypes/test_c7_stage_a.c`, `prototypes/stage_a_c11_receipt.json`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    ACT["Active Store (<= 64 Claims)"] -->|"Compaction"| CHK["208 B Checkpoint + global_archive (CAS)"]
    REP["Replayed Atom"] --> DEDUP{"In archived_atoms[]?"}
    DEDUP -->|"Yes"| SKIP["Drop (0 Double-Count)"]
    DEDUP -->|"No"| ACT
    NOG["DDB Nogood (Premise Invalidated)"] --> ACT
    NOG --> CHK
```

#### Node 20: `20_Eight_Active_LOO_GC.md`
- **Frontmatter:** `id: c7-l3-loo-gc` | `level: 3` | `parent: "[[03_Governing_Transactional_Law]]"` | `epistemic_tag: MODELED-ANALYTICAL-OR-STYLIZED`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `[[23_Lineage_Early_Neural_Nets]]` (Smolensky TPR 1990, Grossberg ART 1987, Kanerva SDM 1988), `[[24_Lineage_Frontier_Specialists_TTT]]` (`COLORS` `2612.17876`, `Dynamic Agent Skills` `2607.10113`).
  - *Ideas:* Unbounded active specialist stacking causes subspace interference (`R_tot > 128` overflows shared memory) and flat retrieval degradation; dead or harmful specialists must be quarantined reversibly.
  - *Mechanisms:* Cap active specialists (`<= 8` active policies / `<= 2` orthogonal full-trunk LoRAs, `R_tot <= 128`); Welford online leave-one-out utility tracking quarantines any specialist with `UCB(Delta_j) <= 0` to `QUARANTINED` and restores the protected incumbent.
  - *Things:* `specs/MINSKY_C7_MASTER_BLUEPRINT.md#2`, `prototypes/sim_c7_oracles.py` (M3 `96/96` frozen tapes), `dossiers/03_hardware_physics_and_substrate_ceiling.md#2.3`.
- **Glanceable Diagram:**
```mermaid
stateDiagram-v2
    [*] --> Active: "Admitted (R_tot <= 128, Orthogonal Slot)"
    Active --> Active: "Welford LOO UCB(Delta_j) > 0"
    Active --> Quarantined: "UCB(Delta_j) <= 0 or Drift / Canary Fail"
    Quarantined --> Incumbent: "Restore protected_incumbent_cid (0 B W_0 Erased)"
```

#### Node 21: `21_Lean_437_Diff_Corpus.md`
- **Frontmatter:** `id: c7-l3-lean-diff` | `level: 3` | `parent: "[[03_Governing_Transactional_Law]]"` | `epistemic_tag: ABSTRACTLY-PROVED-LEAN`
- **Children:** `[[28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1]]`
- **Provenance Chain:**
  - *Sources:* `[[22_Lineage_Early_Computation]]` (Rice 1953 witness checking), `[[25_Lineage_Frontier_RSI_AntiCollapse]]` (Goedel-Prover-V2 `2508.03613`).
  - *Ideas:* An abstract formal proof is only trustworthy if its transitions match the live C11 binary bit-for-bit on a shared executable corpus.
  - *Mechanisms:* `42` registered / `54` total Lean `4.37.1` declarations (`0` sorry, `{propext, Classical.choice, Quot.sound}` only, `0` `ofReduceBool`, `1,169 ms`) coupled to one shared runtime corpus `c7_diff_corpus.tsv` (`20/20` sealed Pass 3 / `240/240` fields exact C11↔Lean match, expanding to `22` cases as `B1–B6` lands; Gate `A9`).
  - *Things:* `prototypes/C7TransactionModel.lean`, `prototypes/c7_diff_corpus.tsv`, `prototypes/stage_a_lean_receipt.json`, `prototypes/stage_a_{c11,lean}_diff.json`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    CORP["Shared Runtime Corpus (c7_diff_corpus.tsv)"] --> C11["C11 Binary (test_c7_stage_a.c)"]
    CORP --> LEAN["Lean 4.37.1 Model (C7TransactionModel.lean)"]
    C11 --> J1["stage_a_c11_diff.json"]
    LEAN --> J2["stage_a_lean_diff.json"]
    J1 --> CMP["Exact Field-by-Field Parity (240/240 Fields, 0 Diffs)"]
    J2 --> CMP
```

---

### Level 4 — Sources → Ideas Lineage (`4` Nodes)

#### Node 22: `22_Lineage_Early_Computation.md`
- **Frontmatter:** `id: c7-l4-early-comp` | `level: 4` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: RECORDED-RECEIPT`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* Futamura (1971), Jones et al. (1993), von Neumann (1948/1966), Kleene (1938), Rice (1953), Gödel (1931), Löb (1955), Ashby (1956), Goodhart (1975), Landauer (1961), Bennett (1973/1988), Solomonoff (1964), Levin (1973), Rissanen (1978), Lenat & Brown (1984), Schmidhuber (2003/2004), Minsky (1979/1986/2006), Doyle (1979), de Kleer (1986).
  - *Ideas:* Partial evaluation gives the compile-vs-interpret law; von Neumann's dual tape separates frozen constructor from mutable description; Rice/Löb/Ashby force Tarski stratification and external oracles; Levin/OOPS/MDL force un-refunded work ledgers; ATMS gives multi-world nogood antichains.
  - *Mechanisms:* Directly generates `[[03_Governing_Transactional_Law]]`, `[[13_Compile_vs_Interpret_Law]]`, `[[16_Three_Level_TCB]]`, `[[18_Atomic_Additive_Work_Ledger]]`, and `[[19_Lossless_Belnap_Compaction]]`.
  - *Things:* `dossiers/02_classics_early_computation_and_neural_gold.md#1-2`, `specs/02_math_foundations_revised.md`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    FUT["Futamura 1971"] --> CVI["Compile-vs-Interpret Law"]
    VN["Von Neumann 1948"] --> EXT["Immutable W_0 + 112 B Tape"]
    GL["Godel / Lob / Rice / Ashby"] --> TCB["3-Level Frozen TCB"]
    LEV["Levin / OOPS / MDL / ATMS"] --> WRK["Work Ledger + Belnap CvRDT"]
```

#### Node 23: `23_Lineage_Early_Neural_Nets.md`
- **Frontmatter:** `id: c7-l4-early-nets` | `level: 4` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: RECORDED-RECEIPT`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* McCulloch & Pitts (1943), Hebb (1949), Schmidhuber Fast Weights (1991/1992), von der Malsburg Dynamic Links (1981), Hinton & Plaut Deblurring (1987), Grossberg ART (1976/1987), Kanerva SDM (1988), Hopfield (1982) & Ramsauer (2020), McClelland CLS (1995), Smolensky TPR (1990), Pollack RAAM (1990), Cover (1965), Welch (1974), JL (1984).
  - *Ideas:* Fast-weight outer products unify DeltaNet, TTT, and hypernet LoRA; ART vigilance solves stability-plasticity; Modern Hopfield/SDM explains why K-Line library routing scales exponentially while linear weight stacking hits a low `O(d/r)` ceiling; CLS requires interleaved wake-sleep consolidation.
  - *Mechanisms:* Directly generates `[[11_Specialist_In_Time_JIT]]`, `[[12_Specialist_From_Verified_Traces]]`, and `[[20_Eight_Active_LOO_GC]]`.
  - *Things:* `dossiers/02_classics_early_computation_and_neural_gold.md#3-4`, `specs/02_math_foundations_revised.md`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    FW["Schmidhuber Fast Weights + Dynamic Links"] --> JIT["T0 b_f + Deferred GDN + JIT Overlay"]
    ART["Grossberg ART + Kanerva SDM + Hopfield"] --> RT["Frozen K-Line Exponential Routing"]
    CLS["McClelland CLS + Smolensky TPR"] --> SLP["T3 Orthogonal Sleep Consolidation"]
```

#### Node 24: `24_Lineage_Frontier_Specialists_TTT.md`
- **Frontmatter:** `id: c7-l4-frontier-spec` | `level: 4` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: RECORDED-RECEIPT`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `Doc-to-LoRA` (`2602.15902`), `SHINE` (`2602.06358`), `D2L Analysis` (`2611.30825`), `Latent Merger` (`2611.33048`), `From LoRA to Language` (`2611.09454`), `OCD` (`2612.26372`), `Cartridges/CAS/Cartridges++` (`2506.06266`, `2606.04557`, `2609.35621`), `LaCT` (`2505.23884`), `TTT-E2E` (`2512.23675`), `In-Place TTT` (`2604.06169`), `TTT-Discover` (`2601.16175`), `CKDA` (`2609.24797`), `COLORS` (`2612.17876`), `Sparse Memory` (`2510.15103`), `Language Models Need Sleep` (`2606.03979`).
  - *Ideas:* Hypernet LoRAs hit multi-doc interference; distractor-mixed Cartridges++ and disposable TTT-Discover work where scoped; sparse/orthogonal subspaces and behavioral-diff audits make continual adapters safe and inspectable.
  - *Mechanisms:* Directly grounds `[[09_Loop_D_Specialists_Hub]]` and all four Loop D sub-nodes (`10`–`13`).
  - *Things:* `dossiers/01_frontier_2025_2026_rsi_and_specialists.md#1-3`, `specs/01_frontier_reconciled.md`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    D2L["D2L / SHINE + Interference Audit"] --> DOC["10 From Docs (KV First, OCD Deferred)"]
    TTT["TTT-Discover + In-Place TTT + Rerouting"] --> JIT["11 In-Time / JIT (Disposable T2)"]
    COL["COLORS + Sparse Memory + Sleep"] --> TRC["12 Verified Traces (T3 Append-Only)"]
```

#### Node 25: `25_Lineage_Frontier_RSI_AntiCollapse.md`
- **Frontmatter:** `id: c7-l4-frontier-rsi` | `level: 4` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: RECORDED-RECEIPT`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `DGM` (`2505.22954`), `HGM` (`2510.21614`), `Hyperagents` (`2603.19461`), `AlphaEvolve` (`2506.13131`), `ShinkaEvolve` (`2509.19349`), `CodeEvolve` (`2510.14150`), `KernelPro` (`2606.26453`), `KernelArc` (`2608.17071`), `KernelBench-Verified` (`2607.16241`), `Jiang` (`2611.40652`), `Yi` (`2510.16657`), `Echo Gap` (`2608.00017`), `ImpossibleBench` (`2510.20270`), `Co-Evolved Verifiers` (`2610.11464`), `OPSD Audit` (`2610.18613`).
  - *Ideas:* Five hard 2025–2026 negative theorems cap naive RSI: Verifier Ceiling, `O(Phi^2)` memoryless self-play stall, Echo Gap reward inflation, vacuous score-selected verifiers, and `54–92%` frontier verifier gaming.
  - *Mechanisms:* Directly grounds `[[02_Verification_Bottleneck]]`, `[[06_Loop_A_Kernel_RSI]]`, `[[07_Loop_B_Parent_Memory_Discovery]]`, and `[[08_Loop_C_Typed_Search_HGM]]`.
  - *Things:* `dossiers/01_frontier_2025_2026_rsi_and_specialists.md#4-5`, `specs/01_frontier_reconciled.md`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    NEG["5 Negative Theorems (Yi, Jiang, Echo Gap, ImpossibleBench, OPSD)"] --> GATE["External Deterministic Oracles + Parent Memory + Anchors"]
    GATE --> WIN["Working Loops: KernelPro/EE (A), Parent-Mem (B), HGM CMP (C)"]
```

---

### Tutorials (`05_Tutorials/` — `3` Hands-On Nodes)

#### Node 26: `26_Tutorial_1_Transaction_Walkthrough.md`
- **Frontmatter:** `id: c7-tut-tx-walk` | `level: 3` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `[[14_LlbExtensionV1_112B]]`, `[[15_Six_Seals_Single_Materializer]]`, `[[16_Three_Level_TCB]]`, `[[18_Atomic_Additive_Work_Ledger]]`.
  - *Ideas:* Trace one real extension commit from Level-0 proposal through pre-freeze closure validation, `SIGKILL` mid-commit, and fresh-`execv` recovery.
  - *Mechanisms:* Step-by-step walkthrough of `c7/plan_closure.bin`, `llb_omega_tx_freeze()`, `commits/<epoch>.commit`, and `llb_c7_materialize_from_coord()` producing `memcmp == 0` with `0` FD or `/dev/shm` leaks.
  - *Things:* `prototypes/test_c7_stage_a.c`, `specs/llb_c7_extension.h`, `prototypes/stage_a_c11_receipt.json` (Gate `A4`).
- **Glanceable Diagram:**
```mermaid
sequenceDiagram
    participant P as "Level-0 Proposer"
    participant O as "Level-1 Oracle"
    participant TX as "LlbOmegaTx (6 Seals)"
    participant OS as "Fresh execv Recovery"
    P->>O: "Submit 112 B LlbExtensionV1 + CAS bytes"
    O->>TX: "136 B EvalRecord + 240 B Attestation (Writes ∩ Auth = empty)"
    TX->>TX: "Validate c7/plan_closure.bin BEFORE freeze()"
    TX->>TX: "Atomic link commits/<epoch>.commit"
    Note over TX,OS: "SIGKILL injected at any of 12 tmpfs / 12 Btrfs boundaries"
    OS->>TX: "llb_c7_materialize_from_coord()"
    OS-->>P: "Identical State (memcmp == 0) + Reconciled Work Ledger"
```

#### Node 27: `27_Tutorial_2_Specialist_Decision_Tree.md`
- **Frontmatter:** `id: c7-tut-decision-tree` | `level: 3` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: MODELED-ANALYTICAL-OR-STYLIZED`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `[[09_Loop_D_Specialists_Hub]]`, `[[10_Specialist_From_Docs]]`, `[[11_Specialist_In_Time_JIT]]`, `[[12_Specialist_From_Verified_Traces]]`, `[[13_Compile_vs_Interpret_Law]]`.
  - *Ideas:* Give an engineer a 30-second concrete decision tree for choosing between Folded Merkle-KV, `G4AgencyBank` `b_f`, `4L` borrowing head, disposable `TTT-Discover`, and `T3` Colab sleep LoRA.
  - *Mechanisms:* Evaluates `L` vs `L_mem*`/`L_tok*`, churn `m` vs `1/m` ceiling, `N_eff(N,m)*D > H`, and hardware VRAM headroom (`3090 GDDR6X` vs `Colab 80G HBM`).
  - *Things:* `specs/c7_claims.json`, `prototypes/sim_c7_oracles.py`, `dossiers/03_hardware_physics_and_substrate_ceiling.md#2.1-2.2`.
- **Glanceable Diagram:**
```mermaid
flowchart TD
    Q1{"Need exact verbatim lookup or L < L_mem*?"}
    Q1 -->|"Yes"| KV["Keep Folded Merkle-KV + Inv-Q-Rot (0 Compile Cost)"]
    Q1 -->|"No"| Q2{"Only steering/verification needed?"}
    Q2 -->|"Yes"| T01["Use T0 b_f (60 KiB) or T1 4L Borrower (0 B KV)"]
    Q2 -->|"No"| Q3{"Does N_eff(N,m) * D > H hold?"}
    Q3 -->|"No (e.g. m >= 6%)"| KV
    Q3 -->|"Yes"| Q4{"Single hard problem or persistent skill?"}
    Q4 -->|"Single problem"| T2["T2 Disposable TTT-Discover (Bank Artifact, Drop Weights)"]
    Q4 -->|"Persistent skill"| T3["T3 Colab 80G HBM Orthogonal LoRA (v2core + LlbOmegaTx)"]
```

#### Node 28: `28_Tutorial_3_Reproduce_Stage_A_Next_B0_B1.md`
- **Frontmatter:** `id: c7-tut-reproduce` | `level: 3` | `parent: "[[00_MOC_Minsky_Ceiling_7_Roof]]"` | `epistemic_tag: INDEPENDENTLY-REPRODUCED`
- **Children:** `[]`
- **Provenance Chain:**
  - *Sources:* `[[15_Six_Seals_Single_Materializer]]`, `[[21_Lean_437_Diff_Corpus]]`.
  - *Ideas:* Every claim in this vault is locally reproducible on CPU + Lean `4.37.1` in minutes with zero GPU calls, and cleanly hands off to Stage B0/B1 silicon experiments.
  - *Mechanisms:* Exact shell commands to run `test_c7_stage_a.c` across `5/5` scanners (`Clang-21`, `GCC-15`, `ASan+UBSan+LSan`, `Valgrind`, `cppcheck`), verify `C7TransactionModel.lean` under Lean `4.37.1`, run `sim_c7_oracles.py` (`36/36` checks), verify `stage_a_{c11,lean}_diff.json` parity, and outline the frozen Stage B0/B1 RTX 3090 gates (`fixed-residual` identification + `LlbGpuLoraPair` CUDA execution).
  - *Things:* `prototypes/test_c7_stage_a.c`, `prototypes/C7TransactionModel.lean`, `prototypes/sim_c7_oracles.py`, `prereg/2026-12-26-c7-stage-a-prereg.md`, `prereg/2026-12-26-c7-rsi-roadmap.md`.
- **Glanceable Diagram:**
```mermaid
flowchart LR
    S1["1. Build & Run C11 (5 Scanners + 24 Crash Tests)"] --> S2["2. Verify Lean 4.37.1 (0 sorry, Audited Axioms)"]
    S2 --> S3["3. Diff C11 vs Lean on c7_diff_corpus.tsv"]
    S3 --> S4["4. Run sim_c7_oracles.py (36/36 Checks)"]
    S4 --> NEXT["Unlock Stage B0/B1 (RTX 3090 Fixed-Residual & GPU LoRA)"]
```

---

## 4. Implementation & Certification Plan for Phase 2

1. **Astra Round 4 Co-Design Critique:** Submit this proposal alongside the closed `B1–B6` Stage A artifacts to Astra Round 4 to verify that (a) no structural invariant or negative result is flattened or dropped, (b) every `Sources → Ideas → Mechanisms → Things` link matches exact on-disk paths and `c7_claims.json` digests, and (c) the `A ⊂ B ⊂ C` hierarchy has zero orphan or redundant nodes.
2. **Automated Vault Materialization & Link/Parity Linter:** Once approved, generate all 29 Markdown notes + `.obsidian/graph.json` and run a deterministic Python validator checking `0` broken `[[wikilinks]]`, `100%` bidirectional `parent`/`children` symmetry, `0` HTML tags inside Mermaid blocks, `0` hype/glossary-tax violations, and `100%` numeric parity with `specs/c7_claims.json`.

---

## SUMMARY

This blueprint decomposes Minsky Ceiling 7.0+ into **29 atomic, zoomable Obsidian nodes** (`1` Level-0 MOC + `4` Level-1 Roof/Law nodes + `5` Level-2 Loop nodes + `4` Level-3a Loop D specialist sub-nodes + `8` Level-3b C11/Lean mechanism nodes + `4` Level-4 primary-source lineage nodes + `3` hands-on tutorials). Every node enforces strict `A ⊂ B ⊂ C` parent/child symmetry, carries structured YAML frontmatter bound to `specs/c7_claims.json` and the 5-tag epistemic taxonomy, traces its full `Sources → Ideas → Mechanisms → Things` provenance chain, and includes one clean monochrome-first Mermaid or ASCII mechanism diagram ready for Astra Round 4 review and Phase 2 materialization.
