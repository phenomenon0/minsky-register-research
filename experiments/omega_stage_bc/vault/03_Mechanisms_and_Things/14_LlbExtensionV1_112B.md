---
id: c7-l3-extension-v1
title: "112 B LlbExtensionV1 Universal Descriptor"
level: 3
parent: "[[03_Governing_Transactional_Law]]"
children: []
related:
  - "[[15_Six_Seals_Single_Materializer]]"
  - "[[17_Effect_Matrix_KV_Provenance]]"
  - "[[06_Loop_A_Kernel_RSI]]"
  - "[[07_Loop_B_Parent_Memory_Discovery]]"
sources:
  - "[[22_Lineage_Early_Computation]]"
things:
  - "specs/llb_c7_extension.h"
  - "specs/c7_claims.json"
  - "prototypes/test_c7_stage_a.c"
  - "prototypes/stage_a_c11_receipt.json"
epistemic_tag: INDEPENDENTLY-REPRODUCED
tags:
  - c7/level-3
  - c7/mechanism
  - c7/abi
---

# 112 B `LlbExtensionV1` Universal Descriptor

Every self-modification loop—compiled kernels, reusable methods, search policies, and specialist adapters—must commit through one uniform, pointer-free object without altering a single byte of the locked Minsky-Omega v1.1 runtime ABI.

> **Zoom Out:** [[03_Governing_Transactional_Law]] · **Related:** [[15_Six_Seals_Single_Materializer]] · [[17_Effect_Matrix_KV_Provenance]] · [[06_Loop_A_Kernel_RSI]] · [[07_Loop_B_Parent_Memory_Discovery]]

## Physical Wire Layout

```text
LlbExtensionV1 (112 B exact, 0 pointers, 0 file paths, 0 mutable authority)
+--------------------+--------------------+--------------------+--------------------+
| 0..15  (16 B)      | 16..47  (32 B)     | 48..79  (32 B)     | 80..111 (32 B)     |
| abi(2) kind(1)     | payload            | contract           | lineage            |
| effect(1) flags(4) | SHA-256 CAS CID    | 184 B LE wire CID  | 272 B LE wire CID  |
| nbytes(8)          | (<= 2 GiB / 64MiB) | (base/tok/num/dom) | (<= 4 parents)     |
+--------------------+--------------------+--------------------+--------------------+
```

## Why This Exists

If each improvement loop invented its own mutable struct with raw pointers or filesystem paths, crash recovery could not reconstruct the exact active system from content-addressed storage, and any ABI drift would invalidate the pinned C6 transactional engine (`829267eb`). Separating the passive description tape from the active constructor—von Neumann's dual-use principle—solves both problems at once.

`LlbExtensionV1` fixes a 112-byte C11 layout enforced by compile-time `_Static_assert` checks (`payload` at offset 16, `contract` at offset 48, `lineage` at offset 80). It forbids reserved flag bits (`bits 5..31`), zero CIDs, and zero-byte payloads on both encode and decode. Every referenced object lives in immutable CAS with a canonical little-endian wire codec:

| Wire Object | Exact Size | Domain Tag | Role |
|---|---:|---|---|
| `LlbExtensionV1` | 112 B | `omega.extension.v1` | Universal extension descriptor |
| `LlbExtensionContractV1` | 184 B | `omega.contract.v1` | Base model, tokenizer, numeric & layout binding |
| `LlbExtensionLineageV1` | 272 B | `omega.lineage.v1` | Up to 4 committed parent CIDs + work receipt |
| `LlbExtensionAttestationV1` | 240 B | `omega.attest.v2` | 7 CIDs + epoch + verdict + flags (all 9 fields sensitive) |
| `LlbC7EvalRecordV1` | 136 B | `omega.eval_record.v1` | Independent checker evaluation correspondence |
| `LlbC7EvidenceCheckpoint` | 208 B | `omega.ev_checkpoint.v2` | Compacted evidence + archive checkpoint |
| `LlbGpuLoraPair` | 32 B | CPU layout stub only | Stage B GPU LoRA indirection pair ABI |

All eight locked Minsky-Omega v1.1 ABIs remain untouched (`LlbRef` 8 B, `LlbContinuation` 128 B, `Oecp2Header` 32 B, `LlbKvSeg` 16 B, `LlbKvView` 320 B, `LlbFrontier` 88 B, `LlbExecPlan` 408 B, `LlbMonitor` 72 B). Pass 4 verifies Gate A1 across all five pinned C11 scanners (`1,438/1,438` checks PASS). `LlbGpuLoraPair` remains explicitly a CPU layout stub until Stage B silicon qualification.

## Provenance (`Sources → Ideas → Mechanisms → Things`)

| Stage | Grounding |
|---|---|
| **Sources** | [[22_Lineage_Early_Computation]] (von Neumann 1948/1966 passive description tape) |
| **Ideas** | Content-addressed passive descriptors unify four heterogeneous loops while preserving locked runtime ABIs |
| **Mechanisms** | `112 B` `LlbExtensionV1`, canonical LE wire codecs, `8/8` `_Static_assert` Omega ABI locks |
| **Things** | `specs/llb_c7_extension.h` (`ef15b488`), `specs/c7_claims.json` (`b06c4ac6`), `prototypes/test_c7_stage_a.c` (`e3ab5788`), `prototypes/stage_a_c11_receipt.json` (`d22daac0`) |
