---
zoom_level: 2
parent: "[[Publish changes from one worker]]"
prerequisites:
  - "[[Resume at the first unread token]]"
children:
  - "[[How to combine conflicting reports]]"
sources:
  - proof
  - resume
takeaway: "A worker with the right premises can check a short proof without importing another worker’s cache."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Send a checked result to another worker

When can a worker reuse another worker's discovery without importing megabytes of key-value cache? If Worker B proves a recurrence lemma or finds a counterexample, copying Worker B's hidden states forces Worker A to run the same model weights and absorb megabytes of activations just to inherit one checkable fact.

![[Send a checked result to another worker.svg]]

*A 232 B proof witness slip passes through the receiver's deterministic checker stencil while the 13.82 MB warm cache transfer stays parked and unverified printouts drop into the reject chute.*

## Worked example

An `OECP-2` proof witness envelope packs four fixed sections: a 32 B frame header, three 32 B digests binding `goal_cid`, `world_cid`, and `checker_cid` (96 B), a 40 B `LlbEvidenceStore` event, and a 64 B certificate (48 B witness body plus 16 B seal). Together 32 + 96 + 40 + 64 = 232 B, crossing an `AF_UNIX` socket between three OS processes in 11.62 µs median round-trip latency across 1,000 trials.

Relative to the 13,822,036 B warm 64-token cache delta, the 232 B envelope is 59,577.74 times smaller (an earlier receipt quotes 59,568.88× against a 13,819,980 B transfer). Those figures compare two distinct operations rather than compressed versions of one state: a cache delta transfers neural continuation pages, whereas a proof witness lets a peer re-verify an algebraic certificate locally. In the three-process obligation DAG, refuting an optimistic conjecture raised remaining cost from 1,700 to 6,500; importing two checked lemmas lowered remaining work to 1,500 and then 300, saving 95.38%.

## Where it breaks

A 232 B witness cannot continue token generation on its own; the receiving worker must already hold compatible premises and the matching `(goal_cid, world_cid)` goal registration. The C11 checker rejects 105 of 105 unverified `print(x)` self-assertions and 1,856 of 1,856 single-bit wire mutations. In the seven-stage demo, three witnesses took 696 B while one worker also sent a separate 4,743,168 B recurrent log over its socket.

## Evidence

- Multi-process witness benchmark: [`w3_proof_witnesses_receipt.json`](../../receipts/w3-proof-witnesses/w3_proof_witnesses_receipt.json) (`d38dadd1:omega/w3_proof_witnesses/llb_proof_dag.h`, `c11_evidence_bridge.py`)
- Warm migration denominator and scope audit: [`w1_continuation_oecp2_receipt.json`](../../receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json) and [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md)

## Zoom in

- [[How to combine conflicting reports]]

> **Up** · [[Publish changes from one worker]]
> **Prerequisites** · [[Resume at the first unread token]]
> **Built From** · [[How to combine conflicting reports]]
> **Next** · [[How to combine conflicting reports]]
