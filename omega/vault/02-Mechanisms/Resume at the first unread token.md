---
zoom_level: 2
parent: "[[Publish changes from one worker]]"
prerequisites:
  - "[[Publish changes from one worker]]"
children: []
sources:
  - resume
  - demo
takeaway: "A saved position must say which token the model still needs to read."
epistemic_tier: "MULTI-PROCESS LINUX"
---

# Resume at the first unread token

How does a second worker continue a paused branch without reading the last token twice or skipping the next one? Recording only how many tokens sit in the cache leaves an ambiguity at the boundary: the final token may already be baked into the key-value pages, or it may have just been sampled and is still waiting for its forward pass.

![[Resume at the first unread token.svg]]

*A bookmark separates the 48 tokens already processed into cache pages from pending token 1337, while warm migration sends only the 9 missing delta objects (13,822,036 B) instead of the shared prefix.*

## Worked example

`LlbContinuation` packs a branch handle into 128 B alongside an 8 B generation-checked `LlbRef` (0 dangling hits across 10,000 stale-slot probes), keeping `LlbWorkMeter` outside the continuation so aborting a draft never refunds burned tokens. In the seven-stage Linux demonstration, pausing at `logical_pos` 48 records `next_token` 1337 explicitly so the remote daemon runs its next forward step on token 1337 rather than re-reading position 47.

When moving to a peer that already holds the shared prompt, content-addressed `OECP-2` transfer skips shared history. Adding 64 branch tokens onto a 4,096-token Gemma-4 prefix (`logical_pos` 4,160) represents 252,313,600 B of live folded cache, or 252,403,884 B on a cold wire. Because the warm peer already holds the 4,096-token prefix, `WANT_OBJECTS` pulls only 9 missing objects totaling 13,762,560 B of payload and 13,822,036 B on the `AF_UNIX` wire. That cuts wire traffic by 94.52% at 41.838 ms median latency across 5 trials, reconstructs the child SHA-256 bit-exactly, and rejects 30 of 30 single-bit tampered frames.

## Where it breaks

The 128 B continuation is a pointer to content-addressed state, not a compressed cache: every referenced page must still live in local memory or arrive over `OECP-2` under an identical `numeric_contract` digest. In the seven-stage integration harness, position 48 and token 1337 are synthetic harness values verified for state restoration without subsequent live model decoding.

## Evidence

- Continuation and migration benchmark: [`w1_continuation_oecp2_receipt.json`](../../receipts/w1-continuation-core/w1_continuation_oecp2_receipt.json) (`f90969ed:host/llb_continuation.h`, `8cc5f3bc:host/llb_oecp2.h`)
- Seven-stage on-demand migration fixture: [`w4_unified_e2e_receipt.json`](../../receipts/w4-unified-engine/w4_unified_e2e_receipt.json) and [`round4_final_signoff.md`](../../astra_reviews/round4_final_signoff.md)

> **Up** · [[Publish changes from one worker]]
> **Prerequisites** · [[Publish changes from one worker]]
> **Built From** · [[Publish changes from one worker]]
> **Next** · [[Send a checked result to another worker]]
