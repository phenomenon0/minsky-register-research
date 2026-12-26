---
zoom_level: 4
parent: "[[Why moving text differs from deleting it]]"
prerequisites:
  - "[[Why moving text differs from deleting it]]"
  - "[[Spend more bits on recent tokens]]"
children: []
sources:
  - compact
  - codec
takeaway: "Two shortcuts changed model behavior enough to rule out treating them as lossless defaults."
epistemic_tier: "DEMOTED-KILLED"
---

# When compression changes predictions

If 3.5-bit block quantization shrinks folded global key-value memory by 4.57 times, and manifold compaction distills 1,024 older tokens into 64 anchors, why not enable both by default across the entire cache?

![[When compression changes predictions.svg]]

*Coarse quantization inside the active sliding window scrambles expert routing decisions, while compacting older history into 64 anchors preserves planted clues yet shifts next-token probability distributions.*

Two separate experiments measured what disappears when aggressive compression replaces exact or high-precision recent storage. First, applying 3.5-bit block quantization (`TQ-3.5`, 2,240 bytes per token versus 10,240 folded FP16 bytes) directly to the active 1,024-token sliding window caused 92 out of 120 synthetic mixture-of-experts router top-8 flips in CPU ablation checks. Keeping the active window in 8-bit Hadamard quantization with a 1-bit residual sign sketch (`H-Q8_0` plus `1b QJL`, 114.063 MiB across 1,024 tokens) reduced synthetic router flips to 0 out of 120 and cut step-0 routing divergence by 144.8 times relative to unrotated 8-bit quantization, while reserving 3.5-bit blocks strictly for older global layers.

Second, folding a 1,024-token span into 64 on-manifold anchors with learned mass biases (`COMMIT_COMPACT`, 33,024 bytes across two KV heads on a 6-layer CPU Gemma-4 test model) reduced divergence against plain heavy-hitter eviction (2.3537 versus 5.4561 at 32 anchors) and beat iso-byte decoupled compaction at 8 anchors (16 of 16 versus 7 of 16 retrieved clues at 16.03 KiB, while plain heavy-hitter eviction also retrieved 16 of 16 at 16 anchors and recency-sink retrieved 2 of 16). Even at 64 anchors, however, compacted predictions retained a mean Kullback-Leibler divergence of 1.69048 nats against the uncompressed cache and matched the top-1 greedy token on only 24 of 32 positions.

Both mechanisms therefore lost any claim to serve as transparent defaults. Aggressive 3.5-bit quantization on the active sliding window was killed outright, while active-window `H-Q8_0` plus `1b QJL` (tested on generated GPU tensors) and `COMMIT_COMPACT` survive solely as explicit optional codecs for memory-bound contexts where bounded prediction drift is acceptable.

## Evidence

- `codec` · [w2_qjl_cpu_receipt.json](../../receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json), [w2_qjl_rtx3090_receipt.json](../../receipts/w2-turboquant-qjl/w2_qjl_rtx3090_receipt.json) (`27f44f70`: `test_gemma4_qjl.c` lines 1242–1403)
- `compact` · [w2_am_cpu_receipt.json](../../receipts/w2-attention-matching/w2_am_cpu_receipt.json) (`9f9f670`: `omega/w2_attention_matching/test_kv_manifold_compact.py`)

> **Up** · [[Why moving text differs from deleting it]]
> **Prerequisites** · [[Why moving text differs from deleting it]], [[Spend more bits on recent tokens]]
> **Built From** · [[Spend more bits on recent tokens]]
> **Next** · [[Keep a safe way back]]
