---
zoom_level: 2
parent: "[[Share the start of eight drafts]]"
prerequisites:
  - "[[Share the start of eight drafts]]"
children: []
sources:
  - codec
takeaway: "The GPU checked two storage formats for attention data on generated inputs."
epistemic_tier: "LIVE RTX 3090"
---

# Spend more bits on recent tokens

What breaks if we compress every cached attention vector to roughly three and a half bits to fit longer contexts? Long-range history tolerates coarser reconstruction, whereas rounding errors inside the recent sliding window perturb attention logits enough to flip Mixture-of-Experts routing choices.

![[Spend more bits on recent tokens.svg]]

*Spending an 8-bit Hadamard block plus a 1-bit residual sign sketch on recent sliding-window tokens preserves synthetic router stability while older folded global tokens shrink 4.57× onto a 2,240-byte per-token format.*

The storage experiment in `27f44f70:tests/test_gemma4_qjl.c` divides cache precision by token age. Recent entries inside the 1,024-token sliding window pass through a factored Hadamard transform (`H-Q8_0`) paired with a 1-bit quantized Johnson-Lindenstrauss residual sign thread that removes systematic inner-product bias, occupying 114.063 MiB across the window instead of 200.000 MiB in 16-bit precision. Older global entries, where Gemma-4 already folds keys and values into one shared tensor at 10,240 B per token, compress into a 3.5-bit block format (`TQ-3.5`) at 2,240 B (2.1875 KiB) per token.

Dividing 10,240 folded bytes by 2,240 bytes yields a 4.57× reduction against the folded 16-bit baseline (the 9.14× ratio compares 2,240 B against 20,480 B of unfolded dual key-and-value storage). At 131,072 tokens (128 Ki), global storage drops to 280.000 MiB. On an RTX 3090 (`compute-sanitizer` 0 errors), GPU decoding kernels matched the CPU reference within 1.257285 × 10⁻⁸ on the 1,024-token recent window and within 1.0252 × 10⁻⁵ on a 4,096-token global layer (341.668 µs layer decode latency).

Two boundaries qualify these figures. First, both the RTX 3090 kernel check and the 120-slot 128-expert top-8 router test ran on generated synthetic tensors with 25× outlier peaks rather than end-to-end 30-layer Gemma-4 text generation. Second, forcing the coarse 3.5-bit global format onto the recent window flipped 92 of 120 synthetic routing slots (versus 0 of 120 for the two-tier hybrid and 4 of 120 when pairing 16-bit recent tokens with 3.5-bit global tokens), explaining why aggressive uniform compression cannot serve as a lossless default.

## Evidence

- [RTX 3090 kernel parity receipt](../../receipts/w2-turboquant-qjl/w2_qjl_rtx3090_receipt.json) and [CPU memory and synthetic router receipt](../../receipts/w2-turboquant-qjl/w2_qjl_cpu_receipt.json) — engine `27f44f70:tests/test_gemma4_qjl.c` (lines 1242–1403).

> **Up** · [[Share the start of eight drafts]]
> **Prerequisites** · [[Share the start of eight drafts]]
> **Built From** · [[Why moving text differs from deleting it]]
> **Next** · [[When compression changes predictions]]
