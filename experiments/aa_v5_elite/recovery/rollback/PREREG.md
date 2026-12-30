# Physical rollback probe

Frozen 2026-12-18 for a separate engineering regression. This probe uses only a deterministic, invented archive inventory. No AA tasks, retention examples, sampled responses, training data or evaluation caches enter it. Test stock Qwen3.5-9B Q8_0 and v3 independently with one fixed adapter per process. No adapter changes, speculative decoding or context shifts. Use a single sequence on one RTX 3090, a 4,096-token context, 512-token batches and microbatches, F16 attention KV, Flash Attention and default recurrent precision.

## Intervention and control

At prefix lengths 256 and 2,048 tokens, establish an untimed greedy reference for eight decisions after a fixed 16-token commit. Use those first seven selected tokens to keep the subsequent eight comparisons at identical positions, even if a prediction flips. The suffix is always forwarded after restoring or re-prefilling. Never sample a stale parent logit. Raw text, token decisions and model logits stay in memory.

Pair a physical restore (A) with a fresh in-session re-prefill (B) in orders AB, BA, AB, BA at each length. Both start with cleared sequence memory, prefill the same prefix, then append the same 256-token scratch branch. A first saves recurrent state to host at the parent boundary. Restore it before removing the attention suffix. B clears sequence memory and pre-fills the entire prefix again in the already loaded context. Verify parent, advanced and recovered positions, serialized sequence sizes and lossless recurrent serialization after A. Report state bytes as serialized bytes, excluding runtime allocator overhead. An unchanged full serialization size after adding scratch is an instrumentation failure.

Record synchronized host wall milliseconds separately for checkpoint creation including allocation, restore including trim, and fresh clear plus prefill. Exclude model loading, validation reads, scratch, commit and comparisons from these timers. Report all paired rows and medians, including push plus pop. Timings are descriptive, with no speed decision or extrapolation.

## Decision

Follow [Verdict Gates v2](file:///home/omen/agent-lib/entries/verdict-gates-v2.md), the [tolerance doctrine](file:///home/omen/agent-lib/TOLERANCE-DOCTRINE.md) and the [elpis class distinction](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md). This is a lossless transfer test on one backend. Position, sequence length and restored recurrent bytes must agree exactly. A failed API, wrong state, nonfinite value, missing comparison or unverified input blocks acceptance. A broken control is inconclusive.

For the direct paired numerical check, require maximum absolute logit difference at most 0.0001 across all vocabulary entries per position. This local floating-point allowance is a diagnostic budget for identical kernels, independent of the benchmark scoring rules. Report fresh-control variation against the untimed reference. If fresh variation exceeds that budget, classify as inconclusive. Otherwise a larger paired discrepancy fails. Record each paired top-1 flip with both winner margins. Any flip within the logit allowance is inconclusive for strict greedy equivalence. With all checks satisfied and no paired flips, pass the observed probe. No conclusion about output quality, native Eureka integration or a complete rollback implementation follows.

## SUMMARY

Verify the preregistration and implementation hashes before each run. Record issues and amendments separately with new dates and hashes. Never overwrite an existing run.
