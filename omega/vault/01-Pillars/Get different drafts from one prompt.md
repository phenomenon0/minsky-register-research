---
zoom_level: 1
parent: "[[Atlas]]"
prerequisites:
  - "[[Atlas]]"
children:
  - "[[Compare solvers on equal budgets]]"
sources:
  - steer
  - flat
takeaway: "Changing which parts of the model run produced eight different continuations on a test prompt."
epistemic_tier: "LIVE RTX 3090"
---

# Get different drafts from one prompt

Can eight deterministic greedy readers (`T = 0`) of the exact same prompt produce eight genuinely different continuations without fine-tuning model weights or adding random token noise? Under standard greedy decoding, eight identical lanes pick the same top-8 Mixture-of-Experts slices out of 128 at every layer and emit eight byte-identical copies of one trajectory.

![[Get different drafts from one prompt.svg]]

*One greedy prompt enters a 30-layer comb where outer layers stay unsteered and middle layers 6 through 24 apply a 61,440 B zero-sum router bias table, deflecting all eight trajectories into distinct 64-token drafts.*

## Worked example

`G4AgencyBank` (`2607ad63:host/llb_gemma4_suffix_batch.h`) precomputes a 61,440 B orthogonal Hadamard router-logit bias table (8 lanes x 30 layers x 128 BF16 expert biases = 7,680 B per lane). To preserve input token parsing and output formatting, a Gaussian layer envelope applies biases only across middle layers 6 through 24 (centered at layer 15, width 4) with exact zero mean across the 128 experts so routing gain stays balanced. On RTX 3090 (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`, 4,096-token shared prompt, `w1_suffix_batch_receipt.json`), greedy decoding at steering strength `alpha = 0.35` produced 8 of 8 unique 64-token trajectories (`token_div_step8 = 0.0000`, `token_div_step32 = 0.6027`, `token_div_step64 = 0.7651`) at 491.237 aggregate tokens/s (3.540x over serial 138.501 tokens/s). Across the batch, mean active unique experts rose from 8.0 (unsteered duplicates) to 27.56 per layer while `LlbMonitor` added 0.259 ms per step.

## Where it breaks

Generating eight different token sequences does not guarantee generating a valid or superior solution. Excessive steering (`alpha >= 1.0`) degrades syntax and instruction adherence, while tiny steering (`alpha = 0.02`) left 32 of 32 diagnostic tokens unchanged. In the live three-task comparator-network mini-canary (`raw_t_arm0_flat.json`, `raw_t_arm1_bon.json`), unsteered `T = 0.7` parallel Best-of-N parsed only 1 of 96 proposals (failing verification) while flat sequential search hit the 128-token limit on 96 of 96 attempts; whether `G4AgencyBank` plus transactional ratcheting converts routing diversity into higher verified solve rates remains undecided until the full 20-task matched-budget run completes.

## Evidence

- Live RTX 3090 router-steering telemetry: [`w1_suffix_batch_receipt.json`](../../receipts/w1-suffix-batch/w1_suffix_batch_receipt.json) (`2607ad63:host/llb_gemma4_suffix_batch.h`, `tests/gemma4_suffix_batch.c`)
- Live mini-canary baseline diagnostics: [`raw_t_arm0_flat.json`](../../receipts/c6-arena/mini-canary/raw_t_arm0_flat.json), [`raw_t_arm1_bon.json`](../../receipts/c6-arena/mini-canary/raw_t_arm1_bon.json), [`burst_c6_2b.log`](../../receipts/c6-arena/mini-canary/burst_c6_2b.log)

## Zoom in

- [[Compare solvers on equal budgets]]

> **Up** · [[Atlas]]
> **Prerequisites** · [[Atlas]]
> **Built From** · [[How a reminder can guide a choice]]
> **Next** · [[Compare solvers on equal budgets]]
