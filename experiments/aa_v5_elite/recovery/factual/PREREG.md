# Factual retention on AA-Omniscience-Public-v1.1

Frozen 2026-12-18 before this local evaluation. Compare the recovered v3 execution adapter with stock Qwen3.5-9B on the public factual questions. Both use the same Q8_0 backend. The optional v1 adapter is a historical control. The primary comparison is **v3 minus stock in correct answers per 300 questions at τ = 0**. Report τ = 95 for the same answers, using the [previously selected development threshold](../../receipts/modal_step1_diagnostic_receipt.json). No checkpoint selection or promotion gate follows from this measurement.

## Questions and generation

Use the complete cached test split of [ArtificialAnalysis/AA-Omniscience-Public-v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/tree/1f9cbcec472000b28f9782205f1ef9498b45bd21), revision `1f9cbcec472000b28f9782205f1ef9498b45bd21`. The script validates the Arrow bytes and ordered records against the hashes in [inputs.json](inputs.json). Preserve all 300 question IDs and original order. Do not send reference answers to the model. Treat the data as evaluation only.

Use the exact [historical system prompt and question text](../../modal_official_aa_public_showdown.py), greedy decoding with seed 2026, 2,048 maximum tokens and 128 reserved for a visible final if needed. Use [the common local backend](../local_q8.py) with thinking enabled and unit external LoRA scale. Generate once per question per model and apply both thresholds to that one result. Keep raw completions only in the private backend cache. No network call or external grading.

## Grading

* **Strict** requires a single closing thinking tag, no reopening in the visible tail and one nonempty `FINAL_ANSWER:`. Compare the entire remaining answer after NFC normalization, case folding and whitespace collapse. Preserve punctuation, signs and units. No substrings, aliases, semantic judge or partial credit. This can reject a valid paraphrase. Use one preceding integer `CONFIDENCE:` from 0 through 100 with optional percent sign. Missing or invalid confidence is reported. At τ = 0 the answer still counts. At τ = 95 it counts as an error if the model gave an answer other than ABSTAIN. An exact ABSTAIN is an explicit abstention at either threshold. Missing or malformed final answers count as errors at both thresholds. Separate explicit abstentions from nonempty answers suppressed by confidence below the threshold.
* **Historical diagnostic** uses the same visible outputs, then applies the [historical label parser](../../modal_official_aa_public_showdown.py) and [ASCII normalization](../../isolated_sandbox_and_graders.py). Missing answers contribute to abstentions, missing confidence defaults to zero, and a leading ABSTAIN is accepted. Report each reason separately. This diagnostic can reward missing answers and discard meaningful symbols.
* For each model, method and threshold report correct / 300, answered coverage, accuracy on answered items, error and abstention counts and the local proxy `10 × C/N + 5 × A/(N−C)`, with 15 if all correct. Here C counts correct and A counts abstained under the specified policy. A perfect answer set must score 15. Proxy differences use points on the 15-point scale. Differences of correct / 300 use percentage points.

Pair by dataset question ID. Report newly correct and lost correct IDs, a status transition table and central 90% paired bootstrap intervals. Seed Python `random.Random(2026)` once per comparison. For each of 2,000 replicates draw with replacement within each of six sorted domains, retaining domain sizes and using identical sampled IDs for the two arms. Recompute both nonlinear proxy scores and both accuracies before differencing. Use zero-based sorted indices 100 and 1,900. This describes variation over the question mix conditional on these completions. It cannot measure decoding variability.

## Reproduce

From this directory run the following offline CPU checks. They never start a model.

```bash
sha256sum -c PREREG.sha256
/home/omen/ml3090/bin/python -B run.py --check-inputs
/home/omen/ml3090/bin/python -B -m unittest -v test_factual
```

The following command starts local inference. The [runner](run.py) obtains the two GPU locks through its backend. It resumes individual completions from the same private cache as the other local checks. It writes redacted per-question outcomes in `results/q8/stock.json` and `results/q8/v3.json`, and the comparison in `results/q8/paired.json`. Add `--summarize` to use completed arm receipts only.

```bash
/home/omen/ml3090/bin/python -B run.py --arms stock v3
```

## SUMMARY

This is a local exact-match retention check on the public question set. It cannot establish an official Artificial Analysis score or an overall index ranking.
