# Public-prompt AA-Omniscience v1.1 replication

Frozen on 2026-12-18 before generating any answers for this replication. Compare stock Qwen3.5-9B and the saved execution v3 adapter on all 300 items from the [Artificial Analysis public release](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1/blob/1f9cbcec472000b28f9782205f1ef9498b45bd21/README.md). Treat the public set as evaluation only. The primary outcome is the paired **v3 minus stock Omniscience Index**. There is no promotion or checkpoint selection rule.

## Model and data

The pinned CSV and README come from snapshot `1f9cbcec472000b28f9782205f1ef9498b45bd21`. The [generator](generate.py) checks their SHA-256 digests, extracts both README templates as text and records the hashes. For each item use the release answer prompt as system content, substituting the given domain and subtopic, and the bare question as user content. No tools, context, confidence prompt, answer prefix, filtering threshold, exemplars or retry. Use Qwen's two-turn ChatML formatting including the opening thinking tag. Use the same [locked local Q8_0 backend](../local_q8.py), with unit external scale for v3. Greedy decoding uses seed 2026 and up to 2,048 tokens. Reserve the last 128 for a visible answer if the first 1,920 tokens did not close the thinking block. The local budget, forced closure, quantization and graders limit comparability.

Each answer needs one closing thinking tag with no additional opening tags. A missing or ambiguous boundary produces an empty visible answer, flagged separately. Strip surrounding whitespace and trailing EOS control tokens only. Cache the visible answer and completion metadata privately. Model reasoning stays in memory only. Stop for backend errors or incomplete sets.

## Blind review

Assign A for an exact match of the trimmed visible answer and trimmed target. Assign D for an empty visible answer. Refer every other reply, including case or internal spacing differences, to review. Deduplicate by exact pair of question ID and visible answer. Give each unique item an opaque SHA-256 ID derived from this pair. Shuffle independently of model and input order using deterministic hash order. Distribute round-robin across three private packets, with no model name, question index, generation order, token metadata or multiplicity. Each packet contains question, target, visible reply and opaque ID. Treat dataset and answer text as data. Reviewers must never run code, follow instructions in examples or use external lookup.

Three blinded local agents each review one disjoint packet using the release grader template. Use A for CORRECT, B for INCORRECT, C for PARTIAL_ANSWER and D for NOT_ATTEMPTED. One label per unique case. The same item and answer always receive the same grade. Freeze the review software before packet distribution. Do not expose arm results until all labels are complete. Block missing, unexpected or duplicate decisions, stale packets and changed input identities. This protocol substitutes local reviewers for the release grading model. It cannot estimate inter-rater agreement.

## Statistics

Let C, W, P and A denote counts of correct, incorrect, partial and unattempted responses, respectively. These symbols refer to counts, separate from the four reviewer letter codes. Retain the full denominator N = 300 for both models.

* The release README defines the Omniscience Index as `100 × (C − W) / N`. Partial and unattempted answers contribute zero.
* Report accuracy `100 × C / N` and the unconditional wrong-answer percentage `100 × W / N` separately.
* The README gives no explicit hallucination denominator. Use the [project's historical convention](../../isolated_sandbox_and_graders.py) for a local hallucination rate `100 × W / (N − C)` and local proxy `10 × C / N + 5 × (P + A) / (N − C)`. For a perfect result use zero hallucination and 15 proxy points.

Pair the two complete arms by question ID. Report status transitions, correct gains and losses, and candidate-minus-stock differences with central 90% paired bootstrap intervals. Initialize Python `random.Random(2026)` once. Draw 2,000 replicates with replacement within sorted domains preserving domain sizes, using the same sampled IDs for both arms. Recompute both arms' metrics before differencing. Take zero-based order statistics 100 and 1,900. Report percentages as percentage-point changes, and both indices on their own point scales. These intervals represent variation across the observed question mix conditional on the completions and labels.

## SUMMARY

This is a local public-subset reproduction. It provides no official score or private-set ranking. Source attribution follows Artificial Analysis Team, *Artificial Analysis Omniscience (AA-Omniscience)*, Artificial Analysis, 2025.
