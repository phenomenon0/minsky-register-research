# Qwen v3 training data quality

2026-12-18. This static CPU audit reads the pinned v3 SFT source and tokenizer metadata. It does not open benchmark items, predictions or scores. It does not execute training scripts from the examples, call models, train, change source data, select rows or set new acceptance thresholds.

## What reached training

The [aggregate receipt](audit.json) records the training source SHA-256 as
`c6b3d68475796db164805aeb50dda2e4f0742e7f998c5dc630f52f32d9a90bb4`.
The [audit](train_only_audit.py) reconstructs the historical family split and length filter using the [tokenizer utilities](../training/audit_training.py). The [trainer](../../modal_e_exec_recover_train_and_gate.py#L425) shuffled sorted family IDs with seed 20261218, assigned the first 10% rounded down to validation and excluded sequences above 4,608 tokens. The historical remote tokenizer revision is unknown. Token counts use locally matched vocabulary, merges and chat templates.

| Source group | Source rows | Trained | Validation | Over cap across both splits |
|---|---:|---:|---:|---:|
| Repository fixes, including bundled modules | 177 | 76 | 6 | 95 |
| Disk and terminal fixes in Python | 73 | 13 | 1 | 59 |
| Numeric science, including REPL | 244 | 130 | 14 | 100 |
| Other buckets, structure checks only | 200 | 167 | 20 | 13 |
| All | 694 | 386 | 41 | 267 |

Counts come from `counts` in [audit.json](audit.json). Each row belongs to one historical partition. An absent partition in `by_bucket` means zero rows. In particular, the multi-module bucket supplied 13 training examples and no validation examples.

**The trainer supervised teacher reasoning.** [Lines 455–466](../../modal_e_exec_recover_train_and_gate.py#L455) mask the system and user prefix, then label every response token including EOS. The receipt's `action_only_loss_mask` field in [line 601](../../modal_e_exec_recover_train_and_gate.py#L601) overstates the implementation. Across the 386 training rows, 490,323 of 662,193 target tokens precede the closing thinking tag. This describes token volume. Per-example averaging also affects the loss. No source row has a segment-level mask.

[Boundary checks](audit.json) found a single close, no extra opening tag and a nonempty visible tail on all 694 responses. The prompt already opens the thinking block. Of the trained rows, 94 contain a literal return tag prefix anywhere, 89 in reasoning and 89 after the close. These counts overlap. Return tags include requested teacher-written summaries, so the lexical count alone cannot identify copied observations. Two trained REPL rows repeat the entire supplied observation string in a supervised response. Six numerical training responses contain an execution-style marker. This does not by itself establish fabrication.

## Reliability of repository and disk fixes

- All 177 repository responses have a parseable last visible Python block. All 177 prompts include a parseable second Python block with an assertion and report a nonzero return code. The requested visible diagnostic return precedes the code on 164 source rows and 76 of 76 training rows. The [builders](../../build_e_exec_recover_minsky.py#L635) allowed the return marker anywhere in the response, including hidden reasoning.
- The [repository generator](../../build_e_exec_recover_minsky.py#L240) asks one teacher for the bug, public tests and withheld cases together. The [builder check](../../isolated_sandbox_and_graders.py#L128) runs a repair with the two suites separately. The saved source contains no withheld suite on any of the 177 rows. A historical boolean survives on 93 source rows, including 56 trained ones. Missing flags do not demonstrate failures. Replaying test coverage and verifying independence from public cases require the original fixtures. The [multi-module builder](../../build_wave2_aa_expansion.py#L218) puts components into a single script.
- All 73 disk fixes parse. Twelve of 13 trained rows include the requested visible return. The remaining trained row has no visible return marker. The [builder](../../build_wave3_pure_baseten_kimi.py#L322) supplies setup and validation code in the prompt and appends the check to the same script. This tests a disclosed check. It does not demonstrate independent verification.
- The [initial builder](../../build_e_exec_recover_minsky.py#L597) reads an optional on-policy failure list but never consumes it in constructing these training rows. A generated failing module does not establish that the student previously made that mistake.

## Reliability of numerical labels

The [numeric generator](../../build_e_exec_recover_minsky.py#L357) asks one model for both the problem and its reference script, runs that script and saves a scalar. The script is absent from all 244 source rows. The [historical checker](../../isolated_sandbox_and_graders.py#L148) requires a script containing the substring `assert`, successful return code and a final number within the original tolerance. The current audit compares the final numeric label with the stored scalar using the same maximum of 0.1% relative and 1e-6 absolute tolerance.

- All 244 numeric rows, including all 130 trained ones, have a finite stored reference, a finite terminal number and no recorded scalar conflict. The absolute floor dominates on six source rows, including two trained ones.
- Every last visible Python block parses and includes a direct module-level assertion. At least one assertion test loads a name on every row. No script has only trivially truthy literal assertions. One over-cap script contains identical operands in a subtraction or closeness check. This is a review signal only. Syntax cannot prove that a check ran, compared independent quantities, tested the requested units or verified the final number.
- Four trained responses have multiple literal final markers when counting code. All 130 have one outside the code fences. The [REPL builder](../../build_wave3_pure_baseten_kimi.py#L120) includes a previous exploratory script and observation in the masked prompt. On 15 of 69 trained REPL rows, successful stdout is already a single scalar matching the stored reference. This is valid verification context but cannot alone demonstrate learning recovery from a mistake. Other output formats were not interpreted.
- The [teacher labels](audit.json) show 107 DeepSeek and 23 Kimi numerical training responses. In the repository group they show 33 DeepSeek and 43 Kimi. [The builder](../../build_e_exec_recover_minsky.py#L182) accepts a fallback when the primary output lacks the required format. These are source labels, not an independent comparison of teacher quality.

## Reproduction and limits

[Duplicate checks](audit.json) found no identical system/user pairs after template whitespace handling, exact response duplicates or repeated last-block ASTs across the 494 code-bearing examples examined. Exact checks cannot exclude paraphrases or shared generators. The audit records only aggregate metadata, version hashes and hashes of sorted partition IDs. It exports no prompts, code, answers, per-row grades or IDs.

```sh
sha256sum -c SHA256SUMS
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 /home/omen/ml3090/bin/python -B test_train_only_audit.py
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 /home/omen/ml3090/bin/python -B train_only_audit.py | cmp - audit.json
```

The [six synthetic tests](verification.txt) cover boundary handling, assertion syntax, missing labels, numeric disagreement, REPL echoes and conflicting duplicates. The script validates the training source and tokenizer helper hashes before processing. It never calls the wider experiment audit.

## SUMMARY

The strongest evidence is for format consistency and agreement with recorded labels. Independent solution correctness remains unresolved. For a future training run, preserve train-only reference programs, fixtures and provenance behind a private verifier. Keep solver and verifier roles separate, verify that tests actually ran, and validate the intended mask after tokenization. Separate successful verification examples from genuine student failures and recovery. No new selection or grading rule was applied here.
