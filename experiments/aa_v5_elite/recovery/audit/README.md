# Qwen AA evidence before the interrupted v3 evaluation

These offline checks reconstruct earlier results from saved records. They make no inference calls and run no model-generated programs. The [execution replay](replay_aa.json) contains the family IDs, gains, losses and original file hashes. The labels below refer to local experiments, with separate protocols for the two-turn retries and the interactive Python loop. None establishes an official AA index.

## What the comparison supports

| Historical run | Stock Qwen3.5-9B | Execution adapter v1 | Paired change and 90% interval |
|---|---:|---:|---:|
| Interactive Python loop | 63.39% | 78.57% | +15.18 pp [+0.89, +27.68] |
| Original two-turn flat retry | 60.71% | 71.43% | +10.71 pp [−0.89, +22.32] |
| Original two-turn compact retry | 60.71% | 60.71% | 0.00 pp [−11.61, +11.61] |

[Replay method](replay_aa.py) pairs all 48 IDs and weights CLI, terminal and offline science by 10, 15 and 10. It reproduces the [original bootstrap](../../modal_e_exec_recover_train_and_gate.py) with 2,000 paired resamples within domains and seed 2026. The compact retry rebuilds the prompt. These timings cannot establish physical KV rollback. The first v1 retention check recorded −15.0 pp on STEM and −17.5 pp on code with the execution adapter active.

The interactive loop gained 12 answers and lost 6. Terminal tasks contributed 13.39 of the 15.18 points. The [generator](../../build_e_exec_recover_minsky.py) chooses the experiment type by the variant modulo six and job status by parity. This makes the required action predictable from experiment type across all 64 source and 16 evaluation examples, though the submission value still needs calculation. The [grader](../../isolated_sandbox_and_graders.py) accepts any nonempty polling ID. Keep this panel for regression checks. For generalization, test new families with both job states per path and verify the exact job ID.

## Peers and calibration

The [interactive peer summaries](replay_aa.json) record 79.46% for Qwen3.5-27B and 87.50% for Qwen3.8-27B-FP8. Their local summaries lack item-level pairs. The [Qwen4-35B-A3B-FP8 receipt](../../receipts/modal_official_qwen4_35b_receipt.json) reports 13.39% and zero verified CLI or offline science successes. Check the [model-specific output handling](../../modal_official_qwen4_35b_peer.py) against raw outputs before interpreting that result. In the separate two-turn comparison with item records, the revised v1 flat retry trailed Qwen3.5-27B by 18.75 pp [−28.57, −8.93].

The [Omniscience replay](replay_aa.json) applies the [development threshold](../../receipts/modal_step1_diagnostic_receipt.json) of 95 to saved raw labels from both models. This gives 4.4972/15 for stock 9B and 4.6068/15 for Qwen3.5-27B. The earlier 4.5319 versus 1.7242 comparison gave only 9B the confidence filter. Its [runner](../../modal_official_aa_public_showdown.py) generated the calibrated arm separately on stock 9B. Missing parsed answers count as abstentions. This measures the local grading policy.

## Files to inspect before reuse

- [Artifact audit](check_artifacts.json) reads the router block from static checkpoint metadata. The saved file uses block 16, whose cosine prototypes routed 578/586 benchmark labels correctly. The reported 582/586 used block 28. The [exporter](../../modal_frozen_directional_router_test.py) chose the best ridge block on those evaluation labels. It checked option permutations with ridge only. Routing accuracy does not establish task accuracy.
- [Part A coverage](check_artifacts.json) shows all 30 GDP prompts matched the bare task instructions. Only 214/366 criteria and 24/63 Briefcase checks reached the archive. [Briefcase-Lite](https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite) has four deliverables requiring real files. The later [HLE/GDP runner](../../modal_official_hle_gdp_vs_27b.py) used the STEM adapter. Only 4/30 judge excerpts per 9B arm retained the task instruction header.
- [Text overlap](check_text.json) checks system, prompt and response separately on all 694 v3 source rows against 5,209 cached evaluation texts. It found no normalized prefix or stride-one 13-word matches. Local generated panels were checked by ID and full normalized prompt containment. Shared templates, paraphrases and private tests remain outside these checks. The Harbor cache covers Terminal-Bench 3.0 and Science, leaving 4.1 unverified.

## Reproduce locally

Run from this directory. The replay alone uses standard Python. The other checks use PyArrow. The recorded environment used Python 3.11 and PyArrow 25.

```sh
sha256sum --check SHA256SUMS
python3 -B replay_aa.py
/home/omen/ml3090/bin/python -B verify.py --hle-dir /tmp
```

The scripts read from `../../receipts`, `/mnt/storage/scratch-minsky-v2` and the local Hugging Face cache. Override them with `--receipts`, `--scratch` and `--cache`. The cache must contain one revision per listed split. JSON inputs carry SHA-256 hashes. For the text index the [checker](check_text.py) hashes the ordered UTF-8 JSON array of selected texts per suite.

The optional `--hle-dir` points to the folder containing `hle_stock_9b.json` and `hle_minsky_9b.json`. Without it, verification explicitly skips only that raw metadata section. The archive stores aggregate counts and hashes so the original answers can stay private. The scripts leave the receipts unchanged.

## SUMMARY

Resume from the saved v3 adapter. The historical runs provide regression comparisons, with a separate need for a fresh evaluation of job-state reasoning, specialist retention and peer performance.
