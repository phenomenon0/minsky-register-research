# Qwen3.5-9B recovery and Artificial Analysis

[Results and interpretation](REPORT.md) · [Training diagram](file:///home/omen/output/pdf/Qwen-Training-AA-Results.pdf) · [AA v5.1 readiness](../../../docs/AA_V51_READINESS.md) · [Training decision](TRAINING_DECISION.md)

**December 19 results.** [Public AA-Omniscience](omniscience_public/results/q8/summary.json) tied at −56.67 for stock and V3. V1 was outside that evaluation. With [standard retry on 48 local workflows](results/q8/summary.json), Q8 V1 scored 62.50%, V3 and stock both scored 64.29%. The [matched BF16 replay](results/progress_bf16/paired.json) recovered 60.71% for V3 and 66.07% for stock. The two additional BF16 policies are incomplete.

The [December 19 integrity check](results/input_check.json) confirmed all original streams and identified one new Harbor receipt. From this directory use `python3 -B integrity/verify_dec19.py` to reproduce the comparison. The original strict directory check still flags the addition.

**V3 is the candidate.** Stock is Qwen3.5-9B without a specialist. V1 is the earlier execution adapter used only as a historical control on the local execution panel. V2 was audited from disk. V3 was trained from the base after changing the examples. These adapters do not form a sequence of continuing checkpoints.

The [training reconstruction](training/README.md) and [training data audit](data_quality/README.md) distinguish inputs, retained examples and supervised tokens. The [earlier evidence](audit/README.md) covers the previous scores, router and document limitations. An [integrity inventory](integrity/README.md) protects the inputs. All new model runs are inference only.

## Historical forecast at 11:52 p.m. CST, December 18

The RTX 3090 runs one model at a time and serves ten concurrent prompts in the [Q8 backend](local_q8.py). The [execution driver](evaluate.py) logged the following wall times on December 18, 2026. Total tokens sum each unique first and reserved generation once in the private cache. The [model fingerprints](results/q8/summary.json) and [worker checksums](WORKERS.sha256) identify the runs.

| Arm | First paired prompt to final execution receipt | Generated tokens | Tokens per second |
|---|---|---:|---:|
| V3 | 21:11:30–22:15:38, 3,848 seconds | 517,836 | 134.6 |
| Stock | 22:16:01–22:59:56, 2,635 seconds | 418,376 | 158.8 |

The initial forecast allowed 1–3 a.m. CST on December 19 for a local public sample and review. The [run record](results/run_record.json) shows all 600 answers were sealed by 1:06 a.m. and local grading finished at 8:06 a.m. There is no booked full-index run.

## Evaluation boundaries

* [Execution](PREREG.md) uses 48 previously inspected local workflows with a fixed retry protocol. Keep the [counterfactual job control](state_pairs/PREREG.md) separate. A [descriptive format audit](results/format.json) examines first-pass submission structure without changing grades. [Input overlap](integrity/README.md) limits generalization claims.
* [Local Q8](results/q8/summary.json) uses separate FP32 LoRA tensors on an 8-bit base. [Colab BF16](results/bf16/summary.json) uses fresh merges and a pinned model revision. The two backends have separate summary files. The Colab comparison covers only stock and v3 paired states and execution. The broader list of pending checks in its raw summary includes optional, unscheduled controls.
* The [public-sample decision](PUBLIC_SCOPE.md) and [published-prompt protocol](omniscience_public/PREREG.md) use a single answer per question per arm. The [confidence study](factual/PREREG.md) is preserved for comparison of methods. It does not supply the scores for this replication.
* [Physical restore](rollback/PREREG.md) is an independent engineering probe. The compact policy simply sends a new prompt. [Document readiness](documents/README.md) is an input check. The [Gemma 26B recovery](../../gemma4_26b_modal/recovery/README.md) is a separate training project.

## SUMMARY

Use the model-specific task receipts. The execution percentages are local regression results. The public sample has a different scale and a different grading protocol. A full index would require AA's private evaluations.
