# What reached Qwen3.5-9B training

The v3 adapter completed both supervised epochs. Only **386 of the 625 training families** fit the 4,608-token limit. Of the three new Wave 3 categories, the retained training split contains 69 numerical REPL examples, 20 repository repairs and 13 Bash science examples. The spreadsheet effort contributed zero rows. [Training receipt](training.json) and [Wave 3 builder receipt](file:///mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/build_receipt_w3_pure_baseten.json).

## Source and training sequence

Each run initialized a fresh LoRA on Qwen/Qwen3.5-9B in BF16. The [trainer](../../modal_e_exec_recover_train_and_gate.py) used rank 64, alpha 128, dropout 0.05 and AdamW with a peak learning rate of 0.00003. It accumulated eight per-example gradients and saved the lowest validation loss. Epoch 2 was the minimum in each run. The table gives retained / assigned rows and mean per-example cross entropy. Validation composition changes between runs, so cross-run loss comparisons cannot select a winner.

| Adapter | Input families | Training | Validation | Train loss, epochs 1 → 2 | Validation loss, epochs 1 → 2 |
|---|---:|---:|---:|---:|---:|
| v1 | 279 | 187 / 252 | 20 / 27 | 0.8565 → 0.6291 | 0.7290 → 0.6949 |
| v2 | 1,017 | 820 / 916 | 92 / 101 | 0.6592 → 0.4292 | 0.4893 → 0.4626 |
| v3 | 694 | 386 / 625 | 41 / 69 | 0.7489 → 0.5354 | 0.6150 → 0.5795 |

[Wave 1 and 2 log](file:///mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/wave2_showdown.log) lines 52, 142–144, 917 and 1008–1010 agree with the [v1](../../receipts/modal_step3_v1_train_and_gate_receipt.json) and [v2](../../receipts/modal_step3_v2_train_and_gate_receipt.json) SFT records. [Part B.2 log](file:///mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/part_a_then_b.log) lines 1619 and 1709–1711 establish v3's split and losses. The trainer commits the adapter before stock inference. The same log records an aborted request and a disabled Modal workspace at lines 1955–1960 during the ensuing evaluation. It gives no direct billing diagnosis.

The [reconstruction](audit_training.py) checks the exact ordered JSON of all three datasets against the original build hashes.

* **v1** used [Wave 1](../../build_e_exec_recover_minsky.py), including 40 deterministic STOP controls.
* **v2** added [138 Wave 2 families](../../build_wave2_aa_expansion.py) and selected the first eligible 250 Nemotron, 200 SWE-smith and 150 Hermes families from [the trajectory export](../../grab_wave3_real_corpora.py). All 600 passed the length limit. They account for 539 / 820 training rows (65.7%). The export supervises a final assistant turn. It supplied a fixed review preamble on 191 retained training targets. Seven retained targets had irregular thinking boundaries, six in training and one in validation.
* **v3** combined the same 279 + 138 rows with [277 newly generated rows](../../build_wave3_pure_baseten_kimi.py). It excluded those 600 trajectory slices. Wave 3's first REPL script came from GLM. A teacher then saw the observed result and proposed the answer. This is offline supervision. The retained v3 training labels comprise 204 DeepSeek, 148 Kimi and 34 deterministic controls. Teacher call totals count generation attempts and retries, so this breakdown uses each row's recorded teacher.

## Length filtering

The table uses [training.json](training.json) under `runs.v3.by.bucket`. The receipt includes every adapter, source wave, teacher and bucket × teacher breakdown, including rejected row counts. The first three rows are the generated Wave 3 additions.

| Bucket | Train kept / assigned | Train dropped | Validation kept / assigned | Validation dropped |
|---|---:|---:|---:|---:|
| critpt_live_repl | 69 / 107 | 38 | 9 / 13 | 4 |
| cli_withheld_v3 | 20 / 74 | 54 | 3 / 10 | 7 |
| bash_sci_kimi | 13 / 65 | 52 | 1 / 8 | 7 |
| automation_rest | 57 / 57 | 0 | 3 / 3 | 0 |
| multifile_repo | 13 / 18 | 5 | 0 / 0 | 0 |
| critpt_hard_sci | 30 / 56 | 26 | 2 / 4 | 2 |
| already_correct_stop | 34 / 34 | 0 | 6 / 6 | 0 |
| cli_repo | 43 / 68 | 25 | 3 / 7 | 4 |
| office_api | 21 / 33 | 12 | 2 / 3 | 1 |
| sci_offline_py | 31 / 58 | 27 | 3 / 6 | 3 |
| sci_terminal | 55 / 55 | 0 | 9 / 9 | 0 |
| **Total** | **386 / 625** | **239** | **41 / 69** | **28** |

In the [builder rejection log](file:///mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/build_receipt_w3_pure_baseten.json), 172 spreadsheet candidates lacked the required assertion and eight failed execution without producing a file. This loss occurred before the trainer. Only 102 / 246 assigned Wave 3 training rows survived the length limit. The trainer discarded long examples in full, preserving the final token of each retained example.

## Tokenizer, loss and format

The [CPU audit](audit_training.py) restores the configured added tokens missing from the local 9B-Base tokenizer JSON. It verifies all 248,077 token IDs, 243 padded positions and 247,587 ordered BPE merges against the instruction GGUF metadata. The instruction EOS is `<|im_end|>` (248046). The base tokenizer file alone omits the thinking tags and its config chooses a different EOS. Both Jinja templates give identical strings for every one of the 1,294 distinct source families when thinking is explicitly enabled. The audit checks each against the expected two-message ChatML prefix ending in `<think>` followed by a newline. The historical remote tokenizer revision is unrecorded. The template and count checks support the reconstruction without establishing identity of every remote token.

For each dataset the audit shuffles sorted family IDs with Python seed 20261218. Validation gets the first `max(12, n // 10)` families. It encodes the formatted prompt and response separately, appends instruct EOS as needed and discards sequences longer than 4,608 tokens. All six counts match the remote logs. The receipt hashes the sorted kept and dropped family ID lists separately.

The trainer masks prompt tokens and labels the **entire response**. In the v3 training split, 490,323 of 662,193 target tokens (74.0%) precede the closing thinking tag. The target total includes EOS. All 386 v3 training responses have one closing tag, no duplicate opening tag and a nonempty visible tail. The prompt already opens the thinking block. A literal `<minsky_ret` occurs in 94 target strings. Such tags can represent quoted text and are counted lexically. Supervised token share does not equal gradient share because the loss averages within each example. [Counts and marker checks](training.json).

## Why a changed job state matters

The [terminal generator](../../build_e_exec_recover_minsky.py) takes the workflow from the variant index modulo six and the running state from the same index modulo two. Within the 55 retained v3 training records, all 27 odd indices require POLL and all 28 even indices require SUBMIT. No path has both labels. The nine validation rows follow the same path rule. For example, all seven training and four validation examples targeting `data/pipe_drop.csv` require POLL. All eight training and three validation examples targeting `results/boltzmann_energy.csv` require SUBMIT. Parsing the recorded answers confirms the expected job IDs or paths, units and CSV means for all 64 records, using the [original numeric tolerance](../../isolated_sandbox_and_graders.py). See `runs.v3.split` in [training.json](training.json).

The [separate state control](../state_pairs/PREREG.md) flips status and corresponding evidence while retaining the path. Its original path-only baseline used the split before length filtering. Every terminal example survives, so the same lookup is available after filtering. These associations explain why ordinary accuracy can overstate evidence for job-state reasoning. They do not identify which cue any model actually used.

## The proposed v4 repair pass

The [on-policy script](../../modal_onpolicy_9b_score_repair.py) selects **0 / 694** v3 rows. It filters on `domain` while the source stores `bucket`. Changing the field would expose 75 repository, 64 numerical and 64 terminal rows. The repository rows lack stored public and withheld test suites. The terminal rows lack the expected-action and file inputs required by its grader. The script also writes `final_solution` without the `system` and `response` fields the trainer consumes. It may copy an unclosed thinking tail into a repair prompt. Any future repair pass needs train-only task fixtures, a visible-only parser, a consistent output schema and a separate run receipt. The [inventory](training.json) found no local v4 output.

## Reproduction and archive identity

Run from this directory with the existing CPU tokenizer environment. No GPU, model generation, teacher requests, benchmark scoring or candidate execution are involved.

```bash
sha256sum -c SHA256SUMS
/home/omen/ml3090/bin/python -B audit_training.py | cmp - training.json
```

Use `--scratch`, `--sources`, `--tokenizer` and `--gguf` for alternate paths. The receipt pins tokenizers 0.23.2 and Jinja2 3.1.6 and records input hashes. The GGUF hash covers only its metadata header. Each archive is hashed in full and the safetensors stream is hashed separately. Only JSON headers are decoded. Under `runs.*.archive` each adapter has 256 FP32 matrices and 116,391,936 parameters. The v1, v2 and v3 archive SHA-256 prefixes are `2fadaca9380e`, `7fbf87c20cd0` and `5d5ffc5024a7` respectively. These identify the surviving files. The historical logs lack per-epoch hashes to prove the archive-to-epoch association independently.

## SUMMARY

The recoverable checkpoint is v3 after two epochs. Its main gaps are sparse new CLI and Bash supervision, no accepted spreadsheet work, and a deterministic relationship between workflow and terminal state. Evaluate the frozen adapters separately before planning another training run.
