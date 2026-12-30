# Qwen3.5-9B execution specialists and the public AA evaluation

December 19, 2026 · [Training diagram and one-page results](file:///home/omen/output/pdf/Qwen-Training-AA-Results.pdf) · [All nine AA evaluations](../../../docs/AA_V51_READINESS.md) · [Headline gap](../../../docs/AA_HEADLINE_GAP.md)

**V1 got both states right on every job in the local check. V3 did better than V1 on the compact retry. Neither showed a clear overall advantage over stock on the standard retry.** The first direct public AA comparison for V3 produced a tie on the Omniscience Index. Keep the base model as the default. These results describe the individual adapters with a fixed base and decoding setup. A routed Omen Minsky system and the full AA Intelligence Index remain unevaluated.

## What V1 actually scored

The [local Q8 results](results/q8/summary.json) use the same Qwen3.5-9B base, tasks and decoding settings for each column. Standard retry is the [preregistered comparison](PREREG.md). Compact retry sends a fresh, shorter prompt. Live feedback can use multiple turns with Python. The table reports the weighted percentage for each policy and the paired difference in percentage points. The interval is central 90%, resampling the same task IDs within each domain 2,000 times with seed 2026. [Wins, losses and intervals](results/q8/paired.json).

| Local Q8 on 48 workflows | Stock | V1 | V3 | V3 minus stock | V3 minus V1 |
|---|---:|---:|---:|---:|---:|
| First attempt | 49.11% | 55.36% | 51.79% | +2.68 [−9.82, +15.18] | −3.57 [−10.71, +3.57] |
| Standard retry | 64.29% | 62.50% | 64.29% | 0.00 [−12.50, +13.39] | +1.79 [−8.93, +12.50] |
| Compact retry | 63.39% | 60.71% | 71.43% | +8.04 [−3.57, +19.64] | +10.71 [+1.79, +19.64] |
| Live Python feedback | 70.54% | 62.50% | 71.43% | +0.89 [−9.82, +10.71] | +8.93 [0.00, +17.86] |

V1 led on the [first attempt](results/progress/first_attempts.json) by 6.25 points over stock [−5.36, +18.75]. After standard retry V1 was 1.79 points below stock [−13.39, +10.71]. V1 used an average of 3,637 generated tokens per workflow, compared with 4,574 for stock and 5,794 for V3. V1 completed two more repository repairs than V3 but three fewer numerical tasks. V3 improved over V1 on compact retry in this sample. It was a secondary comparison among several, with no correction for multiple comparisons.

The [older V1 study](audit/README.md) recorded 78.57% with interactive feedback and 71.43% on a two-turn flat retry. The current run uses a quantized base, the [recovery grader](execution.py), a shared first attempt and visible-only retry feedback. The old grader accepted any nonempty polling ID. The old and new runs cannot establish which change explains the difference. The older **4.53/15 factual result** came from confidence-filtered stock 9B in the [old runner](../modal_official_aa_public_showdown.py). Neither execution adapter earned that result.

In the [original V1 retention study](../receipts/modal_step3_v1_train_and_gate_receipt.json), leaving V1 on for unrelated tasks reduced STEM from 73.33% to 58.33% and coding from 70.00% to 52.50%. We did not repeat this test for V1. Only stock and V3 took the new retention tests, so the two studies cannot rank the adapters on those skills.

## Where the gains went

Each cell counts correct final submissions out of 16. The score weights repository repair, job handling and numerical work by 10, 15 and 10 and divides by 35. A terminal success therefore carries more weight than a repair. [Q8 summaries](results/q8/summary.json) and [BF16 replay](results/progress_bf16/paired.json) use the same definitions. Each backend has its own matched stock control.

| Standard retry | Repairs | Terminal | Numerical | Weighted |
|---|---:|---:|---:|---:|
| Q8 stock | 9 | 12 | 9 | 64.29% |
| Q8 V1 | 7 | 16 | 4 | 62.50% |
| Q8 V3 | 5 | 16 | 7 | 64.29% |
| BF16 stock | 9 | 14 | 7 | 66.07% |
| BF16 V3 | 6 | 16 | 4 | 60.71% |

V3 gained 8 tasks and lost 10 against Q8 stock. Its four extra terminal successes exactly offset the weighted loss of six other tasks. On BF16 it gained 7 and lost 11, a difference of −5.36 points [−17.86, +8.04]. Neither standard result met the inherited +4-point screen with a positive lower bound. These intervals do not establish equivalence. The [overlap audit](integrity/README.md) found 47 of 48 prompts share a 13-word span with the V3 source pool, with no complete prompt match. These are regression tests on previously inspected templates. They cannot establish generalization.

One concrete problem was finishing repairs. On Q8 **all 16 first V3 repair attempts hit the 6,144-token ceiling** and none had a complete visible Python block. V1 produced 10 blocks, stock 11. After the standard retry, 11 V3 repairs still lacked a visible block. The compact prompt reduced that count to two. Six of the remaining submitted repairs failed public or withheld checks. [First-pass format audit](results/format.json) and [final failure records](results/q8/v3_execution.json). Better formatting alone leaves real repair errors.

### Following changed job state

The [diagnostic](state_pairs/PREREG.md) changes each job between running and complete while keeping the path and task fixed. A successful pair requires **both** deliverables, including the right job ID or the right path, units and numerical value. The original half repeats the local panel. Do not add these cases to the 48.

| Model | Jobs with both states correct, out of 16 | Individual submissions correct, out of 32 |
|---|---:|---:|
| Q8 stock | 3 | 16 |
| Q8 V1 | 16 | 32 |
| Q8 V3 | 15 | 31 |
| BF16 stock | 0 | 13 |
| BF16 V3 | 14 | 30 |

[Q8 records](results/q8/summary.json) and [BF16 records](results/bf16/summary.json) show that V3 chose the right action in all 32 Q8 cases and supplied one wrong numerical value. Stock often wrapped its action in a format the strict parser rejected. The [format audit](results/format.json) found a code fence in 15 of 16 unparsed stock Q8 replies. The check measures following a state cue and returning a usable submission together. It uses six templates and does not execute a real shell.

## Public AA-Omniscience v1.1

All 300 questions in the [Artificial Analysis public release](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) were answered once per model with the published prompt. The [scope](PUBLIC_SCOPE.md) fixed stock and V3 before inference. V1 has **no score on this sample**. The [aggregate receipt](omniscience_public/results/q8/summary.json) contains the counts, transitions, model hashes, review hashes and intervals. The public items cover one tenth of the full factual benchmark. AA's [Intelligence Index](https://artificialanalysis.ai/methodology/intelligence-benchmarking) separately weights accuracy and non-hallucination across a broader suite.

| Q8 | Correct | Wrong | Partial | Unattempted | Accuracy | Omniscience Index |
|---|---:|---:|---:|---:|---:|---:|
| Stock | 52 | 222 | 6 | 20 | 17.33% | −56.67 |
| V3 | 46 | 216 | 4 | 34 | 15.33% | −56.67 |

The index is 100 × (correct − wrong) / 300. Both net counts were −170. V3 gained 12 correct answers and lost 18. It also made six fewer wrong answers. The paired index difference was 0.00 [−7.00, +6.67] and accuracy changed by −2.00 percentage points [−5.00, +1.00]. Under the [local formula](omniscience_public/PREREG.md), wrong answers among all noncorrect replies fell from 89.52% to 85.04%. The corresponding local approximation was 2.26 versus 2.28 out of 15, a difference of +0.024 [−0.354, +0.391]. Never add these proxies to a leaderboard score.

The [fixed local protocol](omniscience_public/PREREG.md) used greedy generation capped at 2,048 tokens including a 128-token final reserve. The reserve was needed on 280 stock replies and 154 V3 replies. V3 used 373,463 generated tokens versus 559,943 for stock, about one third fewer. The scorer accepted 48 exact matches across both models. Three blinded local agent reviewers graded 162 distinct cases each after deduplication, one reviewer per case. The intervals use 2,000 paired resamples within the question domains. They exclude variation between reviewers, sampling runs and private items. This is a local reproduction with a different grader and token budget.

## Training, preservation and the next experiment

The [training reconstruction](training/README.md) shows separate supervised LoRA runs from the same base. V1 kept 187/252 training rows. V2 kept 820/916, including 539 downloaded trajectory slices. V3 removed that collection and kept 386/625, including 102/246 newly assigned examples. No spreadsheet examples survived construction. The original run saved V3 after two epochs and then stopped during evaluation. This recovery performed inference and CPU checks only.

The **4,608-token limit was our training filter** for the entire prompt, response and end token. It excluded 239 complete training rows. The [offline length calculation](results/lengths.json) finds that 6,144 would fit 584/625, and 8,192 would fit all 625 while raising tokens per epoch from 942,748 to 2,271,736. These counts establish coverage only. The [quality audit](data_quality/README.md) found no saved independent test bodies for 177 repair examples and no saved reference solver bodies for 244 numerical examples. Roughly 74% of supervised response tokens preceded the closing reasoning tag.

| Decision | Evidence and reason |
|---|---|
| Keep the base as default and preserve all adapters | On [retention](results/q8/summary.json), V3 got 37/60 STEM versus 41/60 for stock, a change of −6.67 points [−15.00, 0.00] with 2 gains and 6 losses. Both got 15/40 on code with 4 gains and 4 losses [−12.50, +12.50]. No post-hoc retention margin. |
| Keep the physical restore result separate | [V3](results/rollback-01/v3.json) and [stock](results/rollback-01/stock.json) each matched 64/64 comparisons with zero maximum absolute logit difference under the [invented fixture protocol](rollback/PREREG.md). The compact prompt used fresh inference. |
| Exclude the separate Harbor run | The [read-only check](results/input_check.json) found 8/8 Minsky and 8/8 peer startup failures with zero generated tokens. Stock produced tokens on 5/8. No matched Terminal-Bench Science score exists. |
| Hold further training on the current pool | Collect fresh practice attempts, verify repairs and state changes independently, and label only the next action or STOP. Test the [masking contract](action_contract/README.md) on real batches before training. Use the [training plan](TRAINING_DECISION.md) for a matched stock and supervised control before considering reinforcement learning. |

## Run record and open work

* **Local.** The public answer files were sealed by 01:06 CST on December 19. Review finished at 08:06, later than the original 01:00–03:00 estimate. See the [run record](results/run_record.json). No public answers or evaluation items entered training, prompt tuning or model selection in this recovery.
* **BF16.** The prepaid Colab L4 session ended before V3's compact and live retries returned. [Offline replay](progress.py) recovered the first attempt and standard retry from the private cache and reproduced all three completed stock grades. Its [stock](results/progress_bf16/stock.json) and [V3](results/progress_bf16/v3.json) receipts carry matching model revision, worker, hardware and software settings. The normal BF16 summary requires all policies before it writes an execution row. Five requests for another matching L4 returned HTTP 503. [Colab usage readings](results/run_record.json) show a balance decrease of 8.04 prepaid units across the account and zero active assignments on the final check. No new charges were authorized.
* **Integrity.** The original [strict inventory](integrity/manifest.json) reports a changed directory because a separate [Harbor receipt](../receipts/modal_harbor_terminal-bench-science_receipt.json) appeared. The [separate read-only comparison](integrity/verify_dec19.py) verified all 706 original streams unchanged and recorded the sole addition by hash. It leaves the baseline intact.
* **Other track.** [Gemma 26B](../../gemma4_26b_modal/recovery/README.md) timed out during epoch two without a recoverable adapter. The replacement training package passed [six CPU tests](../../gemma4_26b_modal/recovery/verification.txt). A fresh large-GPU run with a pinned base and persistent checkpoints remains outstanding.
* **Full AA.** There is no booked official run. The [readiness inventory](../../../docs/AA_V51_READINESS.md) lists access, file, image, agent and grading requirements. The [headline gap analysis](../../../docs/AA_HEADLINE_GAP.md) keeps the terminal work on the roadmap. No external submission or purchase was made.

## SUMMARY

V1 was excellent at the paired state task. V3 improved compact retries relative to V1 but did not clear the main comparison against stock. The public factual index tied, with lower V3 accuracy. Preserve the data and evaluate a routed action specialist on independently verified practice environments before any new training decision.
