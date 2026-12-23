# Qwen recovery input integrity

The [baseline](manifest.json) was captured on 2026-12-18 local time during recovery. A second [verification](verification.txt) matched 706 streams totaling 3,563,665,255 bytes. Earlier receipts supplied hashes for 94 of the 121 named files. The remaining coverage comprises 584 files in nine pinned local snapshots and one base-model metadata header. These checks establish which bytes were present and whether they changed. They cannot independently certify the original collection, training history, or secrecy of items used in earlier evaluations.

## Verify without changing the sources

From this directory run

```sh
sha256sum --check SHA256SUMS
python3 -B inventory.py
python3 -B -m unittest -v test_integrity
/home/omen/ml3090/bin/python -B prompt_overlap.py | cmp - prompt_overlap.json
```

The inventory requires Python 3.11 or later. Only the separate overlap check requires PyArrow. The checks read files without network requests, generation, execution of candidate code, or changes to permissions or contents. A failure blocks verification. Keep the original baseline for comparison. `--capture` prints a proposed inventory to stdout only. Record any authorized replacement separately with its reason and date. A single pass refuses more than 4,000,000,000 bytes.

## Scope

The [inventory code](inventory.py) maps logical names to fixed local roots. It hashes the original v1, v2 and v3 archives, training inputs and deltas, build receipts and logs, router, dev, blind and factual panels, retention bundles, selected Arrow splits, original Modal receipts, path control, scoring code, frozen worker manifests, document inputs and earlier audits. It also checks the converted v1 and v3 LoRAs and their conversion receipts. It compares the original archive bytes with the [training audit](../training/training.json) and checks both document trees against the [input bridge](../documents/manifest.json).

For each pinned snapshot the recorded digest covers sorted relative path to SHA-256 mappings serialized as compact JSON. Adding a file to those local revisions can change the inventory even if every old file is unchanged. For example, the 32 GDP files cover the index, README and selected 30 PDFs. ScienceAgentBench has only one local file. Snapshot identity alone does not establish full benchmark coverage.

Two earlier HLE/GDP inputs reside under `/tmp`. If the system clears them, the verification will report missing evidence. No copies were made here. The full Q8 model is also outside the scan budget. This pass hashes the first 10,943,081 metadata bytes, checks the earlier full checksum record, and leaves full model revalidation to the [inference runner](../local_q8.py). Raw generation caches and evolving result directories are outside the protected input set.

## Prompt overlap

The [aggregate receipt](prompt_overlap.json) uses [prompt fields only](prompt_overlap.py). All three execution source pools are conservative supersets, before validation assignment and token-length filtering. The earlier code and STEM training pools were checked separately, with no assumption that they contributed to the execution adapters. The scan never selects answer, response, grade or hidden-test fields.

Whole prompt and substring comparisons normalize Unicode with NFKC, fold case and collapse whitespace. The lexical comparison uses every stride-one window of 13 ASCII alphanumeric words. Each vector in the receipt gives the number of target prompts with an exact match, the number sharing a window, the largest fraction of a target's distinct windows shared with one source prompt, the count sharing a window unique to one source and one target in that group, and the count contained in full inside any source prompt. Missing keys represent zero hits. These are descriptive checks with no model selection or removal rule.

| Blind48 content | Targets sharing a window with v3 | Largest fraction with a single source | Entire target contained |
|---|---:|---:|---:|
| Full CLI prompts | 15/16 | 9.43% | 0 |
| Full science prompts | 16/16 | 33.33% | 0 |
| Full terminal prompts | 16/16 | 35.87% | 0 |
| CLI ticket description alone | 1/16 | 3.45% | 0 |
| Broken module alone | 15/16 | 18.80% | 0 |
| Science question without standard instruction suffix | 10/16 | 13.54% | 0 |

The [generator](../../build_e_exec_recover_minsky.py) reuses templates across splits, and the [training audit](../training/README.md) documents a deterministic path-to-action shortcut. Repeated code idioms and problem phrasing can survive removal of the fixed instruction suffix. Neither lexical overlap nor a lack of exact copies proves memorization or independence. The 16 original terminal prompts in the [state control](../state_pairs/PREREG.md) intentionally repeat Blind48, and all 16 changed prompts share spans with their originals. Treat this as sensitivity to a changed state. Do not add the control to the Blind48 denominator.

The [receipt](prompt_overlap.json) found no full-prompt matches, full-prompt containment or shared windows between any execution source pool and the 60 STEM or 40 coding retention prompts, whether raw or formatted, or the 300 public factual questions. The two earlier expert pools also had no such retention hits. Five raw STEM and five public factual questions are shorter than a window. The earlier [v3 audit](../audit/check_text.json) separately checked system, prompt and response against its enumerated corpus. The new scan provides no answer-level clearance for other adapters.

## Remaining uncertainty

The base model's pretraining and post-training corpora, teacher exposure, paraphrases, private benchmark tasks and hidden-test reuse remain unverified. Local byte hashes cannot resolve them. Previous evaluation and calibration exposed these panels to earlier analysis, so keep them for regression measurements. Preserve genuinely new evaluation material separately and exclude it from training, model selection, prompt tuning and threshold selection.

## SUMMARY

The protected files passed a second read-only check. Shared wording occurs throughout Blind48. The retention scan found no direct prompt overlap under the stated comparisons. Neither finding certifies a fresh holdout.
