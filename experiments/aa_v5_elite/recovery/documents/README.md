# B.3 document inputs

The [offline bridge](bridge.py) reconstructs paired tasks from [GDP.pdf](https://huggingface.co/datasets/Oitaaa/GDP.pdf/tree/7f7657830967e418091b010bc4ba0550a87d5e09) by Surge AI and [AA-Briefcase-Lite](https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite/tree/4dec557b47d43867a1648c0974db1d8208c8b677) by Artificial Analysis. The [manifest](manifest.json) records input integrity only. Model generation, artifact submission and grading have yet to run. Keep every item evaluation-only. Exclude the prompts, documents, grading data and their derivatives from training and checkpoint selection.

## Run offline

From this directory, with Python 3.11, PyArrow 25 and Poppler's `pdfinfo` available, run

```sh
sha256sum --check SHA256SUMS
/home/omen/ml3090/bin/python -B bridge.py
/home/omen/ml3090/bin/python -B -m unittest -v test_bridge
```

The script expects the local `~/.cache/huggingface/hub` snapshot layout. Use `--hub PATH` for another hub cache. It performs no download or model calls. Redirect stdout to a new manifest for a fresh inspection. Exit 2 indicates a blocked suite. Its API withholds all of that suite's model and grading inputs until verification succeeds.

The [manifest](manifest.json) pins each selected inventory as the SHA-256 of a sorted compact JSON object mapping relative paths to SHA-256 content hashes. GDP uses its README, the original Parquet index and the 30 PDF paths in Part A order. Briefcase uses the README, both JSONL indexes, and the complete `tasks`, `summary_docs`, `source_files`, `prompts` and `grader` trees. Model input hashes exclude host paths and include the logical mounts and content digests. The [integration tests](test_bridge.py) verify arm parity, every rubric ordinal, full instructions, source resolution, grader separation, and rejection of a missing or substituted PDF or Slack file.

## Consume in memory

```python
from bridge import model_triplets

inputs = model_triplets("gdp")  # or "briefcase"
for task_id, arms in inputs.items():
    assert arms["stock"] == arms["v1"] == arms["v3"]
```

Each packet carries `system`, `user`, `contract` and `attachments`. Each attachment carries a local `source`, a logical `target` and its `sha256`. Host paths and hashes are for the harness. Verify each digest again before access. Expose only the specified document or read-only mounts in a separate clean environment for each task and arm. Keep the full cache, grader and other arms inaccessible. Only after collecting outputs should the separate grader process call `grader_inputs(suite)[task_id]`. Do not send packets to the text queue or publish raw packets, outputs or grader data.

### GDP.pdf

The [original panel](../../receipts/modal_aa_part_a_v1_raw.json) fixes the first 30 task IDs in order. The [earlier audit](../audit/check_artifacts.json) identified bare prompts and incomplete rubrics. The bridge keeps the [Part A system instruction](../../modal_aa_public_part_a.py), the entire original question and an intact PDF for a no-tools document reader. Return a text answer. Verify page coverage and context capacity before inference. `pdfinfo` reads page metadata only. This check cannot certify rendering, OCR or model comprehension.

The [receipt](manifest.json) counts 1,536 pages by task. Positions 16 and 18 reference identical bytes with distinct tasks. Position 20 allows viewing and restricts copying. Respect document access restrictions. Preserve all 366 criterion texts in numeric order with type, severity, implicitness, subjectiveness and failure-mode fields, including original nulls. No prefix caps apply. The dataset card distinguishes the CC BY 4.0 metadata from third-party PDFs made available for non-commercial research and evaluation.

### Briefcase-Lite

The [receipt](manifest.json) covers all four public tasks. The bridge expands 67 source entries into 147 files per task, including the complete Slack directory. It fills the supplied system and submission templates with the scenario, week, task and exact output names. The chosen bindings are `finish`, `abandon_task_finish`, 500 turns and one bullet per filename. The runner must implement the tools, offline environment and file submission rules described by the templates.

Require actual files directly under `/home/user` for each submission. The required sets are a TeX file and single-page PDF, a workbook, a slide deck, and a video with subtitles. Reject prose substitutes. The input bridge does not execute commands, accept submissions or judge artifacts.

All 270 check-to-file references resolve against the mounts and original source graph. The optional traceability hints omit one reference for `W1-T3-P-01`. The check, formal rubric and source graph agree on the required file, which remains mounted. Keep the 55 binary checks separate from the 8 pairwise checks. The latter need head-to-head comparisons. This public example is outside the private AA-Briefcase leaderboard.

## SUMMARY

The cache supports 30 paired document-reading tasks and four paired file-producing tasks across stock, v1 and v3. The manifest establishes input readiness. Neither suite has a score from this bridge.
