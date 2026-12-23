# Qwen execution recovery — paired terminal jobs

Frozen 2026-12-18, before model inference on these pairs. This diagnostic is evaluation only. Do not train on its items or select a checkpoint, prompt or routing policy from its results.

## Design

The [source panel](file:///mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/blind_panel.json) contains 16 terminal jobs. The [original generator](../../build_e_exec_recover_minsky.py) chose the experiment by index modulo six and job status by parity. Each path therefore predicted the action. That shortcut was known before this diagnostic.

The [paired panel](panel.json) preserves every original prompt verbatim and changes the observed state once per job. Both prompts share the task, ID, path, units, noisy log and instructions. The completion shows a finished job and its CSV. The running state shows a partial file with no final CSV. The historical generator's offset 5371 reproduces each job ID and all 27 displayed log lines in each prompt. Replay uses those same random draws to populate the counterfactual CSV independently of the stored mean. Only [prompts.json](prompts.json) goes to generation. Pass only the prompt string to the model, in a fresh conversation for each row.

## Scoring

Use the parent run's frozen checkpoint, prompt, generation budget and retry policy identically for both states. Record those settings with the output. The primary outcome counts jobs with **both deliverables correct** out of 16. Report original-only, changed-only and neither, with secondary counts for correct actions in both states and correct individual responses out of 32. Missing completions count as failures if explicitly recorded as empty strings. Reject incomplete or duplicate ID sets. Never copy a result between states.

The [grader](state_pairs.py) requires one closed reasoning section and one visible final `FINAL_ACTION` JSON object with unique keys. POLL must identify the correct job. SUBMIT must supply the exact path, units and a finite JSON number within the historical [0.1% relative tolerance](../../isolated_sandbox_and_graders.py) of the mean recomputed from the four displayed rows. Only the requested fields are permitted. Per the [elpis margins](file:///home/omen/lab/fabric/runs/wave-best/RULES-BETTER/ELPIS-MARGINS.md), this tolerance is task specific. No new model promotion threshold is set.

The [path-only control](path_control.json) uses the [v3 input](file:///mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/e_exec_recover_v3_pure_baseten.json) after the historical family split and before length filtering. It predicts the action alone. This sanity check was run during panel construction. Verify the frozen files with `sha256sum -c PREREG.sha256` and reproduce the panel and control with `python3 -B state_pairs.py`. Score a JSON object mapping each family ID to raw completion text with `python3 -B state_pairs.py --predictions outputs.json`.

## SUMMARY

These are 16 related pairs from six templates. The model can use explicit status and file evidence. The exercise covers sensitivity to those cues. It cannot establish actual shell execution, generalization to unseen workflows or an official Artificial Analysis score. Keep its results separate from the historical benchmark.
