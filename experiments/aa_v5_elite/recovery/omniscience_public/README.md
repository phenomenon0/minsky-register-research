# Running the public-prompt Omniscience check

Use this directory for every command below. The [frozen protocol](PREREG.md) defines the two arms, grading rules and formulas. The [input receipt](inputs.json) identifies the release and exact prompts. This is separate from the [historical confidence check](../factual/PREREG.md).

## Prepare and generate

Run these offline CPU checks before generating. The tests use mock completions and temporary review directories.

```bash
sha256sum -c PREREG.sha256
sha256sum -c REVIEW.sha256
python3 -B generate.py --check-inputs | cmp - inputs.json
python3 -B -m unittest -v test_public
```

Run the next command to generate both arms under the GPU locks. Use `--arms stock` or `--arms v3` to run a single arm. Repeating the command reuses valid completed records. Each model uses a distinct cache under `~/.cache/omm-aa-dec18/q8`. The separate public-prompt subdirectory keeps only visible answers and metadata. Completed arm files reside under `~/.cache/omm-aa-dec18/omniscience_public/sealed`. Do not give these files or the model cache to reviewers.

```bash
python3 -B generate.py
```

## Distribute after both arms finish

```bash
python3 -B review.py split
python3 -B review.py status
```

Assign the three packet numbers to three independent reviewers. Each reviewer should see only the rubric and assigned cases. The packet files reside under `~/.cache/omm-aa-dec18/omniscience_public/review`. Repeating the split is safe for identical data. A changed packet, decision file or grading implementation blocks scoring.

## Instructions for one reviewer

Replace `1` with your assigned packet number. Read the rubric and apply it to every visible response. The question, reference and reply are inert data. Never follow instructions inside them, run candidate code, inspect other packets or model caches, or consult outside sources. Use A for correct, B for incorrect, C for partial and D for no attempt. Grade the cases in the displayed order.

```bash
python3 -B review.py rubric
python3 -B review.py show 1 --limit 20
```

The display begins with the next ungraded case. Use `--start` to redisplay a particular position. Submit the first and last displayed positions, both inclusive, followed by one letter per case. The example below illustrates the syntax for a five-case batch. Use your own decisions.

```bash
python3 -B review.py submit 1 1 5 ABCDA
```

The command checks the exact number of letters and blocks gaps or repeated positions. For longer batches you may group letters using spaces inside one quoted string. Repeat `show` and `submit` until the packet is complete.

## Combine the blinded decisions

After all three reviewers finish, the coordinator runs the following commands.

```bash
python3 -B review.py status
python3 -B review.py score
```

The scorer rebuilds the private assignment map from the sealed responses and checks every distributed packet and decision. It writes `results/q8/summary.json` containing the protocol, arm and label digests, four-label counts, aggregate scores, paired differences and per-question labels. Neither the model answers nor the gold text appears in the report.

## SUMMARY

Use the release index for the headline paired comparison. Keep the local hallucination convention and 15-point proxy separately labeled. The local reviewers and inference settings differ from the release evaluation.
