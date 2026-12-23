# Practice-only action labels

This is a prospective CPU check for one narrow parcel-routing tool schema. It reads no training set, benchmark item, response cache or evaluation result. The [three invented cases](fixtures.py) are unit fixtures only. Never export them as a shard. No model training or scoring is included.

## Verify offline

From this directory run the following using the installed Python tokenizer environment and the local llama.cpp GGUF reader.

```bash
set -eo pipefail
sha256sum --check SHA256SUMS
env PYTHONPATH="$HOME/llama-d1-src/gguf-py" CUDA_VISIBLE_DEVICES='' \
  TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 \
  /home/omen/ml3090/bin/python -B test_contract.py | cmp - tokenizer_receipt.json
```

The [loader](local_tokenizer.py) restores configured added tokens from `/mnt/storage/models/qwen35-9b-base`. It reads only metadata from the read-only memory map of `~/.cache/omm-aa-dec18/Qwen3.5-9B-Q8_0.gguf`. It checks 248,077 named token IDs, padded entries and 247,587 BPE merges, verifies the instruction EOS ID 248046 and pins the instruction chat template. [Counts and hashes](tokenizer_receipt.json) identify the tested tokenizer. No weight tensors are evaluated.

## Admission and masking

The application binds a trusted independent replay function to the [contract](contract.py) before accepting proposals. Replay receives only the immutable prior context. In the fixture domain a separate registry fixes parcel identity and destination. Replay verifies the request, checks every observation against the world transition, forbids actions after delivery, and derives the next action. A proposed action must exactly match. A teacher's assertion of success, a confidence number, or a row-supplied verifier cannot authorize an example.

Only a typed tool call or literal `STOP` is representable. The checker renders the complete conversation and generation prefix separately using the Qwen3.5 instruction template with thinking explicitly off. It requires the tokenized whole turn to equal the prefix, the independent action encoding and one end token. Any boundary disagreement or overlength record is rejected whole. Tokenizer truncation and padding must be disabled. The training caller must supply the real maximum length.

For a causal language model that shifts labels internally, `labels` keeps the final visible action IDs at their original positions. All other positions are `-100`, including role markers, empty thinking tags, prior assistant calls, failed actions, user instructions, observations and trailing EOS. Tool-call markup belongs to the action. A tool result never does. With EOS masked this check provides no supervision for termination after the action. The serving layer must enforce one complete action per turn.

| [Fixture](test_contract.py) | Input tokens | Tokens with loss | Verified next step |
|---|---:|---:|---|
| Initial request | 425 | 28 | Inspect the parcel |
| Confirmed delivery | 509 | 1 | STOP |
| Rejected route | 548 | 41 | Route to the verified chute |

The [tests](test_contract.py) compare the active span with independently written expected strings. They reject a forged tool result, wrong action, unknown source, premature stop, commentary, control-tag injection, invalid argument types and an input one token over capacity. They also reject preconfigured tokenizer truncation.

## Before collecting any practice data

Use a separate practice source with documented provenance and an independent verifier for each real action schema. A namespace string cannot prove provenance. The application must own the verifier and its source of truth. This fixture registry is deliberately too small to validate any real examples. For ambiguous states, untrusted observations, invalid actions or incomplete evidence, withhold the label. Compare task families and templates against protected holdouts before admission, keep all evaluation materials outside collection and selection, and audit the final collator's shifted labels and padding. In particular, verify that the collator preserves the supplied mask. Do not let a generic language-model collator reconstruct labels from every input token.

## SUMMARY

The CPU checks verify action-only loss boundaries and independent replay on invented fixtures. They establish no training benefit and authorize no production data.
