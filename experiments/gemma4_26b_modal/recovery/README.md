# Gemma 4 26B training recovery, 2026-12-18

The [partial Modal receipt](../receipts/modal_b200_step2_partial_baseline_receipt.json)
records a timeout during the second epoch, before the adapter was committed.
The [old Colab runner](../colab_26b_killgate.py) writes optimizer and bias state
at epoch boundaries but never reads that file. Its saved best adapter can differ
from the current optimizer iterate. A fresh run starts from the pinned base.
Only checkpoints produced by this training package can continue it.

## Build and verify on the Omen machine

From this directory, use the system Python for the archive and the offline CPU
environment for checks. Build outputs go to scratch.

```sh
/usr/bin/python3 -B package.py
bash verify_local.sh
sha256sum -c SHA256SUMS
```

Upload only `/tmp/omm-gemma-recovery-20261218/train_only.pyz`. Its SHA-256 is
`2cace4f68d68167e6c57b51d71f347973cfc66e1a240d6f8e552aa9dd71a4cf5`.
The [verification log](verification.txt) records a byte-identical rebuild with
Python 3.14.2 and zlib-ng 1.3.1, individual archive member hashes, the tokenizer
check and the CPU mock tests. DEFLATE bytes can differ across zlib builds.
Keep this exact archive for continuations. [package.py](package.py) verifies
source hashes against local files, extracts the training helpers and excludes
the benchmark panels, graders, live decoders and legacy launch code.

## Standalone Colab launch

Use a single BF16-capable GPU. The historical runner targets H100 80 GB or G4
96 GB and the [Modal receipt](../receipts/modal_b200_step2_partial_baseline_receipt.json)
records 51.61 GB allocated at load on B200. Allow room for the base in the
Hugging Face cache and for checkpoints. The normal output estimate is 5.3 GB
before filesystem overhead from 74,342,400 FP32 LoRA parameters, two AdamW
moments, four checkpoints of which three include the best snapshot, the final
PEFT adapter, and three 16-bit weight exports. Extra pauses consume additional
space. This is a storage estimate derived from [train_only.py](train_only.py).

Use Python 3.11+ and a CUDA PyTorch build compatible with the device. Keep the
runtime's functioning CUDA build. The offline tests used CPU PyTorch 2.15.0.
A matching Python dependency set for a clean Colab runtime is shown below.
A pre-existing Hugging Face login with access to the pinned model or a complete
cached snapshot is required. Keep credentials outside this archive and logs.

```sh
python -m pip install "transformers==5.24.1" "peft==0.22.0" "accelerate==1.16.0" "safetensors==0.8.0" "numpy==2.4.6" "tokenizers==0.23.1"
printf '%s  %s\n' 2cace4f68d68167e6c57b51d71f347973cfc66e1a240d6f8e552aa9dd71a4cf5 /content/train_only.pyz | sha256sum -c -
python -B /content/train_only.pyz --out-dir /content/drive/MyDrive/omm/gemma-run-01
```

Use a mounted persistent output path. The example assumes Google Drive is
already mounted. Each invocation requires a fresh empty directory. Local
`/content` storage is ephemeral. When using local scratch, download and check
each completed checkpoint while the runtime is still available. The runner
does no external backup. A file rename cannot guarantee a cloud sync.

## Resume

`[CHECKPOINT]` prints the file name, size, step and SHA-256 after writing a
temporary file, flushing, syncing, renaming it and publishing its JSON sidecar.
Save the original stdout digest independently. Ignore incomplete files.
Use only a checkpoint from your own trusted run. A sidecar shipped with an
unknown file does not authenticate its origin. Set `TRUSTED_SHA256` to the
digest retained from the original trusted log for the exact file, then run

```sh
python -B /content/train_only.pyz \
  --out-dir /content/drive/MyDrive/omm/gemma-run-02 \
  --resume /content/drive/MyDrive/omm/gemma-run-01/step-0085.pt \
  --resume-sha256 "${TRUSTED_SHA256:?supply the trusted digest}"
```

The package checks the digest before CPU loading with `weights_only=True`.
Resume requires the same archive, model revision, hardware name, Python and
library versions, CUDA build, tensorized dataset, family schedule, expert
implementation and frozen component hashes. The optimizer cursor identifies
the next batch and the original step-based warmup and cosine learning rate.
Each snapshot contains the current LoRA and router bias, AdamW moments, the
best adapter and bias when available, validation history, epoch totals and
Python, NumPy, torch CPU and CUDA RNG states. The checkpoint after the final
update can regenerate the export after an interruption. Exact CPU mock replay
does not establish bitwise deterministic CUDA training.

## Training inputs and outputs

- The base is `google/gemma-4-26B-A4B-it` at
  `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The
  [dataset manifest](../data/dataset_manifest.json) pins the segmented training
  JSON to `6e0b547b919874e0f7909fcacbc2855ea217ff754048014344408c2df6806b2b`.
- [Offline checks](verification.txt) verified token and supervision counts for
  all 754 examples and the original seeded family split. The 679 training
  examples, 75 validation examples, eight-example accumulation and two epoch
  shuffles yield 170 optimizer updates. Step 42 is a recovery point. Steps 85,
  127 and 170 validate and checkpoint. The lowest unrounded validation CE wins,
  with earlier ties retained. `--stop-after N` adds a checkpoint and pauses at
  absolute optimizer step N.
- `provenance.json` records the configuration, source identity, token and
  schedule digests, expert probe and parent digest. The original expert probe
  uses fixed inputs and forward/backward tests. Training computes masked loss
  and validation CE. No generated code is executed.
- `training_receipt.json` is published only after rechecking frozen experts and
  global key normalization, comparing adapter-disabled logits on a fixed probe,
  and exporting the selected adapter. It contains training history and file
  hashes for `peft_adapter/` and `eureka_flat/`, including the native G4LA file.
  Keep the printed receipt digest independently. A partial export is incomplete
  without the receipt.

## SUMMARY

[Six offline CPU tests](verification.txt) passed, including five interruption
points, a corrupted digest, incompatible checkpoint metadata, and a tiny
random-weight BF16 Gemma forward/backward and export. The log includes a
warning about an unused optional CPU 4-bit kernel and a Transformers deprecation
warning. No full-size weights, GPU training, blind evaluation or retention
tests were run as part of this local verification.
