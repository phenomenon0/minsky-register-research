#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cpu=/home/omen/.cache/halo-cpu-venv/bin/python
tokenizer=/home/omen/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52
artifact=/tmp/omm-gemma-recovery-20261218/train_only.pyz
/usr/bin/python3 -B - <<'PY'
from pathlib import Path
import hashlib
import package
import sys
import tempfile
import zipfile
import zlib
print("builder", sys.version.split()[0], zlib.ZLIB_RUNTIME_VERSION)
original = package.OUT
expected = "2cace4f68d68167e6c57b51d71f347973cfc66e1a240d6f8e552aa9dd71a4cf5"
if not original.exists():
    package.build()
assert hashlib.sha256(original.read_bytes()).hexdigest() == expected
with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
    package.OUT = Path(tmp) / "train_only.pyz"
    assert package.build().read_bytes() == original.read_bytes()
print("rebuild matches", expected)
with zipfile.ZipFile(original) as z:
    for name in z.namelist():
        print(hashlib.sha256(z.read(name)).hexdigest(), name)
PY
"$cpu" -B - <<'PY'
import sys
import importlib.metadata
print("test Python", sys.version.split()[0])
for lib in ["torch", "transformers", "peft", "accelerate", "safetensors", "numpy", "tokenizers"]:
    print(lib, importlib.metadata.version(lib))
PY
"$cpu" -B "$artifact" --check-data "$tokenizer"
"$cpu" -B test_recovery.py
