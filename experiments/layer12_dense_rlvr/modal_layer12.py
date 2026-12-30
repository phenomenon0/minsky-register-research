#!/usr/bin/env python3
"""modal_layer12.py — Modal 1x H200 runner for Minsky Layer 1 (Gate 0) & Layer 2a (SFT + Segment-GRPO).

Reuses the pre-cached Hopper image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`)
and persistent Modal Volumes (`halo-hf-cache` + `minsky-layer12-runs`) so weights and
receipts survive across runs with zero redundant downloads.

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 /home/omen/.cache/halo-cpu-venv/bin/modal run \
      experiments/layer12_dense_rlvr/modal_layer12.py --mode gate0 --model Qwen/Qwen3.5-9B
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import modal

APP_NAME = "minsky-layer12-dense-rlvr"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HF_CACHE_DIR = "/root/.cache/huggingface"
RUNS_DIR = "/runs"
REMOTE_APP_DIR = "/app/layer12"

EXP_DIR = Path(__file__).resolve().parent
HALO_ENV = Path("/home/omen/halo-competition/.env.local")


def _load_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


_LOCAL_ENV = _load_env_file(HALO_ENV)
_HF_SECRET = modal.Secret.from_dict({"HF_TOKEN": _LOCAL_ENV.get("HF_TOKEN", os.environ.get("HF_TOKEN", ""))})

HF_VOLUME = modal.Volume.from_name("halo-hf-cache", create_if_missing=True)
RUNS_VOLUME = modal.Volume.from_name("minsky-layer12-runs", create_if_missing=True)

app = modal.App(APP_NAME)

_COMMON_ENV = {
    "HF_HOME": HF_CACHE_DIR,
    "HF_HUB_CACHE": f"{HF_CACHE_DIR}/hub",
    "HF_DATASETS_CACHE": f"{HF_CACHE_DIR}/datasets",
    "HF_HUB_ENABLE_HF_TRANSFER": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
}


def _build_image() -> modal.Image:
    return (
        modal.Image.from_registry(HALO_IMAGE)
        .entrypoint([])
        .env(_COMMON_ENV)
        .add_local_dir(
            str(EXP_DIR),
            REMOTE_APP_DIR,
            ignore=["receipts/*", "__pycache__/*", "*.pyc", "data/*"],
        )
    )


hopper_image = _build_image()


def _load_hf_model_and_tokenizer(model_id: str, dtype_str: str = "bfloat16"):
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    print(
        f"[env] torch={torch.__version__} transformers={transformers.__version__} "
        f"gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_str]
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    if type(cfg) in AutoModelForImageTextToText._model_mapping:
        model_cls = AutoModelForImageTextToText
    else:
        model_cls = AutoModelForCausalLM
    print(f"[load] model_id={model_id} cls={model_cls.__name__} dtype={dtype}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or "<|endoftext|>"

    model = model_cls.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    return model, tok


@app.function(
    image=hopper_image,
    gpu="H200",
    cpu=8.0,
    memory=(65536, 131072),
    volumes={HF_CACHE_DIR: HF_VOLUME, RUNS_DIR: RUNS_VOLUME},
    secrets=[_HF_SECRET],
    timeout=3600,
)
def remote_gate0(model_id: str = "Qwen/Qwen3.5-9B", dtype_str: str = "bfloat16") -> dict[str, Any]:
    sys.path.insert(0, REMOTE_APP_DIR)
    from gate0_dense_parity import run_gate0_suite

    model, tok = _load_hf_model_and_tokenizer(model_id, dtype_str=dtype_str)
    slug = model_id.replace("/", "__").lower()
    out_path = Path(RUNS_DIR) / f"gate0_{slug}_{dtype_str}.json"
    receipt = run_gate0_suite(model, tok, model_id=model_id, out_path=out_path)
    HF_VOLUME.commit()
    RUNS_VOLUME.commit()
    return receipt


@app.function(
    image=hopper_image,
    gpu="H200",
    cpu=8.0,
    memory=(65536, 131072),
    volumes={HF_CACHE_DIR: HF_VOLUME, RUNS_DIR: RUNS_VOLUME},
    secrets=[_HF_SECRET],
    timeout=14400,
)
def remote_train_layer2a(
    run_name: str,
    model_id: str,
    stage: str,
    dataset_payload: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    sys.path.insert(0, REMOTE_APP_DIR)
    from train_layer2a import run_layer2a_pipeline

    run_dir = Path(RUNS_DIR) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    receipt = run_layer2a_pipeline(
        model_id=model_id,
        stage=stage,
        dataset_payload=dataset_payload,
        config=config,
        run_dir=run_dir,
        loader_fn=_load_hf_model_and_tokenizer,
    )
    HF_VOLUME.commit()
    RUNS_VOLUME.commit()
    return receipt


@app.local_entrypoint()
def main(
    mode: str = "gate0",
    model: str = "Qwen/Qwen3.5-9B",
    dtype: str = "bfloat16",
    run_name: str = "qwen35_9b_layer2a_v1",
    stage: str = "gate1",
    dataset_json: str = "",
    config_json: str = "{}",
):
    receipts_dir = EXP_DIR / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    if mode == "gate0":
        receipt = remote_gate0.remote(model_id=model, dtype_str=dtype)
        slug = model.replace("/", "__").lower()
        local_out = receipts_dir / f"gate0_{slug}_{dtype}.json"
        local_out.write_text(json.dumps(receipt, indent=2))
        print(f"\n[SAVED] {local_out}")
        print(json.dumps(receipt["verdict"], indent=2))
    elif mode == "layer2a":
        if not dataset_json or not Path(dataset_json).exists():
            raise SystemExit(f"Missing --dataset-json: {dataset_json}")
        payload = json.loads(Path(dataset_json).read_text(encoding="utf-8"))
        cfg = json.loads(config_json)
        receipt = remote_train_layer2a.remote(
            run_name=run_name,
            model_id=model,
            stage=stage,
            dataset_payload=payload,
            config=cfg,
        )
        local_out = receipts_dir / f"{run_name}_{stage}_receipt.json"
        local_out.write_text(json.dumps(receipt, indent=2))
        print(f"\n[SAVED] {local_out}")
        print(json.dumps(receipt.get("summary", receipt.get("verdict", {})), indent=2))
    else:
        raise SystemExit(f"Unknown --mode: {mode}")
