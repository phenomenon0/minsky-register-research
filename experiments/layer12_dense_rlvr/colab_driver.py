#!/usr/bin/env python3
"""colab_driver.py — Runs inside Google Colab Ultra A100-80GB / H100 VM.

Executes:
  --mode gate0   : Layer 1 Dense Qwen/Qwen3.5-9B E2E FP32/FP16/Q8_0/HYBRID_Q8 + Segment-LogProb parity
  --mode gate1   : Stage-1 Segment-Exact SFT LoRA + 30-step Online Segment-Tree GRPO smoke + Eval
  --mode full    : Full Online Segment-Tree GRPO + Head-to-Head Eval (Flat Unb vs Flat Cap vs Minsky)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

WORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR))

from gate0_dense_parity import run_gate0_suite


def load_hf_model_and_tokenizer(model_id: str, dtype_str: str = "bfloat16"):
    print(
        f"[env] torch={torch.__version__} cuda={torch.version.cuda} "
        f"transformers={transformers.__version__} gpu={torch.cuda.get_device_name(0)}",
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
        dtype=dtype,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gate0", "gate1", "full"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--dataset", default="/content/minsky_l12/layer2a_bundle_v1.json")
    ap.add_argument("--run-dir", default="/content/minsky_runs")
    ap.add_argument("--config-json", default="{}")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config_json)

    if args.mode == "gate0":
        model, tok = load_hf_model_and_tokenizer(args.model, dtype_str=args.dtype)
        slug = args.model.replace("/", "__").lower()
        out_path = run_dir / f"gate0_{slug}_{args.dtype}.json"
        receipt = run_gate0_suite(model, tok, model_id=args.model, out_path=out_path)
        print(f"\n[GATE0 SAVED] {out_path}", flush=True)
        print(json.dumps(receipt["verdict"], indent=2), flush=True)
    else:
        from train_layer2a import run_layer2a_pipeline

        payload = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        receipt = run_layer2a_pipeline(
            model_id=args.model,
            stage=args.mode,
            dataset_payload=payload,
            config=cfg,
            run_dir=run_dir / f"{args.mode}_run",
            loader_fn=load_hf_model_and_tokenizer,
        )
        out_path = run_dir / f"layer2a_{args.mode}_receipt.json"
        out_path.write_text(json.dumps(receipt, indent=2))
        print(f"\n[LAYER2A {args.mode.upper()} SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
