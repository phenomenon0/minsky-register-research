"""Offline Qwen3.5-9B BF16 generation worker. Grading stays on the client.

Run one arm at a time with python -u remote_worker.py --arm stock --root /content/omm
Publish requests by renaming a completed file to request_<id>.json. Each unique
id has one response_<id>.json. The digest is over the original request bytes.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time

ADAPTER_SHA256 = {
    "v1": "2fadaca9380ead3c97d643237df319db4e9482f90b49deb3c0edc58d4a2d4145",
    "v3": "5d5ffc5024a72ac6b978e801e628fe5cfc64171272a4a68ce734f014d67f2dd6",
}
MODEL_ID = "Qwen/Qwen3.5-9B"
CONTEXT = 16384
IDLE_SECONDS = 900


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def publish(path, data):
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(payload)
    os.replace(temp.name, path)


def unpack_adapter(root, arm, directory):
    archive = root / f"adapter_E_exec_recover_{arm}.tar.gz"
    if file_sha256(archive) != ADAPTER_SHA256[arm]:
        raise ValueError(f"Unexpected archive SHA-256 for {arm}")
    directory.mkdir()
    names = {"adapter_E_exec_recover/" + name: directory / name for name in
             ("adapter_model.safetensors", "adapter_config.json")}
    with tarfile.open(archive, mode="r|gz") as tf:
        for member in tf:
            if member.name in names:
                if not member.isfile():
                    raise ValueError(f"Invalid member type for {member.name}")
                with tf.extractfile(member) as src, names[member.name].open("xb") as dst:
                    shutil.copyfileobj(src, dst, 2**20)
    if not all(p.is_file() for p in names.values()):
        raise ValueError("Incomplete adapter")
    config = json.loads((directory / "adapter_config.json").read_bytes())
    if (config.get("base_model_name_or_path"), config.get("r"), config.get("lora_alpha")) != (MODEL_ID, 64, 128):
        raise ValueError("Unexpected adapter model or LoRA configuration")


def merge(base, directory, tokenizer):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        str(base), dtype=torch.bfloat16, device_map="cuda", local_files_only=True
    )
    adapter = PeftModel.from_pretrained(
        model, str(directory / "adapter"), is_trainable=False, local_files_only=True
    )
    merged = adapter.merge_and_unload()
    output = directory / "merged"
    merged.save_pretrained(str(output), safe_serialization=True)
    tokenizer.save_pretrained(str(output))
    del adapter, merged, model
    gc.collect()
    torch.cuda.empty_cache()
    return output


def initialize(root, arm, directory):
    os.environ.update(HF_HUB_OFFLINE="1", VLLM_WORKER_MULTIPROC_METHOD="spawn",
                      TOKENIZERS_PARALLELISM="false", VLLM_NO_USAGE_STATS="1")
    if arm != "stock":
        unpack_adapter(root, arm, directory / "adapter")

    import torch
    import transformers
    import vllm

    base = root / "model"
    config = json.loads((base / "config.json").read_bytes())
    text = config.get("text_config", {})
    if (config.get("model_type"), text.get("hidden_size"), text.get("num_hidden_layers")) != ("qwen3_5", 4096, 32):
        raise ValueError("Expected a Qwen3.5-9B model snapshot")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU support is required")
    tok = transformers.AutoTokenizer.from_pretrained(str(base), local_files_only=True)
    if tok.eos_token_id != 248046 or not tok.chat_template:
        raise ValueError("Expected the Qwen3.5 instruction tokenizer and chat template")
    path = base if arm == "stock" else merge(base, directory, tok)
    # Limit concurrent sequences and chunked prefill on prepaid 24 GB L4s.
    small = torch.cuda.get_device_properties(0).total_memory < 30 * 2**30
    settings = (dict(gpu_memory_utilization=0.955, max_num_seqs=8, max_num_batched_tokens=1024,
                     enable_prefix_caching=False, enforce_eager=True)
                if small else dict(gpu_memory_utilization=0.90))
    engine = vllm.LLM(
        model=str(path), dtype="bfloat16", max_model_len=CONTEXT, **settings,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    metadata = {
        "arm": arm, "model": MODEL_ID, "dtype": "bfloat16", "max_model_len": CONTEXT,
        "adapter_sha256": ADAPTER_SHA256.get(arm), "merged": arm != "stock",
        "model_config_sha256": file_sha256(base / "config.json"),
        "worker_sha256": file_sha256(Path(__file__)),
        "gpu": torch.cuda.get_device_name(), "vllm": vllm.__version__, "engine_settings": settings,
        "torch": torch.__version__, "transformers": transformers.__version__,
    }
    return engine, tok, metadata


def batch(engine, prompts, cap, temp=0.0, seed=None):
    from vllm import SamplingParams

    # Retain control tokens so visible-only grading can require a closing tag.
    params = SamplingParams(temperature=temp, top_p=0.95 if temp else 1.0,
                            max_tokens=cap, n=1, seed=seed, skip_special_tokens=False)
    rows = engine.generate(prompts, params, use_tqdm=False)
    if len(rows) != len(prompts) or any(len(row.outputs) != 1 for row in rows):
        raise ValueError("Incomplete generation batch")
    results = []
    for row in rows:
        sample = row.outputs[0]
        if sample.finish_reason not in ("stop", "length"):
            raise RuntimeError(f"Unexpected finish reason {sample.finish_reason!r}")
        results.append([sample.text, len(sample.token_ids)])
    return results


def generate(engine, tokenizer, request):
    queries = request["queries"]
    maximum, reserve = request["max_tokens"], request["rf_toks"]
    temp, seed = request["temp"], request["seed"]
    if not isinstance(queries, list) or not queries:
        raise ValueError("Expected a nonempty list of queries")
    if any(type(x) is not int for x in (maximum, reserve, seed)) or not 0 <= reserve < maximum <= CONTEXT:
        raise ValueError("Invalid token budget or seed")
    if type(temp) not in (int, float) or not math.isfinite(temp) or temp < 0:
        raise ValueError("Invalid temperature")
    prompts = []
    for pair in queries:
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(s, str) for s in pair):
            raise ValueError("Expected [system, user] query pairs")
        messages = [{"role": "system", "content": pair[0]}, {"role": "user", "content": pair[1]}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        if not prompt.rstrip().endswith("<think>"):
            raise ValueError("Qwen thinking mode is disabled")
        prompts.append(prompt)

    results = batch(engine, prompts, maximum - reserve, temp, seed)
    forced = []
    if reserve:
        for i, (text, _) in enumerate(results):
            if "</think>" in text:
                continue
            suffix = "\n</think>\n"
            if queries[i][0].startswith("You are E_stem,"):
                suffix += "FINAL_ANSWER: "
            # A terminal EOS must not end the prefix sent back for finalization.
            prefix = text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
            forced.append((i, prefix + suffix))
    if forced:
        endings = batch(engine, [prompts[i] + prefix for i, prefix in forced], reserve)
        for (i, prefix), (answer, count) in zip(forced, endings):
            results[i] = [prefix + answer, results[i][1] + count]
    return results, [i for i, _ in forced]


def serve(root, arm):
    ready = root / f"ready_{arm}.json"
    error = root / f"error_{arm}.json"
    stop = root / f"STOP_{arm}"
    ready.unlink(missing_ok=True)
    error.unlink(missing_ok=True)
    current = None
    try:
        if stop.exists():
            return
        with tempfile.TemporaryDirectory(prefix=f"merge_{arm}_", dir=root) as scratch:
            engine, tok, metadata = initialize(root, arm, Path(scratch))
            publish(ready, metadata)
            print(f"Ready: {arm}", flush=True)
            idle_start = time.monotonic()
            while time.monotonic() - idle_start < IDLE_SECONDS and not stop.exists():
                for path in sorted(root.glob("request_*.json")):
                    if stop.exists():
                        return
                    out = path.with_name("response_" + path.name[len("request_"):])
                    if out.exists():
                        continue
                    current = path.name
                    raw = path.read_bytes()
                    req = json.loads(raw)
                    if req["arm"] != arm:
                        continue
                    start = time.monotonic()
                    outputs, forced = generate(engine, tok, req)
                    publish(out, {"arm": arm, "outputs": outputs, "wall_s": time.monotonic() - start,
                                  "request_sha256": hashlib.sha256(raw).hexdigest(),
                                  "metadata": {**metadata, "forced_indices": forced}})
                    print(f"Completed {path.name} ({len(outputs)} queries)", flush=True)
                    current = None
                    idle_start = time.monotonic()
                time.sleep(0.5)
    except Exception as exc:
        publish(error, {"arm": arm, "request": current, "type": type(exc).__name__, "error": str(exc)[:1000]})
        raise
    finally:
        ready.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("stock", *ADAPTER_SHA256), required=True)
    parser.add_argument("--root", type=Path, default=Path("/content/omm"))
    args = parser.parse_args()
    serve(args.root.resolve(), args.arm)
