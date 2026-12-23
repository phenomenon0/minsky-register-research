"""Gemma 4 26B training-only recovery. Run the zipapp built by package.py."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
TRAIN_SHA = "6e0b547b919874e0f7909fcacbc2855ea217ff754048014344408c2df6806b2b"
SEED = 20261218
ACCUM = 8
LRS = (3e-5, 3e-4)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def publish_json(path, payload):
    tmp = path.with_suffix(".json.partial")
    with tmp.open("w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load_trusted(path, trusted_sha256):
    # The caller must retain the digest from a prior trusted run independently.
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == trusted_sha256, "Checkpoint SHA mismatch")
        f.seek(0)
        return torch.load(f, map_location="cpu", weights_only=True)


def capture_rng(cuda):
    np_state = np.random.get_state()
    return {
        "python": random.getstate(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if cuda else None,
        "numpy": (np_state[0], np_state[1].tolist(), *np_state[2:]),
    }


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def snapshot(params):
    return {name: t.detach().to("cpu", copy=True) for name, t in params.items()}


def check_tensors(params, values):
    require(list(params) == list(values), "Parameter name/order mismatch")
    for name, p in params.items():
        saved = values[name]
        require(p.shape == saved.shape and p.dtype == saved.dtype, f"Incompatible tensor {name}")
        require(bool(torch.isfinite(saved).all()), f"Nonfinite tensor {name}")


@torch.no_grad()
def restore(params, values):
    check_tensors(params, values)
    for name, p in params.items():
        p.copy_(values[name])


def checkpoint(out, context, params, opt, progress, best):
    step = progress["step"]
    path = out / f"step-{step:04d}.pt"
    tmp = path.with_suffix(".pt.partial")
    payload = {
        "context": context, "progress": progress, "current": snapshot(params),
        "best": best, "optimizer": opt.state_dict(),
        "rng": capture_rng(next(iter(params.values())).is_cuda),
    }
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    record = {"step": step, "file": path.name, "bytes": path.stat().st_size,
              "sha256": digest(path), "best_step": progress["best_step"]}
    publish_json(path.with_suffix(".json"), record)
    print("[CHECKPOINT]", json.dumps(record), flush=True)


def make_batches(rows):
    """Recreate both original epoch shuffles, including the family-split RNG draw."""
    rng = random.Random(SEED)
    families = sorted({r["family_id"] for r in rows})
    rng.shuffle(families)
    val = set(families[:max(30, len(families) // 10)])
    valid = [i for i, r in enumerate(rows) if r["family_id"] in val]
    train = [i for i, r in enumerate(rows) if r["family_id"] not in val]
    batches = []
    for _ in range(2):
        rng.shuffle(train)
        batches.extend(train[i:i + ACCUM] for i in range(0, len(train), ACCUM))
    return batches, valid


def fit(out, context, params, batches, loss, validate, *, resume=None, stop_after=None):
    """Resume only at optimizer boundaries. The learning-rate schedule is a pure function of step."""
    total = len(batches)
    per_epoch = total // 2
    mid = sum(map(len, batches[:per_epoch])) // 2 // ACCUM
    events = {per_epoch: "ep1.0", per_epoch + mid: "ep1.5", total: "ep2.0"}
    values = list(params.values())
    require(list(params)[-1] == "router_bias.u", "Missing router bias")
    opt = torch.optim.AdamW([
        {"params": values[:-1], "lr": LRS[0], "weight_decay": 0.01},
        {"params": values[-1:], "lr": LRS[1], "weight_decay": 0.0},
    ])
    if resume is None:
        progress = dict(step=0, best_step=None, best_ce=None, ce_sum=0., kl_sum=0.,
                        history=[{"checkpoint": "ep0.0", **validate()}])
        best = None
    else:
        require(resume["context"] == context, "Incompatible training configuration, source or runtime")
        progress = resume["progress"]
        require(0 < progress["step"] <= total, "Invalid optimizer cursor")
        best = resume["best"]
        seen = [s for s in events if s <= progress["step"]]
        require([r["checkpoint"] for r in progress["history"]] == ["ep0.0"] + [events[s] for s in seen],
                "Invalid validation history")
        require((best is not None) == bool(seen), "Incomplete best checkpoint")
        if seen:
            check_tensors(params, best)
            scores = {s: row["val_ce"] for s, row in zip(seen, progress["history"][1:])}
            require(progress["best_step"] == min(scores, key=scores.get)
                    and progress["best_ce"] == min(scores.values()), "Inconsistent best validation")
        restore(params, resume["current"])
        opt.load_state_dict(resume["optimizer"])
        for p in values:
            state = opt.state[p]
            require(int(state["step"]) == progress["step"], "AdamW step mismatch")
            for key in ("exp_avg", "exp_avg_sq"):
                require(state[key].shape == p.shape, "AdamW moment shape mismatch")
        restore_rng(resume["rng"])
    if stop_after is not None:
        require(progress["step"] < stop_after <= total, "Invalid --stop-after")
    start = time.monotonic()
    for i in range(progress["step"], total):
        if i % per_epoch == 0:
            progress.update(ce_sum=0., kl_sum=0.)
        batch = batches[i]
        opt.zero_grad(set_to_none=True)
        for idx in batch:
            objective, ce, kl = loss(idx)
            (objective / len(batch)).backward()
            progress["ce_sum"] += ce
            progress["kl_sum"] += kl
            del objective
        step = i + 1
        frac = step / total
        mult = max(0.1, frac / 0.1 if frac < 0.1 else 0.5 * (1 + math.cos(math.pi * (frac - 0.1) / 0.9)))
        for group, lr in zip(opt.param_groups, LRS):
            group["lr"] = mult * lr
        require(all(v.grad is not None for v in values), "A trainable parameter received no gradient")
        torch.nn.utils.clip_grad_norm_(values, 1.0, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        progress["step"] = step
        if step == 1 or step % 5 == 0:
            print(f"[SFT] step={step}/{total} elapsed={time.monotonic() - start:.1f}s", flush=True)
        if step in events:
            n = sum(map(len, batches[(i // per_epoch) * per_epoch:step]))
            row = dict(checkpoint=events[step], train_ce=progress["ce_sum"] / n,
                       train_kl=progress["kl_sum"] / n, **validate())
            print("[VALIDATION]", json.dumps(row, allow_nan=False), flush=True)
            progress["history"].append(row)
            if progress["best_ce"] is None or row["val_ce"] < progress["best_ce"]:
                best = snapshot(params)
                progress.update(best_step=step, best_ce=row["val_ce"])
        if step == mid or step in events or step == stop_after:
            checkpoint(out, context, params, opt, progress, best)
        if step == stop_after:
            break
    return progress, best


def read_training(archive, tokenizer):
    import training_helpers as h

    with zipfile.ZipFile(archive) as z:
        data = z.read("train.json")
    require(hashlib.sha256(data).hexdigest() == TRAIN_SHA, "Unexpected data bytes")
    rows = json.loads(data)
    batches, valid = make_batches(rows)
    require(len(rows) == 754 and len(valid) == 75 and len(batches) == 170, "Unexpected family split")
    tensors = []
    for row in rows:
        ex = h.encode_segmented_example(tokenizer, row["segments"], max_seq=4096)
        require(ex and all(ex[k] == row[k] for k in ("n_total_toks", "n_sup_toks")),
                f"Tokenizer or mask changed for {row['family_id']}")
        tensors.append(tuple(torch.tensor([ex[k]], dtype=torch.long) for k in ("input_ids", "labels")))
    return tensors, batches, valid


def tensor_digest(tensors):
    sha = hashlib.sha256()
    for pair in tensors:
        for tensor in pair:
            sha.update(tensor.numel().to_bytes(8, "little"))
            sha.update(tensor.numpy().tobytes())
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--stop-after", type=int, help="Pause after this absolute optimizer step")
    parser.add_argument("--check-data", type=Path, help="Check offline against a local tokenizer and exit")
    args = parser.parse_args()
    require(not sys.flags.optimize, "Do not suppress helper assertions")
    require(bool(args.resume) == bool(args.resume_sha256), "Resume needs a separate trusted digest")
    archive = Path(sys.argv[0]).resolve()
    pkg_sha = digest(archive)
    print("[PACKAGE]", pkg_sha, flush=True)
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import training_helpers as h

    if args.check_data:
        tok = AutoTokenizer.from_pretrained(str(args.check_data), local_files_only=True)
        tensors, batches, valid = read_training(archive, tok)
        print("verified", len(tensors), "examples,", len(valid), "validation,", len(batches), "updates")
        print("tensor_sha256", tensor_digest(tensors))
        return
    out = args.out_dir
    require(out is not None, "Specify a persistent --out-dir")
    out.mkdir(exist_ok=True, parents=True)
    require(not any(out.iterdir()), "Use a new empty output directory, including for resumed runs")
    require(torch.cuda.device_count() == 1, "Requires one visible GPU")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    resume = load_trusted(args.resume, args.resume_sha256) if args.resume else None
    identity = {
        "package_sha256": pkg_sha, "train_sha256": TRAIN_SHA, "model": MODEL, "revision": REVISION,
        "python": sys.version.split()[0], "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "versions": {lib: importlib.metadata.version(lib) for lib in
                     ["transformers", "peft", "accelerate", "safetensors", "numpy", "tokenizers"]},
        "seed": SEED, "grad_accum": ACCUM, "lr_lora": LRS[0], "lr_router": LRS[1],
    }
    if resume:
        require(resume["context"]["identity"] == identity, "Checkpoint identity mismatch")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tensors, batches, valid = read_training(archive, tok)
    print("[TRAIN DATA]", len(tensors), "examples,", len(valid), "validation,", len(batches), "updates", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, device_map={"": 0}, use_safetensors=True,
    )
    model.requires_grad_(False)
    model.eval()
    frozen = h.compute_frozen_component_hashes(model)
    require(frozen["global_knorm_all_scalar_constant"] and len(frozen["global_knorm_layers"]) == 5
            and frozen["routed_experts_tensor_count"] == 60, "Unexpected frozen tensors")
    probe = h._select_best_experts_impl(model, tok, torch.device("cuda"))
    impl = resume["context"]["experts"] if resume else probe["train"]
    require(probe["report"][impl]["parity_ok"] and probe["report"][impl]["bwd_ok"], "Expert probe failed")
    model.set_experts_implementation(impl)
    probe_ids = torch.tensor([[2, 105, 9731, 107, 98, 107, 236761, 106, 107, 105, 4368, 107]], device="cuda")
    with torch.no_grad():
        base = model(input_ids=probe_ids, use_cache=False).logits.detach().clone()
    random.seed(SEED)
    torch.manual_seed(SEED)
    net, lora = h.attach_gemma4_shared_lora(model, r=64, lora_alpha=128, lora_dropout=0.05)
    require(lora["trainable_lora_params"] == 74342400, "Wrong shared LoRA scope")
    net.config.use_cache = False
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bias = h.BoundedFrameRouterBias(num_layers=30, num_experts=128, alpha=0.25).cuda()
    hooks = h.RouterBiasHookManager(net, bias)
    hooks.capture_z_base = True
    params = {n: p for n, p in net.named_parameters() if p.requires_grad}
    params["router_bias.u"] = bias.u
    context = {"identity": identity, "experts": impl, "lora": lora, "frozen": frozen,
               "tensor_sha256": tensor_digest(tensors),
               "schedule_sha256": hashlib.sha256(json.dumps([batches, valid]).encode()).hexdigest()}
    publish_json(out / "provenance.json", {"context": context, "probe": probe, "parent": args.resume_sha256})
    print("[TRAINING]", impl, "provenance_sha256", digest(out / "provenance.json"), flush=True)

    def loss(idx):
        hooks.clear_captured()
        inp, labels = (t.cuda() for t in tensors[idx])
        ce = h.compute_softcapped_chunked_ce_loss(net, inp, labels, chunk_size=128)
        mask = F.pad(labels[:, 1:].ne(-100), (0, 1), value=False)
        reg, stats = hooks.compute_regularizer(lambda_kl=0.05, lambda_l2=0.01, action_mask=mask)
        return ce + reg, ce.item(), stats["kl"]

    @torch.no_grad()
    def validate():
        net.eval()
        vals = [loss(i)[1:] for i in valid]
        stability = hooks.summarize_stability(top_k=8)
        hooks.clear_captured()
        net.train()
        ce, kl = (sum(x) / len(valid) for x in zip(*vals))
        require(math.isfinite(ce) and math.isfinite(kl), "Nonfinite validation")
        return {"val_ce": ce, "val_kl": kl, "last_validation_example_stability": stability}

    net.train()
    progress, best = fit(out, context, params, batches, loss, validate,
                         resume=resume, stop_after=args.stop_after)
    if progress["step"] != len(batches):
        print("[PAUSED] Resume using the printed checkpoint digest.", flush=True)
        return
    restore(params, best)
    require(h.compute_frozen_component_hashes(net) == frozen, "Frozen components changed")
    net.eval()
    hooks.enabled = False
    hooks.capture_z_base = False
    with torch.no_grad(), net.disable_adapter():
        off = net(input_ids=probe_ids, use_cache=False).logits
    require(torch.equal(off, base), "Disabled adapter changed probe")
    hooks.remove()
    adapter, flat = out / "peft_adapter", out / "eureka_flat"
    net.save_pretrained(str(adapter), safe_serialization=True, save_embedding_layers=False)
    h.save_router_bias_artifacts(bias, adapter)
    export = h.export_eureka_flat_binaries(adapter, flat, base_model_id=MODEL, extra_meta=identity)
    require(export["lora_param_count"] == 74342400 and export["runtime_scale"] == 2.0
            and export["router_bias"]["bf16_bytes"] == 7680, "Flat export mismatch")
    hashes = {str(p.relative_to(out)): digest(p) for d in (adapter, flat) for p in sorted(d.iterdir()) if p.is_file()}
    publish_json(out / "training_receipt.json", {
        "training_complete": True, "evaluation_run": False, "context": context, "progress": progress,
        "train_n": len(tensors) - len(valid), "val_n": len(valid), "parent": args.resume_sha256,
        "frozen_rechecked": True, "adapter_off_probe_equal": True, "sha256": hashes,
    })
    print("[TRAINING COMPLETE]", digest(out / "training_receipt.json"), flush=True)


if __name__ == "__main__":
    main()
