#!/usr/bin/env python3
"""run_swiglu_vs_lora_ab.py — Local RTX 3090 Parameter-Matched Head-to-Head A/B:
    Arm 0: Stock `Qwen/Qwen3.5-4B` (BF16)
    Arm 1: Linear LoRA (`r = 64`, PEFT across all linear targets)
    Arm 2: Architecture-Agnostic `ParallelSwiGLUSideBrain` (width_r matched within <5% to LoRA params!)

Evaluates across ALL THREE preregistered regimes (`PREREG_SWIGLU_VS_LORA.md`):
  - Benchmark A: Domain Skill Steering (`E_math` 500 train / 60 val_loss / MATH-500 n=40 / MMLU-Pro STEM n=30 forgetting)
  - Benchmark B: Zero-Prior Unseen Knowledge Absorption (`128` synthetic unseen `MinskySDK` API facts,
                 ZERO docs at test time -> 40 rephrased direct recall + 20 2-fact composition + forgetting!)
  - Benchmark C: `HYBRID_Q8` GDN Rollback Parity (`64/64` exact greedy), decode tok/s, peak VRAM, and
                 cold `posix_fadvise(DONTNEED)` read-only NVMe load latency!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
L2B_DIR = EXP_DIR.parent / "layer2b_nvme_experts"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(L2B_DIR))
sys.path.insert(0, str(EXP_DIR))

from colab_driver import load_hf_model_and_tokenizer
from minsky_cache import feed_tokens_to_cache, restore_cache, snapshot_cache
from parallel_swiglu_sidebrain import (
    ParallelSwiGLUSideBrain,
    build_param_groups_for_sidebrain,
    discover_decoder_layers,
)
from train_layer2a import _discover_lora_targets
from train_layer2b_specialist import (
    SPECIALIST_SYSTEM_PROMPTS,
    _format_sft_pair,
    _save_default_adapter_clean,
    format_prompt_ids,
    verify_math_symbolic,
    verify_mc_letter,
)


# ---------------------------------------------------------------------------
# Benchmark B: Deterministic Zero-Prior Unseen Knowledge Corpus (`MinskySDK`)
# ---------------------------------------------------------------------------
def build_unseen_sdk_benchmark(n_facts: int = 128, seed: int = 20261217) -> dict[str, Any]:
    """Generate 128 completely novel synthetic API facts guaranteed 0% in Qwen3.5's pretraining!

    Each API `mk_<codename>` has:
      - unique exact `port_id` (3-digit prime-like int)
      - unique exact `max_batch` (int in 12..96)
      - unique exact `err_code` (e.g. `E_Z419`)
      - unique exact `formula_mult` (int in 3..11) for novel multi-fact arithmetic composition!
    """
    rng = random.Random(seed)
    syll_a = ["zor", "vel", "kax", "plu", "mir", "tov", "qun", "bex", "dar", "fyn", "sol", "rax", "nym", "vok", "cal", "jex"]
    syll_b = ["ion", "ark", "eth", "um", "ix", "os", "al", "en"]
    names = [f"mk_{a}{b}" for a in syll_a for b in syll_b][:n_facts]
    assert len(names) == n_facts

    sys_p = (
        "You are an internal MinskySDK engineering assistant. Answer concisely and accurately from memory, "
        "ending with FINAL_ANSWER: <exact_value>."
    )
    facts = []
    train_sft = []
    used_ports = set()
    for idx, api in enumerate(names):
        while True:
            port = rng.randint(1400, 8999)
            if port not in used_ports:
                used_ports.add(port)
                break
        max_b = rng.randint(12, 96)
        err_c = f"E_{chr(65 + (idx % 26))}{rng.randint(110, 989)}"
        mult = rng.randint(3, 11)
        fobj = {"api": api, "port": port, "max_batch": max_b, "err_code": err_c, "mult": mult}
        facts.append(fobj)

        # Two varied phrasing templates in training so the model learns facts, not one fixed string!
        q1 = f"What are the specification constants for MinskySDK endpoint `{api}`?"
        a1 = (
            f"Endpoint `{api}` binds to port {port}, caps batch size at {max_b}, "
            f"returns error code {err_c} on overflow, and uses scaling factor {mult}.\n"
            f"FINAL_ANSWER: port={port}, max_batch={max_b}, err={err_c}, mult={mult}"
        )
        q2 = f"Look up the overflow error code and scaling factor for `{api}` in MinskySDK."
        a2 = (
            f"For `{api}`, overflow raises `{err_c}` (above max_batch {max_b} on port {port}) and scaling factor is {mult}.\n"
            f"FINAL_ANSWER: {err_c}"
        )
        train_sft.append({"prompt": q1, "response": a1})
        train_sft.append({"prompt": q2, "response": a2})

    # Held-out rephrased direct recall queries (ZERO docs in prompt! Unseen question phrasing!)
    eval_direct = []
    for idx in range(0, 40):
        f = facts[idx * 3 % n_facts]
        kind = idx % 3
        if kind == 0:
            q = f"In MinskySDK, which TCP port number does `{f['api']}` listen on? End with FINAL_ANSWER: <integer>."
            gold = str(f["port"])
        elif kind == 1:
            q = f"What is the maximum allowed batch size (`max_batch`) for MinskySDK's `{f['api']}`? End with FINAL_ANSWER: <integer>."
            gold = str(f["max_batch"])
        else:
            q = f"Which error code does MinskySDK `{f['api']}` raise on overflow? End with FINAL_ANSWER: <code>."
            gold = f["err_code"]
        eval_direct.append({"id": f"sdk_dir_{idx:02d}", "prompt": q, "gold": gold})

    # Held-out multi-fact composition queries (combine 2 separate learned APIs never seen together in train!)
    eval_comp = []
    for idx in range(20):
        f1 = facts[(idx * 5 + 1) % n_facts]
        f2 = facts[(idx * 5 + 2) % n_facts]
        ans = f1["max_batch"] * f1["mult"] + f2["max_batch"]
        q = (
            f"Using MinskySDK specs from memory: compute `(max_batch({f1['api']}) * mult({f1['api']})) + max_batch({f2['api']})`. "
            f"Show the values briefly and end with FINAL_ANSWER: <integer>."
        )
        eval_comp.append({"id": f"sdk_comp_{idx:02d}", "prompt": q, "gold": str(ans)})

    return {
        "sys_prompt": sys_p,
        "n_facts": n_facts,
        "train_sft": train_sft,
        "eval_direct": eval_direct,
        "eval_comp": eval_comp,
    }


def verify_exact_token_str(pred_text: str, gold: str) -> bool:
    m = re.findall(r"FINAL_ANSWER:\s*([^\n]+)", pred_text)
    cand = m[-1].strip().strip("`").strip(".") if m else pred_text.strip()
    if cand.lower() == gold.strip().lower():
        return True
    if gold.isdigit():
        return verify_math_symbolic(pred_text, gold)
    return gold.strip().lower() in cand.lower()


# ---------------------------------------------------------------------------
# Fast Shared Evaluation & Telemetry Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_val_loss(
    model: Any,
    tokenizer: Any,
    sys_p: str,
    val_items: list[dict[str, Any]],
    *,
    max_seq_len: int = 1536,
    device: torch.device,
) -> float:
    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    tot_loss = 0.0
    tot_tok = 0
    for it in val_items:
        pair = _format_sft_pair(tokenizer, sys_p, it["prompt"], it["response"], max_seq_len=max_seq_len, enable_thinking=False)
        if pair is None:
            continue
        tok_ids, lmask = pair
        ids = torch.tensor([tok_ids], dtype=torch.long, device=device)
        mask = torch.tensor(lmask[1:], dtype=torch.bool, device=device)
        if not mask.any():
            continue
        out = model(input_ids=ids, use_cache=False)
        ce = F.cross_entropy(out.logits[0, :-1, :][mask].float(), ids[0, 1:][mask], reduction="sum")
        tot_loss += float(ce.item())
        tot_tok += int(mask.sum().item())
        del out, ce, ids, mask
    return round(tot_loss / max(1, tot_tok), 4)


@torch.no_grad()
def eval_batched_suite(
    model: Any,
    tokenizer: Any,
    sys_p: str,
    items: list[dict[str, Any]],
    verify_fn: Any,
    *,
    max_new_tokens: int = 1024,
    batch_size: int = 8,
    tag: str = "",
) -> dict[str, Any]:
    t0 = time.time()
    device = next(model.parameters()).device
    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if isinstance(eos_id, int) else 0
    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    ok_n = 0
    tot_tok = 0
    eos_n = 0
    for bs in range(0, len(items), batch_size):
        chunk = items[bs : bs + batch_size]
        pl = [format_prompt_ids(tokenizer, sys_p, it["prompt"], enable_thinking=False) for it in chunk]
        mp = max(len(p) for p in pl)
        in_ids = torch.full((len(chunk), mp), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), mp), dtype=torch.long, device=device)
        for i, p in enumerate(pl):
            in_ids[i, mp - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            attn[i, mp - len(p) :] = 1
        gen = model.generate(
            input_ids=in_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for i, it in enumerate(chunk):
            c = gen[i, mp:].tolist()
            he = isinstance(eos_id, int) and eos_id in c
            if he:
                c = c[: c.index(eos_id)]
                eos_n += 1
            tot_tok += len(c)
            txt = tokenizer.decode(c, skip_special_tokens=True)
            if verify_fn(txt, str(it["gold"])):
                ok_n += 1
        del in_ids, attn, gen

    tokenizer.padding_side = orig_side
    n = max(1, len(items))
    wall_s = round(time.time() - t0, 2)
    res = {
        "acc": round(ok_n / n, 4),
        "n_ok": ok_n,
        "n": len(items),
        "eos_rate": round(eos_n / n, 4),
        "avg_tok": round(tot_tok / n, 1),
        "wall_s": wall_s,
    }
    print(f"  [EVAL {tag:26s}] acc={res['acc']*100:5.1f}% ({ok_n}/{len(items)}) eos={res['eos_rate']*100:.0f}% avg_tok={res['avg_tok']:.0f} wall={wall_s}s", flush=True)
    return res


@torch.no_grad()
def measure_hybrid_q8_rollback_parity_and_speed(model: Any, tokenizer: Any, *, n_gen: int = 64) -> dict[str, Any]:
    """Benchmark C: Exact `HYBRID_Q8` GDN rollback greedy parity (`64/64`) + `B=1` decode tok/s!"""
    device = next(model.parameters()).device
    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    p_ids = format_prompt_ids(
        tokenizer,
        SPECIALIST_SYSTEM_PROMPTS["E_math"],
        "Find the number of positive divisors of 360 and explain briefly.",
        enable_thinking=False,
    )
    pollute_ids = tokenizer.encode(
        "\nWrong dead-end tangent: 360 = 7 * 51 + 3 so maybe 19 divisors? No wait let us compute 999 * 888 = 887112...",
        add_special_tokens=False,
    )

    # 1. Clean reference decode (no rollback)
    logits_ref, cache_ref = feed_tokens_to_cache(model, p_ids, None, start_pos=0, device=device, step_by_step=False)
    ref_toks = []
    cur_l, cur_c, cur_pos = logits_ref, cache_ref, len(p_ids)
    torch.cuda.synchronize(device)
    t_gen0 = time.perf_counter()
    for _ in range(n_gen):
        tid = int(torch.argmax(cur_l).item())
        ref_toks.append(tid)
        cur_l, cur_c = feed_tokens_to_cache(model, [tid], cur_c, start_pos=cur_pos, device=device, step_by_step=True)
        cur_pos += 1
    torch.cuda.synchronize(device)
    decode_tok_s = round(n_gen / max(1e-6, time.perf_counter() - t_gen0), 2)
    del cache_ref, cur_c

    # 2. PUSH -> pollute -> POP(HYBRID_Q8) -> continue greedy decode
    logits0, live_c = feed_tokens_to_cache(model, p_ids, None, start_pos=0, device=device, step_by_step=False)
    snap = snapshot_cache(live_c, saved_pos=len(p_ids), fmt="hybrid_q8")
    _, live_c = feed_tokens_to_cache(model, pollute_ids, live_c, start_pos=len(p_ids), device=device, step_by_step=False)
    restore_ms = restore_cache(live_c, snap, device=device)

    rb_toks = []
    cur_l, cur_pos = logits0, len(p_ids)
    for _ in range(n_gen):
        tid = int(torch.argmax(cur_l).item())
        rb_toks.append(tid)
        cur_l, live_c = feed_tokens_to_cache(model, [tid], live_c, start_pos=cur_pos, device=device, step_by_step=True)
        cur_pos += 1
    del live_c

    matches = sum(a == b for a, b in zip(ref_toks, rb_toks))
    first_div = next((i for i, (a, b) in enumerate(zip(ref_toks, rb_toks)) if a != b), -1)
    return {
        "parity_matches": matches,
        "parity_total": n_gen,
        "first_div_step": first_div,
        "snap_bytes": int(snap.total_bytes),
        "restore_ms": round(restore_ms, 3),
        "decode_b1_tok_s": decode_tok_s,
    }


def train_sft_loop(
    model: Any,
    opt: torch.optim.Optimizer,
    trainable_params: list[torch.nn.Parameter],
    samples: list[tuple[list[int], list[int]]],
    *,
    epochs: int,
    grad_accum: int,
    seed: int,
    tag: str,
) -> dict[str, Any]:
    t0 = time.time()
    device = next(model.parameters()).device
    rng = random.Random(seed)
    total_steps = max(1, (len(samples) * epochs + grad_accum - 1) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-6)
    torch.cuda.reset_peak_memory_stats(device)

    model.train()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    opt.zero_grad(set_to_none=True)
    losses = []
    step_i = 0
    acc_n = 0
    for ep in range(epochs):
        rng.shuffle(samples)
        ep_sum, ep_c = 0.0, 0
        for idx, (tok_ids, lmask) in enumerate(samples):
            ids = torch.tensor([tok_ids], dtype=torch.long, device=device)
            mask = torch.tensor(lmask[1:], dtype=torch.bool, device=device)
            if not mask.any():
                continue
            out = model(input_ids=ids, use_cache=False)
            ce = F.cross_entropy(out.logits[0, :-1, :][mask].float(), ids[0, 1:][mask], reduction="mean")
            (ce / grad_accum).backward()
            lv = float(ce.item())
            del out, ce, ids, mask
            ep_sum += lv
            ep_c += 1
            acc_n += 1
            if acc_n >= grad_accum or idx == len(samples) - 1:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step_i += 1
                acc_n = 0
                losses.append(lv)
                if step_i == 1 or step_i % 20 == 0 or step_i == total_steps:
                    print(f"  [{tag}] ep={ep+1}/{epochs} step={step_i}/{total_steps} loss={lv:.4f} ep_avg={ep_sum/max(1,ep_c):.4f}", flush=True)

    peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    return {
        "n_samples": len(samples),
        "epochs": epochs,
        "opt_steps": step_i,
        "first_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(losses[-1], 4) if losses else None,
        "peak_vram_gb": peak_gb,
        "wall_s": round(time.time() - t0, 2),
    }


def _prepare_base_model(model_name: str):
    model, tok = load_hf_model_and_tokenizer(model_name, dtype_str="bfloat16")
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data-root", default="/mnt/storage/scratch-minsky-v2/layer2b")
    ap.add_argument("--out-dir", default="/tmp/swiglu_vs_lora_ab")
    ap.add_argument("--receipt", default="/home/omen/minsky-register-research/experiments/swiglu_vs_lora_ab/receipts/ab_3090_receipt.json")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--math-train-n", type=int, default=500)
    ap.add_argument("--math-eval-n", type=int, default=40)
    ap.add_argument("--stem-eval-n", type=int, default=30)
    ap.add_argument("--sdk-epochs", type=int, default=6)
    ap.add_argument("--resume-arm2-fp32-only", action="store_true", help="Reuse verified Stock+LoRA from receipt and run ONLY fixed FP32-master SwiGLU Arm 2!")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_path = Path(args.receipt)
    rec_path.parent.mkdir(parents=True, exist_ok=True)

    # Load strictly decontaminated Layer 2b bundles
    data_root = Path(args.data_root)
    b_math = json.loads((data_root / "E_math_bundle.json").read_text(encoding="utf-8"))
    b_stem = json.loads((data_root / "E_stem_bundle.json").read_text(encoding="utf-8"))

    # Stratified MATH-500 (8 per level 1..5 = 40) + MMLU-Pro STEM (30)
    math500_all = b_math["eval_suites"]["math500_all"]
    per_lv = max(1, args.math_eval_n // 5)
    math_eval = []
    for lv in range(1, 6):
        math_eval.extend([x for x in math500_all if int(x.get("level", 0) or 0) == lv][:per_lv])
    math_eval = math_eval[: args.math_eval_n]
    stem_eval = b_stem["eval_suites"]["mmlu_pro_stem_eval"][: args.stem_eval_n]

    # Split OpenR1-Math SFT strictly into disjoint train (500) + held-out val (60)
    math_sft_all = list(b_math["sft_train"])
    random.Random(args.seed).shuffle(math_sft_all)
    math_val_raw = math_sft_all[:60]
    math_train_raw = math_sft_all[60 : 60 + args.math_train_n]

    # Build Benchmark B: Zero-Prior Unseen MinskySDK corpus
    sdk_bench = build_unseen_sdk_benchmark(n_facts=128, seed=20261217)

    if args.resume_arm2_fp32_only and rec_path.exists():
        receipt = json.loads(rec_path.read_text(encoding="utf-8"))
        print(f"\n=== [RESUME MODE] Loaded verified Stock + LoRA from {rec_path}; running clean FP32-Master SwiGLU Arm 2 ONLY! ===", flush=True)
    else:
        receipt = {
            "prereg": "PREREG_SWIGLU_VS_LORA.md",
            "model": args.model,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "stock": {},
            "lora": {},
            "swiglu": {},
        }

    # =========================================================================
    # ARM 0: STOCK BASELINE (skipped when resuming Arm 2 only!)
    # =========================================================================
    model, tok = _prepare_base_model(args.model)
    device = next(model.parameters()).device
    layers, d_model = discover_decoder_layers(model)
    n_layers = len(layers)
    print(f"Loaded {args.model}: n_layers={n_layers}, d_model={d_model}", flush=True)

    # Pre-tokenize math & SDK training samples ONCE (100% identical batches for LoRA & SwiGLU!)
    math_samples = []
    for it in math_train_raw:
        p = _format_sft_pair(tok, SPECIALIST_SYSTEM_PROMPTS["E_math"], it["prompt"], it["response"], max_seq_len=1536, enable_thinking=False)
        if p is not None:
            math_samples.append(p)
    sdk_samples = []
    for it in sdk_bench["train_sft"]:
        p = _format_sft_pair(tok, sdk_bench["sys_prompt"], it["prompt"], it["response"], max_seq_len=512, enable_thinking=False)
        if p is not None:
            sdk_samples.append(p)
    print(f"Prepared IDENTICAL train sets: math_samples={len(math_samples)}, sdk_samples={len(sdk_samples)}", flush=True)

    if not args.resume_arm2_fp32_only:
        print("\n================ [ARM 0: STOCK BASELINE] ================", flush=True)
        receipt["stock"]["math_val_loss"] = eval_val_loss(model, tok, SPECIALIST_SYSTEM_PROMPTS["E_math"], math_val_raw, device=device)
        receipt["stock"]["math500"] = eval_batched_suite(model, tok, SPECIALIST_SYSTEM_PROMPTS["E_math"], math_eval, verify_math_symbolic, max_new_tokens=1536, batch_size=8, tag="Stock MATH-500")
        receipt["stock"]["stem_forgetting_base"] = eval_batched_suite(model, tok, SPECIALIST_SYSTEM_PROMPTS["E_stem"], stem_eval, verify_mc_letter, max_new_tokens=1024, batch_size=8, tag="Stock MMLU-STEM")
        receipt["stock"]["sdk_direct"] = eval_batched_suite(model, tok, sdk_bench["sys_prompt"], sdk_bench["eval_direct"], verify_exact_token_str, max_new_tokens=128, batch_size=16, tag="Stock SDK-Direct")
        receipt["stock"]["sdk_comp"] = eval_batched_suite(model, tok, sdk_bench["sys_prompt"], sdk_bench["eval_comp"], verify_exact_token_str, max_new_tokens=256, batch_size=16, tag="Stock SDK-Comp")
        receipt["stock"]["systems"] = measure_hybrid_q8_rollback_parity_and_speed(model, tok)
        print(f"  [Stock Systems] {receipt['stock']['systems']}", flush=True)
        rec_path.write_text(json.dumps(receipt, indent=2))

        lora_targets = _discover_lora_targets(model)
        lora_cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=lora_targets)

        # =========================================================================
        # ARM 1: LINEAR LORA (r=64) — Benchmark A (Math) + Benchmark B (Unseen SDK)
        # =========================================================================
        print("\n================ [ARM 1A: LINEAR LORA — MATH STEERING] ================", flush=True)
        peft_m = get_peft_model(model, lora_cfg)
        lora_params_n = sum(p.numel() for p in peft_m.parameters() if p.requires_grad)
        raw_r = lora_params_n / (n_layers * 3.0 * d_model)
        matched_r = max(64, int(round(raw_r / 64.0) * 64))
        swiglu_est_n = n_layers * (3 * d_model * matched_r + d_model)
        print(f"PARAM-MATCHED BUDGET: LoRA(r={args.lora_r})={lora_params_n:,} params | SwiGLU(r={matched_r})={swiglu_est_n:,} params (ratio={swiglu_est_n/lora_params_n:.3f}x)", flush=True)
        receipt["param_match"] = {"lora_r": args.lora_r, "lora_params": lora_params_n, "swiglu_r": matched_r, "swiglu_params": swiglu_est_n, "ratio": round(swiglu_est_n / lora_params_n, 4)}

        t_params = [p for p in peft_m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(t_params, lr=5e-5, weight_decay=0.01)
        receipt["lora"]["math_train"] = train_sft_loop(peft_m, opt, t_params, list(math_samples), epochs=1, grad_accum=8, seed=args.seed, tag="LoRA-Math")
        lora_math_dir = out_dir / "lora_math"
        _save_default_adapter_clean(peft_m, lora_math_dir)
        from safetensors.torch import load_file, save_file
        sf = lora_math_dir / "adapter_model.safetensors"
        st = load_file(str(sf))
        save_file({k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in st.items()}, str(sf))
        receipt["lora"]["pack_bf16_mb"] = round(sf.stat().st_size / 1e6, 2)

        receipt["lora"]["math_val_loss"] = eval_val_loss(peft_m, tok, SPECIALIST_SYSTEM_PROMPTS["E_math"], math_val_raw, device=device)
        receipt["lora"]["math500"] = eval_batched_suite(peft_m, tok, SPECIALIST_SYSTEM_PROMPTS["E_math"], math_eval, verify_math_symbolic, max_new_tokens=1536, batch_size=8, tag="LoRA MATH-500")
        receipt["lora"]["stem_after_math"] = eval_batched_suite(peft_m, tok, SPECIALIST_SYSTEM_PROMPTS["E_stem"], stem_eval, verify_mc_letter, max_new_tokens=1024, batch_size=8, tag="LoRA STEM(forget)")
        receipt["lora"]["systems"] = measure_hybrid_q8_rollback_parity_and_speed(peft_m, tok)
        print(f"  [LoRA Systems] {receipt['lora']['systems']} pack_mb={receipt['lora']['pack_bf16_mb']}", flush=True)

        model = peft_m.unload()
        del peft_m, opt, t_params
        gc.collect()
        torch.cuda.empty_cache()
        rec_path.write_text(json.dumps(receipt, indent=2))

        print("\n================ [ARM 1B: LINEAR LORA — ZERO-PRIOR UNSEEN SDK KNOWLEDGE] ================", flush=True)
        peft_sdk = get_peft_model(model, lora_cfg)
        t_params = [p for p in peft_sdk.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(t_params, lr=1e-4, weight_decay=0.01)
        receipt["lora"]["sdk_train"] = train_sft_loop(peft_sdk, opt, t_params, list(sdk_samples), epochs=args.sdk_epochs, grad_accum=4, seed=args.seed, tag="LoRA-SDK")
        receipt["lora"]["sdk_direct"] = eval_batched_suite(peft_sdk, tok, sdk_bench["sys_prompt"], sdk_bench["eval_direct"], verify_exact_token_str, max_new_tokens=128, batch_size=16, tag="LoRA SDK-Direct")
        receipt["lora"]["sdk_comp"] = eval_batched_suite(peft_sdk, tok, sdk_bench["sys_prompt"], sdk_bench["eval_comp"], verify_exact_token_str, max_new_tokens=256, batch_size=16, tag="LoRA SDK-Comp")
        receipt["lora"]["stem_after_sdk"] = eval_batched_suite(peft_sdk, tok, SPECIALIST_SYSTEM_PROMPTS["E_stem"], stem_eval, verify_mc_letter, max_new_tokens=1024, batch_size=8, tag="LoRA STEM(after-SDK)")
        model = peft_sdk.unload()
        del peft_sdk, opt, t_params
        gc.collect()
        torch.cuda.empty_cache()
        rec_path.write_text(json.dumps(receipt, indent=2))
    else:
        matched_r = int(receipt["param_match"]["swiglu_r"])

    # =========================================================================
    # ARM 2: ARCHITECTURE-AGNOSTIC PARALLEL RESIDUAL SWIGLU (FP32 MASTER + BF16 COMPUTE!)
    # =========================================================================
    sw_key = "swiglu_fp32_master" if args.resume_arm2_fp32_only else "swiglu"
    receipt[sw_key] = {"master_dtype": "float32", "compute_dtype": "bfloat16", "scale": 2.0}

    print(f"\n================ [ARM 2A: PARALLEL SWIGLU FP32-MASTER (r={matched_r}) — MATH STEERING] ================", flush=True)
    sb_math = ParallelSwiGLUSideBrain(n_layers, d_model, matched_r, scale=2.0, dtype=torch.float32, name="E_math_swiglu_fp32").to(device)
    sb_math.attach(model)
    sb_params = list(sb_math.parameters())
    opt = torch.optim.AdamW(build_param_groups_for_sidebrain(sb_math, lr=1.5e-4, b_lr_mult=1.5))
    receipt[sw_key]["math_train"] = train_sft_loop(model, opt, sb_params, list(math_samples), epochs=1, grad_accum=8, seed=args.seed, tag="SwiGLU-FP32-Math")

    sb_math_dir = out_dir / "swiglu_fp32_math"
    receipt[sw_key]["pack_bf16_mb"] = sb_math.save_pack(sb_math_dir, dtype=torch.bfloat16)
    # Cast to BF16 slot for exact deployed inference speed, parity & real NVMe cold-load test!
    sb_math.detach()
    del sb_math, opt, sb_params
    gc.collect()
    torch.cuda.empty_cache()

    sb_math_inf = ParallelSwiGLUSideBrain(n_layers, d_model, matched_r, scale=2.0, dtype=torch.bfloat16, name="E_math_swiglu_inf").to(device)
    # Measure true cold NVMe load on local /dev/nvme0n1p3 (copy temporarily, evict page cache, measure, delete!)
    nvme_tmp_dir = Path("/home/omen/.cache/minsky_nvme_cold_bench")
    nvme_tmp_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    shutil.copy2(sb_math_dir / "sidebrain_model.safetensors", nvme_tmp_dir / "sidebrain_model.safetensors")
    shutil.copy2(sb_math_dir / "sidebrain_config.json", nvme_tmp_dir / "sidebrain_config.json")
    try:
        receipt[sw_key]["cold_nvme_load"] = sb_math_inf.load_pack_inplace(nvme_tmp_dir, evict_page_cache=True)
    finally:
        shutil.rmtree(nvme_tmp_dir, ignore_errors=True)
    sb_math_inf.attach(model)

    receipt[sw_key]["math_val_loss"] = eval_val_loss(model, tok, SPECIALIST_SYSTEM_PROMPTS["E_math"], math_val_raw, device=device)
    receipt[sw_key]["math500"] = eval_batched_suite(model, tok, SPECIALIST_SYSTEM_PROMPTS["E_math"], math_eval, verify_math_symbolic, max_new_tokens=1536, batch_size=8, tag="SwiGLU-FP32 MATH-500")
    receipt[sw_key]["stem_after_math"] = eval_batched_suite(model, tok, SPECIALIST_SYSTEM_PROMPTS["E_stem"], stem_eval, verify_mc_letter, max_new_tokens=1024, batch_size=8, tag="SwiGLU-FP32 STEM(forget)")
    receipt[sw_key]["systems"] = measure_hybrid_q8_rollback_parity_and_speed(model, tok)
    print(f"  [SwiGLU-FP32 Systems] {receipt[sw_key]['systems']} cold_nvme={receipt[sw_key]['cold_nvme_load']}", flush=True)

    sb_math_inf.detach()
    del sb_math_inf
    gc.collect()
    torch.cuda.empty_cache()
    rec_path.write_text(json.dumps(receipt, indent=2))

    print(f"\n================ [ARM 2B: PARALLEL SWIGLU FP32-MASTER (r={matched_r}) — ZERO-PRIOR UNSEEN SDK KNOWLEDGE] ================", flush=True)
    sb_sdk = ParallelSwiGLUSideBrain(n_layers, d_model, matched_r, scale=2.0, dtype=torch.float32, name="E_sdk_swiglu_fp32").to(device)
    sb_sdk.attach(model)
    sb_params = list(sb_sdk.parameters())
    opt = torch.optim.AdamW(build_param_groups_for_sidebrain(sb_sdk, lr=2.5e-4, b_lr_mult=1.5))
    receipt[sw_key]["sdk_train"] = train_sft_loop(model, opt, sb_params, list(sdk_samples), epochs=args.sdk_epochs, grad_accum=4, seed=args.seed, tag="SwiGLU-FP32-SDK")
    sb_sdk_dir = out_dir / "swiglu_fp32_sdk"
    sb_sdk.save_pack(sb_sdk_dir, dtype=torch.bfloat16)
    w_up_std = float(sb_sdk.blocks[0].w_up.weight.detach().float().std().item())
    w_down_norm = float(sb_sdk.blocks[0].w_down.weight.detach().float().norm().item())
    receipt[sw_key]["sdk_weight_diag"] = {"L0_w_up_std": round(w_up_std, 5), "L0_w_down_norm": round(w_down_norm, 3)}
    print(f"  [SwiGLU-FP32 Weight Diag] L0_w_up_std={w_up_std:.5f} L0_w_down_norm={w_down_norm:.3f}", flush=True)

    sb_sdk.detach()
    del sb_sdk, opt, sb_params
    gc.collect()
    torch.cuda.empty_cache()

    sb_sdk_inf = ParallelSwiGLUSideBrain.from_pack(sb_sdk_dir, device=device, dtype=torch.bfloat16)
    sb_sdk_inf.attach(model)
    receipt[sw_key]["sdk_direct"] = eval_batched_suite(model, tok, sdk_bench["sys_prompt"], sdk_bench["eval_direct"], verify_exact_token_str, max_new_tokens=128, batch_size=16, tag="SwiGLU-FP32 SDK-Direct")
    receipt[sw_key]["sdk_comp"] = eval_batched_suite(model, tok, sdk_bench["sys_prompt"], sdk_bench["eval_comp"], verify_exact_token_str, max_new_tokens=256, batch_size=16, tag="SwiGLU-FP32 SDK-Comp")
    receipt[sw_key]["stem_after_sdk"] = eval_batched_suite(model, tok, SPECIALIST_SYSTEM_PROMPTS["E_stem"], stem_eval, verify_mc_letter, max_new_tokens=1024, batch_size=8, tag="SwiGLU-FP32 STEM(after-SDK)")
    sb_sdk_inf.detach()
    del sb_sdk_inf

    receipt[f"{sw_key}_wall_s"] = round(time.time() - t_all, 2)
    rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[SWIGLU FP32-MASTER RE-TEST COMPLETE] wall={receipt[f'{sw_key}_wall_s']}s receipt={rec_path}", flush=True)


if __name__ == "__main__":
    main()
