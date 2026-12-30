#!/usr/bin/env python3
"""train_crown_thinking.py — Layer 2c Concise-Thinking (`enable_thinking=True`) Specialist Trainer (Amendment 1).

Fixes ALL 3 Socratic training bugs:
  1. Strict `0.0 < acc < 1.0` RLVR contrast gate (`if acc <= 0.0 or acc >= 1.0 or r_std < 1e-4: continue`),
     eliminating the `acc == 1.0` length-collapse loophole!
  2. Difficulty-balanced SFT selection (`min_sft_tokens=1000..max_seq_len`, random-sampled across lengths,
     NEVER sorting by shortest and biasing toward trivial easy problems!).
  3. `--skip-sft` default for `E_stem_think` (pure MC-verified RLVR directly from Stock Qwen3.5-9B's native
     thinking mode, avoiding essay-format OpenThoughts SFT contamination!).
  4. Strict 13-gram problem-body decontamination asserted on any augmented `OpenThoughts TACO` coding items!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
L2B_DIR = EXP_DIR.parent / "layer2b_nvme_experts"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(L2B_DIR))
sys.path.insert(0, str(EXP_DIR))

from build_layer2b_datasets import build_decontam_index, is_contaminated
from colab_driver import load_hf_model_and_tokenizer
from minsky_crown_engine import MATH_SELF_CHECK_SYSTEM_PROMPT
from train_layer2a import _discover_lora_targets
from train_layer2b_specialist import (
    SPECIALIST_SYSTEM_PROMPTS,
    _format_sft_pair,
    _save_default_adapter_clean,
    _seq_token_logprobs,
    format_prompt_ids,
    verify_specialist_item,
)


def _save_bf16_pack(adapter_dir: Path) -> float:
    """Convert saved adapter_model.safetensors to BF16 in-place (~346 MB for r=64) for 2x faster cold NVMe."""
    sf = adapter_dir / "adapter_model.safetensors"
    if not sf.exists():
        return 0.0
    st = load_file(str(sf))
    st_bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in st.items()}
    save_file(st_bf16, str(sf))
    return round(sf.stat().st_size / 1e6, 2)


def should_skip_rlvr_group(acc: float, r_std: float) -> bool:
    """Amendment 1 strict DAPO gate: REQUIRE genuine correctness contrast (`0 < acc < 1`)!

    Prevents both `acc == 0.0` noise updates AND `acc == 1.0` pure conciseness-collapse updates!
    """
    return (acc <= 0.0) or (acc >= 1.0) or (r_std < 1e-4)


def augment_code_rlvr_from_openthoughts(
    existing_rlvr: list[dict[str, Any]],
    eval_lcb: list[dict[str, Any]],
    sources_dir: Path,
    *,
    max_add: int = 300,
    seed: int = 20261217,
) -> list[dict[str, Any]]:
    """Supplement Div1 DeepCoder with Goldilocks medium-hard `taco`/`codeforces` Python I/O tests (100% 13-gram decontam!)."""
    prefixes, ngrams = build_decontam_index([x.get("raw_question") or x["prompt"] for x in eval_lcb])
    # Fast path: pre-extracted compact JSON (`E_code_taco_rlvr.json`, ~5.8 MB instead of 274 MB parquet)
    for cand_json in (sources_dir.parent / "E_code_taco_rlvr.json", sources_dir / "E_code_taco_rlvr.json"):
        if cand_json.exists():
            cached = json.loads(cand_json.read_text(encoding="utf-8"))[:max_add]
            clean = [it for it in cached if not is_contaminated(it["prompt"], prefixes, ngrams)]
            assert len(clean) == len(cached), "Contamination detected in cached TACO JSON!"
            print(f"[E_code_think RLVR] Loaded {len(existing_rlvr)} DeepCoder + {len(clean)} cached decontam TACO items (0 eval overlaps verified)", flush=True)
            merged = list(clean) + list(existing_rlvr)
            random.Random(seed + 1).shuffle(merged)
            return merged

    p_ot11 = sources_dir / "openthoughts_meta_11.parquet"
    if not p_ot11.exists():
        return existing_rlvr
    import pyarrow.parquet as pq
    t = pq.read_table(p_ot11).to_pydict()
    idxs = list(range(len(t["problem"])))
    random.Random(seed).shuffle(idxs)
    added = []
    for i in idxs:
        dom = str(t["domain"][i] or "").lower()
        if dom != "code":
            continue
        prob = str(t["problem"][i] or "").strip()
        tc_raw = t.get("test_cases", [None])[i]
        if not prob or not tc_raw or len(prob) > 3500:
            continue
        if is_contaminated(prob, prefixes, ngrams):
            continue
        try:
            tc_obj = json.loads(tc_raw) if isinstance(tc_raw, str) else tc_raw
        except Exception:
            continue
        norm_tests: list[dict[str, str]] = []
        if isinstance(tc_obj, dict) and "inputs" in tc_obj and "outputs" in tc_obj:
            for inp, out in zip(tc_obj["inputs"][:6], tc_obj["outputs"][:6]):
                if isinstance(inp, str) and isinstance(out, str):
                    norm_tests.append({"input": inp, "output": out, "testtype": "stdin"})
        elif isinstance(tc_obj, list):
            for tc in tc_obj[:6]:
                if isinstance(tc, dict) and "input" in tc and "output" in tc:
                    norm_tests.append({
                        "input": str(tc["input"]),
                        "output": str(tc["output"]),
                        "testtype": str(tc.get("testtype", "stdin")),
                    })
        if len(norm_tests) < 2:
            continue
        added.append({
            "id": f"e_code_ot_taco_{i:06d}",
            "expert": "E_code",
            "prompt": prob + "\nWrite a complete Python 3 program reading from stdin and printing to stdout inside ```python ... ```.",
            "tests": json.dumps(norm_tests),
            "answer_type": "python_io",
        })
        if len(added) >= max_add:
            break
    # Post-assertion: 0 overlaps with LiveCodeBench eval!
    for it in added:
        assert not is_contaminated(it["prompt"], prefixes, ngrams), f"Contamination leaked: {it['id']}"
    print(f"[E_code_think RLVR] Augmented {len(existing_rlvr)} DeepCoder + {len(added)} decontam OpenThoughts TACO problems (0 eval overlaps verified)", flush=True)
    merged = list(added) + list(existing_rlvr)
    random.Random(seed + 1).shuffle(merged)
    return merged


def _init_lora_model(model: Any, lora_r: int) -> Any:
    targets = _discover_lora_targets(model)
    cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    peft_model = get_peft_model(model, cfg)
    peft_model.print_trainable_parameters()
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        try:
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            peft_model.gradient_checkpointing_enable()
    if getattr(peft_model, "config", None) is not None and hasattr(peft_model.config, "use_cache"):
        peft_model.config.use_cache = False
    return peft_model


def train_concise_think_sft(
    model: Any,
    tokenizer: Any,
    expert_name: str,
    sft_items: list[dict[str, Any]],
    *,
    output_dir: Path,
    lora_r: int = 64,
    lr: float = 3e-5,
    epochs: int = 1,
    grad_accum: int = 8,
    min_seq_len: int = 900,
    max_seq_len: int = 4096,
    max_samples: int = 600,
    priority_items: list[dict[str, Any]] | None = None,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """Difficulty-balanced curated `<think>...</think>` SFT (`min_seq_len..max_seq_len`, random-sampled — NO easy-problem shortest bias!)."""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(model.parameters()).device
    peft_model = _init_lora_model(model, lora_r)

    sys_p_default = SPECIALIST_SYSTEM_PROMPTS[expert_name]

    def _collect(items: list[dict[str, Any]], min_len: int) -> tuple[list[tuple[int, Any]], list[tuple[int, Any]]]:
        mp, sf = [], []
        for it in items:
            resp = str(it.get("response", ""))
            if "</think>" not in resp or "<think>" in resp:
                continue
            sp = MATH_SELF_CHECK_SYSTEM_PROMPT if it.get("verified_self_check") else sys_p_default
            pair = _format_sft_pair(tokenizer, sp, it["prompt"], resp, max_seq_len=max_seq_len, enable_thinking=True)
            if pair is None:
                continue
            n_tok = len(pair[0])
            if n_tok >= min_len:
                mp.append((n_tok, pair))
            elif n_tok >= 200:
                sf.append((n_tok, pair))
        return mp, sf

    chosen: list[tuple[int, Any]] = []
    n_prio = 0
    if priority_items:
        p_mid, p_short = _collect(priority_items, min_len=200)
        rng.shuffle(p_mid)
        rng.shuffle(p_short)
        p_all = p_mid + p_short
        chosen.extend(p_all[:max_samples])
        n_prio = len(chosen)

    mid_pool, short_fallback = _collect(sft_items, min_len=min_seq_len)
    # Amendment 1 fix: Shuffle across the REAL hard-reasoning band [min_seq_len, max_seq_len] (not shortest-first!)
    rng.shuffle(mid_pool)
    rng.shuffle(short_fallback)
    rem = max(0, max_samples - len(chosen))
    if rem > 0:
        chosen.extend(mid_pool[:rem])
    rem = max(0, max_samples - len(chosen))
    if rem > 0:
        chosen.extend(short_fallback[:rem])
    samples = [p for _, p in chosen]
    tok_lens = sorted(n for n, _ in chosen)
    print(
        f"[{expert_name}_think SFT] Balanced selection: {len(samples)} traces (priority_baseten={n_prio}, "
        f"in-band>={min_seq_len}: {len(mid_pool)}, "
        f"tok min/med/max={tok_lens[0] if tok_lens else 0}/{tok_lens[len(tok_lens)//2] if tok_lens else 0}/{tok_lens[-1] if tok_lens else 0})",
        flush=True,
    )
    assert samples, f"No valid concise thinking SFT samples for {expert_name}"

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(samples) * epochs + grad_accum - 1) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    peft_model.train()
    opt.zero_grad(set_to_none=True)
    losses, step_i, acc_n = [], 0, 0
    for ep in range(epochs):
        rng.shuffle(samples)
        ep_sum, ep_c = 0.0, 0
        for idx, (tok_ids, lmask) in enumerate(samples):
            ids = torch.tensor([tok_ids], dtype=torch.long, device=device)
            mask = torch.tensor(lmask[1:], dtype=torch.bool, device=device)
            if not mask.any():
                continue
            out = peft_model(input_ids=ids, use_cache=False)
            ce = F.cross_entropy(out.logits[0, :-1, :][mask].float(), ids[0, 1:][mask], reduction="mean")
            (ce / grad_accum).backward()
            lv = float(ce.item())
            del out, ce
            ep_sum += lv
            ep_c += 1
            acc_n += 1
            if acc_n >= grad_accum or idx == len(samples) - 1:
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step_i += 1
                acc_n = 0
                losses.append(lv)
                if step_i % 15 == 0 or step_i == 1:
                    print(
                        f"[{expert_name}_think SFT] ep={ep+1}/{epochs} step={step_i}/{total_steps} "
                        f"loss={lv:.4f} ep_avg={ep_sum/max(1,ep_c):.4f}",
                        flush=True,
                    )

    _save_default_adapter_clean(peft_model, output_dir)
    sz_mb = _save_bf16_pack(output_dir)
    metrics = {
        "expert": f"{expert_name}_think",
        "n_samples": len(samples),
        "tok_min": tok_lens[0] if tok_lens else 0,
        "tok_med": tok_lens[len(tok_lens) // 2] if tok_lens else 0,
        "tok_max": tok_lens[-1] if tok_lens else 0,
        "opt_steps": step_i,
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "bf16_mb": sz_mb,
        "wall_s": round(time.time() - t0, 2),
    }
    (output_dir / "sft_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[{expert_name}_think SFT DONE] saved={output_dir} ({sz_mb} MB BF16) wall_s={metrics['wall_s']}", flush=True)
    return peft_model, metrics


def train_crown_thinking_rlvr(
    peft_model: Any,
    tokenizer: Any,
    expert_name: str,
    rlvr_items: list[dict[str, Any]],
    *,
    sft_dir: Path | None,
    output_dir: Path,
    steps: int = 24,
    group_size: int = 6,
    max_new_tokens: int = 3584,
    temperature: float = 0.7,
    lr: float = 1.5e-5,
    kl_beta: float = 0.02,
    clip_eps: float = 0.2,
    seed: int = 2026,
) -> dict[str, Any]:
    """Strict Correctness-Gated Thinking-Mode RLVR (`0.0 < acc < 1.0` strictly enforced!)."""
    t0 = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = next(peft_model.parameters()).device
    sys_p = SPECIALIST_SYSTEM_PROMPTS[expert_name]

    use_sft_ref = sft_dir is not None and (sft_dir / "adapter_config.json").exists()
    if use_sft_ref and "sft_ref" not in getattr(peft_model, "peft_config", {}):
        peft_model.load_adapter(str(sft_dir), adapter_name="sft_ref", is_trainable=False)
    peft_model.set_adapter("default")

    trainable_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and "sft_ref" not in n]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    pool = list(rlvr_items)
    rng.shuffle(pool)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if isinstance(eos_id, int) else 0

    history: list[dict[str, Any]] = []
    opt_updates = 0
    skipped_zero_var = 0
    max_attempts = max(steps, int(steps * 2.0))

    for attempt in range(1, max_attempts + 1):
        if opt_updates >= steps:
            break
        item = pool[(attempt - 1) % len(pool)]
        p_ids = format_prompt_ids(tokenizer, sys_p, item["prompt"], enable_thinking=True)
        if len(p_ids) > 2048:
            p_ids = p_ids[:2048]
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)

        peft_model.eval()
        peft_model.set_adapter("default")
        if getattr(peft_model, "config", None) is not None:
            peft_model.config.use_cache = True
        with torch.no_grad():
            batch_p = p_tensor.repeat(group_size, 1)
            gen = peft_model.generate(
                input_ids=batch_p,
                attention_mask=torch.ones_like(batch_p),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        completions_ids: list[list[int]] = []
        rewards: list[float] = []
        correct_flags: list[bool] = []
        comp_lens: list[int] = []
        for g_i in range(group_size):
            comp = gen[g_i, len(p_ids) :].tolist()
            hit_eos = isinstance(eos_id, int) and eos_id in comp
            if hit_eos:
                comp = comp[: comp.index(eos_id) + 1]
            if not comp:
                comp = [eos_id] if isinstance(eos_id, int) else [pad_id]
            txt = tokenizer.decode(comp, skip_special_tokens=True)
            # Enforce visible-final-only scoring & prevent post-scoring truncation from dropping rewarded finals!
            max_grad_len = max(len(p_ids) + max_new_tokens, 6144)
            ok = (len(p_ids) + len(comp) <= max_grad_len) and ("</think>" in txt) and verify_specialist_item(expert_name, txt, item)
            concise_bonus = 0.10 * max(0.0, 1.0 - len(comp) / float(max_new_tokens))
            r = (1.0 + concise_bonus) if ok else 0.0
            completions_ids.append(comp)
            rewards.append(r)
            correct_flags.append(ok)
            comp_lens.append(len(comp))
        del batch_p, gen

        r_mean = sum(rewards) / group_size
        r_var = sum((r - r_mean) ** 2 for r in rewards) / group_size
        r_std = math.sqrt(r_var)
        acc = sum(1 for c in correct_flags if c) / group_size
        avg_len = sum(comp_lens) / group_size

        # Amendment 1 strict fix: REQUIRE real correctness contrast (0 < acc < 1)!
        if should_skip_rlvr_group(acc, r_std):
            skipped_zero_var += 1
            history.append({"att": attempt, "upd": opt_updates, "acc": acc, "avg_len": round(avg_len, 1), "skipped": True})
            if attempt % 4 == 0 or attempt == 1:
                print(
                    f"[{expert_name}_think RLVR] att={attempt}/{max_attempts} upd={opt_updates}/{steps} "
                    f"acc={acc:.2f} avg_len={avg_len:.0f} (DAPO skip)",
                    flush=True,
                )
            continue

        advs = [(r - r_mean) / (r_std + 1e-6) for r in rewards]
        if getattr(peft_model, "config", None) is not None:
            peft_model.config.use_cache = False
        peft_model.train()
        opt.zero_grad(set_to_none=True)
        kl_vals: list[float] = []
        valid_g = 0

        max_grad_len = max(len(p_ids) + max_new_tokens, 6144)
        for comp, adv in zip(completions_ids, advs):
            full_ids = p_ids + comp
            if len(full_ids) > max_grad_len:
                continue  # Never silently truncate a scored completion and lose its rewarded final action!
            if use_sft_ref:
                peft_model.set_adapter("sft_ref")
                lp_ref = _seq_token_logprobs(peft_model, full_ids, len(p_ids), device, no_grad=True)
                peft_model.set_adapter("default")
            else:
                with peft_model.disable_adapter():
                    lp_ref = _seq_token_logprobs(peft_model, full_ids, len(p_ids), device, no_grad=True)
            lp_cur = _seq_token_logprobs(peft_model, full_ids, len(p_ids), device, no_grad=False)
            lp_old = lp_cur.detach()

            ratio = torch.exp(torch.clamp(lp_cur - lp_old, -10.0, 10.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -torch.minimum(surr1, surr2).mean()
            log_r = torch.clamp(lp_ref - lp_cur, -10.0, 10.0)
            kl_est = (torch.exp(log_r) - log_r - 1.0).mean()
            loss = (pg_loss + kl_beta * kl_est) / group_size
            loss.backward()
            kl_vals.append(float(kl_est.detach().item()))
            valid_g += 1
            del lp_ref, lp_cur, lp_old, ratio, surr1, surr2, pg_loss, log_r, kl_est, loss

        if valid_g > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            opt_updates += 1

        mean_kl = sum(kl_vals) / max(1, len(kl_vals))
        history.append({
            "att": attempt,
            "upd": opt_updates,
            "acc": acc,
            "avg_len": round(avg_len, 1),
            "r_mean": round(r_mean, 4),
            "kl": round(mean_kl, 5),
            "skipped": False,
        })
        if opt_updates % 4 == 0 or opt_updates == 1:
            print(
                f"[{expert_name}_think RLVR] att={attempt}/{max_attempts} upd={opt_updates}/{steps} "
                f"acc={acc:.2f} avg_len={avg_len:.0f} kl={mean_kl:.5f}",
                flush=True,
            )
        if opt_updates % 12 == 0:
            _save_default_adapter_clean(peft_model, output_dir)

    _save_default_adapter_clean(peft_model, output_dir)
    sz_mb = _save_bf16_pack(output_dir)
    metrics = {
        "expert": f"{expert_name}_think",
        "steps": steps,
        "opt_updates": opt_updates,
        "skipped_zero_var": skipped_zero_var,
        "mean_acc": round(sum(h["acc"] for h in history) / max(1, len(history)), 4),
        "mean_kl": round(sum(h.get("kl", 0.0) for h in history if not h["skipped"]) / max(1, opt_updates), 5),
        "bf16_mb": sz_mb,
        "wall_s": round(time.time() - t0, 2),
    }
    (output_dir / "rlvr_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"[{expert_name}_think RLVR DONE] saved={output_dir} ({sz_mb} MB BF16) "
        f"mean_acc={metrics['mean_acc']:.3f} upd={opt_updates} wall_s={metrics['wall_s']}",
        flush=True,
    )
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", choices=["E_math", "E_code", "E_stem"], required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--sources-dir", default="/content/minsky_l2b/data/sources")
    ap.add_argument("--baseten-dir", default="", help="Optional dir with Baseten frontier-distilled verified traces")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--sft-lr", type=float, default=3e-5)
    ap.add_argument("--sft-samples", type=int, default=600)
    ap.add_argument("--min-sft-len", type=int, default=900)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--skip-sft", action="store_true", help="Pure RLVR from Stock Qwen3.5-9B (forced default for E_stem!)")
    ap.add_argument("--rlvr-steps", type=int, default=24)
    ap.add_argument("--rlvr-group", type=int, default=6)
    ap.add_argument("--rlvr-max-new", type=int, default=3584)
    args = ap.parse_args()

    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    model, tok = load_hf_model_and_tokenizer(args.model, dtype_str="bfloat16")

    sft_dir = Path(args.out_dir) / f"{args.expert}_think_sft"
    final_dir = Path(args.out_dir) / f"{args.expert}_think"

    # Optional Baseten frontier-distilled verified traces (13-gram decontaminated against eval suites!)
    bt_dir = Path(args.baseten_dir) if args.baseten_dir else None
    bt_sft_items: list[dict[str, Any]] = []
    bt_stem_rlvr: list[dict[str, Any]] = []
    if bt_dir is not None and bt_dir.exists():
        eval_txts = [
            x.get("raw_question") or x["prompt"]
            for suite in bundle.get("eval_suites", {}).values()
            for x in suite
        ]
        ev_pref, ev_ngr = build_decontam_index(eval_txts)
        if args.expert == "E_math" and (bt_dir / "E_math_selfcheck_sft.json").exists():
            raw_bt = json.loads((bt_dir / "E_math_selfcheck_sft.json").read_text(encoding="utf-8"))
            bt_sft_items = [x for x in raw_bt if not is_contaminated(x["prompt"], ev_pref, ev_ngr)]
            assert len(bt_sft_items) == len(raw_bt), "Contamination leaked in Baseten E_math_selfcheck_sft!"
            print(f"[E_math_think] Loaded {len(bt_sft_items)} Baseten double-verified self-check SFT traces (0 eval overlaps)", flush=True)
        elif args.expert == "E_code" and (bt_dir / "E_code_recovery_sft.json").exists():
            raw_bt = json.loads((bt_dir / "E_code_recovery_sft.json").read_text(encoding="utf-8"))
            bt_sft_items = [x for x in raw_bt if not is_contaminated(x["prompt"], ev_pref, ev_ngr)]
            assert len(bt_sft_items) == len(raw_bt), "Contamination leaked in Baseten E_code_recovery_sft!"
            print(f"[E_code_think] Loaded {len(bt_sft_items)} Baseten sandbox-verified recovery SFT traces (0 eval overlaps)", flush=True)
        elif args.expert == "E_stem" and (bt_dir / "E_stem_10choice_phd.json").exists():
            raw_bt = json.loads((bt_dir / "E_stem_10choice_phd.json").read_text(encoding="utf-8"))
            clean_bt = [x for x in raw_bt if not is_contaminated(x["prompt"], ev_pref, ev_ngr)]
            assert len(clean_bt) == len(raw_bt), "Contamination leaked in Baseten E_stem_10choice_phd!"
            split_n = len(clean_bt) // 2
            bt_sft_items = clean_bt[:split_n]
            bt_stem_rlvr = clean_bt[split_n:]
            print(f"[E_stem_think] Loaded {len(bt_sft_items)} SFT + {len(bt_stem_rlvr)} RLVR 2-teacher PhD 10-choice STEM items (0 eval overlaps)", flush=True)

    # Amendment 1 guard: E_stem raw OpenThoughts SFT is essay-format (0/800 FINAL_ANSWER), so ONLY run SFT on E_stem
    # when verified 10-choice MC traces (`bt_sft_items`) are supplied!
    skip_sft = bool(args.skip_sft or (args.expert == "E_stem" and not bt_sft_items))
    if skip_sft:
        print(f"[{args.expert}_think] Pure Thinking-Mode RLVR directly from Stock {args.model} (skip_sft=True)", flush=True)
        peft_model = _init_lora_model(model, args.lora_r)
        ref_dir = None
    else:
        base_sft = [] if args.expert == "E_stem" else list(bundle["sft_train"])
        peft_model, _ = train_concise_think_sft(
            model,
            tok,
            args.expert,
            base_sft,
            output_dir=sft_dir,
            lora_r=args.lora_r,
            lr=args.sft_lr,
            min_seq_len=args.min_sft_len,
            max_seq_len=args.max_seq_len,
            max_samples=args.sft_samples,
            priority_items=bt_sft_items or None,
        )
        ref_dir = sft_dir

    rlvr_pool = list(bt_stem_rlvr) if (args.expert == "E_stem" and len(bt_stem_rlvr) >= 40) else list(bundle.get("rlvr_train", []))
    if args.expert == "E_code":
        lcb = bundle.get("eval_suites", {}).get("livecodebench_lite_eval", [])
        rlvr_pool = augment_code_rlvr_from_openthoughts(rlvr_pool, lcb, Path(args.sources_dir), max_add=300)

    if args.rlvr_steps > 0 and rlvr_pool:
        train_crown_thinking_rlvr(
            peft_model,
            tok,
            args.expert,
            rlvr_pool,
            sft_dir=ref_dir,
            output_dir=final_dir,
            steps=args.rlvr_steps,
            group_size=args.rlvr_group,
            max_new_tokens=args.rlvr_max_new,
        )
    else:
        _save_default_adapter_clean(peft_model, final_dir)
        _save_bf16_pack(final_dir)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
