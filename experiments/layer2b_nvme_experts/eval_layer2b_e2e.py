#!/usr/bin/env python3
"""eval_layer2b_e2e.py — 3-Arm Flagship Exam + Cold Read-Only NVMe `<minsky_call>` Benchmark.

Evaluates head-to-head on identical held-out flagship exam slices:
  1. Stock Qwen3.5-9B (`enable_thinking=True`, greedy, 0 adapters)
  2. Specialist Direct (`E_k` r=64 SFT+RLVR, `enable_thinking=True`, greedy)
  3. Full Minsky Core + Cold Read-Only NVMe `<minsky_call expert="E_k"/>` (`stream_from_nvme=True`):
       - Measures routing accuracy (including 0-op negative controls)
       - Measures real cold read-only NVMe load latency (ms), overhead %, and 0 B SSD writes
       - Measures specialist <think> scratchpad KV eviction (peak_kv -> final_kv)
       - Measures end-to-end exam accuracy!
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(EXP_DIR))

from colab_driver import load_hf_model_and_tokenizer
from nvme_expert_runtime import NVMeExpertBank, run_layer2b_rollout
from train_layer2b_specialist import (
    ROUTER_SYSTEM_PROMPT,
    SPECIALIST_SYSTEM_PROMPTS,
    format_prompt_ids,
    verify_specialist_item,
)


@torch.no_grad()
def _eval_direct_arm(
    model: Any,
    tokenizer: Any,
    expert_name: str,
    suite_name: str,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int = 1664,
    batch_size: int = 4,
    arm_tag: str = "stock",
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Evaluate Stock or Direct Specialist via fast batched greedy generation."""
    t0 = time.time()
    device = next(model.parameters()).device
    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    sys_p = SPECIALIST_SYSTEM_PROMPTS[expert_name]

    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if isinstance(eos_id, int) else 0

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"

    records: list[dict[str, Any]] = []
    n_correct = 0
    total_gen_toks = 0

    for b_start in range(0, len(items), batch_size):
        batch = items[b_start : b_start + batch_size]
        p_lists = [format_prompt_ids(tokenizer, sys_p, it["prompt"], enable_thinking=enable_thinking) for it in batch]
        max_p = max(len(p) for p in p_lists)
        in_ids = torch.full((len(batch), max_p), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(batch), max_p), dtype=torch.long, device=device)
        for i, p in enumerate(p_lists):
            in_ids[i, max_p - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            attn[i, max_p - len(p) :] = 1

        gen = model.generate(
            input_ids=in_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for i, it in enumerate(batch):
            comp = gen[i, max_p:].tolist()
            if isinstance(eos_id, int) and eos_id in comp:
                comp = comp[: comp.index(eos_id)]
            total_gen_toks += len(comp)
            txt = tokenizer.decode(comp, skip_special_tokens=True)
            ok = verify_specialist_item(expert_name, txt, it)
            n_correct += int(ok)
            records.append({
                "id": it["id"],
                "correct": bool(ok),
                "gen_toks": len(comp),
                "has_end_think": "</think>" in txt,
            })
        del in_ids, attn, gen

    tokenizer.padding_side = orig_padding_side
    acc = n_correct / max(1, len(items))
    wall_s = round(time.time() - t0, 2)
    print(
        f"[EVAL {arm_tag:14s}] {suite_name:28s} acc={acc*100:5.1f}% ({n_correct}/{len(items)}) "
        f"avg_tok={total_gen_toks/max(1,len(items)):.0f} wall={wall_s}s",
        flush=True,
    )
    return {
        "arm": arm_tag,
        "expert": expert_name,
        "suite": suite_name,
        "n": len(items),
        "n_correct": n_correct,
        "accuracy": round(acc, 4),
        "avg_gen_toks": round(total_gen_toks / max(1, len(items)), 1),
        "wall_s": wall_s,
        "records": records,
    }


@torch.no_grad()
def _eval_nvme_e2e_arm(
    peft_model: Any,
    tokenizer: Any,
    expert_bank: NVMeExpertBank,
    mixed_items: list[tuple[str, str, dict[str, Any]]],
    *,
    max_new_tokens: int = 2304,
    working_kv_cap: int = 4096,
) -> dict[str, Any]:
    """Run FULL end-to-end Minsky Core + Cold Read-Only NVMe `<minsky_call expert="E_k"/>` benchmark."""
    t0 = time.time()
    records: list[dict[str, Any]] = []
    load_latencies_ms: list[float] = []
    overhead_pcts: list[float] = []
    by_target: dict[str, dict[str, int]] = {}

    for target_exp, suite_name, it in mixed_items:
        p_ids = format_prompt_ids(tokenizer, ROUTER_SYSTEM_PROMPT, it["prompt"], enable_thinking=False)
        prev_load_ms = expert_bank.telemetry["total_nvme_load_ms"]
        prev_calls = dict(expert_bank.telemetry["calls_by_expert"])

        res = run_layer2b_rollout(
            peft_model,
            tokenizer,
            expert_bank,
            p_ids,
            user_task_prompt=it["prompt"],
            specialist_system_prompts=SPECIALIST_SYSTEM_PROMPTS,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            snap_fmt="hybrid_q8",
            working_kv_cap=working_kv_cap,
        )
        delta_load_ms = expert_bank.telemetry["total_nvme_load_ms"] - prev_load_ms
        called_exps = [
            k for k, v in expert_bank.telemetry["calls_by_expert"].items() if v > prev_calls.get(k, 0)
        ]
        if called_exps and delta_load_ms > 0:
            load_latencies_ms.append(delta_load_ms / max(1, res.op_counts.get("call_expert", 1)))
            overhead_pcts.append(res.nvme_overhead_pct)

        if target_exp == "NONE":
            routed_ok = len(called_exps) == 0
            ans_ok = verify_specialist_item("E_math", res.final_active_text, it) if it.get("gold") else True
        else:
            routed_ok = target_exp in called_exps
            # Check final active text (contains Core's final answer + <minsky_ret> from specialist!)
            ans_ok = verify_specialist_item(target_exp, res.final_active_text, it)

        bt = by_target.setdefault(target_exp, {"n": 0, "routed_ok": 0, "ans_ok": 0})
        bt["n"] += 1
        bt["routed_ok"] += int(routed_ok)
        bt["ans_ok"] += int(ans_ok)

        records.append({
            "id": it["id"],
            "suite": suite_name,
            "target_expert": target_exp,
            "called_experts": called_exps,
            "routed_ok": routed_ok,
            "correct": ans_ok,
            "peak_kv": res.peak_kv,
            "final_kv": res.final_kv,
            "total_gen": res.total_generated,
            "delta_nvme_load_ms": round(delta_load_ms, 2),
            "nvme_overhead_pct": res.nvme_overhead_pct,
            "wall_s": res.wall_s,
        })

    total_n = len(records)
    routed_acc = sum(1 for r in records if r["routed_ok"]) / max(1, total_n)
    ans_acc = sum(1 for r in records if r["correct"]) / max(1, total_n)
    med_ms = round(statistics.median(load_latencies_ms), 2) if load_latencies_ms else 0.0
    max_ms = round(max(load_latencies_ms), 2) if load_latencies_ms else 0.0
    med_oh = round(statistics.median(overhead_pcts), 3) if overhead_pcts else 0.0
    total_read_mb = round(expert_bank.telemetry["total_nvme_read_bytes"] / 1e6, 2)
    total_load_s = max(1e-6, expert_bank.telemetry["total_nvme_load_ms"] / 1000.0)
    cold_gbps = round((expert_bank.telemetry["total_nvme_read_bytes"] / 1e9) / total_load_s, 2) if load_latencies_ms else 0.0
    ssd_writes = int(expert_bank.telemetry["ssd_write_bytes"])
    pc_evicts = int(expert_bank.telemetry.get("page_cache_evictions", 0))
    avg_peak_kv = round(sum(r["peak_kv"] for r in records) / max(1, total_n), 1)
    avg_final_kv = round(sum(r["final_kv"] for r in records) / max(1, total_n), 1)

    print(
        f"[EVAL nvme_e2e] n={total_n} route_acc={routed_acc*100:.1f}% ans_acc={ans_acc*100:.1f}% "
        f"cold_nvme_med={med_ms}ms (max={max_ms}ms, {cold_gbps} GB/s, fadvise_evicts={pc_evicts}) "
        f"overhead_med={med_oh}% read={total_read_mb}MB ssd_writes={ssd_writes}B kv(peak={avg_peak_kv}->final={avg_final_kv})",
        flush=True,
    )
    return {
        "n": total_n,
        "routing_accuracy": round(routed_acc, 4),
        "answer_accuracy": round(ans_acc, 4),
        "by_target": by_target,
        "cold_nvme_load_ms_median": med_ms,
        "cold_nvme_load_ms_max": max_ms,
        "cold_nvme_gbps": cold_gbps,
        "page_cache_evictions": pc_evicts,
        "nvme_overhead_pct_median": med_oh,
        "total_nvme_read_mb": total_read_mb,
        "ssd_write_bytes": ssd_writes,
        "avg_peak_kv": avg_peak_kv,
        "avg_final_kv": avg_final_kv,
        "wall_s": round(time.time() - t0, 2),
        "records": records,
    }


def _select_eval_slices(data_root: Path, experts: list[str], limit: int) -> dict[str, list[tuple[str, list[dict[str, Any]]]]]:
    out: dict[str, list[tuple[str, list[dict[str, Any]]]]] = {}
    for exp in experts:
        b = json.loads((data_root / f"{exp}_bundle.json").read_text(encoding="utf-8"))
        suites = []
        for sname, items in b["eval_suites"].items():
            if sname == "math500_all":
                # Evenly stratified across Levels 1..5 for fair comparison!
                per_lv = max(1, limit // 5)
                chosen = []
                for lv in range(1, 6):
                    lv_items = [x for x in items if int(x.get("level", 0) or 0) == lv]
                    chosen.extend(lv_items[:per_lv])
                chosen = chosen[:limit]
            elif sname in ("aime24_eval", "aime25_eval"):
                # Always evaluate ALL 30 AIME 2024 and ALL 30 AIME 2025 problems!
                chosen = items
            else:
                chosen = items[:limit]
            suites.append((sname, chosen))
        out[exp] = suites
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--data-root", required=True, help="Directory holding E_*_bundle.json")
    ap.add_argument("--adapters-root", required=True, help="Directory holding E_math, E_code, E_tools, E_stem, core_router_lora")
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--experts", default="E_math,E_code,E_tools,E_stem")
    ap.add_argument("--extra-direct-adapters", default="", help="Optional comma-separated extra adapter_name:expert_type pairs (e.g. E_math_rlvr_pure:E_math)")
    ap.add_argument("--eval-limit", type=int, default=50)
    ap.add_argument("--e2e-per-expert", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=1664)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--skip-stock", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    args = ap.parse_args()

    experts = [e.strip() for e in args.experts.split(",") if e.strip()]
    data_root = Path(args.data_root)
    adapters_root = Path(args.adapters_root)
    slices = _select_eval_slices(data_root, experts, limit=args.eval_limit)

    model, tok = load_hf_model_and_tokenizer(args.model, dtype_str="bfloat16")
    receipt: dict[str, Any] = {
        "model": args.model,
        "experts": experts,
        "eval_limit": args.eval_limit,
        "max_new_tokens": args.max_new_tokens,
        "stock_arm": {},
        "specialist_direct_arm": {},
        "extra_direct_arms": {},
        "nvme_e2e_arm": {},
    }

    # 1. Arm 1: Stock Qwen3.5-9B (enable_thinking=True)
    if not args.skip_stock:
        for exp, suites in slices.items():
            for sname, items in suites:
                receipt["stock_arm"][sname] = _eval_direct_arm(
                    model, tok, exp, sname, items,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                    arm_tag="stock_9b",
                    enable_thinking=args.enable_thinking,
                )

    # 2. Arm 2: Specialist Direct (`E_k` r=64, loaded one at a time cleanly!)
    for exp, suites in slices.items():
        exp_dir = adapters_root / exp
        if not (exp_dir / "adapter_config.json").exists():
            print(f"[WARN] Missing specialist adapter {exp_dir}, skipping.", flush=True)
            continue
        peft_m = PeftModel.from_pretrained(model, str(exp_dir), is_trainable=False)
        for sname, items in suites:
            receipt["specialist_direct_arm"][sname] = _eval_direct_arm(
                peft_m, tok, exp, sname, items,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                arm_tag=f"direct_{exp}",
                enable_thinking=args.enable_thinking,
            )
        model = peft_m.unload()
        del peft_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2b. Optional extra recipe ablations (e.g., Pure RLVR vs Gentle-SFT+RLVR!)
    for pair in [p.strip() for p in args.extra_direct_adapters.split(",") if p.strip()]:
        aname, exp_type = pair.split(":", 1)
        exp_dir = adapters_root / aname
        if not (exp_dir / "adapter_config.json").exists() or exp_type not in slices:
            continue
        peft_m = PeftModel.from_pretrained(model, str(exp_dir), is_trainable=False)
        receipt["extra_direct_arms"][aname] = {}
        for sname, items in slices[exp_type]:
            receipt["extra_direct_arms"][aname][sname] = _eval_direct_arm(
                peft_m, tok, exp_type, sname, items,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                arm_tag=aname,
                enable_thinking=args.enable_thinking,
            )
        model = peft_m.unload()
        del peft_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3. Arm 3: Full Minsky Core + Cold Read-Only NVMe `<minsky_call expert="E_k"/>`
    core_dir = adapters_root / "core_router_lora"
    if not args.skip_e2e and (core_dir / "adapter_config.json").exists():
        peft_core = PeftModel.from_pretrained(model, str(core_dir), adapter_name="default", is_trainable=False)
        bank = NVMeExpertBank(peft_core, core_adapter="default", stream_from_nvme=True)
        mixed_items: list[tuple[str, str, dict[str, Any]]] = []
        for exp in experts:
            exp_dir = adapters_root / exp
            if (exp_dir / "adapter_config.json").exists():
                bank.register(exp, exp_dir)
                sname, items = slices[exp][0]
                for it in items[: args.e2e_per_expert]:
                    mixed_items.append((exp, sname, it))
        # Add 4 short negative controls (0-op direct answer check!)
        for idx, (q, g) in enumerate([
            ("Compute 29 + 43 directly. End with FINAL_ANSWER: <int>.", "72"),
            ("Compute 85 - 37 directly. End with FINAL_ANSWER: <int>.", "48"),
            ("Compute 14 * 6 directly. End with FINAL_ANSWER: <int>.", "84"),
            ("Compute 144 / 12 directly. End with FINAL_ANSWER: <int>.", "12"),
        ]):
            mixed_items.append(("NONE", "neg_control_0op", {"id": f"neg_{idx}", "prompt": q, "gold": g, "answer_type": "math_sym"}))

        receipt["nvme_e2e_arm"] = _eval_nvme_e2e_arm(
            peft_core,
            tok,
            bank,
            mixed_items,
            max_new_tokens=args.max_new_tokens + 256,
            working_kv_cap=max(4096, args.max_new_tokens + 1536),
        )

    out_p = Path(args.receipt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[LAYER 2B EVAL RECEIPT SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
