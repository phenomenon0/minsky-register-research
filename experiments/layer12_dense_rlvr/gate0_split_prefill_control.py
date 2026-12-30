#!/usr/bin/env python3
"""gate0_split_prefill_control.py — 4-Path Numerical Fidelity Control for Hybrid GDN+Attn Rollback.

Addresses Engineering Review Section 01: separates chunked-prefill float drift from rollback drift
from Q8 compression drift by running 4 matched paths on the exact same prompts:
  - Path 0 (`fused_ref`):       Single fused forward pass on `prefix + continuation`
  - Path 1 (`split_no_rb`):     `prefill(prefix)` -> `continue` with ZERO rollback & ZERO compression (MISSING CONTROL!)
  - Path 2 (`native_rollback`): `PUSH(exact)` -> pollute -> `POP(exact)` -> `continue`
  - Path 3 (`hybrid_q8_rb`):    `PUSH(hybrid_q8)` -> pollute -> `POP(hybrid_q8)` -> `continue`

Reports BOTH greedy token match (`64/64`) AND exact next-token distribution drift (`max_logit_err`,
`step0_kl`) against BOTH `fused_ref` AND `split_no_rb`, so compression drift is never confounded
with kernel chunking noise!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from colab_driver import load_hf_model_and_tokenizer
from minsky_cache import feed_tokens_to_cache, restore_cache, snapshot_cache


def _kl_div(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    p = F.log_softmax(p_logits.float(), dim=-1)
    q = F.log_softmax(q_logits.float(), dim=-1)
    return float(F.kl_div(q, p, log_target=True, reduction="sum").item())


@torch.no_grad()
def _greedy_roll(model: Any, first_logits: torch.Tensor, cache: Any, start_pos: int, n_steps: int, device: torch.device) -> tuple[list[int], torch.Tensor]:
    toks = []
    cur_l, cur_c, cur_pos = first_logits, cache, start_pos
    step0 = first_logits.detach().float().cpu()
    for _ in range(n_steps):
        tid = int(torch.argmax(cur_l).item())
        toks.append(tid)
        cur_l, cur_c = feed_tokens_to_cache(model, [tid], cur_c, start_pos=cur_pos, device=device, step_by_step=True)
        cur_pos += 1
    del cur_c
    return toks, step0


@torch.no_grad()
def run_split_prefill_control(
    model_name: str,
    *,
    n_steps: int = 32,
    out_path: Path,
) -> dict[str, Any]:
    t0 = time.time()
    model, tok = load_hf_model_and_tokenizer(model_name, dtype_str="bfloat16")
    device = next(model.parameters()).device
    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    prompts = [
        "Solve step by step: Find the remainder when 3^2025 is divided by 17.",
        "Write a concise Python function implementing Dijkstra's shortest path algorithm using heapq.",
        "Explain the thermodynamic relationship between Gibbs free energy, enthalpy, and entropy.",
        "Given registers R3=12 and R4=5, trace three iterations of decrementing R3 and adding 7 to R4.",
    ]
    pollute_txt = (
        "\nDead-end tangent to be rolled back: assume 2+2=5 and prime factorization fails on odd squares, "
        "let us enumerate 9991, 9992, 9993, 9994, 9995, 9996, 9997, 9998, 9999 without checking."
    )
    pollute_ids = tok.encode(pollute_txt, add_special_tokens=False)
    delta_txt = "\nProceed cleanly:"
    delta_ids = tok.encode(delta_txt, add_special_tokens=False)

    cases = []
    for idx, p_txt in enumerate(prompts):
        prefix_ids = tok.encode(p_txt, add_special_tokens=True)
        fused_ids = prefix_ids + delta_ids

        # Path 0: Fused prefill (prefix + delta in ONE call)
        l0, c0 = feed_tokens_to_cache(model, fused_ids, None, start_pos=0, device=device, step_by_step=False)
        toks_fused, logits_fused = _greedy_roll(model, l0, c0, len(fused_ids), n_steps, device)

        # Path 1: Split prefill control (prefill prefix -> feed delta, ZERO rollback, ZERO compression!)
        _, c1 = feed_tokens_to_cache(model, prefix_ids, None, start_pos=0, device=device, step_by_step=False)
        l1, c1 = feed_tokens_to_cache(model, delta_ids, c1, start_pos=len(prefix_ids), device=device, step_by_step=True)
        toks_split, logits_split = _greedy_roll(model, l1, c1, len(fused_ids), n_steps, device)

        # Path 2: Native Exact Rollback (PUSH exact -> pollute -> POP exact -> feed delta)
        _, c2 = feed_tokens_to_cache(model, prefix_ids, None, start_pos=0, device=device, step_by_step=False)
        snap_exact = snapshot_cache(c2, saved_pos=len(prefix_ids), fmt="exact")
        _, c2 = feed_tokens_to_cache(model, pollute_ids, c2, start_pos=len(prefix_ids), device=device, step_by_step=False)
        rst_exact_ms = restore_cache(c2, snap_exact, device=device)
        l2, c2 = feed_tokens_to_cache(model, delta_ids, c2, start_pos=len(prefix_ids), device=device, step_by_step=True)
        toks_exact, logits_exact = _greedy_roll(model, l2, c2, len(fused_ids), n_steps, device)

        # Path 3: HYBRID_Q8 Rollback (PUSH hybrid_q8 -> pollute -> POP hybrid_q8 -> feed delta)
        _, c3 = feed_tokens_to_cache(model, prefix_ids, None, start_pos=0, device=device, step_by_step=False)
        snap_hq8 = snapshot_cache(c3, saved_pos=len(prefix_ids), fmt="hybrid_q8")
        _, c3 = feed_tokens_to_cache(model, pollute_ids, c3, start_pos=len(prefix_ids), device=device, step_by_step=False)
        rst_hq8_ms = restore_cache(c3, snap_hq8, device=device)
        l3, c3 = feed_tokens_to_cache(model, delta_ids, c3, start_pos=len(prefix_ids), device=device, step_by_step=True)
        toks_hq8, logits_hq8 = _greedy_roll(model, l3, c3, len(fused_ids), n_steps, device)

        rec = {
            "case": idx,
            "prefix_toks": len(prefix_ids),
            "delta_toks": len(delta_ids),
            "split_vs_fused": {
                "greedy_match": f"{sum(a==b for a,b in zip(toks_split, toks_fused))}/{n_steps}",
                "max_logit_err": round(float((logits_split - logits_fused).abs().max().item()), 6),
                "step0_kl": round(_kl_div(logits_fused, logits_split), 7),
            },
            "native_rb_vs_split": {
                "greedy_match": f"{sum(a==b for a,b in zip(toks_exact, toks_split))}/{n_steps}",
                "max_logit_err": round(float((logits_exact - logits_split).abs().max().item()), 6),
                "step0_kl": round(_kl_div(logits_split, logits_exact), 7),
                "restore_ms": round(rst_exact_ms, 3),
                "snap_bytes": int(snap_exact.total_bytes),
            },
            "hybrid_q8_vs_split": {
                "greedy_match": f"{sum(a==b for a,b in zip(toks_hq8, toks_split))}/{n_steps}",
                "max_logit_err": round(float((logits_hq8 - logits_split).abs().max().item()), 6),
                "step0_kl": round(_kl_div(logits_split, logits_hq8), 7),
                "restore_ms": round(rst_hq8_ms, 3),
                "snap_bytes": int(snap_hq8.total_bytes),
            },
            "hybrid_q8_vs_fused": {
                "greedy_match": f"{sum(a==b for a,b in zip(toks_hq8, toks_fused))}/{n_steps}",
                "max_logit_err": round(float((logits_hq8 - logits_fused).abs().max().item()), 6),
                "step0_kl": round(_kl_div(logits_fused, logits_hq8), 7),
            },
        }
        cases.append(rec)
        print(
            f"[CASE {idx}] split_vs_fused: err={rec['split_vs_fused']['max_logit_err']:.5f} kl={rec['split_vs_fused']['step0_kl']:.6f} | "
            f"native_vs_split: err={rec['native_rb_vs_split']['max_logit_err']:.5f} kl={rec['native_rb_vs_split']['step0_kl']:.6f} | "
            f"hq8_vs_split: match={rec['hybrid_q8_vs_split']['greedy_match']} err={rec['hybrid_q8_vs_split']['max_logit_err']:.5f} kl={rec['hybrid_q8_vs_split']['step0_kl']:.6f}",
            flush=True,
        )

    out = {
        "model": model_name,
        "n_steps": n_steps,
        "cases": cases,
        "wall_s": round(time.time() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[GATE 0 SPLIT-PREFILL CONTROL SAVED] {out_path}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--n-steps", type=int, default=32)
    ap.add_argument("--out", default="/content/minsky_l2c/receipts/gate0_split_prefill_control.json")
    args = ap.parse_args()
    run_split_prefill_control(args.model, n_steps=args.n_steps, out_path=Path(args.out))
