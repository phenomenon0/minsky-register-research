#!/usr/bin/env python3
"""bench_merge_and_chunk_4b.py — Two surgical local RTX 3090 controls ($0):
  1. `W += BA` / `W -= BA` zero-overhead LoRA frame merge/unmerge speed + bit-exact unmerge parity.
  2. `step_by_step=False` batched chunked-delta continuation parity & ~7K prefix rollback speedup on Qwen3.5-4B.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
L2B_DIR = EXP_DIR.parent / "layer2b_nvme_experts"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(L2B_DIR))
sys.path.insert(0, str(EXP_DIR))

from colab_driver import load_hf_model_and_tokenizer
from minsky_cache import feed_tokens_to_cache, restore_cache, snapshot_cache


@torch.no_grad()
def bench_decode_tps(model, tok, prompt: str, max_new: int = 128) -> tuple[float, list[int]]:
    dev = next(model.parameters()).device
    inp = tok(prompt, return_tensors="pt").to(dev)
    _ = model.generate(**inp, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen = out[0, inp["input_ids"].shape[1] :].tolist()
    return round(len(gen) / max(1e-6, dt), 2), gen


def main() -> None:
    model, tok = load_hf_model_and_tokenizer("Qwen/Qwen3.5-4B", dtype_str="bfloat16")
    dev = next(model.parameters()).device
    prompt = "Solve carefully: Find the sum of all integers n such that n^2 - 19n + 99 is a perfect square."
    receipt: dict = {"model": "Qwen/Qwen3.5-4B", "gpu": torch.cuda.get_device_name(0)}

    # 1. Chunked-delta continuation parity & ~7K long-prefix rollback speed!
    pref = tok.encode(("def helper_fn(x: int) -> int:\n    return (x * 37 + 13) % 1000000007\n") * 260, add_special_tokens=True)
    delta = tok.encode(
        "\n[Minsky Verified Rollback Hints — prior broken attempts evicted from KV]:\n"
        '<minsky_ret handle="h_1">Attempt 1 rolled back: WRONG_ANSWER on test 2: expected 42 got 41</minsky_ret>\n'
        "Derive a clean, bug-free Python 3 solution fixing the exact failure above.\n",
        add_special_tokens=False,
    )
    with torch.no_grad():
        torch.cuda.synchronize()
        t_pf0 = time.perf_counter()
        _, c0 = feed_tokens_to_cache(model, pref, None, 0, dev, step_by_step=False)
        torch.cuda.synchronize()
        pref_ms = (time.perf_counter() - t_pf0) * 1000.0
        snap = snapshot_cache(c0, len(pref), fmt="hybrid_q8")

        # Serial step_by_step=True (old slow path)
        restore_cache(c0, snap, dev)
        torch.cuda.synchronize()
        t_s0 = time.perf_counter()
        l_step, _ = feed_tokens_to_cache(model, delta, c0, len(pref), dev, step_by_step=True)
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - t_s0) * 1000.0

        # Batched chunked step_by_step=False (new fast path)
        pop_ms = restore_cache(c0, snap, dev)
        torch.cuda.synchronize()
        t_c0 = time.perf_counter()
        l_chunk, _ = feed_tokens_to_cache(model, delta, c0, len(pref), dev, step_by_step=False)
        torch.cuda.synchronize()
        chunk_ms = (time.perf_counter() - t_c0) * 1000.0

        # Fresh full prefill (Arm C baseline on retry)
        torch.cuda.synchronize()
        t_f0 = time.perf_counter()
        l_fused, _ = feed_tokens_to_cache(model, pref + delta, None, 0, dev, step_by_step=False)
        torch.cuda.synchronize()
        fused_ms = (time.perf_counter() - t_f0) * 1000.0

        err_cs = float((l_chunk.float() - l_step.float()).abs().max().item())
        err_cf = float((l_chunk.float() - l_fused.float()).abs().max().item())
        kl_cs = float(F.kl_div(F.log_softmax(l_chunk.float(), -1), F.softmax(l_step.float(), -1), reduction="sum").item())
        kl_cf = float(F.kl_div(F.log_softmax(l_chunk.float(), -1), F.softmax(l_fused.float(), -1), reduction="sum").item())
        del c0, snap

    receipt["chunked_delta_7k"] = {
        "pref_toks": len(pref),
        "delta_toks": len(delta),
        "base_prefill_ms": round(pref_ms, 2),
        "arm_C_fresh_retry_ms": round(fused_ms, 2),
        "arm_D_old_step_ms": round(step_ms, 2),
        "arm_D_new_chunk_ms": round(chunk_ms, 2),
        "arm_D_pop_ms": round(pop_ms, 3),
        "speedup_vs_old_step": round(step_ms / max(0.1, chunk_ms), 2),
        "speedup_vs_arm_C_retry": round(fused_ms / max(0.1, chunk_ms + pop_ms), 2),
        "chunk_vs_step_max_err": round(err_cs, 5),
        "chunk_vs_step_kl": round(kl_cs, 6),
        "chunk_vs_fused_max_err": round(err_cf, 5),
        "chunk_vs_fused_kl": round(kl_cf, 6),
        "argmax_match_step": bool(l_chunk.argmax().item() == l_step.argmax().item()),
        "argmax_match_fused": bool(l_chunk.argmax().item() == l_fused.argmax().item()),
    }
    print("[CHUNKED DELTA 7K]", json.dumps(receipt["chunked_delta_7k"], indent=2), flush=True)

    # 2. Zero-overhead W += BA / W -= BA LoRA frame merge benchmark on existing 4B lora_math adapter!
    ad_dir = Path("/mnt/storage/scratch-minsky-v2/swiglu_vs_lora_ab/lora_math")
    if (ad_dir / "adapter_config.json").exists():
        stock_tps, stock_ids = bench_decode_tps(model, tok, prompt)
        pm = PeftModel.from_pretrained(model, str(ad_dir), is_trainable=False)
        unmerged_tps, unmerged_ids = bench_decode_tps(pm, tok, prompt)

        torch.cuda.synchronize()
        t_m0 = time.perf_counter()
        pm.merge_adapter()
        torch.cuda.synchronize()
        merge_ms = (time.perf_counter() - t_m0) * 1000.0
        merged_tps, merged_ids = bench_decode_tps(pm, tok, prompt)

        torch.cuda.synchronize()
        t_u0 = time.perf_counter()
        pm.unmerge_adapter()
        torch.cuda.synchronize()
        unmerge_ms = (time.perf_counter() - t_u0) * 1000.0

        # Verify bit-exact restore to stock after unload!
        base_restored = pm.unload()
        restored_tps, restored_ids = bench_decode_tps(base_restored, tok, prompt)

        receipt["lora_frame_merge"] = {
            "adapter": str(ad_dir),
            "stock_tok_s": stock_tps,
            "peft_unmerged_tok_s": unmerged_tps,
            "peft_merged_tok_s": merged_tps,
            "restored_stock_tok_s": restored_tps,
            "merge_ms": round(merge_ms, 2),
            "unmerge_ms": round(unmerge_ms, 2),
            "speedup_merged_vs_unmerged": round(merged_tps / max(0.1, unmerged_tps), 3),
            "merged_pct_of_stock": round(100.0 * merged_tps / max(0.1, stock_tps), 2),
            "merged_matches_unmerged_toks": sum(a == b for a, b in zip(merged_ids, unmerged_ids)),
            "merged_total_toks": len(merged_ids),
            "stock_exact_restore_match": (restored_ids == stock_ids),
        }
        print("[LORA FRAME MERGE]", json.dumps(receipt["lora_frame_merge"], indent=2), flush=True)

    out_p = EXP_DIR / "receipts" / "merge_and_chunk_4b_3090_receipt.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
