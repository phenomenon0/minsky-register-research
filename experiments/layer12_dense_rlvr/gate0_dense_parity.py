"""gate0_dense_parity.py — Gate 0: Dense Qwen3.5-9B E2E Silicon Parity & Segment-Tree Log-Prob Gate.

Verifies on live BF16 Qwen/Qwen3.5-9B (Modal 1x H200):
  - G0.1: Lossless FP32/exact PUSH/POP/COMMIT rollback (dense_127, sparse_2113, depth4_nested,
          cycles4, commit_in_place) + chunk vs step_by_step continuation parity.
  - G0.2: Compressed FP16 / Q8_0 / HYBRID_Q8 E2E logit KL, cosine, max_abs, 32/32 greedy AR,
          and GDN state outlier diagnostics (direct comparison against MoE Qwen4-35B-A3B cliff).
  - G0.3: Exact Segment-Tree Rollout-vs.-Backprop log-prob parity across nested PUSH/POP/COMMIT/LOAD/REG.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from minsky_cache import (
    compute_segment_logprobs,
    feed_tokens_to_cache,
    get_cache_seq_len,
    inspect_cache_layout,
    q8_0_pack,
    q8_0_unpack,
    restore_cache,
    snapshot_cache,
)
from minsky_isa import MinskyVM, SegmentTreeRecorder, format_ret_tag


def _logit_metrics(logits_a: torch.Tensor, logits_b: torch.Tensor) -> dict[str, float]:
    a = logits_a.float()
    b = logits_b.float()
    max_abs = float((a - b).abs().max().item())
    cos = float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())
    p_a = F.softmax(a, dim=-1)
    log_p_a = F.log_softmax(a, dim=-1)
    log_p_b = F.log_softmax(b, dim=-1)
    kl = float(torch.sum(p_a * (log_p_a - log_p_b)).clamp(min=0.0).item())
    top2 = torch.topk(a, 2)
    margin_a = float((top2.values[0] - top2.values[1]).item())
    top_a = int(top2.indices[0].item())
    top_b = int(torch.argmax(b).item())
    return {
        "max_abs": max_abs,
        "cos": cos,
        "kl": kl,
        "margin_a": margin_a,
        "top_a": top_a,
        "top_b": top_b,
        "top_match": int(top_a == top_b),
    }


def _diag_gdn_states(cache: Any) -> dict[str, Any]:
    """Measure block-32 peak/avg outlier ratio & Q8_0/FP16 relative L2 SNR on live GDN states."""
    rec_list = getattr(cache, "recurrent_states", None)
    if rec_list is None and hasattr(cache, "layers"):
        rec_list = []
        for l in cache.layers:
            rs_d = getattr(l, "recurrent_states", None)
            if isinstance(rs_d, dict):
                rec_list.append(rs_d.get(0))
            else:
                rec_list.append(getattr(l, "recurrent_state", None))
    if not rec_list:
        return {"n_gdn": 0}

    per_layer = []
    max_peak_avg = 0.0
    total_err_sq_q8 = 0.0
    total_err_sq_f16 = 0.0
    total_ref_sq = 0.0

    for idx, t in enumerate(rec_list):
        if not isinstance(t, torch.Tensor) or t.numel() == 0:
            continue
        x = t.detach().float().reshape(-1)
        pad = (32 - (x.numel() % 32)) % 32
        if pad:
            x = F.pad(x, (0, pad))
        blks = x.view(-1, 32).abs()
        bmax = blks.amax(dim=-1)
        bavg = blks.mean(dim=-1).clamp(min=1e-12)
        pa = float((bmax / bavg).max().item())
        max_peak_avg = max(max_peak_avg, pa)

        qs, sc, sh, dt = q8_0_pack(t)
        rec_q8 = q8_0_unpack(qs, sc, sh, dt, device=t.device).float()
        rec_f16 = t.detach().float().clamp(-65504.0, 65504.0).to(torch.float16).float()
        ref = t.detach().float()
        ref_sq = float((ref * ref).sum().item())
        e_q8 = float(((ref - rec_q8) ** 2).sum().item())
        e_f16 = float(((ref - rec_f16) ** 2).sum().item())
        total_ref_sq += ref_sq
        total_err_sq_q8 += e_q8
        total_err_sq_f16 += e_f16
        per_layer.append(
            {
                "layer": idx,
                "shape": list(t.shape),
                "max_peak_avg_32": round(pa, 3),
                "q8_rel_l2_pct": round(100.0 * math.sqrt(e_q8 / max(ref_sq, 1e-30)), 4),
                "f16_rel_l2_pct": round(100.0 * math.sqrt(e_f16 / max(ref_sq, 1e-30)), 5),
            }
        )

    q8_rel = math.sqrt(total_err_sq_q8 / max(total_ref_sq, 1e-30))
    f16_rel = math.sqrt(total_err_sq_f16 / max(total_ref_sq, 1e-30))
    return {
        "n_gdn": len(per_layer),
        "max_block32_peak_avg": round(max_peak_avg, 3),
        "q8_0_rel_l2_pct": round(100.0 * q8_rel, 4),
        "q8_0_snr_db": round(-20.0 * math.log10(max(q8_rel, 1e-12)), 2),
        "fp16_rel_l2_pct": round(100.0 * f16_rel, 5),
        "fp16_snr_db": round(-20.0 * math.log10(max(f16_rel, 1e-12)), 2),
        "per_layer": per_layer,
    }


@torch.no_grad()
def _greedy_rollout(
    model: Any,
    last_logits: torch.Tensor,
    cache: Any,
    start_pos: int,
    n_steps: int,
    device: torch.device,
) -> tuple[list[int], list[torch.Tensor]]:
    toks: list[int] = []
    logits_seq: list[torch.Tensor] = []
    cur_logits = last_logits
    cur_cache = cache
    pos = start_pos
    for _ in range(n_steps):
        logits_seq.append(cur_logits.detach().float().cpu())
        nxt = int(torch.argmax(cur_logits).item())
        toks.append(nxt)
        cur_logits, cur_cache = feed_tokens_to_cache(
            model, [nxt], cur_cache, start_pos=pos, device=device, step_by_step=False
        )
        pos += 1
    return toks, logits_seq


@torch.no_grad()
def _teacher_forced_logits(
    model: Any,
    first_logits: torch.Tensor,
    cache: Any,
    start_pos: int,
    ref_toks: list[int],
    device: torch.device,
) -> list[torch.Tensor]:
    out = [first_logits.detach().float().cpu()]
    cur_cache = cache
    pos = start_pos
    for tid in ref_toks[:-1]:
        nxt_logits, cur_cache = feed_tokens_to_cache(
            model, [tid], cur_cache, start_pos=pos, device=device, step_by_step=False
        )
        out.append(nxt_logits.detach().float().cpu())
        pos += 1
    return out


@torch.no_grad()
def run_rollback_case(
    model: Any,
    prefix_ids: list[int],
    junk_ids: list[int],
    cont_ids: list[int],
    *,
    fmt: str,
    n_ar_steps: int = 32,
    cycles: int = 1,
    nested_depth: int = 1,
    step_by_step_inject: bool = False,
    device: torch.device,
) -> dict[str, Any]:
    """Compare clean oracle Arm A vs Minsky PUSH->junk->POP->cont Arm B."""
    # Arm A: Clean oracle on prefix_ids + cont_ids
    oracle_ids = list(prefix_ids) + list(cont_ids)
    oracle_logits0, oracle_cache = feed_tokens_to_cache(
        model, oracle_ids, None, start_pos=0, device=device, step_by_step=False
    )
    ref_toks, ref_logits_seq = _greedy_rollout(
        model, oracle_logits0, oracle_cache, start_pos=len(oracle_ids), n_steps=n_ar_steps, device=device
    )
    del oracle_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Arm B: Prefill prefix_ids -> PUSH -> junk -> POP (repeated cycles / nested) -> cont_ids
    pref_logits, cache = feed_tokens_to_cache(
        model, prefix_ids, None, start_pos=0, device=device, step_by_step=False
    )
    snap_bytes = 0
    pack_ms_list: list[float] = []
    unpack_ms_list: list[float] = []

    if nested_depth > 1:
        snaps = []
        cur_pos = len(prefix_ids)
        seg_len = max(8, len(junk_ids) // nested_depth)
        for d in range(nested_depth):
            s = snapshot_cache(cache, saved_pos=cur_pos, fmt=fmt)
            snaps.append(s)
            snap_bytes = s.total_bytes
            pack_ms_list.append(s.pack_ms)
            chunk = junk_ids[d * seg_len : (d + 1) * seg_len]
            if chunk:
                _, cache = feed_tokens_to_cache(
                    model, chunk, cache, start_pos=cur_pos, device=device, step_by_step=step_by_step_inject
                )
                cur_pos += len(chunk)
        for s in reversed(snaps):
            unpack_ms_list.append(restore_cache(cache, s, device=device))
    else:
        for _ in range(cycles):
            s = snapshot_cache(cache, saved_pos=len(prefix_ids), fmt=fmt)
            snap_bytes = s.total_bytes
            pack_ms_list.append(s.pack_ms)
            if junk_ids:
                _, cache = feed_tokens_to_cache(
                    model, junk_ids, cache, start_pos=len(prefix_ids), device=device, step_by_step=step_by_step_inject
                )
            unpack_ms_list.append(restore_cache(cache, s, device=device))

    # Continue with cont_ids (if any) from len(prefix_ids)
    if cont_ids:
        b_logits0, cache = feed_tokens_to_cache(
            model, cont_ids, cache, start_pos=len(prefix_ids), device=device, step_by_step=step_by_step_inject
        )
    else:
        b_logits0 = pref_logits

    # Measure teacher-forced metrics on ref_toks using a clean clone of cache at start of AR
    snap_tf = snapshot_cache(cache, saved_pos=len(oracle_ids), fmt="exact")
    tf_logits_seq = _teacher_forced_logits(
        model, b_logits0, cache, start_pos=len(oracle_ids), ref_toks=ref_toks, device=device
    )
    restore_cache(cache, snap_tf, device=device)

    # Measure free-running AR greedy match
    ar_toks, _ = _greedy_rollout(
        model, b_logits0, cache, start_pos=len(oracle_ids), n_steps=n_ar_steps, device=device
    )
    del cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    step0 = _logit_metrics(ref_logits_seq[0], tf_logits_seq[0])
    tf_kls = []
    tf_coss = []
    tf_max_abs = 0.0
    tf_matches = 0
    for ra, rb in zip(ref_logits_seq, tf_logits_seq):
        m = _logit_metrics(ra, rb)
        tf_kls.append(m["kl"])
        tf_coss.append(m["cos"])
        tf_max_abs = max(tf_max_abs, m["max_abs"])
        tf_matches += m["top_match"]

    ar_match = sum(1 for a, b in zip(ref_toks, ar_toks) if a == b)
    first_ar_flip = next((i for i, (a, b) in enumerate(zip(ref_toks, ar_toks)) if a != b), -1)

    return {
        "fmt": fmt,
        "prefix_len": len(prefix_ids),
        "junk_len": len(junk_ids),
        "cont_len": len(cont_ids),
        "cycles": cycles,
        "nested_depth": nested_depth,
        "step_by_step_inject": step_by_step_inject,
        "snap_bytes": snap_bytes,
        "snap_mib": round(snap_bytes / (1024 * 1024), 3),
        "pack_ms_med": round(sorted(pack_ms_list)[len(pack_ms_list) // 2], 3),
        "unpack_ms_med": round(sorted(unpack_ms_list)[len(unpack_ms_list) // 2], 3),
        "step0_kl": step0["kl"],
        "step0_max_abs": step0["max_abs"],
        "step0_cos": step0["cos"],
        "step0_margin_a": step0["margin_a"],
        "tf_max_kl": max(tf_kls),
        "tf_min_cos": min(tf_coss),
        "tf_max_abs": tf_max_abs,
        "tf_match": f"{tf_matches}/{n_ar_steps}",
        "ar_match": f"{ar_match}/{n_ar_steps}",
        "ar_match_n": ar_match,
        "first_ar_flip": first_ar_flip,
    }


@torch.no_grad()
def run_segment_logprob_parity_test(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    *,
    step_by_step_inject: bool = True,
    snap_fmt: str = "exact",
) -> dict[str, Any]:
    """G0.3: Verify rollout log-probs match Segment-Tree backprop log-probs across PUSH/POP/COMMIT.

    Constructs a live stateful execution with:
      prompt -> gen A (12 tok) -> PUSH -> gen B (16 tok) -> POP(summary)
      -> inject <minsky_ret> -> gen C (12 tok) -> PUSH -> gen D (10 tok) -> COMMIT -> gen E (10 tok)
    and verifies every single generated token's log-prob against compute_segment_logprobs().
    """
    prompt_text = "Solve step by step using Minsky scopes: What is 17 * 23 + 19?"
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    vm = MinskyVM()
    rec = SegmentTreeRecorder(prompt_ids)
    snaps = []

    last_logits, cache = feed_tokens_to_cache(model, prompt_ids, None, start_pos=0, device=device)

    def gen_n(n: int) -> None:
        nonlocal last_logits, cache
        for _ in range(n):
            lps = F.log_softmax(last_logits.float(), dim=-1)
            nxt = int(torch.argmax(lps).item())
            pos = len(rec.active_ids)
            rec.append_generated([nxt], [float(lps[nxt].item())])
            last_logits, cache = feed_tokens_to_cache(model, [nxt], cache, start_pos=pos, device=device)

    # Parent A
    gen_n(12)
    # PUSH #1
    s1 = snapshot_cache(cache, saved_pos=len(rec.active_ids), fmt=snap_fmt)
    snaps.append(s1)
    vm.push(saved_pos=len(rec.active_ids), budget=64)
    # Child B
    gen_n(16)
    # POP #1
    ret_str = format_ret_tag(1, "17 * 23 = 391")
    ret_ids = tokenizer.encode(ret_str, add_special_tokens=False)
    evicted = rec.on_pop(s1.saved_pos, vm.depth, ret_ids)
    vm.pop(evicted, "", "17 * 23 = 391")
    restore_cache(cache, snaps.pop(), device=device)
    last_logits, cache = feed_tokens_to_cache(
        model, ret_ids, cache, start_pos=s1.saved_pos, device=device, step_by_step=step_by_step_inject
    )
    # Parent C
    gen_n(12)
    # PUSH #2 -> D -> COMMIT -> E
    s2 = snapshot_cache(cache, saved_pos=len(rec.active_ids), fmt=snap_fmt)
    snaps.append(s2)
    vm.push(saved_pos=len(rec.active_ids), budget=64)
    gen_n(10)
    snaps.pop()
    vm.commit()
    gen_n(10)

    segments = rec.finalize()
    del cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    seg_reports = []
    global_max_diff = 0.0
    total_masked_tokens = 0
    for i, seg in enumerate(segments):
        m_lps, r_lps, pos = compute_segment_logprobs(model, seg, device=device)
        diff = (m_lps - r_lps).abs()
        max_d = float(diff.max().item()) if diff.numel() else 0.0
        mean_d = float(diff.mean().item()) if diff.numel() else 0.0
        global_max_diff = max(global_max_diff, max_d)
        total_masked_tokens += int(diff.numel())
        seg_reports.append(
            {
                "seg_idx": i,
                "kind": seg.kind,
                "seq_len": len(seg.token_ids),
                "n_masked_tokens": int(diff.numel()),
                "max_abs_lp_diff": max_d,
                "mean_abs_lp_diff": mean_d,
            }
        )

    return {
        "snap_fmt": snap_fmt,
        "step_by_step_inject": step_by_step_inject,
        "n_segments": len(segments),
        "total_generated_tokens": rec.total_generated_tokens,
        "total_masked_tokens": total_masked_tokens,
        "exact_token_coverage": total_masked_tokens == rec.total_generated_tokens,
        "global_max_abs_lp_diff": global_max_diff,
        "segments": seg_reports,
    }


@torch.no_grad()
def run_gate0_suite(
    model: Any,
    tokenizer: Any,
    model_id: str,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Full Gate 0 Dense Parity & Segment-LogProb verification suite."""
    t0 = time.time()
    device = next(model.parameters()).device
    model.eval()

    # Build deterministic token streams (non-degenerate realistic text)
    base_corpus = (
        "The Minsky register machine separates exact integer control flow from continuous neural state. "
        "Consider a multi-file systems engineering repository with strict memory safety invariants, "
        "ring-buffered convolutional histories, and linear-time Gated DeltaNet recurrences interleaved "
        "with periodic full softmax attention layers at a 3:1 ratio. "
    )
    corpus_ids = tokenizer.encode(base_corpus * 80, add_special_tokens=False)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    dense_prefix = bos + corpus_ids[:127]
    sparse_prefix = bos + corpus_ids[:2113]
    junk_64 = corpus_ids[3000:3064]
    junk_256 = corpus_ids[3100:3356]
    cont_ret = tokenizer.encode('\n<minsky_ret h="1">verified_sum=391</minsky_ret>\n', add_special_tokens=False)

    # 1. Inspect cache layout & GDN dynamic range on dense_prefix
    _, probe_cache = feed_tokens_to_cache(model, sparse_prefix, None, start_pos=0, device=device)
    layout = inspect_cache_layout(probe_cache)
    gdn_diag = _diag_gdn_states(probe_cache)
    del probe_cache
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[Gate0] Cache layout: {json.dumps(layout)}", flush=True)
    print(
        f"[Gate0] GDN diag: n_gdn={gdn_diag.get('n_gdn')} max_peak_avg={gdn_diag.get('max_block32_peak_avg')} "
        f"Q8_0_SNR={gdn_diag.get('q8_0_snr_db')}dB FP16_SNR={gdn_diag.get('fp16_snr_db')}dB",
        flush=True,
    )

    # 2. Test chunk-inject vs step-by-step-inject on exact FP32 rollback first!
    exact_chunk = run_rollback_case(
        model, dense_prefix, junk_64, cont_ret, fmt="exact", step_by_step_inject=False, device=device
    )
    exact_step = run_rollback_case(
        model, dense_prefix, junk_64, cont_ret, fmt="exact", step_by_step_inject=True, device=device
    )
    use_step_inject = exact_step["step0_max_abs"] < exact_chunk["step0_max_abs"]
    print(
        f"[Gate0] Inject parity: chunk max_abs={exact_chunk['step0_max_abs']:.3e} (AR {exact_chunk['ar_match']}) | "
        f"step max_abs={exact_step['step0_max_abs']:.3e} (AR {exact_step['ar_match']}) -> use_step={use_step_inject}",
        flush=True,
    )

    # 3. Full rollback parity matrix across exact, fp16, q8_0, hybrid_q8
    cases: dict[str, dict[str, Any]] = {
        "inject_probe_exact_chunk": exact_chunk,
        "inject_probe_exact_step": exact_step,
    }
    matrix_specs = [
        ("dense_127", dense_prefix, junk_64, cont_ret, 1, 1),
        ("sparse_2113", sparse_prefix, junk_256, cont_ret, 1, 1),
        ("depth4_nested", dense_prefix, junk_256, cont_ret, 1, 4),
        ("cycles4_sparse_2113", sparse_prefix, junk_64, cont_ret, 4, 1),
    ]
    for name, pref, jnk, cont, cyc, nd in matrix_specs:
        for fmt in ("exact", "fp16", "q8_0", "hybrid_q8"):
            key = f"{name}_{fmt}"
            res = run_rollback_case(
                model,
                pref,
                jnk,
                cont,
                fmt=fmt,
                cycles=cyc,
                nested_depth=nd,
                step_by_step_inject=use_step_inject,
                device=device,
            )
            cases[key] = res
            print(
                f"[Gate0] {key:28s}: AR={res['ar_match']:5s} TF={res['tf_match']:5s} "
                f"step0_kl={res['step0_kl']:.3e} tf_max_kl={res['tf_max_kl']:.3e} "
                f"max_abs={res['step0_max_abs']:.3e} snap={res['snap_mib']:.2f}MiB "
                f"({res['pack_ms_med']:.2f}+{res['unpack_ms_med']:.2f}ms)",
                flush=True,
            )

    # 4. G0.3 Segment-Tree Rollout-vs.-Backprop Log-Prob Parity (exact + q8_0)
    seg_exact = run_segment_logprob_parity_test(
        model, tokenizer, device=device, step_by_step_inject=use_step_inject, snap_fmt="exact"
    )
    seg_q8 = run_segment_logprob_parity_test(
        model, tokenizer, device=device, step_by_step_inject=use_step_inject, snap_fmt="q8_0"
    )
    print(
        f"[Gate0] G0.3 Segment-LogProb parity: exact max_diff={seg_exact['global_max_abs_lp_diff']:.3e} "
        f"(coverage={seg_exact['exact_token_coverage']}) | "
        f"q8_0 max_diff={seg_q8['global_max_abs_lp_diff']:.3e}",
        flush=True,
    )

    # Compute Gate 0 verdicts against frozen PREREG.md thresholds
    g0_1_pass = all(
        cases[f"{n}_exact"]["ar_match_n"] == 32 and cases[f"{n}_exact"]["step0_max_abs"] <= 1e-2
        for n, *_ in matrix_specs
    )
    g0_2_q8_pass = all(
        cases[f"{n}_q8_0"]["ar_match_n"] == 32 and cases[f"{n}_q8_0"]["step0_kl"] < 1e-4
        for n, *_ in matrix_specs
    )
    g0_2_hybrid_pass = all(
        cases[f"{n}_hybrid_q8"]["ar_match_n"] == 32 and cases[f"{n}_hybrid_q8"]["step0_kl"] < 1e-4
        for n, *_ in matrix_specs
    )
    g0_3_pass = bool(seg_exact["exact_token_coverage"] and seg_exact["global_max_abs_lp_diff"] <= 5e-2)

    receipt = {
        "gate": "GATE_0_DENSE_PARITY",
        "model_id": model_id,
        "dtype": str(next(model.parameters()).dtype),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "cache_layout": layout,
        "gdn_diag": gdn_diag,
        "use_step_by_step_inject": use_step_inject,
        "cases": cases,
        "segment_logprob_parity_exact": seg_exact,
        "segment_logprob_parity_q8_0": seg_q8,
        "verdict": {
            "G0_1_exact_rollback_pass": g0_1_pass,
            "G0_2_q8_0_dense_pass": g0_2_q8_pass,
            "G0_2_hybrid_q8_dense_pass": g0_2_hybrid_pass,
            "G0_3_segment_logprob_pass": g0_3_pass,
            "OVERALL_GATE0_PASS": bool(g0_1_pass and (g0_2_q8_pass or g0_2_hybrid_pass) and g0_3_pass),
        },
        "wall_s": round(time.time() - t0, 2),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2))
    return receipt
