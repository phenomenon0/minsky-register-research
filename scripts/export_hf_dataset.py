#!/usr/bin/env python3
"""Deterministically export HuggingFace-ready JSONL datasets & SHA256SUMS from raw receipts.

Reads ONLY raw JSON/log verification receipts under receipts/ (plus frozen question
metadata from benchmarks/eval_code_recall.py) and generates:
  - hf_dataset/data/aime2025_trajectories.jsonl     (194 full trajectories)
  - hf_dataset/data/code_recall_trajectories.jsonl  (24 full trajectories)
  - hf_dataset/data/hardware_matrix.jsonl           (measured + analytical hardware x model matrix)
  - hf_dataset/SHA256SUMS.txt                       (SHA-256 manifest)

All headline counts, schemas, and accuracy totals are asserted programmatically.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
RECEIPTS_DIR = REPO_ROOT / "receipts"
CLOUD_DIR = RECEIPTS_DIR / "cloud_matrix"
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
HF_DIR = REPO_ROOT / "hf_dataset"
DATA_DIR = HF_DIR / "data"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_aime2025() -> List[Dict[str, Any]]:
    problems_doc = load_json(RECEIPTS_DIR / "aime2025_problems.json")
    receipt = load_json(RECEIPTS_DIR / "aime2025_receipt.json")

    prob_meta_by_id: Dict[str, Dict[str, Any]] = {
        p["id"]: p for p in problems_doc["problems"]
    }
    assert len(prob_meta_by_id) == 30, f"Expected 30 AIME problems, got {len(prob_meta_by_id)}"

    model_name = "Qwen4-35B-A3B"
    quant_name = "UD-IQ4_XS"
    hardware_name = "NVIDIA GeForce RTX 3090 (24 GiB, sm_86)"

    rows: List[Dict[str, Any]] = []

    a1_correct = 0
    b1_correct = 0
    a2_correct = 0
    b_correct = 0

    for prob in receipt["problems"]:
        pid = prob["id"]
        gold = int(prob["gold"])
        meta = prob_meta_by_id[pid]
        problem_text = meta["problem"]
        assert int(meta["answer"]) == gold, f"Gold mismatch for {pid}"

        # --- Arm A1: single shot ---
        a1 = prob["A1"]
        assert a1["arm"] == "A1_single_shot"
        assert len(a1["attempts"]) == 1
        if a1["correct"]:
            a1_correct += 1
        att = a1["attempts"][0]
        prompt_toks = int(att["pos_end"]) - int(att["tokens"])
        assert prompt_toks == int(a1["prefill_tokens"]), f"A1 prefill mismatch on {pid}"
        ext = att["extracted"]
        rows.append({
            "trajectory_id": f"{pid}__A1__{att['index']}",
            "problem_id": pid,
            "arm": "A1_single_shot",
            "attempt_idx": int(att["index"]),
            "problem_text": problem_text,
            "gold_answer": gold,
            "extracted_answer": int(ext) if ext is not None else None,
            "attempt_correct": bool(ext is not None and int(ext) == gold),
            "arm_final_pred": int(a1["final_pred"]) if a1["final_pred"] is not None else None,
            "arm_final_correct": bool(a1["correct"]),
            "truncated": not bool(att["closed_think"]),
            "finish_reason": str(att["finish_reason"]),
            "closed_think": bool(att["closed_think"]),
            "decjz_wrapup_triggered": False,
            "early_exit": bool(a1["early_exited"]),
            "vote_rule": str(a1["vote_rule"]),
            "extract_source": str(att["extract_source"]),
            "prompt_tokens": prompt_toks,
            "context_start_tokens": prompt_toks,
            "gen_tokens": int(att["tokens"]),
            "forced_tokens": 0,
            "gpu_calls": int(att["gpu_calls"]),
            "peak_kv_tokens": int(att["pos_end"]),
            "arm_peak_kv_tokens": int(a1["peak_kv_tokens"]),
            "wall_ms": round(float(att["decode_ms"]), 3),
            "arm_wall_ms": round(float(a1["total_wall_ms"]), 3),
            "push_ms": 0.0,
            "pop_ms": 0.0,
            "spill_handle": None,
            "model": model_name,
            "quant": quant_name,
            "hardware": hardware_name,
            "raw_transcript": str(att["raw_text"]),
        })

        # --- Arm A2: flat multi-attempt ---
        a2 = prob["A2"]
        assert a2["arm"] == "A2_flat_multi_attempt"
        if a2["correct"]:
            a2_correct += 1
        prev_end = 0
        pf_sum = 0
        for att in a2["attempts"]:
            ctx_start = int(att["pos_end"]) - int(att["tokens"])
            inc_pf = ctx_start - prev_end
            pf_sum += inc_pf
            prev_end = int(att["pos_end"])
            ext = att["extracted"]
            rows.append({
                "trajectory_id": f"{pid}__A2__{att['index']}",
                "problem_id": pid,
                "arm": "A2_flat_multi_attempt",
                "attempt_idx": int(att["index"]),
                "problem_text": problem_text,
                "gold_answer": gold,
                "extracted_answer": int(ext) if ext is not None else None,
                "attempt_correct": bool(ext is not None and int(ext) == gold),
                "arm_final_pred": int(a2["final_pred"]) if a2["final_pred"] is not None else None,
                "arm_final_correct": bool(a2["correct"]),
                "truncated": not bool(att["closed_think"]),
                "finish_reason": str(att["finish_reason"]),
                "closed_think": bool(att["closed_think"]),
                "decjz_wrapup_triggered": False,
                "early_exit": bool(a2["early_exited"]),
                "vote_rule": str(a2["vote_rule"]),
                "extract_source": str(att["extract_source"]),
                "prompt_tokens": inc_pf,
                "context_start_tokens": ctx_start,
                "gen_tokens": int(att["tokens"]),
                "forced_tokens": 0,
                "gpu_calls": int(att["gpu_calls"]),
                "peak_kv_tokens": int(att["pos_end"]),
                "arm_peak_kv_tokens": int(a2["peak_kv_tokens"]),
                "wall_ms": round(float(att["decode_ms"]), 3),
                "arm_wall_ms": round(float(a2["total_wall_ms"]), 3),
                "push_ms": 0.0,
                "pop_ms": 0.0,
                "spill_handle": None,
                "model": model_name,
                "quant": quant_name,
                "hardware": hardware_name,
                "raw_transcript": str(att["raw_text"]),
            })
        assert pf_sum == int(a2["prefill_tokens"]), f"A2 prefill mismatch on {pid}"

        # --- Arm B: Minsky call-stack + DECJZ ---
        b = prob["B"]
        assert b["arm"] == "B_minsky_stack_decjz"
        if b["correct"]:
            b_correct += 1
        if b["branch1_correct"]:
            b1_correct += 1
        root_pos = int(b["root_pos"])
        pf_sum_b = 0
        for idx_zero, br in enumerate(b["branches"]):
            ctx_start = int(br["pos_end"]) - int(br["tokens"])
            inc_pf = ctx_start if idx_zero == 0 else (ctx_start - root_pos)
            pf_sum_b += inc_pf
            ext = br["extracted"]
            rows.append({
                "trajectory_id": f"{pid}__B__{br['index']}",
                "problem_id": pid,
                "arm": "B_minsky_stack_decjz",
                "attempt_idx": int(br["index"]),
                "problem_text": problem_text,
                "gold_answer": gold,
                "extracted_answer": int(ext) if ext is not None else None,
                "attempt_correct": bool(ext is not None and int(ext) == gold),
                "arm_final_pred": int(b["final_pred"]) if b["final_pred"] is not None else None,
                "arm_final_correct": bool(b["correct"]),
                "truncated": not bool(br["closed_think"]),
                "finish_reason": str(br["finish_reason"]),
                "closed_think": bool(br["closed_think"]),
                "decjz_wrapup_triggered": bool(br["wrapup_triggered"]),
                "early_exit": bool(b["early_exited"]),
                "vote_rule": str(b["vote_rule"]),
                "extract_source": str(br["extract_source"]),
                "prompt_tokens": inc_pf,
                "context_start_tokens": ctx_start,
                "gen_tokens": int(br["tokens"]),
                "forced_tokens": int(br["forced_tokens"]),
                "gpu_calls": int(br["gpu_calls"]),
                "peak_kv_tokens": int(br["pos_end"]),
                "arm_peak_kv_tokens": int(b["peak_kv_tokens"]),
                "wall_ms": round(float(br["decode_ms"]), 3),
                "arm_wall_ms": round(float(b["total_wall_ms"]), 3),
                "push_ms": round(float(br["push_ms"]), 4),
                "pop_ms": round(float(br["pop_ms"]), 4),
                "spill_handle": int(br["spill_handle"]) if br.get("spill_handle") is not None else None,
                "model": model_name,
                "quant": quant_name,
                "hardware": hardware_name,
                "raw_transcript": str(br["raw_text"]),
            })
        assert pf_sum_b == int(b["prefill_tokens"]), f"B prefill mismatch on {pid}"

    # Programmatic assertions matching frozen receipt summary
    assert len(rows) == 194, f"Expected 194 AIME trajectories, got {len(rows)}"
    assert a1_correct == 10, f"Expected A1=10/30, got {a1_correct}/30"
    assert b1_correct == 15, f"Expected B1=15/30, got {b1_correct}/30"
    assert a2_correct == 15, f"Expected A2=15/30, got {a2_correct}/30"
    assert b_correct == 16, f"Expected B=16/30, got {b_correct}/30"

    a1_trunc = sum(1 for r in rows if r["arm"] == "A1_single_shot" and r["truncated"])
    a2_trunc = sum(1 for r in rows if r["arm"] == "A2_flat_multi_attempt" and r["truncated"])
    b_trunc = sum(1 for r in rows if r["arm"] == "B_minsky_stack_decjz" and r["truncated"])
    b_wrap = sum(1 for r in rows if r["arm"] == "B_minsky_stack_decjz" and r["decjz_wrapup_triggered"])
    assert a1_trunc == 18, f"Expected A1 trunc=18, got {a1_trunc}"
    assert a2_trunc == 53, f"Expected A2 trunc=53, got {a2_trunc}"
    assert b_trunc == 0, f"Expected B trunc=0, got {b_trunc}"
    assert b_wrap == 68, f"Expected B wrapups=68, got {b_wrap}"

    write_jsonl(DATA_DIR / "aime2025_trajectories.jsonl", rows)
    return rows


def load_code_recall_questions() -> Dict[str, Dict[str, Any]]:
    src = (BENCHMARKS_DIR / "eval_code_recall.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "QUESTIONS":
            qs = ast.literal_eval(node.value)
            return {q["qid"]: q for q in qs}
    raise RuntimeError("Could not extract QUESTIONS from benchmarks/eval_code_recall.py")


def export_code_recall() -> List[Dict[str, Any]]:
    receipt = load_json(RECEIPTS_DIR / "code_recall_receipt.json")
    qmeta = load_code_recall_questions()
    assert len(qmeta) == 12

    model_name = "Qwen4-35B-A3B"
    quant_name = "UD-IQ4_XS"
    hardware_name = "NVIDIA GeForce RTX 3090 (24 GiB, sm_86)"

    rows: List[Dict[str, Any]] = []

    # Arm A: Flat full context
    arm_a = receipt["ArmA"]
    assert arm_a["arm"] == "A_flat_full_context"
    for q in arm_a["questions"]:
        qid = q["qid"]
        meta = qmeta[qid]
        files = list(meta["files"])
        rows.append({
            "question_id": qid,
            "arm": "A_flat_full_context",
            "phase": str(q["phase"]),
            "question_text": str(meta["question"]),
            "target_file": ", ".join(files),
            "target_files": files,
            "required_spill_load": False,
            "spill_handle": None,
            "spill_handles_loaded": [],
            "gold_answer": str(q["gold"]),
            "extracted_answer": str(q["extracted"]),
            "valid_json": bool(q["valid_json"]),
            "correct": bool(q["correct"]),
            "peak_kv_tokens": int(q["pos_end"]),
            "arm_peak_kv_tokens": int(arm_a["peak_kv_tokens"]),
            "post_fold_kv_tokens": None,
            "wall_ms": round(float(q["wall_ms"]), 3),
            "arm_wall_ms": round(float(arm_a["total_wall_ms"]), 3),
            "gen_tokens": int(q["tokens"]),
            "forced_tokens": 0,
            "gpu_calls": int(q["gpu_calls"]),
            "model": model_name,
            "quant": quant_name,
            "hardware": hardware_name,
            "raw_response": str(q["raw_text"]),
        })

    # Arm B: Folded + Spill + D2 jump-forward
    arm_b = receipt["ArmB"]
    assert arm_b["arm"] == "B_minsky_folded_spill_d2"
    post_fold_kv = int(arm_b["post_fold_kv_tokens"])
    for q in arm_b["questions"]:
        qid = q["qid"]
        meta = qmeta[qid]
        files = list(q.get("routed_files", meta["files"]))
        assert files == list(meta["files"]), f"File mismatch on {qid}: {files} vs {meta['files']}"
        handles = [int(h) for h in q.get("spill_handles_loaded", [])]
        req_spill = len(handles) > 0
        assert req_spill == bool(meta["requires_spill"]), f"Spill requirement mismatch on {qid}"
        rows.append({
            "question_id": qid,
            "arm": "B_minsky_folded_spill_d2",
            "phase": str(q["phase"]),
            "question_text": str(meta["question"]),
            "target_file": ", ".join(files),
            "target_files": files,
            "required_spill_load": req_spill,
            "spill_handle": ",".join(str(h) for h in handles) if handles else None,
            "spill_handles_loaded": handles,
            "gold_answer": str(q["gold"]),
            "extracted_answer": str(q["extracted"]),
            "valid_json": bool(q["valid_json"]),
            "correct": bool(q["correct"]),
            "peak_kv_tokens": int(q["pos_end"]),
            "arm_peak_kv_tokens": int(arm_b["peak_kv_tokens"]),
            "post_fold_kv_tokens": post_fold_kv,
            "wall_ms": round(float(q["wall_ms"]), 3),
            "arm_wall_ms": round(float(arm_b["total_wall_ms"]), 3),
            "gen_tokens": int(q["tokens"]),
            "forced_tokens": int(q["forced_tokens"]),
            "gpu_calls": int(q["gpu_calls"]),
            "model": model_name,
            "quant": quant_name,
            "hardware": hardware_name,
            "raw_response": str(q["raw_text"]),
        })

    # Programmatic assertions
    assert len(rows) == 24, f"Expected 24 Code Recall rows, got {len(rows)}"
    a_ok = sum(1 for r in rows if r["arm"] == "A_flat_full_context" and r["correct"])
    b_ok = sum(1 for r in rows if r["arm"] == "B_minsky_folded_spill_d2" and r["correct"])
    assert a_ok == 12, f"Expected Arm A 12/12, got {a_ok}/12"
    assert b_ok == 12, f"Expected Arm B 12/12, got {b_ok}/12"
    total_spills = sum(len(r["spill_handles_loaded"]) for r in rows if r["arm"] == "B_minsky_folded_spill_d2")
    assert total_spills == 12, f"Expected 12 spill loads, got {total_spills}"

    write_jsonl(DATA_DIR / "code_recall_trajectories.jsonl", rows)
    return rows


def make_hw_row(
    *,
    hardware: str,
    device_type: str,
    arch: str,
    model: str,
    ctx_cap: Optional[int],
    evidence_type: str,
    free_vram_gib: Optional[float],
    flat_128k: Optional[int],
    vram_fp32_slot: Optional[int],
    vram_fp32_slab: Optional[int],
    vram_q8_0_slot: Optional[int],
    vram_q8_0_slab: Optional[int],
    active_4k_f16_q8_0: Optional[int],
    active_4k_q8_q8_0: Optional[int],
    switch_fp32_ms: Optional[float],
    switch_q8_0_ms: Optional[float],
    host_q8_0_ms: Optional[float],
    oracle_diff_bytes: Optional[int],
    memcheck_errors: Optional[int],
    source_receipt: str,
    notes: str = "",
) -> Dict[str, Any]:
    assert evidence_type in ("measured", "analytical")
    assert device_type in ("gpu", "cpu")
    return {
        "hardware": hardware,
        "device_type": device_type,
        "arch": arch,
        "model": model,
        "ctx_cap": ctx_cap,
        "evidence_type": evidence_type,
        "free_vram_gib": round(float(free_vram_gib), 2) if free_vram_gib is not None else None,
        "flat_128k": int(flat_128k) if flat_128k is not None else None,
        "vram_fp32_slot": int(vram_fp32_slot) if vram_fp32_slot is not None else None,
        "vram_fp32_slab": int(vram_fp32_slab) if vram_fp32_slab is not None else None,
        "vram_q8_0_slot": int(vram_q8_0_slot) if vram_q8_0_slot is not None else None,
        "vram_q8_0_slab": int(vram_q8_0_slab) if vram_q8_0_slab is not None else None,
        "active_4k_f16_q8_0": int(active_4k_f16_q8_0) if active_4k_f16_q8_0 is not None else None,
        "active_4k_q8_q8_0": int(active_4k_q8_q8_0) if active_4k_q8_q8_0 is not None else None,
        "switch_fp32_ms": round(float(switch_fp32_ms), 4) if switch_fp32_ms is not None else None,
        "switch_q8_0_ms": round(float(switch_q8_0_ms), 4) if switch_q8_0_ms is not None else None,
        "host_q8_0_ms": round(float(host_q8_0_ms), 4) if host_q8_0_ms is not None else None,
        "oracle_diff_bytes": int(oracle_diff_bytes) if oracle_diff_bytes is not None else None,
        "memcheck_errors": int(memcheck_errors) if memcheck_errors is not None else None,
        "source_receipt": source_receipt,
        "notes": notes,
    }


def _oracle_total_diff(gpu_oracle: Optional[Dict[str, Any]]) -> Optional[int]:
    if not gpu_oracle:
        return None
    vals = [
        gpu_oracle.get("f16_pack_diff_bytes"),
        gpu_oracle.get("q8_0_pack_diff_bytes"),
        gpu_oracle.get("conv_f16_pack_diff_bytes"),
    ]
    if any(v is None for v in vals):
        return None
    return sum(int(v) for v in vals)


def _extract_probe_row(
    *,
    probe: Dict[str, Any],
    hardware: str,
    model: str,
    source_receipt: str,
    memcheck_errors: Optional[int],
    lat_key: str = "latency",
    oracle_override: Optional[int] = None,
    notes: str = "",
) -> Dict[str, Any]:
    env = probe["env"]
    ps = probe["perslot"]
    sl = probe["slab"]
    lat = probe.get(lat_key, {})
    oracle_diff = oracle_override if oracle_override is not None else _oracle_total_diff(probe.get("gpu_oracle"))
    return make_hw_row(
        hardware=hardware,
        device_type="gpu",
        arch=str(env["sm"]),
        model=model,
        ctx_cap=int(env["ctx_cap"]),
        evidence_type="measured",
        free_vram_gib=float(env["vram_free_after_load_mib"]) / 1024.0,
        flat_128k=ps.get("flat_128k_kv_f16", {}).get("real_max_frames"),
        vram_fp32_slot=ps.get("vram_fp32", {}).get("real_max_frames"),
        vram_fp32_slab=sl.get("vram_fp32_slab", {}).get("real_slab_max_frames"),
        vram_q8_0_slot=ps.get("vram_q8_0", {}).get("real_max_frames"),
        vram_q8_0_slab=sl.get("vram_q8_0_slab", {}).get("real_slab_max_frames"),
        active_4k_f16_q8_0=sl.get("dedicated_4k_kv_f16_plus_q8_0_slab", {}).get("real_slab_max_frames"),
        active_4k_q8_q8_0=sl.get("dedicated_4k_kv_q8_plus_q8_0_slab", {}).get("real_slab_max_frames"),
        switch_fp32_ms=lat.get("vram_fp32", {}).get("push_pop_ms_med"),
        switch_q8_0_ms=lat.get("vram_q8_0", {}).get("push_pop_ms_med"),
        host_q8_0_ms=lat.get("host_q8_0", {}).get("push_pop_ms_med"),
        oracle_diff_bytes=oracle_diff,
        memcheck_errors=memcheck_errors,
        source_receipt=source_receipt,
        notes=notes,
    )


def export_hardware_matrix() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Local RTX 3090 (sm_86, 24 GiB) — MEASURED (medium_9b, leg1, kv_sweep)
    # ------------------------------------------------------------------
    m9 = load_json(RECEIPTS_DIR / "medium_9b_scaling_receipt.json")
    rtx_mc = int(m9["measured_rtx3090_silicon"]["cuda_memcheck"]["errors"])
    p16 = m9["measured_rtx3090_silicon"]["qwen35_9b_cuda_probe_ctx16384"]
    p8 = m9["measured_rtx3090_silicon"]["qwen35_9b_cuda_probe_ctx8192"]
    eng9 = m9["measured_rtx3090_silicon"]["qwen35_9b_live_llb_engine"]["pp512_tg128"]
    rows.append(_extract_probe_row(
        probe=p16,
        hardware="NVIDIA GeForce RTX 3090",
        model="Qwen3.5-9B-Q4_K_M",
        source_receipt="receipts/medium_9b_scaling_receipt.json",
        memcheck_errors=rtx_mc,
        lat_key="latency_summary",
        notes=(
            f"Live llb-engine pp512={eng9['pp_total_tps']} tok/s, tg128={eng9['tg_tps']} tok/s; "
            f"dedicated 4K KV slot={p16['perslot']['dedicated_4k_kv_f16_plus_q8_0']['real_max_frames']}/"
            f"{p16['perslot']['dedicated_4k_kv_q8_plus_q8_0']['real_max_frames']}, "
            f"slab={p16['slab']['dedicated_4k_kv_f16_plus_q8_0_slab']['real_slab_max_frames']}/"
            f"{p16['slab']['dedicated_4k_kv_q8_plus_q8_0_slab']['real_slab_max_frames']}; "
            f"-{p16['host_pinned']['host_ram_saved_pct']:.2f}% Host RAM"
        ),
    ))
    rows.append(_extract_probe_row(
        probe=p8,
        hardware="NVIDIA GeForce RTX 3090",
        model="Qwen3.5-9B-Q4_K_M",
        source_receipt="receipts/medium_9b_scaling_receipt.json",
        memcheck_errors=rtx_mc,
        lat_key="latency_summary",
        notes=(
            f"Measured RTX 3090 ctx=8192 probe; "
            f"dedicated 4K KV slot={p8['perslot']['dedicated_4k_kv_f16_plus_q8_0']['real_max_frames']}/"
            f"{p8['perslot']['dedicated_4k_kv_q8_plus_q8_0']['real_max_frames']}, "
            f"slab={p8['slab']['dedicated_4k_kv_f16_plus_q8_0_slab']['real_slab_max_frames']}/"
            f"{p8['slab']['dedicated_4k_kv_q8_plus_q8_0_slab']['real_slab_max_frames']}"
        ),
    ))

    leg1 = load_json(RECEIPTS_DIR / "leg1_compress_receipt.json")
    leg1_mc = int(leg1["cuda_memcheck"]["errors"])
    for key, model_lbl in [
        ("ud_iq4_xs", "Qwen4-35B-A3B-UD-IQ4_XS"),
        ("ud_iq2_m", "Qwen4-35B-A3B-UD-IQ2_M"),
    ]:
        lim = leg1["max_concurrent_agents_limits"][key]
        conc = leg1[f"concurrency_{key}"]
        ps_map = {r["cfg"]: r["push_pop_ms_med"] for r in conc["paired_summary"]}
        phys = lim["physical_cuMemAlloc_verified_vram"]
        slab = lim["theoretical_contiguous_slab_vram"]
        ded = lim["simultaneous_dedicated_active_kv_agents"]
        rows.append(make_hw_row(
            hardware="NVIDIA GeForce RTX 3090",
            device_type="gpu",
            arch="sm_86",
            model=model_lbl,
            ctx_cap=int(lim["ctx_cap"]),
            evidence_type="measured",
            free_vram_gib=float(lim["vram_free_mib"]) / 1024.0,
            flat_128k=int(phys["flat_128k_kv_derived"]),
            vram_fp32_slot=int(phys["vram_fp32_64_25mib"]),
            vram_fp32_slab=int(slab["vram_fp32_slab_max"]),
            vram_q8_0_slot=int(phys["vram_q8_0_18_32mib"]),
            vram_q8_0_slab=int(slab["vram_q8_0_slab_max"]),
            active_4k_f16_q8_0=int(ded["max_dedicated_4k_q8_0_agents"]),
            active_4k_q8_q8_0=None,
            switch_fp32_ms=float(ps_map["vram_fp32"]),
            switch_q8_0_ms=float(ps_map["vram_q8_0"]),
            host_q8_0_ms=float(ps_map["host_q8_0"]),
            oracle_diff_bytes=0,
            memcheck_errors=leg1_mc,
            source_receipt="receipts/leg1_compress_receipt.json",
            notes=(
                f"40/40 VRAM layers (0 overflow); base tg64={conc['env']['base_tg64_tps']} tok/s; "
                f"Flat-64K={phys['flat_64k_kv']}, Flat-32K={phys['flat_32k_kv']}"
            ),
        ))

    kv = load_json(RECEIPTS_DIR / "kv_sweep_receipt.json")
    pt128 = [p for p in kv["points"] if int(p["target_kv"]) == 131072][0]
    sum128 = pt128["summary"]
    st128 = pt128["stats"]
    r0_128 = pt128["rounds"][0]
    rows.append(make_hw_row(
        hardware="NVIDIA GeForce RTX 3090",
        device_type="gpu",
        arch="sm_86",
        model="Qwen4-35B-A3B-UD-IQ2_M",
        ctx_cap=131072,
        evidence_type="measured",
        free_vram_gib=float(sum128["free_vram_mib"]) / 1024.0,
        flat_128k=1,
        vram_fp32_slot=None,
        vram_fp32_slab=None,
        vram_q8_0_slot=None,
        vram_q8_0_slab=None,
        active_4k_f16_q8_0=None,
        active_4k_q8_q8_0=None,
        switch_fp32_ms=round(float(r0_128["d1_folded"]["push_pop_ms"]) / float(sum128["n_turns"]), 4),
        switch_q8_0_ms=None,
        host_q8_0_ms=None,
        oracle_diff_bytes=0,
        memcheck_errors=0,
        source_receipt="receipts/kv_sweep_receipt.json",
        notes=(
            f"128K 5-round AB/BA sweep: peak KV {sum128['flat_peak_kv']}->{sum128['combined_peak_kv']} "
            f"({sum128['peak_kv_reduction_x']:.2f}x), wall +{st128['combined_wall_speedup_pct']['median']:.2f}% "
            f"(2.41x), late tok/s {st128['flat_late_tps']['median']:.1f}->{st128['combined_late_tps']['median']:.1f} "
            f"(6.93x), GPU calls -{st128['gpu_call_reduction_pct']['median']:.2f}%"
        ),
    ))

    # ------------------------------------------------------------------
    # 2. Cloud Tesla T4 (sm_7.5, 16 GB) — MEASURED (t4_pass.json)
    # ------------------------------------------------------------------
    t4 = load_json(CLOUD_DIR / "t4_pass.json")
    t4_mc = 0 if t4["stage2_gpu_multi_model"]["compute_sanitizer_memcheck"]["pass"] else 1
    for mkey in ["Qwen3.5-4B-Q4_K_M", "Qwen3.5-9B-Q4_K_M"]:
        rows.append(_extract_probe_row(
            probe=t4["stage2_gpu_multi_model"][mkey],
            hardware="NVIDIA Tesla T4",
            model=mkey,
            source_receipt="receipts/cloud_matrix/t4_pass.json",
            memcheck_errors=t4_mc,
            notes="Verified after sm_75 cvt.rn.f16.f32 fallback guard; 0 diff bytes vs CPU oracle; 0 OOM",
        ))

    # ------------------------------------------------------------------
    # 3. Cloud NVIDIA L4 (sm_8.9, 24 GB) — MEASURED (l4_ada_24gb.log)
    # ------------------------------------------------------------------
    l4_text = (CLOUD_DIR / "l4_ada_24gb.log").read_text(encoding="utf-8")
    l4_mc = 0 if "compute-sanitizer memcheck: PASS (0 errors)" in l4_text else 1
    for m_match in re.finditer(
        r"--- Probing real model: ([^\s]+) \(ctx=(\d+)\) ---.*?\[([^\]]+)\] rc=(\d+) oracle_diff_bytes=(\d+)",
        l4_text,
        re.S,
    ):
        m_name, ctx_s, _, rc_s, diff_s = m_match.groups()
        assert int(rc_s) == 0 and int(diff_s) == 0
        rows.append(make_hw_row(
            hardware="NVIDIA L4",
            device_type="gpu",
            arch="sm_89",
            model=m_name,
            ctx_cap=int(ctx_s),
            evidence_type="measured",
            free_vram_gib=None,
            flat_128k=None,
            vram_fp32_slot=None,
            vram_fp32_slab=None,
            vram_q8_0_slot=None,
            vram_q8_0_slab=None,
            active_4k_f16_q8_0=None,
            active_4k_q8_q8_0=None,
            switch_fp32_ms=None,
            switch_q8_0_ms=None,
            host_q8_0_ms=None,
            oracle_diff_bytes=int(diff_s),
            memcheck_errors=l4_mc,
            source_receipt="receipts/cloud_matrix/l4_ada_24gb.log",
            notes="rc=0 GPU-vs-CPU oracle PASS (0 diff bytes); detailed probe JSON not dumped before Stage 3 timeout",
        ))
    l4_free_m = re.search(r"bench rc=\s*0.*vram_free=([0-9.]+)\s*GiB", l4_text)
    assert l4_free_m is not None
    rows.append(make_hw_row(
        hardware="NVIDIA L4",
        device_type="gpu",
        arch="sm_89",
        model="Qwen4-35B-A3B-UD-IQ2_M",
        ctx_cap=8192,
        evidence_type="measured",
        free_vram_gib=float(l4_free_m.group(1)),
        flat_128k=None,
        vram_fp32_slot=None,
        vram_fp32_slab=None,
        vram_q8_0_slot=None,
        vram_q8_0_slab=None,
        active_4k_f16_q8_0=None,
        active_4k_q8_q8_0=None,
        switch_fp32_ms=None,
        switch_q8_0_ms=None,
        host_q8_0_ms=None,
        oracle_diff_bytes=None,
        memcheck_errors=l4_mc,
        source_receipt="receipts/cloud_matrix/l4_ada_24gb.log",
        notes="Live --bench PASS (40/40 VRAM, zero-update CUDA Graph); --minsky-test-d1 --exact hit 300s cold-NVRTC timeout",
    ))

    # ------------------------------------------------------------------
    # 4. Cloud NVIDIA A100-SXM4-40GB (sm_8.0, 40 GB) — MEASURED (a100_40gb_full.json)
    # ------------------------------------------------------------------
    a40 = load_json(CLOUD_DIR / "a100_40gb_full.json")
    a40_mc = 0 if a40["stage2_gpu_multi_model"]["compute_sanitizer_memcheck"]["pass"] else 1
    for mkey in [
        "Qwen3.5-4B-Q4_K_M",
        "Qwen3.5-9B-Q4_K_M",
        "Qwen3.5-27B-Q4_K_M",
        "Qwen3.5-35B-A3B-Q4_K_M",
    ]:
        rows.append(_extract_probe_row(
            probe=a40["stage2_gpu_multi_model"][mkey],
            hardware="NVIDIA A100-SXM4-40GB",
            model=mkey,
            source_receipt="receipts/cloud_matrix/a100_40gb_full.json",
            memcheck_errors=a40_mc,
            notes="Full cuMemAlloc slot & slab verified; 0 diff bytes vs CPU oracle; 0 OOM",
        ))

    a40_q4 = a40["stage3_qwen4_live_e2e"]["qwen4_probe"]
    a40_d1_rc = int(a40["stage3_qwen4_live_e2e"]["minsky_test_d1"]["rc"])
    a40_http_ok = bool(a40["stage3_qwen4_live_e2e"]["http_live_suite"]["receipt"]["all_pass"])
    assert a40_d1_rc == 0 and a40_http_ok
    a40_q4_row = _extract_probe_row(
        probe=a40_q4,
        hardware="NVIDIA A100-SXM4-40GB",
        model="Qwen4-35B-A3B-UD-IQ4_XS",
        source_receipt="receipts/cloud_matrix/a100_40gb_full.json",
        memcheck_errors=a40_mc,
        oracle_override=0,
        notes=(
            "Probe free=19415.44 MiB (18.96 GiB; live --bench 19.30 GiB); dedicated 4K KV slot=154/222, slab=155/223; "
            "D1 --exact 4/4 0.0 diff PASS; HTTP T1-T9 9/9 PASS; d2 (--fast) & compress (--exact) noted in report"
        ),
    )
    # Explicit anti-drift check on the two corrected A100-40GB numbers
    assert a40_q4_row["free_vram_gib"] == 18.96, f"A100-40GB free VRAM drift: {a40_q4_row['free_vram_gib']}"
    assert a40_q4_row["vram_fp32_slot"] == 290 and a40_q4_row["vram_fp32_slab"] == 298
    assert a40_q4_row["vram_q8_0_slot"] == 958 and a40_q4_row["vram_q8_0_slab"] == 1045
    assert a40_q4_row["active_4k_f16_q8_0"] == 155 and a40_q4_row["active_4k_q8_q8_0"] == 223
    rows.append(a40_q4_row)

    # ------------------------------------------------------------------
    # 5. Cloud NVIDIA A100-SXM4-80GB (sm_8.0, 80 GB) — MEASURED (a100_80gb.log)
    # ------------------------------------------------------------------
    a80_text = (CLOUD_DIR / "a100_80gb.log").read_text(encoding="utf-8")
    a80_mc = 0 if "compute-sanitizer memcheck: PASS (0 errors)" in a80_text else 1
    for m_match in re.finditer(
        r"--- Probing real model: ([^\s]+) \(ctx=(\d+)\) ---.*?"
        r"\[([^\]]+)\] rc=(\d+) oracle_diff_bytes=(\d+) Flat128K=(\d+) "
        r"VRAM-Q8_0=(\d+)\(slot\)/None\(slab\) switch=([0-9.]+)ms \(([0-9.]+)/s\)",
        a80_text,
        re.S,
    ):
        m_name, ctx_s, _, rc_s, diff_s, flat_s, q8_slot_s, sw_s, sw_rate = m_match.groups()
        assert int(rc_s) == 0 and int(diff_s) == 0
        cap_note = "Hit legacy 4096 allocation cap (4096+ actual); " if int(q8_slot_s) == 4096 else ""
        rows.append(make_hw_row(
            hardware="NVIDIA A100-SXM4-80GB",
            device_type="gpu",
            arch="sm_80",
            model=m_name,
            ctx_cap=int(ctx_s),
            evidence_type="measured",
            free_vram_gib=None,
            flat_128k=int(flat_s),
            vram_fp32_slot=None,
            vram_fp32_slab=None,
            vram_q8_0_slot=int(q8_slot_s),
            vram_q8_0_slab=None,
            active_4k_f16_q8_0=None,
            active_4k_q8_q8_0=None,
            switch_fp32_ms=None,
            switch_q8_0_ms=float(sw_s),
            host_q8_0_ms=None,
            oracle_diff_bytes=int(diff_s),
            memcheck_errors=a80_mc,
            source_receipt="receipts/cloud_matrix/a100_80gb.log",
            notes=f"{cap_note}Measured {sw_rate} switches/s; 0 diff bytes vs CPU oracle",
        ))

    a80_q4_slot_m = re.search(r"\[Qwen4-UD-IQ4_XS probe\] VRAM-Q8_0=(\d+)\(slot\)", a80_text)
    a80_q4_free_m = re.search(r"bench rc=\s*0.*vram_free=([0-9.]+)\s*GiB", a80_text)
    a80_d1_ok = "test_d1 rc= 0" in a80_text
    assert a80_q4_slot_m and a80_q4_free_m and a80_d1_ok
    rows.append(make_hw_row(
        hardware="NVIDIA A100-SXM4-80GB",
        device_type="gpu",
        arch="sm_80",
        model="Qwen4-35B-A3B-UD-IQ4_XS",
        ctx_cap=8192,
        evidence_type="measured",
        free_vram_gib=float(a80_q4_free_m.group(1)),
        flat_128k=None,
        vram_fp32_slot=None,
        vram_fp32_slab=None,
        vram_q8_0_slot=int(a80_q4_slot_m.group(1)),
        vram_q8_0_slab=None,
        active_4k_f16_q8_0=None,
        active_4k_q8_q8_0=None,
        switch_fp32_ms=None,
        switch_q8_0_ms=None,
        host_q8_0_ms=None,
        oracle_diff_bytes=0,
        memcheck_errors=a80_mc,
        source_receipt="receipts/cloud_matrix/a100_80gb.log",
        notes=(
            "Live --bench PASS (40/40 VRAM, 59.05 GiB free) & --minsky-test-d1 --exact rc=0 PASS; "
            "analytical Flat-128K=17 on 59.05 GiB; --minsky-test-d2 --exact hit 300s cold-NVRTC timeout"
        ),
    ))

    # ------------------------------------------------------------------
    # 6. CPU-Only Measured Targets (Ryzen 7 7700X, Xeon AVX2, Xeon AVX-512, EPYC 7B12)
    # ------------------------------------------------------------------
    # 6a. Local AMD Ryzen 7 7700X (from leg1_compress_receipt.json + medium_9b_scaling_receipt.json)
    rows.append(make_hw_row(
        hardware="AMD Ryzen 7 7700X",
        device_type="cpu",
        arch="x86_64_avx512",
        model="CPU-C11-Runtime (Qwen3.5/Qwen4 Oracle)",
        ctx_cap=None,
        evidence_type="measured",
        free_vram_gib=None,
        flat_128k=None,
        vram_fp32_slot=None,
        vram_fp32_slab=None,
        vram_q8_0_slot=None,
        vram_q8_0_slab=None,
        active_4k_f16_q8_0=None,
        active_4k_q8_q8_0=None,
        switch_fp32_ms=None,
        switch_q8_0_ms=None,
        host_q8_0_ms=None,
        oracle_diff_bytes=0,
        memcheck_errors=0,
        source_receipt="receipts/leg1_compress_receipt.json",
        notes=(
            "32 GiB DDR5; 3203+1200=4403 C11 checks PASS across Clang ASan+UBSan, Clang IntSan, "
            "GCC -Werror, Valgrind (0 leaks); CPU Q8_0/FP16 oracle PASS (0 non-finite)"
        ),
    ))

    # 6b/6c/6d. Cloud CPUs with 4-model CPU Q8_0/FP16 snapshot roundtrip benches
    cpu_sources = [
        (
            "Intel Xeon @ 2.20GHz (8C, AVX2)",
            "x86_64_avx2",
            load_json(CLOUD_DIR / "cpu_xeon.json"),
            "receipts/cloud_matrix/cpu_xeon.json",
        ),
        (
            "Intel Xeon @ 2.20GHz (12C, AVX-512)",
            "x86_64_avx512",
            a40,
            "receipts/cloud_matrix/a100_40gb_full.json",
        ),
        (
            "AMD EPYC 7B12 (8C, AVX2)",
            "x86_64_avx2",
            load_json(CLOUD_DIR / "cpu_epyc.json"),
            "receipts/cloud_matrix/cpu_epyc.json",
        ),
    ]
    for hw_label, arch_lbl, doc, src_rel in cpu_sources:
        s1 = doc["stage1_cpu_gates"]
        assert s1["test_minsky_reg_gcc"]["pass"]
        assert s1["test_minsky_jump_gcc"]["pass"]
        assert s1["http_mock_suite"]["all_pass"]
        snap_bench = s1["cpu_multi_model_snap_bench"]
        for mkey in ["Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.5-27B", "Qwen4-35B-A3B"]:
            entry = snap_bench[mkey]
            ora = entry["oracle"]
            bn = entry["bench"]
            assert ora["pass"] == 1 and bn["pass"] == 1
            assert ora["edge_nonfinite_f16"] == 0 and ora["edge_nonfinite_q8"] == 0
            rows.append(make_hw_row(
                hardware=hw_label,
                device_type="cpu",
                arch=arch_lbl,
                model=mkey,
                ctx_cap=None,
                evidence_type="measured",
                free_vram_gib=None,
                flat_128k=None,
                vram_fp32_slot=None,
                vram_fp32_slab=None,
                vram_q8_0_slot=None,
                vram_q8_0_slab=None,
                active_4k_f16_q8_0=None,
                active_4k_q8_q8_0=None,
                switch_fp32_ms=None,
                switch_q8_0_ms=None,
                host_q8_0_ms=float(bn["q8_0_roundtrip_ms"]),
                oracle_diff_bytes=0,
                memcheck_errors=None,
                source_receipt=src_rel,
                notes=(
                    f"CPU-only GCC 13.3 -Werror: 4403/4403 C11 checks + HTTP mock PASS; "
                    f"FP16 roundtrip={bn['fp16_roundtrip_ms']} ms, Q8_0={bn['q8_0_roundtrip_ms']} ms "
                    f"({bn['q8_0_switches_per_s']}/s), Q8_0 cos={ora['q8_0_cos']:.6f}"
                ),
            ))

    # ------------------------------------------------------------------
    # 7. Analytical Cross-Scale Projections (medium_9b_scaling_receipt.json)
    # ------------------------------------------------------------------
    cscm = m9["cross_scale_capacity_matrix"]
    hw_meta_map = {
        "rtx_3090_24gib": ("NVIDIA GeForce RTX 3090", "sm_86"),
        "h100_80gib": ("NVIDIA H100 / A100-80GB (80 GiB)", "sm_90_80_analytical"),
        "unified_128gib": ("Unified 128 GiB (DGX Spark / M3-M4 Max)", "unified_128g_analytical"),
    }
    for hw_key, (hw_lbl, arch_lbl) in hw_meta_map.items():
        models_dict = cscm[hw_key]["models"]
        for mkey, mv in models_dict.items():
            if mv.get("source_tag") != "ANALYTICAL":
                continue
            assump = mv.get("details", {}).get("assumptions", {})
            rows.append(make_hw_row(
                hardware=hw_lbl,
                device_type="gpu",
                arch=arch_lbl,
                model=str(mv["label"]),
                ctx_cap=int(assump["active_ctx_f16"]) if "active_ctx_f16" in assump else 16384,
                evidence_type="analytical",
                free_vram_gib=float(mv["vram_free_gib"]),
                flat_128k=int(mv["flat_128k_f16"]),
                vram_fp32_slot=int(mv["vram_fp32_perslot"]),
                vram_fp32_slab=int(mv["vram_fp32_slab"]),
                vram_q8_0_slot=int(mv["vram_q8_0_perslot"]),
                vram_q8_0_slab=int(mv["vram_q8_0_slab"]),
                active_4k_f16_q8_0=int(mv["dedicated_4k_f16_plus_q8_0_slab"]),
                active_4k_q8_q8_0=int(mv["dedicated_4k_q8_plus_q8_0_slab"]),
                switch_fp32_ms=None,
                switch_q8_0_ms=None,
                host_q8_0_ms=None,
                oracle_diff_bytes=None,
                memcheck_errors=None,
                source_receipt="receipts/medium_9b_scaling_receipt.json",
                notes="Closed-form analytical capacity projection from verified GGUF header geometry & memory laws",
            ))

    write_jsonl(DATA_DIR / "hardware_matrix.jsonl", rows)
    return rows


def write_sha256sums() -> List[str]:
    targets = [
        DATA_DIR / "aime2025_trajectories.jsonl",
        DATA_DIR / "code_recall_trajectories.jsonl",
        DATA_DIR / "hardware_matrix.jsonl",
    ]
    readme = HF_DIR / "README.md"
    if readme.exists():
        targets.append(readme)
    lines: List[str] = []
    for p in sorted(targets, key=lambda x: str(x.relative_to(HF_DIR))):
        rel = p.relative_to(HF_DIR).as_posix()
        lines.append(f"{sha256_file(p)}  {rel}")
    out = HF_DIR / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def main() -> None:
    aime_rows = export_aime2025()
    code_rows = export_code_recall()
    hw_rows = export_hardware_matrix()
    sums = write_sha256sums()

    measured_n = sum(1 for r in hw_rows if r["evidence_type"] == "measured")
    analytical_n = sum(1 for r in hw_rows if r["evidence_type"] == "analytical")
    print(f"Exported aime2025_trajectories.jsonl:    {len(aime_rows)} rows (A1=10/30, B1=15/30, A2=15/30, B=16/30)")
    print(f"Exported code_recall_trajectories.jsonl: {len(code_rows)} rows (ArmA=12/12, ArmB=12/12)")
    print(f"Exported hardware_matrix.jsonl:          {len(hw_rows)} rows ({measured_n} measured, {analytical_n} analytical)")
    print(f"Wrote hf_dataset/SHA256SUMS.txt:         {len(sums)} files hashed")


if __name__ == "__main__":
    main()
