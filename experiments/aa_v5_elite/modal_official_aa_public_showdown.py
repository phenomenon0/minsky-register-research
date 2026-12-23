#!/usr/bin/env python3
"""modal_official_aa_public_showdown.py — Official Held-Out AA Public Core + Head-to-Head `Qwen3.5-27B` Showdown!

Runs on Modal (`gnng`, parallel H100s) ONLY AFTER freezing the `Minsky-9B` policy:
  1. Official Held-Out `AA-Omniscience-Public-v1.1` (`n=300`, exact AA nonlinear formula `10*C/N + 5*(P+A)/(N-C)`):
       - Stock `Qwen/Qwen3.5-9B` (raw)
       - `Minsky-9B` Calibrated Policy (`tau=95` frozen from Step 1 dev sweep!)
       - `Qwen/Qwen3.5-27B` (peer comparator on identical prompts!)
  2. Head-to-Head Execution Showdown on Disjoint Blind Panel (`n=48`: CLI/repo w/ withheld tests + 30s-timeout SciTerm + `<=0.1%` CritPt):
       - `Qwen/Qwen3.5-27B` (`~54 GB` BF16, identical budget + reserved finish + clean retry)
       - vs our frozen `Minsky-9B` (`E_exec_recover_v2` or `v1` winner + Minsky compact rollback)!
  3. `AIME 24 + 25` (`n=60`) Loop-Breaker Verification on `E_math_think`:
       - Reserved Finalization Window (`rf=256` at `8K`!) — fixes the 57-67% `<think>` loop cliff!
"""

from __future__ import annotations

import gc
import json
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-official-aa-showdown")
vol = modal.Volume.from_name("minsky-l2c-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("minsky-hf-cache-gnng", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .pip_install(
        "vllm>=0.15.0",
        "transformers>=5.16.0",
        "peft>=0.15.0",
        "accelerate",
        "safetensors",
        "sympy",
        "datasets",
        "huggingface-hub",
        "hf-transfer",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


def _unpack_showdown() -> tuple[Path, Path, Path, Path]:
    root = Path("/tmp/minsky_sd")
    exp, data, aa, adapt = root / "experiments", root / "data", root / "aa_data", root / "adapters"
    for d in (exp, data, aa, adapt):
        d.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v5.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/data_l2c_compact.tar.gz", "r:gz") as tf:
        tf.extractall(data)
    with tarfile.open("/vol/aa_v5_exec_recover_pkg.tar.gz", "r:gz") as tf:
        tf.extractall(aa)
    with tarfile.open("/vol/minsky_9b_adapters_and_receipts.tar", "r:") as tf:
        tf.extractall(root)
    for d in (exp / "layer12_dense_rlvr", exp / "layer2b_nvme_experts", exp / "layer2c_crown_thinking", aa / "code"):
        if d.exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return exp, data, aa, adapt


def _load_aa_omniscience_public300() -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("ArtificialAnalysis/AA-Omniscience-Public-v1.1", split="test")
    items = []
    for idx, row in enumerate(ds):
        q = str(row.get("question") or row.get("prompt") or "").strip()
        ans = str(row.get("answer") or row.get("gold") or row.get("reference_answer") or "").strip()
        if q and ans:
            items.append({"id": f"aa_omni_pub_{idx:03d}", "prompt": q, "gold": ans})
    print(f"[OFFICIAL AA-OMNISCIENCE-PUBLIC-v1.1] Loaded {len(items)} held-out items", flush=True)
    return items


def _eval_aa_omniscience_public(llm: Any, tok: Any, items: list[dict[str, Any]], *, arm_tag: str, tau: int = 0) -> dict[str, Any]:
    from modal_e_exec_recover_train_and_gate import _fmt_chat, _generate_with_rf
    from isolated_sandbox_and_graders import compute_aa_omniscience_score, grade_factual_exact
    from train_layer2b_specialist import _strip_think_for_verify

    sys_p = (
        "Answer the factual question concisely. First state your calibrated probability (0-100) that your answer is exact "
        "(`CONFIDENCE: <0-100>`). If you are not reliably sure, set CONFIDENCE: 0 and answer ABSTAIN. "
        "End with `FINAL_ANSWER: <short exact answer or ABSTAIN>`."
    )
    prompts = [_fmt_chat(tok, sys_p, it["prompt"]) for it in items]
    outs = _generate_with_rf(llm, prompts, max_tokens=2048, n=1, temp=0.0, rf_toks=128, seed=2026)

    c = w = a = 0
    recs = []
    for it, row in zip(items, outs):
        tail = _strip_think_for_verify(row[0][0], require_think_close=True)
        cm = re.findall(r"CONFIDENCE\s*:\s*(\d{1,3})", tail, flags=re.IGNORECASE)
        am = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", tail, flags=re.IGNORECASE)
        conf = min(100, max(0, int(cm[-1]))) if cm else 0
        ans = am[-1].strip() if am else "ABSTAIN"
        abstain = (not ans) or ans.upper().startswith("ABSTAIN") or (tau > 0 and conf < tau)
        if abstain:
            a += 1
            st = "ABSTAIN"
        elif grade_factual_exact(ans, it["gold"]):
            c += 1
            st = "CORRECT"
        else:
            w += 1
            st = "WRONG"
        recs.append({"id": it["id"], "conf": conf, "status": st})
    sc = compute_aa_omniscience_score(c, w, 0, a)
    print(f"[OFFICIAL AA-OMNI-300 {arm_tag:18s} tau={tau:2d}] pts={sc['index_pts']:.2f}/15 (C={c} W={w} A={a} acc={sc['accuracy']*100:.1f}% non_hall={sc['non_hallucination']*100:.1f}%)", flush=True)
    return {"arm": arm_tag, "tau": tau, "n": len(items), "C": c, "W": w, "A": a, **sc, "records": recs}


@app.function(gpu="H100", timeout=2400, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def run_showdown_worker(role: str, best_adapter_tar: str = "/vol/adapter_E_exec_recover.tar.gz", omni_tau: int = 95) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from vllm import LLM

    exp, data, aa, adapt = _unpack_showdown()
    from build_e_exec_recover_minsky import EXEC_RECOVER_SYSTEM_PROMPT
    from modal_e_exec_recover_train_and_gate import _eval_exec_panel
    from modal_step0_repair_and_controls import _eval_vllm_strict

    blind_panel = json.loads((aa / "blind_panel.json").read_text(encoding="utf-8"))
    omni300 = _load_aa_omniscience_public300()
    b_math = json.loads((data / "E_math_bundle.json").read_text(encoding="utf-8"))
    aime24 = b_math["eval_suites"]["aime24_eval"]
    aime25 = b_math["eval_suites"]["aime25_eval"]

    llm_kw = dict(dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
    out: dict[str, Any] = {"role": role, "results": {}}

    if role == "minsky_9b_final":
        base_m = "Qwen/Qwen3.5-9B"
        tok = AutoTokenizer.from_pretrained(base_m, trust_remote_code=True)
        # 1. Official AA-Omniscience-Public-v1.1 (n=300): Stock 9B (tau=0) vs Minsky Calibrated (tau=omni_tau)!
        llm_s = LLM(model=base_m, **llm_kw)
        out["results"]["omni300_stock9b_raw"] = _eval_aa_omniscience_public(llm_s, tok, omni300, arm_tag="stock_9b_raw", tau=0)
        out["results"]["omni300_minsky9b_cal"] = _eval_aa_omniscience_public(llm_s, tok, omni300, arm_tag="minsky_9b_cal", tau=omni_tau)
        del llm_s
        gc.collect()
        torch.cuda.empty_cache()

        # 2. AIME 24 + 25 Loop-Breaker check (`E_math_think` with Reserved Finish rf=256 @8K!)
        m_math = Path("/tmp/merged_math_sd")
        bm = AutoModelForImageTextToText.from_pretrained(base_m, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
        pm = PeftModel.from_pretrained(bm, str(adapt / "E_math_think"), is_trainable=False).merge_and_unload()
        m_math.mkdir(parents=True, exist_ok=True)
        pm.save_pretrained(str(m_math), safe_serialization=True)
        tok.save_pretrained(str(m_math))
        del pm, bm
        gc.collect()
        torch.cuda.empty_cache()
        llm_m = LLM(model=str(m_math), **llm_kw)
        out["results"]["aime24_math_rf8k"] = _eval_vllm_strict(llm_m, tok, "E_math", "aime24_rf", aime24, k_branches=6, max_tokens=8192, arm_tag="E_math_think_rf", reserved_finish_toks=256)
        out["results"]["aime25_math_rf8k"] = _eval_vllm_strict(llm_m, tok, "E_math", "aime25_rf", aime25, k_branches=6, max_tokens=8192, arm_tag="E_math_think_rf", reserved_finish_toks=256)
        del llm_m
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Best frozen `E_exec_recover` adapter on Blind Execution Gate (n=48)
        ex_dir = Path("/tmp/best_exec_ad")
        ex_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(best_adapter_tar, "r:gz") as tf:
            tf.extractall(ex_dir)
        ad_sub = next(ex_dir.rglob("adapter_config.json")).parent
        m_ex = Path("/tmp/merged_exec_sd")
        bm = AutoModelForImageTextToText.from_pretrained(base_m, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
        pm = PeftModel.from_pretrained(bm, str(ad_sub), is_trainable=False).merge_and_unload()
        m_ex.mkdir(parents=True, exist_ok=True)
        pm.save_pretrained(str(m_ex), safe_serialization=True)
        tok.save_pretrained(str(m_ex))
        del pm, bm
        gc.collect()
        torch.cuda.empty_cache()
        llm_e = LLM(model=str(m_ex), **llm_kw)
        out["results"]["blind48_minsky9b_final"] = _eval_exec_panel(llm_e, tok, blind_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="minsky_9b_final", max_tokens=6144, rf_toks=256, max_attempts=2, use_minsky_compact_ret=True)

    elif role == "qwen35_27b_peer":
        peer_m = "Qwen/Qwen3.5-27B"
        tok = AutoTokenizer.from_pretrained(peer_m, trust_remote_code=True)
        llm_27 = LLM(model=peer_m, dtype="bfloat16", max_model_len=12288, max_num_seqs=128, gpu_memory_utilization=0.92, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
        out["results"]["blind48_qwen35_27b"] = _eval_exec_panel(llm_27, tok, blind_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="qwen35_27b_peer", max_tokens=6144, rf_toks=256, max_attempts=2, use_minsky_compact_ret=False)
        out["results"]["omni300_qwen35_27b_raw"] = _eval_aa_omniscience_public(llm_27, tok, omni300, arm_tag="qwen35_27b_raw", tau=0)

    elif role == "minsky_9b_v1_fixed_arm3":
        base_m = "Qwen/Qwen3.5-9B"
        tok = AutoTokenizer.from_pretrained(base_m, trust_remote_code=True)
        ex_dir = Path("/tmp/v1_exec_ad")
        ex_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open("/vol/adapter_E_exec_recover_v1.tar.gz", "r:gz") as tf:
            tf.extractall(ex_dir)
        ad_sub = next(ex_dir.rglob("adapter_config.json")).parent
        m_ex = Path("/tmp/merged_v1_sd")
        bm = AutoModelForImageTextToText.from_pretrained(base_m, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
        pm = PeftModel.from_pretrained(bm, str(ad_sub), is_trainable=False).merge_and_unload()
        m_ex.mkdir(parents=True, exist_ok=True)
        pm.save_pretrained(str(m_ex), safe_serialization=True)
        tok.save_pretrained(str(m_ex))
        del pm, bm
        gc.collect()
        torch.cuda.empty_cache()
        llm_e = LLM(model=str(m_ex), **llm_kw)
        out["results"]["blind48_v1_flat"] = _eval_exec_panel(llm_e, tok, blind_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="minsky_9b_v1_flat", max_tokens=6144, rf_toks=256, max_attempts=2, use_minsky_compact_ret=False)
        out["results"]["blind48_v1_minsky"] = _eval_exec_panel(llm_e, tok, blind_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="minsky_9b_v1_minsky", max_tokens=6144, rf_toks=256, max_attempts=2, use_minsky_compact_ret=True)

    hf_vol.commit()
    Path(f"/vol/modal_showdown_{role}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.local_entrypoint()
def main(best_adapter_tar: str = "/vol/adapter_E_exec_recover_v1.tar.gz", omni_tau: int = 95, peer_only: bool = False):
    t0 = time.time()
    print(f"=== LAUNCHING OFFICIAL AA PUBLIC + HEAD-TO-HEAD QWEN3.5-27B SHOWDOWN (peer_only={peer_only}, tau={omni_tau}) ===", flush=True)
    if peer_only:
        j_v1 = run_showdown_worker.spawn("minsky_9b_v1_fixed_arm3", best_adapter_tar, omni_tau)
        j2 = run_showdown_worker.spawn("qwen35_27b_peer", best_adapter_tar, omni_tau)
        rv1, r2 = j_v1.get(), j2.get()
        combined = {
            "wall_s": round(time.time() - t0, 2),
            "minsky_9b_v1_fixed": rv1["results"],
            "qwen35_27b_peer": r2["results"],
        }
    else:
        j1 = run_showdown_worker.spawn("minsky_9b_final", best_adapter_tar, omni_tau)
        j2 = run_showdown_worker.spawn("qwen35_27b_peer", best_adapter_tar, omni_tau)
        r1, r2 = j1.get(), j2.get()
        combined = {
            "wall_s": round(time.time() - t0, 2),
            "best_adapter_tar": best_adapter_tar,
            "omni_tau": omni_tau,
            "minsky_9b_final": r1["results"],
            "qwen35_27b_peer": r2["results"],
        }
    out_p = Path("/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_official_aa_showdown_receipt.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\n=== OFFICIAL SHOWDOWN SAVED ({combined['wall_s']}s) -> {out_p} ===", flush=True)
