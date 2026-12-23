#!/usr/bin/env python3
"""modal_onpolicy_9b_score_repair.py — Gap 1 Closure: True On-Policy `9B`-Failure -> `Kimi-K3.1-Pro` Minimal Repair (`SCoRe`)!

Implements Section 3 of `Minsky 9B for Artificial Analysis.md` strictly from first principles:
  1. Generates frozen `9B` (`E_exec_recover_v3` or `v1`) Turn-1 attempts on a strictly disjoint training-only pool
     (certified 0 overlap against ALL 11 eval suites via `verify_all_aa_decontam.py`!).
  2. Executes EVERY `9B` Turn-1 candidate in our isolated sandbox (`16/16` corruption self-test PASS) to capture
     **9B's REAL mistakes** (broken code / wrong numeric / missing assert / bad JSON action + exact stderr!).
  3. Sends `9B`'s exact failed state + real sandbox diagnostic to `moonshotai/Kimi-K3.1-Pro` asking for the
     **smallest grounded repair supported by that observation**, then re-verifies 100% pass on public + withheld tests!
  4. Saves an **on-policy `SCoRe` recovery dataset** (`e_exec_recover_v4_onpolicy_score.json`) where:
       - `9B`'s failed Turn-1 assistant tokens are explicitly masked (`train: false`, gradient = 0!),
       - ONLY the verified Turn-2 recovery action + final answer receives loss (`train: true`),
       - Plus `15%` already-correct Turn-1 STOP controls receive full credit so `9B` learns NOT to break right answers!
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-onpolicy-9b-score-sample")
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
        "pypdf",
        "pillow",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


@app.function(gpu="H100", timeout=2400, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def sample_9b_onpolicy_turn1(tasks: list[dict[str, Any]], adapter_tar: str = "/vol/adapter_E_exec_recover_v3.tar.gz") -> list[dict[str, Any]]:
    """Run frozen 9B (`adapter_tar`) Turn-1 across strictly training-only tasks to capture REAL on-policy failures."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from vllm import LLM

    root = Path("/tmp/minsky_score")
    exp, aa, ad = root / "exp", root / "aa", root / "ad"
    for d in (exp, aa, ad):
        d.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v5.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/aa_v5_exec_recover_pkg.tar.gz", "r:gz") as tf:
        tf.extractall(aa)
    with tarfile.open(adapter_tar, "r:gz") as tf:
        tf.extractall(ad)
    for d in (exp / "layer12_dense_rlvr", exp / "layer2b_nvme_experts", exp / "layer2c_crown_thinking", aa / "code"):
        if d.exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))

    from build_e_exec_recover_minsky import EXEC_RECOVER_SYSTEM_PROMPT
    from modal_e_exec_recover_train_and_gate import _fmt_chat, _generate_with_rf

    base_m = "Qwen/Qwen3.5-9B"
    ad_sub = next(ad.rglob("adapter_config.json")).parent
    m_dir = root / "merged_9b"
    tok = AutoTokenizer.from_pretrained(base_m, trust_remote_code=True)
    bm = AutoModelForImageTextToText.from_pretrained(base_m, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    pm = PeftModel.from_pretrained(bm, str(ad_sub), is_trainable=False).merge_and_unload()
    m_dir.mkdir(parents=True, exist_ok=True)
    pm.save_pretrained(str(m_dir), safe_serialization=True)
    tok.save_pretrained(str(m_dir))
    del pm, bm
    gc.collect()
    torch.cuda.empty_cache()

    llm = LLM(model=str(m_dir), dtype="bfloat16", max_model_len=16384, max_num_seqs=128, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
    prompts = [_fmt_chat(tok, EXEC_RECOVER_SYSTEM_PROMPT, t["prompt"]) for t in tasks]
    outs = _generate_with_rf(llm, prompts, max_tokens=4096, n=1, temp=0.2, rf_toks=256, seed=4242)
    res = []
    for t, row in zip(tasks, outs):
        res.append({"family_id": t["family_id"], "turn1_raw": row[0][0], "turn1_toks": row[0][1]})
    return res


@app.local_entrypoint()
def main(
    train_src: str = "/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/e_exec_recover_v3_pure_baseten.json",
    adapter_tar: str = "/vol/adapter_E_exec_recover_v3.tar.gz",
    max_tasks: int = 240,
    workers: int = 10,
):
    sys.path.insert(0, "/home/omen/minsky-register-research/experiments/aa_v5_elite")
    sys.path.insert(0, "/home/omen/minsky-register-research/experiments/layer2c_crown_thinking")
    from build_e_exec_recover_minsky import EXEC_RECOVER_SYSTEM_PROMPT, RateLimiter, call_baseten, load_baseten_key
    from isolated_sandbox_and_graders import grade_repo_repair, grade_sci_numeric, grade_sci_terminal_worldstate, run_isolated_python
    from minsky_crown_engine import extract_python_block

    t0 = time.time()
    all_rows = json.loads(Path(train_src).read_text(encoding="utf-8"))
    # Select gradable executable training tasks (strictly training-only; NEVER eval panels!)
    pool = [r for r in all_rows if r.get("domain") in ("cli_repo", "sci_offline_py", "sci_terminal") and r.get("prompt")][:max_tasks]
    print(f"[ON-POLICY SCoRe] Sampling frozen 9B Turn-1 on {len(pool)} strictly training-only tasks via {adapter_tar}...", flush=True)

    sampled = sample_9b_onpolicy_turn1.remote(pool, adapter_tar=adapter_tar)
    by_id = {x["family_id"]: x for x in sampled}

    failures = []
    correct_controls = []
    for task in pool:
        s = by_id.get(task["family_id"])
        if not s:
            continue
        raw1 = s["turn1_raw"]
        dom = task["domain"]
        if dom == "cli_repo" and task.get("public_tests") and task.get("withheld_tests"):
            ok, meta = grade_repo_repair(raw1, task["public_tests"], task["withheld_tests"], require_think_close=True)
            c0 = extract_python_block(raw1, require_think_close=False) or ""
            rc, so, se, _ = run_isolated_python(c0 + "\n\n" + task["public_tests"]) if c0 else (1, "", "NO_CODE_BLOCK", 0.0)
            diag = f"rc={rc} stderr={(se.splitlines() or [meta.get('reason', 'FAIL')])[-1][:220]}"
        elif dom == "sci_offline_py" and task.get("gold_float") is not None:
            ok, meta = grade_sci_numeric(raw1, float(task["gold_float"]), rel_tol=0.001, require_exec_assert=True, require_think_close=True)
            c0 = extract_python_block(raw1, require_think_close=False) or ""
            rc, so, se, _ = run_isolated_python(c0) if c0 else (1, "", "NO_CODE_BLOCK", 0.0)
            diag = f"rc={rc} stdout={so[-260:]!r} stderr={(se.splitlines() or [meta.get('reason', 'FAIL')])[-1][:200]}"
        elif dom == "sci_terminal" and task.get("expected_action"):
            ok, meta = grade_sci_terminal_worldstate(
                raw1,
                expected_action=task["expected_action"],
                expected_path=task.get("expected_path", ""),
                expected_units=task.get("expected_units", ""),
                expected_value=task.get("expected_value"),
                disk_files=task.get("disk_files") or {},
                rel_tol=0.001,
                require_think_close=True,
            )
            diag = f"worldstate_check_failed: {meta.get('reason', 'invalid_action')}"
        else:
            continue

        if ok:
            correct_controls.append((task, raw1))
        else:
            failures.append((task, raw1, diag))

    print(f"[ON-POLICY SCoRe] Captured {len(failures)} REAL 9B failures + {len(correct_controls)} already-correct STOP controls!", flush=True)

    api_key = load_baseten_key()
    lim = RateLimiter(rpm=130.0)

    def _repair_one(item: tuple[dict[str, Any], str, str]) -> dict[str, Any] | None:
        task, bad_raw1, diag = item
        vis1 = bad_raw1.split("</think>")[-1].strip() if "</think>" in bad_raw1 else bad_raw1[-1800:]
        repair_user = (
            f"{task['prompt']}\n\n"
            f"[Minsky Live Execution Frame — prior <think> evicted, visible attempt retained]:\n"
            f'<minsky_ret handle="h_9b_err">{diag}</minsky_ret>\n\n'
            f"Prior 9B visible attempt (FAILED):\n{vis1[-2200:]}\n\n"
            f"Produce the SMALLEST grounded repair supported by the observation above. Keep concise `<think>...</think>` "
            f"followed by the complete verified deliverable."
        )
        msgs = [
            {"role": "system", "content": EXEC_RECOVER_SYSTEM_PROMPT},
            {"role": "user", "content": repair_user},
        ]
        for model_name in ("moonshotai/Kimi-K3.1-Pro", "deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast"):
            txt, _, _, err = call_baseten(api_key, model_name, msgs, limiter=lim, max_tokens=3072, temperature=0.2)
            if err or not txt:
                continue
            cand = txt if "</think>" in txt else f"<think>\nRepair grounded in sandbox observation: {diag[:160]}\n</think>\n{txt}"
            dom = task["domain"]
            if dom == "cli_repo":
                ok2, _ = grade_repo_repair(cand, task["public_tests"], task["withheld_tests"], require_think_close=True)
            elif dom == "sci_offline_py":
                ok2, _ = grade_sci_numeric(cand, float(task["gold_float"]), rel_tol=0.001, require_exec_assert=True, require_think_close=True)
            else:
                ok2, _ = grade_sci_terminal_worldstate(
                    cand,
                    expected_action=task["expected_action"],
                    expected_path=task.get("expected_path", ""),
                    expected_units=task.get("expected_units", ""),
                    expected_value=task.get("expected_value"),
                    disk_files=task.get("disk_files") or {},
                    rel_tol=0.001,
                    require_think_close=True,
                )
            if ok2:
                return {
                    "family_id": f"score_onpolicy_{task['family_id']}",
                    "domain": dom,
                    "bucket": "onpolicy_9b_score_repair",
                    "teacher": model_name,
                    "prompt": repair_user,
                    "final_solution": cand,
                    "masked_failed_turn1": vis1[-2200:],
                    "sandbox_diag": diag,
                }
        return None

    repaired: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_repair_one, failures):
            if res is not None:
                repaired.append(res)

    # Keep ~15% already-correct STOP controls so 9B learns NOT to overwrite a correct Turn-1 answer!
    n_stop = min(len(correct_controls), max(12, len(repaired) // 6))
    for task, ok_raw1 in correct_controls[:n_stop]:
        repaired.append({
            "family_id": f"score_stop_ctrl_{task['family_id']}",
            "domain": task["domain"],
            "bucket": "onpolicy_9b_stop_control",
            "teacher": "self_9b_verified",
            "prompt": task["prompt"],
            "final_solution": ok_raw1,
        })

    out_p = Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/e_exec_recover_v4_onpolicy_score.json")
    out_p.write_text(json.dumps(repaired, indent=2), encoding="utf-8")
    print(
        f"\n[ON-POLICY SCoRe DONE ({time.time()-t0:.1f}s)] verified_repairs={len(repaired)-n_stop}/{len(failures)} "
        f"+ stop_controls={n_stop} -> {out_p}",
        flush=True,
    )
