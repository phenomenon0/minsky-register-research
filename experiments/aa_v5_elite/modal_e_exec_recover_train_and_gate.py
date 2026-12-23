#!/usr/bin/env python3
"""modal_e_exec_recover_train_and_gate.py — Modal H100 Step 1 Diagnostic + Step 3 SFT-First Training + Paired Blind Gate.

Executes on Modal (`gnng` workspace, H100 80GB):
  - `run_step1_diagnostic`:
      * Evaluates frozen `Qwen/Qwen3.5-9B` (standard @8K vs Reserved Finalization Window `rf=256`) on the disjoint
        48-task Dev Diagnostic (`16` CLI/repo w/ withheld tests + `16` SciTerm world-state + `16` OfflineSci `<=0.1%`).
      * Tallies exact failure breakdown: `missing_visible_final` vs `zero_valid_candidates` (`oracle@4`) vs `valid_discarded`.
      * Runs separate AA v5.0.2 Nonlinear Omniscience Confidence-Threshold Sweep (`10*C/N + 5*(P+A)/(N-C)`) on `factual_cal_panel.json`.
  - `train_and_gate_exec_recover`:
      * Trains ONE surgical `r=64` BF16 LoRA (`E_exec_recover`) on immutable `Qwen/Qwen3.5-9B` (`lr=3e-5`, 2 epochs,
        10% family-grouped held-out validation split, strict action-only loss masking, final-action survival assert!).
      * Freezes SFT checkpoint BEFORE any RL -> saves `/vol/adapter_E_exec_recover.tar.gz`.
      * Runs Paired Blind Eval Gate (`48` disjoint blind tasks) comparing:
          - Arm 1 (`stock_rf_retry`):      Frozen 9B + reserved finish + clean retry
          - Arm 2 (`exec_recover_flat`):   Frozen 9B + `E_exec_recover` (SFT) flat retry
          - Arm 3 (`exec_recover_minsky`): Frozen 9B + `E_exec_recover` (SFT) + compact `<minsky_ret>` rollback
        plus paired Retention Checks (`MMLU-Pro STEM n=60` + `LCB Hidden n=40`) and Verdict Gates v2 bootstrap 90% CI!
"""

from __future__ import annotations

import gc
import json
import math
import random
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-aa-exec-recover-v2")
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
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)


def _unpack_aa_env() -> tuple[Path, Path, Path]:
    root = Path("/tmp/minsky_aa")
    exp, data, aa = root / "experiments", root / "data", root / "aa_data"
    for d in (exp, data, aa):
        d.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v5.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/data_l2c_compact.tar.gz", "r:gz") as tf:
        tf.extractall(data)
    with tarfile.open("/vol/aa_v5_exec_recover_pkg.tar.gz", "r:gz") as tf:
        tf.extractall(aa)
    for d in (exp / "layer12_dense_rlvr", exp / "layer2b_nvme_experts", exp / "layer2c_crown_thinking", aa / "code"):
        if d.exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return exp, data, aa


def _fmt_chat(tok: Any, sys_p: str, usr_p: str) -> str:
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _generate_with_rf(llm: Any, prompts: list[str], *, max_tokens: int, n: int = 1, temp: float = 0.0, rf_toks: int = 0, seed: int = 2026) -> list[list[tuple[str, int, bool]]]:
    from vllm import SamplingParams

    cap = max(256, max_tokens - rf_toks) if rf_toks > 0 else max_tokens
    sp = SamplingParams(temperature=temp, top_p=(0.95 if temp > 0 else 1.0), max_tokens=cap, n=n, seed=seed)
    outs = llm.generate(prompts, sp)
    res: list[list[tuple[str, int, bool]]] = []
    wrap: list[tuple[int, int, str, int]] = []
    for i, o in enumerate(outs):
        row = []
        for j, oi in enumerate(o.outputs):
            txt = oi.text
            nt = len(oi.token_ids)
            if rf_toks > 0 and "</think>" not in txt:
                wrap.append((i, j, prompts[i] + txt + "\n</think>\n", nt))
            row.append((txt, nt, oi.finish_reason == "stop"))
        res.append(row)
    if wrap:
        wouts = llm.generate([w[2] for w in wrap], SamplingParams(temperature=0.0, max_tokens=rf_toks))
        for (i, j, _, nt0), wo in zip(wrap, wouts):
            wo0 = wo.outputs[0]
            res[i][j] = (res[i][j][0] + "\n</think>\n" + wo0.text, nt0 + len(wo0.token_ids), wo0.finish_reason == "stop")
    return res


def _grade_panel_item(item: dict[str, Any], pred_text: str) -> tuple[bool, dict[str, Any]]:
    from isolated_sandbox_and_graders import grade_repo_repair, grade_sci_numeric, grade_sci_terminal_worldstate

    dom = item["domain"]
    if dom == "cli_repo":
        return grade_repo_repair(pred_text, item["public_tests"], item["withheld_tests"], require_think_close=True)
    if dom == "sci_terminal":
        return grade_sci_terminal_worldstate(
            pred_text,
            expected_action=item["expected_action"],
            expected_path=item["expected_path"],
            expected_units=item["expected_units"],
            expected_value=item["expected_value"],
            disk_files=item["disk_files"],
            rel_tol=0.001,
            require_think_close=True,
        )
    if dom == "sci_offline_py":
        return grade_sci_numeric(pred_text, float(item["gold_float"]), rel_tol=0.001, require_exec_assert=True, require_think_close=True)
    raise ValueError(f"Unknown domain: {dom}")


def _eval_exec_panel(
    llm: Any,
    tok: Any,
    panel: list[dict[str, Any]],
    *,
    sys_p: str,
    arm_tag: str,
    max_tokens: int = 6144,
    rf_toks: int = 256,
    max_attempts: int = 2,
    use_minsky_compact_ret: bool = True,
) -> dict[str, Any]:
    """Evaluate an arm on the 3-domain AA execution panel (`cli_repo`, `sci_terminal`, `sci_offline_py`) with identical budgets."""
    from isolated_sandbox_and_graders import run_isolated_python
    from minsky_crown_engine import extract_python_block

    t0 = time.time()
    prompts_0 = [_fmt_chat(tok, sys_p, it["prompt"]) for it in panel]
    r1 = _generate_with_rf(llm, prompts_0, max_tokens=max_tokens, n=1, temp=0.0, rf_toks=rf_toks, seed=2026)

    final_txts = [r1[i][0][0] for i in range(len(panel))]
    tok_totals = [r1[i][0][1] for i in range(len(panel))]
    p1_ok = [False] * len(panel)
    p1_vis = [("</think>" in final_txts[i]) for i in range(len(panel))]
    retried = [False] * len(panel)
    retry_idxs: list[int] = []
    retry_prompts: list[str] = []

    for i, it in enumerate(panel):
        ok_pub = False
        diag = ""
        if it["domain"] == "cli_repo":
            code = extract_python_block(final_txts[i], require_think_close=True)
            if code:
                rc, _, err, _ = run_isolated_python(code + "\n\n" + it["public_tests"])
                ok_pub = (rc == 0)
                diag = (err.splitlines() or ["public_test_failed"])[-1][:160]
            else:
                diag = "NO_VISIBLE_CODE_BLOCK"
        elif it["domain"] == "sci_offline_py":
            code = extract_python_block(final_txts[i], require_think_close=True)
            if code and "assert" in code:
                rc, _, err, _ = run_isolated_python(code)
                ok_pub = (rc == 0) and ("FINAL_ANSWER:" in final_txts[i].split("</think>")[-1])
                diag = (err.splitlines() or ["assert_failed"])[-1][:160]
            else:
                diag = "NO_ASSERT_OR_MISSING_FINAL"
        else:
            # SciTerm: check valid JSON action format only (gold-free observable check!)
            ok_pub = ("</think>" in final_txts[i]) and ("FINAL_ACTION:" in final_txts[i].split("</think>")[-1])
            diag = "MISSING_FINAL_ACTION_JSON"

        ok_true, _ = _grade_panel_item(it, final_txts[i])
        p1_ok[i] = ok_true

        if max_attempts > 1 and not ok_pub:
            retried[i] = True
            retry_idxs.append(i)
            if use_minsky_compact_ret:
                # TRUE Minsky rollback: evict bulky <think> scratchpad & raw stderr, KEEP visible working code/derivation intact!
                vis_tail = final_txts[i].split("</think>")[-1].strip() if "</think>" in final_txts[i] else ""
                if not vis_tail:
                    prev_code = extract_python_block(final_txts[i], require_think_close=False) or ""
                    vis_tail = f"```python\n{prev_code}\n```" if prev_code else ""
                vis_hint = f"\nPrior visible attempt (think scratchpad evicted):\n{vis_tail[-2400:]}" if vis_tail else ""
                u2 = (
                    it["prompt"]
                    + f'\n\n[Minsky Rollback Frame — prior <think> evicted from KV]:\n'
                    + f'<minsky_ret handle="h_att1">Attempt 1 check failed: {diag}</minsky_ret>{vis_hint}\n'
                    + "Fix ONLY the exact failure cleanly and emit the required final deliverable."
                )
            else:
                # Flat retry keeps prior attempt in context!
                u2 = (
                    it["prompt"]
                    + f"\n\nPrevious attempt:\n{final_txts[i][-2400:]}\n\n"
                    + f"Verification error: {diag}\nPlease fix and emit the final deliverable."
                )
            retry_prompts.append(_fmt_chat(tok, sys_p, u2))

    if retry_prompts:
        r2 = _generate_with_rf(llm, retry_prompts, max_tokens=max_tokens, n=1, temp=0.35, rf_toks=rf_toks, seed=2027)
        for j, i in enumerate(retry_idxs):
            final_txts[i] = r2[j][0][0]
            tok_totals[i] += r2[j][0][1]

    recs = []
    by_dom: dict[str, list[bool]] = {"cli_repo": [], "sci_terminal": [], "sci_offline_py": []}
    for i, it in enumerate(panel):
        ok_fin, meta = _grade_panel_item(it, final_txts[i])
        by_dom[it["domain"]].append(ok_fin)
        recs.append({
            "id": it["family_id"],
            "domain": it["domain"],
            "pass_at_1": bool(p1_ok[i]),
            "p1_visible": bool(p1_vis[i]),
            "retried": bool(retried[i]),
            "correct": bool(ok_fin),
            "toks": int(tok_totals[i]),
            "reason": meta.get("reason", ""),
        })

    dom_rates = {d: round(sum(v) / max(1, len(v)), 4) for d, v in by_dom.items()}
    weighted = round((10.0 * dom_rates["cli_repo"] + 15.0 * dom_rates["sci_terminal"] + 10.0 * dom_rates["sci_offline_py"]) / 35.0, 4)
    res = {
        "arm": arm_tag,
        "n": len(panel),
        "weighted_primary": weighted,
        "domain_rates": dom_rates,
        "p1_rate": round(sum(p1_ok) / max(1, len(panel)), 4),
        "p1_visible_rate": round(sum(p1_vis) / max(1, len(panel)), 4),
        "retry_rate": round(sum(retried) / max(1, len(panel)), 4),
        "avg_toks": round(sum(tok_totals) / max(1, len(panel)), 1),
        "wall_s": round(time.time() - t0, 2),
        "records": recs,
    }
    print(
        f"[GATE {arm_tag:20s}] weighted={weighted*100:5.1f}% "
        f"(cli={dom_rates['cli_repo']*100:4.1f}% sciTerm={dom_rates['sci_terminal']*100:4.1f}% sciOff={dom_rates['sci_offline_py']*100:4.1f}%) | "
        f"p@1={res['p1_rate']*100:4.1f}% vis={res['p1_visible_rate']*100:4.0f}% tok={res['avg_toks']:.0f} | {res['wall_s']}s",
        flush=True,
    )
    return res


def _paired_bootstrap_weighted(base_recs: list[dict[str, Any]], exp_recs: list[dict[str, Any]], n_boot: int = 2000, seed: int = 2026) -> dict[str, Any]:
    """Stratified family-paired bootstrap 90% CI for `(10*cli + 15*sciTerm + 10*sciOff)/35` + exact binomial risk bound."""
    bm = {r["id"]: r for r in base_recs}
    em = {r["id"]: r for r in exp_recs}
    common = sorted(set(bm) & set(em))
    by_dom: dict[str, list[tuple[int, int]]] = {"cli_repo": [], "sci_terminal": [], "sci_offline_py": []}
    rescues = losses = 0
    for k in common:
        b_ok, e_ok = int(bm[k]["correct"]), int(em[k]["correct"])
        by_dom[bm[k]["domain"]].append((b_ok, e_ok))
        rescues += int((not b_ok) and e_ok)
        losses += int(b_ok and (not e_ok))

    def _wscore(pairs_d: dict[str, list[tuple[int, int]]]) -> tuple[float, float, float]:
        wb = we = 0.0
        for d, wt in (("cli_repo", 10.0), ("sci_terminal", 15.0), ("sci_offline_py", 10.0)):
            arr = pairs_d[d]
            if arr:
                wb += wt * (sum(x[0] for x in arr) / len(arr))
                we += wt * (sum(x[1] for x in arr) / len(arr))
        return wb / 35.0, we / 35.0, (we - wb) / 35.0

    wb0, we0, obs_d = _wscore(by_dom)
    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        samp = {d: [rng.choice(arr) for _ in range(len(arr))] if arr else [] for d, arr in by_dom.items()}
        deltas.append(_wscore(samp)[2])
    deltas.sort()
    ci90_lo = deltas[int(0.05 * n_boot)]
    ci90_hi = deltas[int(0.95 * n_boot)]
    n_tot = max(1, len(common))
    # Exact one-sided 95% upper bound on regression rate when losses==0: 1 - 0.05^(1/n)
    zero_reg_ub95 = round((1.0 - 0.05 ** (1.0 / n_tot)) * 100.0, 2) if losses == 0 else None
    promote = (obs_d * 100.0 >= 4.0) and (ci90_lo > 0.0)
    return {
        "n_paired": len(common),
        "base_weighted": round(wb0, 4),
        "exp_weighted": round(we0, 4),
        "delta_pp": round(obs_d * 100.0, 2),
        "ci90_low_pp": round(ci90_lo * 100.0, 2),
        "ci90_high_pp": round(ci90_hi * 100.0, 2),
        "rescues": rescues,
        "losses": losses,
        "zero_loss_exact_ub95_pp": zero_reg_ub95,
        "verdict_gate_promote": bool(promote),
    }


@app.function(gpu="H100", timeout=1800, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def run_step1_diagnostic() -> dict[str, Any]:
    """Step 1: Frozen 9B Pre-SFT Failure Diagnostic + Separate AA Nonlinear Omniscience Threshold Calibration Sweep."""
    from vllm import LLM
    from transformers import AutoTokenizer

    exp, data, aa = _unpack_aa_env()
    from build_e_exec_recover_minsky import EXEC_RECOVER_SYSTEM_PROMPT
    from isolated_sandbox_and_graders import compute_aa_omniscience_score, grade_factual_exact
    from train_layer2b_specialist import _strip_think_for_verify

    dev_panel = json.loads((aa / "dev_panel.json").read_text(encoding="utf-8"))
    fcal_panel = json.loads((aa / "factual_cal_panel.json").read_text(encoding="utf-8"))

    base_model = "Qwen/Qwen3.5-9B"
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    llm = LLM(model=base_model, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})

    # 1. Dev Diagnostic: Stock standard vs Stock + Reserved Finish + K=4 oracle breakdown!
    r_std = _eval_exec_panel(llm, tok, dev_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="dev_stock_std", max_tokens=6144, rf_toks=0, max_attempts=1)
    r_rf = _eval_exec_panel(llm, tok, dev_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="dev_stock_rf", max_tokens=6144, rf_toks=256, max_attempts=1)

    # Sample K=4 branches with rf=256 to separate "zero valid candidate" vs "valid candidate discarded"!
    prompts_dev = [_fmt_chat(tok, EXEC_RECOVER_SYSTEM_PROMPT, it["prompt"]) for it in dev_panel]
    rk4 = _generate_with_rf(llm, prompts_dev, max_tokens=6144, n=4, temp=0.65, rf_toks=256, seed=20261)
    n_missing_vis = n_zero_valid = n_valid_discarded = n_p1_pass = 0
    for i, it in enumerate(dev_panel):
        ok_p1 = r_rf["records"][i]["correct"]
        vis_p1 = r_rf["records"][i]["p1_visible"]
        any_ok = ok_p1 or any(_grade_panel_item(it, br[0])[0] for br in rk4[i])
        if ok_p1:
            n_p1_pass += 1
        elif not vis_p1:
            n_missing_vis += 1
        elif any_ok:
            n_valid_discarded += 1
        else:
            n_zero_valid += 1
    diag_tax = {
        "n": len(dev_panel),
        "p1_pass": n_p1_pass,
        "missing_visible_final": n_missing_vis,
        "valid_candidate_discarded_k4": n_valid_discarded,
        "zero_valid_candidate_k4": n_zero_valid,
        "oracle_k4_rate": round((n_p1_pass + n_valid_discarded) / max(1, len(dev_panel)), 4),
    }
    print(f"[STEP 1 DIAGNOSTIC TAXONOMY] {diag_tax}", flush=True)

    # 2. Separate AA Nonlinear Omniscience Confidence-Threshold Sweep on frozen 9B!
    cal_sys = (
        "Answer the factual question concisely. First state your calibrated probability (0-100) that your answer is exact "
        "(`CONFIDENCE: <0-100>`). If the premise is false or entity does not exist, set CONFIDENCE: 0 and answer ABSTAIN. "
        "End with `FINAL_ANSWER: <short exact answer or ABSTAIN>`."
    )
    cal_prompts = [_fmt_chat(tok, cal_sys, it["prompt"]) for it in fcal_panel]
    cal_outs = _generate_with_rf(llm, cal_prompts, max_tokens=2048, n=1, temp=0.0, rf_toks=128, seed=20262)
    cal_preds = []
    for it, row in zip(fcal_panel, cal_outs):
        tail = _strip_think_for_verify(row[0][0], require_think_close=True)
        cm = re.findall(r"CONFIDENCE\s*:\s*(\d{1,3})", tail, flags=re.IGNORECASE)
        am = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", tail, flags=re.IGNORECASE)
        conf = min(100, max(0, int(cm[-1]))) if cm else 0
        ans = am[-1].strip() if am else "ABSTAIN"
        is_abs = (not ans) or ans.upper().startswith("ABSTAIN")
        is_corr = (not is_abs) and (it["kind"] == "fact") and grade_factual_exact(ans, it["gold"], tuple(it.get("aliases", [])))
        cal_preds.append({"id": it["id"], "kind": it["kind"], "conf": conf, "abstained_raw": is_abs, "correct_if_answered": is_corr})

    sweep = []
    for tau in (0, 20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95):
        c = w = a = 0
        for p in cal_preds:
            if p["abstained_raw"] or p["conf"] < tau:
                a += 1
            elif p["correct_if_answered"]:
                c += 1
            else:
                w += 1
        sc = compute_aa_omniscience_score(c, w, 0, a)
        sweep.append({"tau": tau, "C": c, "W": w, "A": a, **sc})
    best_tau = max([s for s in sweep if s["C"] > 0] or sweep, key=lambda x: x["index_pts"])
    print(f"[OMNISCIENCE CALIBRATION SWEEP] best_tau={best_tau}", flush=True)

    out = {
        "step": "Step 1 Pre-SFT Frozen 9B Diagnostic + AA Omniscience Calibration Sweep",
        "dev_stock_std": r_std,
        "dev_stock_rf": r_rf,
        "failure_taxonomy": diag_tax,
        "omniscience_sweep": sweep,
        "omniscience_best_tau": best_tau,
    }
    Path("/vol/modal_step1_diagnostic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.function(gpu="H100", timeout=2400, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def train_and_gate_exec_recover(epochs: int = 2, lr: float = 3e-5, lora_r: int = 64) -> dict[str, Any]:
    """Step 3: Train ONE `r=64` `E_exec_recover` (SFT-First, strict action-only loss mask) + Paired Blind Gate + Retention!"""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from vllm import LLM

    t0 = time.time()
    exp, data, aa = _unpack_aa_env()
    from build_e_exec_recover_minsky import EXEC_RECOVER_SYSTEM_PROMPT
    from modal_step0_repair_and_controls import _eval_vllm_strict
    from modal_vllm_crown_eval import _eval_vllm_lcb_hidden

    train_all = json.loads((aa / "e_exec_recover_train.json").read_text(encoding="utf-8"))
    blind_panel = json.loads((aa / "blind_panel.json").read_text(encoding="utf-8"))
    b_stem = json.loads((data / "E_stem_bundle.json").read_text(encoding="utf-8"))
    b_code = json.loads((data / "E_code_bundle.json").read_text(encoding="utf-8"))
    stem60 = b_stem["eval_suites"]["mmlu_pro_stem_eval"][:60]
    lcb40 = b_code["eval_suites"]["livecodebench_lite_eval"][:40]

    # 10% family-grouped held-out validation split (ZERO family leakage!)
    rng = random.Random(20261218)
    fams = sorted({x["family_id"] for x in train_all})
    rng.shuffle(fams)
    val_fams = set(fams[: max(12, len(fams) // 10)])
    train_rows = [x for x in train_all if x["family_id"] not in val_fams]
    val_rows = [x for x in train_all if x["family_id"] in val_fams]
    print(f"[SFT SPLIT] train={len(train_rows)} rows ({len(fams)-len(val_fams)} families) | val={len(val_rows)} rows ({len(val_fams)} families)", flush=True)

    base_model = "Qwen/Qwen3.5-9B"
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lcfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    peft_model = get_peft_model(model, lcfg)
    peft_model.config.use_cache = False

    # Pre-tokenize with STRICT action-only loss masking + final-action survival assertion!
    eos_id = tok.eos_token_id
    max_seq = 4608

    def _encode_sample(row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor] | None:
        p_str = _fmt_chat(tok, row["system"], row["prompt"])
        p_ids = tok.encode(p_str, add_special_tokens=False)
        t_ids = tok.encode(row["response"], add_special_tokens=False)
        if isinstance(eos_id, int) and (not t_ids or t_ids[-1] != eos_id):
            t_ids.append(eos_id)
        full = p_ids + t_ids
        if len(full) > max_seq:
            return None  # NEVER silently chop off the final action!
        labels = [-100] * len(p_ids) + list(t_ids)
        assert all(x == -100 for x in labels[: len(p_ids)]), "Prompt/observation token leaked into loss!"
        assert labels[-1] == t_ids[-1] and labels[-1] != -100, "Final action token lost!"
        return torch.tensor([full], dtype=torch.long), torch.tensor([labels], dtype=torch.long)

    enc_train = [x for x in (_encode_sample(r) for r in train_rows) if x is not None]
    enc_val = [x for x in (_encode_sample(r) for r in val_rows) if x is not None]
    print(f"[SFT ENCODED] kept train={len(enc_train)}/{len(train_rows)}, val={len(enc_val)}/{len(val_rows)} (0 truncated finals, 0 leaked observation tokens)", flush=True)

    # Exact chunked CrossEntropyLoss over lm_head: prevents 248K-vocab full-sequence 6.1GB FP32 logit OOM!
    import torch.nn.functional as F

    def _get_backbone_and_lmhead(pm: Any):
        base_m = pm.get_base_model() if hasattr(pm, "get_base_model") else pm
        lm_head = base_m.get_output_embeddings()
        backbone = getattr(base_m, "model", None) or getattr(base_m, "language_model", None)
        return backbone, lm_head

    _bb, _lmh = _get_backbone_and_lmhead(peft_model)

    def _chunked_exact_ce_loss(inp_t: torch.Tensor, lbl_t: torch.Tensor, chunk_sz: int = 256) -> torch.Tensor:
        out_bb = _bb(input_ids=inp_t, use_cache=False)
        h = out_bb.last_hidden_state[:, :-1, :]  # (1, T-1, D)
        y = lbl_t[:, 1:]                         # (1, T-1)
        valid_mask = y.ne(-100)
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            return h.sum() * 0.0
        # Only project & compute CE on supervised action positions (skips 100% of masked prompt tokens too -> 2x faster & 12x less VRAM!)
        h_act = h[valid_mask]   # (N_act, D)
        y_act = y[valid_mask]   # (N_act,)
        loss_sum = h.new_zeros((), dtype=torch.float32)
        for s in range(0, h_act.size(0), chunk_sz):
            logits_c = _lmh(h_act[s : s + chunk_sz]).float()
            loss_sum = loss_sum + F.cross_entropy(logits_c, y_act[s : s + chunk_sz], reduction="sum")
        return loss_sum / float(n_valid)

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    grad_accum = 8
    total_steps = max(1, (len(enc_train) * epochs) // grad_accum)
    best_val = 1e9
    best_dir = Path("/tmp/adapter_E_exec_recover")
    best_dir.mkdir(parents=True, exist_ok=True)
    train_hist = []

    def _eval_val() -> float:
        peft_model.eval()
        tot = 0.0
        with torch.no_grad():
            for inp, lbl in enc_val:
                tot += float(_chunked_exact_ce_loss(inp.cuda(), lbl.cuda()).item())
        peft_model.train()
        return tot / max(1, len(enc_val))

    step_i = 0
    for ep in range(1, epochs + 1):
        rng.shuffle(enc_train)
        peft_model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for idx, (inp, lbl) in enumerate(enc_train, 1):
            raw_loss = _chunked_exact_ce_loss(inp.cuda(), lbl.cuda())
            loss = raw_loss / grad_accum
            loss.backward()
            ep_loss += float(raw_loss.detach().item())
            del raw_loss, loss
            if idx % grad_accum == 0 or idx == len(enc_train):
                step_i += 1
                # Linear warmup (10%) + cosine decay
                frac = step_i / max(1, total_steps)
                cur_lr = lr * (min(1.0, frac / 0.1) if frac < 0.1 else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (frac - 0.1) / 0.9))))
                for pg in opt.param_groups:
                    pg["lr"] = max(lr * 0.1, cur_lr)
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        vl = _eval_val()
        tl = ep_loss / max(1, len(enc_train))
        train_hist.append({"epoch": ep, "train_loss": round(tl, 4), "val_loss": round(vl, 4)})
        print(f"[SFT E_exec_recover] epoch={ep}/{epochs} train_loss={tl:.4f} val_loss={vl:.4f}", flush=True)
        if vl < best_val:
            best_val = vl
            peft_model.save_pretrained(str(best_dir))

    # Archive frozen SFT adapter cleanly onto Modal Volume!
    tar_out = Path("/vol/adapter_E_exec_recover.tar.gz")
    with tarfile.open(tar_out, "w:gz") as tf:
        tf.add(best_dir, arcname="adapter_E_exec_recover")
    vol.commit()

    # Merge onto immutable BF16 copy for fast vLLM Paired Blind Gate!
    merged_dir = Path("/tmp/merged_E_exec_recover")
    del peft_model, opt
    gc.collect()
    torch.cuda.empty_cache()
    base_clean = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    pm_load = PeftModel.from_pretrained(base_clean, str(best_dir), is_trainable=False)
    merged = pm_load.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    del pm_load, merged, base_clean, model
    gc.collect()
    torch.cuda.empty_cache()

    llm_kw = dict(dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})

    # --- ARM 1: Stock 9B + Reserved Finish + Flat Clean Retry (+ Retention Baselines!) ---
    llm_s = LLM(model=base_model, **llm_kw)
    arm1 = _eval_exec_panel(llm_s, tok, blind_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="arm1_stock_rf_retry", max_tokens=6144, rf_toks=256, max_attempts=2, use_minsky_compact_ret=False)
    ret_stem_base = _eval_vllm_strict(llm_s, tok, "E_stem", "ret_mmlu_stem", stem60, k_branches=1, max_tokens=8192, arm_tag="ret_stock_9b", reserved_finish_toks=256)
    ret_lcb_base = _eval_vllm_lcb_hidden(llm_s, tok, lcb40, arm_tag="ret_stock_9b", max_attempts=2, max_tokens=8192)
    del llm_s
    gc.collect()
    torch.cuda.empty_cache()

    # --- ARM 2 (Flat Retry) & ARM 3 (Minsky Compact Rollback) on Frozen SFT `E_exec_recover` (+ Retention!) ---
    llm_e = LLM(model=str(merged_dir), **llm_kw)
    arm2 = _eval_exec_panel(llm_e, tok, blind_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="arm2_exec_flat", max_tokens=6144, rf_toks=256, max_attempts=2, use_minsky_compact_ret=False)
    arm3 = _eval_exec_panel(llm_e, tok, blind_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="arm3_exec_minsky", max_tokens=6144, rf_toks=256, max_attempts=2, use_minsky_compact_ret=True)
    ret_stem_exp = _eval_vllm_strict(llm_e, tok, "E_stem", "ret_mmlu_stem", stem60, k_branches=1, max_tokens=8192, arm_tag="ret_exec_rec", reserved_finish_toks=256)
    ret_lcb_exp = _eval_vllm_lcb_hidden(llm_e, tok, lcb40, arm_tag="ret_exec_rec", max_attempts=2, max_tokens=8192)
    del llm_e
    gc.collect()
    torch.cuda.empty_cache()

    boot_arm3_vs_arm1 = _paired_bootstrap_weighted(arm1["records"], arm3["records"])
    boot_arm2_vs_arm1 = _paired_bootstrap_weighted(arm1["records"], arm2["records"])
    boot_arm3_vs_arm2 = _paired_bootstrap_weighted(arm2["records"], arm3["records"])

    # Retention deltas
    stem_delta_pp = round((ret_stem_exp["pass_at_1"] - ret_stem_base["pass_at_1"]) * 100.0, 2)
    lcb_delta_pp = round((ret_lcb_exp["final_hidden_acc"] - ret_lcb_base["final_hidden_acc"]) * 100.0, 2)

    out = {
        "step": "Step 3 SFT-First E_exec_recover (r=64) + Paired Blind Gate + Retention",
        "wall_s": round(time.time() - t0, 2),
        "sft_config": {"lora_r": lora_r, "lr": lr, "epochs": epochs, "train_n": len(enc_train), "val_n": len(enc_val), "action_only_loss_mask": True},
        "sft_history": train_hist,
        "adapter_vol_path": "/vol/adapter_E_exec_recover.tar.gz",
        "verdict_arm3_vs_arm1": boot_arm3_vs_arm1,
        "verdict_arm2_vs_arm1": boot_arm2_vs_arm1,
        "verdict_arm3_vs_arm2": boot_arm3_vs_arm2,
        "retention": {
            "mmlu_stem_base": ret_stem_base["pass_at_1"],
            "mmlu_stem_exec": ret_stem_exp["pass_at_1"],
            "mmlu_stem_delta_pp": stem_delta_pp,
            "lcb40_base": ret_lcb_base["final_hidden_acc"],
            "lcb40_exec": ret_lcb_exp["final_hidden_acc"],
            "lcb40_delta_pp": lcb_delta_pp,
        },
        "arms": {"arm1_stock_rf_retry": arm1, "arm2_exec_flat": arm2, "arm3_exec_minsky": arm3},
    }
    Path("/vol/modal_step3_train_and_gate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    print(f"\n[STEP 3 VERDICT] Arm3 vs Arm1: {boot_arm3_vs_arm1} | Retention: STEM={stem_delta_pp:+.2f}pp, LCB={lcb_delta_pp:+.2f}pp", flush=True)
    return out


@app.local_entrypoint()
def main(mode: str = "diagnostic"):
    out_dir = Path("/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts")
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "diagnostic":
        r = run_step1_diagnostic.remote()
        p = out_dir / "modal_step1_diagnostic_receipt.json"
        p.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"[SAVED] {p}", flush=True)
    elif mode == "train_and_gate":
        r = train_and_gate_exec_recover.remote()
        p = out_dir / "modal_step3_train_and_gate_receipt.json"
        p.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"[SAVED] {p}", flush=True)
    else:
        raise ValueError(f"Unknown mode: {mode}")
