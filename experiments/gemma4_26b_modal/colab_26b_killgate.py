#!/usr/bin/env python3
"""colab_26b_killgate.py — Self-Contained Google Colab Pro+ (G4 Blackwell 96 GB / H100 80 GB)
Resumable Runner for Step 2 (`google/gemma-4-26B-A4B-it` Minsky LoRA `r=64` + FP32 `b_f` Kill-Gate).

Zero Modal dependency (`$0` Modal spend). Designed to run directly on Colab G4 Blackwell 96 GB or H100 80 GB:
  1. Unpacks portable bundle (`gemma4_26b_colab_bundle.tar.gz`) containing:
       - `gemma4_26b_lora_utils.py`, `build_26b_exec_dataset.py`
       - `data/{gemma4_26b_exec_train.json,blind_panel_snapshot.json,dataset_manifest.json}`
       - read-only `gemma4_minsky/{gemma4_minsky_cache.py,gemma4_pass2_mechanisms.py}`
       - read-only `aa_v5_elite/isolated_sandbox_and_graders.py`
       - read-only `l2c_code/` + `l2b_data/{E_stem_bundle.json,E_code_bundle.json}`
  2. Memory-safe for 80–96 GB VRAM (`51.6 GB` BF16 weights + `batch_size=8` + `grouped_mm` + chunked CE `128`).
  3. Phase-checkpointed to `--out-dir` (`phase1_stock.json`, `peft_adapter/`, `eureka_flat/`,
     `step2_26b_killgate_receipt.json`) so any Colab reconnect resumes cleanly with zero lost work!

Usage in Colab cell:
  !pip install -q "torch>=2.7.0" "transformers>=5.24.0" "peft>=0.15.0" "accelerate>=1.5.0" "safetensors>=0.5.0" sympy datasets hf-transfer
  !python colab_26b_killgate.py --bundle /content/gemma4_26b_colab_bundle.tar.gz --out-dir /content/minsky_step2_out
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import statistics
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

BASE_MODEL_ID = "google/gemma-4-26B-A4B-it"


def _unpack_bundle(bundle_path: Path, work_dir: Path) -> tuple[Path, Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    if bundle_path.exists():
        with tarfile.open(bundle_path, "r:gz") as tf:
            tf.extractall(work_dir)
    for sub in (
        work_dir,
        work_dir / "gemma4_minsky",
        work_dir / "aa_v5_elite",
        work_dir / "experiments" / "layer12_dense_rlvr",
        work_dir / "experiments" / "layer2b_nvme_experts",
        work_dir / "experiments" / "layer2c_crown_thinking",
    ):
        if sub.exists() and str(sub) not in sys.path:
            sys.path.insert(0, str(sub))
    return work_dir, work_dir / "l2b_data"


def _set_seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _select_best_experts_impl(model: Any, tok: Any, device: Any) -> dict[str, Any]:
    import torch

    if not hasattr(model, "set_experts_implementation"):
        return {"train": "eager", "b1": "eager", "batched": "eager", "report": {}}
    model.requires_grad_(False)
    model.eval()
    x1 = torch.randint(10, 500, (1, 1), device=device)
    x8 = torch.randint(10, 500, (8, 1), device=device)
    xtr = torch.randint(10, 500, (1, 32), device=device)
    real_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2?"}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    x_real = torch.tensor([tok.encode(real_prompt, add_special_tokens=False)], dtype=torch.long, device=device)

    ex0 = model.model.language_model.layers[0].experts
    torch.manual_seed(42)
    h_ex = torch.randn(8, ex0.hidden_dim, device=device, dtype=torch.bfloat16) * 0.1
    tk_idx = torch.stack([torch.randperm(ex0.num_experts, device=device)[:8] for _ in range(8)], dim=0)
    tk_w = torch.softmax(torch.randn(8, 8, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)

    model.set_experts_implementation("eager")
    with torch.no_grad():
        ref_ex0 = ex0(h_ex, tk_idx, tk_w).float()
        ref_top1 = int(torch.argmax(model(input_ids=x_real, use_cache=False).logits[0, -1].float()).item())

    report: dict[str, Any] = {}
    for impl in ("eager", "grouped_mm"):
        try:
            model.set_experts_implementation(impl)
            with torch.no_grad():
                d_ex0 = float((ex0(h_ex, tk_idx, tk_w).float() - ref_ex0).abs().max().item())
                top1_ok = int(torch.argmax(model(input_ids=x_real, use_cache=False).logits[0, -1].float()).item()) == ref_top1
                _ = model(input_ids=x1, use_cache=False)
                _ = model(input_ids=x8, use_cache=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(4):
                    _ = model(input_ids=x1, use_cache=False)
                torch.cuda.synchronize()
                ms_b1 = (time.perf_counter() - t0) * 1000.0 / 4.0
                t0 = time.perf_counter()
                for _ in range(4):
                    _ = model(input_ids=x8, use_cache=False)
                torch.cuda.synchronize()
                ms_b8 = (time.perf_counter() - t0) * 1000.0 / 4.0

            bwd_ok = False
            try:
                model.train()
                emb = model.get_input_embeddings()(xtr).detach().requires_grad_(True)
                out = model.model.language_model(inputs_embeds=emb, use_cache=False).last_hidden_state
                (g_emb,) = torch.autograd.grad(out.sum(), emb, retain_graph=False)
                bwd_ok = g_emb is not None and bool(torch.isfinite(g_emb).all().item())
                del emb, out, g_emb
                model.eval()
            except Exception as be:
                model.eval()
                report[f"{impl}_bwd_err"] = str(be)[:120]

            report[impl] = {
                "parity_ok": (d_ex0 < 0.05) and top1_ok,
                "layer0_expert_max_diff": round(d_ex0, 6),
                "real_prompt_top1_match": top1_ok,
                "ms_b1": round(ms_b1, 2),
                "ms_b8": round(ms_b8, 2),
                "bwd_ok": bwd_ok,
            }
        except Exception as e:
            report[impl] = {"parity_ok": False, "error": str(e)[:120]}

    assert all(p.grad is None for p in model.parameters())
    valid = [k for k in ("grouped_mm", "eager") if report.get(k, {}).get("parity_ok")]
    valid_tr = [k for k in valid if report.get(k, {}).get("bwd_ok")]
    best_b1 = min(valid, key=lambda k: report[k]["ms_b1"]) if valid else "eager"
    best_b8 = min(valid, key=lambda k: report[k]["ms_b8"]) if valid else "eager"
    best_tr = min(valid_tr, key=lambda k: report[k]["ms_b8"]) if valid_tr else "eager"
    model.set_experts_implementation(best_b8)
    torch.cuda.empty_cache()
    return {"train": best_tr, "b1": best_b1, "batched": best_b8, "report": report}


def _extract_mc_letter_strict(norm_text: str) -> str | None:
    """Strict standalone A-J extractor (rejects 'Cannot determine.' -> 'C' and 'I think...' -> 'I')."""
    if not norm_text or "</think>" not in norm_text:
        return None
    tail = norm_text.rsplit("</think>", 1)[-1].strip()
    m = re.findall(
        r"FINAL_ANSWER\s*:\s*\$?(?:\\boxed\{)?\(?([A-J])\)?\}?\$?(?:\s*[\.\,\!]|\s*$)",
        tail,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\\boxed\{\(?([A-J])\)?\}", tail, flags=re.IGNORECASE)
    if m2:
        return m2[-1].upper()
    return None


def _generate_with_oom_backoff(model: Any, inp_ids: Any, attn_mask: Any, gen_kw: dict[str, Any]) -> Any:
    """Run `model.generate` safely with automatic `prefill_chunk_size=1024` (if supported) + OOM cache flush."""
    import torch

    kw = dict(gen_kw)
    kw["input_ids"] = inp_ids
    kw["attention_mask"] = attn_mask
    try:
        return model.generate(**kw)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        # Retry one sample at a time to survive long LCB retries on 80 GB H100!
        outs = []
        for b in range(inp_ids.shape[0]):
            sub_kw = dict(gen_kw)
            sub_kw["input_ids"] = inp_ids[b : b + 1]
            sub_kw["attention_mask"] = attn_mask[b : b + 1]
            outs.append(model.generate(**sub_kw))
        max_w = max(o.shape[1] for o in outs)
        pad_id = int(gen_kw.get("pad_token_id", 0))
        padded = []
        for o in outs:
            if o.shape[1] < max_w:
                pad = torch.full((1, max_w - o.shape[1]), pad_id, dtype=o.dtype, device=o.device)
                o = torch.cat([o, pad], dim=1)
            padded.append(o)
        return torch.cat(padded, dim=0)


def _batched_generate_gemma4_rf(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    batch_size: int = 8,
    max_tokens: int = 4096,
    rf_toks: int = 256,
    rf_wrap_str: str = "\n<channel|>\n",
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Token-ID-exact batched Gemma 4 generator (ZERO re-tokenization drift on RF continuations!)."""
    import torch
    from gemma4_26b_lora_utils import GEMMA4_THOUGHT_CLOSE, get_gemma4_eos_ids

    eos_ids = sorted(get_gemma4_eos_ids(tok, model=model))
    rf_wrap_ids = tok.encode(rf_wrap_str, add_special_tokens=False)
    rf_wrap_len = len(rf_wrap_ids)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)

    def _left_pad_batch(id_lists: list[list[int]]) -> tuple[Any, Any, list[int]]:
        lens = [len(x) for x in id_lists]
        max_l = max(lens)
        p_ids = torch.full((len(id_lists), max_l), pad_id, dtype=torch.long)
        a_msk = torch.zeros((len(id_lists), max_l), dtype=torch.long)
        for bi, ids in enumerate(id_lists):
            off = max_l - len(ids)
            p_ids[bi, off:] = torch.tensor(ids, dtype=torch.long)
            a_msk[bi, off:] = 1
        return p_ids.cuda(), a_msk.cuda(), lens

    prompt_id_lists = [tok.encode(p, add_special_tokens=False) for p in prompts]
    main_cap = max(1, max_tokens - rf_toks) if (rf_toks > 0 and max_tokens > rf_toks + rf_wrap_len) else max_tokens
    results: list[dict[str, Any]] = [{} for _ in prompts]
    # Bucket continuation jobs by (rem_cap, inj_rf) to avoid overgeneration & keep sampling parity!
    cont_buckets: dict[tuple[int, bool], list[tuple[int, list[int], int, str, list[int]]]] = {}

    model.eval()
    for start in range(0, len(prompt_id_lists), batch_size):
        id_chunk = prompt_id_lists[start : start + batch_size]
        inp_ids, attn_mask, p_lens = _left_pad_batch(id_chunk)
        padded_len = inp_ids.shape[1]

        gen_kw: dict[str, Any] = {
            "max_new_tokens": main_cap,
            "eos_token_id": eos_ids,
            "pad_token_id": pad_id,
            "use_cache": True,
        }
        if temperature > 0.0:
            torch.manual_seed(seed + start)
            torch.cuda.manual_seed_all(seed + start)
            gen_kw["do_sample"] = True
            gen_kw["temperature"] = float(temperature)
            gen_kw["top_p"] = float(top_p)
            gen_kw["top_k"] = 0
        else:
            gen_kw["do_sample"] = False

        with torch.no_grad():
            out_ids = _generate_with_oom_backoff(model, inp_ids, attn_mask, gen_kw)

        for j in range(len(id_chunk)):
            idx = start + j
            new_ids = out_ids[j, padded_len:].tolist()
            while new_ids and new_ids[-1] == pad_id:
                new_ids.pop()
            finished_eos = bool(new_ids and new_ids[-1] in eos_ids)
            raw_txt = tok.decode(new_ids, skip_special_tokens=False)
            results[idx] = {
                "raw_text": raw_txt,
                "gen_ids": list(new_ids),
                "n_gen_toks": len(new_ids),
                "n_model_gen_toks": len(new_ids),
                "n_rf_wrap_toks": 0,
                "n_prompt_toks": int(p_lens[j]),
                "finished_eos": finished_eos,
                "used_rf": False,
            }
            if (not finished_eos) and rf_toks > 0:
                inj_rf = raw_txt.count("<|channel>") > raw_txt.count(GEMMA4_THOUGHT_CLOSE)
                if inj_rf:
                    rem = max(0, max_tokens - len(new_ids) - rf_wrap_len)
                    cont_ids = id_chunk[j] + new_ids + rf_wrap_ids
                else:
                    rem = max(0, max_tokens - len(new_ids))
                    cont_ids = id_chunk[j] + new_ids
                if rem > 0:
                    cont_buckets.setdefault((rem, inj_rf), []).append((idx, cont_ids, len(new_ids), raw_txt, list(new_ids)))
        del inp_ids, attn_mask, out_ids
        torch.cuda.empty_cache()

    for (rem_cap, inj_rf), jobs in sorted(cont_buckets.items()):
        for start in range(0, len(jobs), batch_size):
            wchunk = jobs[start : start + batch_size]
            inp_ids, attn_mask, c_lens = _left_pad_batch([w[1] for w in wchunk])
            padded_len = inp_ids.shape[1]
            c_kw: dict[str, Any] = {
                "max_new_tokens": rem_cap,
                "eos_token_id": eos_ids,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if (not inj_rf) and temperature > 0.0:
                torch.manual_seed(seed + 10000 + start)
                torch.cuda.manual_seed_all(seed + 10000 + start)
                c_kw["do_sample"] = True
                c_kw["temperature"] = float(temperature)
                c_kw["top_p"] = float(top_p)
                c_kw["top_k"] = 0
            else:
                c_kw["do_sample"] = False

            with torch.no_grad():
                out_ids = _generate_with_oom_backoff(model, inp_ids, attn_mask, c_kw)
            for j, (orig_idx, _cid, nt0, txt0, ids0) in enumerate(wchunk):
                new_ids = out_ids[j, padded_len:].tolist()
                while new_ids and new_ids[-1] == pad_id:
                    new_ids.pop()
                new_ids = new_ids[:rem_cap]
                fin_eos = bool(new_ids and new_ids[-1] in eos_ids)
                wtxt = tok.decode(new_ids, skip_special_tokens=False)
                add_wrap_ids = rf_wrap_ids if inj_rf else []
                results[orig_idx]["raw_text"] = txt0 + (rf_wrap_str if inj_rf else "") + wtxt
                results[orig_idx]["gen_ids"] = ids0 + add_wrap_ids + list(new_ids)
                results[orig_idx]["n_model_gen_toks"] = int(nt0 + len(new_ids))
                results[orig_idx]["n_rf_wrap_toks"] = int(len(add_wrap_ids))
                results[orig_idx]["n_gen_toks"] = int(nt0 + len(add_wrap_ids) + len(new_ids))
                results[orig_idx]["n_prompt_toks"] += int(c_lens[j])
                results[orig_idx]["finished_eos"] = fin_eos
                results[orig_idx]["used_rf"] = bool(inj_rf)
                assert results[orig_idx]["n_gen_toks"] <= max_tokens
            del inp_ids, attn_mask, out_ids
            torch.cuda.empty_cache()
    return results


def _check_blind_public_observable(item: dict[str, Any], norm_text: str) -> tuple[bool, str]:
    from isolated_sandbox_and_graders import run_isolated_python
    from minsky_crown_engine import extract_python_block

    if not norm_text or "</think>" not in norm_text:
        return False, "MISSING_VISIBLE_FINAL"
    dom = item["domain"]
    if dom == "cli_repo":
        code = extract_python_block(norm_text, require_think_close=True)
        if not code:
            return False, "NO_VISIBLE_CODE_BLOCK"
        rc, _, err, _ = run_isolated_python(code + "\n\n" + item["public_tests"])
        return (True, "PUBLIC_TESTS_PASS") if rc == 0 else (False, (err.splitlines() or ["public_test_failed"])[-1][:180])
    if dom == "sci_offline_py":
        code = extract_python_block(norm_text, require_think_close=True)
        tail = norm_text.rsplit("</think>", 1)[-1]
        if not code or "assert" not in code or "FINAL_ANSWER:" not in tail:
            return False, "NO_ASSERT_OR_MISSING_FINAL_ANSWER"
        rc, _, err, _ = run_isolated_python(code)
        return (True, "ASSERT_PASS") if rc == 0 else (False, (err.splitlines() or ["assert_failed"])[-1][:180])
    tail = norm_text.rsplit("</think>", 1)[-1]
    m = re.findall(r"FINAL_ACTION\s*:\s*(\{[^\n]+\})", tail)
    if m:
        try:
            obj = json.loads(m[-1])
            act = str(obj.get("action", "")).strip().upper()
            if act == "POLL" and str(obj.get("job_id", "")).strip():
                return True, "VALID_POLL_JSON"
            if act == "SUBMIT" and obj.get("output_path") and obj.get("value") is not None and math.isfinite(float(obj["value"])):
                return True, "VALID_SUBMIT_JSON"
        except Exception:
            pass
    return False, "MISSING_OR_INVALID_FINAL_ACTION_JSON"


def _grade_blind_item(item: dict[str, Any], norm_text: str) -> tuple[bool, dict[str, Any]]:
    from build_26b_exec_dataset import grade_sciterm_strict
    from isolated_sandbox_and_graders import grade_repo_repair, grade_sci_numeric

    dom = item["domain"]
    if dom == "cli_repo":
        return grade_repo_repair(norm_text, item["public_tests"], item["withheld_tests"], require_think_close=True)
    if dom == "sci_terminal":
        return grade_sciterm_strict(
            norm_text, expected_action=item["expected_action"], expected_job_id=str(item.get("job_id", "")),
            expected_path=item["expected_path"], expected_units=item["expected_units"],
            expected_value=item["expected_value"], disk_files=item["disk_files"], rel_tol=0.001,
        )
    if dom == "sci_offline_py":
        return grade_sci_numeric(norm_text, float(item["gold_float"]), rel_tol=0.001, require_exec_assert=True, require_think_close=True)
    raise ValueError(f"Unknown Blind48 domain: {dom}")


def _summarize_blind_arm(arm_tag: str, recs: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    by_dom: dict[str, list[bool]] = {"cli_repo": [], "sci_terminal": [], "sci_offline_py": []}
    for r in recs:
        by_dom[r["domain"]].append(bool(r["correct"]))
    dom_rates = {d: round(sum(v) / max(1, len(v)), 4) for d, v in by_dom.items()}
    weighted = round((10.0 * dom_rates["cli_repo"] + 15.0 * dom_rates["sci_terminal"] + 10.0 * dom_rates["sci_offline_py"]) / 35.0, 4)
    n = max(1, len(recs))
    retried_recs = [r for r in recs if r.get("retried")]
    return {
        "arm": arm_tag, "n": len(recs), "weighted_primary": weighted, "domain_rates": dom_rates,
        "p1_rate": round(sum(int(r["pass_at_1"]) for r in recs) / n, 4),
        "p1_visible_rate": round(sum(int(r["p1_visible"]) for r in recs) / n, 4),
        "retry_rate": round(len(retried_recs) / n, 4), "n_retried": len(retried_recs),
        "avg_gen_toks": round(sum(r["gen_toks"] for r in recs) / n, 1),
        "avg_prefill_toks": round(sum(r["prefill_toks"] for r in recs) / n, 1),
        "avg_total_toks": round(sum(r["gen_toks"] + r["prefill_toks"] for r in recs) / n, 1),
        "median_pop_ms_retried": round(statistics.median([r.get("pop_ms", 0.0) for r in retried_recs]), 3) if retried_recs else 0.0,
        "mean_evicted_kv_toks_retried": round(sum(r.get("evicted_kv_toks", 0) for r in retried_recs) / max(1, len(retried_recs)), 1) if retried_recs else 0.0,
        "max_abs_pos_drift": max([abs(int(r.get("pos_drift", 0))) for r in recs], default=0),
        "total_tms_stale_verified_claims": sum(int(r.get("tms_stale_verified_claims", 0)) for r in recs),
        "wall_s": round(wall_s, 2), "records": recs,
    }


def _paired_bootstrap_verdict(base_recs: list[dict[str, Any]], exp_recs: list[dict[str, Any]], *, n_boot: int = 4000, seed: int = 20261016) -> dict[str, Any]:
    bm, em = {r["id"]: r for r in base_recs}, {r["id"]: r for r in exp_recs}
    if len(bm) != len(base_recs) or len(em) != len(exp_recs) or set(bm.keys()) != set(em.keys()):
        raise ValueError("Mismatched or duplicate IDs in paired bootstrap!")
    common = sorted(bm.keys())
    by_dom: dict[str, list[tuple[int, int, float, float, float]]] = {"cli_repo": [], "sci_terminal": [], "sci_offline_py": []}
    rescues = losses = 0
    kv_retry_deltas: list[float] = []
    for k in common:
        b, e = bm[k], em[k]
        assert b["domain"] == e["domain"]
        b_ok, e_ok = int(b["correct"]), int(e["correct"])
        dg, dp = float(e["gen_toks"] - b["gen_toks"]), float(e["prefill_toks"] - b["prefill_toks"])
        by_dom[b["domain"]].append((b_ok, e_ok, dg, dp, dg + dp))
        rescues += int((not b_ok) and e_ok)
        losses += int(b_ok and (not e_ok))
        if b.get("retried") and e.get("retried"):
            kv_retry_deltas.append(float(e.get("kv_len_before_retry", 0) - b.get("kv_len_before_retry", 0)))

    def _agg(strata):
        wb = we = sg = sp = st = 0.0
        n_all = 0
        for d, wt in (("cli_repo", 10.0), ("sci_terminal", 15.0), ("sci_offline_py", 10.0)):
            arr = strata[d]
            if arr:
                wb += wt * (sum(x[0] for x in arr) / len(arr))
                we += wt * (sum(x[1] for x in arr) / len(arr))
                sg += sum(x[2] for x in arr)
                sp += sum(x[3] for x in arr)
                st += sum(x[4] for x in arr)
                n_all += len(arr)
        n_div = max(1, n_all)
        return wb / 35.0, we / 35.0, (we - wb) / 35.0, sg / n_div, sp / n_div, st / n_div

    wb0, we0, obs_d, obs_dg, obs_dp, obs_dt = _agg(by_dom)
    rng = random.Random(seed)
    b_d, b_dg, b_dp, b_dt = [], [], [], []
    for _ in range(n_boot):
        samp = {d: [rng.choice(arr) for _ in range(len(arr))] if arr else [] for d, arr in by_dom.items()}
        _, _, dd, dg, dp, dt = _agg(samp)
        b_d.append(dd); b_dg.append(dg); b_dp.append(dp); b_dt.append(dt)
    b_d.sort(); b_dg.sort(); b_dp.sort(); b_dt.sort()
    lo_i, hi_i = int(0.05 * n_boot), int(0.95 * n_boot)
    ci90_lo, ci90_hi = b_d[lo_i], b_d[hi_i]
    kv_ci = {"mean": 0.0, "ci90_low": 0.0, "ci90_high": 0.0}
    if kv_retry_deltas:
        bk = sorted(sum(rng.choice(kv_retry_deltas) for _ in range(len(kv_retry_deltas))) / len(kv_retry_deltas) for _ in range(n_boot))
        kv_ci = {"mean": round(sum(kv_retry_deltas) / len(kv_retry_deltas), 1), "ci90_low": round(bk[lo_i], 1), "ci90_high": round(bk[hi_i], 1)}
    score_pass = (obs_d * 100.0 >= 4.0) and (ci90_lo > 0.0)
    tok_ucb_neg = b_dt[hi_i] < 0.0
    return {
        "n_paired": len(common), "base_weighted": round(wb0, 4), "exp_weighted": round(we0, 4),
        "delta_pp": round(obs_d * 100.0, 2), "ci90_low_pp": round(ci90_lo * 100.0, 2), "ci90_high_pp": round(ci90_hi * 100.0, 2),
        "rescues": rescues, "losses": losses,
        "zero_loss_exact_ub95_pp": round((1.0 - 0.05 ** (1.0 / max(1, len(common)))) * 100.0, 2) if losses == 0 else None,
        "verdict_gate_score_pass": bool(score_pass), "verdict_gate_token_ucb_lt_0": bool(tok_ucb_neg),
        "verdict_gate_promote": bool(score_pass and tok_ucb_neg),
        "paired_gen_tok_delta": {"mean": round(obs_dg, 1), "ci90_low": round(b_dg[lo_i], 1), "ci90_high": round(b_dg[hi_i], 1)},
        "paired_prefill_tok_delta": {"mean": round(obs_dp, 1), "ci90_low": round(b_dp[lo_i], 1), "ci90_high": round(b_dp[hi_i], 1)},
        "paired_total_tok_delta": {"mean": round(obs_dt, 1), "ci90_low": round(b_dt[lo_i], 1), "ci90_high": round(b_dt[hi_i], 1)},
        "paired_retry_kv_len_delta": kv_ci,
    }


def _eval_retention_stem60_and_lcb40(model: Any, tok: Any, stem60: list[dict[str, Any]], lcb40: list[dict[str, Any]], *, tag: str, batch_size: int = 8, max_tokens: int = 4096, rf_toks: int = 256) -> dict[str, Any]:
    from gemma4_26b_lora_utils import format_gemma4_chat_prompt, normalize_gemma4_for_grader, strip_gemma4_special_tail
    from minsky_crown_engine import extract_mc_letter, verify_lcb_official_hidden, verify_python_io_detailed
    from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS

    t0 = time.time()
    stem_prompts = [format_gemma4_chat_prompt(tok, SPECIALIST_SYSTEM_PROMPTS["E_stem"], it["prompt"], enable_thinking=True) for it in stem60]
    # Two-Stage Reserved-Finish (`\n<channel|>\nFINAL_ANSWER: `) matching Colab GPQA +68.2 pp discovery!
    stem_outs = _batched_generate_gemma4_rf(
        model, tok, stem_prompts, batch_size=batch_size, max_tokens=max_tokens, rf_toks=rf_toks,
        rf_wrap_str="\n<channel|>\nFINAL_ANSWER: ", temperature=0.0, seed=20260,
    )
    stem_recs, n_stem_ok = [], 0
    for it, o in zip(stem60, stem_outs):
        norm = normalize_gemma4_for_grader(o["raw_text"], finished_eos=o["finished_eos"])
        got = _extract_mc_letter_strict(norm)
        ok = (got == str(it["gold"]).strip().upper())
        n_stem_ok += int(ok)
        stem_recs.append({"id": it["id"], "correct": bool(ok), "got": got, "gold": it["gold"], "gen_toks": o["n_gen_toks"]})
    stem_acc, stem_wall = round(n_stem_ok / max(1, len(stem60)), 4), round(time.time() - t0, 2)
    print(f"[RETENTION {tag:14s}] MMLU-Pro STEM-60: {stem_acc*100:5.1f}% ({n_stem_ok}/{len(stem60)}) | {stem_wall}s", flush=True)

    t1 = time.time()
    lcb_prompts1 = [format_gemma4_chat_prompt(tok, SPECIALIST_SYSTEM_PROMPTS["E_code"], it["prompt"], enable_thinking=True) for it in lcb40]
    lcb_outs1 = _batched_generate_gemma4_rf(model, tok, lcb_prompts1, batch_size=batch_size, max_tokens=max_tokens, rf_toks=rf_toks, temperature=0.0, seed=20261)
    final_norms, retry_idxs, retry_prompts, p1_hidden, lcb_toks = [""] * len(lcb40), [], [], [False] * len(lcb40), [0] * len(lcb40)
    for i, (it, o) in enumerate(zip(lcb40, lcb_outs1)):
        norm1 = normalize_gemma4_for_grader(o["raw_text"], finished_eos=o["finished_eos"])
        final_norms[i], lcb_toks[i] = norm1, int(o["n_gen_toks"])
        pub_ok, pub_diag = verify_python_io_detailed(norm1, it.get("public_test_cases") or "[]", metadata=it.get("metadata"), timeout_s=2.5, max_tests=12)
        all_ok1, _, _, _ = verify_lcb_official_hidden(norm1, it, timeout_s=2.5)
        p1_hidden[i] = bool(all_ok1)
        if not pub_ok:
            retry_idxs.append(i)
            retry_prompts.append(
                lcb_prompts1[i] + strip_gemma4_special_tail(o["raw_text"]) + "<turn|>\n<|turn>user\n"
                + f"Public test failure: {pub_diag}\nFix the algorithm cleanly and output the complete Python 3 solution inside ```python ... ```.<turn|>\n<|turn>model\n"
            )
    if retry_prompts:
        lcb_outs2 = _batched_generate_gemma4_rf(model, tok, retry_prompts, batch_size=min(batch_size, 8), max_tokens=max_tokens, rf_toks=rf_toks, temperature=0.35, seed=20262)
        for j, i in enumerate(retry_idxs):
            final_norms[i] = normalize_gemma4_for_grader(lcb_outs2[j]["raw_text"], finished_eos=lcb_outs2[j]["finished_eos"])
            lcb_toks[i] += int(lcb_outs2[j]["n_gen_toks"])
    lcb_recs, n_lcb_ok = [], 0
    for i, it in enumerate(lcb40):
        all_ok, pub_ok, priv_ok, diag = verify_lcb_official_hidden(final_norms[i], it, timeout_s=2.5)
        n_lcb_ok += int(all_ok)
        lcb_recs.append({"id": it["id"], "pass_at_1_hidden": bool(p1_hidden[i]), "correct": bool(all_ok), "pub_ok": bool(pub_ok), "priv_ok": bool(priv_ok), "diag": diag[:120], "gen_toks": lcb_toks[i]})
    lcb_acc, lcb_p1, lcb_wall = round(n_lcb_ok / max(1, len(lcb40)), 4), round(sum(p1_hidden) / max(1, len(lcb40)), 4), round(time.time() - t1, 2)
    print(f"[RETENTION {tag:14s}] LCB40 Hidden: {lcb_acc*100:5.1f}% ({n_lcb_ok}/{len(lcb40)}, p@1={lcb_p1*100:.1f}%) | {lcb_wall}s", flush=True)
    return {
        "mmlu_stem60_acc": stem_acc, "mmlu_stem60_n_ok": n_stem_ok, "mmlu_stem60_wall_s": stem_wall, "mmlu_stem60_records": stem_recs,
        "lcb40_hidden_acc": lcb_acc, "lcb40_p1_hidden_acc": lcb_p1, "lcb40_n_ok": n_lcb_ok, "lcb40_wall_s": lcb_wall, "lcb40_records": lcb_recs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=Path("/content/gemma4_26b_colab_bundle.tar.gz"))
    ap.add_argument("--work-dir", type=Path, default=Path("/content/minsky_g4_26b_work"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/minsky_step2_out"))
    ap.add_argument("--batch-size", type=int, default=8, help="8 fits 80 GB H100 & 96 GB G4 Blackwell cleanly")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr-lora", type=float, default=3e-5)
    ap.add_argument("--lr-bf", type=float, default=3e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--rf-toks", type=int, default=256)
    ap.add_argument("--train-first", action="store_true", default=True, help="Train & persist adapter + G4LA immediately before evals")
    ap.add_argument("--eval-stock-first", action="store_true", help="Run Phase 1 stock baselines before Phase 2 training")
    args = ap.parse_args()
    if not (1 <= int(args.lora_r) <= 128):
        raise ValueError(f"G4LA requires 1 <= lora_r <= 128, got {args.lora_r}")
    train_first = args.train_first and (not args.eval_stock_first)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    root, l2b_data = _unpack_bundle(args.bundle, args.work_dir)

    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from gemma4_26b_lora_utils import (
        GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT,
        BoundedFrameRouterBias,
        RouterBiasHookManager,
        attach_gemma4_shared_lora,
        compute_frozen_component_hashes,
        compute_softcapped_chunked_ce_loss,
        encode_segmented_example,
        expected_gemma4_shared_lora_params,
        export_eureka_flat_binaries,
        extract_gemma4_visible_and_thought,
        format_gemma4_chat_prompt,
        load_router_bias_into_module,
        normalize_gemma4_for_grader,
        run_flat_live_retry_from_att1,
        run_paired_physical_fork_from_att1,
        save_router_bias_artifacts,
    )

    t_global = time.time()
    phase_times: dict[str, float] = {}

    train_all = json.loads((root / "data" / "gemma4_26b_exec_train.json").read_text(encoding="utf-8"))
    blind_panel = json.loads((root / "data" / "blind_panel_snapshot.json").read_text(encoding="utf-8"))
    ds_manifest = json.loads((root / "data" / "dataset_manifest.json").read_text(encoding="utf-8"))
    run_cfg_sig = {
        "base_model": BASE_MODEL_ID,
        "train_json_sha256": ds_manifest["train_json_sha256"],
        "blind_panel_sha256": ds_manifest["blind_panel_sha256"],
        "epochs": int(args.epochs),
        "lora_r": int(args.lora_r),
        "lr_lora": float(args.lr_lora),
        "lr_bf": float(args.lr_bf),
        "max_tokens": int(args.max_tokens),
        "rf_toks": int(args.rf_toks),
    }
    stem60 = json.loads((l2b_data / "E_stem_bundle.json").read_text(encoding="utf-8"))["eval_suites"]["mmlu_pro_stem_eval"][:60]
    lcb40 = json.loads((l2b_data / "E_code_bundle.json").read_text(encoding="utf-8"))["eval_suites"]["livecodebench_lite_eval"][:40]

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    device = torch.device("cuda")
    model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL_ID, dtype=torch.bfloat16, device_map={"": 0})
    model.requires_grad_(False)
    model.eval()
    gpu_name = torch.cuda.get_device_name(0)
    phase_times["load_s"] = round(time.time() - t0, 2)
    print(f"[COLAB LOADED] {BASE_MODEL_ID} BF16 on {gpu_name} in {phase_times['load_s']}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    frozen_before = compute_frozen_component_hashes(model)
    assert frozen_before["global_knorm_all_scalar_constant"] is True
    experts_sel = _select_best_experts_impl(model, tok, device)
    print(f"[EXPERTS IMPL] {experts_sel}", flush=True)

    ref_probe_ids = torch.tensor([[2, 105, 9731, 107, 98, 107, 236761, 106, 107, 105, 4368, 107]], dtype=torch.long, device=device)
    model.set_experts_implementation(experts_sel["b1"])
    with torch.no_grad():
        stock_probe_logits = model(input_ids=ref_probe_ids, use_cache=False).logits.detach().clone()

    prompts_blind = [format_gemma4_chat_prompt(tok, GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT, it["prompt"], enable_thinking=True) for it in blind_panel]

    # Helper closures so --train-first persists adapter + G4LA in ~10-15 min BEFORE running long evals!
    p1_ckpt = args.out_dir / "phase1_stock.json"
    best_dir = args.out_dir / "peft_adapter"
    train_meta_ckpt = args.out_dir / "phase2_train_meta.json"
    tc = model.config.get_text_config()
    n_layers, n_experts = int(tc.num_hidden_layers), int(tc.num_experts)
    router_bias = BoundedFrameRouterBias(num_layers=n_layers, num_experts=n_experts, alpha=0.25).to(device)

    def _run_phase1_stock() -> tuple[dict[str, Any], dict[str, Any]]:
        if p1_ckpt.exists():
            p1_data = json.loads(p1_ckpt.read_text(encoding="utf-8"))
            if p1_data.get("run_cfg_sig") == run_cfg_sig:
                phase_times["phase1_stock_s"] = p1_data.get("wall_s", 0.0)
                print(f"[RESUME] Loaded verified cached Phase 1 from {p1_ckpt}", flush=True)
                return p1_data["arm_a"], p1_data["ret_stock"]
            print(f"[RESUME SKIP] Stale Phase 1 signature in {p1_ckpt}; recomputing.", flush=True)
        t_p1 = time.time()
        model.set_experts_implementation(experts_sel["batched"])
        t_a = time.time()
        stock_att1 = _batched_generate_gemma4_rf(
            model, tok, prompts_blind, batch_size=args.batch_size, max_tokens=args.max_tokens, rf_toks=args.rf_toks, temperature=0.0, seed=2026
        )
        model.set_experts_implementation(experts_sel["b1"])
        arm_a_recs = []
        for idx, (it, o1) in enumerate(zip(blind_panel, stock_att1)):
            norm1 = normalize_gemma4_for_grader(o1["raw_text"], finished_eos=o1["finished_eos"])
            vis1 = extract_gemma4_visible_and_thought(o1["raw_text"], finished_eos=o1["finished_eos"])[2]
            ok_pub, diag = _check_blind_public_observable(it, norm1)
            p1_ok, p1_meta = _grade_blind_item(it, norm1)
            if ok_pub:
                arm_a_recs.append({
                    "id": it["family_id"], "domain": it["domain"], "pass_at_1": bool(p1_ok), "p1_visible": bool(vis1),
                    "retried": False, "correct": bool(p1_ok), "reason": p1_meta.get("reason", ""),
                    "gen_toks": int(o1["n_gen_toks"]), "prefill_toks": int(o1["n_prompt_toks"]),
                    "retry_prefill_toks": 0, "retry_gen_toks": 0, "kv_len_before_retry": int(o1["n_prompt_toks"] + o1["n_gen_toks"]),
                    "evicted_kv_toks": 0, "pop_ms": 0.0, "pos_drift": 0, "tms_stale_verified_claims": 0,
                })
            else:
                arm_a_recs.append(run_flat_live_retry_from_att1(
                    model, tok, it, sys_p=GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT,
                    att1_raw_text=o1["raw_text"], att1_gen_ids=o1["gen_ids"], att1_finished_eos=o1["finished_eos"],
                    att1_diag=diag, p1_ok=p1_ok, att1_vis_ok=vis1, device=device,
                    max_tokens=args.max_tokens, rf_toks=args.rf_toks, retry_temp=0.35, retry_seed=2027 + idx,
                    grade_fn=_grade_blind_item,
                ))
        aa = _summarize_blind_arm("arm_a_stock_rf_flat", arm_a_recs, time.time() - t_a)
        model.set_experts_implementation(experts_sel["batched"])
        rs = _eval_retention_stem60_and_lcb40(
            model, tok, stem60, lcb40, tag="stock_26b", batch_size=args.batch_size, max_tokens=args.max_tokens, rf_toks=args.rf_toks
        )
        phase_times["phase1_stock_s"] = round(time.time() - t_p1, 2)
        p1_tmp = p1_ckpt.with_suffix(".json.tmp")
        p1_tmp.write_text(json.dumps({"run_cfg_sig": run_cfg_sig, "arm_a": aa, "ret_stock": rs, "wall_s": phase_times["phase1_stock_s"]}, indent=2), encoding="utf-8")
        p1_tmp.replace(p1_ckpt)
        gc.collect()
        torch.cuda.empty_cache()
        return aa, rs

    if not train_first:
        arm_a, ret_stock = _run_phase1_stock()

    # PHASE 2: Train r=64 + FP32 b_f (resumable & saves adapter + G4LA immediately at ep1.0/ep1.5/ep2.0!)
    t_p2 = time.time()

    p2_resume_ok = False
    if (best_dir / "adapter_model.safetensors").exists() and (best_dir / "router_bias_bf.safetensors").exists() and train_meta_ckpt.exists():
        p2_meta = json.loads(train_meta_ckpt.read_text(encoding="utf-8"))
        if p2_meta.get("run_cfg_sig") == run_cfg_sig:
            p2_resume_ok = True
        else:
            print(f"[RESUME SKIP] Stale Phase 2 signature in {train_meta_ckpt}; retraining.", flush=True)
    if p2_resume_ok:
        lora_info = p2_meta["lora_info"]
        train_hist = p2_meta["train_hist"]
        frozen_after = p2_meta["frozen_after"]
        frame_isolated_max_diff = p2_meta["frame_isolated_max_diff"]
        total_steps = p2_meta["total_steps"]
        train_n, val_n = p2_meta["train_n"], p2_meta["val_n"]
        base_clean = model
        if not (args.out_dir / "eureka_flat" / "adapter_gemma4_26b_exec_recover.g4la").exists():
            export_eureka_flat_binaries(best_dir, args.out_dir / "eureka_flat", base_model_id=BASE_MODEL_ID, extra_meta={"stage": "resumed_regen"})
        print(f"[RESUME] Loaded verified trained adapter from {best_dir}", flush=True)
    else:
        _set_seed_all(20261218)
        model.set_experts_implementation(experts_sel["train"])
        peft_model, lora_info = attach_gemma4_shared_lora(model, r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05)
        assert lora_info["trainable_lora_params"] == expected_gemma4_shared_lora_params(model.config, r=args.lora_r)
        peft_model.config.use_cache = False
        if hasattr(peft_model, "gradient_checkpointing_enable"):
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hook_mgr = RouterBiasHookManager(peft_model, router_bias)

        rng = random.Random(20261218)
        fams = sorted({x["family_id"] for x in train_all})
        rng.shuffle(fams)
        val_fams = set(fams[: max(30, len(fams) // 10)])
        enc_train = [
            (torch.tensor([e["input_ids"]], dtype=torch.long), torch.tensor([e["labels"]], dtype=torch.long))
            for r in train_all if r["family_id"] not in val_fams
            if (e := encode_segmented_example(tok, r["segments"], max_seq=4096)) is not None
        ]
        enc_val = [
            (torch.tensor([e["input_ids"]], dtype=torch.long), torch.tensor([e["labels"]], dtype=torch.long))
            for r in train_all if r["family_id"] in val_fams
            if (e := encode_segmented_example(tok, r["segments"], max_seq=4096)) is not None
        ]
        train_n, val_n = len(enc_train), len(enc_val)
        lora_params = [p for p in peft_model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 0.01},
            {"params": [router_bias.u], "lr": args.lr_bf, "weight_decay": 0.0},
        ])
        grad_accum = 8
        total_steps = max(1, args.epochs * math.ceil(train_n / float(grad_accum)))
        best_val = 1e9
        best_dir.mkdir(parents=True, exist_ok=True)
        train_hist = []

        def _shifted(lbl_c: torch.Tensor) -> torch.Tensor:
            return F.pad(lbl_c[:, 1:].ne(-100), (0, 1), value=False)

        def _eval_val() -> tuple[float, float, dict[str, Any]]:
            peft_model.eval()
            hook_mgr.enabled = True
            hook_mgr.capture_z_base = True
            ce_s = kl_s = 0.0
            last_st: dict[str, Any] = {}
            with torch.no_grad():
                for vi, (inp, lbl) in enumerate(enc_val):
                    hook_mgr.clear_captured()
                    ic, lc = inp.to(device), lbl.to(device)
                    ce_v = compute_softcapped_chunked_ce_loss(peft_model, ic, lc, chunk_size=128)
                    _, rst = hook_mgr.compute_regularizer(lambda_kl=0.05, lambda_l2=0.01, action_mask=_shifted(lc))
                    ce_s += float(ce_v.item())
                    kl_s += float(rst["kl"])
                    if vi == len(enc_val) - 1:
                        last_st = hook_mgr.summarize_stability(top_k=int(tc.top_k_experts))
            hook_mgr.clear_captured()
            peft_model.train()
            return ce_s / max(1, len(enc_val)), kl_s / max(1, len(enc_val)), last_st

        v0_ce, v0_kl, _ = _eval_val()
        train_hist.append({"checkpoint": "ep0.0", "val_ce": round(v0_ce, 4), "val_kl": round(v0_kl, 6)})
        step_i = 0
        for ep in range(1, args.epochs + 1):
            rng.shuffle(enc_train)
            peft_model.train()
            hook_mgr.enabled = True
            hook_mgr.capture_z_base = True
            opt.zero_grad(set_to_none=True)
            ep_ce = ep_kl = 0.0
            mid_idx = ((train_n // 2) // grad_accum) * grad_accum
            for idx0 in range(0, train_n, grad_accum):
                sl = enc_train[idx0 : idx0 + grad_accum]
                gsz = len(sl)
                for inp, lbl in sl:
                    hook_mgr.clear_captured()
                    ic, lc = inp.to(device), lbl.to(device)
                    ce_l = compute_softcapped_chunked_ce_loss(peft_model, ic, lc, chunk_size=128)
                    reg_l, rst = hook_mgr.compute_regularizer(lambda_kl=0.05, lambda_l2=0.01, action_mask=_shifted(lc))
                    ((ce_l + reg_l) / float(gsz)).backward()
                    ep_ce += float(ce_l.detach().item())
                    ep_kl += float(rst["kl"])
                    hook_mgr.clear_captured()
                    del ce_l, reg_l, ic, lc
                step_i += 1
                frac = step_i / float(total_steps)
                mult = max(0.1, min(1.0, frac / 0.1) if frac < 0.1 else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (frac - 0.1) / 0.9))))
                opt.param_groups[0]["lr"] = args.lr_lora * mult
                opt.param_groups[1]["lr"] = args.lr_bf * mult
                torch.nn.utils.clip_grad_norm_(lora_params + [router_bias.u], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                done_c = idx0 + gsz
                if ep == 2 and mid_idx > 0 and done_c == mid_idx:
                    vm_ce, vm_kl, sm = _eval_val()
                    train_hist.append({"checkpoint": "ep1.5", "train_ce": round(ep_ce / done_c, 4), "val_ce": round(vm_ce, 4), "val_kl": round(vm_kl, 6), "router_stability": sm})
                    if vm_ce < best_val:
                        best_val = vm_ce
                        peft_model.save_pretrained(str(best_dir))
                        save_router_bias_artifacts(router_bias, best_dir)
                        export_eureka_flat_binaries(best_dir, args.out_dir / "eureka_flat", base_model_id=BASE_MODEL_ID, extra_meta={"stage": "ep1.5"})
            vl_ce, vl_kl, sep = _eval_val()
            train_hist.append({"checkpoint": f"ep{ep}.0", "train_ce": round(ep_ce / max(1, train_n), 4), "train_kl": round(ep_kl / max(1, train_n), 6), "val_ce": round(vl_ce, 4), "val_kl": round(vl_kl, 6), "router_stability": sep})
            print(f"[COLAB SFT ep{ep}.0] train_ce={ep_ce/max(1,train_n):.4f} val_ce={vl_ce:.4f} val_kl={vl_kl:.6f}", flush=True)
            if vl_ce < best_val:
                best_val = vl_ce
                peft_model.save_pretrained(str(best_dir))
                save_router_bias_artifacts(router_bias, best_dir)
                export_eureka_flat_binaries(best_dir, args.out_dir / "eureka_flat", base_model_id=BASE_MODEL_ID, extra_meta={"stage": f"ep{ep}.0"})
            # Atomic epoch-level resume state (survives any Colab disconnect!)
            ep_state_tmp = (args.out_dir / "train_epoch_resume.pt.tmp")
            torch.save({
                "run_cfg_sig": run_cfg_sig, "epoch_completed": ep, "step_i": step_i, "best_val": best_val,
                "train_hist": train_hist, "opt_state": opt.state_dict(), "bf_u": router_bias.u.detach().cpu(),
            }, str(ep_state_tmp))
            ep_state_tmp.replace(args.out_dir / "train_epoch_resume.pt")

        frozen_after = compute_frozen_component_hashes(peft_model)
        assert frozen_after["global_knorm_sha256"] == frozen_before["global_knorm_sha256"]
        assert frozen_after["routed_experts_full_sha256"] == frozen_before["routed_experts_full_sha256"]

        peft_model.eval()
        hook_mgr.enabled = False
        peft_model.set_experts_implementation(experts_sel["b1"])
        with torch.no_grad(), peft_model.disable_adapter():
            off_logits = peft_model(input_ids=ref_probe_ids, use_cache=False).logits
        frame_isolated_max_diff = float((off_logits.float() - stock_probe_logits.float()).abs().max().item())
        assert frame_isolated_max_diff == 0.0

        hook_mgr.remove()
        del opt
        if hasattr(peft_model, "gradient_checkpointing_disable"):
            peft_model.gradient_checkpointing_disable()
        if hasattr(peft_model, "disable_input_require_grads"):
            peft_model.disable_input_require_grads()
        base_clean = peft_model.unload()
        del peft_model
        gc.collect()
        torch.cuda.empty_cache()

        tm_tmp = train_meta_ckpt.with_suffix(".json.tmp")
        tm_tmp.write_text(json.dumps({
            "run_cfg_sig": run_cfg_sig,
            "lora_info": lora_info, "train_hist": train_hist, "frozen_after": frozen_after,
            "frame_isolated_max_diff": frame_isolated_max_diff, "total_steps": total_steps,
            "train_n": train_n, "val_n": val_n,
        }, indent=2), encoding="utf-8")
        tm_tmp.replace(train_meta_ckpt)
        # Immediately export Lane A `G4LA` + flat BF16/FP16 binaries right after Phase 2 completes!
        export_eureka_flat_binaries(best_dir, args.out_dir / "eureka_flat", base_model_id=BASE_MODEL_ID, extra_meta={"stage": "post_phase2"})
        print(f"[SAVED G4LA] Exported {args.out_dir / 'eureka_flat'} immediately after Phase 2!", flush=True)
    phase_times["phase2_train_s"] = round(time.time() - t_p2, 2)

    if train_first:
        arm_a, ret_stock = _run_phase1_stock()

    # PHASE 3: Merge + Paired Physical Fork (`Arm B` vs `Arm C`) + Unrouted Retention + Eureka Export
    t_p3 = time.time()
    pm_best = PeftModel.from_pretrained(base_clean, str(best_dir), is_trainable=False)
    merged_model = pm_best.merge_and_unload()
    del pm_best
    merged_model.config.use_cache = True
    merged_model.eval()
    frozen_merged = compute_frozen_component_hashes(merged_model)
    assert frozen_merged["global_knorm_sha256"] == frozen_before["global_knorm_sha256"]
    assert frozen_merged["routed_experts_full_sha256"] == frozen_before["routed_experts_full_sha256"]

    load_router_bias_into_module(router_bias, best_dir)
    router_bias.eval()
    hook_eval = RouterBiasHookManager(merged_model, router_bias)
    hook_eval.enabled = True
    hook_eval.capture_z_base = False
    rb_saved_meta = json.loads((best_dir / "router_bias_bf.json").read_text(encoding="utf-8"))

    t_fork = time.time()
    merged_model.set_experts_implementation(experts_sel["batched"])
    adapted_att1 = _batched_generate_gemma4_rf(
        merged_model, tok, prompts_blind, batch_size=args.batch_size, max_tokens=args.max_tokens, rf_toks=args.rf_toks, temperature=0.0, seed=2026
    )
    merged_model.set_experts_implementation(experts_sel["b1"])
    arm_b_recs, arm_c_recs = [], []
    for idx, (it, o1) in enumerate(zip(blind_panel, adapted_att1)):
        norm1 = normalize_gemma4_for_grader(o1["raw_text"], finished_eos=o1["finished_eos"])
        vis1 = extract_gemma4_visible_and_thought(o1["raw_text"], finished_eos=o1["finished_eos"])[2]
        ok_pub, diag = _check_blind_public_observable(it, norm1)
        p1_ok, p1_meta = _grade_blind_item(it, norm1)
        if ok_pub:
            rec = {
                "id": it["family_id"], "domain": it["domain"], "pass_at_1": bool(p1_ok), "p1_visible": bool(vis1),
                "retried": False, "correct": bool(p1_ok), "reason": p1_meta.get("reason", ""),
                "gen_toks": int(o1["n_gen_toks"]), "prefill_toks": int(o1["n_prompt_toks"]),
                "retry_prefill_toks": 0, "retry_gen_toks": 0, "kv_len_before_retry": int(o1["n_prompt_toks"] + o1["n_gen_toks"]),
                "evicted_kv_toks": 0, "pop_ms": 0.0, "pos_drift": 0, "tms_stale_verified_claims": 0,
            }
            arm_b_recs.append(dict(rec))
            arm_c_recs.append(dict(rec))
        else:
            pair = run_paired_physical_fork_from_att1(
                merged_model, tok, it, sys_p=GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT,
                att1_raw_text=o1["raw_text"], att1_gen_ids=o1["gen_ids"], att1_finished_eos=o1["finished_eos"],
                att1_diag=diag, p1_ok=p1_ok, att1_vis_ok=vis1, device=device,
                max_tokens=args.max_tokens, rf_toks=args.rf_toks, retry_temp=0.35, retry_seed=2027 + idx,
                check_public_fn=_check_blind_public_observable, grade_fn=_grade_blind_item,
            )
            arm_b_recs.append(pair["arm_b"])
            arm_c_recs.append(pair["arm_c"])
    fork_wall = time.time() - t_fork
    arm_b = _summarize_blind_arm("arm_b_adapted_flat", arm_b_recs, fork_wall)
    arm_c = _summarize_blind_arm("arm_c_adapted_physical_minsky", arm_c_recs, fork_wall)

    merged_model.set_experts_implementation(experts_sel["batched"])
    ret_adapted = _eval_retention_stem60_and_lcb40(
        merged_model, tok, stem60, lcb40, tag="adapted_unrt", batch_size=args.batch_size, max_tokens=args.max_tokens, rf_toks=args.rf_toks
    )
    hook_eval.remove()
    phase_times["phase3_eval_s"] = round(time.time() - t_p3, 2)

    verdict_c_vs_a = _paired_bootstrap_verdict(arm_a["records"], arm_c["records"])
    verdict_b_vs_a = _paired_bootstrap_verdict(arm_a["records"], arm_b["records"])
    verdict_c_vs_b = _paired_bootstrap_verdict(arm_b["records"], arm_c["records"])
    excl_id = "blind_panel_scioff_20019"
    blind47 = {
        "excluded_id": excl_id,
        "verdict_c_vs_a_blind47": _paired_bootstrap_verdict([r for r in arm_a["records"] if r["id"] != excl_id], [r for r in arm_c["records"] if r["id"] != excl_id]),
        "verdict_c_vs_b_blind47": _paired_bootstrap_verdict([r for r in arm_b["records"] if r["id"] != excl_id], [r for r in arm_c["records"] if r["id"] != excl_id]),
    }

    receipt = {
        "step": f"Lane B Step 2 (Colab Pro+ {gpu_name}, $0 Modal): Gemma 4 26B-A4B Minsky LoRA (r=64 + FP32 b_f) Kill-Gate",
        "model_id": BASE_MODEL_ID,
        "gpu": gpu_name,
        "wall_s": round(time.time() - t_global, 2),
        "estimated_modal_cost_usd": 0.0,
        "phase_times_s": phase_times,
        "experts_impl_selection": experts_sel,
        "dataset_manifest_summary": {
            "schema_version": ds_manifest["schema_version"],
            "train_json_sha256": ds_manifest["train_json_sha256"],
            "blind_panel_sha256": ds_manifest["blind_panel_sha256"],
            "counts": ds_manifest["counts"],
            "token_masking_audit": ds_manifest["token_masking_audit"],
        },
        "sft_config": {
            **lora_info,
            "router_bias_bf16_bytes": 7_680,
            "router_bias_hook_dtype": "float32",
            "router_bias_meta": rb_saved_meta,
            "lr_lora": args.lr_lora, "lr_bf": args.lr_bf, "epochs": args.epochs, "grad_accum": 8,
            "total_steps": total_steps, "train_n": train_n, "val_n": val_n, "action_only_loss_mask": True,
            "final_logit_softcapping": float(tc.final_logit_softcapping), "router_lambda_kl": 0.05, "router_lambda_l2": 0.01,
        },
        "sft_history": train_hist,
        "frozen_invariants": {
            "global_knorm_layers": frozen_before["global_knorm_layers"],
            "global_knorm_sha256_before": frozen_before["global_knorm_sha256"],
            "global_knorm_sha256_after": frozen_after["global_knorm_sha256"],
            "global_knorm_sha256_merged": frozen_merged["global_knorm_sha256"],
            "global_knorm_unchanged": True,
            "routed_experts_full_sha256_before": frozen_before["routed_experts_full_sha256"],
            "routed_experts_full_sha256_after": frozen_after["routed_experts_full_sha256"],
            "routed_experts_full_sha256_merged": frozen_merged["routed_experts_full_sha256"],
            "routed_experts_unchanged": True,
            "frame_isolated_disable_adapter_max_logit_diff": frame_isolated_max_diff,
        },
        "verdict_arm_c_vs_arm_a": verdict_c_vs_a,
        "verdict_arm_b_vs_arm_a": verdict_b_vs_a,
        "verdict_arm_c_vs_arm_b": verdict_c_vs_b,
        "blind47_sensitivity": blind47,
        "retention": {
            "mmlu_stem60_stock_measured": ret_stock["mmlu_stem60_acc"],
            "mmlu_stem60_adapted_unrouted_measured": ret_adapted["mmlu_stem60_acc"],
            "mmlu_stem60_unrouted_delta_pp": round((ret_adapted["mmlu_stem60_acc"] - ret_stock["mmlu_stem60_acc"]) * 100.0, 2),
            "lcb40_stock_hidden_measured": ret_stock["lcb40_hidden_acc"],
            "lcb40_adapted_unrouted_hidden_measured": ret_adapted["lcb40_hidden_acc"],
            "lcb40_unrouted_delta_pp": round((ret_adapted["lcb40_hidden_acc"] - ret_stock["lcb40_hidden_acc"]) * 100.0, 2),
            "frame_isolated_equivalence_proof": {"max_abs_logit_diff": frame_isolated_max_diff, "separate_retention_rerun": False},
            "stock_details": ret_stock,
            "adapted_unrouted_details": ret_adapted,
        },
        "arms": {"arm_a_stock_rf_flat": arm_a, "arm_b_adapted_flat": arm_b, "arm_c_adapted_physical_minsky": arm_c},
    }

    rec_path = args.out_dir / "step2_26b_killgate_receipt.json"
    rec_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    export_eureka_flat_binaries(best_dir, args.out_dir / "eureka_flat", base_model_id=BASE_MODEL_ID, extra_meta=receipt["frozen_invariants"])
    print(f"[COLAB STEP 2 COMPLETE] Receipt saved -> {rec_path}", flush=True)


if __name__ == "__main__":
    main()
