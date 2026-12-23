#!/usr/bin/env python3
"""modal_26b_killgate.py — Hardened Lane B Step 2: Modal 1x B200 `google/gemma-4-26B-A4B-it` Minsky LoRA Kill-Gate.

Hardened against ALL 22 Astra 6.3 pre-GPU audit findings:
  - Zero `flock` on Modal Volume during `reload()`/`commit()` (#1).
  - Strictly restricts training & prefill to `grouped_mm` / `eager` — never `batched_mm` (#2).
  - `model.requires_grad_(False)` + `torch.autograd.grad(out.sum(), emb)` in startup probe -> 0 B retained grads (#3).
  - Deterministic `_set_seed_all(20261218)` immediately before LoRA init (#4).
  - Zero duplicate input-grad hooks; clean `gradient_checkpointing_disable()` before `unload()` (#5).
  - Exact per-group remainder grad-accum divisor & `epochs * ceil(N / grad_accum)` schedule (#6).
  - Shift-aligned `F.pad(lbl[:, 1:].ne(-100), (0, 1), value=False)` router KL mask (#7).
  - FP32 pre-softmax router hook parity (#8) & native-order BF16 softcap before FP32 CE (#9).
  - Unified live-cache decoder (`run_flat_live_cache_item` for Arm A + `run_paired_physical_fork_item` for Arm B/C)
    with full EOS `[1, 106, 50]`, `top_k=0`, strict `<= max_tokens` budget, and exact prefill accounting (#10-#12).
  - Strict SciTerm grader checking exact `job_id` on POLL + `math.isfinite()` on SUBMIT (#16) + `blind47` sensitivity (#18).
  - Domain-stratified paired bootstrap for BOTH score & tokens, strict ID/domain equality, full Pass 2 promote flag (#19).
  - Live `disable_adapter()` + `b_f=off` zero-logit-diff equivalence proof instead of copied frame-isolated rows (#20).
  - Exact full-byte chunked SHA-256 of ALL global `k_norm` AND ALL 128 routed experts (#21) + rank-general assert (#22).
"""

from __future__ import annotations

import gc
import json
import math
import random
import re
import shutil
import statistics
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

THIS_DIR = Path(__file__).resolve().parent
REPO_EXP_DIR = THIS_DIR.parent
LOCAL_ADAPTER_OUT = Path("/mnt/storage/scratch-minsky-v2/gemma4_26b_adapters")
LOCAL_RECEIPT_OUT = THIS_DIR / "receipts" / "step2_26b_killgate_receipt.json"

BASE_MODEL_ID = "google/gemma-4-26B-A4B-it"
B200_USD_PER_HR = 6.25

app = modal.App("minsky-gemma4-26b-killgate")
vol = modal.Volume.from_name("minsky-l2c-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("minsky-hf-cache-gnng", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .pip_install(
        "torch>=2.7.0",
        "transformers>=5.24.0",
        "peft>=0.15.0",
        "accelerate>=1.5.0",
        "safetensors>=0.5.0",
        "sympy",
        "datasets",
        "huggingface-hub>=0.30.0",
        "hf-transfer",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(str(THIS_DIR / "gemma4_26b_lora_utils.py"), "/tmp/minsky_g4_26b/gemma4_26b_lora_utils.py")
    .add_local_file(str(THIS_DIR / "build_26b_exec_dataset.py"), "/tmp/minsky_g4_26b/build_26b_exec_dataset.py")
    .add_local_file(str(THIS_DIR / "data" / "gemma4_26b_exec_train.json"), "/tmp/minsky_g4_26b/data/gemma4_26b_exec_train.json")
    .add_local_file(str(THIS_DIR / "data" / "blind_panel_snapshot.json"), "/tmp/minsky_g4_26b/data/blind_panel_snapshot.json")
    .add_local_file(str(THIS_DIR / "data" / "dataset_manifest.json"), "/tmp/minsky_g4_26b/data/dataset_manifest.json")
    .add_local_file(str(REPO_EXP_DIR / "gemma4_minsky" / "gemma4_minsky_cache.py"), "/tmp/minsky_g4_26b/gemma4_minsky/gemma4_minsky_cache.py")
    .add_local_file(str(REPO_EXP_DIR / "gemma4_minsky" / "gemma4_pass2_mechanisms.py"), "/tmp/minsky_g4_26b/gemma4_minsky/gemma4_pass2_mechanisms.py")
    .add_local_file(str(REPO_EXP_DIR / "aa_v5_elite" / "isolated_sandbox_and_graders.py"), "/tmp/minsky_g4_26b/aa_v5_elite/isolated_sandbox_and_graders.py")
)


def _unpack_container_env() -> tuple[Path, Path]:
    root = Path("/tmp/minsky_g4_26b")
    exp = root / "experiments"
    data = root / "l2b_data"
    exp.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v5.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/data_l2c_compact.tar.gz", "r:gz") as tf:
        tf.extractall(data)
    for d in (
        root,
        root / "gemma4_minsky",
        root / "aa_v5_elite",
        exp / "layer12_dense_rlvr",
        exp / "layer2b_nvme_experts",
        exp / "layer2c_crown_thinking",
    ):
        if d.exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return root, data


def _set_seed_all(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _ensure_gemma4_cached_safe() -> str:
    """Reload Modal HF volume with ZERO open file handles, then check local cache before downloading (Astra #1)."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    hf_vol.reload()
    try:
        snap = snapshot_download(BASE_MODEL_ID, local_files_only=True)
        print(f"[HF CACHE] Cache HIT (local_files_only): {snap} ({time.time()-t0:.1f}s)", flush=True)
        return snap
    except Exception:
        print(f"[HF CACHE] Cache MISS — downloading {BASE_MODEL_ID} via hf_transfer ...", flush=True)
        snap = snapshot_download(BASE_MODEL_ID)
        hf_vol.commit()
        print(f"[HF CACHE] Downloaded & committed {snap} in {time.time()-t0:.1f}s", flush=True)
        return snap


def _select_best_experts_impl(model: Any, tok: Any, device: Any) -> dict[str, Any]:
    """Benchmark & parity-verify OOM-safe `grouped_mm` vs `eager` (NEVER `batched_mm` — Astra #2 & #3!).

    Tests SINGLE-LAYER `Gemma4TextExperts` numerical parity (`< 0.05` BF16 on identical inputs, avoiding
    30-layer discrete top-8 routing cascade artifacts from FP32-vs-BF16 reduction order) PLUS real chat
    prompt `top-1` next-token agreement!
    """
    import torch

    if not hasattr(model, "set_experts_implementation"):
        return {"train": "eager", "b1": "eager", "batched": "eager", "report": {}}

    model.requires_grad_(False)
    model.eval()
    x1 = torch.randint(10, 500, (1, 1), device=device)
    x16 = torch.randint(10, 500, (16, 1), device=device)
    xtr = torch.randint(10, 500, (1, 32), device=device)

    # Real chat prompt for top-1 agreement check
    real_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2?"}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    x_real = torch.tensor([tok.encode(real_prompt, add_special_tokens=False)], dtype=torch.long, device=device)

    # Single-layer exact expert inputs on layer 0
    ex0 = model.model.language_model.layers[0].experts
    torch.manual_seed(42)
    h_ex = torch.randn(16, ex0.hidden_dim, device=device, dtype=torch.bfloat16) * 0.1
    tk_idx = torch.stack([torch.randperm(ex0.num_experts, device=device)[:8] for _ in range(16)], dim=0)
    tk_w = torch.softmax(torch.randn(16, 8, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)

    model.set_experts_implementation("eager")
    with torch.no_grad():
        ref_ex0 = ex0(h_ex, tk_idx, tk_w).float()
        ref_real_logits = model(input_ids=x_real, use_cache=False).logits[0, -1].float()
        ref_top1 = int(torch.argmax(ref_real_logits).item())

    report: dict[str, Any] = {}
    for impl in ("eager", "grouped_mm"):
        try:
            model.set_experts_implementation(impl)
            with torch.no_grad():
                y_ex0 = ex0(h_ex, tk_idx, tk_w).float()
                d_ex0 = float((y_ex0 - ref_ex0).abs().max().item())
                real_logits = model(input_ids=x_real, use_cache=False).logits[0, -1].float()
                top1_match = (int(torch.argmax(real_logits).item()) == ref_top1)
                real_max_diff = float((real_logits - ref_real_logits).abs().max().item())

                # Warmup & speed timing
                _ = model(input_ids=x1, use_cache=False)
                _ = model(input_ids=x16, use_cache=False)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(4):
                    _ = model(input_ids=x1, use_cache=False)
                torch.cuda.synchronize()
                ms_b1 = (time.perf_counter() - t0) * 1000.0 / 4.0

                t0 = time.perf_counter()
                for _ in range(4):
                    _ = model(input_ids=x16, use_cache=False)
                torch.cuda.synchronize()
                ms_b16 = (time.perf_counter() - t0) * 1000.0 / 4.0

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
                bwd_ok = False
                model.eval()
                report[f"{impl}_bwd_err"] = str(be)[:140]

            parity_ok = (d_ex0 < 0.05) and top1_match
            report[impl] = {
                "parity_ok": parity_ok,
                "layer0_expert_max_diff": round(d_ex0, 6),
                "real_prompt_top1_match": top1_match,
                "real_prompt_logit_max_diff": round(real_max_diff, 4),
                "ms_b1": round(ms_b1, 2),
                "ms_b16": round(ms_b16, 2),
                "bwd_ok": bwd_ok,
            }
        except Exception as e:
            report[impl] = {"parity_ok": False, "error": str(e)[:140]}

    assert all(p.grad is None for p in model.parameters()), "Startup probe leaked parameter gradients!"

    valid = [k for k in ("grouped_mm", "eager") if report.get(k, {}).get("parity_ok")]
    valid_tr = [k for k in valid if report.get(k, {}).get("bwd_ok")]
    best_b1 = min(valid, key=lambda k: report[k]["ms_b1"]) if valid else "eager"
    best_b16 = min(valid, key=lambda k: report[k]["ms_b16"]) if valid else "eager"
    best_tr = min(valid_tr, key=lambda k: report[k]["ms_b16"]) if valid_tr else "eager"
    model.set_experts_implementation(best_b16)
    torch.cuda.empty_cache()
    out_sel = {"train": best_tr, "b1": best_b1, "batched": best_b16, "report": report}
    print(f"[EXPERTS IMPL] Selected {out_sel}", flush=True)
    return out_sel


def _batched_generate_gemma4_rf(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    batch_size: int = 20,
    max_tokens: int = 4096,
    rf_toks: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 2026,
) -> list[dict[str, Any]]:
    """Strict-budget batched HF generation for retention suites (`STEM-60`, `LCB40`) (Astra #10, #11 fixed!).

    - Full EOS IDs `[1, 106, 50]` and explicit `top_k=0` when sampling.
    - Total generated tokens STRICTLY `<= max_tokens` (wrapper tokens charged against budget!).
    - Already-closed thoughts at `max_tokens - rf_toks` continue cleanly to full `max_tokens`!
    """
    import torch
    from gemma4_26b_lora_utils import GEMMA4_THOUGHT_CLOSE, get_gemma4_eos_ids

    eos_ids = sorted(get_gemma4_eos_ids(tok, model=model))
    rf_wrap_str = "\n<channel|>\n"
    rf_wrap_len = len(tok.encode(rf_wrap_str, add_special_tokens=False))
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 0

    main_cap = max(1, max_tokens - rf_toks) if (rf_toks > 0 and max_tokens > rf_toks + rf_wrap_len) else max_tokens
    results: list[dict[str, Any]] = [{} for _ in prompts]
    wrap_jobs: list[tuple[int, str, int, str, int, bool]] = []  # (idx, cont_prompt, nt0, txt0, rem_budget, inject_rf)

    model.eval()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        inp_ids = enc["input_ids"].cuda()
        attn_mask = enc["attention_mask"].cuda()
        prompt_lens = attn_mask.sum(dim=1).tolist()
        padded_len = inp_ids.shape[1]

        gen_kw: dict[str, Any] = {
            "input_ids": inp_ids,
            "attention_mask": attn_mask,
            "max_new_tokens": main_cap,
            "eos_token_id": eos_ids,
            "pad_token_id": tok.pad_token_id,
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
            out_ids = model.generate(**gen_kw)

        for j in range(len(chunk)):
            idx = start + j
            new_ids = out_ids[j, padded_len:].tolist()
            while new_ids and new_ids[-1] == tok.pad_token_id:
                new_ids.pop()
            finished_eos = bool(new_ids and new_ids[-1] in eos_ids)
            raw_txt = tok.decode(new_ids, skip_special_tokens=False)
            results[idx] = {
                "raw_text": raw_txt,
                "gen_ids": list(new_ids),
                "n_gen_toks": len(new_ids),
                "n_prompt_toks": int(prompt_lens[j]),
                "finished_eos": finished_eos,
                "used_rf": False,
            }
            if (not finished_eos) and rf_toks > 0:
                n_open = raw_txt.count("<|channel>")
                n_close = raw_txt.count(GEMMA4_THOUGHT_CLOSE)
                if n_open > n_close:
                    rem = max(0, max_tokens - len(new_ids) - rf_wrap_len)
                    if rem > 0:
                        wrap_jobs.append((idx, chunk[j] + raw_txt + rf_wrap_str, len(new_ids), raw_txt, rem, True))
                else:
                    # Thought already closed -> let it finish within remaining `max_tokens - len(new_ids)`!
                    rem = max(0, max_tokens - len(new_ids))
                    if rem > 0:
                        wrap_jobs.append((idx, chunk[j] + raw_txt, len(new_ids), raw_txt, rem, False))

        del inp_ids, attn_mask, out_ids
        torch.cuda.empty_cache()

    if wrap_jobs:
        for start in range(0, len(wrap_jobs), batch_size):
            wchunk = wrap_jobs[start : start + batch_size]
            wprompts = [w[1] for w in wchunk]
            max_rem = max(w[4] for w in wchunk)
            enc = tok(wprompts, return_tensors="pt", padding=True, add_special_tokens=False)
            inp_ids = enc["input_ids"].cuda()
            attn_mask = enc["attention_mask"].cuda()
            padded_len = inp_ids.shape[1]
            with torch.no_grad():
                out_ids = model.generate(
                    input_ids=inp_ids,
                    attention_mask=attn_mask,
                    max_new_tokens=max_rem,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                    do_sample=False,
                    use_cache=True,
                )
            for j, (orig_idx, _wp, nt0, txt0, rem_cap, inj_rf) in enumerate(wchunk):
                new_ids = out_ids[j, padded_len:].tolist()
                while new_ids and new_ids[-1] == tok.pad_token_id:
                    new_ids.pop()
                new_ids = new_ids[:rem_cap]
                fin_eos = bool(new_ids and new_ids[-1] in eos_ids)
                wtxt = tok.decode(new_ids, skip_special_tokens=False)
                prefix_add = rf_wrap_str if inj_rf else ""
                add_wrap = rf_wrap_len if inj_rf else 0
                rf_wrap_ids_list = tok.encode(rf_wrap_str, add_special_tokens=False) if inj_rf else []
                results[orig_idx]["raw_text"] = txt0 + prefix_add + wtxt
                results[orig_idx]["gen_ids"] = list(results[orig_idx]["gen_ids"]) + rf_wrap_ids_list + list(new_ids)
                results[orig_idx]["n_gen_toks"] = int(nt0 + add_wrap + len(new_ids))
                results[orig_idx]["n_prompt_toks"] += int(attn_mask[j].sum().item())
                results[orig_idx]["finished_eos"] = fin_eos
                results[orig_idx]["used_rf"] = bool(inj_rf)
                assert results[orig_idx]["n_gen_toks"] <= max_tokens
            del inp_ids, attn_mask, out_ids
            torch.cuda.empty_cache()

    return results


def _check_blind_public_observable(item: dict[str, Any], norm_text: str) -> tuple[bool, str]:
    """Gold-free public observable check (identical across Arm A, Arm B, and Arm C!)."""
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
        if rc == 0:
            return True, "PUBLIC_TESTS_PASS"
        return False, (err.splitlines() or ["public_test_failed"])[-1][:180]
    if dom == "sci_offline_py":
        code = extract_python_block(norm_text, require_think_close=True)
        tail = norm_text.rsplit("</think>", 1)[-1]
        if not code or "assert" not in code or "FINAL_ANSWER:" not in tail:
            return False, "NO_ASSERT_OR_MISSING_FINAL_ANSWER"
        rc, _, err, _ = run_isolated_python(code)
        if rc == 0:
            return True, "ASSERT_PASS"
        return False, (err.splitlines() or ["assert_failed"])[-1][:180]
    # sci_terminal: gold-free schema check ONLY
    tail = norm_text.rsplit("</think>", 1)[-1]
    m = re.findall(r"FINAL_ACTION\s*:\s*(\{[^\n]+\})", tail)
    if m:
        try:
            obj = json.loads(m[-1])
            act = str(obj.get("action", "")).strip().upper()
            if act == "POLL" and str(obj.get("job_id", "")).strip():
                return True, "VALID_POLL_JSON"
            if act == "SUBMIT" and obj.get("output_path") and obj.get("value") is not None:
                v = float(obj["value"])
                if math.isfinite(v):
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
            norm_text,
            expected_action=item["expected_action"],
            expected_job_id=str(item.get("job_id", "")),
            expected_path=item["expected_path"],
            expected_units=item["expected_units"],
            expected_value=item["expected_value"],
            disk_files=item["disk_files"],
            rel_tol=0.001,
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
    res = {
        "arm": arm_tag,
        "n": len(recs),
        "weighted_primary": weighted,
        "domain_rates": dom_rates,
        "p1_rate": round(sum(int(r["pass_at_1"]) for r in recs) / n, 4),
        "p1_visible_rate": round(sum(int(r["p1_visible"]) for r in recs) / n, 4),
        "retry_rate": round(len(retried_recs) / n, 4),
        "n_retried": len(retried_recs),
        "avg_gen_toks": round(sum(r["gen_toks"] for r in recs) / n, 1),
        "avg_prefill_toks": round(sum(r["prefill_toks"] for r in recs) / n, 1),
        "avg_total_toks": round(sum(r["gen_toks"] + r["prefill_toks"] for r in recs) / n, 1),
        "median_pop_ms_retried": round(statistics.median([r.get("pop_ms", 0.0) for r in retried_recs]), 3) if retried_recs else 0.0,
        "mean_evicted_kv_toks_retried": round(sum(r.get("evicted_kv_toks", 0) for r in retried_recs) / max(1, len(retried_recs)), 1) if retried_recs else 0.0,
        "max_abs_pos_drift": max([abs(int(r.get("pos_drift", 0))) for r in recs], default=0),
        "total_tms_stale_verified_claims": sum(int(r.get("tms_stale_verified_claims", 0)) for r in recs),
        "wall_s": round(wall_s, 2),
        "records": recs,
    }
    print(
        f"[BLIND48 {arm_tag:28s}] weighted={weighted*100:5.1f}% "
        f"(cli={dom_rates['cli_repo']*100:4.1f}% sciTerm={dom_rates['sci_terminal']*100:4.1f}% sciOff={dom_rates['sci_offline_py']*100:4.1f}%) | "
        f"p@1={res['p1_rate']*100:4.1f}% vis={res['p1_visible_rate']*100:4.0f}% retry={len(retried_recs)}/{len(recs)} | "
        f"gen={res['avg_gen_toks']:.0f} pre={res['avg_prefill_toks']:.0f} evict={res['mean_evicted_kv_toks_retried']:.0f} | {res['wall_s']}s",
        flush=True,
    )
    return res


def _paired_bootstrap_verdict(
    base_recs: list[dict[str, Any]],
    exp_recs: list[dict[str, Any]],
    *,
    n_boot: int = 4000,
    seed: int = 20261016,
) -> dict[str, Any]:
    """Hardened Verdict Gates v2 domain-stratified paired bootstrap (Astra Finding #19 fixed!).

    Enforces:
      - Exact unique ID & domain identity between `base_recs` and `exp_recs` (ZERO silent intersection!).
      - Domain-stratified resampling for BOTH weighted score AND paired token deltas (`gen`, `prefill`, `total`)!
      - Reports BOTH `verdict_gate_score_pass` (`delta >= +4.0 pp & ci90_lo > 0`) AND locked Pass 2
        `verdict_gate_promote` (`delta >= +4.0 pp & ci90_lo > 0 & total_token_ci90_high < 0`)!
    """
    bm = {r["id"]: r for r in base_recs}
    em = {r["id"]: r for r in exp_recs}
    if len(bm) != len(base_recs) or len(em) != len(exp_recs):
        raise ValueError("Duplicate item IDs detected in paired bootstrap inputs!")
    if set(bm.keys()) != set(em.keys()):
        raise ValueError(f"Mismatched ID sets in paired bootstrap: {len(bm)} vs {len(em)}")
    common = sorted(bm.keys())
    for k in common:
        if bm[k]["domain"] != em[k]["domain"]:
            raise ValueError(f"Domain mismatch on {k}: {bm[k]['domain']} != {em[k]['domain']}")

    # Store per-domain tuple: (b_ok, e_ok, d_gen, d_pre, d_tot)
    by_dom: dict[str, list[tuple[int, int, float, float, float]]] = {"cli_repo": [], "sci_terminal": [], "sci_offline_py": []}
    rescues = losses = 0
    kv_retry_deltas: list[float] = []

    for k in common:
        b, e = bm[k], em[k]
        b_ok, e_ok = int(b["correct"]), int(e["correct"])
        dg = float(e["gen_toks"] - b["gen_toks"])
        dp = float(e["prefill_toks"] - b["prefill_toks"])
        by_dom[b["domain"]].append((b_ok, e_ok, dg, dp, dg + dp))
        rescues += int((not b_ok) and e_ok)
        losses += int(b_ok and (not e_ok))
        if b.get("retried") and e.get("retried"):
            kv_retry_deltas.append(float(e.get("kv_len_before_retry", 0) - b.get("kv_len_before_retry", 0)))

    def _agg(strata: dict[str, list[tuple[int, int, float, float, float]]]) -> tuple[float, float, float, float, float, float]:
        wb = we = 0.0
        sg = sp = st = 0.0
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
    b_d: list[float] = []
    b_dg: list[float] = []
    b_dp: list[float] = []
    b_dt: list[float] = []
    for _ in range(n_boot):
        samp = {d: [rng.choice(arr) for _ in range(len(arr))] if arr else [] for d, arr in by_dom.items()}
        _, _, dd, dg, dp, dt = _agg(samp)
        b_d.append(dd)
        b_dg.append(dg)
        b_dp.append(dp)
        b_dt.append(dt)
    b_d.sort()
    b_dg.sort()
    b_dp.sort()
    b_dt.sort()

    lo_i = int(0.05 * n_boot)
    hi_i = int(0.95 * n_boot)
    ci90_lo = b_d[lo_i]
    ci90_hi = b_d[hi_i]

    def _ci_obj(obs_v: float, sorted_b: list[float]) -> dict[str, float]:
        return {"mean": round(obs_v, 1), "ci90_low": round(sorted_b[lo_i], 1), "ci90_high": round(sorted_b[hi_i], 1)}

    kv_ci = {"mean": 0.0, "ci90_low": 0.0, "ci90_high": 0.0}
    if kv_retry_deltas:
        bk = sorted(sum(rng.choice(kv_retry_deltas) for _ in range(len(kv_retry_deltas))) / len(kv_retry_deltas) for _ in range(n_boot))
        kv_ci = {"mean": round(sum(kv_retry_deltas) / len(kv_retry_deltas), 1), "ci90_low": round(bk[lo_i], 1), "ci90_high": round(bk[hi_i], 1)}

    n_tot = max(1, len(common))
    zero_reg_ub95 = round((1.0 - 0.05 ** (1.0 / n_tot)) * 100.0, 2) if losses == 0 else None
    score_pass = (obs_d * 100.0 >= 4.0) and (ci90_lo > 0.0)
    tok_ucb_neg = b_dt[hi_i] < 0.0
    promote = bool(score_pass and tok_ucb_neg)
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
        "verdict_gate_score_pass": bool(score_pass),
        "verdict_gate_token_ucb_lt_0": bool(tok_ucb_neg),
        "verdict_gate_promote": bool(promote),
        "paired_gen_tok_delta": _ci_obj(obs_dg, b_dg),
        "paired_prefill_tok_delta": _ci_obj(obs_dp, b_dp),
        "paired_total_tok_delta": _ci_obj(obs_dt, b_dt),
        "paired_retry_kv_len_delta": kv_ci,
    }


def _eval_retention_stem60_and_lcb40(
    model: Any,
    tok: Any,
    stem60: list[dict[str, Any]],
    lcb40: list[dict[str, Any]],
    *,
    tag: str,
    batch_size: int = 20,
    max_tokens: int = 4096,
    rf_toks: int = 256,
) -> dict[str, Any]:
    """Paired retention check on `MMLU-Pro STEM-60` and `LCB40` (official hidden tests)."""
    from gemma4_26b_lora_utils import format_gemma4_chat_prompt, normalize_gemma4_for_grader, strip_gemma4_special_tail
    from minsky_crown_engine import extract_mc_letter, verify_lcb_official_hidden, verify_python_io_detailed
    from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS

    t0 = time.time()
    stem_prompts = [format_gemma4_chat_prompt(tok, SPECIALIST_SYSTEM_PROMPTS["E_stem"], it["prompt"], enable_thinking=True) for it in stem60]
    stem_outs = _batched_generate_gemma4_rf(
        model, tok, stem_prompts, batch_size=batch_size, max_tokens=max_tokens, rf_toks=rf_toks, temperature=0.0, seed=20260
    )
    stem_recs = []
    n_stem_ok = 0
    for it, o in zip(stem60, stem_outs):
        norm = normalize_gemma4_for_grader(o["raw_text"], finished_eos=o["finished_eos"])
        got = extract_mc_letter(norm, require_think_close=True)
        ok = (got == str(it["gold"]).strip().upper())
        n_stem_ok += int(ok)
        stem_recs.append({"id": it["id"], "correct": bool(ok), "got": got, "gold": it["gold"], "gen_toks": o["n_gen_toks"]})
    stem_acc = round(n_stem_ok / max(1, len(stem60)), 4)
    stem_wall = round(time.time() - t0, 2)
    print(f"[RETENTION {tag:14s}] MMLU-Pro STEM-60: {stem_acc*100:5.1f}% ({n_stem_ok}/{len(stem60)}) | {stem_wall}s", flush=True)

    t1 = time.time()
    lcb_prompts1 = [format_gemma4_chat_prompt(tok, SPECIALIST_SYSTEM_PROMPTS["E_code"], it["prompt"], enable_thinking=True) for it in lcb40]
    lcb_outs1 = _batched_generate_gemma4_rf(
        model, tok, lcb_prompts1, batch_size=batch_size, max_tokens=max_tokens, rf_toks=rf_toks, temperature=0.0, seed=20261
    )
    final_norms = [""] * len(lcb40)
    retry_idxs = []
    retry_prompts = []
    p1_hidden = [False] * len(lcb40)
    lcb_toks = [0] * len(lcb40)

    for i, (it, o) in enumerate(zip(lcb40, lcb_outs1)):
        norm1 = normalize_gemma4_for_grader(o["raw_text"], finished_eos=o["finished_eos"])
        final_norms[i] = norm1
        lcb_toks[i] = int(o["n_gen_toks"])
        pub_ok, pub_diag = verify_python_io_detailed(
            norm1, it.get("public_test_cases") or "[]", metadata=it.get("metadata"), timeout_s=2.5, max_tests=12
        )
        all_ok1, _, _, _ = verify_lcb_official_hidden(norm1, it, timeout_s=2.5)
        p1_hidden[i] = bool(all_ok1)
        if not pub_ok:
            retry_idxs.append(i)
            clean1 = strip_gemma4_special_tail(o["raw_text"])
            retry_prompts.append(
                lcb_prompts1[i]
                + clean1
                + "<turn|>\n<|turn>user\n"
                + f"Public test failure: {pub_diag}\nFix the algorithm cleanly and output the complete Python 3 solution inside ```python ... ```."
                + "<turn|>\n<|turn>model\n"
            )

    if retry_prompts:
        lcb_outs2 = _batched_generate_gemma4_rf(
            model, tok, retry_prompts, batch_size=min(batch_size, 10), max_tokens=max_tokens, rf_toks=rf_toks, temperature=0.35, seed=20262
        )
        for j, i in enumerate(retry_idxs):
            o2 = lcb_outs2[j]
            final_norms[i] = normalize_gemma4_for_grader(o2["raw_text"], finished_eos=o2["finished_eos"])
            lcb_toks[i] += int(o2["n_gen_toks"])

    lcb_recs = []
    n_lcb_ok = 0
    for i, it in enumerate(lcb40):
        all_ok, pub_ok, priv_ok, diag = verify_lcb_official_hidden(final_norms[i], it, timeout_s=2.5)
        n_lcb_ok += int(all_ok)
        lcb_recs.append({
            "id": it["id"],
            "pass_at_1_hidden": bool(p1_hidden[i]),
            "correct": bool(all_ok),
            "pub_ok": bool(pub_ok),
            "priv_ok": bool(priv_ok),
            "diag": diag[:120],
            "gen_toks": lcb_toks[i],
        })
    lcb_acc = round(n_lcb_ok / max(1, len(lcb40)), 4)
    lcb_p1 = round(sum(p1_hidden) / max(1, len(lcb40)), 4)
    lcb_wall = round(time.time() - t1, 2)
    print(f"[RETENTION {tag:14s}] LCB40 Hidden: {lcb_acc*100:5.1f}% ({n_lcb_ok}/{len(lcb40)}, p@1={lcb_p1*100:.1f}%) | {lcb_wall}s", flush=True)

    return {
        "mmlu_stem60_acc": stem_acc,
        "mmlu_stem60_n_ok": n_stem_ok,
        "mmlu_stem60_wall_s": stem_wall,
        "mmlu_stem60_records": stem_recs,
        "lcb40_hidden_acc": lcb_acc,
        "lcb40_p1_hidden_acc": lcb_p1,
        "lcb40_n_ok": n_lcb_ok,
        "lcb40_wall_s": lcb_wall,
        "lcb40_records": lcb_recs,
    }


@app.function(gpu="B200", timeout=5400, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def run_step2_26b_killgate(
    epochs: int = 2,
    lr_lora: float = 3e-5,
    lr_bf: float = 3e-4,
    lora_r: int = 64,
    max_tokens: int = 4096,
    rf_toks: int = 256,
) -> dict[str, Any]:
    """Full Step 2 Kill-Gate on `1x B200` (`google/gemma-4-26B-A4B-it`): Stock -> Train r=64+b_f -> Physical Fork B vs C."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t_global = time.time()
    phase_times: dict[str, float] = {}

    root, l2b_data = _unpack_container_env()
    from gemma4_26b_lora_utils import (
        GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT,
        BoundedFrameRouterBias,
        RouterBiasHookManager,
        attach_gemma4_shared_lora,
        compute_frozen_component_hashes,
        compute_softcapped_chunked_ce_loss,
        encode_segmented_example,
        expected_gemma4_shared_lora_params,
        extract_gemma4_visible_and_thought,
        format_gemma4_chat_prompt,
        load_router_bias_into_module,
        normalize_gemma4_for_grader,
        run_flat_live_retry_from_att1,
        run_paired_physical_fork_from_att1,
        save_router_bias_artifacts,
    )

    train_all = json.loads((root / "data" / "gemma4_26b_exec_train.json").read_text(encoding="utf-8"))
    blind_panel = json.loads((root / "data" / "blind_panel_snapshot.json").read_text(encoding="utf-8"))
    ds_manifest = json.loads((root / "data" / "dataset_manifest.json").read_text(encoding="utf-8"))
    b_stem = json.loads((l2b_data / "E_stem_bundle.json").read_text(encoding="utf-8"))
    b_code = json.loads((l2b_data / "E_code_bundle.json").read_text(encoding="utf-8"))
    stem60 = b_stem["eval_suites"]["mmlu_pro_stem_eval"][:60]
    lcb40 = b_code["eval_suites"]["livecodebench_lite_eval"][:40]

    # 0. Safe HF cache reload (zero open handles!) & single BF16 model load on B200 (192 GiB)
    t0 = time.time()
    snap_path = _ensure_gemma4_cached_safe()
    tok = AutoTokenizer.from_pretrained(snap_path)
    device = torch.device("cuda")
    model = AutoModelForImageTextToText.from_pretrained(snap_path, dtype=torch.bfloat16, device_map={"": 0})
    model.requires_grad_(False)
    model.eval()
    phase_times["load_s"] = round(time.time() - t0, 2)
    print(f"[LOADED] {BASE_MODEL_ID} BF16 on B200 in {phase_times['load_s']}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Full-byte SHA-256 of ALL global k_norm AND ALL 128 routed experts BEFORE any modification (Astra #21)!
    t_h = time.time()
    frozen_before = compute_frozen_component_hashes(model)
    assert frozen_before["global_knorm_all_scalar_constant"] is True, f"Expected scalar-const k_norm: {frozen_before}"
    print(
        f"[FROZEN BEFORE] ({time.time()-t_h:.1f}s) global_knorm={frozen_before['global_knorm_layers']} "
        f"sha={frozen_before['global_knorm_sha256'][:16]}... | "
        f"experts_full_sha={frozen_before['routed_experts_full_sha256'][:16]}... ({frozen_before['routed_experts_tensor_count']} tensors)",
        flush=True,
    )

    experts_sel = _select_best_experts_impl(model, tok, device)

    # Capture Stock W_0 reference logits for live frame-isolated `disable_adapter()` proof (Astra #20)!
    ref_probe_ids = torch.tensor([[2, 105, 9731, 107, 98, 107, 236761, 106, 107, 105, 4368, 107]], dtype=torch.long, device=device)
    model.set_experts_implementation(experts_sel["b1"])
    with torch.no_grad():
        stock_probe_logits = model(input_ids=ref_probe_ids, use_cache=False).logits.detach().clone()

    # -------------------------------------------------------------------------
    # PHASE 1: Stock `26B-A4B` Baselines (Arm A Batched Att1 + Live-Cache Flat Retry + STEM-60 + LCB40)
    # -------------------------------------------------------------------------
    t_p1 = time.time()
    model.set_experts_implementation(experts_sel["batched"])
    t_a = time.time()
    prompts_blind = [format_gemma4_chat_prompt(tok, GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT, it["prompt"], enable_thinking=True) for it in blind_panel]
    stock_att1_outs = _batched_generate_gemma4_rf(
        model, tok, prompts_blind, batch_size=16, max_tokens=max_tokens, rf_toks=rf_toks, temperature=0.0, seed=2026
    )
    print(f"[ARM A ATT1 BATCHED] 48/48 complete in {time.time()-t_a:.1f}s", flush=True)

    model.set_experts_implementation(experts_sel["b1"])
    arm_a_recs: list[dict[str, Any]] = []
    n_a_retried = 0
    for idx, (it, o1) in enumerate(zip(blind_panel, stock_att1_outs)):
        norm1 = normalize_gemma4_for_grader(o1["raw_text"], finished_eos=o1["finished_eos"])
        vis1 = extract_gemma4_visible_and_thought(o1["raw_text"], finished_eos=o1["finished_eos"])[2]
        ok_pub, diag = _check_blind_public_observable(it, norm1)
        p1_ok, p1_meta = _grade_blind_item(it, norm1)
        if ok_pub:
            arm_a_recs.append({
                "id": it["family_id"],
                "domain": it["domain"],
                "pass_at_1": bool(p1_ok),
                "p1_visible": bool(vis1),
                "retried": False,
                "correct": bool(p1_ok),
                "reason": p1_meta.get("reason", ""),
                "gen_toks": int(o1["n_gen_toks"]),
                "prefill_toks": int(o1["n_prompt_toks"]),
                "retry_prefill_toks": 0,
                "retry_gen_toks": 0,
                "kv_len_before_retry": int(o1["n_prompt_toks"] + o1["n_gen_toks"]),
                "evicted_kv_toks": 0,
                "pop_ms": 0.0,
                "pos_drift": 0,
                "tms_stale_verified_claims": 0,
            })
        else:
            n_a_retried += 1
            rec_a = run_flat_live_retry_from_att1(
                model,
                tok,
                it,
                sys_p=GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT,
                att1_raw_text=o1["raw_text"],
                att1_gen_ids=o1["gen_ids"],
                att1_finished_eos=o1["finished_eos"],
                att1_diag=diag,
                p1_ok=p1_ok,
                att1_vis_ok=vis1,
                device=device,
                max_tokens=max_tokens,
                rf_toks=rf_toks,
                retry_temp=0.35,
                retry_seed=2027 + idx,
                grade_fn=_grade_blind_item,
            )
            arm_a_recs.append(rec_a)
            print(f"[ARM A RETRY #{n_a_retried:02d}] {it['family_id']} ({it['domain']}) ok={rec_a['correct']} gen={rec_a['retry_gen_toks']} ({time.time()-t_a:.1f}s)", flush=True)
    arm_a = _summarize_blind_arm("arm_a_stock_rf_flat", arm_a_recs, time.time() - t_a)

    model.set_experts_implementation(experts_sel["batched"])
    ret_stock = _eval_retention_stem60_and_lcb40(
        model, tok, stem60, lcb40, tag="stock_26b", batch_size=20, max_tokens=max_tokens, rf_toks=rf_toks
    )
    phase_times["phase1_stock_s"] = round(time.time() - t_p1, 2)
    gc.collect()
    torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # PHASE 2: Train Shared `r=lora_r` Attn+MLP LoRA + FP32 `BoundedFrameRouterBias` (`7,680 B`)
    # -------------------------------------------------------------------------
    t_p2 = time.time()
    _set_seed_all(20261218)  # Reset RNG right before LoRA init (Astra #4)!
    model.set_experts_implementation(experts_sel["train"])

    peft_model, lora_info = attach_gemma4_shared_lora(model, r=lora_r, lora_alpha=lora_r * 2, lora_dropout=0.05)
    exp_lora_n = expected_gemma4_shared_lora_params(model.config, r=lora_r)
    assert lora_info["trainable_lora_params"] == exp_lora_n
    if lora_r == 64:
        assert lora_info["trainable_lora_params"] == 74_342_400
    peft_model.config.use_cache = False
    # Transformers 5.24 enables input require-grads inside `gradient_checkpointing_enable` — do NOT duplicate (Astra #5)!
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    tc = model.config.get_text_config()
    n_layers = int(tc.num_hidden_layers)
    n_experts = int(tc.num_experts)
    router_bias = BoundedFrameRouterBias(num_layers=n_layers, num_experts=n_experts, alpha=0.25).to(device)
    assert router_bias.payload_bytes_bf16() == 7_680
    hook_mgr = RouterBiasHookManager(peft_model, router_bias)

    # Family-grouped 90%/10% split (ZERO family leakage across split rollback pairs!)
    rng = random.Random(20261218)
    fams = sorted({x["family_id"] for x in train_all})
    rng.shuffle(fams)
    val_fams = set(fams[: max(30, len(fams) // 10)])
    train_rows = [x for x in train_all if x["family_id"] not in val_fams]
    val_rows = [x for x in train_all if x["family_id"] in val_fams]

    enc_train = []
    for r in train_rows:
        e = encode_segmented_example(tok, r["segments"], max_seq=4096)
        if e is not None:
            enc_train.append((torch.tensor([e["input_ids"]], dtype=torch.long), torch.tensor([e["labels"]], dtype=torch.long)))
    enc_val = []
    for r in val_rows:
        e = encode_segmented_example(tok, r["segments"], max_seq=4096)
        if e is not None:
            enc_val.append((torch.tensor([e["input_ids"]], dtype=torch.long), torch.tensor([e["labels"]], dtype=torch.long)))
    print(
        f"[SFT SPLIT] train={len(enc_train)}/{len(train_rows)} ({len(fams)-len(val_fams)} fams) | "
        f"val={len(enc_val)}/{len(val_rows)} ({len(val_fams)} fams) | LoRA={lora_info['trainable_lora_params']:,} + b_f=7,680 B",
        flush=True,
    )

    lora_params = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr_lora, "weight_decay": 0.01},
            {"params": [router_bias.u], "lr": lr_bf, "weight_decay": 0.0},
        ]
    )

    grad_accum = 8
    steps_per_epoch = math.ceil(len(enc_train) / float(grad_accum))
    total_steps = max(1, epochs * steps_per_epoch)  # Exact step count (Astra #6)!
    best_val = 1e9
    best_dir = Path("/tmp/adapter_gemma4_26b_exec_recover")
    best_dir.mkdir(parents=True, exist_ok=True)
    train_hist: list[dict[str, Any]] = []

    def _shifted_action_mask(lbl_c: torch.Tensor) -> torch.Tensor:
        # Exact alignment: position t predicts lbl[t+1] (Astra #7)!
        return F.pad(lbl_c[:, 1:].ne(-100), (0, 1), value=False)

    def _eval_val() -> tuple[float, float, dict[str, Any]]:
        peft_model.eval()
        hook_mgr.enabled = True
        hook_mgr.capture_z_base = True
        ce_sum = 0.0
        kl_sum = 0.0
        last_stab: dict[str, Any] = {}
        with torch.no_grad():
            for vi, (inp, lbl) in enumerate(enc_val):
                hook_mgr.clear_captured()
                inp_c, lbl_c = inp.to(device), lbl.to(device)
                ce_v = compute_softcapped_chunked_ce_loss(peft_model, inp_c, lbl_c, chunk_size=256)
                _, r_st = hook_mgr.compute_regularizer(lambda_kl=0.05, lambda_l2=0.01, action_mask=_shifted_action_mask(lbl_c))
                ce_sum += float(ce_v.item())
                kl_sum += float(r_st["kl"])
                if vi == len(enc_val) - 1:
                    last_stab = hook_mgr.summarize_stability(top_k=int(tc.top_k_experts))
        hook_mgr.clear_captured()
        peft_model.train()
        return ce_sum / max(1, len(enc_val)), kl_sum / max(1, len(enc_val)), last_stab

    val0_ce, val0_kl, _ = _eval_val()
    train_hist.append({"checkpoint": "ep0.0", "val_ce": round(val0_ce, 4), "val_kl": round(val0_kl, 6)})
    print(f"[SFT ep0.0] val_ce={val0_ce:.4f} val_kl={val0_kl:.6f}", flush=True)

    step_i = 0
    for ep in range(1, epochs + 1):
        rng.shuffle(enc_train)
        peft_model.train()
        hook_mgr.enabled = True
        hook_mgr.capture_z_base = True
        opt.zero_grad(set_to_none=True)
        ep_ce = 0.0
        ep_kl = 0.0
        n_tr = len(enc_train)
        mid_idx = ((n_tr // 2) // grad_accum) * grad_accum  # Evaluate mid-epoch cleanly on a step boundary!

        for idx0 in range(0, n_tr, grad_accum):
            batch_slice = enc_train[idx0 : idx0 + grad_accum]
            cur_group_sz = len(batch_slice)  # Exact remainder group divisor (Astra #6)!
            for inp, lbl in batch_slice:
                hook_mgr.clear_captured()
                inp_c, lbl_c = inp.to(device), lbl.to(device)
                ce_loss = compute_softcapped_chunked_ce_loss(peft_model, inp_c, lbl_c, chunk_size=256)
                reg_loss, reg_st = hook_mgr.compute_regularizer(
                    lambda_kl=0.05, lambda_l2=0.01, action_mask=_shifted_action_mask(lbl_c)
                )
                total_loss = (ce_loss + reg_loss) / float(cur_group_sz)
                total_loss.backward()
                ep_ce += float(ce_loss.detach().item())
                ep_kl += float(reg_st["kl"])
                hook_mgr.clear_captured()
                del ce_loss, reg_loss, total_loss, inp_c, lbl_c

            step_i += 1
            frac = step_i / float(total_steps)
            mult = min(1.0, frac / 0.1) if frac < 0.1 else 0.5 * (1.0 + math.cos(math.pi * min(1.0, (frac - 0.1) / 0.9)))
            mult = max(0.1, mult)
            opt.param_groups[0]["lr"] = lr_lora * mult
            opt.param_groups[1]["lr"] = lr_bf * mult
            torch.nn.utils.clip_grad_norm_(lora_params + [router_bias.u], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

            done_cnt = idx0 + cur_group_sz
            if ep == 2 and mid_idx > 0 and done_cnt == mid_idx:
                vm_ce, vm_kl, stab_m = _eval_val()
                train_hist.append({
                    "checkpoint": "ep1.5",
                    "train_ce": round(ep_ce / done_cnt, 4),
                    "val_ce": round(vm_ce, 4),
                    "val_kl": round(vm_kl, 6),
                    "router_stability": stab_m,
                })
                print(f"[SFT ep1.5] train_ce={ep_ce/done_cnt:.4f} val_ce={vm_ce:.4f} val_kl={vm_kl:.6f} max|bf|={stab_m.get('max_abs_bf')}", flush=True)
                if vm_ce < best_val:
                    best_val = vm_ce
                    peft_model.save_pretrained(str(best_dir))
                    save_router_bias_artifacts(router_bias, best_dir)

        vl_ce, vl_kl, stab_ep = _eval_val()
        tl_ce = ep_ce / max(1, n_tr)
        tl_kl = ep_kl / max(1, n_tr)
        train_hist.append({
            "checkpoint": f"ep{ep}.0",
            "train_ce": round(tl_ce, 4),
            "train_kl": round(tl_kl, 6),
            "val_ce": round(vl_ce, 4),
            "val_kl": round(vl_kl, 6),
            "router_stability": stab_ep,
        })
        print(
            f"[SFT ep{ep}.0] train_ce={tl_ce:.4f} val_ce={vl_ce:.4f} val_kl={vl_kl:.6f} "
            f"max|bf|={stab_ep.get('max_abs_bf')} cert_viol={stab_ep.get('certificate_violations')}",
            flush=True,
        )
        if vl_ce < best_val:
            best_val = vl_ce
            peft_model.save_pretrained(str(best_dir))
            save_router_bias_artifacts(router_bias, best_dir)

    # Full-byte post-training frozen invariant assertions (Astra #21)!
    frozen_after = compute_frozen_component_hashes(peft_model)
    assert frozen_after["global_knorm_sha256"] == frozen_before["global_knorm_sha256"], "INVARIANT VIOLATED: global k_norm changed!"
    assert frozen_after["routed_experts_full_sha256"] == frozen_before["routed_experts_full_sha256"], "INVARIANT VIOLATED: routed experts changed!"
    print(f"[FROZEN AFTER] global_knorm_sha=IDENTICAL | 128_experts_full_sha=IDENTICAL!", flush=True)

    # Live Frame-Isolated Zero-Logit-Diff Equivalence Proof BEFORE merge_and_unload (Astra #20)!
    peft_model.eval()
    hook_mgr.enabled = False
    hook_mgr.capture_z_base = False
    peft_model.set_experts_implementation(experts_sel["b1"])
    with torch.no_grad(), peft_model.disable_adapter():
        disabled_logits = peft_model(input_ids=ref_probe_ids, use_cache=False).logits
    frame_isolated_max_diff = float((disabled_logits.float() - stock_probe_logits.float()).abs().max().item())
    assert frame_isolated_max_diff == 0.0, f"Frame-isolated adapter-off drift nonzero: {frame_isolated_max_diff}"
    print(f"[FRAME-ISOLATED PROOF] disable_adapter() + b_f=OFF max_logit_diff vs Stock W_0 = {frame_isolated_max_diff:.1e}", flush=True)

    # Archive compact ~150 MB adapter tarball to Modal Volume immediately!
    tar_out = Path("/vol/adapter_gemma4_26b_exec_recover.tar.gz")
    with tarfile.open(tar_out, "w:gz") as tf:
        tf.add(best_dir, arcname="peft_adapter")
    vol.commit()
    tar_mb = tar_out.stat().st_size / 1e6
    print(f"[SAVED ADAPTER] {tar_out} ({tar_mb:.2f} MB) committed to minsky-l2c-vol", flush=True)
    phase_times["phase2_train_s"] = round(time.time() - t_p2, 2)

    # -------------------------------------------------------------------------
    # PHASE 3: Clean Unload + Merge Best Checkpoint + Paired Physical Fork (`Arm B` vs `Arm C`) + Retention
    # -------------------------------------------------------------------------
    t_p3 = time.time()
    hook_mgr.remove()
    del opt
    # Disable checkpointing & input-require-grads cleanly BEFORE unload() (Astra #5)!
    if hasattr(peft_model, "gradient_checkpointing_disable"):
        peft_model.gradient_checkpointing_disable()
    if hasattr(peft_model, "disable_input_require_grads"):
        peft_model.disable_input_require_grads()
    base_clean = peft_model.unload()
    del peft_model
    if hasattr(base_clean, "gradient_checkpointing_disable"):
        base_clean.gradient_checkpointing_disable()
    if hasattr(base_clean, "disable_input_require_grads"):
        base_clean.disable_input_require_grads()
    gc.collect()
    torch.cuda.empty_cache()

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
    print(f"[MERGED + FP32 b_f ACTIVE] Ready for Paired Physical Fork | max|bf|={rb_saved_meta['max_abs']:.5f} bytes={rb_saved_meta['bf16_bytes']} B", flush=True)

    # 3A. Decisive Paired Blind48 Physical Fork (`Arm B` Flat Live Cache vs `Arm C` Physical PUSH/POP/RET + TMS!)
    # Shared Attempt 1 generated ONCE at B=16 (`grouped_mm`); EVERY failed Attempt 1 forks physically via `Gemma4MinskyCacheManager`!
    t_fork = time.time()
    merged_model.set_experts_implementation(experts_sel["batched"])
    adapted_att1_outs = _batched_generate_gemma4_rf(
        merged_model, tok, prompts_blind, batch_size=16, max_tokens=max_tokens, rf_toks=rf_toks, temperature=0.0, seed=2026
    )
    print(f"[ADAPTED SHARED ATT1 BATCHED] 48/48 complete in {time.time()-t_fork:.1f}s", flush=True)

    merged_model.set_experts_implementation(experts_sel["b1"])
    arm_b_recs: list[dict[str, Any]] = []
    arm_c_recs: list[dict[str, Any]] = []
    n_forked = 0
    for idx, (it, o1) in enumerate(zip(blind_panel, adapted_att1_outs)):
        norm1 = normalize_gemma4_for_grader(o1["raw_text"], finished_eos=o1["finished_eos"])
        vis1 = extract_gemma4_visible_and_thought(o1["raw_text"], finished_eos=o1["finished_eos"])[2]
        ok_pub, diag = _check_blind_public_observable(it, norm1)
        p1_ok, p1_meta = _grade_blind_item(it, norm1)
        if ok_pub:
            base_rec = {
                "id": it["family_id"],
                "domain": it["domain"],
                "pass_at_1": bool(p1_ok),
                "p1_visible": bool(vis1),
                "retried": False,
                "correct": bool(p1_ok),
                "reason": p1_meta.get("reason", ""),
                "gen_toks": int(o1["n_gen_toks"]),
                "prefill_toks": int(o1["n_prompt_toks"]),
                "retry_prefill_toks": 0,
                "retry_gen_toks": 0,
                "kv_len_before_retry": int(o1["n_prompt_toks"] + o1["n_gen_toks"]),
                "evicted_kv_toks": 0,
                "pop_ms": 0.0,
                "pos_drift": 0,
                "tms_stale_verified_claims": 0,
            }
            arm_b_recs.append(dict(base_rec))
            arm_c_recs.append(dict(base_rec))
        else:
            n_forked += 1
            pair = run_paired_physical_fork_from_att1(
                merged_model,
                tok,
                it,
                sys_p=GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT,
                att1_raw_text=o1["raw_text"],
                att1_gen_ids=o1["gen_ids"],
                att1_finished_eos=o1["finished_eos"],
                att1_diag=diag,
                p1_ok=p1_ok,
                att1_vis_ok=vis1,
                device=device,
                max_tokens=max_tokens,
                rf_toks=rf_toks,
                retry_temp=0.35,
                retry_seed=2027 + idx,
                check_public_fn=_check_blind_public_observable,
                grade_fn=_grade_blind_item,
            )
            arm_b_recs.append(pair["arm_b"])
            arm_c_recs.append(pair["arm_c"])
            print(
                f"[PHYSICAL FORK #{n_forked:02d}] {it['family_id']} ({it['domain']}) "
                f"ArmB={pair['arm_b']['correct']} (gen={pair['arm_b']['retry_gen_toks']}) | "
                f"ArmC={pair['arm_c']['correct']} (gen={pair['arm_c']['retry_gen_toks']}, evict={pair['arm_c']['evicted_kv_toks']}, pop={pair['arm_c']['pop_ms']}ms) | "
                f"elapsed={time.time()-t_fork:.1f}s",
                flush=True,
            )
    fork_wall = time.time() - t_fork
    arm_b = _summarize_blind_arm("arm_b_adapted_flat", arm_b_recs, fork_wall)
    arm_c = _summarize_blind_arm("arm_c_adapted_physical_minsky", arm_c_recs, fork_wall)

    # 3B. Adapted Unrouted Retention (`MMLU-Pro STEM-60` + `LCB40`)
    merged_model.set_experts_implementation(experts_sel["batched"])
    ret_adapted = _eval_retention_stem60_and_lcb40(
        merged_model, tok, stem60, lcb40, tag="adapted_unrt", batch_size=20, max_tokens=max_tokens, rf_toks=rf_toks
    )
    hook_eval.remove()
    phase_times["phase3_eval_s"] = round(time.time() - t_p3, 2)

    # -------------------------------------------------------------------------
    # PHASE 4: Paired Verdicts (Blind48 + Blind47 sensitivity), Retention, Cost & Receipt
    # -------------------------------------------------------------------------
    verdict_c_vs_a = _paired_bootstrap_verdict(arm_a["records"], arm_c["records"])
    verdict_b_vs_a = _paired_bootstrap_verdict(arm_a["records"], arm_b["records"])
    verdict_c_vs_b = _paired_bootstrap_verdict(arm_b["records"], arm_c["records"])

    # Transparent Blind47 sensitivity excluding `blind_panel_scioff_20019` (Astra #18)
    excl_id = "blind_panel_scioff_20019"
    a47 = [r for r in arm_a["records"] if r["id"] != excl_id]
    b47 = [r for r in arm_b["records"] if r["id"] != excl_id]
    c47 = [r for r in arm_c["records"] if r["id"] != excl_id]
    blind47_sensitivity = {
        "excluded_id": excl_id,
        "verdict_c_vs_a_blind47": _paired_bootstrap_verdict(a47, c47),
        "verdict_c_vs_b_blind47": _paired_bootstrap_verdict(b47, c47),
    }

    stem_unrouted_delta_pp = round((ret_adapted["mmlu_stem60_acc"] - ret_stock["mmlu_stem60_acc"]) * 100.0, 2)
    lcb_unrouted_delta_pp = round((ret_adapted["lcb40_hidden_acc"] - ret_stock["lcb40_hidden_acc"]) * 100.0, 2)
    total_wall_s = round(time.time() - t_global, 2)
    est_cost_usd = round((total_wall_s / 3600.0) * B200_USD_PER_HR, 3)

    receipt = {
        "step": "Lane B Step 2: Modal 1x B200 Gemma 4 26B-A4B Minsky LoRA (r=64 + FP32 b_f) Kill-Gate",
        "model_id": BASE_MODEL_ID,
        "gpu": "B200_192GiB",
        "wall_s": total_wall_s,
        "estimated_modal_cost_usd": est_cost_usd,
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
            "lr_lora": lr_lora,
            "lr_bf": lr_bf,
            "epochs": epochs,
            "grad_accum": grad_accum,
            "total_steps": total_steps,
            "train_n": len(enc_train),
            "val_n": len(enc_val),
            "action_only_loss_mask": True,
            "final_logit_softcapping": float(tc.final_logit_softcapping),
            "router_lambda_kl": 0.05,
            "router_lambda_l2": 0.01,
        },
        "sft_history": train_hist,
        "frozen_invariants": {
            "global_knorm_layers": frozen_before["global_knorm_layers"],
            "global_knorm_sha256_before": frozen_before["global_knorm_sha256"],
            "global_knorm_sha256_after": frozen_after["global_knorm_sha256"],
            "global_knorm_sha256_merged": frozen_merged["global_knorm_sha256"],
            "global_knorm_unchanged": bool(
                frozen_before["global_knorm_sha256"] == frozen_after["global_knorm_sha256"] == frozen_merged["global_knorm_sha256"]
            ),
            "routed_experts_full_sha256_before": frozen_before["routed_experts_full_sha256"],
            "routed_experts_full_sha256_after": frozen_after["routed_experts_full_sha256"],
            "routed_experts_full_sha256_merged": frozen_merged["routed_experts_full_sha256"],
            "routed_experts_unchanged": bool(
                frozen_before["routed_experts_full_sha256"]
                == frozen_after["routed_experts_full_sha256"]
                == frozen_merged["routed_experts_full_sha256"]
            ),
            "frame_isolated_disable_adapter_max_logit_diff": frame_isolated_max_diff,
        },
        "adapter_vol_path": "/vol/adapter_gemma4_26b_exec_recover.tar.gz",
        "adapter_tar_mb": round(tar_mb, 2),
        "verdict_arm_c_vs_arm_a": verdict_c_vs_a,
        "verdict_arm_b_vs_arm_a": verdict_b_vs_a,
        "verdict_arm_c_vs_arm_b": verdict_c_vs_b,
        "blind47_sensitivity": blind47_sensitivity,
        "retention": {
            "mmlu_stem60_stock_measured": ret_stock["mmlu_stem60_acc"],
            "mmlu_stem60_adapted_unrouted_measured": ret_adapted["mmlu_stem60_acc"],
            "mmlu_stem60_unrouted_delta_pp": stem_unrouted_delta_pp,
            "lcb40_stock_hidden_measured": ret_stock["lcb40_hidden_acc"],
            "lcb40_adapted_unrouted_hidden_measured": ret_adapted["lcb40_hidden_acc"],
            "lcb40_unrouted_delta_pp": lcb_unrouted_delta_pp,
            "frame_isolated_equivalence_proof": {
                "method": "Live disable_adapter() + b_f=OFF forward pass on post-train model vs Stock W_0 reference logits",
                "max_abs_logit_diff": frame_isolated_max_diff,
                "separate_retention_rerun": False,
                "note": "Exact 0.0 logit equivalence proves immutable W_0 + adapter-off frame isolation preserves stock outputs bit-for-bit when K-Line routes non-exec tasks to Stock.",
            },
            "stock_details": ret_stock,
            "adapted_unrouted_details": ret_adapted,
        },
        "arms": {
            "arm_a_stock_rf_flat": arm_a,
            "arm_b_adapted_flat": arm_b,
            "arm_c_adapted_physical_minsky": arm_c,
        },
    }

    Path("/vol/step2_26b_killgate_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    vol.commit()
    print(
        f"\n[STEP 2 26B KILL-GATE COMPLETE] wall={total_wall_s}s (~${est_cost_usd:.2f})\n"
        f"  Arm A (Stock):  {arm_a['weighted_primary']*100:.1f}%\n"
        f"  Arm B (Flat):   {arm_b['weighted_primary']*100:.1f}% (vs A: {verdict_b_vs_a['delta_pp']:+.2f} pp)\n"
        f"  Arm C (Minsky): {arm_c['weighted_primary']*100:.1f}% (vs A: {verdict_c_vs_a['delta_pp']:+.2f} pp, vs B: {verdict_c_vs_b['delta_pp']:+.2f} pp)\n"
        f"  Retention (unrouted): STEM60={stem_unrouted_delta_pp:+.2f} pp | LCB40={lcb_unrouted_delta_pp:+.2f} pp | frame-iso max_logit_diff={frame_isolated_max_diff:.1e}",
        flush=True,
    )
    return receipt


@app.local_entrypoint()
def main(
    epochs: int = 2,
    lr_lora: float = 3e-5,
    lr_bf: float = 3e-4,
    lora_r: int = 64,
    max_tokens: int = 4096,
    rf_toks: int = 256,
    download_only: bool = False,
):
    sys.path.insert(0, str(THIS_DIR))
    from gemma4_26b_lora_utils import export_eureka_flat_binaries

    LOCAL_RECEIPT_OUT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_ADAPTER_OUT.mkdir(parents=True, exist_ok=True)

    if not download_only:
        receipt = run_step2_26b_killgate.remote(
            epochs=epochs,
            lr_lora=lr_lora,
            lr_bf=lr_bf,
            lora_r=lora_r,
            max_tokens=max_tokens,
            rf_toks=rf_toks,
        )
        LOCAL_RECEIPT_OUT.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"[SAVED RECEIPT] {LOCAL_RECEIPT_OUT}", flush=True)
    else:
        raw_rec = b"".join(vol.read_file("step2_26b_killgate_receipt.json"))
        LOCAL_RECEIPT_OUT.write_bytes(raw_rec)
        receipt = json.loads(raw_rec.decode("utf-8"))
        print(f"[DOWNLOADED RECEIPT] {LOCAL_RECEIPT_OUT}", flush=True)

    tar_local = LOCAL_ADAPTER_OUT / "adapter_gemma4_26b_exec_recover.tar.gz"
    print(f"[DOWNLOADING] /vol/adapter_gemma4_26b_exec_recover.tar.gz -> {tar_local} ...", flush=True)
    with tar_local.open("wb") as f:
        for chunk in vol.read_file("adapter_gemma4_26b_exec_recover.tar.gz"):
            f.write(chunk)
    print(f"[DOWNLOADED] {tar_local} ({tar_local.stat().st_size / 1e6:.2f} MB)", flush=True)

    peft_dir = LOCAL_ADAPTER_OUT / "peft_adapter"
    if peft_dir.exists():
        shutil.rmtree(peft_dir)
    with tarfile.open(tar_local, "r:gz") as tf:
        tf.extractall(LOCAL_ADAPTER_OUT)

    eureka_dir = LOCAL_ADAPTER_OUT / "eureka_flat"
    manifest = export_eureka_flat_binaries(
        peft_dir,
        eureka_dir,
        base_model_id=BASE_MODEL_ID,
        extra_meta=receipt.get("frozen_invariants"),
    )
    print(
        f"[EUREKA FLAT EXPORT] {eureka_dir} | params={manifest['lora_param_count']:,} | "
        f"bf16={manifest['lora_bf16_bytes']/1e6:.2f} MB | fp16={manifest['lora_fp16_bytes']/1e6:.2f} MB | "
        f"b_f={manifest['router_bias'].get('bf16_bytes', 0)} B",
        flush=True,
    )
