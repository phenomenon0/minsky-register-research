#!/usr/bin/env python3
"""modal_step0_repair_and_controls.py — Step 0 Bug-Fixed GPQA-Diamond (n=198), Reserved-Finish Controls,
Option-Permutation Invariance, Missing Stock Suites, Composite 2-Spec Handoff, and Exact Paired Rescues/Losses.

Runs 3 parallel H100 containers on Modal (`gnng`, ~5–7 min total, ~$1.50!):
  - Worker A (`stock_controls`):
      * Official full GPQA-Diamond (n=198, ALL 4 letters A/B/C/D!) @8K standard + @8K Reserved Finalization Window!
      * MMLU-Pro STEM (n=60) @8K standard + @8K Reserved Finish + Option-Permuted MMLU-Pro STEM (n=60)!
      * MATH-500 stratified (n=50) @8K standard + @8K Reserved Finish!
      * Composite 2-Spec Stock Direct (n=30)!
  - Worker B (`stem_fixed`):
      * E_stem_think on Official full GPQA-Diamond (n=198, K=6 @8K, visible-final-only)!
      * E_stem_think on Option-Permuted MMLU-Pro STEM (n=60, K=6 @8K) -> audits A-D training skew!
  - Worker C (`stock_lcb_and_handoff`):
      * Stock 9B on Hidden-Test LiveCodeBench Lite (n=40, K=4 compact <minsky_ret> @8K)!
      * E_code_think Composite 2-Specialist Handoff (n=30) consuming saved `E_math_think` formulas!
"""

from __future__ import annotations

import collections
import json
import random
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-step0-repair-controls")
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
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


def _unpack() -> tuple[Path, Path, Path, Path]:
    root = Path("/tmp/minsky_s0")
    exp, data, bt, adapt = root / "experiments", root / "data", root / "baseten_data", root / "adapters"
    for d in (exp, data, bt, adapt):
        d.mkdir(parents=True, exist_ok=True)
    code_tar = Path("/vol/code_l2c_v5.tar.gz")
    if not code_tar.exists():
        code_tar = Path("/vol/code_l2c_v4.tar.gz")
    with tarfile.open(code_tar, "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/data_l2c_compact.tar.gz", "r:gz") as tf:
        tf.extractall(data)
    with tarfile.open("/vol/baseten_l2c_data.tar.gz", "r:gz") as tf:
        tf.extractall(bt)
    with tarfile.open("/vol/minsky_9b_adapters_and_receipts.tar", "r:") as tf:
        tf.extractall(root)
    for d in ("layer12_dense_rlvr", "layer2b_nvme_experts", "layer2c_crown_thinking"):
        sys.path.insert(0, str(exp / d))
    return exp, data, bt, adapt


def _merge_adapter(base_model: str, adapter_dir: Path, merged_out: Path) -> str:
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    m = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    pm = PeftModel.from_pretrained(m, str(adapter_dir), is_trainable=False)
    merged = pm.merge_and_unload()
    merged_out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_out), safe_serialization=True)
    tok.save_pretrained(str(merged_out))
    del pm, merged, m
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[MERGE] {adapter_dir.name} -> {merged_out} in {time.time()-t0:.1f}s", flush=True)
    return str(merged_out)


def _fmt_chat(tok: Any, sys_p: str, usr_p: str) -> str:
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _load_gpqa_diamond_all198() -> tuple[list[dict[str, Any]], dict[str, int]]:
    """FIXED GPQA-Diamond loader: accepts ALL 4 letters A/B/C/D (n=198), logs letter balance."""
    from datasets import load_dataset

    for repo, cfg in [("fingertap/GPQA-Diamond", None), ("hendrycks/gpqa", "gpqa_diamond")]:
        try:
            ds = load_dataset(repo, cfg, split="test") if cfg else load_dataset(repo, split="test")
            items = []
            for idx, row in enumerate(ds):
                q = row.get("question") or row.get("Question")
                ans = row.get("answer") or row.get("Correct Answer")
                if not q:
                    continue
                ans_s = str(ans).strip().upper()
                if ans_s in ("A", "B", "C", "D"):
                    items.append({
                        "id": f"gpqa_d_{idx:03d}",
                        "prompt": q + "\n\nDerive carefully and end with FINAL_ANSWER: <letter>.",
                        "gold": ans_s,
                    })
                elif "Incorrect Answer 1" in row:
                    opts = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
                    rng = random.Random(202600 + idx)
                    rng.shuffle(opts)
                    gold = "ABCD"[opts.index(row["Correct Answer"])]
                    opt_s = "\n".join(f"({L}) {o}" for L, o in zip("ABCD", opts))
                    items.append({
                        "id": f"gpqa_d_{idx:03d}",
                        "prompt": f"{q}\n\nOptions:\n{opt_s}\n\nDerive carefully and end with FINAL_ANSWER: <letter>.",
                        "gold": gold,
                    })
            if len(items) >= 150:
                dist = dict(sorted(collections.Counter(x["gold"] for x in items).items()))
                print(f"[GPQA-Diamond FIXED] Loaded {len(items)} items from {repo} | letter_dist={dist}", flush=True)
                return items, dist
        except Exception as e:
            print(f"[GPQA-Diamond] {repo} skip: {e}", flush=True)
    raise RuntimeError("Failed to load full GPQA-Diamond (>=150 items)!")


def _permute_mc_items(items: list[dict[str, Any]], seed: int = 202677) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deterministically permute (A)..(J) option lines to test letter-position bias (shifts A-D across E-J!)."""
    out = []
    for idx, it in enumerate(items):
        p = str(it["prompt"])
        gold = str(it["gold"]).strip().upper()[:1]
        lines = p.splitlines()
        opt_idxs: list[tuple[int, str, str]] = []
        for li, ln in enumerate(lines):
            m = re.match(r"^\s*\(?([A-J])[\)\.\:]\s+(.*)$", ln)
            if m:
                opt_idxs.append((li, m.group(1).upper(), m.group(2)))
        if len(opt_idxs) >= 4 and any(let == gold for _, let, _ in opt_idxs):
            rng = random.Random(seed + idx)
            letters = [x[1] for x in opt_idxs]
            bodies = [x[2] for x in opt_idxs]
            # Force gold out of original position via cyclic + random shuffle
            perm = list(range(len(bodies)))
            rng.shuffle(perm)
            if perm[letters.index(gold)] == letters.index(gold) and len(perm) > 1:
                k = letters.index(gold)
                perm[k], perm[(k + 1) % len(perm)] = perm[(k + 1) % len(perm)], perm[k]
            new_bodies = [bodies[j] for j in perm]
            old_gold_idx = letters.index(gold)
            new_gold_idx = perm.index(old_gold_idx)
            new_gold = letters[new_gold_idx]
            new_lines = list(lines)
            for (li, let, _), nb in zip(opt_idxs, new_bodies):
                new_lines[li] = f"({let}) {nb}"
            out.append({**it, "prompt": "\n".join(new_lines), "gold": new_gold, "orig_gold": gold})
        else:
            out.append(dict(it))
    dist = dict(sorted(collections.Counter(x["gold"] for x in out).items()))
    return out, dist


def _eval_vllm_strict(
    llm: Any,
    tok: Any,
    expert_name: str,
    suite_name: str,
    items: list[dict[str, Any]],
    *,
    k_branches: int,
    max_tokens: int,
    arm_tag: str,
    reserved_finish_toks: int = 0,
) -> dict[str, Any]:
    """Strict visible-final-only vLLM eval with optional Reserved Finalization Window (`</think>` forced wrap-up)."""
    from vllm import SamplingParams
    from minsky_crown_engine import extract_mc_letter, vote_maj_k_candidates
    from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS, verify_math_symbolic

    t0 = time.time()
    sys_p = SPECIALIST_SYSTEM_PROMPTS[expert_name]
    mode = "mc" if expert_name == "E_stem" else "math"
    verify_fn = (
        (lambda txt, gold: (extract_mc_letter(txt, require_think_close=True) == gold.strip().upper()))
        if mode == "mc"
        else (lambda txt, gold: verify_math_symbolic(txt, gold, require_think_close=True))
    )
    prompts = [_fmt_chat(tok, sys_p, it["prompt"]) for it in items]
    gen_cap = max(256, max_tokens - reserved_finish_toks) if reserved_finish_toks > 0 else max_tokens

    def _run_with_optional_finish(ps: list[str], sp: Any) -> list[list[tuple[str, bool, int]]]:
        outs = llm.generate(ps, sp)
        results: list[list[tuple[str, bool, int]]] = []
        wrap_jobs: list[tuple[int, int, str, int]] = []
        for i, req_out in enumerate(outs):
            row: list[tuple[str, bool, int]] = []
            for j, oi in enumerate(req_out.outputs):
                txt = oi.text
                he = (oi.finish_reason == "stop")
                nt = len(oi.token_ids)
                if reserved_finish_toks > 0 and ("</think>" not in txt):
                    wrap_jobs.append((i, j, ps[i] + txt + "\n</think>\nFINAL_ANSWER: ", nt))
                row.append((txt, he, nt))
            results.append(row)
        if wrap_jobs:
            w_prompts = [x[2] for x in wrap_jobs]
            w_sp = SamplingParams(temperature=0.0, max_tokens=reserved_finish_toks)
            w_outs = llm.generate(w_prompts, w_sp)
            for (i, j, _, nt0), wo in zip(wrap_jobs, w_outs):
                wo0 = wo.outputs[0]
                old_txt = results[i][j][0]
                merged_txt = old_txt + "\n</think>\nFINAL_ANSWER: " + wo0.text
                results[i][j] = (merged_txt, wo0.finish_reason == "stop", nt0 + len(wo0.token_ids))
        return results

    sp1 = SamplingParams(temperature=0.0, max_tokens=gen_cap, n=1)
    r1 = _run_with_optional_finish(prompts, sp1)
    rk = None
    if k_branches > 1:
        spk = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=gen_cap, n=k_branches - 1, seed=2026)
        rk = _run_with_optional_finish(prompts, spk)

    n_p1 = n_maj = n_or = p1_eos = p1_vis = p1_toks = 0
    recs = []
    for idx, it in enumerate(items):
        gold = str(it.get("gold", ""))
        br_all = list(r1[idx]) + (list(rk[idx]) if rk is not None else [])
        t0_txt, he0, nt0 = br_all[0]
        p1_eos += int(he0)
        p1_vis += int("</think>" in t0_txt)
        p1_toks += nt0
        p1_ok = verify_fn(t0_txt, gold)
        or_ok = any(verify_fn(t, gold) for t, _, _ in br_all)
        # Filter majority vote strictly to visible finals!
        vis_brs = [(t, he) for t, he, _ in br_all if "</think>" in t]
        if vis_brs:
            win_txt, vmeta = vote_maj_k_candidates(vis_brs, mode=mode)
            maj_ok = verify_fn(win_txt, gold)
        else:
            vmeta = {"no_visible_final": True}
            maj_ok = False
        n_p1 += int(p1_ok)
        n_maj += int(maj_ok)
        n_or += int(or_ok)
        recs.append({
            "id": it["id"],
            "gold": gold,
            "pass_at_1": bool(p1_ok),
            "p1_visible_final": bool("</think>" in t0_txt),
            "p1_toks": nt0,
            "maj_k_ok": bool(maj_ok),
            "oracle_pass_at_k": bool(or_ok),
        })

    n = max(1, len(items))
    wall_s = round(time.time() - t0, 2)
    res = {
        "arm": arm_tag,
        "suite": suite_name,
        "n": len(items),
        "k_branches": k_branches,
        "max_tokens": max_tokens,
        "reserved_finish_toks": reserved_finish_toks,
        "visible_final_only": True,
        "pass_at_1": round(n_p1 / n, 4),
        "pass_at_1_visible_rate": round(p1_vis / n, 4),
        "pass_at_1_eos_rate": round(p1_eos / n, 4),
        "pass_at_1_avg_toks": round(p1_toks / n, 1),
        "maj_k_acc": round(n_maj / n, 4),
        "oracle_pass_at_k": round(n_or / n, 4),
        "wall_s": wall_s,
        "records": recs,
    }
    print(
        f"[STEP0 {arm_tag:18s}] {suite_name:22s} @{max_tokens}t(rf={reserved_finish_toks}) | "
        f"p@1={res['pass_at_1']*100:5.1f}% ({n_p1}/{n}, vis={res['pass_at_1_visible_rate']*100:.0f}%, tok={res['pass_at_1_avg_toks']:.0f}) | "
        f"maj@{k_branches}={res['maj_k_acc']*100:5.1f}% ({n_maj}/{n}) | or={res['oracle_pass_at_k']*100:5.1f}% | {wall_s}s",
        flush=True,
    )
    return res


@app.function(gpu="H100", timeout=1800, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def run_step0_worker(role: str, math_formulas: dict[str, str] | None = None) -> dict[str, Any]:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    exp, data, bt, adapt = _unpack()
    from modal_vllm_crown_eval import _eval_vllm_lcb_hidden
    from eval_crown_suite import _run_composite_python_stdout
    from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS

    base_model = "Qwen/Qwen3.5-9B"
    b_math = json.loads((data / "E_math_bundle.json").read_text(encoding="utf-8"))
    b_code = json.loads((data / "E_code_bundle.json").read_text(encoding="utf-8"))
    b_stem = json.loads((data / "E_stem_bundle.json").read_text(encoding="utf-8"))
    comp_tasks = json.loads((bt / "composite_2specialist_eval.json").read_text(encoding="utf-8"))

    m500 = []
    for lv in range(1, 6):
        m500.extend([x for x in b_math["eval_suites"]["math500_all"] if int(x.get("level", 0) or 0) == lv][:10])
    lcb40 = b_code["eval_suites"]["livecodebench_lite_eval"][:40]
    stem60 = b_stem["eval_suites"]["mmlu_pro_stem_eval"][:60]
    stem60_perm, perm_dist = _permute_mc_items(stem60)
    gpqa198, gpqa_dist = _load_gpqa_diamond_all198()

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    llm_kw = dict(dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
    out: dict[str, Any] = {"role": role, "gpqa_letter_dist": gpqa_dist, "stem_perm_dist": perm_dist, "results": {}}

    if role == "stock_controls":
        llm = LLM(model=base_model, **llm_kw)
        out["results"]["gpqa198_stock_8k"] = _eval_vllm_strict(llm, tok, "E_stem", "gpqa198", gpqa198, k_branches=1, max_tokens=8192, arm_tag="stock_9b")
        out["results"]["gpqa198_stock_rf8k"] = _eval_vllm_strict(llm, tok, "E_stem", "gpqa198_rf", gpqa198, k_branches=1, max_tokens=8192, arm_tag="stock_9b_rf", reserved_finish_toks=256)
        out["results"]["mmlu_stem_stock_8k"] = _eval_vllm_strict(llm, tok, "E_stem", "mmlu_stem", stem60, k_branches=1, max_tokens=8192, arm_tag="stock_9b")
        out["results"]["mmlu_stem_stock_rf8k"] = _eval_vllm_strict(llm, tok, "E_stem", "mmlu_stem_rf", stem60, k_branches=1, max_tokens=8192, arm_tag="stock_9b_rf", reserved_finish_toks=256)
        out["results"]["mmlu_stem_perm_stock_8k"] = _eval_vllm_strict(llm, tok, "E_stem", "mmlu_stem_perm", stem60_perm, k_branches=1, max_tokens=8192, arm_tag="stock_9b")
        out["results"]["math500_stock_8k"] = _eval_vllm_strict(llm, tok, "E_math", "math500", m500, k_branches=1, max_tokens=8192, arm_tag="stock_9b")
        out["results"]["math500_stock_rf8k"] = _eval_vllm_strict(llm, tok, "E_math", "math500_rf", m500, k_branches=1, max_tokens=8192, arm_tag="stock_9b_rf", reserved_finish_toks=256)
        c_prompts = [_fmt_chat(tok, SPECIALIST_SYSTEM_PROMPTS["E_code"], it["prompt"]) for it in comp_tasks]
        c_outs = llm.generate(c_prompts, SamplingParams(temperature=0.0, max_tokens=4096))
        c_ok = 0
        c_recs = []
        for it, co in zip(comp_tasks, c_outs):
            txt = co.outputs[0].text
            ok_r, got = _run_composite_python_stdout(txt) if "</think>" in txt else (False, "")
            exact = bool(ok_r and got and got.splitlines()[-1].strip() == str(it["gold"]).strip())
            c_ok += int(exact)
            c_recs.append({"id": it["id"], "correct": exact})
        out["results"]["composite_2spec_stock"] = {"n": len(comp_tasks), "acc": round(c_ok / len(comp_tasks), 4), "n_ok": c_ok, "records": c_recs}
        print(f"[STEP0 stock_9b          ] composite_2spec_stock  @4096t | acc={c_ok/len(comp_tasks)*100:5.1f}% ({c_ok}/{len(comp_tasks)})", flush=True)

    elif role == "stem_fixed":
        m_path = _merge_adapter(base_model, adapt / "E_stem_think", Path("/tmp/merged_stem_s0"))
        llm = LLM(model=m_path, **llm_kw)
        out["results"]["gpqa198_stem_8k"] = _eval_vllm_strict(llm, tok, "E_stem", "gpqa198", gpqa198, k_branches=6, max_tokens=8192, arm_tag="E_stem_think")
        out["results"]["mmlu_stem_perm_stem_8k"] = _eval_vllm_strict(llm, tok, "E_stem", "mmlu_stem_perm", stem60_perm, k_branches=6, max_tokens=8192, arm_tag="E_stem_think")

    elif role == "stock_lcb_and_handoff":
        # 1. Stock 9B on LCB Hidden n=40
        llm_s = LLM(model=base_model, **llm_kw)
        out["results"]["lcb40_stock_8k"] = _eval_vllm_lcb_hidden(llm_s, tok, lcb40, arm_tag="stock_9b", max_attempts=4, max_tokens=8192)
        import gc, torch
        del llm_s
        gc.collect()
        torch.cuda.empty_cache()

        # 2. E_code_think Stage B composite handoff using saved E_math_think formulas
        formulas = math_formulas or {}
        if not formulas and Path("/vol/modal_worker_math_receipt.json").exists():
            formulas = json.loads(Path("/vol/modal_worker_math_receipt.json").read_text()).get("composite_formulas", {})
        m_path = _merge_adapter(base_model, adapt / "E_code_think", Path("/tmp/merged_code_s0"))
        llm_c = LLM(model=m_path, **llm_kw)
        prompts = []
        for it in comp_tasks:
            u = (
                it["prompt"]
                + f'\n\n<minsky_ret from="E_math_think" handle="h_formula">\n{formulas.get(it["id"], "")}\n</minsky_ret>\n'
                + "Implement the exact formula above cleanly in O(log N) Python 3 and print ONLY the final integer."
            )
            prompts.append(_fmt_chat(tok, SPECIALIST_SYSTEM_PROMPTS["E_code"], u))
        outs = llm_c.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4096))
        ok_n = 0
        recs = []
        for it, o in zip(comp_tasks, outs):
            txt = o.outputs[0].text
            ok_r, got = _run_composite_python_stdout(txt) if "</think>" in txt else (False, "")
            exact = bool(ok_r and got and got.splitlines()[-1].strip() == str(it["gold"]).strip())
            ok_n += int(exact)
            recs.append({"id": it["id"], "family": it["family"], "correct": exact, "got": got[:60], "gold": it["gold"]})
        out["results"]["composite_2spec_handoff"] = {"n": len(comp_tasks), "acc": round(ok_n / len(comp_tasks), 4), "n_ok": ok_n, "records": recs}
        print(f"[STEP0 E_math->E_code    ] composite_2spec_handoff @4096t | acc={ok_n/len(comp_tasks)*100:5.1f}% ({ok_n}/{len(comp_tasks)})", flush=True)

    Path(f"/vol/modal_step0_{role}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


def _paired_summary(base_recs: list[dict[str, Any]], exp_recs: list[dict[str, Any]], key: str = "pass_at_1") -> dict[str, Any]:
    bm = {r["id"]: bool(r.get(key)) for r in base_recs}
    em = {r["id"]: bool(r.get(key)) for r in exp_recs}
    common = sorted(set(bm) & set(em))
    rescues = sum(1 for k in common if (not bm[k]) and em[k])
    losses = sum(1 for k in common if bm[k] and (not em[k]))
    both_ok = sum(1 for k in common if bm[k] and em[k])
    both_fail = sum(1 for k in common if (not bm[k]) and (not em[k]))
    n = max(1, len(common))
    return {
        "n_paired": len(common),
        "base_acc": round(sum(bm[k] for k in common) / n, 4),
        "exp_acc": round(sum(em[k] for k in common) / n, 4),
        "net_delta_pp": round((rescues - losses) / n * 100.0, 2),
        "rescues": rescues,
        "losses": losses,
        "both_ok": both_ok,
        "both_fail": both_fail,
    }


@app.local_entrypoint()
def main():
    t0 = time.time()
    print("=== LAUNCHING STEP 0: 3x PARALLEL H100 REPAIR + CONTROLS ON MODAL (gnng) ===", flush=True)
    local_workers = Path("/home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_workers")
    math_rec = json.loads((local_workers / "modal_worker_math_receipt.json").read_text()) if (local_workers / "modal_worker_math_receipt.json").exists() else {}
    stem_rec = json.loads((local_workers / "modal_worker_stem_receipt.json").read_text()) if (local_workers / "modal_worker_stem_receipt.json").exists() else {}
    code_rec = json.loads((local_workers / "modal_worker_code_receipt.json").read_text()) if (local_workers / "modal_worker_code_receipt.json").exists() else {}

    jobs = [
        run_step0_worker.spawn("stock_controls"),
        run_step0_worker.spawn("stem_fixed"),
        run_step0_worker.spawn("stock_lcb_and_handoff", math_rec.get("composite_formulas")),
    ]
    res_list = [j.get() for j in jobs]
    by_role = {r["role"]: r for r in res_list}

    sc = by_role["stock_controls"]["results"]
    sf = by_role["stem_fixed"]["results"]
    lc = by_role["stock_lcb_and_handoff"]["results"]

    paired = {
        "gpqa198_stock_vs_stem_p1": _paired_summary(sc["gpqa198_stock_8k"]["records"], sf["gpqa198_stem_8k"]["records"], "pass_at_1"),
        "gpqa198_stock_rf_vs_stem_p1": _paired_summary(sc["gpqa198_stock_rf8k"]["records"], sf["gpqa198_stem_8k"]["records"], "pass_at_1"),
        "mmlu_stem_perm_stock_vs_stem_p1": _paired_summary(sc["mmlu_stem_perm_stock_8k"]["records"], sf["mmlu_stem_perm_stem_8k"]["records"], "pass_at_1"),
        "composite_2spec_stock_vs_handoff": _paired_summary(sc["composite_2spec_stock"]["records"], lc["composite_2spec_handoff"]["records"], "correct"),
    }
    if stem_rec.get("results", {}).get("mmlu_stem_8k"):
        paired["mmlu_stem_stock_vs_stem_p1"] = _paired_summary(sc["mmlu_stem_stock_8k"]["records"], stem_rec["results"]["mmlu_stem_8k"]["records"], "pass_at_1")
        paired["mmlu_stem_stock_rf_vs_stem_p1"] = _paired_summary(sc["mmlu_stem_stock_rf8k"]["records"], stem_rec["results"]["mmlu_stem_8k"]["records"], "pass_at_1")
    if math_rec.get("results", {}).get("math500_8k"):
        paired["math500_stock_vs_math_p1"] = _paired_summary(sc["math500_stock_8k"]["records"], math_rec["results"]["math500_8k"]["records"], "pass_at_1")
        paired["math500_stock_rf_vs_math_p1"] = _paired_summary(sc["math500_stock_rf8k"]["records"], math_rec["results"]["math500_8k"]["records"], "pass_at_1")
    if code_rec.get("results", {}).get("lcb40_hidden_8k"):
        paired["lcb40_8k_stock_vs_code_p1"] = _paired_summary(lc["lcb40_stock_8k"]["records"], code_rec["results"]["lcb40_hidden_8k"]["records"], "pass_at_1")
        paired["lcb40_8k_stock_vs_code_ret4"] = _paired_summary(lc["lcb40_stock_8k"]["records"], code_rec["results"]["lcb40_hidden_8k"]["records"], "correct")

    combined = {
        "model": "Qwen/Qwen3.5-9B",
        "step": "Step 0 Bug-Fixed GPQA(198) + Reserved-Finish + Option-Permutation + Paired Rescues/Losses",
        "wall_s": round(time.time() - t0, 2),
        "gpqa_letter_dist": by_role["stem_fixed"]["gpqa_letter_dist"],
        "stem_perm_dist": by_role["stem_fixed"]["stem_perm_dist"],
        "paired_rescues_losses": paired,
        "stock_controls": sc,
        "stem_fixed": sf,
        "stock_lcb_and_handoff": lc,
    }
    out_p = Path("/home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_step0_paired_receipt.json")
    out_p.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\n=== STEP 0 PAIRED SUMMARY ({combined['wall_s']}s) -> {out_p} ===", flush=True)
    for k, v in paired.items():
        print(f"  {k:38s}: base={v['base_acc']*100:5.1f}% -> exp={v['exp_acc']*100:5.1f}% (delta={v['net_delta_pp']:+5.2f}pp | rescues={v['rescues']} losses={v['losses']} n={v['n_paired']})", flush=True)
