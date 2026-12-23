#!/usr/bin/env python3
"""modal_vllm_crown_eval.py — Ultra-Fast Parallel H100 vLLM Evaluation for Minsky Layer 2c (`Qwen/Qwen3.5-9B`).

Runs 4 parallel H100 containers simultaneously on Modal (`gnng` workspace, ~10-15 min total, ~$3-$5!):
  - Worker 1 (`stock_9b`):      MMLU-Pro STEM (n=60), AIME 24 (n=30), AIME 25 (n=30), MATH-500 (n=50),
                                GPQA-Diamond (n=100), Composite-2Spec Stock (n=30), LCB Hidden (n=40, A/B/C compact-ret)
  - Worker 2 (`E_stem_think`):  MMLU-Pro STEM (n=60, K=6 @ 8K & 16K) + GPQA-Diamond (n=100, K=6 @ 8K)
  - Worker 3 (`E_math_think`):  AIME 24 (n=30, K=6 @ 8K & 16K) + AIME 25 (n=30, K=6 @ 8K & 16K) + MATH-500 (n=50, K=6 @ 8K)
  - Worker 4 (`E_code_think`):  Official Hidden-Test LiveCodeBench Lite (n=40, K=4 compact-code <minsky_ret> @ 8K)
                                + Composite 2-Specialist Handoff (`E_math_think -> <minsky_ret> -> E_code_think`, n=30!)

Each specialist adapter (`r=64` BF16 LoRA) is merged cleanly (`W += BA`) onto immutable BF16 `Qwen/Qwen3.5-9B`
in local container scratch (`/tmp/merged`) and served via vLLM with CUDA graphs for 10x+ throughput vs eager PyTorch!
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-l2c-crown-vllm")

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


def _unpack_workspace() -> tuple[Path, Path, Path, Path]:
    root = Path("/tmp/minsky_l2c")
    exp = root / "experiments"
    data = root / "data"
    bt = root / "baseten_data"
    adapt = root / "adapters"
    for d in (exp, data, bt, adapt):
        d.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v4.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/data_l2c_compact.tar.gz", "r:gz") as tf:
        tf.extractall(data)
    with tarfile.open("/vol/baseten_l2c_data.tar.gz", "r:gz") as tf:
        tf.extractall(bt)
    if Path("/vol/minsky_9b_adapters_and_receipts.tar").exists():
        with tarfile.open("/vol/minsky_9b_adapters_and_receipts.tar", "r") as tf:
            tf.extractall(root)
    sys.path.insert(0, str(exp / "layer12_dense_rlvr"))
    sys.path.insert(0, str(exp / "layer2b_nvme_experts"))
    sys.path.insert(0, str(exp / "layer2c_crown_thinking"))
    return exp, data, bt, adapt


def _prepare_model_path(base_model: str, adapter_dir: Path | None, merged_out: Path) -> str:
    """Return base_model directly (for Stock) or merge BF16 LoRA (`W += BA`) cleanly onto scratch for vLLM."""
    if adapter_dir is None:
        return base_model
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    print(f"[MERGE] Loading {base_model} + {adapter_dir} -> {merged_out}", flush=True)
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    m = AutoModelForImageTextToText.from_pretrained(
        base_model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    pm = PeftModel.from_pretrained(m, str(adapter_dir), is_trainable=False)
    merged = pm.merge_and_unload()
    merged_out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_out), safe_serialization=True)
    tok.save_pretrained(str(merged_out))
    del pm, merged, m
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[MERGE DONE] {merged_out} in {time.time()-t0:.1f}s", flush=True)
    return str(merged_out)


def _format_chat_str(tok: Any, sys_p: str, usr_p: str, *, enable_thinking: bool = True) -> str:
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def _eval_vllm_maj_k(
    llm: Any,
    tok: Any,
    expert_name: str,
    suite_name: str,
    items: list[dict[str, Any]],
    *,
    k_branches: int,
    max_tokens: int,
    arm_tag: str,
) -> dict[str, Any]:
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
    prompts = [_format_chat_str(tok, sys_p, it["prompt"], enable_thinking=True) for it in items]

    # Branch 0: greedy pass@1
    sp1 = SamplingParams(temperature=0.0, max_tokens=max_tokens, n=1)
    outs1 = llm.generate(prompts, sp1)

    # Branches 1..K-1: sampled diversity
    outs_k = None
    if k_branches > 1:
        spk = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=max_tokens, n=k_branches - 1, seed=2026)
        outs_k = llm.generate(prompts, spk)

    n_p1 = n_maj = n_or = p1_eos = tot_eos = p1_toks = tot_toks = 0
    recs = []
    for idx, it in enumerate(items):
        gold = str(it.get("gold", ""))
        o0 = outs1[idx].outputs[0]
        he0 = (o0.finish_reason == "stop")
        brs: list[tuple[str, bool]] = [(o0.text, he0)]
        p1_toks += len(o0.token_ids)
        tot_toks += len(o0.token_ids)
        p1_eos += int(he0)
        tot_eos += int(he0)
        if outs_k is not None:
            for oi in outs_k[idx].outputs:
                hei = (oi.finish_reason == "stop")
                brs.append((oi.text, hei))
                tot_toks += len(oi.token_ids)
                tot_eos += int(hei)

        p1_ok = verify_fn(brs[0][0], gold)
        or_ok = any(verify_fn(t, gold) for t, _ in brs)
        win_txt, vmeta = vote_maj_k_candidates(brs, mode=mode)
        maj_ok = verify_fn(win_txt, gold)
        n_p1 += int(p1_ok)
        n_maj += int(maj_ok)
        n_or += int(or_ok)
        recs.append({"id": it["id"], "pass_at_1": bool(p1_ok), "maj_k_ok": bool(maj_ok), "oracle_pass_at_k": bool(or_ok), "vote_meta": vmeta})

    n = max(1, len(items))
    wall_s = round(time.time() - t0, 2)
    res = {
        "arm": arm_tag,
        "suite": suite_name,
        "n": len(items),
        "k_branches": k_branches,
        "max_tokens": max_tokens,
        "pass_at_1": round(n_p1 / n, 4),
        "pass_at_1_eos_rate": round(p1_eos / n, 4),
        "pass_at_1_avg_toks": round(p1_toks / n, 1),
        "maj_k_acc": round(n_maj / n, 4),
        "oracle_pass_at_k": round(n_or / n, 4),
        "eos_rate": round(tot_eos / max(1, len(items) * k_branches), 4),
        "avg_branch_toks": round(tot_toks / max(1, len(items) * k_branches), 1),
        "wall_s": wall_s,
        "records": recs,
    }
    print(
        f"[vLLM {arm_tag:14s}] {suite_name:18s} @{max_tokens}t | "
        f"p@1={res['pass_at_1']*100:5.1f}% ({n_p1}/{n}, eos={res['pass_at_1_eos_rate']*100:.0f}%, tok={res['pass_at_1_avg_toks']:.0f}) | "
        f"maj@{k_branches}={res['maj_k_acc']*100:5.1f}% ({n_maj}/{n}) | oracle={res['oracle_pass_at_k']*100:5.1f}% | {wall_s}s",
        flush=True,
    )
    return res


def _load_gpqa_diamond(n: int = 100) -> list[dict[str, Any]]:
    """Load official GPQA-Diamond (or fallback to public mirror if gated) cleanly."""
    from datasets import load_dataset
    import random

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
                    items.append({"id": f"gpqa_d_{idx:03d}", "prompt": q + "\n\nEnd with FINAL_ANSWER: <letter>.", "gold": ans_s})
                elif "Incorrect Answer 1" in row:
                    opts = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
                    rng = random.Random(202600 + idx)
                    rng.shuffle(opts)
                    gold = "ABCD"[opts.index(row["Correct Answer"])]
                    opt_s = "\n".join(f"({L}) {o}" for L, o in zip("ABCD", opts))
                    items.append({"id": f"gpqa_d_{idx:03d}", "prompt": f"{q}\n\nOptions:\n{opt_s}\n\nDerive carefully and end with FINAL_ANSWER: <letter>.", "gold": gold})
            if len(items) >= 20:
                print(f"[GPQA-Diamond] Loaded {len(items[:n])} official items from {repo}", flush=True)
                return items[:n]
        except Exception as e:
            print(f"[GPQA-Diamond] {repo} skip: {e}", flush=True)
    return []


def _eval_vllm_lcb_hidden(
    llm: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    arm_tag: str,
    max_attempts: int = 4,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    """Fast batched vLLM hidden-test LiveCodeBench Lite: pass@1 + compact-code <minsky_ret> retry (K=4)!"""
    from vllm import SamplingParams
    from minsky_crown_engine import extract_python_block, verify_lcb_official_hidden, verify_python_io_detailed
    from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS

    t0 = time.time()
    sys_p = SPECIALIST_SYSTEM_PROMPTS["E_code"]
    diags: list[list[str]] = [[] for _ in items]
    att1_txts: list[str] = [""] * len(items)
    committed: list[str] = [""] * len(items)
    passed_pub = [False] * len(items)
    att_used = [max_attempts] * len(items)

    for att in range(1, max_attempts + 1):
        active_idxs = [i for i in range(len(items)) if not passed_pub[i]]
        if not active_idxs:
            break
        prompts = []
        for i in active_idxs:
            base_u = items[i]["prompt"].rstrip() + "\n"
            if not diags[i]:
                u = base_u
            else:
                hints = "\n".join(f'<minsky_ret handle="h_{k+1}">Attempt {k+1} rolled back: {d}</minsky_ret>' for k, d in enumerate(diags[i]))
                u = base_u + "\n[Minsky Verified Rollback Hints — prior <think> evicted from KV]:\n" + hints + "\nDerive a clean, bug-free solution fixing the exact failure above."
            prompts.append(_format_chat_str(tok, sys_p, u, enable_thinking=True))

        sp = SamplingParams(temperature=(0.0 if att == 1 else 0.6), top_p=0.95, max_tokens=max_tokens, seed=2026 + att * 97)
        outs = llm.generate(prompts, sp)
        for j, i in enumerate(active_idxs):
            txt = outs[j].outputs[0].text
            if att == 1:
                att1_txts[i] = txt
            committed[i] = txt
            pub = items[i].get("public_test_cases") or items[i].get("tests") or "[]"
            ok, diag = verify_python_io_detailed(txt, pub, metadata=items[i].get("metadata"), max_tests=12)
            if ok:
                passed_pub[i] = True
                att_used[i] = att
            else:
                prev_code = extract_python_block(txt)
                if prev_code:
                    diags[i].append(f"{diag}\nPrior buggy code (think evicted):\n```python\n{prev_code[:1000]}\n```")
                else:
                    diags[i].append(f"{diag} (Prior attempt clipped before writing code — keep reasoning concise and output ```python ... ``` promptly.)")

    n_p1 = n_fin = n_pub = 0
    recs = []
    for i, it in enumerate(items):
        p1_all, _, _, _ = verify_lcb_official_hidden(att1_txts[i], it)
        fin_all, fin_pub, fin_priv, fin_diag = (p1_all, True, True, "PASS_ALL") if (att_used[i] == 1 and p1_all) else verify_lcb_official_hidden(committed[i], it)
        n_p1 += int(p1_all)
        n_fin += int(fin_all)
        n_pub += int(fin_pub)
        recs.append({"id": it["id"], "pass_at_1": bool(p1_all), "correct": bool(fin_all), "public_passed": bool(fin_pub), "private_passed": bool(fin_priv), "attempts": att_used[i], "diag": fin_diag})

    n = max(1, len(items))
    wall_s = round(time.time() - t0, 2)
    res = {
        "arm": arm_tag,
        "n": len(items),
        "max_tokens": max_tokens,
        "anti_cheat_hidden_private_graded": True,
        "pass_at_1": round(n_p1 / n, 4),
        "final_hidden_acc": round(n_fin / n, 4),
        "public_only_rate": round(n_pub / n, 4),
        "avg_attempts": round(sum(att_used) / n, 2),
        "wall_s": wall_s,
        "records": recs,
    }
    print(f"[vLLM {arm_tag:14s}] LCB_HIDDEN(n={n}) @{max_tokens}t | p@1={res['pass_at_1']*100:5.1f}% ({n_p1}/{n}) | compact_ret@{max_attempts}={res['final_hidden_acc']*100:5.1f}% ({n_fin}/{n}) | {wall_s}s", flush=True)
    return res


@app.function(
    gpu="H100",
    timeout=2400,
    image=image,
    volumes={"/vol": vol, "/hf_cache": hf_vol},
)
def run_worker(role: str) -> dict[str, Any]:
    """Run one parallel H100 evaluation worker (`stock`, `stem`, `math`, or `code_composite`)."""
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    exp, data, bt, adapt = _unpack_workspace()
    base_model = "Qwen/Qwen3.5-9B"
    b_math = json.loads((data / "E_math_bundle.json").read_text(encoding="utf-8"))
    b_code = json.loads((data / "E_code_bundle.json").read_text(encoding="utf-8"))
    b_stem = json.loads((data / "E_stem_bundle.json").read_text(encoding="utf-8"))
    comp_tasks = json.loads((bt / "composite_2specialist_eval.json").read_text(encoding="utf-8"))

    # Stratified MATH-500 (n=50)
    m500 = []
    for lv in range(1, 6):
        m500.extend([x for x in b_math["eval_suites"]["math500_all"] if int(x.get("level", 0) or 0) == lv][:10])
    lcb40 = b_code["eval_suites"]["livecodebench_lite_eval"][:40]
    stem60 = b_stem["eval_suites"]["mmlu_pro_stem_eval"][:60]
    aime24 = b_math["eval_suites"]["aime24_eval"]
    aime25 = b_math["eval_suites"]["aime25_eval"]
    gpqa = _load_gpqa_diamond(100)

    out: dict[str, Any] = {"role": role, "model": base_model, "results": {}}
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)

    llm_kw = dict(dtype="bfloat16", max_model_len=20480, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
    if role == "stock":
        llm = LLM(model=base_model, **llm_kw)
        out["results"]["mmlu_stem_8k"] = _eval_vllm_maj_k(llm, tok, "E_stem", "mmlu_stem", stem60, k_branches=6, max_tokens=8192, arm_tag="stock_9b")
        out["results"]["aime24_8k"] = _eval_vllm_maj_k(llm, tok, "E_math", "aime24", aime24, k_branches=6, max_tokens=8192, arm_tag="stock_9b")
        out["results"]["aime24_16k"] = _eval_vllm_maj_k(llm, tok, "E_math", "aime24", aime24, k_branches=6, max_tokens=16384, arm_tag="stock_9b")
        out["results"]["aime25_8k"] = _eval_vllm_maj_k(llm, tok, "E_math", "aime25", aime25, k_branches=6, max_tokens=8192, arm_tag="stock_9b")
        out["results"]["aime25_16k"] = _eval_vllm_maj_k(llm, tok, "E_math", "aime25", aime25, k_branches=6, max_tokens=16384, arm_tag="stock_9b")
        out["results"]["math500_8k"] = _eval_vllm_maj_k(llm, tok, "E_math", "math500", m500, k_branches=6, max_tokens=8192, arm_tag="stock_9b")
        if gpqa:
            out["results"]["gpqa_diamond_8k"] = _eval_vllm_maj_k(llm, tok, "E_stem", "gpqa_diamond", gpqa, k_branches=6, max_tokens=8192, arm_tag="stock_9b")
        out["results"]["lcb40_hidden_8k"] = _eval_vllm_lcb_hidden(llm, tok, lcb40, arm_tag="stock_9b", max_attempts=4, max_tokens=8192)
        # Stock composite direct
        from eval_crown_suite import _run_composite_python_stdout
        from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS
        c_prompts = [_format_chat_str(tok, SPECIALIST_SYSTEM_PROMPTS["E_code"], it["prompt"], enable_thinking=True) for it in comp_tasks]
        c_outs = llm.generate(c_prompts, SamplingParams(temperature=0.0, max_tokens=4096))
        c_ok = 0
        for it, co in zip(comp_tasks, c_outs):
            ok_r, got = _run_composite_python_stdout(co.outputs[0].text)
            c_ok += int(bool(ok_r and got and got.splitlines()[-1].strip() == str(it["gold"]).strip()))
        out["results"]["composite_2spec_stock"] = {"n": len(comp_tasks), "acc": round(c_ok / len(comp_tasks), 4), "n_ok": c_ok}

    elif role == "stem":
        m_path = _prepare_model_path(base_model, adapt / "E_stem_think", Path("/tmp/merged_stem"))
        llm = LLM(model=m_path, **llm_kw)
        out["results"]["mmlu_stem_8k"] = _eval_vllm_maj_k(llm, tok, "E_stem", "mmlu_stem", stem60, k_branches=6, max_tokens=8192, arm_tag="E_stem_think")
        out["results"]["mmlu_stem_16k"] = _eval_vllm_maj_k(llm, tok, "E_stem", "mmlu_stem", stem60, k_branches=6, max_tokens=16384, arm_tag="E_stem_think")
        if gpqa:
            out["results"]["gpqa_diamond_8k"] = _eval_vllm_maj_k(llm, tok, "E_stem", "gpqa_diamond", gpqa, k_branches=6, max_tokens=8192, arm_tag="E_stem_think")

    elif role == "math":
        m_path = _prepare_model_path(base_model, adapt / "E_math_think", Path("/tmp/merged_math"))
        llm = LLM(model=m_path, **llm_kw)
        out["results"]["aime24_8k"] = _eval_vllm_maj_k(llm, tok, "E_math", "aime24", aime24, k_branches=6, max_tokens=8192, arm_tag="E_math_think")
        out["results"]["aime24_16k"] = _eval_vllm_maj_k(llm, tok, "E_math", "aime24", aime24, k_branches=6, max_tokens=16384, arm_tag="E_math_think")
        out["results"]["aime25_8k"] = _eval_vllm_maj_k(llm, tok, "E_math", "aime25", aime25, k_branches=6, max_tokens=8192, arm_tag="E_math_think")
        out["results"]["aime25_16k"] = _eval_vllm_maj_k(llm, tok, "E_math", "aime25", aime25, k_branches=6, max_tokens=16384, arm_tag="E_math_think")
        out["results"]["math500_8k"] = _eval_vllm_maj_k(llm, tok, "E_math", "math500", m500, k_branches=6, max_tokens=8192, arm_tag="E_math_think")
        # Also produce E_math_think closed-form formulas for Composite 2-Specialist handoff!
        from minsky_crown_engine import _strip_think_for_verify
        from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS
        f_prompts = [_format_chat_str(tok, SPECIALIST_SYSTEM_PROMPTS["E_math"], it["math_subproblem"] + "\nGive the exact concise formula clearly.", enable_thinking=True) for it in comp_tasks]
        f_outs = llm.generate(f_prompts, SamplingParams(temperature=0.0, max_tokens=4096))
        out["composite_formulas"] = {it["id"]: _strip_think_for_verify(fo.outputs[0].text)[-1200:] for it, fo in zip(comp_tasks, f_outs)}

    elif role == "code":
        m_path = _prepare_model_path(base_model, adapt / "E_code_think", Path("/tmp/merged_code"))
        llm = LLM(model=m_path, **llm_kw)
        out["results"]["lcb40_hidden_8k"] = _eval_vllm_lcb_hidden(llm, tok, lcb40, arm_tag="E_code_think", max_attempts=4, max_tokens=8192)
        out["results"]["lcb40_hidden_16k"] = _eval_vllm_lcb_hidden(llm, tok, lcb40, arm_tag="E_code_think", max_attempts=4, max_tokens=16384)

    hf_vol.commit()
    rec_p = Path(f"/vol/modal_worker_{role}_receipt.json")
    rec_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.function(
    gpu="H100",
    timeout=900,
    image=image,
    volumes={"/vol": vol, "/hf_cache": hf_vol},
)
def run_composite_handoff(formulas: dict[str, str]) -> dict[str, Any]:
    """Run Stage B of Composite 2-Specialist (`E_code_think` consuming `E_math_think` <minsky_ret> formulas!)."""
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    exp, data, bt, adapt = _unpack_workspace()
    from eval_crown_suite import _run_composite_python_stdout
    from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS

    comp_tasks = json.loads((bt / "composite_2specialist_eval.json").read_text(encoding="utf-8"))
    base_model = "Qwen/Qwen3.5-9B"
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    m_path = _prepare_model_path(base_model, adapt / "E_code_think", Path("/tmp/merged_code_ho"))
    llm = LLM(model=m_path, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
    prompts = []
    for it in comp_tasks:
        u = (
            it["prompt"]
            + f'\n\n<minsky_ret from="E_math_think" handle="h_formula">\n{formulas.get(it["id"], "")}\n</minsky_ret>\n'
            + "Implement the exact formula above cleanly in O(log N) Python 3 and print ONLY the final integer."
        )
        prompts.append(_format_chat_str(tok, SPECIALIST_SYSTEM_PROMPTS["E_code"], u, enable_thinking=True))
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=4096))
    ok_n = 0
    recs = []
    for it, o in zip(comp_tasks, outs):
        ok_r, got = _run_composite_python_stdout(o.outputs[0].text)
        exact = bool(ok_r and got and got.splitlines()[-1].strip() == str(it["gold"]).strip())
        ok_n += int(exact)
        recs.append({"id": it["id"], "family": it["family"], "correct": exact, "got": got[:80], "gold": it["gold"]})
    res = {"n": len(comp_tasks), "handoff_2spec_acc": round(ok_n / len(comp_tasks), 4), "n_ok": ok_n, "records": recs}
    print(f"[vLLM COMPOSITE 2-SPEC] E_math -> <minsky_ret> -> E_code: {res['handoff_2spec_acc']*100:.1f}% ({ok_n}/{len(comp_tasks)})", flush=True)
    return res


@app.local_entrypoint()
def main():
    t0 = time.time()
    print("=== LAUNCHING 4 PARALLEL H100 vLLM CROWN WORKERS ON MODAL (gnng) ===", flush=True)
    roles = ["stock", "stem", "math", "code"]
    results_list = list(run_worker.map(roles))
    by_role = {r["role"]: r for r in results_list}

    # Finish 2-specialist composite handoff using E_math_think's formulas
    formulas = by_role["math"].get("composite_formulas", {})
    comp_ho = run_composite_handoff.remote(formulas) if formulas else {}

    combined = {
        "model": "Qwen/Qwen3.5-9B",
        "backend": "Modal 4x H100 vLLM (merged BF16 W+=BA)",
        "wall_s": round(time.time() - t0, 2),
        "stock_9b": by_role["stock"]["results"],
        "E_stem_think": by_role["stem"]["results"],
        "E_math_think": by_role["math"]["results"],
        "E_code_think": by_role["code"]["results"],
        "composite_2spec_handoff": comp_ho,
    }
    out_p = Path("/home/omen/minsky-register-research/experiments/layer2c_crown_thinking/receipts/modal_crown_9b_vllm_8k16k_receipt.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\n=== MODAL 4x H100 CROWN SCOREBOARD SAVED ({combined['wall_s']}s) -> {out_p} ===", flush=True)
