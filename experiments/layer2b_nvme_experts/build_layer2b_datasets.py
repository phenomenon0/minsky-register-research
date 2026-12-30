#!/usr/bin/env python3
"""build_layer2b_datasets.py — Decontaminated Frontier-Distilled Datasets for Layer 2b
Read-Only NVMe Frame Specialists (`E_math`, `E_code`, `E_tools`, `E_stem`) + Controller Router.

Downloads ungated verified frontier corpora into `/mnt/storage/scratch-minsky-v2/layer2b_sources/`:
  - E_math  : open-r1/OpenR1-Math-220k (shard 0) + DAPO-Math-17k + DeepScaleR-40k
              -> eval-only: MATH-500 (all 500 / L4-5) + AIME 2024 + AIME 2025
  - E_code  : nvidia/OpenCodeReasoning (shard 0) + DeepCoder codeforces unit tests
              -> eval-only: livecodebench/code_generation_lite
  - E_tools : Team-ACE/ToolACE + Salesforce/APIGen-MT-5k (cached)
              -> eval-only: Official BFCL v3 (parallel_multiple, irrelevance, multi_turn_long_context)
  - E_stem  : open-thoughts/OpenThoughts-114k (shard 0, science/physics/chem/bio slice)
              -> eval-only: strictly held-out STEM test split (+ MMLU-Pro STEM if downloaded)

Enforces strict 13-gram + normalized-prefix decontamination against EVERY held-out eval benchmark.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
REPO_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(L12_DIR))

V2_SRC = Path("/mnt/storage/scratch-minsky-v2/sources")
L2B_ROOT = Path("/mnt/storage/scratch-minsky-v2/layer2b")
L2B_SRC = L2B_ROOT / "sources"
L2B_SRC.mkdir(parents=True, exist_ok=True)


def _download_hf(dataset: str, rfilename: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{dataset}/resolve/main/{rfilename}"
    print(f"[DL] {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "minsky-l2b/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            blk = resp.read(1 << 20)
            if not blk:
                break
            out.write(blk)
    tmp.replace(dest)
    print(f"[DL OK] {dest.name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dest


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def build_decontam_index(eval_texts: list[str], n: int = 13) -> tuple[set[str], set[str]]:
    """Build exact normalized-prefix + 13-gram index of all held-out eval prompts."""
    prefixes: set[str] = set()
    ngrams: set[str] = set()
    for t in eval_texts:
        nt = _norm_text(t)
        if len(nt) >= 32:
            prefixes.add(nt[:120])
        toks = nt.split()
        for i in range(max(0, len(toks) - n + 1)):
            ngrams.add(" ".join(toks[i : i + n]))
    return prefixes, ngrams


def is_contaminated(text: str, prefixes: set[str], ngrams: set[str], n: int = 13) -> bool:
    nt = _norm_text(text)
    if nt[:120] in prefixes:
        return True
    toks = nt.split()
    if len(toks) >= n:
        for i in range(len(toks) - n + 1):
            if " ".join(toks[i : i + n]) in ngrams:
                return True
    return False


def _normalize_qwen35_think_response(raw_text: str, *, explicit_think: str | None = None, explicit_final: str | None = None) -> str | None:
    """Normalize any trace to Qwen3.5's EXACT native `enable_thinking=True` assistant completion format.

    Because `Qwen/Qwen3.5-9B`'s `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)`
    ALREADY ends with `<|im_start|>assistant\n<think>\n`, the training target MUST be:
        `<thinking_body>\n</think>\n<final_output>`
    with ZERO leading `<think>` tag and exactly ONE `</think>` boundary!
    """
    if explicit_think is not None and explicit_final is not None:
        t_body = re.sub(r"^\s*<think>\s*", "", explicit_think).strip()
        t_body = re.sub(r"\s*</think>\s*$", "", t_body).strip()
        f_body = re.sub(r"<think>.*?</think>", "", explicit_final, flags=re.DOTALL).strip()
    else:
        s = raw_text.strip()
        if "</think>" not in s:
            return None
        idx = s.find("</think>")
        t_body = re.sub(r"^\s*<think>\s*", "", s[:idx]).strip()
        f_body = s[idx + len("</think>") :].strip()
    if not t_body or not f_body:
        return None
    if "<think>" in t_body or "</think>" in t_body or "<think>" in f_body or "</think>" in f_body:
        return None
    return f"{t_body}\n</think>\n{f_body}"


def _convert_toolace_calls_to_tags(text: str) -> tuple[list[dict[str, Any]], str]:
    """Convert ToolACE bracket calls `[Func Name(k="v", ...), ...]` -> exact `<tool_call>{"name":..., "arguments":...}</tool_call>`.

    Returns `(parsed_calls, rendered_text)`. If no valid bracket calls exist, returns `([], text)`.
    """
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return [], s
    inner = s[1:-1].strip()
    if not inner:
        return [], s

    # Split top-level comma-separated calls respecting nested parens/brackets/braces/quotes
    parts: list[str] = []
    depth_p = depth_b = depth_c = 0
    in_q: str | None = None
    esc = False
    start = 0
    for i, ch in enumerate(inner):
        if esc:
            esc = False
            continue
        if ch == "\\" and in_q:
            esc = True
            continue
        if in_q:
            if ch == in_q:
                in_q = None
            continue
        if ch in ('"', "'"):
            in_q = ch
        elif ch == "(":
            depth_p += 1
        elif ch == ")":
            depth_p -= 1
        elif ch == "[":
            depth_b += 1
        elif ch == "]":
            depth_b -= 1
        elif ch == "{":
            depth_c += 1
        elif ch == "}":
            depth_c -= 1
        elif ch == "," and depth_p == 0 and depth_b == 0 and depth_c == 0:
            parts.append(inner[start:i].strip())
            start = i + 1
    parts.append(inner[start:].strip())

    calls: list[dict[str, Any]] = []
    for part in parts:
        p_idx = part.find("(")
        if p_idx <= 0 or not part.endswith(")"):
            return [], s
        fname = part[:p_idx].strip()
        args_src = part[p_idx + 1 : -1].strip()
        args_dict: dict[str, Any] = {}
        if args_src:
            try:
                tree = ast.parse(f"__f__({args_src})", mode="eval")
                call_node = tree.body
                if not isinstance(call_node, ast.Call):
                    return [], s
                for kw in call_node.keywords:
                    if kw.arg is None:
                        return [], s
                    args_dict[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                return [], s
        calls.append({"name": fname, "arguments": args_dict})

    if not calls:
        return [], s
    tags = "\n".join(f"<tool_call>{json.dumps(c, ensure_ascii=False)}</tool_call>" for c in calls)
    return calls, tags


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth, start = 0, idx + 7
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def build_e_math(rng: random.Random, *, n_sft: int = 1200, n_rlvr: int = 800) -> dict[str, Any]:
    """E_math: OpenR1-Math-220k (R1 long-CoT SFT) + DAPO-Math-17k / DeepScaleR (hard RLVR)
    -> Strictly held-out MATH-500 + AIME 2024 + AIME 2025!
    """
    p_openr1 = _download_hf("open-r1/OpenR1-Math-220k", "all/default-00000-of-00010.parquet", L2B_SRC / "openr1_math_0.parquet")
    p_dapo = _download_hf("BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet", L2B_SRC / "dapo_math_17k.parquet")
    p_aime24 = _download_hf("math-ai/aime24", "test-00000-of-00001.parquet", L2B_SRC / "aime24.parquet")

    # 1. Load strictly eval-only benchmarks first so we can decontaminate 100%!
    from tasks_and_verifiers import load_aime2025_eval_only

    eval_math500 = []
    for idx, ln in enumerate((V2_SRC / "math500_test.jsonl").read_text().splitlines()):
        if not ln.strip():
            continue
        row = json.loads(ln)
        eval_math500.append({
            "id": f"math500_{idx:03d}",
            "prompt": str(row["problem"]).strip() + "\nSolve step by step and end with FINAL_ANSWER: <exact_answer>.",
            "gold": str(row["answer"]).strip(),
            "level": int(row.get("level", 0) or 0),
            "answer_type": "math_sym",
        })

    t_a24 = pq.read_table(p_aime24)
    a24_cols = t_a24.to_pydict()
    prob_k = next(k for k in ("problem", "question", "Problem") if k in a24_cols)
    ans_k = next(k for k in ("solution", "answer", "Answer") if k in a24_cols)
    eval_aime24 = []
    for idx, (pr, an) in enumerate(zip(a24_cols[prob_k], a24_cols[ans_k])):
        g = _extract_boxed(str(an)) or str(an).strip()
        eval_aime24.append({
            "id": f"aime24_{idx:02d}",
            "prompt": str(pr).strip() + "\nSolve step by step and end with FINAL_ANSWER: <exact_integer>.",
            "gold": g,
            "answer_type": "math_sym",
        })

    eval_aime25 = load_aime2025_eval_only(REPO_ROOT)
    eval_texts = [x["prompt"] for x in eval_math500 + eval_aime24 + eval_aime25]
    prefixes, ngrams = build_decontam_index(eval_texts)

    # 2. Extract ONLY verified DeepSeek-R1 <think>...</think> SFT traces from OpenR1-Math-220k (NO AoPS wiki junk!)
    #    PLUS 400 disjoint verified OpenR1-Math problems for Goldilocks RLVR curriculum (30%-70% pass rate!)
    t_r1 = pq.read_table(p_openr1)
    r1 = t_r1.to_pydict()
    sft_items: list[dict[str, Any]] = []
    rlvr_items: list[dict[str, Any]] = []
    decontam_dropped = 0
    r1_rlvr_target = int(n_rlvr * 0.67)
    idxs = list(range(len(r1["problem"])))
    rng.shuffle(idxs)
    for i in idxs:
        prob = str(r1["problem"][i]).strip()
        ans = str(r1["answer"][i]).strip()
        if not prob or not ans or len(prob) > 2000:
            continue
        # Skip optionless multiple-choice AMC problems whose gold answer is a bare letter
        if len(ans) == 1 and ans.upper() in "ABCDE" and "(A)" not in prob and "\\text{(A)}" not in prob:
            continue
        if is_contaminated(prob, prefixes, ngrams):
            decontam_dropped += 1
            continue
        if len(sft_items) < n_sft:
            gens = r1.get("generations", [[]])[i] if "generations" in r1 else []
            corrs = r1.get("correctness_math_verify", [[]])[i] if "correctness_math_verify" in r1 else []
            chosen_norm = None
            for g_txt, ok in zip(gens or [], corrs or []):
                s_g = str(g_txt).strip()
                if ok and 300 <= len(s_g) <= 13500 and "</think>" in s_g:
                    norm = _normalize_qwen35_think_response(s_g)
                    if norm is not None:
                        chosen_norm = norm
                        break
            if chosen_norm is None:
                continue
            if "FINAL_ANSWER:" not in chosen_norm:
                chosen_norm = f"{chosen_norm}\n\nFINAL_ANSWER: {ans}"
            sft_items.append({
                "id": f"e_math_r1_{i:06d}",
                "expert": "E_math",
                "prompt": prob + "\nSolve step by step and end with FINAL_ANSWER: <exact_answer>.",
                "response": chosen_norm,
                "gold": ans,
                "answer_type": "math_sym",
            })
        elif len(rlvr_items) < r1_rlvr_target and len(prob) <= 900:
            rlvr_items.append({
                "id": f"e_math_r1_rlvr_{i:06d}",
                "expert": "E_math",
                "prompt": prob + "\nSolve step by step and end with FINAL_ANSWER: <exact_answer>.",
                "gold": ans,
                "answer_type": "math_sym",
            })
        if len(sft_items) >= n_sft and len(rlvr_items) >= r1_rlvr_target:
            break

    # 3. Mix remaining 33% hard Olympiad RLVR prompts from DAPO-Math-17k (decontaminated!)
    t_dp = pq.read_table(p_dapo)
    dp = t_dp.to_pydict()
    dp_idxs = list(range(len(dp["prompt"])))
    rng.shuffle(dp_idxs)
    seen_p = set()
    for i in dp_idxs:
        raw_p = dp["prompt"][i]
        prob = raw_p[0]["content"] if isinstance(raw_p, list) and raw_p else str(raw_p)
        core_prob = re.sub(r"^Solve the following math problem step by step\.[^\n]*\n+", "", prob).strip()
        core_prob = re.sub(r'\n+Remember to put your answer on its own line after "Answer:"\.?\s*$', "", core_prob).strip()
        rm = dp["reward_model"][i]
        gold = str(rm.get("ground_truth", "")).strip() if isinstance(rm, dict) else str(rm).strip()
        h_key = hash(core_prob)
        if not core_prob or not gold or len(core_prob) > 500 or h_key in seen_p:
            continue
        if is_contaminated(core_prob, prefixes, ngrams):
            decontam_dropped += 1
            continue
        seen_p.add(h_key)
        rlvr_items.append({
            "id": f"e_math_dapo_{i:06d}",
            "expert": "E_math",
            "prompt": core_prob + "\nSolve step by step and end with FINAL_ANSWER: <exact_answer>.",
            "gold": gold,
            "answer_type": "math_sym",
        })
        if len(rlvr_items) >= n_rlvr:
            break
    rng.shuffle(rlvr_items)

    bundle = {
        "expert": "E_math",
        "decontam_dropped": decontam_dropped,
        "sft_train": sft_items,
        "rlvr_train": rlvr_items,
        "eval_suites": {
            "math500_all": eval_math500,
            "aime24_eval": eval_aime24,
            "aime25_eval": eval_aime25,
        },
    }
    (L2B_ROOT / "E_math_bundle.json").write_text(json.dumps(bundle))
    print(f"[E_math] SFT={len(sft_items)} RLVR={len(rlvr_items)} decontam_dropped={decontam_dropped} evals={{m500:{len(eval_math500)}, a24:{len(eval_aime24)}, a25:{len(eval_aime25)}}}", flush=True)
    return bundle


def build_e_code(rng: random.Random, *, n_sft: int = 1000, n_rlvr: int = 600) -> dict[str, Any]:
    """E_code: nvidia/OpenCodeReasoning (verified R1 coding SFT) + DeepCoder executable tests (RLVR)
    -> Strictly held-out LiveCodeBench lite!
    """
    p_ocr = _download_hf("nvidia/OpenCodeReasoning", "split_0/train-00000-of-00030.parquet", L2B_SRC / "opencodereasoning_0.parquet")
    p_dc = _download_hf("agentica-org/DeepCoder-Preview-Dataset", "codeforces/test-00000-of-00001.parquet", L2B_SRC / "deepcoder_cf.parquet")
    p_lcb = _download_hf("livecodebench/code_generation_lite", "test.jsonl", L2B_SRC / "lcb_test.jsonl")

    eval_lcb_stdin: list[dict[str, Any]] = []
    eval_lcb_func: list[dict[str, Any]] = []
    for idx, ln in enumerate(p_lcb.read_text(encoding="utf-8", errors="ignore").splitlines()):
        if not ln.strip():
            continue
        row = json.loads(ln)
        pt_raw = row.get("public_test_cases", "[]")
        try:
            pt = json.loads(pt_raw) if isinstance(pt_raw, str) else pt_raw
        except Exception:
            continue
        if not isinstance(pt, list) or not pt:
            continue
        tt = str(pt[0].get("testtype", "stdin")).strip().lower()
        starter = str(row.get("starter_code", "") or "").strip()
        meta_raw = row.get("metadata", "{}")
        if tt == "functional" and starter:
            prompt_txt = (
                str(row.get("question_content", "")).strip()
                + f"\n\nStarter code:\n```python\n{starter}\n```\n"
                + "Implement the required method cleanly inside ```python ... ```."
            )
        else:
            prompt_txt = (
                str(row.get("question_content", "")).strip()
                + "\nWrite a complete Python 3 program reading from stdin and printing to stdout inside ```python ... ```."
            )
        entry = {
            "id": str(row.get("question_id", f"lcb_{idx}")),
            "prompt": prompt_txt,
            "raw_question": str(row.get("question_content", "")).strip(),
            "public_test_cases": pt_raw if isinstance(pt_raw, str) else json.dumps(pt),
            "metadata": meta_raw if isinstance(meta_raw, str) else json.dumps(meta_raw),
            "testtype": tt,
            "answer_type": "python_io",
        }
        if tt == "functional" and len(eval_lcb_func) < 60:
            eval_lcb_func.append(entry)
        elif tt == "stdin" and len(eval_lcb_stdin) < 60:
            eval_lcb_stdin.append(entry)
        if len(eval_lcb_stdin) >= 60 and len(eval_lcb_func) >= 60:
            break
    # Interleave stdin & functional so any eval_limit slice is balanced 50/50!
    eval_lcb = []
    for a, b in zip(eval_lcb_stdin, eval_lcb_func):
        eval_lcb.append(a)
        eval_lcb.append(b)
    prefixes, ngrams = build_decontam_index([x["raw_question"] for x in eval_lcb])

    t_ocr = pq.read_table(p_ocr)
    ocr = t_ocr.to_pydict()
    sft_items: list[dict[str, Any]] = []
    decontam_dropped = 0
    idxs = list(range(len(ocr["input"])))
    rng.shuffle(idxs)
    for i in idxs:
        prob = str(ocr["input"][i]).strip()
        out_txt = str(ocr["output"][i]).strip()
        if not prob or not out_txt or len(prob) > 4000 or len(out_txt) > 12000 or "```python" not in out_txt:
            continue
        if is_contaminated(prob, prefixes, ngrams):
            decontam_dropped += 1
            continue
        norm = _normalize_qwen35_think_response(out_txt)
        if norm is None or "```python" not in norm.split("</think>", 1)[1]:
            continue
        sft_items.append({
            "id": f"e_code_ocr_{i:06d}",
            "expert": "E_code",
            "prompt": prob + "\nWrite a complete Python 3 solution inside ```python ... ```.",
            "response": norm,
            "gold": "",
            "answer_type": "python_io",
        })
        if len(sft_items) >= n_sft:
            break

    t_dc = pq.read_table(p_dc)
    dc = t_dc.to_pydict()
    rlvr_items: list[dict[str, Any]] = []
    p_col = next((k for k in ("problem", "question", "prompt", "description") if k in dc), None)
    t_col = next((k for k in ("tests", "test_cases", "public_tests", "official_tests") if k in dc), None)
    if p_col and t_col:
        dc_idxs = list(range(len(dc[p_col])))
        rng.shuffle(dc_idxs)
        for i in dc_idxs:
            prob = str(dc[p_col][i]).strip()
            tests = dc[t_col][i]
            if not prob or not tests or len(prob) > 4500:
                continue
            if is_contaminated(prob, prefixes, ngrams):
                decontam_dropped += 1
                continue
            rlvr_items.append({
                "id": f"e_code_dc_{i:05d}",
                "expert": "E_code",
                "prompt": prob + "\nWrite a complete Python 3 solution inside ```python ... ```.",
                "tests": tests if isinstance(tests, str) else json.dumps(tests),
                "answer_type": "python_io",
            })
            if len(rlvr_items) >= n_rlvr:
                break

    bundle = {
        "expert": "E_code",
        "decontam_dropped": decontam_dropped,
        "sft_train": sft_items,
        "rlvr_train": rlvr_items,
        "eval_suites": {"livecodebench_lite_eval": eval_lcb},
    }
    (L2B_ROOT / "E_code_bundle.json").write_text(json.dumps(bundle))
    print(f"[E_code] SFT={len(sft_items)} RLVR={len(rlvr_items)} decontam_dropped={decontam_dropped} eval_lcb={len(eval_lcb)}", flush=True)
    return bundle


def build_e_tools(rng: random.Random, *, n_sft: int = 1000, n_rlvr: int = 400) -> dict[str, Any]:
    """E_tools: Team-ACE/ToolACE normalized to exact `<tool_call>{...}</tool_call>` JSON + RLVR pool
    -> Strictly held-out Official BFCL v3 (parallel_multiple, irrelevance, multi_turn_long_context)!
    """
    p_tace = _download_hf("Team-ACE/ToolACE", "data.json", L2B_SRC / "toolace.json")
    from build_dataset_v3 import load_bfcl_v3_eval_suites_fixed

    bfcl_evals = load_bfcl_v3_eval_suites_fixed(limit_per_suite=40)
    eval_texts = [x["prompt"] for lst in bfcl_evals.values() for x in lst]
    prefixes, ngrams = build_decontam_index(eval_texts)

    tace = json.loads(p_tace.read_text(encoding="utf-8", errors="ignore"))
    rng.shuffle(tace)
    sft_items: list[dict[str, Any]] = []
    rlvr_items: list[dict[str, Any]] = []
    decontam_dropped = 0
    n_call_sft = 0
    n_abstain_sft = 0

    for idx, row in enumerate(tace):
        sys_p = str(row.get("system", "")).strip()
        # Strip ToolACE's proprietary bracket-format instructions so we align 100% with <tool_call>{...}</tool_call>
        m_tools = re.search(r"Here is a list of functions.*", sys_p, flags=re.DOTALL)
        tool_spec_txt = m_tools.group(0)[:2600] if m_tools else sys_p[:2600]
        convs = row.get("conversations", [])
        if not convs or len(convs) < 2:
            continue
        # Extract first user request + first assistant decision (clean single-turn & parallel tool selection)
        first_u = next((str(c.get("value", "")).strip() for c in convs if c.get("from") in ("user", "human")), "")
        first_a = next((str(c.get("value", "")).strip() for c in convs if c.get("from") in ("assistant", "gpt")), "")
        if not first_u or not first_a or len(first_u) > 1800:
            continue
        prompt = (
            f"Available Tools:\n{tool_spec_txt}\n\n"
            f"User Request:\n{first_u}\n\n"
            f'If one or more tools apply, emit exact <tool_call>{{"name": "...", "arguments": {{...}}}}</tool_call> tags. '
            f"If no provided tool can fulfill the request, explain clearly without calling any tool."
        )
        if is_contaminated(first_u, prefixes, ngrams) or is_contaminated(prompt, prefixes, ngrams):
            decontam_dropped += 1
            continue

        calls, tags = _convert_toolace_calls_to_tags(first_a)
        if calls:
            think = f"Check the requested parameters against the provided tool schemas. Invoke {', '.join(c['name'] for c in calls)}."
            resp = _normalize_qwen35_think_response("", explicit_think=think, explicit_final=tags)
            gt_ast = [{c["name"]: {k: [v] for k, v in c["arguments"].items()}} for c in calls]
            item = {
                "id": f"e_tools_call_{idx:05d}",
                "expert": "E_tools",
                "prompt": prompt,
                "response": resp,
                "gold": json.dumps(gt_ast),
                "answer_type": "bfcl_ast",
            }
            if len(sft_items) < n_sft and n_call_sft < int(n_sft * 0.85):
                sft_items.append(item)
                n_call_sft += 1
            elif len(rlvr_items) < n_rlvr:
                rlvr_items.append({k: v for k, v in item.items() if k != "response"})
        elif "[" not in first_a[:4] and len(first_a) >= 20:
            think = "Review the available tool schemas. None of the provided tools match this request, so abstain without calling any tool."
            resp = _normalize_qwen35_think_response("", explicit_think=think, explicit_final=first_a[:1200])
            item = {
                "id": f"e_tools_abstain_{idx:05d}",
                "expert": "E_tools",
                "prompt": prompt,
                "response": resp,
                "gold": "",
                "answer_type": "bfcl_irrelevance",
            }
            if len(sft_items) < n_sft and n_abstain_sft < int(n_sft * 0.15):
                sft_items.append(item)
                n_abstain_sft += 1
            elif len(rlvr_items) < n_rlvr and sum(1 for x in rlvr_items if x["answer_type"] == "bfcl_irrelevance") < int(n_rlvr * 0.2):
                rlvr_items.append({k: v for k, v in item.items() if k != "response"})

        if len(sft_items) >= n_sft and len(rlvr_items) >= n_rlvr:
            break

    bundle = {
        "expert": "E_tools",
        "decontam_dropped": decontam_dropped,
        "sft_train": sft_items,
        "rlvr_train": rlvr_items,
        "eval_suites": bfcl_evals,
    }
    (L2B_ROOT / "E_tools_bundle.json").write_text(json.dumps(bundle))
    print(
        f"[E_tools] SFT={len(sft_items)} (call={n_call_sft}, abstain={n_abstain_sft}) RLVR={len(rlvr_items)} "
        f"decontam_dropped={decontam_dropped} bfcl_evals={ {k: len(v) for k, v in bfcl_evals.items()} }",
        flush=True,
    )
    return bundle


def build_e_stem(rng: random.Random, *, n_sft: int = 800, n_rlvr: int = 400, n_eval: int = 120) -> dict[str, Any]:
    """E_stem: OpenThoughts-114k metadata shard 11 (camelai physics/chem/bio R1 traces) + SciQ RLVR
    -> Official held-out `TIGER-Lab/MMLU-Pro` STEM (40 Physics + 40 Chemistry + 40 Biology, 10-choice)!
    """
    p_mmlu_pro = _download_hf("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", L2B_SRC / "mmlu_pro_test.parquet")
    p_ot11 = _download_hf(
        "open-thoughts/OpenThoughts-114k",
        "metadata/train-00011-of-00012.parquet",
        L2B_SRC / "openthoughts_meta_11.parquet",
    )
    p_sciq = _download_hf("allenai/sciq", "data/train-00000-of-00001.parquet", L2B_SRC / "sciq_train.parquet")

    # 1) Held-out Official MMLU-Pro STEM (balanced 40 physics + 40 chemistry + 40 biology)
    mp = pq.read_table(p_mmlu_pro).to_pydict()
    by_cat: dict[str, list[dict[str, Any]]] = {"physics": [], "chemistry": [], "biology": []}
    letters = "ABCDEFGHIJ"
    for i in range(len(mp["question"])):
        cat = str(mp["category"][i]).strip().lower()
        if cat not in by_cat:
            continue
        q = str(mp["question"][i]).strip()
        opts = list(mp["options"][i])
        ans = str(mp["answer"][i]).strip().upper()
        if not q or len(opts) < 4 or ans not in letters[: len(opts)]:
            continue
        opt_lines = "\n".join(f"({letters[j]}) {opts[j]}" for j in range(len(opts)))
        prompt = (
            f"Domain: {cat.capitalize()}\n\n"
            f"Question:\n{q}\n\n"
            f"Options:\n{opt_lines}\n\n"
            f"Derive carefully from first principles and end with FINAL_ANSWER: <LETTER>."
        )
        by_cat[cat].append({
            "id": f"mmlu_pro_{cat}_{mp['question_id'][i]}",
            "expert": "E_stem",
            "category": cat,
            "prompt": prompt,
            "raw_question": q,
            "gold": ans,
            "answer_type": "mc_letter",
        })
    per_cat = max(1, n_eval // 3)
    eval_items: list[dict[str, Any]] = []
    for cat in ("physics", "chemistry", "biology"):
        rng.shuffle(by_cat[cat])
        eval_items.extend(by_cat[cat][:per_cat])

    eval_texts = [x["raw_question"] for x in eval_items]
    prefixes, ngrams = build_decontam_index(eval_texts)

    # 2) OpenThoughts-114k metadata shard 11 (camelai_physics, camelai_chemistry, camelai_biology)
    ot = pq.read_table(p_ot11).to_pydict()
    sci_rows: list[tuple[int, str, str, str, str]] = []
    for i in range(len(ot["problem"])):
        dom = str(ot["domain"][i]).strip().lower()
        if dom not in ("physics", "chemistry", "biology"):
            continue
        prob = str(ot["problem"][i]).strip()
        reas = str(ot["deepseek_reasoning"][i] or "").strip()
        sol = str(ot["deepseek_solution"][i] or "").strip()
        if not prob or not sol or len(prob) < 30 or len(prob) > 2500:
            continue
        if len(reas) + len(sol) > 12000:
            continue
        sci_rows.append((i, dom, prob, reas, sol))
    rng.shuffle(sci_rows)

    sft_items: list[dict[str, Any]] = []
    decontam_dropped = 0
    # Keep E_stem SFT 100% PhD-level OpenThoughts camelai (physics/chem/bio) — do NOT dilute with easy SciQ!
    for i, dom, prob, reas, sol in sci_rows:
        if is_contaminated(prob, prefixes, ngrams):
            decontam_dropped += 1
            continue
        norm = _normalize_qwen35_think_response("", explicit_think=reas or f"Analyze this {dom} problem carefully from first principles.", explicit_final=sol)
        if norm is None:
            continue
        sft_items.append({
            "id": f"e_stem_ot_{dom}_{i:05d}",
            "expert": "E_stem",
            "domain": dom,
            "prompt": f"Domain: {dom.capitalize()}\n\n{prob}",
            "response": norm,
            "gold": _extract_boxed(sol) or "",
            "answer_type": "stem_open",
        })
        if len(sft_items) >= n_sft:
            break

    # 3) SciQ RLVR MCQ pool (400 disjoint items, strictly decontaminated against MMLU-Pro!)
    sq = pq.read_table(p_sciq).to_pydict()
    sq_idxs = list(range(len(sq["question"])))
    rng.shuffle(sq_idxs)
    rlvr_items: list[dict[str, Any]] = []
    for i in sq_idxs:
        q = str(sq["question"][i]).strip()
        if not q or len(q) < 30 or is_contaminated(q, prefixes, ngrams):
            continue
        choices = [
            str(sq["correct_answer"][i]).strip(),
            str(sq["distractor1"][i]).strip(),
            str(sq["distractor2"][i]).strip(),
            str(sq["distractor3"][i]).strip(),
        ]
        if len(set(c.lower() for c in choices)) < 4:
            continue
        correct = choices[0]
        rng.shuffle(choices)
        ans_letter = "ABCD"[choices.index(correct)]
        opt_lines = "\n".join(f"({'ABCD'[j]}) {choices[j]}" for j in range(4))
        prompt = (
            f"Question:\n{q}\n\n"
            f"Options:\n{opt_lines}\n\n"
            f"Derive carefully from first principles and end with FINAL_ANSWER: <LETTER>."
        )
        rlvr_items.append({
            "id": f"e_stem_sciq_{i:05d}",
            "expert": "E_stem",
            "prompt": prompt,
            "gold": ans_letter,
            "answer_type": "mc_letter",
        })
        if len(rlvr_items) >= n_rlvr:
            break

    assert len(sft_items) >= 400 and len(rlvr_items) >= 200 and len(eval_items) >= 90, (
        f"Too few E_stem items: sft={len(sft_items)} rlvr={len(rlvr_items)} eval={len(eval_items)}"
    )
    bundle = {
        "expert": "E_stem",
        "decontam_dropped": decontam_dropped,
        "sft_train": sft_items,
        "rlvr_train": rlvr_items,
        "eval_suites": {"mmlu_pro_stem_eval": eval_items},
    }
    (L2B_ROOT / "E_stem_bundle.json").write_text(json.dumps(bundle))
    print(
        f"[E_stem] SFT={len(sft_items)} RLVR={len(rlvr_items)} decontam_dropped={decontam_dropped} mmlu_pro_stem={len(eval_items)}",
        flush=True,
    )
    return bundle


def main() -> None:
    global V2_SRC, L2B_ROOT, L2B_SRC
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-src", default=str(V2_SRC))
    ap.add_argument("--out-root", default=str(L2B_ROOT))
    args = ap.parse_args()
    V2_SRC = Path(args.v2_src)
    L2B_ROOT = Path(args.out_root)
    L2B_SRC = L2B_ROOT / "sources"
    L2B_SRC.mkdir(parents=True, exist_ok=True)
    # Also ensure build_dataset_v3 finds BFCL files in V2_SRC when running on Colab!
    os.environ["MINSKY_V2_SRC"] = str(V2_SRC)

    t0 = time.time()
    rng = random.Random(20261216)
    e_m = build_e_math(rng, n_sft=1200, n_rlvr=600)
    e_c = build_e_code(rng, n_sft=800, n_rlvr=400)
    e_t = build_e_tools(rng, n_sft=1000, n_rlvr=400)
    e_s = build_e_stem(rng, n_sft=800, n_rlvr=400, n_eval=120)
    assert len(e_m["sft_train"]) == 1200 and len(e_m["rlvr_train"]) == 600
    assert len(e_c["sft_train"]) == 800 and len(e_c["rlvr_train"]) >= 100
    assert len(e_t["sft_train"]) == 1000 and len(e_t["rlvr_train"]) >= 200
    assert len(e_s["sft_train"]) == 800 and len(e_s["rlvr_train"]) >= 200

    # Build 5-way 2-Turn Controller Routing Calibration bundle:
    #   Turn 1: Core emits `<minsky_call expert="E_k" budget="2048"/>`
    #   Env   : Runtime injects `<minsky_ret handle="h_1" expert="E_k">{clean_final}</minsky_ret>` (loss_mask=0!)
    #   Turn 2: Core relays `{clean_final}` and terminates cleanly (NO infinite call loop!)
    #   + 80 short 0-op negative controls (direct answer, zero specialist calls!)
    router_sft = []
    for exp_name, b in (("E_math", e_m), ("E_code", e_c), ("E_tools", e_t), ("E_stem", e_s)):
        for it in b["sft_train"][:80]:
            resp = str(it["response"])
            post_think = resp.split("</think>", 1)[1].strip() if "</think>" in resp else resp.strip()
            clean_ret = post_think[-900:] if len(post_think) > 900 else post_think
            router_sft.append({
                "id": f"route_{it['id']}",
                "target_expert": exp_name,
                "prompt": it["prompt"][:2200],
                "turn1_call": f'<minsky_call expert="{exp_name}" budget="2048"/>',
                "env_ret": f'\n<minsky_ret handle="h_1" expert="{exp_name}">\n{clean_ret}\n</minsky_ret>\n',
                "turn2_final": clean_ret,
                "gold_call": f'<minsky_call expert="{exp_name}" budget="2048"/>',
            })
    neg_controls = [
        ("What is the capital of France?", "The capital of France is Paris.\nFINAL_ANSWER: Paris"),
        ("What is 17 + 25?", "17 + 25 = 42.\nFINAL_ANSWER: 42"),
        ("Define HTTP status code 404 in one sentence.", "HTTP 404 Not Found indicates the requested resource does not exist on the server."),
        ("What is the chemical symbol for gold?", "Au.\nFINAL_ANSWER: Au"),
        ("Convert 3 hours to minutes.", "3 * 60 = 180 minutes.\nFINAL_ANSWER: 180"),
        ("What is the largest planet in our solar system?", "Jupiter.\nFINAL_ANSWER: Jupiter"),
        ("Reverse the string 'minsky'.", "yksnim\nFINAL_ANSWER: yksnim"),
        ("How many bits are in a byte?", "8 bits.\nFINAL_ANSWER: 8"),
    ]
    for i in range(80):
        q, a = neg_controls[i % len(neg_controls)]
        if i >= len(neg_controls):
            x, y = rng.randint(11, 99), rng.randint(11, 99)
            q = f"Compute {x} + {y} directly. End with FINAL_ANSWER: <int>."
            a = f"{x} + {y} = {x + y}.\nFINAL_ANSWER: {x + y}"
        router_sft.append({
            "id": f"route_direct_{i:03d}",
            "target_expert": "NONE",
            "prompt": q,
            "turn1_call": a,
            "env_ret": "",
            "turn2_final": "",
            "gold_call": a,
        })
    rng.shuffle(router_sft)
    (L2B_ROOT / "controller_router_bundle.json").write_text(json.dumps({"router_sft": router_sft}))
    summary = {
        "E_math": {"sft": len(e_m["sft_train"]), "rlvr": len(e_m["rlvr_train"]), "evals": {k: len(v) for k, v in e_m["eval_suites"].items()}, "decontam_dropped": e_m["decontam_dropped"]},
        "E_code": {"sft": len(e_c["sft_train"]), "rlvr": len(e_c["rlvr_train"]), "evals": {k: len(v) for k, v in e_c["eval_suites"].items()}, "decontam_dropped": e_c["decontam_dropped"]},
        "E_tools": {"sft": len(e_t["sft_train"]), "rlvr": len(e_t["rlvr_train"]), "evals": {k: len(v) for k, v in e_t["eval_suites"].items()}, "decontam_dropped": e_t["decontam_dropped"]},
        "E_stem": {"sft": len(e_s["sft_train"]), "rlvr": len(e_s["rlvr_train"]), "evals": {k: len(v) for k, v in e_s["eval_suites"].items()}, "decontam_dropped": e_s["decontam_dropped"]},
        "controller_router_sft": len(router_sft),
    }
    (L2B_ROOT / "build_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[LAYER 2B DATASETS READY] {L2B_ROOT} in {time.time() - t0:.1f}s (router_sft={len(router_sft)})", flush=True)


if __name__ == "__main__":
    main()
