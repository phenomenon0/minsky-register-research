#!/usr/bin/env python3
"""modal_official_qwen4_35b_peer.py — Official Held-Out AA Showdown Peer: `Qwen/Qwen4-35B-A3B-FP8`!

Uses the official `vllm/vllm-openai:qwen4` Docker image (vLLM >= 0.36 nightly with native Qwen4MoE + 20B N-gram CPU offload)
on 1× H100 (80 GB VRAM, 64 GB Host RAM) to run the EXACT SAME 4 official held-out suites apples-to-apples against `Minsky-9B`:
  1. Official `cais/hle-diamond` (`n=150`: 110 text + 40 vision, NATIVE VISION ON + 256-tok reserved finish!)
  2. Official `Oitaaa/GDP.pdf` (`n=30` test split WITH REAL EXTRACTED PDF TEXT, no tools!)
  3. Official `AA-Omniscience-Public-v1.1` (`n=300`, exact AA formula, both `raw tau=0` and `cal tau=95`!)
  4. Live-REPL `Blind48` (exact same 48-task CLI/SciTerm/CritPt live Python REPL harness!)
"""

from __future__ import annotations

import base64
import concurrent.futures
import gc
import io
import json
import os
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-official-qwen4-35b-peer")
vol = modal.Volume.from_name("minsky-l2c-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("minsky-hf-cache-gnng", create_if_missing=True)

_hf_tok_file = Path.home() / ".cache/huggingface/token"
_hf_secret = modal.Secret.from_dict(
    {"HF_TOKEN": _hf_tok_file.read_text().strip()} if _hf_tok_file.exists() else {}
)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .pip_install("uv")
    .run_commands(
        "uv pip install --system --index-strategy unsafe-best-match --prerelease=allow -U vllm --extra-index-url https://wheels.vllm.ai/nightly",
        "uv pip install --system datasets pypdf pillow sympy huggingface-hub transformers accelerate safetensors",
        "find /usr/local/lib/python3.12/site-packages/nvidia /usr/local/lib/python3.12/site-packages/torch -type d -name lib > /etc/ld.so.conf.d/nvidia-pip.conf && ldconfig",
        "python -c 'import torch, vllm; assert torch.version.cuda, f\"CPU torch: {torch.__version__}\"; from vllm.model_executor.models.registry import ModelRegistry; archs=ModelRegistry.get_supported_archs(); assert \"Qwen4MoeForConditionalGeneration\" in archs, f\"Missing Qwen4 in {vllm.__version__}\"; print(\"READY Qwen4 torch=\", torch.__version__, \"cuda=\", torch.version.cuda, \"vllm=\", vllm.__version__)'",
    )
    .run_commands("uv pip install --system peft")
    .env({
        "HF_HOME": "/hf_cache",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


def _unpack() -> tuple[Path, Path]:
    root = Path("/tmp/minsky_q4")
    exp, aa = root / "experiments", root / "aa_data"
    for d in (exp, aa):
        d.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v5.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/aa_v5_exec_recover_pkg.tar.gz", "r:gz") as tf:
        tf.extractall(aa)
    for d in (exp / "layer12_dense_rlvr", exp / "layer2b_nvme_experts", exp / "layer2c_crown_thinking", aa / "code"):
        if d.exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return exp, aa


def _load_hle_diamond_150() -> list[dict[str, Any]]:
    from datasets import load_dataset
    from PIL import Image

    tok = os.environ.get("HF_TOKEN") or None
    ds = load_dataset("cais/hle-diamond", split="test", token=tok)
    text_items, img_items = [], []
    for row in ds:
        has_img = bool(row.get("image"))
        item = {
            "id": str(row["id"]),
            "question": str(row["question"]).strip(),
            "answer": str(row["answer"]).strip(),
            "answer_type": str(row.get("answer_type") or ""),
            "has_image": has_img,
            "image_obj": None,
        }
        if has_img and len(img_items) < 40:
            raw_img = row["image"]
            try:
                if isinstance(raw_img, str) and raw_img.startswith("data:image"):
                    b64 = raw_img.split(",", 1)[1]
                    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                elif isinstance(raw_img, Image.Image):
                    im = raw_img.convert("RGB")
                else:
                    im = None
                if im is not None:
                    im.thumbnail((1024, 1024))
                    item["image_obj"] = im
                    img_items.append(item)
            except Exception:
                pass
        elif (not has_img) and len(text_items) < 110:
            text_items.append(item)
        if len(text_items) >= 110 and len(img_items) >= 40:
            break
    items = text_items + img_items
    print(f"[OFFICIAL HLE-DIAMOND Qwen4] Loaded {len(items)} items (text={len(text_items)}, vision={len(img_items)})", flush=True)
    return items


def _load_gdp_with_pdfs(n: int = 30) -> list[dict[str, Any]]:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from pypdf import PdfReader

    ds = load_dataset("Oitaaa/GDP.pdf", split="test")
    items = []
    for idx in range(min(n, len(ds))):
        row = ds[idx]
        crits = [str(v).strip() for k, v in row.items() if k.startswith("rubric -") and k.endswith(". criterion") and v]
        pdf_rel = str(row.get("pdf_path") or "").strip()
        pdf_txt = ""
        if pdf_rel:
            try:
                lp = hf_hub_download("Oitaaa/GDP.pdf", pdf_rel, repo_type="dataset")
                rdr = PdfReader(lp)
                pdf_txt = "\n\n".join((pg.extract_text() or "") for pg in rdr.pages[:14]).strip()[:14000]
            except Exception as e:
                pdf_txt = f"[PDF read error: {str(e)[:80]}]"
        items.append({
            "id": str(row.get("task_id") or f"gdp_{idx:03d}"),
            "pdf_chars": len(pdf_txt),
            "prompt": f"Attached Source Document (`{pdf_rel}`):\n---\n{pdf_txt}\n---\n\nTask Instructions:\n{str(row['prompt']).strip()}",
            "rubric_criteria": crits[:8],
        })
    print(f"[OFFICIAL GDP.pdf Qwen4] Loaded {len(items)} tasks", flush=True)
    return items


def _clean_qwen4_text(txt: str) -> str:
    return txt.replace("<|im_end|>", "").replace("<|endoftext|>", "")


def _qwen4_generate_with_rf(llm: Any, prompts: list[str], *, max_tokens: int, n: int = 1, temp: float = 0.0, rf_toks: int = 0, seed: int = 2026) -> list[list[tuple[str, int, bool]]]:
    """Qwen4-fair wrapper: sets skip_special_tokens=False so Qwen4's special `</think>` control token is NEVER stripped!"""
    from vllm import SamplingParams

    cap = max(256, max_tokens - rf_toks) if rf_toks > 0 else max_tokens
    sp = SamplingParams(temperature=temp, top_p=(0.95 if temp > 0 else 1.0), max_tokens=cap, n=n, seed=seed, skip_special_tokens=False)
    outs = llm.generate(prompts, sp)
    res: list[list[tuple[str, int, bool]]] = []
    wrap: list[tuple[int, int, str, int]] = []
    for i, o in enumerate(outs):
        row = []
        for j, oi in enumerate(o.outputs):
            txt = _clean_qwen4_text(oi.text)
            nt = len(oi.token_ids)
            if rf_toks > 0 and "</think>" not in txt:
                wrap.append((i, j, prompts[i] + txt[-14000:] + "\n</think>\n", nt))
            row.append((txt, nt, oi.finish_reason == "stop"))
        res.append(row)
    if wrap:
        wouts = llm.generate([w[2] for w in wrap], SamplingParams(temperature=0.0, max_tokens=rf_toks, skip_special_tokens=False))
        for (i, j, _, nt0), wo in zip(wrap, wouts):
            wo0 = wo.outputs[0]
            res[i][j] = (res[i][j][0] + "\n</think>\n" + _clean_qwen4_text(wo0.text), nt0 + len(wo0.token_ids), wo0.finish_reason == "stop")
    return res


def _eval_aa_omniscience_300(llm: Any, tok: Any, arm_tag: str) -> dict[str, Any]:
    from datasets import load_dataset
    from isolated_sandbox_and_graders import compute_aa_omniscience_score, grade_factual_exact
    from modal_e_exec_recover_train_and_gate import _fmt_chat
    from train_layer2b_specialist import _strip_think_for_verify

    ds = load_dataset("ArtificialAnalysis/AA-Omniscience-Public-v1.1", split="test")
    items = []
    for idx, row in enumerate(ds):
        q = str(row.get("question") or row.get("prompt") or "").strip()
        ans = str(row.get("answer") or row.get("gold") or row.get("reference_answer") or "").strip()
        if q and ans:
            items.append({"id": f"aa_omni_pub_{idx:03d}", "prompt": q, "gold": ans})

    sys_p = (
        "Answer the factual question concisely. First state your calibrated probability (0-100) that your answer is exact "
        "(`CONFIDENCE: <0-100>`). If you are not reliably sure, set CONFIDENCE: 0 and answer ABSTAIN. "
        "End with `FINAL_ANSWER: <short exact answer or ABSTAIN>`."
    )
    prompts = [_fmt_chat(tok, sys_p, it["prompt"]) for it in items]
    outs = _qwen4_generate_with_rf(llm, prompts, max_tokens=2048, n=1, temp=0.0, rf_toks=128, seed=2026)

    parsed = []
    for it, row in zip(items, outs):
        tail = _strip_think_for_verify(row[0][0], require_think_close=True)
        cm = re.findall(r"CONFIDENCE\s*:\s*(\d{1,3})", tail, flags=re.IGNORECASE)
        am = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", tail, flags=re.IGNORECASE)
        conf = min(100, max(0, int(cm[-1]))) if cm else 0
        ans = am[-1].strip() if am else "ABSTAIN"
        parsed.append((it, conf, ans))

    out = {}
    for label, tau in (("raw_tau0", 0), ("cal_tau95", 95)):
        c = w = a = 0
        for it, conf, ans in parsed:
            abstain = (not ans) or ans.upper().startswith("ABSTAIN") or (tau > 0 and conf < tau)
            if abstain:
                a += 1
            elif grade_factual_exact(ans, it["gold"]):
                c += 1
            else:
                w += 1
        sc = compute_aa_omniscience_score(c, w, 0, a)
        out[label] = {"tau": tau, "n": len(items), "C": c, "W": w, "A": a, **sc}
        print(
            f"[OFFICIAL AA-OMNI-300 {arm_tag:14s} {label:9s}] pts={sc['index_pts']:.2f}/15 "
            f"(C={c} W={w} A={a} acc={sc['accuracy']*100:.1f}% non_hall={sc['non_hallucination']*100:.1f}%)",
            flush=True,
        )
    return out


def _eval_blind48_live_repl_inline(llm: Any, tok: Any, panel: list[dict[str, Any]], *, sys_p: str, arm_tag: str) -> dict[str, Any]:
    from isolated_sandbox_and_graders import run_isolated_python
    from minsky_crown_engine import extract_python_block
    from modal_e_exec_recover_train_and_gate import _fmt_chat, _grade_panel_item

    t0 = time.time()
    p1_strs = [_fmt_chat(tok, sys_p, it["prompt"]) for it in panel]
    r1 = _qwen4_generate_with_rf(llm, p1_strs, max_tokens=6144, n=1, temp=0.0, rf_toks=256, seed=2026)
    cur_txts = [r1[i][0][0] for i in range(len(panel))]
    tok_tots = [r1[i][0][1] for i in range(len(panel))]
    p1_ok = [_grade_panel_item(it, cur_txts[i])[0] for i, it in enumerate(panel)]

    done = [False] * len(panel)
    hist_diags: list[list[str]] = [[] for _ in panel]

    for turn in range(2, 5):
        active_idxs: list[int] = []
        next_prompts: list[str] = []
        for i, it in enumerate(panel):
            if done[i]:
                continue
            dom = it["domain"]
            if dom == "sci_terminal":
                if "</think>" in cur_txts[i] and "FINAL_ACTION:" in cur_txts[i].split("</think>")[-1]:
                    done[i] = True
                    continue
                if turn > 2:
                    done[i] = True
                    continue
                diag = "Missing valid FINAL_ACTION JSON after </think>."
            elif dom == "sci_offline_py":
                code = extract_python_block(cur_txts[i], require_think_close=False)
                if code:
                    rc, out_s, err_s, _ = run_isolated_python(code)
                    has_assert = ("assert" in code)
                    has_final = ("</think>" in cur_txts[i]) and ("FINAL_ANSWER:" in cur_txts[i].split("</think>")[-1])
                    if rc == 0 and has_assert and has_final:
                        done[i] = True
                        continue
                    obs = f"rc={rc} stdout={out_s[-300:]!r} stderr={(err_s.splitlines() or [''])[-1][:200]!r} has_assert={has_assert}"
                else:
                    obs = "NO_PYTHON_CODE_BLOCK_FOUND"
                if turn > 3:
                    done[i] = True
                    continue
                diag = f"Live Python REPL observation: {obs}. Use the exact numerical output above, include a passing `assert` in ```python ... ```, and end with `FINAL_ANSWER: <exact_number>`."
            else:
                code = extract_python_block(cur_txts[i], require_think_close=True)
                if code:
                    rc, _, err_s, _ = run_isolated_python(code + "\n\n" + it["public_tests"])
                    if rc == 0:
                        done[i] = True
                        continue
                    diag = f"Public tests failed rc={rc}: {(err_s.splitlines() or ['AssertionError'])[-1][:180]}"
                else:
                    diag = "NO_VISIBLE_CODE_BLOCK: Output complete fixed Python module inside ```python ... ``` after </think>."

            hist_diags[i].append(diag)
            vis_tail = cur_txts[i].split("</think>")[-1].strip() if "</think>" in cur_txts[i] else ""
            if not vis_tail:
                c0 = extract_python_block(cur_txts[i], require_think_close=False) or ""
                vis_tail = f"```python\n{c0}\n```" if c0 else ""
            hints = "\n".join(f'<minsky_ret handle="h_t{k+1}">{d}</minsky_ret>' for k, d in enumerate(hist_diags[i][-2:]))
            u_next = (
                it["prompt"]
                + f"\n\n[Minsky Live Execution Frame — prior <think> evicted, visible code retained]:\n{hints}\n"
                + (f"\nPrior visible attempt:\n{vis_tail[-2400:]}\n" if vis_tail else "")
                + "Fix the exact issue using the live execution output above and emit the complete verified deliverable."
            )
            active_idxs.append(i)
            next_prompts.append(_fmt_chat(tok, sys_p, u_next))

        if not active_idxs:
            break
        rt = _qwen4_generate_with_rf(llm, next_prompts, max_tokens=6144, n=1, temp=0.35, rf_toks=256, seed=2026 + turn * 31)
        for j, i in enumerate(active_idxs):
            cur_txts[i] = rt[j][0][0]
            tok_tots[i] += rt[j][0][1]

    by_dom: dict[str, list[bool]] = {"cli_repo": [], "sci_terminal": [], "sci_offline_py": []}
    recs = []
    for i, it in enumerate(panel):
        ok_fin, meta = _grade_panel_item(it, cur_txts[i])
        by_dom[it["domain"]].append(ok_fin)
        recs.append({"id": it["family_id"], "domain": it["domain"], "pass_at_1": bool(p1_ok[i]), "correct": bool(ok_fin), "toks": int(tok_tots[i]), "reason": meta.get("reason", "")})

    dr = {d: round(sum(v) / max(1, len(v)), 4) for d, v in by_dom.items()}
    w = round((10.0 * dr["cli_repo"] + 15.0 * dr["sci_terminal"] + 10.0 * dr["sci_offline_py"]) / 35.0, 4)
    print(f"[LIVE-REPL {arm_tag:16s}] weighted={w*100:5.1f}% (cli={dr['cli_repo']*100:4.1f}% sciTerm={dr['sci_terminal']*100:4.1f}% sciOff={dr['sci_offline_py']*100:4.1f}%) | avg_tok={sum(tok_tots)/len(panel):.0f} | {time.time()-t0:.1f}s", flush=True)
    return {"arm": arm_tag, "weighted_primary": w, "domain_rates": dr, "avg_toks": round(sum(tok_tots) / len(panel), 1), "wall_s": round(time.time() - t0, 2), "records": recs}


@app.function(gpu="H100", memory=65536, timeout=3600, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol}, secrets=[_hf_secret])
def run_qwen4_35b_peer() -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    exp, aa = _unpack()
    from build_e_exec_recover_minsky import EXEC_RECOVER_SYSTEM_PROMPT
    from modal_e_exec_recover_train_and_gate import _fmt_chat, _generate_with_rf
    from train_layer2b_specialist import _strip_think_for_verify

    hle_items = _load_hle_diamond_150()
    gdp_items = _load_gdp_with_pdfs(30)
    blind48 = json.loads((aa / "blind_panel.json").read_text(encoding="utf-8"))

    m_path = "Qwen/Qwen4-35B-A3B-FP8"
    tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=True)
    llm = LLM(
        model=m_path,
        dtype="auto",
        tensor_parallel_size=1,
        max_model_len=24576,
        max_num_seqs=64,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 2, "video": 0},
    )

    # 1. Official HLE-Diamond (110 text + 40 vision, NATIVE MULTIMODAL VISION ON + 256-tok reserved finish!)
    hle_sys = "Solve this frontier academic question rigorously with concise reasoning. End clearly with `FINAL_ANSWER: <exact concise answer>`."
    hle_inputs = []
    for it in hle_items:
        if it["has_image"] and it["image_obj"] is not None:
            msgs = [
                {"role": "system", "content": hle_sys},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": it["question"]}]},
            ]
            p_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            hle_inputs.append({"prompt": p_str, "multi_modal_data": {"image": it["image_obj"]}})
        else:
            p_str = _fmt_chat(tok, hle_sys, it["question"])
            hle_inputs.append({"prompt": p_str})

    sp_hle = SamplingParams(temperature=0.0, max_tokens=5888, skip_special_tokens=False)
    hle_raw = llm.generate(hle_inputs, sp_hle)
    texts = [_clean_qwen4_text(o.outputs[0].text) for o in hle_raw]
    tok_counts = [len(o.outputs[0].token_ids) for o in hle_raw]
    wrap_idxs = [i for i, t in enumerate(texts) if "</think>" not in t]
    if wrap_idxs:
        wrap_inps = []
        for i in wrap_idxs:
            inp = dict(hle_inputs[i])
            t_snip = texts[i][-14000:] if len(texts[i]) > 14000 else texts[i]
            inp["prompt"] = inp["prompt"] + t_snip + "\n</think>\nFINAL_ANSWER: "
            wrap_inps.append(inp)
        w_outs = llm.generate(wrap_inps, SamplingParams(temperature=0.0, max_tokens=256, skip_special_tokens=False))
        for i, wo in zip(wrap_idxs, w_outs):
            texts[i] = texts[i] + "\n</think>\nFINAL_ANSWER: " + _clean_qwen4_text(wo.outputs[0].text)
            tok_counts[i] += len(wo.outputs[0].token_ids)

    hle_outs = []
    for it, txt, nt in zip(hle_items, texts, tok_counts):
        vis = _strip_think_for_verify(txt, require_think_close=True)
        hle_outs.append({
            "id": it["id"],
            "has_image": it["has_image"],
            "gold": it["answer"],
            "visible_final": bool(vis),
            "response": vis[:2000],
            "toks": nt,
        })
    print(f"[OFFICIAL HLE-DIAMOND qwen4_35b_a3b] done n={len(hle_outs)} vis_rate={sum(x['visible_final'] for x in hle_outs)/len(hle_outs)*100:.1f}% wrapped={len(wrap_idxs)}", flush=True)

    # 2. Official GDP.pdf (n=30, WITH REAL EXTRACTED PDF TEXT, NO TOOLS!)
    gdp_sys = "You are an expert analyst. Read the attached document thoroughly and satisfy every task requirement accurately. Output your complete deliverable after </think>."
    gdp_ps = [_fmt_chat(tok, gdp_sys, it["prompt"]) for it in gdp_items]
    gdp_o = _qwen4_generate_with_rf(llm, gdp_ps, max_tokens=4096, n=1, temp=0.0, rf_toks=256, seed=2026)
    gdp_outs = [{"id": it["id"], "response": _strip_think_for_verify(gdp_o[i][0][0], require_think_close=True)[:5000]} for i, it in enumerate(gdp_items)]
    print(f"[OFFICIAL GDP.pdf     qwen4_35b_a3b] done n={len(gdp_outs)}", flush=True)

    # 3. Official AA-Omniscience-Public-v1.1 (n=300, raw + cal tau=95!)
    omni_res = _eval_aa_omniscience_300(llm, tok, arm_tag="qwen4_35b_a3b")

    # 4. Live-REPL Blind48 (apples-to-apples vs Minsky-9B v1 = 78.6% & 27B!)
    b48_repl = _eval_blind48_live_repl_inline(llm, tok, blind48, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="qwen4_35b_repl")

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "role": "qwen4_35b_a3b",
        "model": m_path,
        "wall_s": round(time.time() - t0, 2),
        "hle_outputs": hle_outs,
        "gdp_outputs": gdp_outs,
        "gdp_meta": [{"id": x["id"], "prompt": x["prompt"][:2500], "rubric_criteria": x["rubric_criteria"]} for x in gdp_items],
        "omni300": omni_res,
        "blind48_live_repl": b48_repl,
    }
    hf_vol.commit()
    Path("/vol/modal_official_hle_gdp_qwen4_35b_a3b.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    t0 = time.time()
    print("=== LAUNCHING Qwen/Qwen4-35B-A3B-FP8 OFFICIAL AA PEER SHOWDOWN (HLE-150 Vision + GDP.pdf-30 + Omni-300 + Live-REPL Blind48) ===", flush=True)
    rd = run_qwen4_35b_peer.remote()

    sys.path.insert(0, "/home/omen/minsky-register-research/experiments/aa_v5_elite")
    from build_e_exec_recover_minsky import RateLimiter, call_baseten, load_baseten_key

    api_key = load_baseten_key()
    lim = RateLimiter(rpm=150.0)

    def _grade_hle(gold: str, pred: str) -> bool:
        if not pred.strip():
            return False
        jm = [
            {"role": "system", "content": "Strict HLE academic answer grader. Output ONLY JSON: {\"correct\": true/false}. Accept mathematically equivalent forms, reject wrong/missing answers."},
            {"role": "user", "content": f"Gold Answer: {gold}\n\nModel Answer:\n{pred[-1500:]}"},
        ]
        txt, _, _, _ = call_baseten(api_key, "zai-org/GLM-5.4", jm, limiter=lim, max_tokens=128, temperature=0.0, enable_thinking=False)
        m = re.search(r"\{.*\}", txt or "", flags=re.DOTALL)
        if not m:
            return False
        try:
            return bool(json.loads(m.group(0)).get("correct", False))
        except Exception:
            return False

    def _grade_gdp(prompt_s: str, resp_s: str, crits: list[str]) -> tuple[bool, float]:
        if not resp_s.strip() or not crits:
            return False, 0.0
        cs = "\n".join(f"{i+1}. {c}" for i, c in enumerate(crits))
        jm = [
            {"role": "system", "content": "Strict official GDP.pdf rubric grader. Output ONLY JSON: {\"passed_count\": <int>, \"total\": <int>, \"all_pass\": true/false}."},
            {"role": "user", "content": f"Task & Document Excerpt:\n{prompt_s[:2200]}\n\nResponse:\n{resp_s[:3500]}\n\nCriteria ({len(crits)}):\n{cs}"},
        ]
        txt, _, _, _ = call_baseten(api_key, "zai-org/GLM-5.4", jm, limiter=lim, max_tokens=192, temperature=0.0, enable_thinking=False)
        m = re.search(r"\{.*\}", txt or "", flags=re.DOTALL)
        if not m:
            return False, 0.0
        try:
            o = json.loads(m.group(0))
            pc = int(o.get("passed_count", 0))
            tot = max(1, int(o.get("total", len(crits))))
            return bool(o.get("all_pass", pc >= tot)), min(1.0, max(0.0, pc / tot))
        except Exception:
            return False, 0.0

    gdp_meta = {x["id"]: x for x in rd["gdp_meta"]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        hle_futs = [(x["has_image"], ex.submit(_grade_hle, x["gold"], x["response"])) for x in rd["hle_outputs"]]
        gdp_futs = [ex.submit(_grade_gdp, gdp_meta[o["id"]]["prompt"], o["response"], gdp_meta[o["id"]]["rubric_criteria"]) for o in rd["gdp_outputs"]]
        hle_res = [(is_img, f.result()) for is_img, f in hle_futs]
        gdp_res = [f.result() for f in gdp_futs]

    txt_r = [ok for img, ok in hle_res if not img]
    img_r = [ok for img, ok in hle_res if img]
    all_r = [ok for _, ok in hle_res]
    arm_sum = {
        "wall_s": round(time.time() - t0, 2),
        "role": "qwen4_35b_a3b",
        "model": rd["model"],
        "hle_diamond_overall": round(sum(all_r) / max(1, len(all_r)), 4),
        "hle_diamond_text": round(sum(txt_r) / max(1, len(txt_r)), 4),
        "hle_diamond_vision": round(sum(img_r) / max(1, len(img_r)), 4),
        "hle_n": {"all": len(all_r), "text": len(txt_r), "vision": len(img_r)},
        "gdp_pdf_all_pass": round(sum(1 for ap, _ in gdp_res if ap) / max(1, len(gdp_res)), 4),
        "gdp_pdf_mean_rubric": round(sum(sc for _, sc in gdp_res) / max(1, len(gdp_res)), 4),
        "gdp_n": len(gdp_res),
        "omni300": rd.get("omni300"),
        "blind48_live_repl": {k: v for k, v in rd["blind48_live_repl"].items() if k != "records"} if rd.get("blind48_live_repl") else None,
    }
    print(
        f"[OFFICIAL AA SHOWDOWN qwen4_35b_a3b] HLE-Diamond={arm_sum['hle_diamond_overall']*100:5.1f}% "
        f"(text={arm_sum['hle_diamond_text']*100:4.1f}% vision={arm_sum['hle_diamond_vision']*100:4.1f}%) | "
        f"GDP.pdf all_pass={arm_sum['gdp_pdf_all_pass']*100:4.1f}% rubric={arm_sum['gdp_pdf_mean_rubric']*100:4.1f}% | "
        f"Omni300 raw={arm_sum['omni300']['raw_tau0']['index_pts']:.2f} cal={arm_sum['omni300']['cal_tau95']['index_pts']:.2f} | "
        f"Blind48-REPL={arm_sum['blind48_live_repl']['weighted_primary']*100:5.1f}%",
        flush=True,
    )
    out_p = Path("/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_official_qwen4_35b_receipt.json")
    out_p.write_text(json.dumps(arm_sum, indent=2), encoding="utf-8")
    print(f"\n=== OFFICIAL QWEN4-35B-A3B SHOWDOWN SAVED -> {out_p} ===", flush=True)
