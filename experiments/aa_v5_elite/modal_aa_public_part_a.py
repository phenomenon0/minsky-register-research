#!/usr/bin/env python3
"""modal_aa_public_part_a.py — Part A Official Public AA Baseline + Live Multi-Turn Python REPL Execution Eval!

Runs on Modal H100 (`gnng`, ~8-10 min):
  1. **Live Interactive Python REPL Execution on `Blind48` (`sci_offline_py` live REPL turn + `cli_repo` K=4 rollback + `sci_terminal`):**
       - Directly tests our forensic fix: gives `Stock 9B` and `Minsky-9B` (`E_exec_recover_v1` OR `v3`) a REAL
         isolated Python execution turn (Turn 1 writes script -> sandbox runs & returns stdout -> Turn 2 verifies
         & emits `FINAL_ANSWER` with `assert`) + `K=4` compact rollback on `cli_repo`!
  2. **Official Public `Oitaaa/GDP.pdf` (`n=40` test split, single-turn NO tools):**
       - Generates full visible responses for `Stock 9B (rf=256)` and `Minsky-9B`, saving outputs for
         independent rubric-criterion grading against official `GDP.pdf` rubrics!
  3. **Official Public `ArtificialAnalysis/AA-Briefcase-Lite` (`checks.jsonl`, real office tasks):**
       - Evaluates `Stock 9B` vs `Minsky-9B` (`E_exec_recover`) on official `Briefcase-Lite` deliverables!
"""

from __future__ import annotations

import gc
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-aa-public-part-a")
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
        "openpyxl",
        "pypdf",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


def _unpack(adapter_tar: str) -> tuple[Path, Path, Path, Path | None]:
    root = Path("/tmp/minsky_pa")
    exp, data, aa, adapt = root / "experiments", root / "data", root / "aa_data", root / "adapters"
    for d in (exp, data, aa, adapt):
        d.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v5.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/aa_v5_exec_recover_pkg.tar.gz", "r:gz") as tf:
        tf.extractall(aa)
    for d in (exp / "layer12_dense_rlvr", exp / "layer2b_nvme_experts", exp / "layer2c_crown_thinking", aa / "code"):
        if d.exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    ad_dir = None
    if adapter_tar and Path(adapter_tar).exists():
        with tarfile.open(adapter_tar, "r:gz") as tf:
            tf.extractall(adapt)
        cands = list(adapt.rglob("adapter_config.json"))
        if cands:
            ad_dir = cands[0].parent
    return exp, data, aa, ad_dir


def _eval_blind48_live_repl(llm: Any, tok: Any, panel: list[dict[str, Any]], *, sys_p: str, arm_tag: str) -> dict[str, Any]:
    """Blind48 with REAL Live Python REPL turn for `sci_offline_py` + `K=4` compact rollback for `cli_repo`!"""
    from isolated_sandbox_and_graders import run_isolated_python
    from minsky_crown_engine import extract_python_block
    from modal_e_exec_recover_train_and_gate import _fmt_chat, _generate_with_rf, _grade_panel_item

    t0 = time.time()
    # Turn 1 across all 48 tasks
    p1_strs = [_fmt_chat(tok, sys_p, it["prompt"]) for it in panel]
    r1 = _generate_with_rf(llm, p1_strs, max_tokens=6144, n=1, temp=0.0, rf_toks=256, seed=2026)
    cur_txts = [r1[i][0][0] for i in range(len(panel))]
    tok_tots = [r1[i][0][1] for i in range(len(panel))]
    p1_ok = [_grade_panel_item(it, cur_txts[i])[0] for i, it in enumerate(panel)]

    # Live multi-turn loop (up to 3 recovery/REPL turns = K=4 total!)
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
                # Execute candidate Python in REAL isolated sandbox and return ACTUAL stdout/stderr!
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
            else:  # cli_repo (K=4 public-test rollback, keeping full visible code!)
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
        rt = _generate_with_rf(llm, next_prompts, max_tokens=6144, n=1, temp=0.35, rf_toks=256, seed=2026 + turn * 31)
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
    print(f"[PART-A LIVE-REPL {arm_tag:16s}] weighted={w*100:5.1f}% (cli={dr['cli_repo']*100:4.1f}% sciTerm={dr['sci_terminal']*100:4.1f}% sciOff={dr['sci_offline_py']*100:4.1f}%) | avg_tok={sum(tok_tots)/len(panel):.0f} | {time.time()-t0:.1f}s", flush=True)
    return {"arm": arm_tag, "weighted_primary": w, "domain_rates": dr, "avg_toks": round(sum(tok_tots) / len(panel), 1), "wall_s": round(time.time() - t0, 2), "records": recs}


@app.function(gpu="H100", timeout=2400, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def run_part_a_eval(adapter_tar: str = "/vol/adapter_E_exec_recover_v1.tar.gz", tag: str = "part_a_v1", n_gdp: int = 30) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    from vllm import LLM

    t0 = time.time()
    exp, data, aa, ad_dir = _unpack(adapter_tar)
    from build_e_exec_recover_minsky import EXEC_RECOVER_SYSTEM_PROMPT
    from modal_e_exec_recover_train_and_gate import _fmt_chat, _generate_with_rf
    from train_layer2b_specialist import _strip_think_for_verify

    blind48 = json.loads((aa / "blind_panel.json").read_text(encoding="utf-8"))

    # 1. Load Official Public GDP.pdf (`Oitaaa/GDP.pdf`, test split!) WITH REAL EXTRACTED PDF TEXT!
    from pypdf import PdfReader

    ds_gdp = load_dataset("Oitaaa/GDP.pdf", split="test")
    gdp_items = []
    for idx in range(min(n_gdp, len(ds_gdp))):
        row = ds_gdp[idx]
        crits = []
        for k, v in row.items():
            if k.startswith("rubric -") and k.endswith(". criterion") and v:
                crits.append(str(v).strip())
        pdf_txt = ""
        pdf_rel = str(row.get("pdf_path") or "").strip()
        if pdf_rel:
            try:
                lp = hf_hub_download("Oitaaa/GDP.pdf", pdf_rel, repo_type="dataset")
                rdr = PdfReader(lp)
                pages = [pg.extract_text() or "" for pg in rdr.pages[:14]]
                pdf_txt = "\n\n".join(pages).strip()[:16000]
            except Exception as e:
                pdf_txt = f"[PDF read error: {str(e)[:80]}]"
        full_prompt = (
            f"Attached Source Document (`{pdf_rel}`):\n---\n{pdf_txt}\n---\n\nTask Instructions:\n{str(row['prompt']).strip()}"
            if pdf_txt
            else str(row["prompt"]).strip()
        )
        gdp_items.append({
            "id": str(row.get("task_id") or f"gdp_{idx:03d}"),
            "domain": str(row.get("domain") or ""),
            "prompt": full_prompt,
            "rubric_criteria": crits[:8],
        })
    print(f"[OFFICIAL GDP.pdf] Loaded {len(gdp_items)} test tasks (with extracted PDF text!)", flush=True)

    # 2. Load Official Public AA-Briefcase-Lite WITH REAL TASK PROMPTS (`tasks/{tid}.md`) & ATTACHED `source_files/`!
    import xml.etree.ElementTree as ET
    import zipfile

    def _extract_source_file(rel_path: str, max_chars: int = 2400) -> str:
        try:
            lp = hf_hub_download("ArtificialAnalysis/AA-Briefcase-Lite", f"source_files/{rel_path}", repo_type="dataset")
            ext = Path(lp).suffix.lower()
            if ext == ".pdf":
                rdr = PdfReader(lp)
                txt = "\n".join((pg.extract_text() or "") for pg in rdr.pages[:8])
            elif ext == ".docx":
                with zipfile.ZipFile(lp) as zf:
                    root = ET.fromstring(zf.read("word/document.xml"))
                    txt = " ".join(t.text for t in root.iter() if t.text)
            elif ext == ".xlsx":
                with zipfile.ZipFile(lp) as zf:
                    ss = []
                    if "xl/sharedStrings.xml" in zf.namelist():
                        sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                        ss = ["".join(si.itertext()) for si in sroot]
                    parts = []
                    for nm in sorted(n for n in zf.namelist() if n.startswith("xl/worksheets/sheet") and n.endswith(".xml"))[:3]:
                        sh = ET.fromstring(zf.read(nm))
                        vals = []
                        for c in sh.iter():
                            if c.tag.endswith("}c"):
                                t_attr = c.attrib.get("t", "")
                                v_el = next((ch for ch in c if ch.tag.endswith("}v")), None)
                                if v_el is not None and v_el.text is not None:
                                    vals.append(ss[int(v_el.text)] if (t_attr == "s" and int(v_el.text) < len(ss)) else v_el.text)
                        parts.append(f"[{nm}] " + " | ".join(vals[:180]))
                    txt = "\n".join(parts)
            else:
                txt = Path(lp).read_text(encoding="utf-8", errors="ignore")
            return re.sub(r"\s+", " ", txt).strip()[:max_chars]
        except Exception as e:
            return f"[read error: {str(e)[:60]}]"

    chk_p = hf_hub_download("ArtificialAnalysis/AA-Briefcase-Lite", "checks.jsonl", repo_type="dataset")
    by_task: dict[str, list[dict[str, Any]]] = {}
    for ln in Path(chk_p).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        by_task.setdefault(str(obj.get("task_id", "unknown")), []).append(obj)
    bc_tasks = []
    for tid, chks in sorted(by_task.items())[:12]:
        files_needed = sorted({str(f) for c in chks for f in (c.get("files_needed") or []) if f})
        try:
            task_md = Path(hf_hub_download("ArtificialAnalysis/AA-Briefcase-Lite", f"tasks/{tid}.md", repo_type="dataset")).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            task_md = ""
        # Extract key source files up to ~22,000 chars total so the full deliverable fits cleanly in 16K context
        file_blocks = []
        budget = 22000
        for rel_f in files_needed[:12]:
            if budget <= 400:
                break
            ex = _extract_source_file(rel_f, max_chars=min(2400, budget))
            file_blocks.append(f"### File: {rel_f}\n{ex}")
            budget -= len(ex)
        files_bundle = "\n\n".join(file_blocks)
        desc = "\n".join(f"- {c.get('check_description', '')}" for c in chks[:8])
        bc_tasks.append({
            "task_id": tid,
            "files_needed": files_needed,
            "prompt": (
                f"AA-Briefcase-Lite Official Task (`{tid}`):\n"
                f"{task_md[:4500]}\n\n"
                f"=== ATTACHED SOURCE DOCUMENTS ({len(file_blocks)}/{len(files_needed)} extracted) ===\n"
                f"{files_bundle}\n\n"
                f"=== REQUIRED ANALYTICAL COVERAGE ===\n{desc}\n\n"
                f"Produce a complete, grounded, audit-ready deliverable citing exact figures and facts from the attached files above."
            ),
            "checks": [
                {"desc": str(c.get("check_description", "")), "pass_criteria": str(c.get("score_1_criteria", ""))}
                for c in chks[:8]
            ],
        })
    print(f"[OFFICIAL AA-BRIEFCASE-LITE] Loaded {len(bc_tasks)} task packets WITH ATTACHED SOURCE FILES ({sum(len(x['checks']) for x in bc_tasks)} official checks)", flush=True)

    base_model = "Qwen/Qwen3.5-9B"
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    llm_kw = dict(dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})

    gdp_sys = "You are an expert analyst. Read every instruction carefully, satisfy every requirement thoroughly and accurately with clear structure, and output your complete response after </think>."

    def _run_suite_for_model(m_path: str, arm_name: str) -> dict[str, Any]:
        llm = LLM(model=m_path, **llm_kw)
        b48 = _eval_blind48_live_repl(llm, tok, blind48, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag=arm_name)
        gdp_p = [_fmt_chat(tok, gdp_sys, it["prompt"]) for it in gdp_items]
        gdp_o = _generate_with_rf(llm, gdp_p, max_tokens=4096, n=1, temp=0.0, rf_toks=256, seed=2026)
        gdp_outs = [{"id": it["id"], "response": _strip_think_for_verify(gdp_o[i][0][0], require_think_close=True)[:5000]} for i, it in enumerate(gdp_items)]
        bc_p = [_fmt_chat(tok, EXEC_RECOVER_SYSTEM_PROMPT, it["prompt"]) for it in bc_tasks]
        bc_o = _generate_with_rf(llm, bc_p, max_tokens=4096, n=1, temp=0.0, rf_toks=256, seed=2026)
        bc_outs = [{"task_id": it["task_id"], "response": _strip_think_for_verify(bc_o[i][0][0], require_think_close=True)[:5000]} for i, it in enumerate(bc_tasks)]
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        return {"blind48_live_repl": b48, "gdp_outputs": gdp_outs, "briefcase_outputs": bc_outs}

    res_stock = _run_suite_for_model(base_model, "stock_9b_repl")

    # Merge frozen Minsky adapter cleanly onto immutable BF16 copy
    res_minsky = None
    if ad_dir is not None:
        m_dir = Path("/tmp/merged_pa_exec")
        bm = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
        pm = PeftModel.from_pretrained(bm, str(ad_dir), is_trainable=False).merge_and_unload()
        m_dir.mkdir(parents=True, exist_ok=True)
        pm.save_pretrained(str(m_dir), safe_serialization=True)
        tok.save_pretrained(str(m_dir))
        del pm, bm
        gc.collect()
        torch.cuda.empty_cache()
        res_minsky = _run_suite_for_model(str(m_dir), f"minsky_{tag}")

    out = {
        "tag": tag,
        "adapter_tar": adapter_tar,
        "wall_s": round(time.time() - t0, 2),
        "gdp_items": gdp_items,
        "briefcase_tasks": bc_tasks,
        "stock_9b": res_stock,
        "minsky_9b": res_minsky,
    }
    Path(f"/vol/modal_aa_{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.local_entrypoint()
def main(adapter_tar: str = "/vol/adapter_E_exec_recover_v1.tar.gz", tag: str = "part_a_v1"):
    r = run_part_a_eval.remote(adapter_tar=adapter_tar, tag=tag)
    out_p = Path(f"/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_aa_{tag}_raw.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"[SAVED {tag}] -> {out_p}", flush=True)
