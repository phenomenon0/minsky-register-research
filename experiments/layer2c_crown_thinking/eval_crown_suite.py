#!/usr/bin/env python3
"""eval_crown_suite.py — Layer 2c Decisive 5-Arm (A/B/C/D/E) Anti-Cheat Benchmark Harness (Amendment 2).

Separates cleanly on hidden-test `LiveCodeBench Lite`:
  - Arm A (`single`):         Base single attempt (K=1 greedy)
  - Arm B (`flat_cached`):    Base retry keeping FULL prior history in KV (K=4, exact same decoder!)
  - Arm C (`clean_fresh`):    Base clean retry (1-line `<minsky_ret>`, fresh prefill) -> proves `C vs B` reasoning value!
  - Arm D (`clean_rollback`): Base clean retry (IDENTICAL tokens as C, `HYBRID_Q8` rollback) -> proves `D vs C` systems savings!
  - Arm E (`specialist_rb`):  Arm D + `E_code_think` LoRA -> proves `E vs D` specialist lift!

Plus optional `--long-prefix-n` paired `C vs D` long-prefix (`~8K` token context) rollback benchmark,
`MMLU-Pro STEM` (`E_stem_think`), `AIME 24/25` (with `--stock-fair-8k`), and `MATH-500`!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
L2B_DIR = EXP_DIR.parent / "layer2b_nvme_experts"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(L2B_DIR))
sys.path.insert(0, str(EXP_DIR))

from colab_driver import load_hf_model_and_tokenizer
from minsky_crown_engine import (
    extract_python_block,
    format_prompt_ids,
    run_batched_maj_k_suite,
    run_code_arm,
    run_minsky_math_verified_backtrack,
    _strip_think_for_verify,
)
from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS


def _load_stratified_math500(data_root: Path, n: int) -> list[dict[str, Any]]:
    b = json.loads((data_root / "E_math_bundle.json").read_text(encoding="utf-8"))
    items = b["eval_suites"]["math500_all"]
    per_lv = max(1, n // 5)
    out = []
    for lv in range(1, 6):
        out.extend([x for x in items if int(x.get("level", 0) or 0) == lv][:per_lv])
    return out[:n]


def _paired_summary(recs_x: list[dict[str, Any]], recs_y: list[dict[str, Any]]) -> dict[str, int]:
    """Paired outcomes (`x_only_wins`, `y_only_wins`, `both_pass`, `both_fail`)."""
    xw = yw = bp = bf = 0
    for rx, ry in zip(recs_x, recs_y):
        cx, cy = bool(rx["correct"]), bool(ry["correct"])
        if cx and cy:
            bp += 1
        elif cx and not cy:
            xw += 1
        elif cy and not cx:
            yw += 1
        else:
            bf += 1
    return {"x_only_wins": xw, "y_only_wins": yw, "both_pass": bp, "both_fail": bf}


def _summarize_code_records(arm_label: str, recs: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    n = max(1, len(recs))
    return {
        "arm": arm_label,
        "n": len(recs),
        "anti_cheat_hidden_private_graded": True,
        "pass_at_1": round(sum(r["pass_at_1"] for r in recs) / n, 4),
        "final_hidden_acc": round(sum(r["correct"] for r in recs) / n, 4),
        "public_only_rate": round(sum(r["public_passed"] for r in recs) / n, 4),
        "avg_attempts": round(sum(r["attempts_used"] for r in recs) / n, 2),
        "avg_rollbacks": round(sum(r["rollbacks"] for r in recs) / n, 2),
        "total_fallback_full_prefills": int(sum(r["fallback_full_prefill_count"] for r in recs)),
        "avg_input_toks_processed": round(sum(r["input_tokens_processed"] for r in recs) / n, 1),
        "avg_base_prefill_toks_saved": round(sum(r["base_prefill_toks_saved"] for r in recs) / n, 1),
        "avg_prefill_ms": round(sum(r["prefill_ms_total"] for r in recs) / n, 2),
        "avg_restore_ms": round(sum(r["restore_ms_total"] for r in recs) / n, 3),
        "avg_peak_kv": round(sum(r["peak_kv"] for r in recs) / n, 1),
        "avg_peak_vram_mb": round(sum(r["peak_vram_mb"] for r in recs) / n, 1),
        "avg_wall_s": round(sum(r["wall_s"] for r in recs) / n, 2),
        "total_wall_s": round(wall_s, 2),
        "snap_bytes": int(recs[0]["snap_bytes"]) if recs else 0,
        "records": recs,
    }


def _build_realistic_repo_prefix(target_chars: int = 24000) -> str:
    """Deterministic realistic multi-module Python codebase context (~6K-8K tokens) for paired `C vs D` rollback timing."""
    chunk = (
        "# Reference module: minsky_runtime_utils.py (read-only context — solve the problem below)\n"
        "class FrameBudget:\n"
        "    def __init__(self, limit: int, page_size: int = 1024):\n"
        "        self.limit = limit\n"
        "        self.page_size = page_size\n"
        "        self.used = 0\n"
        "    def reserve(self, n: int) -> bool:\n"
        "        if self.used + n > self.limit: return False\n"
        "        self.used += n\n"
        "        return True\n"
    )
    parts = [f"# --- Context File {i:02d} ---\n{chunk}" for i in range(max(1, target_chars // len(chunk) + 1))]
    return "\n".join(parts)[:target_chars]


def _eval_lcb_base_arms_abcd(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    max_attempts: int = 4,
    max_new_tokens: int = 3584,
    enable_thinking: bool = True,
    prefix_context: str = "",
    tag: str = "lcb_base",
) -> dict[str, Any]:
    """Run Arms A (from att1), B (flat_cached), C (clean_fresh), and D (clean_rollback) on exact same items!"""
    for it in items:
        assert it.get("private_test_cases"), f"ANTI-CHEAT ABORT: {it.get('id')} missing hidden private_test_cases!"

    b_recs, c_recs, d_recs = [], [], []
    t_b = t_c = t_d = 0.0
    for idx, it in enumerate(items):
        tb0 = time.time()
        rb = run_code_arm(model, tok, it, mode="flat_cached", max_attempts=max_attempts, max_new_tokens=max_new_tokens, enable_thinking=enable_thinking, prefix_context=prefix_context)
        t_b += time.time() - tb0
        b_recs.append(rb)

        tc0 = time.time()
        rc = run_code_arm(model, tok, it, mode="clean_fresh", max_attempts=max_attempts, max_new_tokens=max_new_tokens, enable_thinking=enable_thinking, prefix_context=prefix_context)
        t_c += time.time() - tc0
        c_recs.append(rc)

        td0 = time.time()
        rd = run_code_arm(model, tok, it, mode="clean_rollback", max_attempts=max_attempts, max_new_tokens=max_new_tokens, enable_thinking=enable_thinking, prefix_context=prefix_context)
        t_d += time.time() - td0
        d_recs.append(rd)

        if (idx + 1) % 5 == 0 or idx + 1 == len(items):
            n_cur = idx + 1
            a_acc = sum(r["pass_at_1"] for r in c_recs) / n_cur
            b_acc = sum(r["correct"] for r in b_recs) / n_cur
            c_acc = sum(r["correct"] for r in c_recs) / n_cur
            d_acc = sum(r["correct"] for r in d_recs) / n_cur
            print(
                f"[5-ARM {tag}] {n_cur}/{len(items)} | A(p@1)={a_acc*100:5.1f}% | "
                f"B(FlatKV)={b_acc*100:5.1f}% | C(CleanFresh)={c_acc*100:5.1f}% (pf={sum(r['prefill_ms_total'] for r in c_recs)/n_cur:.0f}ms) | "
                f"D(Rollback)={d_acc*100:5.1f}% (pf={sum(r['prefill_ms_total'] for r in d_recs)/n_cur:.0f}ms, pop={sum(r['restore_ms_total'] for r in d_recs)/n_cur:.1f}ms, fb={sum(r['fallback_full_prefill_count'] for r in d_recs)})",
                flush=True,
            )

    return {
        "arm_A_pass_at_1": round(sum(r["pass_at_1"] for r in c_recs) / max(1, len(c_recs)), 4),
        "arm_B_flat_cached": _summarize_code_records("Arm_B_flat_cached", b_recs, t_b),
        "arm_C_clean_fresh": _summarize_code_records("Arm_C_clean_fresh", c_recs, t_c),
        "arm_D_clean_rollback": _summarize_code_records("Arm_D_clean_rollback", d_recs, t_d),
        "paired_C_vs_B": _paired_summary(c_recs, b_recs),
        "paired_D_vs_C": _paired_summary(d_recs, c_recs),
        "paired_D_vs_B": _paired_summary(d_recs, b_recs),
    }


def _eval_lcb_arm_e_specialist(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    max_attempts: int = 4,
    max_new_tokens: int = 3584,
    enable_thinking: bool = True,
    prefix_context: str = "",
) -> dict[str, Any]:
    for it in items:
        assert it.get("private_test_cases"), f"ANTI-CHEAT ABORT: {it.get('id')} missing hidden private_test_cases!"
    t0 = time.time()
    e_recs = []
    for idx, it in enumerate(items):
        re_item = run_code_arm(model, tok, it, mode="clean_rollback", max_attempts=max_attempts, max_new_tokens=max_new_tokens, enable_thinking=enable_thinking, prefix_context=prefix_context)
        e_recs.append(re_item)
        if (idx + 1) % 5 == 0 or idx + 1 == len(items):
            n_cur = idx + 1
            print(
                f"[5-ARM E(E_code_think)] {n_cur}/{len(items)} | E_p@1={sum(r['pass_at_1'] for r in e_recs)/n_cur*100:5.1f}% | "
                f"E_Rollback={sum(r['correct'] for r in e_recs)/n_cur*100:5.1f}% (fb={sum(r['fallback_full_prefill_count'] for r in e_recs)})",
                flush=True,
            )
    return _summarize_code_records("Arm_E_specialist_rollback", e_recs, time.time() - t0)


def _run_composite_python_stdout(pred_text: str, timeout_s: float = 3.0) -> tuple[bool, str]:
    import subprocess, tempfile
    code = extract_python_block(pred_text)
    if not code:
        return False, ""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n")
        sp = tf.name
    try:
        r = subprocess.run([sys.executable, sp], capture_output=True, text=True, timeout=timeout_s)
        if r.returncode != 0:
            return False, (r.stderr.strip().splitlines() or ["err"])[-1][:120]
        return True, r.stdout.strip()
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        Path(sp).unlink(missing_ok=True)


def _eval_composite_2specialist_suite(
    model: Any,
    tok: Any,
    tasks: list[dict[str, Any]],
    *,
    adapters_root: Path | None,
    max_new_tokens: int = 2048,
    enable_thinking: bool = True,
    stock_only: bool = False,
) -> dict[str, Any]:
    """30-task deterministic 2-Specialist Handoff Eval (`E_math -> <minsky_ret> -> E_code`) vs Stock Core alone!"""
    device = next(model.parameters()).device
    eos_id = getattr(tok, "eos_token_id", None)

    @torch.no_grad()
    def _gen_one(m: Any, sys_p: str, usr_p: str, max_t: int) -> str:
        p_ids = format_prompt_ids(tok, sys_p, usr_p, enable_thinking=enable_thinking)
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        out = m.generate(
            input_ids=inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=max_t,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=eos_id if isinstance(eos_id, int) else 0,
        )
        return tok.decode(out[0, len(p_ids) :].tolist(), skip_special_tokens=True)

    # Arm 1: Stock single-pass direct coding
    t0 = time.time()
    stock_recs = []
    for it in tasks:
        txt = _gen_one(model, SPECIALIST_SYSTEM_PROMPTS["E_code"], it["prompt"], max_new_tokens)
        ok_run, got = _run_composite_python_stdout(txt)
        exact = bool(ok_run and got.splitlines()[-1].strip() == str(it["gold"]).strip()) if (ok_run and got) else False
        stock_recs.append({"id": it["id"], "family": it["family"], "correct": exact, "got": got[:80], "gold": it["gold"]})
    stock_acc = round(sum(r["correct"] for r in stock_recs) / max(1, len(stock_recs)), 4)
    out: dict[str, Any] = {
        "n": len(tasks),
        "stock_direct_acc": stock_acc,
        "stock_wall_s": round(time.time() - t0, 2),
        "stock_records": stock_recs,
    }
    print(f"[COMPOSITE 2-SPEC] Stock Direct: {stock_acc*100:.1f}% ({sum(r['correct'] for r in stock_recs)}/{len(tasks)})", flush=True)
    if stock_only or adapters_root is None:
        return out

    math_dir = adapters_root / "E_math_think"
    code_dir = adapters_root / "E_code_think"
    if not ((math_dir / "adapter_config.json").exists() and (code_dir / "adapter_config.json").exists()):
        print("[COMPOSITE 2-SPEC] Missing E_math_think or E_code_think adapter, skipping handoff arm.", flush=True)
        return out

    # Stage A: E_math_think derives compact closed-form symbolic formula per task
    t1 = time.time()
    pm_m = PeftModel.from_pretrained(model, str(math_dir), is_trainable=False)
    formulas: dict[str, str] = {}
    for it in tasks:
        m_txt = _gen_one(pm_m, SPECIALIST_SYSTEM_PROMPTS["E_math"], it["math_subproblem"] + "\nGive the exact concise formula clearly.", min(1536, max_new_tokens))
        formulas[it["id"]] = _strip_think_for_verify(m_txt)[-1200:]
    model = pm_m.unload()
    del pm_m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage B: E_code_think consumes ONLY the typed <minsky_ret> formula from E_math_think and writes O(log N) Python!
    pm_c = PeftModel.from_pretrained(model, str(code_dir), is_trainable=False)
    ho_recs = []
    for it in tasks:
        ho_prompt = (
            it["prompt"]
            + f'\n\n<minsky_ret from="E_math_think" handle="h_formula">\n{formulas[it["id"]]}\n</minsky_ret>\n'
            + "Implement the exact formula above cleanly in O(log N) Python 3 and print ONLY the final integer."
        )
        c_txt = _gen_one(pm_c, SPECIALIST_SYSTEM_PROMPTS["E_code"], ho_prompt, max_new_tokens)
        ok_run, got = _run_composite_python_stdout(c_txt)
        exact = bool(ok_run and got.splitlines()[-1].strip() == str(it["gold"]).strip()) if (ok_run and got) else False
        ho_recs.append({"id": it["id"], "family": it["family"], "correct": exact, "got": got[:80], "gold": it["gold"]})
    pm_c.unload()
    del pm_c
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ho_acc = round(sum(r["correct"] for r in ho_recs) / max(1, len(ho_recs)), 4)
    out.update({
        "handoff_2spec_acc": ho_acc,
        "handoff_wall_s": round(time.time() - t1, 2),
        "paired_handoff_vs_stock": _paired_summary(ho_recs, stock_recs),
        "handoff_records": ho_recs,
    })
    print(f"[COMPOSITE 2-SPEC] E_math -> <minsky_ret> -> E_code: {ho_acc*100:.1f}% ({sum(r['correct'] for r in ho_recs)}/{len(tasks)}) | paired={out['paired_handoff_vs_stock']}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--adapters-root", required=True)
    ap.add_argument("--baseten-dir", default="")
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--suites", default="lcb_5arm,lcb_long_cd,mmlu_stem,aime24,aime25,math500,composite_2spec")
    ap.add_argument("--k-branches", type=int, default=6)
    ap.add_argument("--problems-per-batch", type=int, default=2)
    ap.add_argument("--code-attempts", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--eval-math500-n", type=int, default=50)
    ap.add_argument("--eval-stem-n", type=int, default=60)
    ap.add_argument("--eval-lcb-n", type=int, default=40)
    ap.add_argument("--eval-long-cd-n", type=int, default=10)
    ap.add_argument("--no-thinking", action="store_true", help="Disable <think> block (concise CoT mode)")
    ap.add_argument("--stock-fair-8k", action="store_true")
    ap.add_argument("--skip-stock", action="store_true")
    ap.add_argument("--stock-only", action="store_true", help="Skip all LoRA adapter evaluations (for paired 27B/35B baseline runs!)")
    args = ap.parse_args()

    en_think = not args.no_thinking
    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    data_root = Path(args.data_root)
    adapters_root = Path(args.adapters_root)

    b_math = json.loads((data_root / "E_math_bundle.json").read_text(encoding="utf-8"))
    b_code = json.loads((data_root / "E_code_bundle.json").read_text(encoding="utf-8"))
    b_stem = json.loads((data_root / "E_stem_bundle.json").read_text(encoding="utf-8"))

    model, tok = load_hf_model_and_tokenizer(args.model, dtype_str="bfloat16")
    receipt: dict[str, Any] = {
        "amendment": "PREREG_LAYER2C_AMENDMENT_2",
        "model": args.model,
        "enable_thinking": en_think,
        "k_branches": args.k_branches,
        "code_attempts": args.code_attempts,
        "max_new_tokens": args.max_new_tokens,
        "stock_thinking": {},
        "crown_specialist": {},
    }

    def _flush_receipt() -> None:
        out_p = Path(args.receipt)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2), encoding="utf-8")

    lcb_items = b_code["eval_suites"]["livecodebench_lite_eval"][: args.eval_lcb_n]

    if not args.skip_stock:
        if "lcb_5arm" in suites:
            receipt["stock_thinking"]["lcb_arms_ABCD"] = _eval_lcb_base_arms_abcd(
                model, tok, lcb_items, max_attempts=args.code_attempts, max_new_tokens=args.max_new_tokens, enable_thinking=en_think, tag="std"
            )
            _flush_receipt()
        if "lcb_long_cd" in suites:
            # Dedicated ~6K-8K token prefix C vs D rollback timing benchmark!
            long_pref = _build_realistic_repo_prefix(24000)
            c_l, d_l = [], []
            tc = td = 0.0
            for idx_l, it in enumerate(lcb_items[: args.eval_long_cd_n]):
                t0 = time.time()
                c_l.append(run_code_arm(model, tok, it, mode="clean_fresh", max_attempts=args.code_attempts, max_new_tokens=min(2048, args.max_new_tokens), enable_thinking=en_think, prefix_context=long_pref))
                tc += time.time() - t0
                t0 = time.time()
                d_l.append(run_code_arm(model, tok, it, mode="clean_rollback", max_attempts=args.code_attempts, max_new_tokens=min(2048, args.max_new_tokens), enable_thinking=en_think, prefix_context=long_pref))
                td += time.time() - t0
                print(
                    f"[LONG-PREFIX C vs D] {idx_l+1}/{args.eval_long_cd_n} | "
                    f"C_acc={sum(r['correct'] for r in c_l)/(idx_l+1)*100:5.1f}% (pf={sum(r['prefill_ms_total'] for r in c_l)/(idx_l+1):.0f}ms, inp={sum(r['input_tokens_processed'] for r in c_l)/(idx_l+1):.0f}) | "
                    f"D_acc={sum(r['correct'] for r in d_l)/(idx_l+1)*100:5.1f}% (pf={sum(r['prefill_ms_total'] for r in d_l)/(idx_l+1):.0f}ms, pop={sum(r['restore_ms_total'] for r in d_l)/(idx_l+1):.1f}ms, inp={sum(r['input_tokens_processed'] for r in d_l)/(idx_l+1):.0f}, saved={sum(r['base_prefill_toks_saved'] for r in d_l)/(idx_l+1):.0f}, fb={sum(r['fallback_full_prefill_count'] for r in d_l)})",
                    flush=True,
                )
            receipt["stock_thinking"]["lcb_long_prefix_C_vs_D"] = {
                "arm_C_long_fresh": _summarize_code_records("Arm_C_long_fresh", c_l, tc),
                "arm_D_long_rollback": _summarize_code_records("Arm_D_long_rollback", d_l, td),
                "paired_D_vs_C": _paired_summary(d_l, c_l),
            }
            _flush_receipt()
        if "mmlu_stem" in suites:
            receipt["stock_thinking"]["mmlu_stem"] = run_batched_maj_k_suite(
                model, tok, "E_stem", "mmlu_stem", b_stem["eval_suites"]["mmlu_pro_stem_eval"][: args.eval_stem_n],
                k_branches=args.k_branches, problems_per_batch=args.problems_per_batch, max_new_tokens=args.max_new_tokens, arm_tag="stock_think",
            )
            _flush_receipt()
        if "aime24" in suites:
            receipt["stock_thinking"]["aime24"] = run_batched_maj_k_suite(
                model, tok, "E_math", "aime24", b_math["eval_suites"]["aime24_eval"],
                k_branches=args.k_branches, problems_per_batch=args.problems_per_batch, max_new_tokens=args.max_new_tokens, arm_tag="stock_think",
            )
            _flush_receipt()
        if args.stock_fair_8k and "aime24" in suites:
            receipt["stock_thinking"]["aime24_fair_8k"] = run_batched_maj_k_suite(
                model, tok, "E_math", "aime24_8k", b_math["eval_suites"]["aime24_eval"],
                k_branches=1, problems_per_batch=max(3, args.problems_per_batch), max_new_tokens=8192, arm_tag="stock_8k",
            )
            _flush_receipt()
        if "aime25" in suites:
            receipt["stock_thinking"]["aime25"] = run_batched_maj_k_suite(
                model, tok, "E_math", "aime25", b_math["eval_suites"]["aime25_eval"],
                k_branches=args.k_branches, problems_per_batch=args.problems_per_batch, max_new_tokens=args.max_new_tokens, arm_tag="stock_think",
            )
            _flush_receipt()
        if "math500" in suites:
            receipt["stock_thinking"]["math500"] = run_batched_maj_k_suite(
                model, tok, "E_math", "math500", _load_stratified_math500(data_root, args.eval_math500_n),
                k_branches=args.k_branches, problems_per_batch=args.problems_per_batch, max_new_tokens=args.max_new_tokens, arm_tag="stock_think",
            )
            _flush_receipt()

    if "composite_2spec" in suites:
        bt_comp = (Path(args.baseten_dir) / "composite_2specialist_eval.json") if args.baseten_dir else (data_root / "composite_2specialist_eval.json")
        if bt_comp.exists():
            comp_tasks = json.loads(bt_comp.read_text(encoding="utf-8"))
            receipt["composite_2specialist"] = _eval_composite_2specialist_suite(
                model, tok, comp_tasks,
                adapters_root=None if args.stock_only else adapters_root,
                max_new_tokens=min(2560, args.max_new_tokens),
                enable_thinking=en_think,
                stock_only=args.stock_only,
            )
            _flush_receipt()

    def _run_with_adapter(ad_name: str, fn):
        nonlocal model
        if args.stock_only:
            return
        ad_dir = adapters_root / ad_name
        if not (ad_dir / "adapter_config.json").exists():
            print(f"[WARN] Missing adapter {ad_dir}, skipping.", flush=True)
            return
        peft_m = PeftModel.from_pretrained(model, str(ad_dir), is_trainable=False)
        fn(peft_m)
        model = peft_m.unload()
        del peft_m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if "lcb_5arm" in suites:
        def _eval_code_e(pm):
            arm_e = _eval_lcb_arm_e_specialist(pm, tok, lcb_items, max_attempts=args.code_attempts, max_new_tokens=args.max_new_tokens, enable_thinking=en_think)
            receipt["crown_specialist"]["lcb_arm_E_specialist_rollback"] = arm_e
            if "lcb_arms_ABCD" in receipt["stock_thinking"]:
                d_recs = receipt["stock_thinking"]["lcb_arms_ABCD"]["arm_D_clean_rollback"]["records"]
                receipt["crown_specialist"]["paired_E_vs_D"] = _paired_summary(arm_e["records"], d_recs)
            _flush_receipt()
        _run_with_adapter("E_code_think", _eval_code_e)

    if "mmlu_stem" in suites:
        def _eval_stem(pm):
            receipt["crown_specialist"]["mmlu_stem"] = run_batched_maj_k_suite(
                pm, tok, "E_stem", "mmlu_stem", b_stem["eval_suites"]["mmlu_pro_stem_eval"][: args.eval_stem_n],
                k_branches=args.k_branches, problems_per_batch=args.problems_per_batch, max_new_tokens=args.max_new_tokens, arm_tag="E_stem_think",
            )
            _flush_receipt()
        _run_with_adapter("E_stem_think", _eval_stem)

    if any(s in suites for s in ("aime24", "aime25", "math500")):
        def _eval_math(pm):
            if "aime24" in suites:
                receipt["crown_specialist"]["aime24"] = run_batched_maj_k_suite(
                    pm, tok, "E_math", "aime24", b_math["eval_suites"]["aime24_eval"],
                    k_branches=args.k_branches, problems_per_batch=args.problems_per_batch, max_new_tokens=args.max_new_tokens, arm_tag="E_math_think",
                )
                _flush_receipt()
            if "aime25" in suites:
                receipt["crown_specialist"]["aime25"] = run_batched_maj_k_suite(
                    pm, tok, "E_math", "aime25", b_math["eval_suites"]["aime25_eval"],
                    k_branches=args.k_branches, problems_per_batch=args.problems_per_batch, max_new_tokens=args.max_new_tokens, arm_tag="E_math_think",
                )
                _flush_receipt()
            if "math500" in suites:
                receipt["crown_specialist"]["math500"] = run_batched_maj_k_suite(
                    pm, tok, "E_math", "math500", _load_stratified_math500(data_root, args.eval_math500_n),
                    k_branches=args.k_branches, problems_per_batch=args.problems_per_batch, max_new_tokens=args.max_new_tokens, arm_tag="E_math_think",
                )
                _flush_receipt()
        _run_with_adapter("E_math_think", _eval_math)

    _flush_receipt()
    print(f"\n[LAYER 2C AMENDMENT-2 RECEIPT SAVED] {args.receipt}", flush=True)


if __name__ == "__main__":
    main()
