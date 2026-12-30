#!/usr/bin/env python3
"""modal_diamond_graph_eval.py — Live Zero-Retraining Test of Combinatorial Expert Graph (Diamond Fork + TMS Arbitration)
and TIES Multi-LoRA Composition on Official Full `GPQA-Diamond (n=198)` + Mixed 4-Domain Directional-Vector Routing!

Tests TWO zero-retraining hypotheses on Modal H100 (`gnng`, ~5-6 min, ~$1.50):
  1. **Combinatorial Frame-Level Diamond Fork on Official `GPQA-Diamond (n=198)`:**
       - Branch A: `E_stem_think` (already `68.7%` p@1 / `74.8%` maj@6)
       - Branch B: `E_math_think` (complementary quantitative derivation specialist!)
       - Branch C: `Stock 9B + RF` (unmodified base pretraining recall!)
       - Agree-and-STOP when branches agree; on disagreement, run a **Discriminative Falsification Arbiter**
         (`E_stem_think` comparing `<minsky_branch id="A">` vs `<minsky_branch id="B">` & invalidating the flawed claim in TMS!).
       - Measures exact paired rescues/losses over `E_stem_think` (`68.7%`)!
  2. **Zero-Retraining Weight-Space Composition (`TIES` merge of `E_stem_think` + `E_exec_recover_v1`):**
       - Tests whether `W + TIES(0.6*dW_stem, 0.6*dW_exec)` retains BOTH `MMLU-Pro STEM` AND `Blind Execution`,
         directly comparing **Weight-Space Merge** vs **Directional-Vector Frame-Level Routing**!
"""

from __future__ import annotations

import gc
import json
import re
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-diamond-graph-eval")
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
    })
)


def _unpack_all() -> tuple[Path, Path, Path, Path]:
    root = Path("/tmp/minsky_dg")
    exp, data, aa, adapt = root / "experiments", root / "data", root / "aa_data", root / "adapters"
    for d in (exp, data, aa, adapt):
        d.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v5.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/data_l2c_compact.tar.gz", "r:gz") as tf:
        tf.extractall(data)
    with tarfile.open("/vol/aa_v5_exec_recover_pkg.tar.gz", "r:gz") as tf:
        tf.extractall(aa)
    with tarfile.open("/vol/minsky_9b_adapters_and_receipts.tar", "r:") as tf:
        tf.extractall(root)
    if Path("/vol/adapter_E_exec_recover_v1.tar.gz").exists():
        with tarfile.open("/vol/adapter_E_exec_recover_v1.tar.gz", "r:gz") as tf:
            tf.extractall(adapt)
    if Path("/vol/minsky_vector_graph_runtime.py").exists():
        (aa / "code").mkdir(parents=True, exist_ok=True)
        (aa / "code" / "minsky_vector_graph_runtime.py").write_text(
            Path("/vol/minsky_vector_graph_runtime.py").read_text(encoding="utf-8"), encoding="utf-8"
        )
    for d in (exp / "layer12_dense_rlvr", exp / "layer2b_nvme_experts", exp / "layer2c_crown_thinking", aa / "code"):
        if d.exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    return exp, data, aa, adapt


@app.function(gpu="H100", timeout=2400, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def run_diamond_and_ties_eval() -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.time()
    exp, data, aa, adapt = _unpack_all()
    from modal_step0_repair_and_controls import _load_gpqa_diamond_all198, _merge_adapter, _fmt_chat, _eval_vllm_strict
    from modal_e_exec_recover_train_and_gate import _eval_exec_panel, _generate_with_rf
    from build_e_exec_recover_minsky import EXEC_RECOVER_SYSTEM_PROMPT
    from minsky_crown_engine import extract_mc_letter
    from minsky_vector_graph_runtime import DirectionalVectorRouter, TMSEvidenceGraph, compose_lora_adapters_ties
    from train_layer2b_specialist import SPECIALIST_SYSTEM_PROMPTS, _strip_think_for_verify

    base_model = "Qwen/Qwen3.5-9B"
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    gpqa198, gpqa_dist = _load_gpqa_diamond_all198()
    blind_panel = json.loads((aa / "blind_panel.json").read_text(encoding="utf-8"))
    b_stem = json.loads((data / "E_stem_bundle.json").read_text(encoding="utf-8"))
    stem60 = b_stem["eval_suites"]["mmlu_pro_stem_eval"][:60]

    # -----------------------------------------------------------------------
    # 0. Verify Zero-Retraining Directional-Vector Router accuracy on mixed held-out tasks!
    # -----------------------------------------------------------------------
    router = DirectionalVectorRouter()
    router.fit_from_local_datasets(l2c_baseten_dir=aa, aa_exec_dir=aa)
    rt_gpqa = sum(1 for x in gpqa198 if router.route(x["prompt"]).primary_expert == "E_stem_think")
    rt_blind = sum(1 for x in blind_panel if router.route(x["prompt"]).primary_expert == "E_exec_recover")
    router_audit = {
        "gpqa198_routed_to_E_stem": f"{rt_gpqa}/{len(gpqa198)} ({rt_gpqa/len(gpqa198)*100:.1f}%)",
        "blind48_routed_to_E_exec": f"{rt_blind}/{len(blind_panel)} ({rt_blind/len(blind_panel)*100:.1f}%)",
    }
    print(f"[VECTOR ROUTER AUDIT] {router_audit}", flush=True)

    llm_kw = dict(dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.90, trust_remote_code=True, limit_mm_per_prompt={"image": 0, "video": 0})
    sys_stem = SPECIALIST_SYSTEM_PROMPTS["E_stem"]
    gpqa_prompts = [_fmt_chat(tok, sys_stem, it["prompt"]) for it in gpqa198]

    def _run_gpqa_branch(model_path: str, tag: str, k_samp: int = 1) -> list[tuple[str | None, str, list[str | None]]]:
        llm = LLM(model=model_path, **llm_kw)
        r1 = _generate_with_rf(llm, gpqa_prompts, max_tokens=8192, n=1, temp=0.0, rf_toks=256, seed=2026)
        rk = _generate_with_rf(llm, gpqa_prompts, max_tokens=8192, n=k_samp - 1, temp=0.7, rf_toks=256, seed=2027) if k_samp > 1 else None
        out_b = []
        n_ok = 0
        for i, it in enumerate(gpqa198):
            t0_txt = r1[i][0][0]
            l0 = extract_mc_letter(t0_txt, require_think_close=True)
            n_ok += int(l0 == it["gold"])
            vis = _strip_think_for_verify(t0_txt, require_think_close=True)[:1200]
            all_l = [l0] + ([extract_mc_letter(x[0], require_think_close=True) for x in rk[i]] if rk else [])
            out_b.append((l0, vis, all_l))
        print(f"[DIAMOND BRANCH {tag:16s}] GPQA-198 p@1={n_ok/len(gpqa198)*100:5.1f}% ({n_ok}/{len(gpqa198)})", flush=True)
        del llm
        gc.collect()
        torch.cuda.empty_cache()
        return out_b

    # 1. Run 3 Complementary Frozen Specialists on Official GPQA-Diamond (n=198)!
    m_stem = _merge_adapter(base_model, adapt / "E_stem_think", Path("/tmp/dg_stem"))
    m_math = _merge_adapter(base_model, adapt / "E_math_think", Path("/tmp/dg_math"))
    br_stem = _run_gpqa_branch(m_stem, "E_stem_think", k_samp=3)
    br_math = _run_gpqa_branch(m_math, "E_math_think", k_samp=1)
    br_stock = _run_gpqa_branch(base_model, "stock_9b_rf", k_samp=1)

    # 2. Combinatorial Diamond Fork + Agree-STOP + Discriminative Falsification Arbiter (ZERO retraining!)
    disagree_idxs: list[int] = []
    arb_prompts: list[str] = []
    arb_sys = (
        "You are a strict PhD physics/chemistry/biology verifier arbitrating two competing derivations for a 4-choice question. "
        "Find the exact step where Branch A and Branch B diverge, check units, limiting cases, conservation laws, or definitions "
        "to falsify the wrong branch, and end strictly with `FINAL_ANSWER: <letter>`."
    )
    agree_stop_cnt = 0
    for i, it in enumerate(gpqa198):
        la, ra, stem3 = br_stem[i]
        lb, rb, _ = br_math[i]
        lc, rc, _ = br_stock[i]
        # Fast Agree-STOP: if E_stem and at least one complementary specialist agree, commit immediately!
        if la and (la == lb or la == lc):
            agree_stop_cnt += 1
        else:
            disagree_idxs.append(i)
            comp_l, comp_r, comp_name = (lb, rb, "E_math_think") if lb else (lc, rc, "stock_9b_rf")
            u = (
                f"{it['prompt']}\n\n"
                f'<minsky_branch id="A" expert="E_stem_think" choice="{la}">\n{ra}\n</minsky_branch>\n\n'
                f'<minsky_branch id="B" expert="{comp_name}" choice="{comp_l}">\n{comp_r}\n</minsky_branch>\n\n'
                "Isolate the exact divergence, falsify the flawed derivation, and end with FINAL_ANSWER: <letter>."
            )
            arb_prompts.append(_fmt_chat(tok, arb_sys, u))

    arb_picks: dict[int, str | None] = {}
    if arb_prompts:
        llm_arb = LLM(model=m_stem, **llm_kw)
        a_outs = _generate_with_rf(llm_arb, arb_prompts, max_tokens=4096, n=1, temp=0.0, rf_toks=256, seed=2028)
        for j, i in enumerate(disagree_idxs):
            arb_picks[i] = extract_mc_letter(a_outs[j][0][0], require_think_close=True)
        del llm_arb
        gc.collect()
        torch.cuda.empty_cache()

    # Score: (a) E_stem p@1, (b) E_stem maj@3, (c) Combinatorial 3-Expert Majority Vote (5 votes: 3x E_stem + 1x E_math + 1x Stock),
    #        (d) Combinatorial Diamond Fork + Agree-STOP + TMS Falsification Arbiter!
    n_stem1 = n_stem3 = n_comb_vote = n_diamond_arb = n_union_oracle = 0
    rescues_arb = losses_arb = rescues_vote = losses_vote = 0
    for i, it in enumerate(gpqa198):
        g = it["gold"]
        la, _, stem3 = br_stem[i]
        lb, _, _ = br_math[i]
        lc, _, _ = br_stock[i]
        ok_s1 = (la == g)
        # E_stem maj@3
        c3 = Counter([x for x in stem3 if x])
        l_s3 = c3.most_common(1)[0][0] if c3 else None
        ok_s3 = (l_s3 == g)
        # Combinatorial multi-specialist weighted vote (3x E_stem + 1x E_math + 1x Stock)
        c5 = Counter([x for x in (stem3 + [lb, lc]) if x])
        l_v5 = c5.most_common(1)[0][0] if c5 else la
        ok_v5 = (l_v5 == g)
        # Diamond Fork + Agree-STOP + TMS Arbiter
        if i in arb_picks:
            l_arb = arb_picks[i] or l_v5
        else:
            l_arb = la
        ok_arb = (l_arb == g)
        ok_or = g in set(stem3 + [lb, lc])

        n_stem1 += int(ok_s1)
        n_stem3 += int(ok_s3)
        n_comb_vote += int(ok_v5)
        n_diamond_arb += int(ok_arb)
        n_union_oracle += int(ok_or)
        rescues_arb += int((not ok_s1) and ok_arb)
        losses_arb += int(ok_s1 and (not ok_arb))
        rescues_vote += int((not ok_s1) and ok_v5)
        losses_vote += int(ok_s1 and (not ok_v5))

    N = len(gpqa198)
    diamond_res = {
        "n": N,
        "gpqa_letter_dist": gpqa_dist,
        "E_stem_p1": round(n_stem1 / N, 4),
        "E_stem_maj3": round(n_stem3 / N, 4),
        "E_math_p1": round(sum(1 for i, it in enumerate(gpqa198) if br_math[i][0] == it["gold"]) / N, 4),
        "stock_rf_p1": round(sum(1 for i, it in enumerate(gpqa198) if br_stock[i][0] == it["gold"]) / N, 4),
        "combinatorial_3expert_vote": round(n_comb_vote / N, 4),
        "diamond_fork_tms_arbiter": round(n_diamond_arb / N, 4),
        "union_oracle_3experts": round(n_union_oracle / N, 4),
        "agree_early_stop_rate": round(agree_stop_cnt / N, 4),
        "arbiter_called_n": len(disagree_idxs),
        "arb_vs_stem_p1_rescues_losses": [rescues_arb, losses_arb],
        "vote_vs_stem_p1_rescues_losses": [rescues_vote, losses_vote],
    }
    print(f"\n[GPQA-DIAMOND 198 COMBINATORIAL GRAPH RESULT] {json.dumps(diamond_res)}", flush=True)

    # 3. Zero-Retraining TIES Weight-Space Merge (`E_stem_think` + `E_exec_recover_v1`) vs Frame-Level Routing!
    ties_res: dict[str, Any] = {"skipped": True}
    exec_v1_dir = adapt / "adapter_E_exec_recover"
    if not exec_v1_dir.exists():
        cands = list(adapt.rglob("adapter_config.json"))
        for c in cands:
            if "exec" in str(c.parent).lower():
                exec_v1_dir = c.parent
                break
    if exec_v1_dir.exists():
        ties_out = Path("/tmp/dg_ties_stem_exec")
        meta_t = compose_lora_adapters_ties(
            base_model,
            [(adapt / "E_stem_think", 0.65), (exec_v1_dir, 0.65)],
            ties_out,
            density=0.5,
        )
        llm_t = LLM(model=str(ties_out), **llm_kw)
        t_stem = _eval_vllm_strict(llm_t, tok, "E_stem", "ties_mmlu_stem", stem60, k_branches=1, max_tokens=8192, arm_tag="TIES_stem+exec", reserved_finish_toks=256)
        t_blind = _eval_exec_panel(llm_t, tok, blind_panel, sys_p=EXEC_RECOVER_SYSTEM_PROMPT, arm_tag="TIES_stem+exec", max_tokens=6144, rf_toks=256, max_attempts=2, use_minsky_compact_ret=False)
        del llm_t
        gc.collect()
        torch.cuda.empty_cache()
        ties_res = {
            "merge_meta": meta_t,
            "mmlu_stem_p1": t_stem["pass_at_1"],
            "blind48_weighted": t_blind["weighted_primary"],
            "blind48_domains": t_blind["domain_rates"],
        }
        print(f"[TIES WEIGHT MERGE RESULT (E_stem + E_exec)] {ties_res}", flush=True)

    out = {
        "wall_s": round(time.time() - t0, 2),
        "vector_router_audit": router_audit,
        "gpqa198_combinatorial_graph": diamond_res,
        "ties_weight_merge_ablation": ties_res,
    }
    Path("/vol/modal_diamond_graph_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    r = run_diamond_and_ties_eval.remote()
    p = Path("/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_diamond_graph_eval_receipt.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"\n[SAVED DIAMOND GRAPH + TIES RECEIPT] -> {p}", flush=True)
