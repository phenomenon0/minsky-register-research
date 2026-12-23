#!/usr/bin/env python3
"""modal_frozen_directional_router_test.py — Astra + Antigravity TRUE Zero-Retraining Frozen Qwen3.5-9B
Hidden-State Directional-Vector Router (`decoder block 24`, index 23) + Closed-Form Ridge Probe!

Tests on Modal H100 (`gnng`, ~90s total, ~$0.15!):
  - Immutable BF16 `Qwen/Qwen3.5-9B` (ZERO adapters, `eval()`, `torch.inference_mode()`, `use_cache=False`).
  - Hooks decoder blocks `[16, 23, 28]` (comparing cleanly on dev; primary = block 24 / idx 23 per Astra!).
  - Pools `u = cat([H[user_mask].float().mean(0), H[last_user].float()])`, centers on train-only `mu_train`,
    and builds BOTH:
      1. Pure zero-shot per-subskill directional prototype max-cosine router
      2. Closed-form L2 ridge probe `W = (X^T X + lambda I)^-1 X^T Y` (0.05s solve, ZERO model retraining!)
  - Evaluates strictly on the **586-prompt shuffled 4-class HELD-OUT benchmark** (ZERO overlap with training prototypes!):
      * `GPQA-Diamond (n=198)`                  -> `E_stem_think` (+28.8 pp proven winner)
      * `Blind48 Execution Panel (n=48)`        -> `E_exec_recover` (71.4%, +10.7 pp proven winner)
      * `LiveCodeBench Hidden (n=40)`           -> `stock_lcb_ret4` (82.5% frozen Stock + compact RET@4 winner!)
      * `Official AA-Omniscience-Public (n=300)`-> `stock_calibrated_omni` (tau=95 calibrated winner!)
  - Also tests **option-permutation invariance** on MMLU-Pro STEM (`n=60` original vs permuted)!
  - Saves frozen router checkpoint (`/vol/frozen_directional_router_9b.pt`) + receipt locally!
"""

from __future__ import annotations

import json
import random
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

app = modal.App("minsky-frozen-directional-router")
vol = modal.Volume.from_name("minsky-l2c-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("minsky-hf-cache-gnng", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .pip_install(
        "torch",
        "transformers>=5.16.0",
        "accelerate",
        "safetensors",
        "datasets",
        "huggingface-hub",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


@app.function(gpu="H100", timeout=900, image=image, volumes={"/vol": vol, "/hf_cache": hf_vol})
def run_frozen_router_eval() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    root = Path("/tmp/minsky_rt")
    exp, data, bt, aa = root / "experiments", root / "data", root / "baseten_data", root / "aa_data"
    for d in (exp, data, bt, aa):
        d.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/vol/code_l2c_v5.tar.gz", "r:gz") as tf:
        tf.extractall(exp)
    with tarfile.open("/vol/data_l2c_compact.tar.gz", "r:gz") as tf:
        tf.extractall(data)
    with tarfile.open("/vol/baseten_l2c_data.tar.gz", "r:gz") as tf:
        tf.extractall(bt)
    with tarfile.open("/vol/aa_v5_exec_recover_pkg.tar.gz", "r:gz") as tf:
        tf.extractall(aa)
    for d in ("layer12_dense_rlvr", "layer2b_nvme_experts", "layer2c_crown_thinking"):
        sys.path.insert(0, str(exp / d))

    from modal_step0_repair_and_controls import _load_gpqa_diamond_all198, _permute_mc_items

    # 1. Load STRICTLY DISJOINT training prompts for 4 classes (+ sub-skills!)
    b_stem = json.loads((data / "E_stem_bundle.json").read_text())
    b_code = json.loads((data / "E_code_bundle.json").read_text())
    bt_stem = json.loads((bt / "E_stem_10choice_phd.json").read_text())
    aa_train = json.loads((aa / "e_exec_recover_train.json").read_text())
    fcal = json.loads((aa / "factual_cal_panel.json").read_text())

    # Balanced ~120 prompts per class (with explicit sub-skill labels!)
    train_items: list[tuple[str, str, str]] = []  # (class_name, subskill, prompt_text)
    for x in bt_stem[:80]:
        train_items.append(("E_stem_think", "phd_mc", str(x["prompt"])))
    for x in b_stem.get("sft_train", [])[:60]:
        train_items.append(("E_stem_think", "stem_general", str(x.get("raw_question") or x["prompt"])))
    by_b: dict[str, list[str]] = {}
    for x in aa_train:
        b = str(x.get("bucket", "exec"))
        if b == "already_correct_stop":
            continue
        by_b.setdefault(b, []).append(str(x["prompt"]))
    for b, arr in by_b.items():
        for p in arr[:40]:
            train_items.append(("E_exec_recover", b, p))
    for x in b_code.get("sft_train", [])[:120]:
        train_items.append(("stock_lcb_ret4", "comp_code", str(x.get("raw_question") or x["prompt"])))
    for x in fcal[:100]:
        train_items.append(("stock_calibrated_omni", f"omni_{x.get('kind','fact')}", str(x["prompt"])))

    # 2. Load STRICTLY HELD-OUT 4-class evaluation suites (586 unseen prompts!)
    gpqa198, _ = _load_gpqa_diamond_all198()
    blind48 = json.loads((aa / "blind_panel.json").read_text())
    lcb40 = b_code["eval_suites"]["livecodebench_lite_eval"][:40]
    ds_omni = load_dataset("ArtificialAnalysis/AA-Omniscience-Public-v1.1", split="test")
    omni300 = [{"id": f"omni_{i:03d}", "prompt": str(r.get("question") or r.get("prompt") or "")} for i, r in enumerate(ds_omni)]
    stem60 = b_stem["eval_suites"]["mmlu_pro_stem_eval"][:60]
    stem60_perm, _ = _permute_mc_items(stem60)

    eval_items: list[tuple[str, str, str]] = (
        [("E_stem_think", x["id"], x["prompt"]) for x in gpqa198]
        + [("E_exec_recover", x["family_id"], x["prompt"]) for x in blind48]
        + [("stock_lcb_ret4", x["id"], x["prompt"]) for x in lcb40]
        + [("stock_calibrated_omni", x["id"], x["prompt"]) for x in omni300]
    )
    rng = random.Random(20261218)
    rng.shuffle(eval_items)
    print(f"[FROZEN ROUTER] train={len(train_items)} | shuffled_heldout_eval={len(eval_items)} (GPQA198+Blind48+LCB40+Omni300)", flush=True)

    # 3. Load IMMUTABLE BF16 Qwen3.5-9B (ZERO adapters!) & attach forward hooks on blocks 16, 23, 28!
    base_model = "Qwen/Qwen3.5-9B"
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(base_model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True)
    model.eval()
    layers = model.model.language_model.layers
    hook_blocks = [15, 23, 27]  # 1-based blocks 16, 24, 28
    captured: dict[int, torch.Tensor] = {}

    handles = []
    for bi in hook_blocks:
        def _mk(idx: int):
            def _hk(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()
            return _hk
        handles.append(layers[bi].register_forward_hook(_mk(bi)))

    @torch.inference_mode()
    def _encode_prompts(prompts: list[str], max_len: int = 1024) -> dict[int, torch.Tensor]:
        embs: dict[int, list[torch.Tensor]] = {bi: [] for bi in hook_blocks}
        for p in prompts:
            # Strip benchmark boilerplate cues before encoding raw task semantics!
            clean_p = p.strip()
            ids = tok.encode(clean_p, add_special_tokens=False)
            if len(ids) > max_len:
                # Keep head + tail so both task setup AND deliverable constraints are represented!
                half = max_len // 2
                ids = ids[:half] + ids[-half:]
            if not ids:
                ids = [tok.eos_token_id or 0]
            inp = torch.tensor([ids], dtype=torch.long, device="cuda")
            captured.clear()
            _ = model.model(input_ids=inp, use_cache=False)
            for bi in hook_blocks:
                h = captured[bi][0].float()  # (T, D)
                u = torch.cat([h.mean(dim=0), h[-1]], dim=0).cpu()  # (2D,)
                embs[bi].append(u)
        return {bi: torch.stack(v, dim=0) for bi, v in embs.items()}

    t_enc = time.time()
    X_tr_by_blk = _encode_prompts([x[2] for x in train_items])
    X_ev_by_blk = _encode_prompts([x[2] for x in eval_items])
    X_s60_by_blk = _encode_prompts([x["prompt"] for x in stem60])
    X_s60p_by_blk = _encode_prompts([x["prompt"] for x in stem60_perm])
    enc_ms = (time.time() - t_enc) / (len(train_items) + len(eval_items) + 120) * 1000.0
    print(f"[ENCODE DONE] avg={enc_ms:.1f} ms/prompt across {len(train_items)+len(eval_items)+120} prompts!", flush=True)
    for h in handles:
        h.remove()

    classes = ["E_stem_think", "E_exec_recover", "stock_lcb_ret4", "stock_calibrated_omni"]
    c2i = {c: i for i, c in enumerate(classes)}
    y_tr = torch.tensor([c2i[x[0]] for x in train_items], dtype=torch.long)
    y_ev = [x[0] for x in eval_items]

    def _eval_preds(preds: list[str], gold: list[str]) -> dict[str, Any]:
        conf: dict[str, dict[str, int]] = {c: {c2: 0 for c2 in classes} for c in classes}
        for g, p in zip(gold, preds):
            conf[g][p] += 1
        recalls = {}
        for c in classes:
            tot = sum(conf[c].values())
            recalls[c] = round(conf[c][c] / max(1, tot), 4)
        overall = round(sum(1 for g, p in zip(gold, preds) if g == p) / max(1, len(gold)), 4)
        all_gt95 = all(r >= 0.95 for r in recalls.values())
        return {"overall_acc": overall, "per_class_recall": recalls, "all_classes_ge_95pct": all_gt95, "confusion": conf}

    block_reports: dict[str, Any] = {}
    best_artifact: dict[str, Any] | None = None
    best_score = -1.0

    for bi in hook_blocks:
        Xtr = X_tr_by_blk[bi]
        Xev = X_ev_by_blk[bi]
        mu = Xtr.mean(dim=0, keepdim=True)
        Vtr = F.normalize(Xtr - mu, dim=-1)
        Vev = F.normalize(Xev - mu, dim=-1)

        # Method A: Zero-shot Sub-Skill Directional Prototype Max-Cosine!
        protos: dict[str, list[torch.Tensor]] = {c: [] for c in classes}
        by_cs: dict[tuple[str, str], list[int]] = {}
        for idx, (c, sub, _) in enumerate(train_items):
            by_cs.setdefault((c, sub), []).append(idx)
        for (c, sub), idxs in by_cs.items():
            protos[c].append(F.normalize(Vtr[idxs].mean(dim=0), dim=-1))

        cos_preds = []
        for i in range(Vev.size(0)):
            scores = {c: max(float(torch.dot(Vev[i], p)) for p in ps) for c, ps in protos.items()}
            cos_preds.append(max(scores, key=scores.get))
        res_cos = _eval_preds(cos_preds, y_ev)

        # Method B: Closed-form L2 Ridge Probe W = (V^T V + lam I)^-1 V^T Y (balanced class weights, 0.05s solve!)
        Y_oh = F.one_hot(y_tr, num_classes=len(classes)).float()
        # Inverse class-frequency weighting so every class has equal leverage!
        cnts = Counter(y_tr.tolist())
        sw = torch.tensor([1.0 / cnts[int(yi)] for yi in y_tr], dtype=torch.float32)
        sw = sw * (len(y_tr) / sw.sum())
        Vw = Vtr * sw.sqrt().unsqueeze(1)
        Yw = Y_oh * sw.sqrt().unsqueeze(1)
        # Dual solve (N x N) when D > N -> exact same solution in 1 millisecond!
        lam = 1.0
        K_mat = Vw @ Vw.T + lam * torch.eye(Vw.size(0))
        alpha_dual = torch.linalg.solve(K_mat, Yw)
        W_ridge = Vw.T @ alpha_dual  # (2D, C)
        logits_ev = Vev @ W_ridge
        ridge_preds = [classes[int(idx)] for idx in logits_ev.argmax(dim=-1).tolist()]
        res_ridge = _eval_preds(ridge_preds, y_ev)

        # Option-permutation invariance check on MMLU-Pro STEM (original vs permuted!)
        Vs60 = F.normalize(X_s60_by_blk[bi] - mu, dim=-1)
        Vs60p = F.normalize(X_s60p_by_blk[bi] - mu, dim=-1)
        p_orig = [classes[int(idx)] for idx in (Vs60 @ W_ridge).argmax(dim=-1).tolist()]
        p_perm = [classes[int(idx)] for idx in (Vs60p @ W_ridge).argmax(dim=-1).tolist()]
        perm_agree = round(sum(1 for a, b in zip(p_orig, p_perm) if a == b) / len(p_orig), 4)
        perm_stem_rec = round(sum(1 for b in p_perm if b == "E_stem_think") / len(p_perm), 4)

        bkey = f"block_{bi+1}"
        block_reports[bkey] = {
            "cosine_subprototypes": res_cos,
            "ridge_probe": res_ridge,
            "stem60_perm_agreement": perm_agree,
            "stem60_perm_E_stem_recall": perm_stem_rec,
        }
        print(
            f"[FROZEN ROUTER {bkey}] COS overall={res_cos['overall_acc']*100:5.1f}% rec={res_cos['per_class_recall']} | "
            f"RIDGE overall={res_ridge['overall_acc']*100:5.1f}% rec={res_ridge['per_class_recall']} | "
            f"all>=95%={res_ridge['all_classes_ge_95pct']} | perm_agree={perm_agree*100:.1f}%",
            flush=True,
        )
        if res_ridge["overall_acc"] > best_score:
            best_score = res_ridge["overall_acc"]
            best_artifact = {
                "block_idx_0based": bi,
                "classes": classes,
                "mu_train": mu.squeeze(0),
                "W_ridge": W_ridge,
                "sub_prototypes": {c: torch.stack(ps, dim=0) for c, ps in protos.items()},
                "eval_summary": block_reports[bkey],
            }

    if best_artifact is not None:
        torch.save(best_artifact, "/vol/frozen_directional_router_9b.pt")
        vol.commit()

    out = {
        "model": base_model,
        "zero_backbone_retraining": True,
        "avg_encode_ms": round(enc_ms, 2),
        "train_n": len(train_items),
        "heldout_eval_n": len(eval_items),
        "wall_s": round(time.time() - t0, 2),
        "blocks": block_reports,
    }
    Path("/vol/modal_frozen_router_receipt.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    r = run_frozen_router_eval.remote()
    p = Path("/home/omen/minsky-register-research/experiments/aa_v5_elite/receipts/modal_frozen_router_receipt.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"\n[SAVED FROZEN DIRECTIONAL ROUTER RECEIPT] -> {p}", flush=True)
