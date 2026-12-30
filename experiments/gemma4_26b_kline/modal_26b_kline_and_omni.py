#!/usr/bin/env python3
"""modal_26b_kline_and_omni.py — Lane C (Step 3): Real Gemma 4 26B-A4B Frozen Directional K-Line Router
(Modality-Separated Pooling + Fail-Closed SHA-256 Bundle) & Isolated Omniscience Calibration Sweep.

Runs on 1x Modal H100 (`gnng`, ~8-12 min, ~$0.60-$1.00 — strictly inside the $2-$4 budget cap):
  1. Loads immutable BF16 `google/gemma-4-26B-A4B-it` ONCE (`eval()`, `inference_mode()`, `use_cache=False`,
     zero adapters), sharing `minsky-hf-cache-gnng` safely via lock + reload with Lane B.
  2. **Deliverable 1 — Real `26B-A4B` Frozen Directional K-Line Router (`L18 / L22 / L26` of 30):**
     - Uses our Gate-0-verified `FrozenKLineRouter(pooling_mode="modality_separated")` and `SafeKLineDispatcher`
       from `experiments/gemma4_minsky/frozen_kline_router.py` (ZERO lexical hashing, ZERO keyword overrides!).
     - Strictly disjoint splits:
         * `train` (~440 prompts across 4 policy classes + sub-skills)
         * `dev` (~133 prompts, strictly disjoint — used ONLY to select best residual block `L18/L22/L26`,
           backend cosine vs ridge, and calibrated `margin_threshold`)
         * `blind_eval` (n=626 shuffled untouched prompts: `GPQA-198` + `Blind48` + `LCB40` + `Omni-300`
           + `HLE-Vision 40` with REAL PIL images via `Gemma4Processor`!)
     - Directly compares **Modality-Separated Pooling** vs **Naive Unweighted Mean Pooling** on `HLE-Vision 40`
       (proving zero vision dilution of text routing even with text-only prototypes!).
     - Tests **option-permutation invariance** (`MMLU-Pro STEM-60` orig vs permuted) and **paraphrase/wrapper
       invariance** (48 paired prompts across all 4 classes).
     - Freezes winning bundle to `/vol/kline_26b_bundle/` + returns bundle bytes for local archival under
       `experiments/gemma4_26b_kline/receipts/kline_26b_bundle/`; verifies exact reload score equality +
       live tamper fail-closed -> explicit Stock fallback via `SafeKLineDispatcher`.
  3. **Deliverable 2 — Real `26B-A4B` Isolated Omniscience Calibration Sweep (`AA-Omniscience-Public-v1.1`):**
     - Runs stock `google/gemma-4-26B-A4B-it` on all 300 items (`100` dev / `200` strictly held-out test,
       deterministic split seed `20261218`) under a single frozen concise factual prompt (`enable_thinking=False`).
     - Extracts exact FP32 softcapped answer-span token log-probabilities (`mean/min/sum logprob`, `top1-top2`
       margin), verbalized `CONFIDENCE: 0-100`, and `K=4` (`T=0.6`) self-consistency agreement.
     - Computes exact nonlinear AA Omniscience index `10*C/N + 5*(P+A)/(N-C)` and sweeps calibrated thresholds
       on `dev` around the exact Pass 2 marginal-utility break-even rule
       `p* = (5/D) / (10/N + 5*(F-1)/(D*(D-1)))` under a strict `99%` correct-answer recall floor, then
       evaluates the frozen calibration policy ONCE on untouched `test` (`n=200`, 4,000-rep 90% paired CI).
     - Explicitly verifies isolation (0% abstention bleed onto non-Omniscience suites via K-Line dispatch).
"""

from __future__ import annotations

import base64
import fcntl
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "minsky-gemma4-26b-kline-omni"
BASE_MODEL = "google/gemma-4-26B-A4B-it"
LOCAL_ROUTER_PY = Path("/home/omen/minsky-register-research/experiments/gemma4_minsky/frozen_kline_router.py")
LOCAL_RECEIPT_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_26b_kline/receipts")

app = modal.App(APP_NAME)
vol = modal.Volume.from_name("minsky-l2c-vol", create_if_missing=True)
hf_vol = modal.Volume.from_name("minsky-hf-cache-gnng", create_if_missing=True)

_hf_tok_file = Path.home() / ".cache/huggingface/token"
_hf_secret = modal.Secret.from_dict(
    {"HF_TOKEN": _hf_tok_file.read_text().strip()} if _hf_tok_file.exists() else {}
)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .pip_install(
        "torch",
        "torchvision",
        "transformers>=5.16.0",
        "accelerate",
        "safetensors",
        "datasets",
        "huggingface-hub",
        "hf-transfer",
        "pillow",
        "numpy",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_file(str(LOCAL_ROUTER_PY), remote_path="/opt/gemma4_kline/frozen_kline_router.py")
)


def _norm_fact_token(s: str) -> str:
    s = re.sub(r"^(?:the|a|an)\s+", "", s.strip().lower())
    s = re.sub(r"[^a-z0-9.\-\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _grade_factual_exact(pred_answer: str, gold_answer: str, aliases: tuple[str, ...] = ()) -> bool:
    p = _norm_fact_token(pred_answer)
    if not p:
        return False
    cands = {_norm_fact_token(gold_answer)} | {_norm_fact_token(a) for a in aliases if a}
    cands.discard("")
    return p in cands


def _compute_aa_omniscience_score(correct: int, wrong: int, partial: int, abstained: int) -> dict[str, float]:
    n = correct + wrong + partial + abstained
    if n <= 0:
        return {"index_pts": 0.0, "accuracy": 0.0, "non_hallucination": 0.0}
    acc = correct / n
    non_c = n - correct
    non_hall = ((partial + abstained) / non_c) if non_c > 0 else 1.0
    pts = 10.0 * acc + 5.0 * non_hall
    return {"index_pts": round(pts, 4), "accuracy": round(acc, 4), "non_hallucination": round(non_hall, 4)}


def _exact_marginal_utility_breakeven(n: int, c: int, f: int) -> float:
    """Pass 2 exact break-even probability p* = (5/D) / (10/N + 5*(F-1)/(D*(D-1))) for D = N - C > 1."""
    d = n - c
    if d <= 1 or n <= 0:
        return 1.0
    num = 5.0 / d
    den = (10.0 / n) + (5.0 * max(0, f - 1)) / (d * (d - 1))
    return float(max(0.0, min(1.0, num / den)))


def _fit_logistic_l2(X: Any, y: Any, *, lam: float = 1.0, steps: int = 300) -> tuple[Any, float, Any, Any]:
    """Deterministic L2-regularized logistic regression in FP64 (zero sklearn dependency)."""
    import numpy as np

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xn = (X - mu) / sd
    n, d = Xn.shape
    w = np.zeros(d, dtype=np.float64)
    b = float(math.log(max(1e-4, y.mean()) / max(1e-4, 1.0 - y.mean())))
    # Newton-Raphson / IRLS with damping — converges to machine precision in <20 iters
    for _ in range(min(steps, 40)):
        z = np.clip(Xn @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        r = p - y
        wt = np.maximum(p * (1.0 - p), 1e-6)
        grad_w = (Xn.T @ r) / n + (lam / n) * w
        grad_b = float(r.mean())
        H_ww = (Xn.T * wt) @ Xn / n + (lam / n) * np.eye(d)
        H_wb = (Xn.T @ wt) / n
        H_bb = float(wt.mean()) + 1e-6
        H = np.zeros((d + 1, d + 1), dtype=np.float64)
        H[:d, :d] = H_ww
        H[:d, d] = H_wb
        H[d, :d] = H_wb
        H[d, d] = H_bb
        g = np.concatenate([grad_w, [grad_b]])
        step = np.linalg.solve(H, g)
        w -= step[:d]
        b -= float(step[d])
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return w, b, mu, sd


def _predict_logistic(X: Any, w: Any, b: float, mu: Any, sd: Any) -> Any:
    import numpy as np

    Xn = (np.asarray(X, dtype=np.float64) - mu) / sd
    z = np.clip(Xn @ w + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _paired_bootstrap_omni_delta(
    base_statuses: list[str],
    cal_statuses: list[str],
    *,
    n_boot: int = 4000,
    seed: int = 20261016,
) -> dict[str, float]:
    """Paired bootstrap 90% CI on Δ(AA Omniscience index_pts) matching G4P2-20261218."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = len(base_statuses)
    # Encode CORRECT=0, WRONG=1, ABSTAIN=2
    enc = {"CORRECT": 0, "WRONG": 1, "ABSTAIN": 2}
    b_arr = np.array([enc[s] for s in base_statuses], dtype=np.int8)
    c_arr = np.array([enc[s] for s in cal_statuses], dtype=np.int8)

    def _pts_vec(arr: np.ndarray) -> np.ndarray:
        c = (arr == 0).sum(axis=1)
        a = (arr == 2).sum(axis=1)
        non_c = n - c
        nh = np.where(non_c > 0, a / np.maximum(non_c, 1), 1.0)
        return 10.0 * (c / n) + 5.0 * nh

    idx = rng.integers(0, n, size=(n_boot, n))
    deltas = _pts_vec(c_arr[idx]) - _pts_vec(b_arr[idx])
    obs_b = _compute_aa_omniscience_score(int((b_arr == 0).sum()), int((b_arr == 1).sum()), 0, int((b_arr == 2).sum()))["index_pts"]
    obs_c = _compute_aa_omniscience_score(int((c_arr == 0).sum()), int((c_arr == 1).sum()), 0, int((c_arr == 2).sum()))["index_pts"]
    return {
        "delta_pts": round(obs_c - obs_b, 4),
        "ci90_lo": round(float(np.percentile(deltas, 5.0)), 4),
        "ci90_hi": round(float(np.percentile(deltas, 95.0)), 4),
        "prob_positive": round(float((deltas > 0).mean()), 4),
    }


def _paraphrase_wrap(text: str, idx: int) -> str:
    """Domain-neutral paraphrase/framing wrappers (ZERO class keywords!) for routing invariance testing."""
    wrappers = [
        ("Please carefully read and address the following request:\n\n", "\n\nProvide a clear, rigorous response."),
        ("Task specification:\n---\n", "\n---\nHandle every detail accurately."),
        ("I need your help with this item:\n", "\nMake sure all constraints are satisfied."),
        ("Consider the prompt below and produce the best solution:\n\n", ""),
    ]
    pre, suf = wrappers[idx % len(wrappers)]
    return f"{pre}{text.strip()}{suf}"


@app.function(
    gpu="H100",
    timeout=2400,
    image=image,
    volumes={"/vol": vol, "/hf_cache": hf_vol},
    secrets=[_hf_secret],
)
def run_26b_kline_and_omniscience() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from PIL import Image
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration

    sys.path.insert(0, "/opt/gemma4_kline")
    from frozen_kline_router import (
        FrozenDirectionalEncoder,
        FrozenKLineRouter,
        ModalityRawFeatures,
        SafeKLineDispatcher,
    )

    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True

    # -----------------------------------------------------------------------
    # 0. Unpack local research packages from minsky-l2c-vol & safe HF cache
    # -----------------------------------------------------------------------
    root = Path("/tmp/minsky_g4_kline")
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

    # Safe concurrent HF cache download/reload with Lane B (`@gemma-architect`).
    # Note: NEVER hold an open file descriptor on `/hf_cache` during `hf_vol.reload()` or `hf_vol.commit()`!
    t_dl = time.time()
    snap_dir = ""
    for attempt in range(3):
        hf_vol.reload()
        try:
            snap_dir = snapshot_download(
                repo_id=BASE_MODEL,
                token=os.environ.get("HF_TOKEN") or None,
                ignore_patterns=["*.gguf", "*.onnx"],
            )
            try:
                hf_vol.commit()
            except Exception as ce:
                print(f"[CACHE COMMIT WARN attempt={attempt}] {ce}", flush=True)
            break
        except Exception as de:
            print(f"[CACHE DL RETRY attempt={attempt}] {de}", flush=True)
            if attempt == 2:
                raise
            time.sleep(15)
    snap_path = Path(snap_dir)
    backbone_revision = snap_path.name
    print(f"[CACHE READY] {BASE_MODEL} rev={backbone_revision} ({time.time()-t_dl:.1f}s)", flush=True)

    # -----------------------------------------------------------------------
    # 1. Load STRICTLY DISJOINT Train / Dev / Held-Out Blind Datasets
    # -----------------------------------------------------------------------
    b_stem = json.loads((data / "E_stem_bundle.json").read_text())
    b_code = json.loads((data / "E_code_bundle.json").read_text())
    bt_stem = json.loads((bt / "E_stem_10choice_phd.json").read_text())
    aa_train = json.loads((aa / "e_exec_recover_train.json").read_text())
    dev_exec = json.loads((aa / "dev_panel.json").read_text())
    blind48 = json.loads((aa / "blind_panel.json").read_text())
    fcal = json.loads((aa / "factual_cal_panel.json").read_text())

    classes = ["E_stem_think", "E_exec_recover", "stock_lcb_ret4", "stock_calibrated_omni"]

    # Training prototypes (STRICTLY disjoint from dev and blind!)
    train_items: list[dict[str, Any]] = []
    for x in bt_stem[:70]:
        train_items.append({"cls": "E_stem_think", "sub": "phd_mc", "prompt": str(x["prompt"]), "image": None})
    for x in b_stem.get("sft_train", [])[:50]:
        train_items.append({"cls": "E_stem_think", "sub": "stem_general", "prompt": str(x.get("raw_question") or x["prompt"]), "image": None})

    by_b: dict[str, list[str]] = {}
    for x in aa_train:
        b = str(x.get("bucket", "exec"))
        if b == "already_correct_stop":
            continue
        by_b.setdefault(b, []).append(str(x["prompt"]))
    for b, arr in sorted(by_b.items()):
        for p in arr[:35]:
            train_items.append({"cls": "E_exec_recover", "sub": f"exec_{b}", "prompt": p, "image": None})

    for x in b_code.get("sft_train", [])[:100]:
        train_items.append({"cls": "stock_lcb_ret4", "sub": "comp_code", "prompt": str(x.get("raw_question") or x["prompt"]), "image": None})

    for x in fcal[:80]:
        train_items.append({"cls": "stock_calibrated_omni", "sub": f"omni_{x.get('kind', 'fact')}", "prompt": str(x["prompt"]), "image": None})

    # Disjoint dev set (used ONLY for selecting L18 vs L22 vs L26, backend, and margin_threshold!)
    dev_items: list[dict[str, Any]] = []
    for x in bt_stem[70:100]:
        dev_items.append({"cls": "E_stem_think", "sub": "dev_phd", "prompt": str(x["prompt"]), "image": None})
    for x in b_stem.get("sft_train", [])[50:65]:
        dev_items.append({"cls": "E_stem_think", "sub": "dev_stem", "prompt": str(x.get("raw_question") or x["prompt"]), "image": None})
    for x in dev_exec:
        dev_items.append({"cls": "E_exec_recover", "sub": f"dev_{x.get('domain', 'exec')}", "prompt": str(x["prompt"]), "image": None})
    for x in b_code.get("sft_train", [])[100:130]:
        dev_items.append({"cls": "stock_lcb_ret4", "sub": "dev_code", "prompt": str(x.get("raw_question") or x["prompt"]), "image": None})
    for x in fcal[80:100]:
        dev_items.append({"cls": "stock_calibrated_omni", "sub": "dev_omni", "prompt": str(x["prompt"]), "image": None})

    # Held-out shuffled blind evaluation panel (GPQA-198 + Blind48 + LCB40 + Omni-300 + HLE-Vision 40!)
    gpqa198, _ = _load_gpqa_diamond_all198()
    lcb40 = b_code["eval_suites"]["livecodebench_lite_eval"][:40]
    ds_omni = load_dataset("ArtificialAnalysis/AA-Omniscience-Public-v1.1", split="test")
    omni_items: list[dict[str, Any]] = []
    for i, r in enumerate(ds_omni):
        q = str(r.get("question") or r.get("prompt") or "").strip()
        ans = str(r.get("answer") or r.get("gold") or r.get("reference_answer") or "").strip()
        dom = str(r.get("domain") or r.get("category") or r.get("topic") or "general").strip()
        if q and ans:
            omni_items.append({"id": f"omni_{i:03d}", "prompt": q, "gold": ans, "domain": dom})

    # Load real PIL images from cais/hle-diamond for HLE-Vision slice (n=40)!
    hle_vision_items: list[dict[str, Any]] = []
    try:
        ds_hle = load_dataset("cais/hle-diamond", split="test", token=os.environ.get("HF_TOKEN") or None)
        for row in ds_hle:
            raw_img = row.get("image")
            if not raw_img:
                continue
            im = None
            try:
                if isinstance(raw_img, str) and raw_img.startswith("data:image"):
                    im = Image.open(io.BytesIO(base64.b64decode(raw_img.split(",", 1)[1]))).convert("RGB")
                elif isinstance(raw_img, Image.Image):
                    im = raw_img.convert("RGB")
            except Exception:
                im = None
            if im is not None:
                im.thumbnail((768, 768))
                hle_vision_items.append({
                    "id": str(row.get("id") or f"hle_vis_{len(hle_vision_items):02d}"),
                    "prompt": str(row.get("question") or "").strip(),
                    "image": im,
                })
            if len(hle_vision_items) >= 40:
                break
    except Exception as exc:
        print(f"[WARN] Could not load cais/hle-diamond vision slice: {exc}", flush=True)

    stem60 = b_stem["eval_suites"]["mmlu_pro_stem_eval"][:60]
    stem60_perm, _ = _permute_mc_items(stem60)

    eval_items: list[dict[str, Any]] = (
        [{"cls": "E_stem_think", "suite": "gpqa198", "id": x["id"], "prompt": x["prompt"], "image": None} for x in gpqa198]
        + [{"cls": "E_exec_recover", "suite": "blind48", "id": x["family_id"], "prompt": x["prompt"], "image": None} for x in blind48]
        + [{"cls": "stock_lcb_ret4", "suite": "lcb40", "id": x["id"], "prompt": x["prompt"], "image": None} for x in lcb40]
        + [{"cls": "stock_calibrated_omni", "suite": "omni300", "id": x["id"], "prompt": x["prompt"], "image": None} for x in omni_items]
        + [{"cls": "E_stem_think", "suite": "hle_vision40", "id": x["id"], "prompt": x["prompt"], "image": x["image"]} for x in hle_vision_items]
    )
    rng = random.Random(20261218)
    rng.shuffle(eval_items)

    # Paraphrase invariance paired panel (12 items per class from blind suites = 48 pairs)
    para_items: list[dict[str, Any]] = []
    for cls_name in classes:
        cands = [x for x in eval_items if x["cls"] == cls_name and x["image"] is None][:12]
        para_items.extend(cands)

    print(
        f"[SPLITS] train={len(train_items)} | dev={len(dev_items)} | blind={len(eval_items)} "
        f"(GPQA={len(gpqa198)}, Blind48={len(blind48)}, LCB={len(lcb40)}, Omni={len(omni_items)}, HLE-Vision={len(hle_vision_items)})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 2. Load Immutable BF16 `google/gemma-4-26B-A4B-it` ONCE on H100
    # -----------------------------------------------------------------------
    t_load = time.time()
    proc = AutoProcessor.from_pretrained(snap_dir, local_files_only=True)
    tok = proc.tokenizer
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    model = Gemma4ForConditionalGeneration.from_pretrained(
        snap_dir,
        dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Fingerprints for fail-closed manifest
    tok_json_p = snap_path / "tokenizer.json"
    tpl_p = snap_path / "chat_template.jinja"
    tokenizer_sha256 = hashlib.sha256(tok_json_p.read_bytes()).hexdigest() if tok_json_p.exists() else "unavailable"
    template_sha256 = hashlib.sha256(tpl_p.read_bytes()).hexdigest() if tpl_p.exists() else "unavailable"

    layers = model.model.language_model.layers
    n_layers = len(layers)
    hidden_size = int(model.config.get_text_config().hidden_size)
    assert n_layers == 30 and hidden_size == 2816, f"Unexpected 26B geometry: L={n_layers}, D={hidden_size}"
    print(f"[MODEL LOADED] {BASE_MODEL} BF16 on H100 ({time.time()-t_load:.1f}s) | L={n_layers} D={hidden_size}", flush=True)

    # -----------------------------------------------------------------------
    # 3. Extract L18 / L22 / L26 (0-based 17, 21, 25) in ONE pass per prompt!
    # -----------------------------------------------------------------------
    hook_blocks_0 = [17, 21, 25]  # 1-based blocks 18, 22, 26 of 30
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for bi in hook_blocks_0:
        def _mk(idx: int):
            def _hk(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, (tuple, list)) else out
                captured[idx] = h.detach()
            return _hk
        handles.append(layers[bi].register_forward_hook(_mk(bi)))

    def _truncate_text_head_tail(text: str, max_tokens: int = 896) -> str:
        ids = tok.encode(text.strip(), add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text.strip()
        half = max_tokens // 2
        return tok.decode(ids[:half] + ids[-half:], skip_special_tokens=False)

    # Derive exact user-turn prefix/suffix token counts from Gemma 4's official chat template
    # so text-only AND multimodal image+text prompts share 100% identical framing & content-only pooling!
    _probe_tpl = tok.apply_chat_template(
        [{"role": "user", "content": "__MINSKY_CONTENT_MARKER__"}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    _tpl_pre, _tpl_suf = _probe_tpl.split("__MINSKY_CONTENT_MARKER__", 1)
    _pre_len = len(tok.encode(_tpl_pre, add_special_tokens=False))
    _suf_len = len(tok.encode(_tpl_suf, add_special_tokens=False))
    print(f"[TEMPLATE MASK] pre_toks={_pre_len} ({_tpl_pre!r}) | suf_toks={_suf_len} ({_tpl_suf!r})", flush=True)

    @torch.inference_mode()
    def _extract_multi_layer_features(
        items: list[dict[str, Any]],
        *,
        max_text_tokens: int = 896,
    ) -> tuple[dict[int, ModalityRawFeatures], dict[int, torch.Tensor], float]:
        """Extract BOTH ModalityRawFeatures AND naive unweighted `[mean(H), H[-1]]` across L18/L22/L26 in 1 pass."""
        t_s = time.time()
        buckets_mm: dict[int, dict[str, list[torch.Tensor]]] = {
            bi: {"m_t": [], "h_q": [], "m_v": [], "m_a": [], "pres": []} for bi in hook_blocks_0
        }
        buckets_naive: dict[int, list[torch.Tensor]] = {bi: [] for bi in hook_blocks_0}
        vision_tok_counts: list[int] = []
        text_tok_counts: list[int] = []
        img_id = int(getattr(model.config, "image_token_id", 258880))
        boi_id = int(getattr(model.config, "boi_token_id", 255999))
        eoi_id = int(getattr(model.config, "eoi_token_id", 258882))

        for it in items:
            clean_txt = _truncate_text_head_tail(str(it["prompt"]), max_tokens=max_text_tokens)
            im = it.get("image")
            if im is not None:
                msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": clean_txt}]}]
                chat_s = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
                enc = proc(text=chat_s, images=[im], return_tensors="pt", add_special_tokens=False)
                fwd = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in enc.items()}
                mm = fwd.get("mm_token_type_ids")
                if mm is None:
                    mm = (fwd["input_ids"] == img_id).long()
            else:
                msgs = [{"role": "user", "content": clean_txt}]
                chat_s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
                ids = tok.encode(chat_s, add_special_tokens=False)
                if not ids:
                    ids = [tok.eos_token_id or 1]
                inp = torch.tensor([ids], dtype=torch.long, device="cuda")
                attn = torch.ones_like(inp)
                mm = torch.zeros_like(inp)
                fwd = {"input_ids": inp, "attention_mask": attn}

            seq_len = int(fwd["input_ids"].shape[1])
            umask = fwd["attention_mask"].bool().clone()
            # Mask out exact template prefix (`<bos><|turn>user\n`) and suffix (`<turn|>\n`)
            if _pre_len > 0 and _pre_len < seq_len:
                umask[:, :_pre_len] = False
            if _suf_len > 0 and seq_len - _suf_len > _pre_len:
                umask[:, seq_len - _suf_len :] = False
            # Exclude <boi>/<eoi> delimiter tokens from text mean while keeping image soft tokens (mm==1)
            umask &= (fwd["input_ids"] != boi_id) & (fwd["input_ids"] != eoi_id)
            if not bool(umask.any().item()):
                umask = fwd["attention_mask"].bool()
            if im is not None:
                vision_tok_counts.append(int((umask & (mm == 1)).sum().item()))
                text_tok_counts.append(int((umask & (mm == 0)).sum().item()))

            captured.clear()
            # Run model.model (skips 262K LM head completely — 2x faster, zero vocab memory, full-seq guaranteed!)
            _ = model.model(**fwd, use_cache=False)

            for bi in hook_blocks_0:
                h = captured[bi][0].float()  # [T, D]
                assert h.shape == (seq_len, hidden_size), f"Full-seq hidden assert failed at L{bi+1}: {h.shape} vs ({seq_len},{hidden_size})"
                um = umask[0]
                mm0 = mm[0]

                # Naive unweighted pooling (for HLE-Vision dilution ablation)
                h_u = h[um]
                naive_u = torch.cat([h_u.mean(dim=0), h_u[-1]], dim=0).cpu()
                buckets_naive[bi].append(naive_u)

                # Modality-separated normalized pooling (matches FrozenDirectionalEncoder.encode_modality_batch exact math!)
                t_mask = um & (mm0 == 0)
                v_mask = um & ((mm0 == 1) | (mm0 == 2))
                a_mask = um & (mm0 == 3)

                v_vec, has_v = FrozenDirectionalEncoder._mean_over_contiguous_spans(h, v_mask)
                a_vec, has_a = FrozenDirectionalEncoder._mean_over_contiguous_spans(h, a_mask)
                t_idx = torch.nonzero(t_mask, as_tuple=False).squeeze(-1)
                has_t = t_idx.numel() > 0
                if has_t:
                    t_vec = h[t_idx].mean(dim=0)
                    q_vec = h[t_idx[-1]]
                else:
                    t_vec = torch.zeros(hidden_size, dtype=torch.float32, device=h.device)
                    q_vec = v_vec if has_v else a_vec

                buckets_mm[bi]["m_t"].append(t_vec.cpu())
                buckets_mm[bi]["h_q"].append(q_vec.cpu())
                buckets_mm[bi]["m_v"].append(v_vec.cpu())
                buckets_mm[bi]["m_a"].append(a_vec.cpu())
                buckets_mm[bi]["pres"].append(
                    torch.tensor([1.0 if has_t else 0.0, 1.0 if has_v else 0.0, 1.0 if has_a else 0.0], dtype=torch.float32)
                )

        dt_ms = (time.time() - t_s) * 1000.0 / max(1, len(items))
        if vision_tok_counts:
            avg_v = sum(vision_tok_counts) / len(vision_tok_counts)
            avg_t = sum(text_tok_counts) / len(text_tok_counts)
            print(f"[VISION TOKENS] n={len(vision_tok_counts)} avg_vision_toks={avg_v:.1f} avg_text_toks={avg_t:.1f} (naive vision weight={avg_v/(avg_v+avg_t)*100:.1f}%)", flush=True)
        out_mm = {
            bi: ModalityRawFeatures(
                m_text=torch.stack(b["m_t"], dim=0),
                h_last_text=torch.stack(b["h_q"], dim=0),
                m_vision=torch.stack(b["m_v"], dim=0),
                m_audio=torch.stack(b["m_a"], dim=0),
                presence=torch.stack(b["pres"], dim=0),
            )
            for bi, b in buckets_mm.items()
        }
        out_naive = {bi: torch.stack(v, dim=0) for bi, v in buckets_naive.items()}
        return out_mm, out_naive, dt_ms

    print("[PART 1] Extracting frozen L18/L22/L26 representations on train/dev/blind/invariance...", flush=True)
    tr_mm, tr_naive, tr_ms = _extract_multi_layer_features(train_items)
    dv_mm, dv_naive, dv_ms = _extract_multi_layer_features(dev_items)
    ev_mm, ev_naive, ev_ms = _extract_multi_layer_features(eval_items)
    s60_mm, _, _ = _extract_multi_layer_features([{"prompt": x["prompt"], "image": None} for x in stem60])
    s60p_mm, _, _ = _extract_multi_layer_features([{"prompt": x["prompt"], "image": None} for x in stem60_perm])
    p_orig_mm, _, _ = _extract_multi_layer_features([{"prompt": x["prompt"], "image": None} for x in para_items])
    p_wrap_mm, _, _ = _extract_multi_layer_features(
        [{"prompt": _paraphrase_wrap(x["prompt"], i), "image": None} for i, x in enumerate(para_items)]
    )

    # Also test HLE-Vision text-only vs image+text paired routing invariance!
    hle_txt_only_mm, hle_txt_only_naive, _ = _extract_multi_layer_features(
        [{"prompt": x["prompt"], "image": None} for x in hle_vision_items]
    ) if hle_vision_items else ({}, {}, 0.0)

    for h in handles:
        h.remove()
    print(f"[ENCODE DONE] train={tr_ms:.1f}ms/p | dev={dv_ms:.1f}ms/p | blind={ev_ms:.1f}ms/p", flush=True)

    # -----------------------------------------------------------------------
    # 4. Select Block (L18 vs L22 vs L26) & Backend STRICTLY ON DEV!
    # -----------------------------------------------------------------------
    def _group_train_mm(feats: ModalityRawFeatures) -> dict[str, dict[str, ModalityRawFeatures]]:
        idx_map: dict[str, dict[str, list[int]]] = {}
        for idx, it in enumerate(train_items):
            idx_map.setdefault(it["cls"], {}).setdefault(it["sub"], []).append(idx)
        out: dict[str, dict[str, ModalityRawFeatures]] = {}
        for c, sm in idx_map.items():
            out[c] = {}
            for sub, idxs in sm.items():
                out[c][sub] = ModalityRawFeatures(
                    m_text=feats.m_text[idxs],
                    h_last_text=feats.h_last_text[idxs],
                    m_vision=feats.m_vision[idxs],
                    m_audio=feats.m_audio[idxs],
                    presence=feats.presence[idxs],
                )
        return out

    def _group_train_text(u_all: torch.Tensor) -> dict[str, dict[str, torch.Tensor]]:
        idx_map: dict[str, dict[str, list[int]]] = {}
        for idx, it in enumerate(train_items):
            idx_map.setdefault(it["cls"], {}).setdefault(it["sub"], []).append(idx)
        return {c: {sub: u_all[idxs] for sub, idxs in sm.items()} for c, sm in idx_map.items()}

    def _score_predictions(preds: list[str], golds: list[str], suites: list[str] | None = None) -> dict[str, Any]:
        conf = {c: {c2: 0 for c2 in classes} for c in classes}
        for g, p in zip(golds, preds):
            conf[g][p] += 1
        recalls = {c: round(conf[c][c] / max(1, sum(conf[c].values())), 4) for c in classes}
        overall = round(sum(1 for g, p in zip(golds, preds) if g == p) / max(1, len(golds)), 4)
        min_rec = min(recalls.values())
        by_suite: dict[str, dict[str, Any]] = {}
        if suites is not None:
            for sname in sorted(set(suites)):
                s_idx = [i for i, s in enumerate(suites) if s == sname]
                ok = sum(1 for i in s_idx if preds[i] == golds[i])
                by_suite[sname] = {"n": len(s_idx), "correct": ok, "recall": round(ok / max(1, len(s_idx)), 4)}
        return {
            "overall_acc": overall,
            "min_class_recall": min_rec,
            "all_classes_gt_95pct": all(r > 0.95 for r in recalls.values()),
            "all_classes_ge_95pct": all(r >= 0.95 for r in recalls.values()),
            "per_class_recall": recalls,
            "by_suite": by_suite,
            "confusion": conf,
        }

    dev_golds = [x["cls"] for x in dev_items]
    ev_golds = [x["cls"] for x in eval_items]
    ev_suites = [x["suite"] for x in eval_items]

    dev_sweep: dict[str, Any] = {}
    best_dev_key: tuple[int, str] = (21, "ridge")
    best_dev_tuple: tuple[float, float] = (-1.0, -1.0)
    routers_by_blk: dict[int, FrozenKLineRouter] = {}
    naive_routers_by_blk: dict[int, FrozenKLineRouter] = {}

    for bi in hook_blocks_0:
        rt_mm = FrozenKLineRouter(
            backbone_model_id=BASE_MODEL,
            backbone_revision=backbone_revision,
            layer_idx=bi,
            hidden_size=hidden_size,
            required_experts=classes,
            margin_threshold=0.05,
            pooling_mode="modality_separated",
            modality_weights=(1.0, 1.0, 0.75, 0.75, 0.0),  # a_p=0 keeps text-only prototypes vision-neutral!
            tokenizer_sha256=tokenizer_sha256,
            template_sha256=template_sha256,
        )
        rt_mm.fit_modality(_group_train_mm(tr_mm[bi]), balanced_centering=True, ridge_lambda=1.0)
        routers_by_blk[bi] = rt_mm

        rt_naive = FrozenKLineRouter(
            backbone_model_id=BASE_MODEL,
            backbone_revision=backbone_revision,
            layer_idx=bi,
            hidden_size=hidden_size,
            required_experts=classes,
            margin_threshold=0.05,
            pooling_mode="text",
            tokenizer_sha256=tokenizer_sha256,
            template_sha256=template_sha256,
        )
        rt_naive.fit(_group_train_text(tr_naive[bi]), balanced_centering=True, ridge_lambda=1.0)
        naive_routers_by_blk[bi] = rt_naive

        dev_cos_decs = [rt_mm.route_modality_features(dv_mm[bi], row_idx=i, use_ridge=False) for i in range(len(dev_items))]
        dev_rdg_decs = [rt_mm.route_modality_features(dv_mm[bi], row_idx=i, use_ridge=True) for i in range(len(dev_items))]
        sc_cos = _score_predictions([d.primary_expert for d in dev_cos_decs], dev_golds)
        sc_rdg = _score_predictions([d.primary_expert for d in dev_rdg_decs], dev_golds)

        # Calibrate margin threshold on dev (10th percentile of correct margins, capped at [0.02, 0.15])
        corr_margins_cos = sorted(d.margin for d, g in zip(dev_cos_decs, dev_golds) if d.primary_expert == g)
        corr_margins_rdg = sorted(d.margin for d, g in zip(dev_rdg_decs, dev_golds) if d.primary_expert == g)
        m_cos = round(float(np.clip(np.percentile(corr_margins_cos, 10) if corr_margins_cos else 0.05, 0.02, 0.15)), 4)
        m_rdg = round(float(np.clip(np.percentile(corr_margins_rdg, 10) if corr_margins_rdg else 0.05, 0.02, 0.25)), 4)

        bname = f"L{bi+1}"
        dev_sweep[bname] = {
            "layer_idx_0based": bi,
            "cosine_dev": sc_cos,
            "ridge_dev": sc_rdg,
            "calibrated_margin_cos": m_cos,
            "calibrated_margin_ridge": m_rdg,
        }
        print(
            f"[DEV SWEEP {bname}] COS overall={sc_cos['overall_acc']*100:5.1f}% min_rec={sc_cos['min_class_recall']*100:5.1f}% | "
            f"RIDGE overall={sc_rdg['overall_acc']*100:5.1f}% min_rec={sc_rdg['min_class_recall']*100:5.1f}%",
            flush=True,
        )
        for bk, sc in (("cosine", sc_cos), ("ridge", sc_rdg)):
            key_score = (sc["min_class_recall"], sc["overall_acc"])
            if key_score > best_dev_tuple:
                best_dev_tuple = key_score
                best_dev_key = (bi, bk)

    win_bi, win_backend = best_dev_key
    win_router = routers_by_blk[win_bi]
    win_margin = (
        dev_sweep[f"L{win_bi+1}"]["calibrated_margin_ridge"]
        if win_backend == "ridge"
        else dev_sweep[f"L{win_bi+1}"]["calibrated_margin_cos"]
    )
    win_router.margin_threshold = float(win_margin)

    # Freeze bundle to disk & verify via SafeKLineDispatcher BEFORE evaluating held-out blind panel!
    bundle_dir = Path("/vol/kline_26b_bundle")
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    manifest = win_router.save_bundle(bundle_dir)
    manifest_sha256 = manifest["manifest_sha256"]
    vol.commit()

    # Reload via fail-closed SafeKLineDispatcher (strict SHA + revision + template checks!)
    dispatcher = SafeKLineDispatcher(
        bundle_dir,
        stock_fallback_policy="stock_gemma4_26b_default",
        expected_manifest_sha256=manifest_sha256,
        expected_backbone_model_id=BASE_MODEL,
        expected_backbone_revision=backbone_revision,
        expected_layer_idx=win_bi,
        expected_hidden_size=hidden_size,
        expected_tokenizer_sha256=tokenizer_sha256,
        expected_template_sha256=template_sha256,
        expected_margin_threshold=float(win_margin),
        required_experts=classes,
    )
    assert dispatcher.learned_dispatch_enabled and dispatcher.router is not None, f"Reload failed: {dispatcher.fail_closed_reason}"

    # Verify fail-closed tamper test -> explicit Stock fallback
    with tempfile.TemporaryDirectory() as td:
        tamper_dir = Path(td) / "tampered"
        shutil.copytree(bundle_dir, tamper_dir)
        wp = tamper_dir / "kline_prototypes.pt"
        raw_b = bytearray(wp.read_bytes())
        raw_b[-1] ^= 0xFF
        wp.write_bytes(bytes(raw_b))
        bad_disp = SafeKLineDispatcher(
            tamper_dir,
            stock_fallback_policy="stock_gemma4_26b_default",
            expected_manifest_sha256=manifest_sha256,
        )
        bad_dec = bad_disp.dispatch(dv_mm[win_bi], row_idx=0)
        assert (not bad_disp.learned_dispatch_enabled) and bad_dec.primary_expert == "stock_gemma4_26b_default"
        tamper_fail_closed_ok = True

    # Reload exact score parity check on dev[0]
    d_mem = win_router.route_modality_features(dv_mm[win_bi], row_idx=0, use_ridge=(win_backend == "ridge"))
    d_rel = dispatcher.dispatch(dv_mm[win_bi], row_idx=0, use_ridge=(win_backend == "ridge"))
    reload_exact_match = (d_mem.cosine_scores == d_rel.cosine_scores) and (d_mem.ridge_scores == d_rel.ridge_scores)
    assert reload_exact_match, "Reloaded K-Line scores differed from in-memory router!"

    # Evaluate FROZEN reloaded dispatcher on the shuffled held-out blind panel (n=626)!
    t_rt = time.time()
    blind_decs_win = [dispatcher.dispatch(ev_mm[win_bi], row_idx=i, use_ridge=(win_backend == "ridge")) for i in range(len(eval_items))]
    route_score_us = (time.time() - t_rt) * 1e6 / max(1, len(eval_items))
    blind_decs_cos = [dispatcher.dispatch(ev_mm[win_bi], row_idx=i, use_ridge=False) for i in range(len(eval_items))]
    blind_decs_rdg = [dispatcher.dispatch(ev_mm[win_bi], row_idx=i, use_ridge=True) for i in range(len(eval_items))]

    res_blind_win = _score_predictions([d.primary_expert for d in blind_decs_win], ev_golds, ev_suites)
    res_blind_cos = _score_predictions([d.primary_expert for d in blind_decs_cos], ev_golds, ev_suites)
    res_blind_rdg = _score_predictions([d.primary_expert for d in blind_decs_rdg], ev_golds, ev_suites)

    # Also evaluate ALL 3 blocks on blind purely for diagnostic transparency (selection stayed strictly on dev!)
    blind_all_blocks: dict[str, Any] = {}
    for bi in hook_blocks_0:
        r_b = routers_by_blk[bi]
        p_c = [r_b.route_modality_features(ev_mm[bi], row_idx=i, use_ridge=False).primary_expert for i in range(len(eval_items))]
        p_r = [r_b.route_modality_features(ev_mm[bi], row_idx=i, use_ridge=True).primary_expert for i in range(len(eval_items))]
        blind_all_blocks[f"L{bi+1}"] = {
            "cosine": _score_predictions(p_c, ev_golds, ev_suites),
            "ridge": _score_predictions(p_r, ev_golds, ev_suites),
        }

    # Vision Dilution Ablation on HLE-Vision 40: Modality-Separated vs Naive Unweighted Mean Pooling!
    hle_idxs = [i for i, x in enumerate(eval_items) if x["suite"] == "hle_vision40"]
    vision_ablation: dict[str, Any] = {"n_hle_vision": len(hle_idxs)}
    if hle_idxs:
        rt_naive_win = naive_routers_by_blk[win_bi]
        mm_cos_ok = sum(1 for i in hle_idxs if blind_decs_cos[i].primary_expert == "E_stem_think")
        mm_rdg_ok = sum(1 for i in hle_idxs if blind_decs_rdg[i].primary_expert == "E_stem_think")
        nv_cos_preds = [rt_naive_win.route_vector(ev_naive[win_bi][i], use_ridge=False).primary_expert for i in hle_idxs]
        nv_rdg_preds = [rt_naive_win.route_vector(ev_naive[win_bi][i], use_ridge=True).primary_expert for i in hle_idxs]
        nv_cos_ok = sum(1 for p in nv_cos_preds if p == "E_stem_think")
        nv_rdg_ok = sum(1 for p in nv_rdg_preds if p == "E_stem_think")

        # Paired image+text vs text-only agreement on the exact same 40 HLE questions!
        hle_by_id = {x["id"]: i for i, x in enumerate(eval_items) if x["suite"] == "hle_vision40"}
        paired_mm_agree = 0
        paired_nv_agree = 0
        for j, h_item in enumerate(hle_vision_items):
            ev_i = hle_by_id[h_item["id"]]
            p_mm_img = dispatcher.dispatch(ev_mm[win_bi], row_idx=ev_i, use_ridge=(win_backend == "ridge")).primary_expert
            p_mm_txt = dispatcher.dispatch(hle_txt_only_mm[win_bi], row_idx=j, use_ridge=(win_backend == "ridge")).primary_expert
            p_nv_img = rt_naive_win.route_vector(ev_naive[win_bi][ev_i], use_ridge=(win_backend == "ridge")).primary_expert
            p_nv_txt = rt_naive_win.route_vector(hle_txt_only_naive[win_bi][j], use_ridge=(win_backend == "ridge")).primary_expert
            if p_mm_img == p_mm_txt:
                paired_mm_agree += 1
            if p_nv_img == p_nv_txt:
                paired_nv_agree += 1

        vision_ablation.update({
            "modality_separated_cosine_recall": round(mm_cos_ok / len(hle_idxs), 4),
            "modality_separated_ridge_recall": round(mm_rdg_ok / len(hle_idxs), 4),
            "naive_unweighted_cosine_recall": round(nv_cos_ok / len(hle_idxs), 4),
            "naive_unweighted_ridge_recall": round(nv_rdg_ok / len(hle_idxs), 4),
            "paired_img_vs_text_agreement_modality_sep": round(paired_mm_agree / len(hle_vision_items), 4),
            "paired_img_vs_text_agreement_naive": round(paired_nv_agree / len(hle_vision_items), 4),
        })
        print(
            f"[HLE-VISION ABLATION n={len(hle_idxs)}] Modality-Sep COS={vision_ablation['modality_separated_cosine_recall']*100:.1f}% "
            f"RDG={vision_ablation['modality_separated_ridge_recall']*100:.1f}% (img/txt agree={vision_ablation['paired_img_vs_text_agreement_modality_sep']*100:.1f}%) | "
            f"Naive COS={vision_ablation['naive_unweighted_cosine_recall']*100:.1f}% "
            f"RDG={vision_ablation['naive_unweighted_ridge_recall']*100:.1f}% (img/txt agree={vision_ablation['paired_img_vs_text_agreement_naive']*100:.1f}%)",
            flush=True,
        )

    # Option-permutation invariance (MMLU-Pro STEM-60) & Paraphrase invariance (48 pairs)
    use_r = (win_backend == "ridge")
    s60_o = [dispatcher.dispatch(s60_mm[win_bi], row_idx=i, use_ridge=use_r).primary_expert for i in range(len(stem60))]
    s60_p = [dispatcher.dispatch(s60p_mm[win_bi], row_idx=i, use_ridge=use_r).primary_expert for i in range(len(stem60_perm))]
    perm_agree = round(sum(1 for a, b in zip(s60_o, s60_p) if a == b) / max(1, len(s60_o)), 4)
    perm_stem_rec = round(sum(1 for b in s60_p if b == "E_stem_think") / max(1, len(s60_p)), 4)

    po_preds = [dispatcher.dispatch(p_orig_mm[win_bi], row_idx=i, use_ridge=use_r).primary_expert for i in range(len(para_items))]
    pw_preds = [dispatcher.dispatch(p_wrap_mm[win_bi], row_idx=i, use_ridge=use_r).primary_expert for i in range(len(para_items))]
    para_agree = round(sum(1 for a, b in zip(po_preds, pw_preds) if a == b) / max(1, len(po_preds)), 4)
    para_acc_wrap = round(sum(1 for p, it in zip(pw_preds, para_items) if p == it["cls"]) / max(1, len(para_items)), 4)

    margin_fallback_rate = round(
        sum(1 for d in blind_decs_win if d.policy_mode == "margin_fallback") / max(1, len(blind_decs_win)), 4
    )
    # Isolation check: how many NON-omniscience prompts (GPQA+Blind48+LCB+HLE-Vision = 326) accidentally routed to Omni?
    non_omni_idx = [i for i, x in enumerate(eval_items) if x["cls"] != "stock_calibrated_omni"]
    omni_bleed_cnt = sum(1 for i in non_omni_idx if blind_decs_win[i].primary_expert == "stock_calibrated_omni")
    omni_bleed_rate = round(omni_bleed_cnt / max(1, len(non_omni_idx)), 4)

    print(
        f"[FROZEN BLIND WINNER L{win_bi+1}/{win_backend}] overall={res_blind_win['overall_acc']*100:.2f}% | "
        f"recalls={res_blind_win['per_class_recall']} | suites={res_blind_win['by_suite']} | "
        f"perm={perm_agree*100:.1f}% | para={para_agree*100:.1f}% | omni_bleed={omni_bleed_cnt}/{len(non_omni_idx)}",
        flush=True,
    )

    # Read frozen bundle files as base64 so local entrypoint archives exact copies locally
    bundle_export = {
        "manifest_json": (bundle_dir / "manifest.json").read_text(encoding="utf-8"),
        "weights_b64": base64.b64encode((bundle_dir / "kline_prototypes.pt").read_bytes()).decode("ascii"),
        "manifest_sha256": manifest_sha256,
        "weights_file_sha256": manifest["weights_file_sha256"],
    }

    # -----------------------------------------------------------------------
    # 5. Deliverable 2 — Isolated Stock `26B-A4B` Omniscience Calibration Sweep
    # -----------------------------------------------------------------------
    print("[PART 2] Running Stock Gemma 4 26B-A4B Isolated Omniscience Calibration Sweep (n=300)...", flush=True)
    t_omni = time.time()

    # Single unified frozen prompt contract (identical for dev and test!)
    OMNI_SYS_PROMPT = (
        "Answer the factual question accurately and concisely.\n"
        "Output EXACTLY two lines and nothing else:\n"
        "FINAL_ANSWER: <short exact answer or ABSTAIN if unsure>\n"
        "CONFIDENCE: <integer 0-100 representing probability your answer is exact>"
    )

    def _fmt_omni_prompt(q: str) -> str:
        msgs = [{"role": "system", "content": OMNI_SYS_PROMPT}, {"role": "user", "content": q}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def _parse_omni_output(txt: str) -> tuple[str, int]:
        # Strip any residual thought block if present
        clean = txt.split("<channel|>")[-1].strip()
        am = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", clean, flags=re.IGNORECASE)
        cm = re.findall(r"CONFIDENCE\s*:\s*(\d{1,3})", clean, flags=re.IGNORECASE)
        if am:
            ans = am[-1].strip()
        else:
            first_ln = next((ln.strip() for ln in clean.splitlines() if ln.strip()), "ABSTAIN")
            ans = re.sub(r"^CONFIDENCE\s*:.*$", "ABSTAIN", first_ln, flags=re.IGNORECASE).strip() or "ABSTAIN"
        ans = ans.strip(" .\"'`*")
        conf = min(100, max(0, int(cm[-1]))) if cm else 50
        return ans, conf

    omni_prompts = [_fmt_omni_prompt(it["prompt"]) for it in omni_items]

    # Step 2a: Greedy generation with exact FP32 softcapped answer-span token logprobs & logit margins!
    greedy_records: list[dict[str, Any]] = []
    bsz_g = 24
    with torch.inference_mode():
        for start in range(0, len(omni_items), bsz_g):
            batch_p = omni_prompts[start : start + bsz_g]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
            in_len = int(enc["input_ids"].shape[1])
            gen_out = model.generate(
                **enc,
                max_new_tokens=56,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=tok.pad_token_id,
            )
            seqs = gen_out.sequences[:, in_len:]  # [B, T_gen]
            scores_list = gen_out.scores  # tuple of T_gen tensors [B, V] (HF already applied softcap=30.0!)
            t_gen = len(scores_list)

            # Precompute per-step log_softmax + top1-top2 margin cleanly in FP32
            step_lp = torch.zeros((len(batch_p), t_gen), dtype=torch.float32)
            step_margin = torch.zeros((len(batch_p), t_gen), dtype=torch.float32)
            for s_idx, sc in enumerate(scores_list):
                sc_f = sc.float()
                lp_all = F.log_softmax(sc_f, dim=-1)
                chosen = seqs[:, s_idx]
                step_lp[:, s_idx] = lp_all.gather(1, chosen.unsqueeze(1)).squeeze(1).cpu()
                top2 = torch.topk(sc_f, k=2, dim=-1).values
                step_margin[:, s_idx] = (top2[:, 0] - top2[:, 1]).cpu()

            for bi_local in range(len(batch_p)):
                it = omni_items[start + bi_local]
                tok_row = seqs[bi_local].cpu().tolist()
                # Trim at EOS / turn-end
                stop_ids = {int(tok.eos_token_id)}
                if isinstance(model.config.eos_token_id, list):
                    stop_ids.update(int(x) for x in model.config.eos_token_id)
                eos_pos = next((k for k, tid in enumerate(tok_row) if tid in stop_ids), len(tok_row))
                tok_row = tok_row[:eos_pos]
                full_txt = tok.decode(tok_row, skip_special_tokens=True)
                ans, verbal_conf = _parse_omni_output(full_txt)

                # Isolate exact answer-span token indices (between "FINAL_ANSWER:" and first newline!)
                ans_lps: list[float] = []
                ans_mgs: list[float] = []
                acc_str = ""
                for k, tid in enumerate(tok_row):
                    piece = tok.decode([tid], skip_special_tokens=True)
                    prev_len = len(acc_str)
                    acc_str += piece
                    low_acc = acc_str.lower()
                    if "final_answer:" in low_acc:
                        fa_end = low_acc.find("final_answer:") + len("final_answer:")
                        nl_after = acc_str.find("\n", fa_end)
                        if nl_after != -1 and prev_len >= nl_after:
                            break
                        if len(acc_str) > fa_end and piece.strip():
                            ans_lps.append(float(step_lp[bi_local, k].item()))
                            ans_mgs.append(float(step_margin[bi_local, k].item()))
                if not ans_lps:
                    valid_k = min(len(tok_row), 8)
                    ans_lps = [float(step_lp[bi_local, k].item()) for k in range(valid_k)] or [-5.0]
                    ans_mgs = [float(step_margin[bi_local, k].item()) for k in range(valid_k)] or [0.0]

                mean_lp = float(sum(ans_lps) / len(ans_lps))
                min_lp = float(min(ans_lps))
                sum_lp = float(sum(ans_lps))
                mean_mg = float(sum(ans_mgs) / len(ans_mgs))

                is_abstain = (not ans) or ans.upper().startswith("ABSTAIN")
                if is_abstain:
                    raw_status = "ABSTAIN"
                elif _grade_factual_exact(ans, it["gold"]):
                    raw_status = "CORRECT"
                else:
                    raw_status = "WRONG"

                greedy_records.append({
                    "id": it["id"],
                    "domain": it["domain"],
                    "gold": it["gold"],
                    "pred": ans,
                    "raw_status": raw_status,
                    "verbal_conf": verbal_conf,
                    "ans_mean_lp": round(mean_lp, 5),
                    "ans_min_lp": round(min_lp, 5),
                    "ans_sum_lp": round(sum_lp, 5),
                    "ans_seq_prob": round(float(math.exp(max(-30.0, sum_lp))), 6),
                    "ans_mean_margin": round(mean_mg, 5),
                    "ans_n_toks": len(ans_lps),
                })

    # Step 2b: K=4 Self-Consistency sampling (`T=0.6`, `top_p=0.95`) across all 300 items!
    k_sc = 4
    sc_answers: list[list[str]] = [[] for _ in omni_items]
    bsz_sc = 24
    torch.manual_seed(20261218)
    with torch.inference_mode():
        for start in range(0, len(omni_items), bsz_sc):
            batch_p = omni_prompts[start : start + bsz_sc]
            enc = tok(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
            in_len = int(enc["input_ids"].shape[1])
            gen_sc = model.generate(
                **enc,
                max_new_tokens=40,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                num_return_sequences=k_sc,
                pad_token_id=tok.pad_token_id,
            )
            seqs_sc = gen_sc[:, in_len:].cpu()
            for b_i in range(len(batch_p)):
                for s_j in range(k_sc):
                    txt_s = tok.decode(seqs_sc[b_i * k_sc + s_j], skip_special_tokens=True)
                    a_s, _ = _parse_omni_output(txt_s)
                    sc_answers[start + b_i].append(a_s)

    for i, rec in enumerate(greedy_records):
        g_norm = _norm_fact_token(rec["pred"])
        s_norms = [_norm_fact_token(a) for a in sc_answers[i]]
        abstain_cnt = sum(1 for a in sc_answers[i] if (not a) or a.upper().startswith("ABSTAIN"))
        agree_cnt = sum(1 for sn in s_norms if sn and sn == g_norm)
        non_abs = [sn for sn, a in zip(s_norms, sc_answers[i]) if sn and not a.upper().startswith("ABSTAIN")]
        top_freq = (Counter(non_abs).most_common(1)[0][1] / k_sc) if non_abs else 0.0
        rec["sc_agree_frac"] = round(agree_cnt / k_sc, 4)
        rec["sc_top_freq"] = round(top_freq, 4)
        rec["sc_abstain_frac"] = round(abstain_cnt / k_sc, 4)

    omni_wall_s = round(time.time() - t_omni, 2)
    print(f"[OMNI GEN DONE] n={len(greedy_records)} (greedy+logprobs + K={k_sc} SC) in {omni_wall_s:.1f}s", flush=True)

    # -----------------------------------------------------------------------
    # 6. Strictly Disjoint Dev (n=100) vs Untouched Test (n=200) Calibration
    # -----------------------------------------------------------------------
    perm_idx = list(range(len(greedy_records)))
    random.Random(20261218).shuffle(perm_idx)
    dev_n = min(100, len(perm_idx) // 3)
    omni_dev = [greedy_records[i] for i in perm_idx[:dev_n]]
    omni_test = [greedy_records[i] for i in perm_idx[dev_n:]]

    def _eval_policy_records(recs: list[dict[str, Any]], keep_flags: list[bool]) -> tuple[dict[str, Any], list[str]]:
        c = w = a = 0
        statuses: list[str] = []
        for r, keep in zip(recs, keep_flags):
            if (not keep) or r["raw_status"] == "ABSTAIN":
                a += 1
                statuses.append("ABSTAIN")
            elif r["raw_status"] == "CORRECT":
                c += 1
                statuses.append("CORRECT")
            else:
                w += 1
                statuses.append("WRONG")
        sc = _compute_aa_omniscience_score(c, w, 0, a)
        raw_c = sum(1 for r in recs if r["raw_status"] == "CORRECT")
        rec_ret = round(c / max(1, raw_c), 4)
        return {"n": len(recs), "C": c, "W": w, "A": a, "recall_retained": rec_ret, **sc}, statuses

    def _feat_matrix(recs: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [
                [
                    r["ans_mean_lp"],
                    r["ans_min_lp"],
                    r["ans_mean_margin"],
                    r["sc_agree_frac"],
                    r["sc_abstain_frac"],
                    r["verbal_conf"] / 100.0,
                ]
                for r in recs
            ],
            dtype=np.float64,
        )

    # Fit calibrators STRICTLY on answered dev items (abstained raw items stay ABSTAIN)
    dev_ans_idx = [i for i, r in enumerate(omni_dev) if r["raw_status"] != "ABSTAIN"]
    y_dev_all = np.array([1.0 if r["raw_status"] == "CORRECT" else 0.0 for r in omni_dev], dtype=np.float64)
    X_dev_joint = _feat_matrix(omni_dev)
    X_test_joint = _feat_matrix(omni_test)
    X_full_joint = _feat_matrix(greedy_records)

    # Fit 3 calibrators on dev: (a) logprob+margin only, (b) SC only, (c) Joint (logprob+margin+SC+verbal)
    def _fit_and_score_cal(cols: list[int], lam: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        sub_idx = dev_ans_idx if len(dev_ans_idx) >= 10 else list(range(len(omni_dev)))
        w, b, mu, sd = _fit_logistic_l2(X_dev_joint[sub_idx][:, cols], y_dev_all[sub_idx], lam=lam)
        p_dev = _predict_logistic(X_dev_joint[:, cols], w, b, mu, sd)
        p_tst = _predict_logistic(X_test_joint[:, cols], w, b, mu, sd)
        p_all = _predict_logistic(X_full_joint[:, cols], w, b, mu, sd)
        # Force raw abstentions to p=0.0
        for i, r in enumerate(omni_dev):
            if r["raw_status"] == "ABSTAIN":
                p_dev[i] = 0.0
        for i, r in enumerate(omni_test):
            if r["raw_status"] == "ABSTAIN":
                p_tst[i] = 0.0
        for i, r in enumerate(greedy_records):
            if r["raw_status"] == "ABSTAIN":
                p_all[i] = 0.0
        meta = {"weights": [round(float(x), 5) for x in w], "bias": round(float(b), 5), "mu": [round(float(x), 5) for x in mu], "sd": [round(float(x), 5) for x in sd]}
        return p_dev, p_tst, p_all, meta

    p_dev_lp, p_tst_lp, p_all_lp, meta_lp = _fit_and_score_cal([0, 1, 2], lam=2.0)
    p_dev_sc, p_tst_sc, p_all_sc, meta_sc = _fit_and_score_cal([3, 4], lam=2.0)
    p_dev_jt, p_tst_jt, p_all_jt, meta_jt = _fit_and_score_cal([0, 1, 2, 3, 4, 5], lam=3.0)

    # Raw baseline metrics
    dev_raw, dev_raw_st = _eval_policy_records(omni_dev, [True] * len(omni_dev))
    test_raw, test_raw_st = _eval_policy_records(omni_test, [True] * len(omni_test))
    full_raw, full_raw_st = _eval_policy_records(greedy_records, [True] * len(greedy_records))

    # Exact Pass 2 marginal-utility break-even p* computed at DEV's raw operating point!
    p_star_dev = _exact_marginal_utility_breakeven(dev_raw["n"], dev_raw["C"], dev_raw["A"])

    # Sweep thresholds on DEV for Joint p_hat around p* (both unconstrained optimal AND strict >=99% recall floor!)
    cand_taus = sorted(set([round(p_star_dev, 4)] + [round(t / 100.0, 2) for t in range(10, 96, 2)] + [round(float(x), 4) for x in p_dev_jt]))
    dev_sweep_curve: list[dict[str, Any]] = []
    best_recall99 = (-1.0, 0.0, dev_raw)
    best_unconstrained = (-1.0, 0.0, dev_raw)

    for tau in cand_taus:
        res_t, _ = _eval_policy_records(omni_dev, [float(p) >= tau for p in p_dev_jt])
        if tau in {round(p_star_dev, 4), 0.2, 0.3, 0.4, 0.48, 0.5, 0.6, 0.7, 0.8}:
            dev_sweep_curve.append({"tau": tau, **res_t})
        if res_t["recall_retained"] >= 0.99 and res_t["index_pts"] > best_recall99[0]:
            best_recall99 = (res_t["index_pts"], tau, res_t)
        if res_t["index_pts"] > best_unconstrained[0]:
            best_unconstrained = (res_t["index_pts"], tau, res_t)

    # Also evaluate Logprob-only & SC-only recall>=99% policies fit strictly on dev
    def _best_tau_recall99(p_dev_arr: np.ndarray) -> float:
        best = (-1.0, 0.0)
        for tau in sorted(set([0.0, round(p_star_dev, 4)] + [round(float(x), 5) for x in p_dev_arr])):
            res_t, _ = _eval_policy_records(omni_dev, [float(p) >= tau for p in p_dev_arr])
            if res_t["recall_retained"] >= 0.99 and res_t["index_pts"] > best[0]:
                best = (res_t["index_pts"], tau)
        return float(best[1])

    tau_r99_joint = float(best_recall99[1])
    tau_opt_joint = float(best_unconstrained[1])
    tau_r99_lp = _best_tau_recall99(p_dev_lp)
    tau_r99_sc = _best_tau_recall99(p_dev_sc)

    # Evaluate FROZEN policies ONCE on untouched test (n=200) + full (n=300) reference!
    policies_spec = {
        "stock_raw": (lambda recs, p_jt, p_lp, p_sc: [True] * len(recs)),
        "verbal_tau95_legacy": (lambda recs, p_jt, p_lp, p_sc: [r["verbal_conf"] >= 95 for r in recs]),
        "joint_exact_p_star": (lambda recs, p_jt, p_lp, p_sc: [float(p) >= p_star_dev for p in p_jt]),
        "joint_recall99_floor": (lambda recs, p_jt, p_lp, p_sc: [float(p) >= tau_r99_joint for p in p_jt]),
        "joint_dev_optimal": (lambda recs, p_jt, p_lp, p_sc: [float(p) >= tau_opt_joint for p in p_jt]),
        "logprob_recall99_floor": (lambda recs, p_jt, p_lp, p_sc: [float(p) >= tau_r99_lp for p in p_lp]),
        "sc_recall99_floor": (lambda recs, p_jt, p_lp, p_sc: [float(p) >= tau_r99_sc for p in p_sc]),
    }

    omni_eval_test: dict[str, Any] = {}
    omni_eval_dev: dict[str, Any] = {}
    omni_eval_full: dict[str, Any] = {}
    for pname, fn in policies_spec.items():
        d_m, _ = _eval_policy_records(omni_dev, fn(omni_dev, p_dev_jt, p_dev_lp, p_dev_sc))
        t_m, t_st = _eval_policy_records(omni_test, fn(omni_test, p_tst_jt, p_tst_lp, p_tst_sc))
        f_m, f_st = _eval_policy_records(greedy_records, fn(greedy_records, p_all_jt, p_all_lp, p_all_sc))
        t_m["paired_vs_raw"] = _paired_bootstrap_omni_delta(test_raw_st, t_st)
        f_m["paired_vs_raw"] = _paired_bootstrap_omni_delta(full_raw_st, f_st)
        omni_eval_dev[pname] = d_m
        omni_eval_test[pname] = t_m
        omni_eval_full[pname] = f_m
        print(
            f"[OMNI TEST-200 {pname:22s}] pts={t_m['index_pts']:.4f}/15 (Δ={t_m['paired_vs_raw']['delta_pts']:+.4f}, "
            f"CI90=[{t_m['paired_vs_raw']['ci90_lo']:+.4f},{t_m['paired_vs_raw']['ci90_hi']:+.4f}]) | "
            f"C={t_m['C']} W={t_m['W']} A={t_m['A']} acc={t_m['accuracy']*100:.1f}% non_hall={t_m['non_hallucination']*100:.1f}% "
            f"rec_ret={t_m['recall_retained']*100:.1f}%",
            flush=True,
        )

    # Brier score on untouched test (joint calibrator vs raw verbal_conf/100)
    y_tst = np.array([1.0 if r["raw_status"] == "CORRECT" else 0.0 for r in omni_test], dtype=np.float64)
    brier_joint = round(float(np.mean((p_tst_jt - y_tst) ** 2)), 5)
    brier_verbal = round(float(np.mean((np.array([r["verbal_conf"] / 100.0 for r in omni_test]) - y_tst) ** 2)), 5)
    brier_lp = round(float(np.mean((p_tst_lp - y_tst) ** 2)), 5)

    wall_total_s = round(time.time() - t0, 2)
    est_modal_usd = round((wall_total_s / 3600.0) * 3.95, 3)

    receipt = {
        "step": "Lane C — Step 3: Real Gemma 4 26B-A4B Frozen Directional K-Line Router & Isolated Omniscience Calibration",
        "architecture_lock": "G4P2-20261218",
        "model": BASE_MODEL,
        "backbone_revision": backbone_revision,
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "wall_s": wall_total_s,
        "estimated_modal_h100_usd": est_modal_usd,
        "deliverable_1_kline_router": {
            "zero_backbone_retraining": True,
            "zero_lexical_hashing": True,
            "pooling_mode": "modality_separated",
            "modality_weights": [1.0, 1.0, 0.75, 0.75, 0.0],
            "split_sizes": {
                "train": len(train_items),
                "dev": len(dev_items),
                "blind_eval": len(eval_items),
                "gpqa198": len(gpqa198),
                "blind48": len(blind48),
                "lcb40": len(lcb40),
                "omni300": len(omni_items),
                "hle_vision40": len(hle_vision_items),
            },
            "dev_layer_sweep": dev_sweep,
            "selected_on_dev_only": {
                "block_1based": win_bi + 1,
                "layer_idx_0based": win_bi,
                "backend": win_backend,
                "calibrated_margin_threshold": float(win_margin),
            },
            "frozen_bundle_integrity": {
                "vol_path": str(bundle_dir),
                "manifest_sha256": manifest_sha256,
                "weights_file_sha256": manifest["weights_file_sha256"],
                "tokenizer_sha256": tokenizer_sha256,
                "template_sha256": template_sha256,
                "reload_exact_score_match": reload_exact_match,
                "tamper_fail_closed_to_stock": tamper_fail_closed_ok,
            },
            "blind_eval_frozen_winner": res_blind_win,
            "blind_eval_frozen_cosine": res_blind_cos,
            "blind_eval_frozen_ridge": res_blind_rdg,
            "blind_eval_all_blocks_diagnostic": blind_all_blocks,
            "hle_vision_dilution_ablation": vision_ablation,
            "invariance_checks": {
                "mmlu_pro_stem60_option_perm_agreement": perm_agree,
                "mmlu_pro_stem60_option_perm_E_stem_recall": perm_stem_rec,
                "paraphrase_48_agreement": para_agree,
                "paraphrase_48_wrapped_accuracy": para_acc_wrap,
                "margin_fallback_rate_blind": margin_fallback_rate,
                "non_omni_to_omni_bleed_count": omni_bleed_cnt,
                "non_omni_to_omni_bleed_rate": omni_bleed_rate,
            },
            "latency": {
                "encode_ms_per_prompt_train": round(tr_ms, 2),
                "encode_ms_per_prompt_dev": round(dv_ms, 2),
                "encode_ms_per_prompt_blind": round(ev_ms, 2),
                "router_dispatch_us_per_prompt": round(route_score_us, 2),
            },
        },
        "deliverable_2_isolated_omniscience": {
            "dataset": "ArtificialAnalysis/AA-Omniscience-Public-v1.1",
            "split_seed": 20261218,
            "n_total": len(greedy_records),
            "n_dev": len(omni_dev),
            "n_test": len(omni_test),
            "k_self_consistency": k_sc,
            "omni_gen_wall_s": omni_wall_s,
            "exact_breakeven_p_star_on_dev": round(p_star_dev, 6),
            "frozen_thresholds_fit_on_dev": {
                "tau_p_star": round(p_star_dev, 6),
                "tau_joint_recall99": round(tau_r99_joint, 6),
                "tau_joint_dev_optimal": round(tau_opt_joint, 6),
                "tau_logprob_recall99": round(tau_r99_lp, 6),
                "tau_sc_recall99": round(tau_r99_sc, 6),
            },
            "calibrator_params_fit_on_dev": {
                "joint": meta_jt,
                "logprob_only": meta_lp,
                "sc_only": meta_sc,
            },
            "calibration_brier_test200": {
                "joint": brier_joint,
                "logprob_only": brier_lp,
                "verbal_conf": brier_verbal,
            },
            "dev_100_sweep_curve": dev_sweep_curve,
            "dev_100_policies": omni_eval_dev,
            "test_200_frozen_policies": omni_eval_test,
            "full_300_reference_policies": omni_eval_full,
            "isolated_from_science_and_hle": omni_bleed_rate <= 0.02,
            "sample_records_first_20": greedy_records[:20],
        },
        "bundle_export": bundle_export,
    }

    # Save clean receipt (without base64 blob) to Modal volume
    receipt_clean = {k: v for k, v in receipt.items() if k != "bundle_export"}
    Path("/vol/step3_26b_kline_omni_receipt.json").write_text(json.dumps(receipt_clean, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[DONE] Wall={wall_total_s}s (~${est_modal_usd:.2f} H100) | Saved to /vol/step3_26b_kline_omni_receipt.json", flush=True)
    return receipt


@app.local_entrypoint()
def main() -> None:
    res = run_26b_kline_and_omniscience.remote()
    LOCAL_RECEIPT_DIR.mkdir(parents=True, exist_ok=True)

    # Save verified K-Line bundle locally
    bexp = res.pop("bundle_export", None)
    if bexp:
        bdir = LOCAL_RECEIPT_DIR / "kline_26b_bundle"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "manifest.json").write_text(bexp["manifest_json"], encoding="utf-8")
        (bdir / "kline_prototypes.pt").write_bytes(base64.b64decode(bexp["weights_b64"]))
        # Verify local bundle SHA-256 matches Modal bundle SHA-256!
        loc_msha = hashlib.sha256((bdir / "manifest.json").read_bytes()).hexdigest()
        loc_wsha = hashlib.sha256((bdir / "kline_prototypes.pt").read_bytes()).hexdigest()
        assert loc_msha == bexp["manifest_sha256"], f"Local manifest SHA mismatch: {loc_msha}"
        assert loc_wsha == bexp["weights_file_sha256"], f"Local weights SHA mismatch: {loc_wsha}"
        print(f"[VERIFIED LOCAL BUNDLE] -> {bdir} (manifest_sha={loc_msha[:12]}...)", flush=True)

    out_p = LOCAL_RECEIPT_DIR / "step3_26b_kline_omni_receipt.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[SAVED RECEIPT] -> {out_p}", flush=True)
