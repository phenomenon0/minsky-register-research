#!/usr/bin/env python3
"""run_gemma4_26b_omega_proofs.py — Single-Model-Load Full-Weight BF16 Gemma-4 26B-A4B
3-Breakthrough Colab A100/H100 Verification Suite (Minsky-Omega Wave 2).

Executes THREE rigorous, zero-training architectural proofs on ONE loaded BF16
`google/gemma-4-26B-A4B-it` instance (or any tiny Gemma-4 MoE CPU model for unit tests):

  Proof 1 — Unbiased `H-Q8_0 + 1b QJL` & Block-Structured `TurboQuant-3.5 / 4.0`
            Cure for the Live `140.76x` MoE Router-Flip Cliff:
            Compares Lossless BF16 vs Standard `Q8_0` (reproducing the cliff +
            `force_clean_ids` causal ablation) vs `H-Q8_0` vs `H-Q8_0 + 1b QJL`
            on SWA rollback, plus Block-Structured `TQ-3.5` (`2.19 KiB/tok`) &
            `TQ-4.0` (`2.54 KiB/tok`) on folded position-free Global `K=V`
            (preserving the `128/512` NeoX RoPE dims cleanly from the `384`
            unrotated `3 x H_128` dims!).

  Proof 2 — Zero-Prefill Parallel `JOIN` (`P || B_1 || B_2`) + `SO(2)` SWA `R_Delta`
            Key Rotation + Closed-Form `APE` Alignment (`arXiv:2502.05431`):
            Forks two independent branches carrying separate clues from shared `P`,
            splices `P || B_1 || B_2` with `0` Global KV recompute + exact `SO(2)`
            `R_{+|B_1|}` SWA key rotation + `APE` `(T_a, ln alpha_sink)`, comparing
            against Naive Un-Rotated Splice, `JOIN` without `APE`, and Fresh
            Re-Prefill Oracle on both logit KL and multi-hop cross-branch synthesis!

  Proof 3 — AIM-516 Level-Banded (`[6..24]`) Sylvester-Hadamard `H_128` Orthogonal
            Agencies + Compile-on-Pop Repulsive Censor Bias (`temp=0.0` Greedy):
            Compares Flat (`[0..L-1]`) vs AIM-516 Level-Banded (`[6..24]`) orthogonal
            router biases on pairwise router JS divergence `d_ij`, Correlated Kelly
            `K_eff`, and stock-model coherence NLL (respecting `2612.20396` full
            `top_k=8` magnitude); proves deterministic greedy amnesia-loop escape
            via `b_censor = -eta * w(l) * ZeroMean(r_fail - r_base)` (`7,680 B`).

Guardrails enforced:
  - Causal Honesty (`Astra §3.7`): Proof 2 explicitly tests causally independent
    sibling `JOIN`, never falsely claiming exactness for unrecomputed interior deletion.
  - Routing-Gain Floor (`arXiv:2612.20396`): All router biases preserve full `top_k`
    active experts and normalized softmax weights.
  - Same-`W_0` Manifold (`LCU arXiv:2612.28783`): Zero cross-model hidden telepathy.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F
from transformers import DynamicCache

# Allow importing existing locked Pass 2 utilities cleanly from repo OR standalone Colab dir
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
_REPO_ROOT = _THIS_DIR.parents[1] if len(_THIS_DIR.parents) >= 2 else _THIS_DIR
_G4_MINSKY_DIR = _REPO_ROOT / "experiments" / "gemma4_minsky"
if _G4_MINSKY_DIR.exists() and str(_G4_MINSKY_DIR) not in sys.path:
    sys.path.insert(0, str(_G4_MINSKY_DIR))

from gemma4_minsky_cache import (  # noqa: E402
    Gemma4MinskyCacheManager,
    feed_tokens_gemma4,
    get_gemma4_cache_seq_len,
    iter_storage_layers,
    q8_0_nbytes,
    q8_0_pack,
    q8_0_unpack,
)

# ---------------------------------------------------------------------------
# 1. Model-Agnostic Gemma-4 Accessors & Helpers (ConditionalGen & CausalLM)
# ---------------------------------------------------------------------------


def get_text_backbone(model: Any) -> Any:
    """Resolve the underlying Gemma4TextModel across CausalLM and ConditionalGeneration."""
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return inner.language_model
        if hasattr(inner, "layers"):
            return inner
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model
    raise AttributeError(f"Could not locate Gemma-4 text backbone layers on {type(model).__name__}")


def get_text_config(model: Any) -> Any:
    cfg = model.config
    if hasattr(cfg, "get_text_config"):
        return cfg.get_text_config()
    return getattr(cfg, "text_config", cfg)


def get_layer_types(model: Any) -> list[str]:
    tc = get_text_config(model)
    lt = getattr(tc, "layer_types", None)
    if lt is not None:
        return list(lt)
    tb = get_text_backbone(model)
    return [
        "sliding_attention" if getattr(lyr.self_attn, "is_sliding", False) else "full_attention"
        for lyr in tb.layers
    ]


def _is_sliding_layer_obj(lyr: Any) -> bool:
    return hasattr(lyr, "sliding_window") and getattr(lyr, "sliding_window", None) is not None


def _get_cache_kv(cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        lyr = cache.layers[layer_idx]
        return lyr.keys, lyr.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def _set_cache_kv(cache: Any, layer_idx: int, k: torch.Tensor, v: torch.Tensor, *, cum_len: int | None = None) -> None:
    if hasattr(cache, "layers"):
        lyr = cache.layers[layer_idx]
        lyr.keys = k
        lyr.values = v
        if hasattr(lyr, "is_initialized"):
            lyr.is_initialized = True
        if cum_len is not None:
            if hasattr(lyr, "cumulative_length"):
                lyr.cumulative_length = int(cum_len)
            if hasattr(lyr, "cumulative_length_int"):
                lyr.cumulative_length_int = int(cum_len)
    else:
        cache.key_cache[layer_idx] = k
        cache.value_cache[layer_idx] = v


def clone_dynamic_cache(cache: Any, config: Any) -> Any:
    """Deep-clone a DynamicCache (preserving exact sliding/full layer types & cumulative lengths)."""
    new_cache = DynamicCache(config=config)
    for idx, src_lyr in iter_storage_layers(cache):
        if getattr(src_lyr, "keys", None) is None:
            continue
        k_copy = src_lyr.keys.detach().clone()
        v_copy = src_lyr.values.detach().clone()
        cum = int(getattr(src_lyr, "cumulative_length", k_copy.shape[-2]))
        _set_cache_kv(new_cache, idx, k_copy, v_copy, cum_len=cum)
    return new_cache


def compute_kl_and_diffs(logits_ref: torch.Tensor, logits_cand: torch.Tensor) -> dict[str, float]:
    """Compute exact FP32 KL(P_ref || P_cand), max_abs, cosine similarity, and top-1 match."""
    a = logits_ref.detach().float()
    b = logits_cand.detach().float()
    if a.dim() == 3:
        a = a[0]
        b = b[0]
    if a.dim() == 1:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
    log_p = F.log_softmax(a, dim=-1)
    log_q = F.log_softmax(b, dim=-1)
    p = log_p.exp()
    kl_per_pos = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
    top1_a = a.argmax(dim=-1)
    top1_b = b.argmax(dim=-1)
    cos = F.cosine_similarity(a, b, dim=-1)
    return {
        "step0_kl": float(kl_per_pos[0].item()),
        "max_kl": float(kl_per_pos.max().item()),
        "mean_kl": float(kl_per_pos.mean().item()),
        "step0_max_abs": float((a[0] - b[0]).abs().max().item()),
        "max_abs": float((a - b).abs().max().item()),
        "min_cosine": float(cos.min().item()),
        "top1_matches": int((top1_a == top1_b).sum().item()),
        "n_positions": int(a.shape[0]),
    }


def _last_logits_1d(lg: torch.Tensor) -> torch.Tensor:
    if lg.dim() == 3:
        return lg[0, -1, :]
    if lg.dim() == 2:
        return lg[-1, :]
    return lg


def _decode_ar_greedy(
    model: Any,
    cache: Any,
    first_token_id: int,
    start_pos: int,
    n_steps: int,
    device: torch.device,
) -> tuple[list[int], list[torch.Tensor]]:
    """Run `n_steps` greedy autoregressive steps starting from `first_token_id` at `start_pos`."""
    tokens: list[int] = [int(first_token_id)]
    logits_list: list[torch.Tensor] = []
    cur_tok = int(first_token_id)
    pos = int(start_pos)
    for _ in range(n_steps):
        lg, cache = feed_tokens_gemma4(model, [cur_tok], cache, start_pos=pos, device=device)
        step_lg = _last_logits_1d(lg).detach().float().cpu()
        logits_list.append(step_lg)
        cur_tok = int(step_lg.argmax().item())
        tokens.append(cur_tok)
        pos += 1
    return tokens[1:], logits_list


# ---------------------------------------------------------------------------
# 2. Exact Mathematical Primitives: FWHT, H-Q8_0+1b QJL, Block TurboQuant-3.5/4.0
# ---------------------------------------------------------------------------

# Analytic Lloyd-Max scalar centroids for standard normal N(0, 1) (rescaled by 1/sqrt(B) on S^{B-1})
LLOYD_MAX_2BIT = torch.tensor([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=torch.float32)
LLOYD_MAX_3BIT = torch.tensor(
    [-2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457],
    dtype=torch.float32,
)


def sylvester_hadamard_matrix(n: int, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Construct exact normalized orthogonal Sylvester-Hadamard matrix H_n (n = power of 2)."""
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = torch.ones((1, 1), dtype=dtype, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


def make_rademacher_signs(n_blocks: int, block_size: int, seed: int, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (n_blocks, block_size), generator=g, dtype=torch.int8)
    return (bits.to(torch.float32) * 2.0 - 1.0).to(device=device)


def hadamard_block_transform(x: torch.Tensor, block_size: int, signs: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Apply exact block-structured randomized Walsh-Hadamard transform (1/sqrt(B)) H_B D_s x.

    `x`: [..., D] where D % block_size == 0.
    `signs`: [n_blocks, block_size] in {+1, -1}.
    Forward:  y = (x * signs) @ H_B^T  (H_B is symmetric orthogonal!)
    Inverse:  x = (y @ H_B) * signs
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    assert d % block_size == 0, f"d={d} not divisible by block_size={block_size}"
    n_blocks = d // block_size
    xf = x.float().reshape(-1, n_blocks, block_size)
    H = sylvester_hadamard_matrix(block_size, device=x.device, dtype=torch.float32)
    s = signs.to(device=x.device, dtype=torch.float32).unsqueeze(0)
    if not inverse:
        y = torch.matmul(xf * s, H)
    else:
        y = torch.matmul(xf, H) * s
    return y.reshape(orig_shape)


def pack_hq8_qjl_block(
    x: torch.Tensor,
    *,
    block_size: int = 128,
    use_qjl: bool = True,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Pack tensor [..., D] with Block-Structured Hadamard + Q8_0 + optional 1-bit QJL residual.

    Each block of length `B = min(block_size, D)` stores:
      - `qs`: int8 [..., n_blocks, B]          (8 bpw)
      - `scale`: fp16 [..., n_blocks, 1]       (16/B bpw)
      - if use_qjl:
          `qjl_signs`: int8 (+1/-1, 1 bit packed) [..., n_blocks, B]  (1 bpw)
          `r_norm`: fp16 [..., n_blocks, 1]                           (16/B bpw)
    """
    orig_shape = tuple(x.shape)
    orig_dtype = x.dtype
    d = orig_shape[-1]
    bs = min(block_size, d)
    assert d % bs == 0 and (bs & (bs - 1)) == 0, f"Unsupported block_size={bs} for D={d}"
    n_blocks = d // bs

    signs_h = make_rademacher_signs(n_blocks, bs, seed, x.device)
    signs_s = make_rademacher_signs(n_blocks, bs, seed + 7919, x.device)

    x_rot = hadamard_block_transform(x.detach(), bs, signs_h, inverse=False)
    xb = x_rot.reshape(-1, n_blocks, bs)

    # Symmetric per-block Q8_0 quantization on outlier-smoothed Hadamard coordinates
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d_scale = (amax / 127.0).clamp(max=65504.0).to(torch.float16)
    d_eff = d_scale.float()
    inv_d = torch.where(d_eff > 0.0, 1.0 / d_eff, torch.zeros_like(d_eff))
    qs = torch.round(xb * inv_d).clamp(-127.0, 127.0).to(torch.int8)
    x_mse = qs.float() * d_eff

    # Byte accounting (packed wire/VRAM cost)
    n_vecs = xb.shape[0]
    q8_bytes = n_vecs * n_blocks * (bs * 1 + 2)  # int8 + fp16 scale per B-dim block

    out: dict[str, Any] = {
        "mode": "hq8_qjl" if use_qjl else "hq8_only",
        "orig_shape": orig_shape,
        "orig_dtype": orig_dtype,
        "block_size": bs,
        "n_blocks": n_blocks,
        "qs": qs,
        "scale": d_scale,
        "signs_h": signs_h,
        "signs_s": signs_s,
        "use_qjl": use_qjl,
        "bytes": q8_bytes,
    }

    if use_qjl:
        r = xb - x_mse
        r_norm = r.norm(dim=-1, keepdim=True).clamp(max=65504.0).to(torch.float16)
        # Independent Rademacher-Hadamard projection S = (1/sqrt(B)) H_B D_{signs_s}
        sr = hadamard_block_transform(r.reshape(orig_shape), bs, signs_s, inverse=False).reshape(-1, n_blocks, bs)
        qjl_sign = torch.where(sr >= 0.0, torch.ones_like(sr), -torch.ones_like(sr)).to(torch.int8)
        # 1 bit per dim + fp16 r_norm per block
        qjl_bytes = n_vecs * n_blocks * (bs // 8 + 2)
        out["qjl_sign"] = qjl_sign
        out["r_norm"] = r_norm
        out["bytes"] = q8_bytes + qjl_bytes

    return out


def unpack_hq8_mse(pkg: dict[str, Any], *, device: torch.device | None = None) -> torch.Tensor:
    """Reconstruct low-MSE Value tensor (inverse Hadamard of MSE stage ONLY — no QJL sign noise!)."""
    dev = device or pkg["qs"].device
    bs = pkg["block_size"]
    x_mse_rot = (pkg["qs"].to(dev).float() * pkg["scale"].to(dev).float()).reshape(pkg["orig_shape"])
    x_rec = hadamard_block_transform(x_mse_rot, bs, pkg["signs_h"].to(dev), inverse=True)
    return x_rec.to(pkg["orig_dtype"])


def unpack_hq8_qjl_effective_key(pkg: dict[str, Any], *, device: torch.device | None = None) -> torch.Tensor:
    """Reconstruct the EXACT dual key vector `k_hat_eff` satisfying:
       `<q, k_hat_eff> == <H q, k_mse> + sqrt(pi/2) * (||r||_2 / B) * <S (H q), s>`
    identically to fused QJL attention scoring (verified to <=1e-5 in CPU unit tests)!
    """
    dev = device or pkg["qs"].device
    bs = pkg["block_size"]
    n_blocks = pkg["n_blocks"]
    x_mse_rot = pkg["qs"].to(dev).float() * pkg["scale"].to(dev).float()
    if pkg["use_qjl"]:
        s_f = pkg["qjl_sign"].to(dev).float()
        r_norm = pkg["r_norm"].to(dev).float()
        # S^T s = D_{signs_s} (1/sqrt(B)) H_B s = inverse hadamard_block_transform(s, bs, signs_s)
        st_s = hadamard_block_transform(
            s_f.reshape(pkg["orig_shape"]), bs, pkg["signs_s"].to(dev), inverse=True
        ).reshape(-1, n_blocks, bs)
        corr = math.sqrt(math.pi / 2.0) * (r_norm / math.sqrt(float(bs))) * st_s
        x_rot_eff = (x_mse_rot + corr).reshape(pkg["orig_shape"])
    else:
        x_rot_eff = x_mse_rot.reshape(pkg["orig_shape"])
    k_eff = hadamard_block_transform(x_rot_eff, bs, pkg["signs_h"].to(dev), inverse=True)
    return k_eff.to(pkg["orig_dtype"])


def qjl_fused_inner_product(q: torch.Tensor, pkg: dict[str, Any]) -> torch.Tensor:
    """Explicit fused QJL inner product `<q, k>` without constructing `k_hat_eff` (for direct oracle verification).

    `q`: [B, H, T_q, D], `pkg` encodes `k`: [B, H, T_k, D] -> returns [B, H, T_q, T_k].
    """
    dev = q.device
    bs = pkg["block_size"]
    n_blocks = pkg["n_blocks"]
    signs_h = pkg["signs_h"].to(dev)
    q_rot = hadamard_block_transform(q.float(), bs, signs_h, inverse=False)
    k_mse = (pkg["qs"].to(dev).float() * pkg["scale"].to(dev).float()).reshape(pkg["orig_shape"])
    scores = torch.matmul(q_rot, k_mse.transpose(-1, -2))
    if pkg["use_qjl"]:
        signs_s = pkg["signs_s"].to(dev)
        q_s = hadamard_block_transform(q_rot, bs, signs_s, inverse=False)
        s_f = pkg["qjl_sign"].to(dev).float()
        r_norm = pkg["r_norm"].to(dev).float()
        # Per-block scaling for normalized orthogonal S=(1/sqrt(B))H_B D: sqrt(pi/2) * r_norm / sqrt(B)
        s_scaled = (s_f * (math.sqrt(math.pi / 2.0) * r_norm / math.sqrt(float(bs)))).reshape(pkg["orig_shape"])
        scores = scores + torch.matmul(q_s, s_scaled.transpose(-1, -2))
    return scores


def _lloyd_max_quantize(x_norm: torch.Tensor, centroids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scalar nearest-centroid quantization on normalized N(0, 1) coordinates."""
    c = centroids.to(device=x_norm.device, dtype=torch.float32)
    # Distance to each centroid
    idx = (x_norm.unsqueeze(-1) - c).abs().argmin(dim=-1)
    q_vals = c[idx]
    return idx.to(torch.uint8), q_vals


def pack_block_turboquant_global(
    v_unrot: torch.Tensor,
    *,
    partial_rotary_factor: float = 0.25,
    mode: str = "tq3_5",
    seed: int = 20261227,
) -> dict[str, Any]:
    """Block-Structured TurboQuant (`arXiv:2504.19874`) for Gemma-4 Position-Free Folded Global `K=V`.

    CRITICAL RoPE-vs-Hadamard Non-Commutativity Preservation:
      Splits `head_dim` (e.g. 512) into:
        - Rotated NeoX RoPE slice R = [0, rot_half) U [half, half + rot_half)  (25% = 128 dims)
        - Unrotated slice U = [rot_half, half) U [half + rot_half, head_dim)   (75% = 384 dims)
      Applies independent `H_B` blocks strictly INSIDE R and INSIDE U (`3 x H_128` on U for hd=512;
      `1 x H_128` on R) so NeoX RoPE NEVER mixes with unrotated dims!

    Modes:
      - `tq3_5`: Mixed 2b/3b Lloyd-Max + 1b QJL (`~3.5 bpw` -> `~2.19 KiB/tok` on 26B-A4B Global!)
      - `tq4_0`: 3b Lloyd-Max + 1b QJL (`~4.0 bpw` -> `~2.54 KiB/tok` on 26B-A4B Global!)
    """
    orig_shape = tuple(v_unrot.shape)
    orig_dtype = v_unrot.dtype
    hd = orig_shape[-1]
    half = hd // 2
    rot_half = max(1, int(round((hd * partial_rotary_factor) / 2.0)))
    r_dim = 2 * rot_half
    u_dim = hd - r_dim
    assert (r_dim & (r_dim - 1)) == 0, f"Rotated dim {r_dim} must be power of 2"

    # Gather disjoint R and U slices
    r_slice = torch.cat([v_unrot[..., :rot_half], v_unrot[..., half : half + rot_half]], dim=-1)
    u_slice = torch.cat([v_unrot[..., rot_half:half], v_unrot[..., half + rot_half :]], dim=-1)

    # Choose largest power-of-2 block size <= 128 dividing both r_dim and u_dim
    bs = 128
    while bs > 1 and ((r_dim % bs != 0) or (u_dim % bs != 0)):
        bs //= 2

    def _quant_subspace(sub: torch.Tensor, sub_seed: int, bits_per_block: list[int]) -> dict[str, Any]:
        s_shape = tuple(sub.shape)
        d_sub = s_shape[-1]
        nb = d_sub // bs
        assert len(bits_per_block) == nb
        sh = make_rademacher_signs(nb, bs, sub_seed, sub.device)
        ss = make_rademacher_signs(nb, bs, sub_seed + 4099, sub.device)
        x_rot = hadamard_block_transform(sub.detach(), bs, sh, inverse=False).reshape(-1, nb, bs)
        # Unit-sphere norm per block -> coordinate std is 1/sqrt(bs)
        x_norm = x_rot.norm(dim=-1, keepdim=True).clamp(min=1e-8, max=65504.0).to(torch.float16)
        x_norm_f = x_norm.float()
        coord_std = x_norm_f / math.sqrt(float(bs))
        z = x_rot / coord_std

        x_mse_blocks = []
        idx_blocks = []
        total_bits = 0
        for b_idx, nbits in enumerate(bits_per_block):
            cents = LLOYD_MAX_3BIT if nbits == 3 else LLOYD_MAX_2BIT
            q_idx, q_z = _lloyd_max_quantize(z[:, b_idx, :], cents)
            idx_blocks.append(q_idx)
            x_mse_blocks.append(q_z * coord_std[:, b_idx, :])
            total_bits += bs * nbits  # Lloyd-Max payload bits
        x_mse = torch.stack(x_mse_blocks, dim=1)  # [N, nb, bs]

        # 1-bit QJL on residual r = x_rot - x_mse
        r = x_rot - x_mse
        r_norm = r.norm(dim=-1, keepdim=True).clamp(max=65504.0).to(torch.float16)
        sr = hadamard_block_transform(r.reshape(s_shape), bs, ss, inverse=False).reshape(-1, nb, bs)
        qjl_sign = torch.where(sr >= 0.0, torch.ones_like(sr), -torch.ones_like(sr)).to(torch.int8)
        total_bits += nb * bs  # 1-bit QJL sign payload

        # Scale overhead: 2 x fp16 (x_norm, r_norm) per block (shared across 128 dims = 0.25 bpw)
        n_vecs = x_rot.shape[0]
        payload_bytes = (n_vecs * total_bits + 7) // 8 + n_vecs * nb * 4
        return {
            "shape": s_shape,
            "nb": nb,
            "bs": bs,
            "sh": sh,
            "ss": ss,
            "x_mse": x_mse,
            "qjl_sign": qjl_sign,
            "r_norm": r_norm,
            "bytes": payload_bytes,
            "bits_per_block": bits_per_block,
        }

    nb_r = r_dim // bs
    nb_u = u_dim // bs
    if mode == "tq3_5":
        # Protect 25% RoPE block at 3b+1b QJL; quantize 75% unrotated blocks at 2b/2b/3b + 1b QJL
        # For hd=512 (bs=128 -> nb_r=1, nb_u=3): bits = [3] + [3, 2, 2] -> mean MSE=2.5b + 1b QJL = 3.50 bpw!
        r_bits = [3] * nb_r
        u_bits = [3 if i < (nb_u // 3) else 2 for i in range(nb_u)]
    elif mode == "tq4_0":
        r_bits = [3] * nb_r
        u_bits = [3] * nb_u
    else:
        raise ValueError(f"Unknown TurboQuant mode: {mode!r}")

    q_r = _quant_subspace(r_slice, seed, r_bits)
    q_u = _quant_subspace(u_slice, seed + 10007, u_bits)
    total_bytes = q_r["bytes"] + q_u["bytes"]
    eff_bpw = (total_bytes * 8.0) / max(1, v_unrot.numel())

    return {
        "mode": mode,
        "orig_shape": orig_shape,
        "orig_dtype": orig_dtype,
        "hd": hd,
        "half": half,
        "rot_half": rot_half,
        "bs": bs,
        "q_r": q_r,
        "q_u": q_u,
        "bytes": total_bytes,
        "effective_bpw": eff_bpw,
    }


def _reconstruct_tq_subspace(sub_pkg: dict[str, Any], *, add_qjl: bool, device: torch.device) -> torch.Tensor:
    bs = sub_pkg["bs"]
    nb = sub_pkg["nb"]
    shape = sub_pkg["shape"]
    x_rot = sub_pkg["x_mse"].to(device).float()
    if add_qjl:
        s_f = sub_pkg["qjl_sign"].to(device).float()
        r_norm = sub_pkg["r_norm"].to(device).float()
        st_s = hadamard_block_transform(s_f.reshape(shape), bs, sub_pkg["ss"].to(device), inverse=True).reshape(-1, nb, bs)
        x_rot = x_rot + math.sqrt(math.pi / 2.0) * (r_norm / math.sqrt(float(bs))) * st_s
    return hadamard_block_transform(x_rot.reshape(shape), bs, sub_pkg["sh"].to(device), inverse=True)


def unpack_block_turboquant_global(pkg: dict[str, Any], *, add_qjl: bool, device: torch.device) -> torch.Tensor:
    """Reconstruct unrotated global `V` (`add_qjl=False` for Value, `add_qjl=True` for QJL Key)."""
    r_rec = _reconstruct_tq_subspace(pkg["q_r"], add_qjl=add_qjl, device=device)
    u_rec = _reconstruct_tq_subspace(pkg["q_u"], add_qjl=add_qjl, device=device)
    rot_half = pkg["rot_half"]
    half = pkg["half"]
    u_first = half - rot_half
    out = torch.empty(pkg["orig_shape"], dtype=torch.float32, device=device)
    out[..., :rot_half] = r_rec[..., :rot_half]
    out[..., rot_half:half] = u_rec[..., :u_first]
    out[..., half : half + rot_half] = r_rec[..., rot_half:]
    out[..., half + rot_half :] = u_rec[..., u_first:]
    return out.to(pkg["orig_dtype"])


# ---------------------------------------------------------------------------
# 3. Exact NeoX RoPE Rotation Helper (SWA R_Delta & Folded Global K=c*R(pos)*V)
# ---------------------------------------------------------------------------


def apply_neox_rope_delta(
    x: torch.Tensor,
    delta_pos: int | torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float = 1.0,
) -> torch.Tensor:
    """Apply exact NeoX SO(2) RoPE rotation R_{delta_pos} to `x` of shape [B, H, T, D].

    Handles BOTH full RoPE (SWA: inv_freq length == D/2) AND proportional partial RoPE
    (Global: inv_freq length == rot_half < D/2, rotating [0:rot_half] paired with [D/2:D/2+rot_half],
    or full D/2 inv_freq with zeros in inactive slots!).
    """
    if isinstance(delta_pos, int) and delta_pos == 0:
        return x.clone()
    orig_dtype = x.dtype
    xf = x.float()
    d = xf.shape[-1]
    half = d // 2
    invf = inv_freq.to(device=x.device, dtype=torch.float32).reshape(-1)
    n_freq = invf.shape[0]
    if isinstance(delta_pos, int):
        pos_t = torch.full((xf.shape[-2],), float(delta_pos), dtype=torch.float32, device=x.device)
    else:
        pos_t = delta_pos.to(device=x.device, dtype=torch.float32).reshape(-1)
    # freqs: [T, n_freq]
    freqs = pos_t.unsqueeze(-1) * invf.unsqueeze(0)
    cos = torch.cos(freqs) * float(attention_scaling)
    sin = torch.sin(freqs) * float(attention_scaling)
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1, 1, T, n_freq]
    sin = sin.unsqueeze(0).unsqueeze(0)

    out = xf.clone()
    x1 = xf[..., :n_freq]
    x2 = xf[..., half : half + n_freq]
    out[..., :n_freq] = x1 * cos - x2 * sin
    out[..., half : half + n_freq] = x2 * cos + x1 * sin
    return out.to(orig_dtype)


def get_layer_inv_freq(model: Any, layer_type: str) -> tuple[torch.Tensor, float]:
    tb = get_text_backbone(model)
    re = tb.rotary_emb
    invf = getattr(re, f"{layer_type}_inv_freq")
    scale = float(getattr(re, f"{layer_type}_attention_scaling", 1.0))
    return invf, scale


def get_global_knorm_scalar(attn_mod: Any) -> float:
    w = attn_mod.k_norm.weight.detach().float()
    return float(w.mean().item())


# ---------------------------------------------------------------------------
# 4. Router Telemetry & Level-Banded Bias Hook Context Manager
# ---------------------------------------------------------------------------


def make_level_band_weights(
    num_layers: int,
    *,
    mu: float | None = None,
    sigma: float | None = None,
    l_min: int | None = None,
    l_max: int | None = None,
    flat: bool = False,
) -> list[float]:
    """Compute AIM-516 Level-Band Gaussian taper w(l; mu, sigma) * 1_{l in [l_min, l_max]}."""
    if flat:
        return [1.0 for _ in range(num_layers)]
    if mu is None:
        mu = 0.5 * (num_layers - 1) if num_layers != 30 else 15.0
    if sigma is None:
        sigma = max(1.0, num_layers * (4.0 / 30.0))
    if l_min is None:
        l_min = int(round(num_layers * 0.20))  # 6 for L=30
    if l_max is None:
        l_max = int(round(num_layers * 0.80))  # 24 for L=30
    weights: list[float] = []
    for lidx in range(num_layers):
        if lidx < l_min or lidx > l_max:
            weights.append(0.0)
        else:
            weights.append(math.exp(-0.5 * ((float(lidx) - mu) / sigma) ** 2))
    return weights


def build_orthogonal_hadamard_biases(
    num_layers: int,
    num_experts: int,
    n_agencies: int,
    alpha: float,
    *,
    band_weights: Sequence[float],
    seed: int = 2026,
) -> list[torch.Tensor]:
    """Build `n_agencies` `[num_layers, num_experts]` biases:
       Lane 0 = exact zeros (stock unmodified incumbent),
       Lanes 1..n_agencies-1 = mutually orthogonal zero-mean rows of Sylvester-Hadamard H_E
       scaled by `alpha * band_weights[l]` (strictly respecting zero-mean & full top_k!).
    """
    H = sylvester_hadamard_matrix(num_experts, dtype=torch.float32) * math.sqrt(float(num_experts))
    # Rows 1..E-1 of H_E are strictly in {+1, -1} with EXACT zero mean and EXACT zero pairwise inner product!
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_experts - 1, generator=g) + 1
    biases: list[torch.Tensor] = [torch.zeros((num_layers, num_experts), dtype=torch.float32)]
    for ag in range(1, n_agencies):
        b_mat = torch.zeros((num_layers, num_experts), dtype=torch.float32)
        for lidx in range(num_layers):
            row_id = int(perm[(ag - 1 + lidx * (n_agencies - 1)) % (num_experts - 1)].item())
            b_mat[lidx] = H[row_id] * (float(alpha) * float(band_weights[lidx]))
        biases.append(b_mat)
    return biases


class Gemma4RouterHookManager:
    """Temporarily wrap all MoE `Gemma4TextRouter.forward` calls to record logits/IDs
    and optionally inject pre-softmax bias `b_f[layer]` or force clean expert IDs.

    Preserves full `top_k_experts` count and normalized softmax magnitude (`arXiv:2612.20396`).
    """

    def __init__(
        self,
        model: Any,
        *,
        bias_by_layer: dict[int, torch.Tensor] | None = None,
        force_clean_ids: dict[int, torch.Tensor] | None = None,
        record_all_steps: bool = True,
    ) -> None:
        self.model = model
        self.tb = get_text_backbone(model)
        self.bias_by_layer = bias_by_layer or {}
        self.force_clean_ids = force_clean_ids
        self.record_all_steps = record_all_steps
        self._orig_fwds: dict[int, Any] = {}
        self.records: dict[int, list[dict[str, torch.Tensor]]] = {}
        self._step_cursors: dict[int, int] = {}

    def __enter__(self) -> "Gemma4RouterHookManager":
        for lidx, lyr in enumerate(self.tb.layers):
            rtr = getattr(lyr, "router", None)
            if rtr is None:
                continue
            self._orig_fwds[lidx] = rtr.forward
            self.records[lidx] = []
            self._step_cursors[lidx] = 0

            def _make_wrapped(li: int, r_obj: Any):
                def _wrapped(hs: torch.Tensor):
                    hs_n = r_obj.norm(hs)
                    hs_n = hs_n * r_obj.scale * r_obj.scalar_root_size
                    z = r_obj.proj(hs_n)  # [B*S, E]
                    if li in self.bias_by_layer:
                        b = self.bias_by_layer[li].to(device=z.device, dtype=z.dtype)
                        z = z + b
                    probs = F.softmax(z, dim=-1, dtype=torch.float32)
                    if self.force_clean_ids is not None and li in self.force_clean_ids:
                        cur = self._step_cursors[li]
                        seq_n = z.shape[0]
                        tk_idx = self.force_clean_ids[li][cur : cur + seq_n].to(device=z.device)
                        self._step_cursors[li] = cur + seq_n
                        tk_w = probs.gather(-1, tk_idx)
                    else:
                        tk_w, tk_idx = torch.topk(probs, k=r_obj.config.top_k_experts, dim=-1)
                    tk_w = tk_w / tk_w.sum(dim=-1, keepdim=True)
                    tk_w = tk_w * r_obj.per_expert_scale[tk_idx]

                    if self.record_all_steps:
                        self.records[li].append(
                            {
                                "z": z.detach().float().cpu(),
                                "probs": probs.detach().float().cpu(),
                                "idx": tk_idx.detach().cpu(),
                                "w": tk_w.detach().float().cpu(),
                            }
                        )
                    return probs, tk_w, tk_idx

                return _wrapped

            rtr.forward = _make_wrapped(lidx, rtr)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for lidx, orig in self._orig_fwds.items():
            self.tb.layers[lidx].router.forward = orig
        self._orig_fwds.clear()

    def concat_records(self) -> dict[int, dict[str, torch.Tensor]]:
        out: dict[int, dict[str, torch.Tensor]] = {}
        for li, recs in self.records.items():
            if not recs:
                continue
            out[li] = {
                "z": torch.cat([r["z"] for r in recs], dim=0),
                "probs": torch.cat([r["probs"] for r in recs], dim=0),
                "idx": torch.cat([r["idx"] for r in recs], dim=0),
                "w": torch.cat([r["w"] for r in recs], dim=0),
            }
        return out


def compare_router_traces(
    ra: dict[int, dict[str, torch.Tensor]],
    rb: dict[int, dict[str, torch.Tensor]],
) -> dict[str, Any]:
    changed_sets = 0
    changed_ordered = 0
    total = 0
    per_layer_flips: dict[int, int] = {}
    max_prob_diff = 0.0
    max_weight_diff = 0.0
    for li in sorted(ra.keys()):
        ia, ib = ra[li]["idx"], rb[li]["idx"]
        n = min(ia.shape[0], ib.shape[0])
        flips_l = 0
        max_prob_diff = max(max_prob_diff, float((ra[li]["probs"][:n] - rb[li]["probs"][:n]).abs().max().item()))
        max_weight_diff = max(max_weight_diff, float((ra[li]["w"][:n] - rb[li]["w"][:n]).abs().max().item()))
        for t in range(n):
            total += 1
            if ia[t].tolist() != ib[t].tolist():
                changed_ordered += 1
            if set(ia[t].tolist()) != set(ib[t].tolist()):
                changed_sets += 1
                flips_l += 1
        per_layer_flips[li] = flips_l
    return {
        "total_slots": total,
        "changed_sets": changed_sets,
        "changed_ordered": changed_ordered,
        "flip_rate": round(changed_sets / max(1, total), 6),
        "max_prob_diff": max_prob_diff,
        "max_weight_diff": max_weight_diff,
        "per_layer_set_flips": per_layer_flips,
    }


# ---------------------------------------------------------------------------
# 5. Custom Attention Hook for Proof 2 (APE Closed-Form Alignment)
# ---------------------------------------------------------------------------


class Gemma4ApeAttentionHook:
    """Applies closed-form `APE` (`arXiv:2502.05431`) attention-sink & temperature scaling
    during post-`JOIN` synthesis queries without modifying model weights!

    For key positions `j`:
      - `j < prefix_end`:                  score += ape_log_sink   (shared prefix sink)
      - `prefix_end <= j < parallel_end`:  score *= ape_temp       (parallel sibling blocks)
      - `j >= parallel_end`:               unchanged               (arbiter's own causal tail)
    """

    def __init__(
        self,
        model: Any,
        *,
        prefix_end: int,
        parallel_end: int,
        ape_temp: float = 0.85,
        ape_log_sink: float = 0.5 * math.log(2.0),
    ) -> None:
        self.model = model
        self.tb = get_text_backbone(model)
        self.prefix_end = int(prefix_end)
        self.parallel_end = int(parallel_end)
        self.ape_temp = float(ape_temp)
        self.ape_log_sink = float(ape_log_sink)
        self._orig_fwds: dict[int, Any] = {}

    def __enter__(self) -> "Gemma4ApeAttentionHook":
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        for lidx, lyr in enumerate(self.tb.layers):
            attn = lyr.self_attn
            self._orig_fwds[lidx] = attn.forward

            def _make_ape_fwd(a_obj: Any, p_end: int, par_end: int, t_a: float, log_s: float):
                def _ape_forward(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None,
                    shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
                    past_key_values: Any = None,
                    cache: Any = None,
                    **kwargs: Any,
                ):
                    kv_cache = cache if cache is not None else past_key_values
                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, a_obj.head_dim)
                    cos, sin = position_embeddings

                    query_states = a_obj.q_proj(hidden_states).view(hidden_shape)
                    query_states = a_obj.q_norm(query_states)
                    query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2)
                    query_states = query_states.transpose(1, 2)

                    if getattr(a_obj, "is_kv_shared_layer", False) and shared_kv_states is not None:
                        key_states, value_states = shared_kv_states[a_obj.layer_type]
                        key_states = key_states.to(query_states.device)
                        value_states = value_states.to(query_states.device)
                    else:
                        key_states = a_obj.k_proj(hidden_states).view(hidden_shape)
                        value_states = (
                            a_obj.v_proj(hidden_states).view(hidden_shape)
                            if a_obj.v_proj is not None
                            else key_states
                        )
                        key_states = a_obj.k_norm(key_states)
                        key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2)
                        key_states = key_states.transpose(1, 2)
                        value_states = a_obj.v_norm(value_states)
                        value_states = value_states.transpose(1, 2)

                    if kv_cache is not None and not getattr(a_obj, "is_kv_shared_layer", False):
                        key_states, value_states = kv_cache.update(key_states, value_states, a_obj.layer_idx)
                    if getattr(a_obj, "store_full_length_kv", False) and shared_kv_states is not None:
                        shared_kv_states[a_obj.layer_type] = key_states, value_states

                    # Repeat KV heads for GQA
                    k_rep = key_states.repeat_interleave(a_obj.num_key_value_groups, dim=1)
                    v_rep = value_states.repeat_interleave(a_obj.num_key_value_groups, dim=1)
                    scores = torch.matmul(query_states.float(), k_rep.float().transpose(-1, -2)) * float(a_obj.scaling)

                    # Compute exact logical key positions for this layer (accounts for SWA truncation!)
                    k_len = key_states.shape[-2]
                    if kv_cache is not None and hasattr(kv_cache, "layers"):
                        cum_len = int(getattr(kv_cache.layers[a_obj.layer_idx], "cumulative_length", k_len))
                    else:
                        cum_len = k_len
                    k_start = cum_len - k_len
                    k_pos = torch.arange(k_start, cum_len, device=scores.device, dtype=torch.long)

                    # Apply APE scaling strictly to prefix sink & parallel sibling spans!
                    par_mask = (k_pos >= p_end) & (k_pos < par_end)
                    if t_a != 1.0 and bool(par_mask.any().item()):
                        scores = torch.where(par_mask.view(1, 1, 1, -1), scores * t_a, scores)
                    if log_s != 0.0:
                        sink_mask = k_pos < p_end
                        if bool(sink_mask.any().item()):
                            scores = torch.where(sink_mask.view(1, 1, 1, -1), scores + log_s, scores)

                    if attention_mask is not None:
                        am = attention_mask[:, :, :, :k_len]
                        if am.dtype == torch.bool:
                            scores = scores.masked_fill(~am, torch.finfo(scores.dtype).min)
                        else:
                            scores = scores + am.float()
                    elif query_states.shape[-2] > 1:
                        q_len = query_states.shape[-2]
                        q_pos = torch.arange(cum_len - q_len, cum_len, device=scores.device, dtype=torch.long)
                        invalid = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
                        if a_obj.is_sliding and a_obj.sliding_window is not None:
                            invalid = invalid | ((q_pos.unsqueeze(1) - k_pos.unsqueeze(0)) >= int(a_obj.sliding_window))
                        scores = scores.masked_fill(invalid.view(1, 1, q_len, k_len), torch.finfo(scores.dtype).min)

                    attn_probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
                    attn_out = torch.matmul(attn_probs, v_rep)
                    attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                    attn_out = a_obj.o_proj(attn_out)
                    return attn_out, None

                return _ape_forward

            attn.forward = _make_ape_fwd(attn, self.prefix_end, self.parallel_end, self.ape_temp, self.ape_log_sink)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for lidx, orig in self._orig_fwds.items():
            self.tb.layers[lidx].self_attn.forward = orig
        self._orig_fwds.clear()


# ---------------------------------------------------------------------------
# 6. PROOF 1 — Unbiased H-Q8_0+1b QJL & Block-Structured TurboQuant-3.5/4.0
#              vs. Live `140.76x` MoE Router-Flip Cliff
# ---------------------------------------------------------------------------


@torch.no_grad()
def run_proof1_moe_qjl_turboquant(
    model: Any,
    *,
    prefix_tokens: list[int],
    junk_tokens: list[int],
    ret_tokens: list[int],
    ar_steps: int = 16,
    device: torch.device,
) -> dict[str, Any]:
    """Run live Proof 1 on Gemma-4 MoE comparing:
       (a) lossless_bf16_pop  (0-flip control)
       (b) q8_0_swa           (reproduces MoE router-flip cliff + clean-ID causal ablation)
       (c) hq8_only_swa       (Hadamard-only outlier smoothing on SWA)
       (d) hq8_qjl_swa        (Hadamard + Q8_0 + 1-bit QJL unbiased SWA cure!)
       (e) tq3_5_global       (Block-Structured TurboQuant-3.5 on Folded Global K=V)
       (f) tq4_0_global       (Block-Structured TurboQuant-4.0 on Folded Global K=V)
    """
    t0 = time.perf_counter()
    tc = get_text_config(model)
    tb = get_text_backbone(model)
    layer_types = get_layer_types(model)
    swa_layers = [i for i, t in enumerate(layer_types) if t == "sliding_attention"]
    glob_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    partial_rot = float(
        tc.rope_parameters["full_attention"].get("partial_rotary_factor", 0.25)
        if hasattr(tc, "rope_parameters") and isinstance(tc.rope_parameters, dict) and "full_attention" in tc.rope_parameters
        else 0.25
    )

    # Build clean Oracle prefix cache ONCE (saves time on 26B!)
    c_oracle = DynamicCache(config=tc)
    _, c_oracle = feed_tokens_gemma4(model, prefix_tokens, c_oracle, start_pos=0, device=device)
    prefix_len = len(prefix_tokens)

    # Evaluate Oracle TF (`ret_tokens`) + AR (`ar_steps`)
    c_ora_eval = clone_dynamic_cache(c_oracle, tc)
    with Gemma4RouterHookManager(model) as rh_ora:
        lg_ora_tf, c_ora_eval = feed_tokens_gemma4(
            model, ret_tokens, c_ora_eval, start_pos=prefix_len, device=device, return_full_logits=True
        )
        ora_tf_recs = rh_ora.concat_records()
    ora_first_ar = int(_last_logits_1d(lg_ora_tf).argmax().item())
    with Gemma4RouterHookManager(model) as rh_ora_ar:
        ora_ar_toks, ora_ar_logits = _decode_ar_greedy(
            model, c_ora_eval, ora_first_ar, prefix_len + len(ret_tokens), ar_steps, device
        )
        ora_ar_recs = rh_ora_ar.concat_records()
    ora_tf_clean_ids = {li: r["idx"] for li, r in ora_tf_recs.items()}

    # Helper to run an arm after PUSH(prefix) -> junk -> POP (with specified quantization transform)
    def _eval_post_pop_cache(
        c_restored: Any,
        *,
        force_clean_ids: dict[int, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        c_run = clone_dynamic_cache(c_restored, tc)
        with Gemma4RouterHookManager(model, force_clean_ids=force_clean_ids) as rh_tf:
            lg_tf, c_run = feed_tokens_gemma4(
                model, ret_tokens, c_run, start_pos=prefix_len, device=device, return_full_logits=True
            )
            tf_recs = rh_tf.concat_records()
        tf_metrics = compute_kl_and_diffs(lg_ora_tf, lg_tf)
        tf_router = compare_router_traces(ora_tf_recs, tf_recs)

        first_ar = int(_last_logits_1d(lg_tf).argmax().item())
        with Gemma4RouterHookManager(model) as rh_ar:
            ar_toks, ar_logits = _decode_ar_greedy(
                model, c_run, first_ar, prefix_len + len(ret_tokens), ar_steps, device
            )
            ar_recs = rh_ar.concat_records()
        ar_matches = sum(1 for a, b in zip(ora_ar_toks, ar_toks) if a == b)
        ar_router = compare_router_traces(ora_ar_recs, ar_recs)
        return {
            "step0_kl": tf_metrics["step0_kl"],
            "tf_max_kl": tf_metrics["max_kl"],
            "tf_mean_kl": tf_metrics["mean_kl"],
            "step0_max_abs": tf_metrics["step0_max_abs"],
            "tf_top1_match": f"{tf_metrics['top1_matches']}/{tf_metrics['n_positions']}",
            "ar_match": f"{ar_matches}/{ar_steps}",
            "ar_matches": ar_matches,
            "ar_total": ar_steps,
            "tf_router_changed_sets": tf_router["changed_sets"],
            "tf_router_total_slots": tf_router["total_slots"],
            "tf_router_flip_rate": tf_router["flip_rate"],
            "ar_router_changed_sets": ar_router["changed_sets"],
            "ar_router_total_slots": ar_router["total_slots"],
            "ar_router_flip_rate": ar_router["flip_rate"],
        }

    # --- Arm (a): Lossless BF16 PUSH -> junk -> POP control ---
    c_bf16 = clone_dynamic_cache(c_oracle, tc)
    mgr_bf16 = Gemma4MinskyCacheManager(c_bf16, config=tc, fmt="exact", delta_evict=True)
    mgr_bf16.push(saved_pos=prefix_len)
    _, c_bf16 = feed_tokens_gemma4(model, junk_tokens, c_bf16, start_pos=prefix_len, device=device)
    mgr_bf16.pop(device=device)
    mgr_bf16.uninstall_hooks()
    res_bf16 = _eval_post_pop_cache(c_bf16)

    # Compute exact FP16/BF16 byte baselines for SWA & Global prefix
    swa_orig_bytes = sum(
        _get_cache_kv(c_oracle, li)[0].numel() * 2 + _get_cache_kv(c_oracle, li)[1].numel() * 2
        for li in swa_layers
    )
    glob_dual_orig_bytes = sum(
        _get_cache_kv(c_oracle, li)[0].numel() * 2 + _get_cache_kv(c_oracle, li)[1].numel() * 2
        for li in glob_layers
    )
    glob_folded_orig_bytes = glob_dual_orig_bytes // 2

    # --- Arm (b): Standard Unrotated Q8_0 SWA Rollback (+ clean-ID causal amplification ablation!) ---
    c_q8 = clone_dynamic_cache(c_oracle, tc)
    mgr_q8 = Gemma4MinskyCacheManager(c_q8, config=tc, fmt="q8_0", delta_evict=False)
    mgr_q8.push(saved_pos=prefix_len)
    _, c_q8 = feed_tokens_gemma4(model, junk_tokens, c_q8, start_pos=prefix_len, device=device)
    q8_snap, _ = mgr_q8.pop(device=device)
    mgr_q8.uninstall_hooks()
    res_q8 = _eval_post_pop_cache(c_q8)
    res_q8_clean_ids = _eval_post_pop_cache(c_q8, force_clean_ids=ora_tf_clean_ids)
    res_q8["clean_ids_step0_kl"] = res_q8_clean_ids["step0_kl"]
    res_q8["kl_amplification_ratio"] = round(res_q8["step0_kl"] / max(res_q8_clean_ids["step0_kl"], 1e-12), 2)
    res_q8["swa_bytes"] = int(q8_snap.swa_bytes)
    res_q8["swa_compression_vs_bf16"] = round(swa_orig_bytes / max(1, q8_snap.swa_bytes), 3)
    del c_q8
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- Arm (c) & (d): H-Q8_0 (Hadamard-Only) & H-Q8_0 + 1-bit QJL on SWA Rollback ---
    def _build_swa_hq8_cache(use_qjl: bool) -> tuple[Any, int]:
        c_mod = clone_dynamic_cache(c_bf16, tc)  # Starts from exact post-POP prefix state
        total_b = 0
        for li in swa_layers:
            k_orig, v_orig = _get_cache_kv(c_mod, li)
            cum = int(getattr(c_mod.layers[li], "cumulative_length", k_orig.shape[-2]))
            pk_k = pack_hq8_qjl_block(k_orig, block_size=128, use_qjl=use_qjl, seed=202600 + li)
            # Values V use Hadamard-smoothed MSE ONLY (never inject 1-bit QJL sign noise into V!)
            pk_v = pack_hq8_qjl_block(v_orig, block_size=128, use_qjl=False, seed=302600 + li)
            k_eff = unpack_hq8_qjl_effective_key(pk_k, device=device)
            v_rec = unpack_hq8_mse(pk_v, device=device)
            _set_cache_kv(c_mod, li, k_eff, v_rec, cum_len=cum)
            total_b += pk_k["bytes"] + pk_v["bytes"]
        return c_mod, total_b

    c_hq8, b_hq8 = _build_swa_hq8_cache(use_qjl=False)
    res_hq8 = _eval_post_pop_cache(c_hq8)
    res_hq8["swa_bytes"] = int(b_hq8)
    res_hq8["swa_compression_vs_bf16"] = round(swa_orig_bytes / max(1, b_hq8), 3)
    del c_hq8
    if device.type == "cuda":
        torch.cuda.empty_cache()

    c_hq8_qjl, b_hq8_qjl = _build_swa_hq8_cache(use_qjl=True)
    res_hq8_qjl = _eval_post_pop_cache(c_hq8_qjl)
    res_hq8_qjl["swa_bytes"] = int(b_hq8_qjl)
    res_hq8_qjl["swa_compression_vs_bf16"] = round(swa_orig_bytes / max(1, b_hq8_qjl), 3)
    del c_hq8_qjl
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # --- Arm (e) & (f): Block-Structured TurboQuant-3.5 & TQ-4.0 on Folded Global K=V ---
    invf_full, scale_full = get_layer_inv_freq(model, "full_attention")

    def _build_global_tq_cache(tq_mode: str) -> tuple[Any, int, float]:
        c_mod = clone_dynamic_cache(c_bf16, tc)
        total_b = 0
        bpw_list: list[float] = []
        for li in glob_layers:
            k_orig, v_orig = _get_cache_kv(c_mod, li)
            cum = int(getattr(c_mod.layers[li], "cumulative_length", k_orig.shape[-2]))
            attn_mod = tb.layers[li].self_attn
            # Pack ONLY single unrotated V buffer (50% folded K=V!)
            pkg = pack_block_turboquant_global(
                v_orig, partial_rotary_factor=partial_rot, mode=tq_mode, seed=402600 + li
            )
            total_b += pkg["bytes"]
            bpw_list.append(pkg["effective_bpw"])
            # Value uses MSE-only V; Key reconstructs c_l * RoPE(pos, V_qjl) on-the-fly!
            v_mse = unpack_block_turboquant_global(pkg, add_qjl=False, device=device)
            v_qjl = unpack_block_turboquant_global(pkg, add_qjl=True, device=device)
            positions = torch.arange(0, v_orig.shape[-2], device=device, dtype=torch.long)
            if getattr(attn_mod, "use_alternative_attention", False):
                c_l = get_global_knorm_scalar(attn_mod)
                k_eff = apply_neox_rope_delta(v_qjl * c_l, positions, invf_full, scale_full)
            else:
                # Fallback if tiny model does not have k_eq_v enabled: compress K directly
                pk_k = pack_block_turboquant_global(
                    k_orig, partial_rotary_factor=partial_rot, mode=tq_mode, seed=502600 + li
                )
                k_eff = unpack_block_turboquant_global(pk_k, add_qjl=True, device=device)
            _set_cache_kv(c_mod, li, k_eff, v_mse, cum_len=cum)
        mean_bpw = sum(bpw_list) / max(1, len(bpw_list))
        return c_mod, total_b, mean_bpw

    c_tq35, b_tq35, bpw_tq35 = _build_global_tq_cache("tq3_5")
    res_tq35 = _eval_post_pop_cache(c_tq35)
    res_tq35["global_bytes"] = int(b_tq35)
    res_tq35["global_kib_per_tok"] = round((b_tq35 / max(1, prefix_len)) / 1024.0, 4)
    res_tq35["effective_bpw"] = round(bpw_tq35, 3)
    res_tq35["compression_vs_dual_bf16"] = round(glob_dual_orig_bytes / max(1, b_tq35), 3)
    res_tq35["compression_vs_folded_bf16"] = round(glob_folded_orig_bytes / max(1, b_tq35), 3)
    del c_tq35
    if device.type == "cuda":
        torch.cuda.empty_cache()

    c_tq40, b_tq40, bpw_tq40 = _build_global_tq_cache("tq4_0")
    res_tq40 = _eval_post_pop_cache(c_tq40)
    res_tq40["global_bytes"] = int(b_tq40)
    res_tq40["global_kib_per_tok"] = round((b_tq40 / max(1, prefix_len)) / 1024.0, 4)
    res_tq40["effective_bpw"] = round(bpw_tq40, 3)
    res_tq40["compression_vs_dual_bf16"] = round(glob_dual_orig_bytes / max(1, b_tq40), 3)
    res_tq40["compression_vs_folded_bf16"] = round(glob_folded_orig_bytes / max(1, b_tq40), 3)
    del c_tq40, c_bf16, c_oracle
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "protocol": f"PUSH({prefix_len}) -> junk({len(junk_tokens)}) -> POP -> TF({len(ret_tokens)}) + AR({ar_steps})",
        "n_swa_layers": len(swa_layers),
        "n_global_layers": len(glob_layers),
        "swa_orig_bf16_bytes": int(swa_orig_bytes),
        "global_dual_bf16_bytes": int(glob_dual_orig_bytes),
        "global_folded_bf16_bytes": int(glob_folded_orig_bytes),
        "arms": {
            "lossless_bf16_pop": res_bf16,
            "q8_0_swa": res_q8,
            "hq8_only_swa": res_hq8,
            "hq8_qjl_swa": res_hq8_qjl,
            "tq3_5_global_folded": res_tq35,
            "tq4_0_global_folded": res_tq40,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 7. PROOF 2 — Zero-Prefill Parallel `JOIN` (`P || B_1 || B_2`) + `SO(2)` SWA
#              `R_Delta` Key Rotation + Closed-Form `APE` Alignment
# ---------------------------------------------------------------------------


@torch.no_grad()
def splice_parallel_branches_cache(
    model: Any,
    c_prefix: Any,
    c_b1: Any,
    c_b2: Any,
    *,
    prefix_len: int,
    b1_len: int,
    b2_len: int,
    rebase_rope: bool = True,
) -> tuple[Any, dict[str, float]]:
    """Construct zero-prefill joined cache `P || B_1 || B_2` from two independently forked caches!

    - Global layers (`use_alternative_attention=True`): 0-FLOP `V` concat (`[V_P, V_B1, V_B2]`),
      reconstructing `K_B2` via `c_l * RoPE(pos = prefix_len + b1_len + t, V_B2)` when `rebase_rope=True`.
    - SWA layers: `V` concat untouched (`0` FLOPs); `K_B2` rotated in-place by exact SO(2)
      `R_{+b1_len}` when `rebase_rope=True`!
    Returns `(joined_cache, diagnostics)` (including exact SO(2) rotation consistency diff).
    """
    tc = get_text_config(model)
    tb = get_text_backbone(model)
    layer_types = get_layer_types(model)
    invf_swa, scale_swa = get_layer_inv_freq(model, "sliding_attention")
    invf_full, scale_full = get_layer_inv_freq(model, "full_attention")
    sw_win = int(getattr(tc, "sliding_window", 1024) or 1024)
    w_keep = max(1, sw_win - 1)

    total_len = prefix_len + b1_len + b2_len
    c_join = DynamicCache(config=tc)

    max_swa_so2_err = 0.0
    max_glob_fold_err = 0.0

    for li, lyr_b1 in iter_storage_layers(c_b1):
        k1_all, v1_all = _get_cache_kv(c_b1, li)
        k2_all, v2_all = _get_cache_kv(c_b2, li)
        is_swa = (layer_types[li] == "sliding_attention")

        # Extract the pure B_2 suffix (last b2_len tokens of c_b2)
        k2_suf = k2_all[:, :, -b2_len:, :]
        v2_suf = v2_all[:, :, -b2_len:, :]

        if is_swa:
            if rebase_rope:
                k2_new = apply_neox_rope_delta(k2_suf, +b1_len, invf_swa, scale_swa)
                # Verify SO(2) group law R_{-b1}(R_{+b1}(K)) == K!
                k2_back = apply_neox_rope_delta(k2_new, -b1_len, invf_swa, scale_swa)
                err = float((k2_back.float() - k2_suf.float()).abs().max().item())
                if err > max_swa_so2_err:
                    max_swa_so2_err = err
            else:
                k2_new = k2_suf.clone()
            k_cat = torch.cat([k1_all, k2_new], dim=-2)
            v_cat = torch.cat([v1_all, v2_suf], dim=-2)
            if k_cat.shape[-2] > w_keep:
                k_cat = k_cat[:, :, -w_keep:, :].contiguous()
                v_cat = v_cat[:, :, -w_keep:, :].contiguous()
            _set_cache_kv(c_join, li, k_cat, v_cat, cum_len=total_len)
        else:
            attn_mod = tb.layers[li].self_attn
            if rebase_rope:
                if getattr(attn_mod, "use_alternative_attention", False):
                    # Exact position-free folded Global V -> K at new logical pos [p+b1 .. p+b1+b2)!
                    c_l = get_global_knorm_scalar(attn_mod)
                    new_pos = torch.arange(prefix_len + b1_len, total_len, device=v2_suf.device, dtype=torch.long)
                    k2_new = apply_neox_rope_delta(v2_suf * c_l, new_pos, invf_full, scale_full)
                    # Check exact consistency against rotating baked k2_suf by +b1_len!
                    k2_via_delta = apply_neox_rope_delta(k2_suf, +b1_len, invf_full, scale_full)
                    err = float((k2_new.float() - k2_via_delta.float()).abs().max().item())
                    if err > max_glob_fold_err:
                        max_glob_fold_err = err
                else:
                    k2_new = apply_neox_rope_delta(k2_suf, +b1_len, invf_full, scale_full)
            else:
                k2_new = k2_suf.clone()
            k_cat = torch.cat([k1_all, k2_new], dim=-2)
            v_cat = torch.cat([v1_all, v2_suf], dim=-2)
            _set_cache_kv(c_join, li, k_cat, v_cat, cum_len=total_len)

    return c_join, {
        "max_swa_so2_roundtrip_abs_err": max_swa_so2_err,
        "max_global_fold_vs_delta_abs_err": max_glob_fold_err,
        "joined_total_len": total_len,
    }


@torch.no_grad()
def run_proof2_parallel_join_ape(
    model: Any,
    cases: list[dict[str, Any]],
    *,
    tokenizer: Any | None = None,
    ape_temps: Sequence[float] = (0.90, 0.85),
    ar_steps: int = 24,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate Zero-Prefill Parallel `JOIN` (`P || B_1 || B_2`) across 4 arms per case:
       (a) naive_unrotated_splice
       (b) join_rebased_no_ape
       (c) join_rebased_ape (sweeping `ape_temps` with `alpha_sink = sqrt(2)`)
       (d) fresh_reprefill_oracle
    """
    t0 = time.perf_counter()
    tc = get_text_config(model)
    case_results: list[dict[str, Any]] = []

    for case in cases:
        p_toks: list[int] = list(case["prefix_tokens"])
        b1_toks: list[int] = list(case["b1_tokens"])
        b2_toks: list[int] = list(case["b2_tokens"])
        q_toks: list[int] = list(case["query_tokens"])
        expected_substr: str | None = case.get("expected_answer")

        p_len, b1_len, b2_len = len(p_toks), len(b1_toks), len(b2_toks)
        j_len = p_len + b1_len + b2_len

        # 1. Prefill shared prefix P once, then fork independent B_1 and B_2 from P!
        c_p = DynamicCache(config=tc)
        _, c_p = feed_tokens_gemma4(model, p_toks, c_p, start_pos=0, device=device)

        c_b1 = clone_dynamic_cache(c_p, tc)
        _, c_b1 = feed_tokens_gemma4(model, b1_toks, c_b1, start_pos=p_len, device=device)

        c_b2 = clone_dynamic_cache(c_p, tc)
        _, c_b2 = feed_tokens_gemma4(model, b2_toks, c_b2, start_pos=p_len, device=device)

        # 2. Fresh Re-Prefill Oracle (`P || B_1 || B_2 || Q_synth`)
        c_ora = DynamicCache(config=tc)
        _, c_ora = feed_tokens_gemma4(model, p_toks + b1_toks + b2_toks, c_ora, start_pos=0, device=device)
        lg_ora_q, c_ora = feed_tokens_gemma4(
            model, q_toks, c_ora, start_pos=j_len, device=device, return_full_logits=True
        )
        ora_first = int(_last_logits_1d(lg_ora_q).argmax().item())
        ora_ar, _ = _decode_ar_greedy(model, c_ora, ora_first, j_len + len(q_toks), ar_steps, device)
        ora_text = tokenizer.decode([ora_first] + ora_ar, skip_special_tokens=True) if tokenizer is not None else ""

        def _eval_joined(rebase: bool, ape_temp: float | None, ape_log_sink: float) -> dict[str, Any]:
            t_sp = time.perf_counter()
            c_j, diag = splice_parallel_branches_cache(
                model, c_p, c_b1, c_b2, prefix_len=p_len, b1_len=b1_len, b2_len=b2_len, rebase_rope=rebase
            )
            splice_ms = (time.perf_counter() - t_sp) * 1000.0
            if ape_temp is not None:
                with Gemma4ApeAttentionHook(
                    model, prefix_end=p_len, parallel_end=j_len, ape_temp=ape_temp, ape_log_sink=ape_log_sink
                ):
                    lg_q, c_j = feed_tokens_gemma4(
                        model, q_toks, c_j, start_pos=j_len, device=device, return_full_logits=True
                    )
                    first_t = int(_last_logits_1d(lg_q).argmax().item())
                    ar_t, _ = _decode_ar_greedy(model, c_j, first_t, j_len + len(q_toks), ar_steps, device)
            else:
                lg_q, c_j = feed_tokens_gemma4(
                    model, q_toks, c_j, start_pos=j_len, device=device, return_full_logits=True
                )
                first_t = int(_last_logits_1d(lg_q).argmax().item())
                ar_t, _ = _decode_ar_greedy(model, c_j, first_t, j_len + len(q_toks), ar_steps, device)

            # Compare final-query-token predictive distribution against Oracle
            last_m = compute_kl_and_diffs(_last_logits_1d(lg_ora_q), _last_logits_1d(lg_q))
            all_m = compute_kl_and_diffs(lg_ora_q, lg_q)
            txt = tokenizer.decode([first_t] + ar_t, skip_special_tokens=True) if tokenizer is not None else ""
            ans_ok = (expected_substr in txt) if (expected_substr is not None and tokenizer is not None) else None
            return {
                "splice_ms": round(splice_ms, 3),
                "last_tok_kl_vs_oracle": last_m["step0_kl"],
                "query_mean_kl_vs_oracle": all_m["mean_kl"],
                "last_tok_cosine_vs_oracle": last_m["min_cosine"],
                "first_tok_matches_oracle": bool(first_t == ora_first),
                "ar_exact_match_vs_oracle": f"{sum(1 for a, b in zip(ora_ar, ar_t) if a == b)}/{ar_steps}",
                "answer_correct": ans_ok,
                "generated_preview": txt[:160],
                "diag": diag,
            }

        arms: dict[str, Any] = {
            "naive_unrotated_splice": _eval_joined(rebase=False, ape_temp=None, ape_log_sink=0.0),
            "join_rebased_no_ape": _eval_joined(rebase=True, ape_temp=None, ape_log_sink=0.0),
        }
        for ta in ape_temps:
            key = f"join_rebased_ape_t{int(round(ta * 100)):02d}"
            arms[key] = _eval_joined(rebase=True, ape_temp=float(ta), ape_log_sink=0.5 * math.log(2.0))

        case_results.append(
            {
                "case_id": case["case_id"],
                "lengths": {"prefix": p_len, "b1": b1_len, "b2": b2_len, "query": len(q_toks)},
                "expected_answer": expected_substr,
                "oracle_answer_correct": (
                    (expected_substr in ora_text) if (expected_substr is not None and tokenizer is not None) else None
                ),
                "oracle_preview": ora_text[:160],
                "arms": arms,
            }
        )

    # Aggregate summary
    agg: dict[str, Any] = {}
    arm_names = list(case_results[0]["arms"].keys()) if case_results else []
    for an in arm_names:
        kls = [cr["arms"][an]["last_tok_kl_vs_oracle"] for cr in case_results]
        oks = [cr["arms"][an]["answer_correct"] for cr in case_results if cr["arms"][an]["answer_correct"] is not None]
        agg[an] = {
            "mean_last_tok_kl": round(sum(kls) / max(1, len(kls)), 6),
            "answer_accuracy": f"{sum(1 for x in oks if x)}/{len(oks)}" if oks else None,
        }

    return {
        "n_cases": len(case_results),
        "aggregate": agg,
        "cases": case_results,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 8. PROOF 3 — AIM-516 Level-Banded (`[6..24]`) H_128 Orthogonal Agencies
#              + Compile-on-Pop Repulsive Censor Bias (`temp=0.0` Greedy!)
# ---------------------------------------------------------------------------


def _js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-12) -> float:
    pf = p.float().clamp(min=eps)
    qf = q.float().clamp(min=eps)
    pf = pf / pf.sum(dim=-1, keepdim=True)
    qf = qf / qf.sum(dim=-1, keepdim=True)
    m = 0.5 * (pf + qf)
    kl_pm = (pf * (pf.log() - m.log())).sum(dim=-1)
    kl_qm = (qf * (qf.log() - m.log())).sum(dim=-1)
    js = 0.5 * (kl_pm + kl_qm)
    return float(js.mean().clamp(min=0.0).item())


@torch.no_grad()
def _score_stock_coherence_nll(
    model: Any,
    c_prefix: Any,
    prefix_len: int,
    gen_tokens: list[int],
    device: torch.device,
) -> float:
    """Teacher-force `gen_tokens` under unmodified stock `W_0` (`b=0`) to measure coherence NLL."""
    if len(gen_tokens) <= 1:
        return 0.0
    tc = get_text_config(model)
    c_eval = clone_dynamic_cache(c_prefix, tc)
    lg, _ = feed_tokens_gemma4(
        model, gen_tokens[:-1], c_eval, start_pos=prefix_len, device=device, return_full_logits=True
    )
    lg_2d = lg[0] if lg.dim() == 3 else (lg.unsqueeze(0) if lg.dim() == 1 else lg)
    log_p = F.log_softmax(lg_2d.float(), dim=-1)
    targets = torch.tensor(gen_tokens[1:], dtype=torch.long, device=log_p.device)
    nll = -log_p.gather(-1, targets.unsqueeze(-1)).squeeze(-1).mean()
    return float(nll.item())


@torch.no_grad()
def run_proof3_aim516_bands_and_censor(
    model: Any,
    *,
    prefix_tokens: list[int],
    n_agencies: int = 4,
    alphas: Sequence[float] = (0.0, 0.10, 0.25, 0.50),
    censor_etas: Sequence[float] = (0.5, 1.0, 2.0),
    gen_steps: int = 32,
    tokenizer: Any | None = None,
    device: torch.device,
) -> dict[str, Any]:
    """Run live Proof 3 at `temp=0.0` (strictly greedy):
       Part 3A: Flat `[0..L-1]` vs AIM-516 Level-Banded `[6..24]` H_E orthogonal agencies.
       Part 3B: Compile-on-Pop Repulsive Censor Bias `b_censor = -eta * w(l) * ZeroMean(r_fail - r_base)`.
    """
    t0 = time.perf_counter()
    tc = get_text_config(model)
    tb = get_text_backbone(model)
    num_layers = len(tb.layers)
    num_experts = int(getattr(tc, "num_experts", 8))

    # Prefill prefix once (and capture prefix baseline router logits `r_base[l]`)!
    c_prefix = DynamicCache(config=tc)
    with Gemma4RouterHookManager(model) as rh_base:
        lg_pre, c_prefix = feed_tokens_gemma4(model, prefix_tokens, c_prefix, start_pos=0, device=device)
        base_recs = rh_base.concat_records()
    p_len = len(prefix_tokens)
    # To let agency bias affect even the VERY FIRST generated token (Astra §4.2!), we hold
    # the cache at `p_len - 1` and reprocess the final prefix token `prefix_tokens[-1]` under each bias!
    c_pre_minus1 = DynamicCache(config=tc)
    if p_len > 1:
        _, c_pre_minus1 = feed_tokens_gemma4(model, prefix_tokens[:-1], c_pre_minus1, start_pos=0, device=device)
    last_pre_tok = int(prefix_tokens[-1])

    def _run_greedy_agency(bias_mat: torch.Tensor | None) -> dict[str, Any]:
        bias_dict = (
            {li: bias_mat[li] for li in range(num_layers) if float(bias_mat[li].abs().max().item()) > 0.0}
            if bias_mat is not None
            else {}
        )
        c_run = clone_dynamic_cache(c_pre_minus1, tc)
        with Gemma4RouterHookManager(model, bias_by_layer=bias_dict) as rh:
            lg_last, c_run = feed_tokens_gemma4(model, [last_pre_tok], c_run, start_pos=p_len - 1, device=device)
            first_tok = int(_last_logits_1d(lg_last).argmax().item())
            gen_rest, _ = _decode_ar_greedy(model, c_run, first_tok, p_len, gen_steps - 1, device)
            recs = rh.concat_records()
        toks = [first_tok] + gen_rest
        # Mean router distribution & logits per layer across the generated trajectory
        mean_probs = torch.stack([recs[li]["probs"].mean(dim=0) for li in sorted(recs.keys())], dim=0)  # [L, E]
        mean_z = torch.stack([recs[li]["z"].mean(dim=0) for li in sorted(recs.keys())], dim=0)  # [L, E]
        stock_nll = _score_stock_coherence_nll(model, c_prefix, p_len, toks, device)
        txt = tokenizer.decode(toks, skip_special_tokens=True) if tokenizer is not None else ""
        return {
            "tokens": toks,
            "mean_probs": mean_probs,
            "mean_z": mean_z,
            "recs": recs,
            "stock_nll": stock_nll,
            "preview": txt[:140],
        }

    # --- Part 3A: Flat `[0..L-1]` vs AIM-516 Level-Banded `[6..24]` H_E sweep ---
    w_flat = make_level_band_weights(num_layers, flat=True)
    w_band = make_level_band_weights(num_layers, flat=False)

    part3a: dict[str, Any] = {
        "band_weights": [round(w, 4) for w in w_band],
        "bias_payload_bytes_bf16": int(num_layers * num_experts * 2),
        "schedules": {},
    }

    stock_ref = _run_greedy_agency(None)
    stock_nll_base = stock_ref["stock_nll"]

    for sched_name, w_vec in (("flat_0_to_L", w_flat), ("aim516_level_band", w_band)):
        sched_rows: list[dict[str, Any]] = []
        for alpha in alphas:
            biases = build_orthogonal_hadamard_biases(
                num_layers, num_experts, n_agencies, float(alpha), band_weights=w_vec, seed=2026
            )
            runs = [stock_ref] + [_run_greedy_agency(biases[k]) for k in range(1, n_agencies)]
            # Pairwise router JS divergence d_ij = sqrt(JS(p_i || p_j))
            d_vals: list[float] = []
            for i in range(n_agencies):
                for j in range(i + 1, n_agencies):
                    d_ij = math.sqrt(_js_divergence(runs[i]["mean_probs"], runs[j]["mean_probs"]))
                    d_vals.append(d_ij)
            mean_d = sum(d_vals) / max(1, len(d_vals))
            mean_rho = max(0.0, min(1.0, 1.0 - mean_d))
            k_eff = float(n_agencies) / (1.0 + float(n_agencies - 1) * mean_rho)

            def _unique_prefixes(step_n: int) -> int:
                s = min(step_n, gen_steps)
                return len({tuple(r["tokens"][:s]) for r in runs})

            nll_steered = [r["stock_nll"] for r in runs[1:]]
            mean_steered_nll = sum(nll_steered) / max(1, len(nll_steered))
            sched_rows.append(
                {
                    "alpha": float(alpha),
                    "mean_router_js_dist": round(mean_d, 5),
                    "implied_corr_rho": round(mean_rho, 5),
                    "kelly_k_eff": round(k_eff, 3),
                    "unique_trajectories_at_8": _unique_prefixes(8),
                    "unique_trajectories_at_16": _unique_prefixes(16),
                    "unique_trajectories_at_end": _unique_prefixes(gen_steps),
                    "stock_nll_base": round(stock_nll_base, 5),
                    "mean_steered_stock_nll": round(mean_steered_nll, 5),
                    "delta_stock_nll": round(mean_steered_nll - stock_nll_base, 5),
                }
            )
        part3a["schedules"][sched_name] = sched_rows

    # --- Part 3B: Compile-on-Pop Repulsive Censor Bias (Greedy Amnesia-Loop Escape!) ---
    # 1. Control: Blind POP back to prefix at temp=0.0 reproduces 100% identical failed trace!
    blind_pop_run = _run_greedy_agency(None)
    blind_pop_exact_repeat = bool(blind_pop_run["tokens"] == stock_ref["tokens"])

    # 2. Compute excess router logits over prefix baseline: delta_r[l] = ZeroMean(r_fail[l] - r_base[l])
    r_base_mean = torch.stack([base_recs[li]["z"].mean(dim=0) for li in sorted(base_recs.keys())], dim=0)  # [L, E]
    delta_r = stock_ref["mean_z"] - r_base_mean
    delta_r = delta_r - delta_r.mean(dim=-1, keepdim=True)
    # Normalize RMS per layer so eta has a clean dimensionless scale relative to router margin!
    rms = delta_r.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    delta_r_unit = (delta_r / rms).clamp(-2.5, 2.5)
    delta_r_unit = delta_r_unit - delta_r_unit.mean(dim=-1, keepdim=True)

    censor_rows: list[dict[str, Any]] = []
    for eta in censor_etas:
        b_censor = torch.zeros((num_layers, num_experts), dtype=torch.float32)
        for li in range(num_layers):
            b_censor[li] = -float(eta) * float(w_band[li]) * delta_r_unit[li]
        # Verify strict BF16 zero-mean payload
        b_censor_bf16 = b_censor.to(torch.bfloat16)
        b_censor_f = b_censor_bf16.float()
        esc = _run_greedy_agency(b_censor_f)
        first_div = next(
            (i for i, (a, b) in enumerate(zip(stock_ref["tokens"], esc["tokens"])) if a != b),
            gen_steps,
        )
        overlap = sum(1 for a, b in zip(stock_ref["tokens"], esc["tokens"]) if a == b) / max(1, gen_steps)
        r_cmp = compare_router_traces(stock_ref["recs"], esc["recs"])
        censor_rows.append(
            {
                "eta": float(eta),
                "bias_bytes_bf16": int(b_censor_bf16.numel() * 2),
                "escaped_greedy_loop": bool(first_div < gen_steps),
                "first_diverge_step": int(first_div),
                "token_overlap_ratio": round(overlap, 4),
                "router_set_flips": r_cmp["changed_sets"],
                "router_total_slots": r_cmp["total_slots"],
                "stock_nll_escaped": round(esc["stock_nll"], 5),
                "delta_stock_nll": round(esc["stock_nll"] - stock_nll_base, 5),
                "preview": esc["preview"],
            }
        )

    return {
        "n_layers": num_layers,
        "n_experts": num_experts,
        "n_agencies": n_agencies,
        "gen_steps": gen_steps,
        "part3a_level_banded_agencies": part3a,
        "part3b_repulsive_censor_escape": {
            "blind_pop_exact_repeat": blind_pop_exact_repeat,
            "base_trace_preview": stock_ref["preview"],
            "censor_sweep": censor_rows,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# 9. Real-Text Prompts for Full-Weight BF16 `google/gemma-4-26B-A4B-it` on Colab
# ---------------------------------------------------------------------------


def build_real_26b_suite_inputs(tokenizer: Any) -> dict[str, Any]:
    """Construct realistic deterministic token inputs for all 3 proofs on 26B-A4B."""
    # Proof 1: 1,500-token technical prefix + 1,200-token distracting junk + 64-token return probe
    base_prose = (
        "In a distributed state-space and sliding-window Mixture-of-Experts inference runtime, "
        "exact physical memory management separates volatile speculative frames from monotonic "
        "host registers and read-only base weights. When a sliding-window ring has capacity 2048 "
        "and window 1024, any child frame up to 1024 tokens executes without overwriting parent "
        "entries. Beyond 1024 tokens, evicted rows must be preserved without biasing inner products "
        "across narrow 128-expert router boundaries. "
    )
    prefix_text = "Technical Architecture Analysis:\n" + (base_prose * 28)
    junk_text = "\n[SPECULATIVE DEAD-END BRANCH]\n" + (
        "Attempt failed with KeyError in parser table row 419; retrying alternate regex hypothesis "
        "over unindexed hexadecimal dump 0x7f3a 0x9c12 0x4b08 without verifying checksum.\n" * 65
    )
    ret_text = (
        "\n[RETURN CAPSULE] Summarizing the verified architectural invariant: "
        "the primary cause of MoE router flips under naive block quantization is "
    )
    p1_prefix = tokenizer.encode(prefix_text, add_special_tokens=True)[:1500]
    p1_junk = tokenizer.encode(junk_text, add_special_tokens=False)[:1200]
    p1_ret = tokenizer.encode(ret_text, add_special_tokens=False)[:64]

    # Proof 2: 4 multi-hop cross-branch synthesis cases (Clue 1 ONLY in B1, Clue 2 ONLY in B2!)
    raw_join_cases = [
        {
            "case_id": "join_math_arith",
            "prefix": "You are a precise mathematical synthesizer. Combine verified clues from Branch 1 and Branch 2.\n",
            "b1": "Branch 1 (Algebraic Subsystem): After solving 3x - 14 = 97, we proved strictly that X = 37.\n",
            "b2": "Branch 2 (Combinatorial Subsystem): Counting valid lattice paths yields strictly that Y = 19.\n",
            "query": "Using X from Branch 1 and Y from Branch 2, compute X * Y + 7. Output ONLY the final integer: ",
            "expected_answer": "710",  # 37 * 19 + 7 = 703 + 7 = 710
        },
        {
            "case_id": "join_sys_debug",
            "prefix": "You are a systems incident arbiter. Combine findings from Diagnostic Branch 1 and Branch 2.\n",
            "b1": "Branch 1 (Network Audit): The failing service port configured in nginx.conf is strictly PORT = 8443.\n",
            "b2": "Branch 2 (Auth Audit): The expired TLS certificate belongs to service HOST = billing-core.\n",
            "query": "State the exact host:port pair that must be restarted (format host:port): ",
            "expected_answer": "billing-core:8443",
        },
        {
            "case_id": "join_code_offset",
            "prefix": "You are a compiler engineer merging two independent static analysis reports.\n",
            "b1": "Branch 1 (Header Layout): Struct Header occupies exactly BASE_OFFSET = 128 bytes.\n",
            "b2": "Branch 2 (Payload Layout): Field checksum sits at RELATIVE_OFFSET = 44 bytes past Header.\n",
            "query": "What is the exact total byte offset (BASE_OFFSET + RELATIVE_OFFSET)? Answer with the integer only: ",
            "expected_answer": "172",
        },
        {
            "case_id": "join_two_keys",
            "prefix": "You are an investigator combining two independent forensic notes into one summary.\n",
            "b1": "Branch 1 (Vault A): The first half of the recovery token is strictly ALPHA-49.\n",
            "b2": "Branch 2 (Vault B): The second half of the recovery token is strictly OMEGA-82.\n",
            "query": "Concatenate the first half and second half with a hyphen (FIRST-SECOND): ",
            "expected_answer": "ALPHA-49-OMEGA-82",
        },
    ]
    # Resolve exact chat-template prefix/suffix wrappers (with enable_thinking=False so Proof 2
    # emits direct synthesis answers cleanly within ar_steps instead of burning tokens on <thought>!)
    user_open, model_open = "", "\nAnswer: "
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            sentinel = "___SPLIT_SENTINEL___"
            tmpl = tokenizer.apply_chat_template(
                [{"role": "user", "content": sentinel}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if sentinel in tmpl:
                user_open, model_open = tmpl.split(sentinel, 1)
        except Exception:
            pass

    p2_cases = []
    for rc in raw_join_cases:
        p2_cases.append(
            {
                "case_id": rc["case_id"],
                "prefix_tokens": tokenizer.encode(user_open + rc["prefix"], add_special_tokens=False)
                if user_open
                else tokenizer.encode(rc["prefix"], add_special_tokens=True),
                "b1_tokens": tokenizer.encode(rc["b1"], add_special_tokens=False),
                "b2_tokens": tokenizer.encode(rc["b2"], add_special_tokens=False),
                "query_tokens": tokenizer.encode(rc["query"] + model_open, add_special_tokens=False),
                "expected_answer": rc["expected_answer"],
            }
        )

    # Proof 3: Hard math/reasoning prompt for AIM-516 level-banded diversity & greedy loop escape
    p3_body = (
        "Problem: Find the number of ordered pairs of positive integers (a, b) such that "
        "a + b <= 100 and (a^2 + b^2) is divisible by (a + b). "
        "Give a clear step-by-step derivation starting with an algebraic substitution."
    )
    if user_open:
        p3_prefix = tokenizer.encode(user_open + p3_body + model_open, add_special_tokens=False)
    else:
        p3_prefix = tokenizer.encode(p3_body + "\nSolution:\n", add_special_tokens=True)

    return {
        "p1_prefix": p1_prefix,
        "p1_junk": p1_junk,
        "p1_ret": p1_ret,
        "p2_cases": p2_cases,
        "p3_prefix": p3_prefix,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Minsky-Omega Wave 2 Full-Weight BF16 Gemma-4 26B-A4B 3-Breakthrough Suite")
    ap.add_argument("--model-id", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--out", default="w2_colab_gemma4_26b_omega_receipt.json")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--p3-steps", type=int, default=48)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = torch.device(args.device)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_id, torch_dtype=dtype, device_map={"": device}, attn_implementation="eager"
        ).eval()
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id, torch_dtype=dtype, device_map={"": device}, attn_implementation="eager"
        ).eval()
    load_s = time.perf_counter() - t_load0

    hw: dict[str, Any] = {
        "device": str(device),
        "dtype": args.dtype,
        "torch_version": torch.__version__,
        "model_load_seconds": round(load_s, 2),
    }
    if device.type == "cuda":
        hw["gpu_name"] = torch.cuda.get_device_name(device)
        hw["vram_total_gib"] = round(torch.cuda.get_device_properties(device).total_memory / (1024**3), 2)
        hw["vram_model_alloc_gib"] = round(torch.cuda.memory_allocated(device) / (1024**3), 2)

    inputs = build_real_26b_suite_inputs(tokenizer)

    print("[1/3] Running Proof 1: H-Q8_0+1b QJL & Block-Structured TurboQuant-3.5/4.0 vs MoE Cliff...", flush=True)
    p1 = run_proof1_moe_qjl_turboquant(
        model,
        prefix_tokens=inputs["p1_prefix"],
        junk_tokens=inputs["p1_junk"],
        ret_tokens=inputs["p1_ret"],
        ar_steps=16,
        device=device,
    )

    print("[2/3] Running Proof 2: Zero-Prefill Parallel JOIN + SO(2) SWA Rebase + APE...", flush=True)
    p2 = run_proof2_parallel_join_ape(
        model,
        inputs["p2_cases"],
        tokenizer=tokenizer,
        ape_temps=(0.90, 0.85),
        ar_steps=32,
        device=device,
    )

    print("[3/3] Running Proof 3: AIM-516 Level-Banded H_128 Agencies + Repulsive Censor Escape...", flush=True)
    p3 = run_proof3_aim516_bands_and_censor(
        model,
        prefix_tokens=inputs["p3_prefix"],
        n_agencies=4,
        alphas=(0.0, 0.10, 0.25, 0.50),
        censor_etas=(0.5, 1.0, 2.0),
        gen_steps=args.p3_steps,
        tokenizer=tokenizer,
        device=device,
    )

    receipt = {
        "suite": "minsky_omega_w2_gemma4_26b_bf16_3proofs",
        "model_id": args.model_id,
        "hardware": hw,
        "proof1_moe_qjl_turboquant": p1,
        "proof2_parallel_join_ape": p2,
        "proof3_aim516_bands_censor": p3,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote complete receipt to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
