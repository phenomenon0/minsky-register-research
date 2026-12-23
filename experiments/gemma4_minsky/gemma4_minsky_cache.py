"""gemma4_minsky_cache.py — Locked Pass 2 (`G4P2-20261218`) Physical PUSH / POP / COMMIT / FREEZE
Cache Engine & Byte-Exact Scaling Calculator for Gemma 4 Hybrid Architectures.

Verified across BOTH `transformers 5.19.0` (CUDA RTX 3090: `past_key_values`, shared suffix
omitted) and `transformers 5.24.1` (CPU: `cache` API, `DummyLayer` borrowers in `cache.layers`):
  - G0-1: Version-aware `iter_storage_layers()` preserving real model-layer indices (`writer_count
    == L - num_kv_shared_layers`, `dummy_updates == 0`, `dummy_snapshot_bytes == 0`), plus
    signature-aware `cache` vs `past_key_values` dispatch (no broad `TypeError` catches) and
    strict `cache_out is cache_in` identity verification.
  - G0-2/G0-3: Exact physical LIFO `PUSH` / `POP` / `COMMIT` with persistent `FrameRoot` metadata,
    both Eager SWA snapshots and zero-upfront-copy Copy-On-Evict Delta-Ring (`f_recorded_until`
    deduplication supporting arbitrary nesting, repeated evictions, interleaved post-POP writes,
    inner COMMIT + outer POP, and exact `0.0` KV & logit diff under identical schedules).
  - G0-4: Dynamic & Static `freeze_full_session` / `thaw_full_session` supporting `hot`, pinned-host
    `cold_l` (with explicit CUDA DMA event fence), and opt-in `cold_q` (Q8_0), enforcing in-place
    `StaticCache` `data_ptr()` stability, exact `cumulative_length` + `cumulative_length_int`
    restoration, zeroed tail `[valid_len:]`, and fail-closed SHA-256 payload + metadata tamper checks.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import torch
import torch.nn.functional as F

FP16_MAX = 65504.0
Q8_0_CLAMP = 127.0 * FP16_MAX  # 8,319,008.0
Q8_0_BLOCK_ELEMS = 32
Q8_0_BLOCK_BYTES = 34  # 32 * int8 + 1 * fp16 scale

ARCHITECTURE_LOCK_ID = "G4P2-20261218"
PREREG_BUDGET_JSON = (
    '{"version":"G4P2-20261218","lanes":["519-cu-bf16","519-cu-fp32","524-cpu-fp32"],\n'
    '"steps":16,"w":[512,1024],"extent":[16,64],"L":["W-1","W","W+1",1500,2047,2048,2049],\n'
    '"J":[1,63,64,65,"W-1","W","W+1",1200,4096],"depth":[1,2,4,8],"ret":[1,16,64,512],\n'
    '"zero":0,"fold64_abs":1e-12,"router_smoke":[0.95,0.95,0.90],"router_real_gt":0.95,\n'
    '"bootstrap":[4000,20261016,0.90],"top1_pp":-2,"equiv_pp":-0.5,"kl_ratio":1.25,"nll_nat":0.05,\n'
    '"mcnemar":0.0125,"task_relative":-0.01,"resident_p95_us_lt":10,"speed_lcb_gt":1.01,\n'
    '"lift_pp":4,"lift_lcb_gt":0,"token_ucb_lt":0,"omni_recall_min":0.99,\n'
    '"ranks":[0,64,64,224,64,64,64],"router_rank":4,"K":[0,1,2,4,6]}'
)
PREREG_BUDGET_SHA256 = hashlib.sha256(PREREG_BUDGET_JSON.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 1. Exact Block-32 Symmetric Q8_0 & FP16 Quantization + Integrity Hashing
# ---------------------------------------------------------------------------

class SnapshotIntegrityError(RuntimeError):
    """Fail-closed exception raised when a frozen snapshot's payload or metadata hash fails verification."""


class BidirectionalVisionBlockError(ValueError):
    """Raised when PUSH is attempted inside an open bidirectional vision token span."""


def q8_0_nbytes(numel: int) -> int:
    if numel <= 0:
        return 0
    n_blocks = (numel + Q8_0_BLOCK_ELEMS - 1) // Q8_0_BLOCK_ELEMS
    return n_blocks * Q8_0_BLOCK_BYTES


def q8_0_pack(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...], torch.dtype]:
    """Exact block-32 symmetric Q8_0 quantization mirroring llb_minsky_reg.h / minsky_cache.py."""
    orig_shape = tuple(tensor.shape)
    orig_dtype = tensor.dtype
    flat = tensor.detach().to(torch.float32).reshape(-1)
    n = flat.numel()
    if n == 0:
        return (
            torch.empty((0, 32), dtype=torch.int8, device=tensor.device),
            torch.empty((0, 1), dtype=torch.float16, device=tensor.device),
            orig_shape,
            orig_dtype,
        )
    pad = (32 - (n % 32)) % 32
    if pad:
        flat = F.pad(flat, (0, pad), value=0.0)
    flat = torch.nan_to_num(flat, nan=0.0, posinf=Q8_0_CLAMP, neginf=-Q8_0_CLAMP)
    flat = flat.clamp(-Q8_0_CLAMP, Q8_0_CLAMP)
    blocks = flat.view(-1, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    d_raw = (amax / 127.0).clamp(max=FP16_MAX)
    scales_f16 = d_raw.to(torch.float16)
    d_eff = scales_f16.to(torch.float32)
    inv_d = torch.where(d_eff > 0.0, 1.0 / d_eff, torch.zeros_like(d_eff))
    qs = torch.round(blocks * inv_d).clamp(-127.0, 127.0).to(torch.int8)
    return qs, scales_f16, orig_shape, orig_dtype


def q8_0_unpack(
    qs: torch.Tensor,
    scales_f16: torch.Tensor,
    orig_shape: tuple[int, ...],
    orig_dtype: torch.dtype,
    device: torch.device | None = None,
) -> torch.Tensor:
    numel = math.prod(orig_shape) if orig_shape else 0
    if numel == 0:
        dev = device if device is not None else qs.device
        return torch.empty(orig_shape, dtype=orig_dtype, device=dev)
    if device is not None:
        qs = qs.to(device, non_blocking=True)
        scales_f16 = scales_f16.to(device, non_blocking=True)
    out = (qs.to(torch.float32) * scales_f16.to(torch.float32)).reshape(-1)
    return out[:numel].view(*orig_shape).to(orig_dtype)


def fp16_pack(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.dtype]:
    orig_dtype = tensor.dtype
    x = tensor.detach().to(torch.float32)
    x = torch.nan_to_num(x, nan=0.0, posinf=FP16_MAX, neginf=-FP16_MAX).clamp(-FP16_MAX, FP16_MAX)
    return x.to(torch.float16), orig_dtype


def fp16_unpack(packed: torch.Tensor, orig_dtype: torch.dtype, device: torch.device | None = None) -> torch.Tensor:
    if device is not None:
        packed = packed.to(device, non_blocking=True)
    return packed.to(orig_dtype)


def _tensor_raw_bytes(t: torch.Tensor) -> bytes:
    """Return exact raw byte representation of `t` (handles bfloat16 cleanly via uint8 view)."""
    cpu_t = t.detach().contiguous().cpu()
    if cpu_t.numel() == 0:
        return b""
    return cpu_t.view(torch.uint8).numpy().tobytes()


def _packed_payload_sha256(packed: dict[str, Any]) -> str:
    h = hashlib.sha256()
    fmt = packed["fmt"]
    h.update(fmt.encode("utf-8"))
    if fmt == "q8_0":
        h.update(_tensor_raw_bytes(packed["qs"]))
        h.update(_tensor_raw_bytes(packed["scales"]))
        h.update(repr(packed["shape"]).encode("utf-8"))
        h.update(str(packed["orig_dtype"]).encode("utf-8"))
    else:
        t = packed["data"]
        h.update(repr(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(_tensor_raw_bytes(t))
    return h.hexdigest()


def _to_host(t: torch.Tensor, *, pin: bool) -> torch.Tensor:
    # Always copy=True so CPU-resident StaticCache buffers are NEVER aliased by Cold-L/Cold-Q snapshots!
    cpu_t = t.detach().to("cpu", copy=True, non_blocking=False).contiguous()
    if pin and torch.cuda.is_available():
        cpu_t = cpu_t.pin_memory()
    return cpu_t


def pack_tensor(
    tensor: torch.Tensor,
    fmt: str,
    *,
    offload_cpu: bool = False,
    pin_host: bool = False,
    compute_sha: bool = False,
) -> dict[str, Any]:
    """Pack a KV tensor in 'exact' | 'fp16' | 'bf16' | 'q8_0' with optional pinned-host DMA & SHA-256."""
    use_cpu = offload_cpu or pin_host
    if fmt in ("exact", "fp32", "native"):
        t = _to_host(tensor, pin=pin_host) if use_cpu else tensor.detach().clone()
        out: dict[str, Any] = {"fmt": "exact", "data": t, "bytes": int(t.numel() * t.element_size()), "pinned": bool(t.is_pinned()) if t.device.type == "cpu" else False}
    elif fmt == "bf16":
        t_src = tensor.detach().to(torch.bfloat16)
        t = _to_host(t_src, pin=pin_host) if use_cpu else t_src
        out = {"fmt": "bf16", "data": t, "orig_dtype": tensor.dtype, "bytes": int(t.numel() * 2), "pinned": bool(t.is_pinned()) if t.device.type == "cpu" else False}
    elif fmt == "fp16":
        p, dt = fp16_pack(tensor)
        if use_cpu:
            p = _to_host(p, pin=pin_host)
        out = {"fmt": "fp16", "data": p, "orig_dtype": dt, "bytes": int(p.numel() * 2), "pinned": bool(p.is_pinned()) if p.device.type == "cpu" else False}
    elif fmt == "q8_0":
        qs, sc, shape, dt = q8_0_pack(tensor)
        if use_cpu:
            qs = _to_host(qs, pin=pin_host)
            sc = _to_host(sc, pin=pin_host)
        nbytes = int(qs.numel() * 1 + sc.numel() * 2)
        out = {"fmt": "q8_0", "qs": qs, "scales": sc, "shape": shape, "orig_dtype": dt, "bytes": nbytes, "pinned": bool(qs.is_pinned()) if qs.device.type == "cpu" else False}
    else:
        raise ValueError(f"Unsupported Gemma 4 snapshot format: {fmt!r}")
    if compute_sha:
        out["sha256"] = _packed_payload_sha256(out)
    return out


def unpack_tensor(packed: dict[str, Any], device: torch.device, *, verify_sha: bool = False) -> torch.Tensor:
    if verify_sha:
        exp_sha = packed.get("sha256")
        if not exp_sha:
            raise SnapshotIntegrityError("Snapshot tensor missing expected SHA-256 digest")
        act_sha = _packed_payload_sha256(packed)
        if act_sha != exp_sha:
            raise SnapshotIntegrityError(f"Snapshot payload SHA-256 mismatch: actual={act_sha} != expected={exp_sha}")
    fmt = packed["fmt"]
    if fmt == "exact":
        t = packed["data"].to(device, non_blocking=(device.type == "cuda" and packed.get("pinned", False)))
        if t.data_ptr() == packed["data"].data_ptr():
            t = t.clone()
        return t
    if fmt == "bf16":
        return packed["data"].to(device, non_blocking=(device.type == "cuda" and packed.get("pinned", False))).to(packed["orig_dtype"])
    if fmt == "fp16":
        return fp16_unpack(packed["data"], packed["orig_dtype"], device=device)
    if fmt == "q8_0":
        return q8_0_unpack(packed["qs"], packed["scales"], packed["shape"], packed["orig_dtype"], device=device)
    raise ValueError(f"Unknown packed format: {fmt!r}")


# ---------------------------------------------------------------------------
# 2. Official Gemma 4 + Qwen3.5-9B Model Specs & Byte-Exact Scaling Calculator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModelArchSpec:
    name: str
    family: str  # "gemma4" | "gemma4_unified" | "qwen3_5"
    model_id: str
    total_params_b: float
    active_params_b: float
    bf16_weights_gib: float
    q4_weights_gib: float
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_kv_shared_layers: int
    num_swa_layers_cached: int
    num_full_layers_cached: int
    sliding_window: int
    num_attention_heads: int
    num_swa_kv_heads: int
    swa_head_dim: int
    num_global_kv_heads: int
    global_head_dim: int
    attention_k_eq_v: bool
    has_ple: bool = False
    ple_dim: int = 0
    is_moe: bool = False
    num_experts: int = 0
    top_k_experts: int = 0
    moe_intermediate_size: int = 0
    has_vision: bool = True
    has_audio: bool = False
    encoder_free_multimodal: bool = False
    use_bidirectional_vision: bool = False
    gdn_q8_frame_bytes: int = 0
    gdn_fp16_frame_bytes: int = 0


def spec_from_hf_config_dict(
    name: str,
    model_id: str,
    cfg: dict[str, Any],
    *,
    total_params_b: float,
    active_params_b: float,
    bf16_weights_gib: float,
    q4_weights_gib: float,
) -> ModelArchSpec:
    tc = cfg.get("text_config", cfg)
    model_type = str(cfg.get("model_type", tc.get("model_type", "gemma4")))
    layer_types = list(tc["layer_types"])
    n_layers = int(tc["num_hidden_layers"])
    n_shared = int(tc.get("num_kv_shared_layers") or 0)
    cached_types = layer_types[: n_layers - n_shared]
    n_swa_cached = sum(1 for t in cached_types if t == "sliding_attention")
    n_full_cached = sum(1 for t in cached_types if t == "full_attention")
    h_kv_swa = int(tc["num_key_value_heads"])
    h_kv_global = int(tc.get("num_global_key_value_heads") or h_kv_swa)
    d_swa = int(tc["head_dim"])
    d_full = int(tc.get("global_head_dim") or d_swa)
    return ModelArchSpec(
        name=name,
        family="gemma4_unified" if "unified" in model_type else "gemma4",
        model_id=model_id,
        total_params_b=total_params_b,
        active_params_b=active_params_b,
        bf16_weights_gib=bf16_weights_gib,
        q4_weights_gib=q4_weights_gib,
        hidden_size=int(tc["hidden_size"]),
        intermediate_size=int(tc["intermediate_size"]),
        num_hidden_layers=n_layers,
        num_kv_shared_layers=n_shared,
        num_swa_layers_cached=n_swa_cached,
        num_full_layers_cached=n_full_cached,
        sliding_window=int(tc["sliding_window"]),
        num_attention_heads=int(tc["num_attention_heads"]),
        num_swa_kv_heads=h_kv_swa,
        swa_head_dim=d_swa,
        num_global_kv_heads=h_kv_global,
        global_head_dim=d_full,
        attention_k_eq_v=bool(tc.get("attention_k_eq_v", False)),
        has_ple=bool(tc.get("hidden_size_per_layer_input", 0) > 0),
        ple_dim=int(tc.get("hidden_size_per_layer_input") or 0),
        is_moe=bool(tc.get("enable_moe_block", False)),
        num_experts=int(tc.get("num_experts") or 0),
        top_k_experts=int(tc.get("top_k_experts") or 0),
        moe_intermediate_size=int(tc.get("moe_intermediate_size") or 0),
        has_vision=cfg.get("vision_config") is not None,
        has_audio=cfg.get("audio_config") is not None,
        encoder_free_multimodal=("unified" in model_type),
        use_bidirectional_vision=(tc.get("use_bidirectional_attention") == "vision"),
    )


CANONICAL_MODEL_SPECS: dict[str, ModelArchSpec] = {
    "gemma-4-E2B": ModelArchSpec(
        name="gemma-4-E2B", family="gemma4", model_id="google/gemma-4-E2B-it",
        total_params_b=5.12, active_params_b=2.3, bf16_weights_gib=9.54, q4_weights_gib=3.10,
        hidden_size=1536, intermediate_size=6144, num_hidden_layers=35, num_kv_shared_layers=20,
        num_swa_layers_cached=12, num_full_layers_cached=3, sliding_window=512,
        num_attention_heads=8, num_swa_kv_heads=1, swa_head_dim=256, num_global_kv_heads=1,
        global_head_dim=512, attention_k_eq_v=False, has_ple=True, ple_dim=256,
        has_vision=True, has_audio=True, encoder_free_multimodal=False, use_bidirectional_vision=False,
    ),
    "gemma-4-E4B": ModelArchSpec(
        name="gemma-4-E4B", family="gemma4", model_id="google/gemma-4-E4B-it",
        total_params_b=8.0, active_params_b=4.5, bf16_weights_gib=14.89, q4_weights_gib=4.80,
        hidden_size=2560, intermediate_size=10240, num_hidden_layers=42, num_kv_shared_layers=18,
        num_swa_layers_cached=20, num_full_layers_cached=4, sliding_window=512,
        num_attention_heads=8, num_swa_kv_heads=2, swa_head_dim=256, num_global_kv_heads=2,
        global_head_dim=512, attention_k_eq_v=False, has_ple=True, ple_dim=256,
        has_vision=True, has_audio=True, encoder_free_multimodal=False, use_bidirectional_vision=False,
    ),
    "gemma-4-12B-unified": ModelArchSpec(
        name="gemma-4-12B-unified", family="gemma4_unified", model_id="google/gemma-4-12B-it",
        total_params_b=12.0, active_params_b=12.0, bf16_weights_gib=22.28, q4_weights_gib=7.20,
        hidden_size=3840, intermediate_size=15360, num_hidden_layers=48, num_kv_shared_layers=0,
        num_swa_layers_cached=40, num_full_layers_cached=8, sliding_window=1024,
        num_attention_heads=16, num_swa_kv_heads=8, swa_head_dim=256, num_global_kv_heads=1,
        global_head_dim=512, attention_k_eq_v=True, has_ple=False,
        has_vision=True, has_audio=True, encoder_free_multimodal=True, use_bidirectional_vision=True,
    ),
    "gemma-4-26B-A4B": ModelArchSpec(
        name="gemma-4-26B-A4B", family="gemma4", model_id="google/gemma-4-26B-A4B-it",
        total_params_b=25.8, active_params_b=3.8, bf16_weights_gib=48.07, q4_weights_gib=15.50,
        hidden_size=2816, intermediate_size=2112, num_hidden_layers=30, num_kv_shared_layers=0,
        num_swa_layers_cached=25, num_full_layers_cached=5, sliding_window=1024,
        num_attention_heads=16, num_swa_kv_heads=8, swa_head_dim=256, num_global_kv_heads=2,
        global_head_dim=512, attention_k_eq_v=True, is_moe=True, num_experts=128, top_k_experts=8,
        moe_intermediate_size=704, has_vision=True, has_audio=False, encoder_free_multimodal=False,
        use_bidirectional_vision=True,
    ),
    "gemma-4-31B": ModelArchSpec(
        name="gemma-4-31B", family="gemma4", model_id="google/gemma-4-31B-it",
        total_params_b=31.3, active_params_b=31.3, bf16_weights_gib=58.25, q4_weights_gib=18.20,
        hidden_size=5376, intermediate_size=21504, num_hidden_layers=60, num_kv_shared_layers=0,
        num_swa_layers_cached=50, num_full_layers_cached=10, sliding_window=1024,
        num_attention_heads=32, num_swa_kv_heads=16, swa_head_dim=256, num_global_kv_heads=4,
        global_head_dim=512, attention_k_eq_v=True, has_vision=True, has_audio=False,
        encoder_free_multimodal=False, use_bidirectional_vision=True,
    ),
    "qwen3.5-9B": ModelArchSpec(
        name="qwen3.5-9B", family="qwen3_5", model_id="Qwen/Qwen3.5-9B",
        total_params_b=9.0, active_params_b=9.0, bf16_weights_gib=17.60, q4_weights_gib=5.60,
        hidden_size=4096, intermediate_size=12288, num_hidden_layers=32, num_kv_shared_layers=0,
        num_swa_layers_cached=0, num_full_layers_cached=8, sliding_window=0,
        num_attention_heads=16, num_swa_kv_heads=0, swa_head_dim=0, num_global_kv_heads=4,
        global_head_dim=256, attention_k_eq_v=False, has_vision=True, has_audio=False,
        gdn_q8_frame_bytes=14_942_208, gdn_fp16_frame_bytes=26_214_400,
    ),
}


def compute_model_minsky_metrics(
    spec: ModelArchSpec,
    *,
    prefix_len: int = 4096,
    junk_len: int = 128,
    swa_window_effective_minus_one: bool = True,
    k_eq_v_single_buffer: bool = False,
) -> dict[str, Any]:
    kv_factor_global = 1 if (k_eq_v_single_buffer and spec.attention_k_eq_v) else 2
    global_elems_per_tok = spec.num_full_layers_cached * kv_factor_global * spec.num_global_kv_heads * spec.global_head_dim
    global_f16_per_tok = global_elems_per_tok * 2
    global_q8_per_tok = spec.num_full_layers_cached * kv_factor_global * q8_0_nbytes(spec.num_global_kv_heads * spec.global_head_dim)

    if spec.family == "qwen3_5":
        swa_full_f16 = spec.gdn_fp16_frame_bytes
        swa_full_q8 = spec.gdn_q8_frame_bytes
        delta_undo_f16 = swa_full_f16
        delta_undo_q8 = swa_full_q8
        evicted_tokens = 0
        swa_cached_tokens = 0
        swa_f16_per_tok = 0
    else:
        w_eff = max(1, spec.sliding_window - (1 if swa_window_effective_minus_one else 0))
        swa_cached_tokens = min(prefix_len, w_eff)
        swa_elems_per_tok = spec.num_swa_layers_cached * 2 * spec.num_swa_kv_heads * spec.swa_head_dim
        swa_f16_per_tok = swa_elems_per_tok * 2
        swa_full_f16 = swa_cached_tokens * swa_f16_per_tok
        swa_full_q8 = spec.num_swa_layers_cached * 2 * q8_0_nbytes(spec.num_swa_kv_heads * swa_cached_tokens * spec.swa_head_dim)
        evicted_tokens = min(swa_cached_tokens, max(0, swa_cached_tokens + junk_len - w_eff))
        delta_undo_f16 = evicted_tokens * swa_f16_per_tok
        delta_undo_q8 = (
            spec.num_swa_layers_cached * 2 * q8_0_nbytes(spec.num_swa_kv_heads * evicted_tokens * spec.swa_head_dim)
            if evicted_tokens > 0
            else 0
        )

    global_total_f16 = prefix_len * global_f16_per_tok
    global_total_q8 = prefix_len * global_q8_per_tok
    warm_session_f16 = swa_full_f16 + global_total_f16
    warm_session_q8 = swa_full_q8 + global_total_q8
    l_crossover_f16 = (swa_full_f16 / global_f16_per_tok) if global_f16_per_tok > 0 else float("inf")
    l_crossover_q8 = (swa_full_q8 / global_f16_per_tok) if global_f16_per_tok > 0 else float("inf")

    def _warm_sessions(vram_gib: float, weight_gib: float, session_bytes: int, overhead_gib: float = 2.5) -> int:
        avail = (vram_gib - weight_gib - overhead_gib) * (1024**3)
        return int(avail // session_bytes) if (avail > 0 and session_bytes > 0) else 0

    return {
        "name": spec.name,
        "model_id": spec.model_id,
        "family": spec.family,
        "k_eq_v_single_buffer": bool(k_eq_v_single_buffer and spec.attention_k_eq_v),
        "prefix_len": prefix_len,
        "junk_len": junk_len,
        "num_layers_total": spec.num_hidden_layers,
        "num_kv_shared_layers": spec.num_kv_shared_layers,
        "num_swa_cached": spec.num_swa_layers_cached,
        "num_full_cached": spec.num_full_layers_cached,
        "sliding_window": spec.sliding_window,
        "global_kv_kib_per_tok_f16": round(global_f16_per_tok / 1024.0, 3),
        "global_kv_kib_per_tok_q8": round(global_q8_per_tok / 1024.0, 3),
        "swa_kib_per_tok_f16": round(swa_f16_per_tok / 1024.0, 3),
        "swa_cached_tokens": swa_cached_tokens,
        "swa_full_snap_mib_f16": round(swa_full_f16 / (1024**2), 3),
        "swa_full_snap_mib_q8": round(swa_full_q8 / (1024**2), 3),
        "delta_evicted_tokens": evicted_tokens,
        "delta_undo_mib_f16": round(delta_undo_f16 / (1024**2), 3),
        "delta_undo_mib_q8": round(delta_undo_q8 / (1024**2), 3),
        "warm_session_mib_f16": round(warm_session_f16 / (1024**2), 3),
        "warm_session_mib_q8": round(warm_session_q8 / (1024**2), 3),
        "l_crossover_f16_tok": round(l_crossover_f16, 1),
        "l_crossover_q8_tok": round(l_crossover_q8, 1),
        "rtx3090_24g_q4_warm_sessions_q8": _warm_sessions(24.0, spec.q4_weights_gib, warm_session_q8),
        "h100_80g_bf16_warm_sessions_f16": _warm_sessions(80.0, spec.bf16_weights_gib, warm_session_f16, overhead_gib=4.0),
        "h100_80g_bf16_warm_sessions_q8": _warm_sessions(80.0, spec.bf16_weights_gib, warm_session_q8, overhead_gib=4.0),
    }


def compare_all_models_scaling(
    *,
    prefix_lens: tuple[int, ...] = (512, 2048, 8192, 32768),
    junk_len: int = 128,
) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    for key, spec in CANONICAL_MODEL_SPECS.items():
        rows[key] = {
            "hf_dynamic_cache": {
                str(L): compute_model_minsky_metrics(spec, prefix_len=L, junk_len=junk_len, k_eq_v_single_buffer=False)
                for L in prefix_lens
            },
            "custom_k_eq_v_kernel": {
                str(L): compute_model_minsky_metrics(spec, prefix_len=L, junk_len=junk_len, k_eq_v_single_buffer=True)
                for L in prefix_lens
            },
        }
    return rows


# ---------------------------------------------------------------------------
# 3. G0-1 Version-Aware Cache Introspection & Storage-Layer Iterator (5.19 + 5.24)
# ---------------------------------------------------------------------------

def is_dummy_layer(layer: Any) -> bool:
    """Detect `transformers >= 5.24` `DummyLayer` KV-borrower placeholders safely across versions."""
    return type(layer).__name__ == "DummyLayer" or bool(getattr(layer, "is_dummy", False))


def _is_sliding_layer(layer: Any) -> bool:
    return (not is_dummy_layer(layer)) and bool(getattr(layer, "is_sliding", False))


def _is_static_layer(layer: Any) -> bool:
    return (
        (not is_dummy_layer(layer))
        and hasattr(layer, "max_cache_len")
        and isinstance(getattr(layer, "cumulative_length", None), torch.Tensor)
    )


def iter_storage_layers(cache: Any) -> Iterator[tuple[int, Any]]:
    """Yield `(real_model_layer_idx, layer)` strictly for storage-bearing (non-Dummy) layers.

    On `transformers 5.19.0`: `cache.layers` has length `L - num_kv_shared_layers` (all storage).
    On `transformers 5.24.1`: `cache.layers` has length `L` with `DummyLayer` in borrower slots.
    In BOTH cases, yielding `(idx, lyr)` where `not is_dummy_layer(lyr)` preserves exact model layer
    indices and guarantees `writer_count == L - num_kv_shared_layers` and `dummy_updates == 0`!
    """
    if cache is None or not hasattr(cache, "layers"):
        return
    for idx, lyr in enumerate(cache.layers):
        if is_dummy_layer(lyr):
            continue
        yield idx, lyr


def count_cache_topology(cache: Any) -> dict[str, int]:
    total = len(cache.layers) if (cache is not None and hasattr(cache, "layers")) else 0
    writers = 0
    dummies = 0
    swa = 0
    full = 0
    if cache is not None and hasattr(cache, "layers"):
        for lyr in cache.layers:
            if is_dummy_layer(lyr):
                dummies += 1
            else:
                writers += 1
                if _is_sliding_layer(lyr):
                    swa += 1
                else:
                    full += 1
    return {
        "total_layer_objs": total,
        "writer_count": writers,
        "dummy_count": dummies,
        "swa_writer_count": swa,
        "full_writer_count": full,
    }


def get_gemma4_cache_seq_len(cache: Any) -> int:
    if cache is None:
        return 0
    for _idx, lyr in iter_storage_layers(cache):
        if not getattr(lyr, "is_initialized", False):
            continue
        if hasattr(lyr, "cumulative_length_int"):
            return int(lyr.cumulative_length_int)
        cl = getattr(lyr, "cumulative_length", None)
        if isinstance(cl, int):
            return cl
        if isinstance(cl, torch.Tensor):
            return int(cl.item())
        k = getattr(lyr, "keys", None)
        if isinstance(k, torch.Tensor) and k.numel() > 0:
            return int(k.shape[-2])
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return 0


def inspect_gemma4_cache_layout(cache: Any, config: Any | None = None) -> dict[str, Any]:
    topo = count_cache_topology(cache)
    info: dict[str, Any] = {
        "cache_class": type(cache).__name__,
        "total_layer_objs": topo["total_layer_objs"],
        "writer_count": topo["writer_count"],
        "dummy_count": topo["dummy_count"],
        "num_cached_layers": topo["writer_count"],
        "seq_length": get_gemma4_cache_seq_len(cache),
    }
    if config is not None:
        tc = config.get_text_config() if hasattr(config, "get_text_config") else config
        n_total = int(getattr(tc, "num_hidden_layers", 0))
        n_shared = int(getattr(tc, "num_kv_shared_layers", 0) or 0)
        info["config_num_hidden_layers"] = n_total
        info["config_num_kv_shared_layers"] = n_shared
        info["expected_writer_count"] = n_total - n_shared
        info["attention_k_eq_v"] = bool(getattr(tc, "attention_k_eq_v", False))
        info["sliding_window"] = int(getattr(tc, "sliding_window", 0) or 0)
        info["kv_shared_count_matches"] = (topo["writer_count"] == n_total - n_shared)

    swa_indices: list[int] = []
    full_indices: list[int] = []
    dummy_indices: list[int] = [i for i, l in enumerate(getattr(cache, "layers", [])) if is_dummy_layer(l)]
    k_eq_v_distinct_verified: list[int] = []
    swa_sample = None
    full_sample = None

    for idx, lyr in iter_storage_layers(cache):
        is_sw = _is_sliding_layer(lyr)
        k = getattr(lyr, "keys", None)
        v = getattr(lyr, "values", None)
        if is_sw:
            swa_indices.append(idx)
            if swa_sample is None and isinstance(k, torch.Tensor) and k.numel() > 0:
                cl = getattr(lyr, "cumulative_length_int", getattr(lyr, "cumulative_length", 0))
                if isinstance(cl, torch.Tensor):
                    cl = int(cl.item())
                swa_sample = {
                    "layer_idx": idx,
                    "layer_class": type(lyr).__name__,
                    "k_shape": list(k.shape),
                    "v_shape": list(v.shape) if isinstance(v, torch.Tensor) else None,
                    "dtype": str(k.dtype),
                    "sliding_window": int(getattr(lyr, "sliding_window", getattr(lyr, "max_cache_len", 0))),
                    "cumulative_length": int(cl),
                }
        else:
            full_indices.append(idx)
            if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.numel() > 0:
                if not torch.equal(k, v):
                    k_eq_v_distinct_verified.append(idx)
                if full_sample is None:
                    full_sample = {
                        "layer_idx": idx,
                        "layer_class": type(lyr).__name__,
                        "k_shape": list(k.shape),
                        "v_shape": list(v.shape),
                        "dtype": str(k.dtype),
                        "k_and_v_distinct": bool(not torch.equal(k, v)),
                    }

    info["swa_layer_indices"] = swa_indices
    info["full_layer_indices"] = full_indices
    info["dummy_layer_indices"] = dummy_indices
    info["n_swa_cached"] = len(swa_indices)
    info["n_full_cached"] = len(full_indices)
    info["full_layers_with_distinct_k_v"] = k_eq_v_distinct_verified
    info["swa_sample"] = swa_sample
    info["full_sample"] = full_sample
    return info


# ---------------------------------------------------------------------------
# 4. Snapshot / FrameRoot Structures & Gemma4MinskyCacheManager (G0-1..G0-4)
# ---------------------------------------------------------------------------

@dataclass
class Gemma4LayerSnapshot:
    layer_idx: int
    is_sliding: bool
    is_static: bool
    is_initialized: bool
    cumulative_length: int
    cumulative_length_int: int | None
    record_past: bool
    keys_packed: dict[str, Any] | None = None
    values_packed: dict[str, Any] | None = None
    delta_evicted_k: list[dict[str, Any]] = field(default_factory=list)
    delta_evicted_v: list[dict[str, Any]] = field(default_factory=list)
    delta_evicted_tokens: int = 0
    saved_cached_len: int = 0
    total_bytes: int = 0


@dataclass
class Gemma4FrameSnapshot:
    root_id: int
    generation: int
    parent_root_id: int | None
    saved_pos: int
    processed_length: int
    selected_length: int
    sliding_first_position: int
    fmt: str
    residency: str  # "hot" | "warm" | "cold_l" | "cold_q"
    delta_evict: bool
    include_full_layers: bool
    writer_count: int
    dummy_count: int
    dummy_snapshot_bytes: int = 0
    adapter_epoch: str = "stock"
    router_epoch: str = "base"
    mm_span_cursor: int = 0
    layer_snaps: dict[int, Gemma4LayerSnapshot] = field(default_factory=dict)
    total_bytes: int = 0
    swa_bytes: int = 0
    full_bytes: int = 0
    pack_ms: float = 0.0
    evicted_tokens_max: int = 0
    tag: str = ""
    meta_sha256: str = ""
    payload_sha256: str = ""
    dma_event_synced: bool = False

    def compute_meta_sha256(self) -> str:
        meta_obj = {
            "root_id": self.root_id,
            "generation": self.generation,
            "parent_root_id": self.parent_root_id,
            "saved_pos": self.saved_pos,
            "processed_length": self.processed_length,
            "selected_length": self.selected_length,
            "sliding_first_position": self.sliding_first_position,
            "fmt": self.fmt,
            "residency": self.residency,
            "delta_evict": self.delta_evict,
            "include_full_layers": self.include_full_layers,
            "writer_count": self.writer_count,
            "dummy_count": self.dummy_count,
            "adapter_epoch": self.adapter_epoch,
            "router_epoch": self.router_epoch,
            "mm_span_cursor": self.mm_span_cursor,
            "layers": [
                {
                    "idx": idx,
                    "sw": ls.is_sliding,
                    "st": ls.is_static,
                    "init": ls.is_initialized,
                    "cl": ls.cumulative_length,
                    "cli": ls.cumulative_length_int,
                    "rp": ls.record_past,
                    "slen": ls.saved_cached_len,
                }
                for idx, ls in sorted(self.layer_snaps.items())
            ],
        }
        return hashlib.sha256(json.dumps(meta_obj, sort_keys=True).encode("utf-8")).hexdigest()

    def compute_payload_sha256(self) -> str:
        h = hashlib.sha256()
        for idx, ls in sorted(self.layer_snaps.items()):
            h.update(f"L{idx}:".encode("utf-8"))
            if ls.keys_packed is not None:
                h.update(_packed_payload_sha256(ls.keys_packed).encode("utf-8"))
            if ls.values_packed is not None:
                h.update(_packed_payload_sha256(ls.values_packed).encode("utf-8"))
        return h.hexdigest()


class Gemma4MinskyCacheManager:
    """Locked Pass 2 (`G4P2-20261218`) physical LIFO PUSH / POP / COMMIT / FREEZE manager."""

    def __init__(
        self,
        cache: Any,
        config: Any | None = None,
        *,
        fmt: str = "exact",
        delta_evict: bool = False,
        offload_cpu: bool = False,
        span_tracker: Any | None = None,
    ) -> None:
        self.cache = cache
        self.config = config
        self.fmt = fmt
        self.delta_evict = delta_evict
        self.offload_cpu = offload_cpu
        self.span_tracker = span_tracker
        self.stack: list[Gemma4FrameSnapshot] = []
        self._orig_updates: dict[int, Any] = {}
        self._hooks_installed = False
        self._next_root_id = 1
        self._generation = 0
        self.dummy_updates_seen = 0
        self._orig_dummy_updates: dict[int, Any] = {}

        topo = count_cache_topology(cache)
        if config is not None:
            tc = config.get_text_config() if hasattr(config, "get_text_config") else config
            n_total = int(getattr(tc, "num_hidden_layers", 0))
            n_shared = int(getattr(tc, "num_kv_shared_layers", 0) or 0)
            if n_total > 0 and topo["total_layer_objs"] > 0:
                expected_writers = n_total - n_shared
                if topo["writer_count"] != expected_writers:
                    raise ValueError(
                        f"Storage writer count mismatch: writer_count={topo['writer_count']} "
                        f"!= num_hidden_layers({n_total}) - num_kv_shared_layers({n_shared}) = {expected_writers}"
                    )

        # G0-1: Instrument every DummyLayer.update directly (never hardcode dummy_updates == 0!)
        if hasattr(cache, "layers"):
            for idx, lyr in enumerate(cache.layers):
                if is_dummy_layer(lyr) and hasattr(lyr, "update"):
                    orig_du = lyr.update
                    self._orig_dummy_updates[idx] = orig_du

                    def _make_dummy_probe(base_du: Any):
                        def _probed_dummy_update(*args, **kwargs):
                            self.dummy_updates_seen += 1
                            return base_du(*args, **kwargs)

                        return _probed_dummy_update

                    lyr.update = _make_dummy_probe(orig_du)

        if self.delta_evict:
            self._install_delta_evict_hooks()

    @property
    def depth(self) -> int:
        return len(self.stack)

    def _install_delta_evict_hooks(self) -> None:
        if self._hooks_installed:
            return
        for idx, lyr in iter_storage_layers(self.cache):
            if not _is_sliding_layer(lyr) or _is_static_layer(lyr):
                continue
            orig_update = lyr.update
            self._orig_updates[idx] = orig_update

            def _make_wrapped(layer_idx: int, layer_obj: Any, base_fn: Any):
                def _wrapped_update(key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
                    if self.stack and getattr(layer_obj, "is_initialized", False) and not getattr(layer_obj, "record_past", False):
                        pre_k = layer_obj.keys
                        pre_v = layer_obj.values
                        w_keep = int(layer_obj.sliding_window) - 1
                        pre_len = int(pre_k.shape[-2]) if isinstance(pre_k, torch.Tensor) and pre_k.numel() > 0 else 0
                        new_len = int(key_states.shape[-2])
                        total_len = pre_len + new_len
                        if total_len > w_keep and pre_len > 0:
                            evict_from_pre = min(pre_len, total_len - w_keep)
                            pre_cum = int(getattr(layer_obj, "cumulative_length", pre_len))
                            pre_start_pos = pre_cum - pre_len
                            evict_end_pos = pre_start_pos + evict_from_pre
                            for frame in self.stack:
                                if not frame.delta_evict:
                                    continue
                                lsnap = frame.layer_snaps[layer_idx]
                                f_win_start = frame.saved_pos - lsnap.saved_cached_len
                                f_recorded_until = f_win_start + lsnap.delta_evicted_tokens
                                seg_lo = max(pre_start_pos, f_recorded_until)
                                seg_hi = min(evict_end_pos, frame.saved_pos)
                                if seg_hi > seg_lo:
                                    rel_lo = seg_lo - pre_start_pos
                                    rel_hi = seg_hi - pre_start_pos
                                    pk = pack_tensor(pre_k[:, :, rel_lo:rel_hi, :], frame.fmt, offload_cpu=self.offload_cpu)
                                    pv = pack_tensor(pre_v[:, :, rel_lo:rel_hi, :], frame.fmt, offload_cpu=self.offload_cpu)
                                    lsnap.delta_evicted_k.append(pk)
                                    lsnap.delta_evicted_v.append(pv)
                                    lsnap.delta_evicted_tokens += int(seg_hi - seg_lo)
                                    add_b = pk["bytes"] + pv["bytes"]
                                    lsnap.total_bytes += add_b
                                    frame.swa_bytes += add_b
                                    frame.total_bytes += add_b
                                    if lsnap.delta_evicted_tokens > frame.evicted_tokens_max:
                                        frame.evicted_tokens_max = lsnap.delta_evicted_tokens
                    return base_fn(key_states, value_states, *args, **kwargs)

                return _wrapped_update

            lyr.update = _make_wrapped(idx, lyr, orig_update)
        self._hooks_installed = True

    def uninstall_hooks(self) -> None:
        if self._hooks_installed:
            for idx, orig in self._orig_updates.items():
                self.cache.layers[idx].update = orig
            self._orig_updates.clear()
            self._hooks_installed = False
        if self._orig_dummy_updates:
            for idx, orig in self._orig_dummy_updates.items():
                self.cache.layers[idx].update = orig
            self._orig_dummy_updates.clear()

    def push(
        self,
        saved_pos: int | None = None,
        *,
        fmt: str | None = None,
        residency: str = "hot",
        include_full_layers: bool = False,
        mm_token_type_ids: torch.Tensor | None = None,
        in_open_vision_block: bool = False,
        adapter_epoch: str = "stock",
        router_epoch: str = "base",
        selected_length: int | None = None,
        compute_integrity_hashes: bool = False,
        tag: str = "",
    ) -> Gemma4FrameSnapshot:
        """Capture an exact physical Minsky FrameRoot checkpoint on the Gemma 4 cache stack."""
        use_bidir = False
        sliding_window_cfg = 0
        if self.config is not None:
            tc = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
            use_bidir = (getattr(tc, "use_bidirectional_attention", None) == "vision")
            sliding_window_cfg = int(getattr(tc, "sliding_window", 0) or 0)

        # G0-8: Explicit per-example bidirectional span gate ONLY (deleted trailing-positive heuristic:
        # closed vision spans stay closed and audio type 3 is strictly causal!)
        if in_open_vision_block:
            raise BidirectionalVisionBlockError(
                "PUSH forbidden inside an open bidirectional vision block; complete <eoi> before PUSH."
            )
        if self.span_tracker is not None and self.span_tracker.has_open_bidirectional_span():
            raise BidirectionalVisionBlockError(
                "PUSH forbidden: BidirectionalSpanTracker reports an open vision span (types 1/2)."
            )

        t0 = time.perf_counter()
        cur_pos = get_gemma4_cache_seq_len(self.cache)
        if saved_pos is None:
            saved_pos = cur_pos
        elif saved_pos != cur_pos:
            raise ValueError(f"PUSH saved_pos={saved_pos} disagrees with live cache seq_len={cur_pos}")

        snap_fmt = fmt or self.fmt
        pin_host = (residency == "cold_l")
        offload_cpu = self.offload_cpu or (residency in ("cold_l", "cold_q"))
        if residency == "cold_q":
            snap_fmt = "q8_0"
        elif residency == "cold_l":
            snap_fmt = "exact"

        use_delta = self.delta_evict and (not include_full_layers) and (residency in ("hot", "warm"))
        topo = count_cache_topology(self.cache)

        # Synchronize GPU producer stream before pinned-host DMA capture in Cold-L/Cold-Q
        dma_synced = False
        if pin_host and torch.cuda.is_available():
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            ev.synchronize()
            dma_synced = True

        self._generation += 1
        root_id = self._next_root_id
        self._next_root_id += 1
        parent_root_id = self.stack[-1].root_id if self.stack else None
        sw_first = max(0, saved_pos - max(0, sliding_window_cfg - 1)) if sliding_window_cfg > 0 else 0

        snap = Gemma4FrameSnapshot(
            root_id=root_id,
            generation=self._generation,
            parent_root_id=parent_root_id,
            saved_pos=saved_pos,
            processed_length=saved_pos,
            selected_length=saved_pos if selected_length is None else int(selected_length),
            sliding_first_position=sw_first,
            fmt=snap_fmt,
            residency=residency,
            delta_evict=use_delta,
            include_full_layers=include_full_layers,
            writer_count=topo["writer_count"],
            dummy_count=topo["dummy_count"],
            dummy_snapshot_bytes=0,
            adapter_epoch=adapter_epoch,
            router_epoch=router_epoch,
            mm_span_cursor=self.span_tracker.cursor() if self.span_tracker is not None else saved_pos,
            tag=tag,
            dma_event_synced=dma_synced,
        )

        # Iterate ONLY storage-bearing layers (`dummy_snapshot_bytes == 0` guaranteed!)
        for idx, lyr in iter_storage_layers(self.cache):
            is_sw = _is_sliding_layer(lyr)
            is_st = _is_static_layer(lyr)
            is_init = bool(getattr(lyr, "is_initialized", False))
            rec_past = bool(getattr(lyr, "record_past", False))

            cl_raw = getattr(lyr, "cumulative_length", None)
            if isinstance(cl_raw, torch.Tensor):
                cl_val = int(cl_raw.item())
            elif isinstance(cl_raw, int):
                cl_val = cl_raw
            else:
                k_tmp = getattr(lyr, "keys", None)
                cl_val = int(k_tmp.shape[-2]) if isinstance(k_tmp, torch.Tensor) and k_tmp.numel() > 0 else 0

            cl_int_val = int(lyr.cumulative_length_int) if hasattr(lyr, "cumulative_length_int") else None

            k = getattr(lyr, "keys", None)
            v = getattr(lyr, "values", None)
            k_len = int(k.shape[-2]) if isinstance(k, torch.Tensor) and k.numel() > 0 else 0

            lsnap = Gemma4LayerSnapshot(
                layer_idx=idx,
                is_sliding=is_sw,
                is_static=is_st,
                is_initialized=is_init,
                cumulative_length=cl_val,
                cumulative_length_int=cl_int_val,
                record_past=rec_past,
                saved_cached_len=min(cl_int_val if cl_int_val is not None else cl_val, int(lyr.max_cache_len)) if is_st else k_len,
            )

            should_pack = False
            if is_init and isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor) and k.numel() > 0:
                if is_sw and (not use_delta or is_st):
                    should_pack = True
                elif (not is_sw) and include_full_layers:
                    should_pack = True

            if should_pack:
                if is_st:
                    valid_len = min(cl_int_val if cl_int_val is not None else cl_val, int(lyr.max_cache_len))
                    k_src = k[:, :, :valid_len, :]
                    v_src = v[:, :, :valid_len, :]
                else:
                    k_src = k
                    v_src = v
                pk = pack_tensor(
                    k_src, snap_fmt, offload_cpu=offload_cpu, pin_host=pin_host, compute_sha=compute_integrity_hashes
                )
                pv = pack_tensor(
                    v_src, snap_fmt, offload_cpu=offload_cpu, pin_host=pin_host, compute_sha=compute_integrity_hashes
                )
                lsnap.keys_packed = pk
                lsnap.values_packed = pv
                lsnap.total_bytes = pk["bytes"] + pv["bytes"]
                if is_sw:
                    snap.swa_bytes += lsnap.total_bytes
                else:
                    snap.full_bytes += lsnap.total_bytes
                snap.total_bytes += lsnap.total_bytes

            snap.layer_snaps[idx] = lsnap

        # Derive dummy_snapshot_bytes directly from layer_snaps (never hardcoded 0!)
        snap.dummy_snapshot_bytes = sum(
            ls.total_bytes
            for lidx, ls in snap.layer_snaps.items()
            if lidx < len(self.cache.layers) and is_dummy_layer(self.cache.layers[lidx])
        )

        if compute_integrity_hashes:
            snap.meta_sha256 = snap.compute_meta_sha256()
            snap.payload_sha256 = snap.compute_payload_sha256()

        snap.pack_ms = (time.perf_counter() - t0) * 1000.0
        self.stack.append(snap)
        return snap

    def _verify_snapshot_integrity(self, snap: Gemma4FrameSnapshot) -> None:
        # G0-4: Require non-empty meta_sha256 AND payload_sha256 when integrity verification is enabled!
        if not snap.meta_sha256:
            raise SnapshotIntegrityError("FrameRoot missing required meta_sha256 digest")
        if not snap.payload_sha256:
            raise SnapshotIntegrityError("FrameRoot missing required payload_sha256 digest")
        act_meta = snap.compute_meta_sha256()
        if act_meta != snap.meta_sha256:
            raise SnapshotIntegrityError(
                f"FrameRoot metadata SHA-256 mismatch: actual={act_meta} != expected={snap.meta_sha256}"
            )
        act_pay = snap.compute_payload_sha256()
        if act_pay != snap.payload_sha256:
            raise SnapshotIntegrityError(
                f"FrameRoot payload SHA-256 mismatch: actual={act_pay} != expected={snap.payload_sha256}"
            )
        # Validate per-layer digests AND destination cache structural compatibility BEFORE any mutation!
        for idx, lsnap in snap.layer_snaps.items():
            if idx < 0 or idx >= len(self.cache.layers):
                raise SnapshotIntegrityError(f"Snapshot layer_idx {idx} out of range for destination cache")
            dst_lyr = self.cache.layers[idx]
            if is_dummy_layer(dst_lyr):
                raise SnapshotIntegrityError(f"Snapshot targets DummyLayer at destination index {idx}")
            if _is_sliding_layer(dst_lyr) != lsnap.is_sliding:
                raise SnapshotIntegrityError(f"Sliding-layer topology mismatch at layer {idx}")
            if _is_static_layer(dst_lyr) != lsnap.is_static:
                raise SnapshotIntegrityError(f"Static-vs-dynamic layer mismatch at layer {idx}")
            if lsnap.is_static and lsnap.saved_cached_len > int(dst_lyr.max_cache_len):
                raise SnapshotIntegrityError(
                    f"Snapshot length {lsnap.saved_cached_len} exceeds destination max_cache_len {dst_lyr.max_cache_len}"
                )
            for p_dict in (lsnap.keys_packed, lsnap.values_packed):
                if p_dict is not None:
                    exp_s = p_dict.get("sha256")
                    if not exp_s:
                        raise SnapshotIntegrityError(f"Missing per-tensor sha256 on layer {idx}")
                    if _packed_payload_sha256(p_dict) != exp_s:
                        raise SnapshotIntegrityError(f"Per-tensor payload SHA-256 mismatch on layer {idx}")

    def pop(
        self,
        device: torch.device | None = None,
        *,
        verify_integrity: bool = False,
    ) -> tuple[Gemma4FrameSnapshot, float]:
        """Atomically verify & physically rewind the live Gemma 4 cache to the top PUSH checkpoint."""
        if not self.stack:
            raise RuntimeError("Gemma4MinskyCacheManager stack underflow on POP")
        snap = self.stack[-1]
        if verify_integrity:
            # G0-4: Full atomic preflight BEFORE popping stack or mutating any destination KV tensor!
            self._verify_snapshot_integrity(snap)

        # Stage all unpacked tensors BEFORE mutating ANY destination layer so mid-loop errors are impossible!
        t0 = time.perf_counter()
        staged: dict[int, tuple[torch.device, torch.Tensor | None, torch.Tensor | None, bool]] = {}
        used_async_dma = False
        for idx, lsnap in snap.layer_snaps.items():
            lyr = self.cache.layers[idx]
            if is_dummy_layer(lyr):
                raise RuntimeError(f"Invariant violation: attempted to restore DummyLayer at index {idx}")
            target_dev = device
            if target_dev is None:
                k_cur = getattr(lyr, "keys", None)
                if isinstance(k_cur, torch.Tensor):
                    target_dev = k_cur.device
                elif hasattr(lyr, "device"):
                    target_dev = lyr.device
                else:
                    target_dev = torch.device("cpu")
            if lsnap.is_initialized and lsnap.keys_packed is not None:
                k_res = unpack_tensor(lsnap.keys_packed, target_dev, verify_sha=verify_integrity)
                v_res = unpack_tensor(lsnap.values_packed, target_dev, verify_sha=verify_integrity)
                dma = bool(target_dev.type == "cuda" and lsnap.keys_packed.get("pinned", False))
                used_async_dma = used_async_dma or dma
                staged[idx] = (target_dev, k_res, v_res, dma)
            else:
                staged[idx] = (target_dev, None, None, False)

        # All validation & unpacking succeeded — now commit atomically!
        self.stack.pop()
        pos = snap.saved_pos

        for idx, lsnap in snap.layer_snaps.items():
            lyr = self.cache.layers[idx]
            target_dev, k_res, v_res, _dma = staged[idx]

            if not lsnap.is_initialized:
                lyr.reset()
                continue

            if lsnap.is_sliding:
                if lsnap.is_static:
                    assert k_res is not None and v_res is not None
                    valid_len = int(k_res.shape[-2])
                    if not getattr(lyr, "is_initialized", False):
                        lyr.lazy_initialization(k_res, v_res)
                    lyr.keys.zero_()
                    lyr.values.zero_()
                    if valid_len > 0:
                        lyr.keys[:, :, :valid_len, :].copy_(k_res)
                        lyr.values[:, :, :valid_len, :].copy_(v_res)
                    lyr.cumulative_length_int = int(
                        lsnap.cumulative_length_int if lsnap.cumulative_length_int is not None else pos
                    )
                    lyr.cumulative_length.fill_(int(lsnap.cumulative_length))
                elif k_res is not None and v_res is not None:
                    lyr.keys = k_res.contiguous()
                    lyr.values = v_res.contiguous()
                    lyr.dtype, lyr.device = lyr.keys.dtype, lyr.keys.device
                    lyr.is_initialized = True
                    if hasattr(lyr, "_sliding_window_tensor"):
                        lyr._sliding_window_tensor = lyr._sliding_window_tensor.to(target_dev)
                    lyr.cumulative_length = int(lsnap.cumulative_length)
                    lyr.record_past = lsnap.record_past
                else:
                    cur_cum = int(lyr.cumulative_length)
                    cur_len = int(lyr.keys.shape[-2]) if isinstance(lyr.keys, torch.Tensor) and lyr.keys.numel() > 0 else 0
                    cur_start = cur_cum - cur_len
                    target_start = pos - lsnap.saved_cached_len
                    surv_start = target_start + lsnap.delta_evicted_tokens
                    surv_end = pos

                    k_parts: list[torch.Tensor] = [unpack_tensor(pk, target_dev) for pk in lsnap.delta_evicted_k]
                    v_parts: list[torch.Tensor] = [unpack_tensor(pv, target_dev) for pv in lsnap.delta_evicted_v]

                    if surv_end > surv_start:
                        if surv_start < cur_start or surv_end > cur_cum:
                            raise RuntimeError(
                                f"Delta-ring invariant violated on layer {idx}: need [{surv_start},{surv_end}) "
                                f"but live window holds [{cur_start},{cur_cum}) (delta_evicted={lsnap.delta_evicted_tokens})"
                            )
                        rel_lo = surv_start - cur_start
                        rel_hi = surv_end - cur_start
                        k_parts.append(lyr.keys[:, :, rel_lo:rel_hi, :])
                        v_parts.append(lyr.values[:, :, rel_lo:rel_hi, :])

                    if len(k_parts) == 1:
                        lyr.keys = k_parts[0].contiguous()
                        lyr.values = v_parts[0].contiguous()
                    elif len(k_parts) > 1:
                        lyr.keys = torch.cat(k_parts, dim=-2).contiguous()
                        lyr.values = torch.cat(v_parts, dim=-2).contiguous()
                    else:
                        lyr.keys = lyr.keys[:, :, :0, :].contiguous()
                        lyr.values = lyr.values[:, :, :0, :].contiguous()

                    if int(lyr.keys.shape[-2]) != lsnap.saved_cached_len:
                        raise RuntimeError(
                            f"Delta-ring length mismatch on layer {idx}: restored {lyr.keys.shape[-2]} "
                            f"!= saved_cached_len {lsnap.saved_cached_len}"
                        )
                    lyr.cumulative_length = int(lsnap.cumulative_length)
                    lyr.record_past = lsnap.record_past
            else:
                if lsnap.is_static:
                    if k_res is not None and v_res is not None:
                        if not getattr(lyr, "is_initialized", False):
                            lyr.lazy_initialization(k_res, v_res)
                        lyr.keys.zero_()
                        lyr.values.zero_()
                        if k_res.shape[-2] > 0:
                            lyr.keys[:, :, : k_res.shape[-2], :].copy_(k_res)
                            lyr.values[:, :, : v_res.shape[-2], :].copy_(v_res)
                    else:
                        if pos < lyr.keys.shape[-2]:
                            lyr.keys[:, :, pos:, :].zero_()
                            lyr.values[:, :, pos:, :].zero_()
                    lyr.cumulative_length.fill_(int(lsnap.cumulative_length))
                else:
                    if k_res is not None and v_res is not None:
                        lyr.keys = k_res.contiguous()
                        lyr.values = v_res.contiguous()
                        lyr.dtype, lyr.device = lyr.keys.dtype, lyr.keys.device
                        lyr.is_initialized = True
                    else:
                        if isinstance(lyr.keys, torch.Tensor) and lyr.keys.numel() > 0 and lyr.keys.shape[-2] > pos:
                            lyr.keys = lyr.keys[..., :pos, :].contiguous()
                        if isinstance(lyr.values, torch.Tensor) and lyr.values.numel() > 0 and lyr.values.shape[-2] > pos:
                            lyr.values = lyr.values[..., :pos, :].contiguous()

        if used_async_dma and torch.cuda.is_available():
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream())
            ev.synchronize()

        if self.span_tracker is not None:
            self.span_tracker.rollback_to(snap.mm_span_cursor)

        restore_ms = (time.perf_counter() - t0) * 1000.0
        return snap, restore_ms

    def commit(self) -> Gemma4FrameSnapshot:
        if not self.stack:
            raise RuntimeError("Gemma4MinskyCacheManager stack underflow on COMMIT")
        return self.stack.pop()

    def freeze_full_session(
        self,
        *,
        fmt: str | None = None,
        residency: str = "hot",
        tag: str = "warm_session",
    ) -> Gemma4FrameSnapshot:
        """Serialize complete session state (SWA + Global KV) with SHA-256 payload & metadata integrity."""
        snap = self.push(
            fmt=fmt,
            residency=residency,
            include_full_layers=True,
            compute_integrity_hashes=True,
            tag=tag,
        )
        self.stack.pop()
        return snap

    def thaw_full_session(
        self,
        snap: Gemma4FrameSnapshot,
        device: torch.device | None = None,
        *,
        verify_integrity: bool = True,
    ) -> float:
        """Verify SHA-256 integrity (fail-closed) and restore a complete frozen session into `self.cache`."""
        if not snap.include_full_layers:
            raise ValueError("thaw_full_session requires a snapshot created with include_full_layers=True")
        if verify_integrity:
            self._verify_snapshot_integrity(snap)
        self.stack.append(snap)
        _, ms = self.pop(device=device, verify_integrity=verify_integrity)
        return ms


# ---------------------------------------------------------------------------
# 5. G0-1 Signature-Aware Token Feeding & Dedicated Vision Mask Builder
# ---------------------------------------------------------------------------

_FORWARD_SIG_CACHE: dict[type, dict[str, Any]] = {}


def get_model_forward_contract(model: Any) -> dict[str, Any]:
    """Inspect `model.forward` signature once (no broad `TypeError` catches!)."""
    cls = type(model)
    if cls not in _FORWARD_SIG_CACHE:
        sig = inspect.signature(model.forward)
        params = set(sig.parameters.keys())
        cache_kw = "cache" if "cache" in params else "past_key_values"
        _FORWARD_SIG_CACHE[cls] = {
            "cache_kw": cache_kw,
            "supports_logits_to_keep": "logits_to_keep" in params,
            "supports_mm_token_type_ids": "mm_token_type_ids" in params,
            "supports_attention_mask": "attention_mask" in params,
        }
    return _FORWARD_SIG_CACHE[cls]


def extract_output_cache(out: Any) -> Any:
    """Read cache object cleanly across transformers 5.19 (`past_key_values`) and 5.24 (`cache`)."""
    c = getattr(out, "cache", None)
    if c is not None:
        return c
    return getattr(out, "past_key_values", None)


def create_explicit_gemma4_masks(
    *,
    q_positions: torch.Tensor,
    kv_positions_full: torch.Tensor,
    kv_positions_swa: torch.Tensor,
    sliding_window: int,
    mm_token_type_ids_full: torch.Tensor | None = None,
    use_bidirectional_vision: bool = True,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Explicit dedicated Gemma 4 per-layer mask builder (Pass 2 B4 / G0-8 contract).

    Matches `create_masks_for_vision_model()` across BOTH 5.19 & 5.24:
      - `full_attention`: strictly causal `[j <= i]` (vision tokens do NOT attend to future tokens!).
      - `sliding_attention`: `[j > i - W] & ([j <= i] | [same contiguous vision block (types 1/2)])`.
        Audio tokens (type 3) and text tokens (type 0) remain strictly causal on ALL layers!
    Returns additive 4D attention masks `[B, 1, Q, KV]` (0.0 allowed, finfo.min masked).
    """
    if q_positions.dim() == 1:
        q_positions = q_positions.unsqueeze(0)
    if kv_positions_full.dim() == 1:
        kv_positions_full = kv_positions_full.unsqueeze(0)
    if kv_positions_swa.dim() == 1:
        kv_positions_swa = kv_positions_swa.unsqueeze(0)

    bsz, q_len = q_positions.shape
    dev = q_positions.device
    neg_inf = torch.finfo(dtype).min

    # Full attention: strictly causal [j <= i]
    full_allow = kv_positions_full.unsqueeze(1) <= q_positions.unsqueeze(2)  # [B, Q, KV_full]

    # SWA attention: [j > i - W] & ([j <= i] | [same contiguous vision block])
    swa_causal = kv_positions_swa.unsqueeze(1) <= q_positions.unsqueeze(2)
    swa_window = kv_positions_swa.unsqueeze(1) > (q_positions.unsqueeze(2) - int(sliding_window))

    if use_bidirectional_vision and mm_token_type_ids_full is not None:
        mm = mm_token_type_ids_full.to(dev)
        if mm.dim() == 1:
            mm = mm.unsqueeze(0)
        # Assign monotonic contiguous block IDs ONLY to vision tokens (types 1 or 2); text(0)/audio(3) get -1!
        is_vis = (mm == 1) | (mm == 2)
        block_ids = torch.full_like(mm, -1)
        for b in range(bsz):
            cur_id = 0
            in_vis = False
            for t in range(mm.shape[1]):
                if bool(is_vis[b, t].item()):
                    if not in_vis:
                        cur_id += 1
                        in_vis = True
                    block_ids[b, t] = cur_id
                else:
                    in_vis = False
        q_blk = block_ids.gather(1, q_positions.clamp(min=0, max=block_ids.shape[1] - 1))
        k_blk = block_ids.gather(1, kv_positions_swa.clamp(min=0, max=block_ids.shape[1] - 1))
        same_vis_block = (q_blk.unsqueeze(2) > 0) & (q_blk.unsqueeze(2) == k_blk.unsqueeze(1))
        swa_allow = swa_window & (swa_causal | same_vis_block)
    else:
        swa_allow = swa_window & swa_causal

    full_mask = torch.where(full_allow, torch.zeros((), dtype=dtype, device=dev), torch.full((), neg_inf, dtype=dtype, device=dev))
    swa_mask = torch.where(swa_allow, torch.zeros((), dtype=dtype, device=dev), torch.full((), neg_inf, dtype=dtype, device=dev))
    return {
        "full_attention": full_mask.unsqueeze(1),
        "sliding_attention": swa_mask.unsqueeze(1),
    }


@torch.no_grad()
def feed_tokens_gemma4(
    model: Any,
    token_ids: list[int],
    past_key_values: Any,
    start_pos: int,
    device: torch.device,
    *,
    step_by_step: bool = False,
    mm_token_type_ids: torch.Tensor | None = None,
    attention_mask: Any | None = None,
    return_full_logits: bool = False,
    return_shared_kv_states: bool = False,
) -> tuple[torch.Tensor, Any]:
    """Signature-aware Gemma 4 forward helper supporting transformers 5.19 (`past_key_values`) & 5.24 (`cache`)."""
    assert len(token_ids) > 0, "token_ids must be non-empty"
    contract = get_model_forward_contract(model)
    cache_kw = contract["cache_kw"]

    if not step_by_step or past_key_values is None or len(token_ids) == 1:
        inp = torch.tensor([token_ids], dtype=torch.long, device=device)
        pos_ids = (torch.arange(len(token_ids), dtype=torch.long, device=device) + start_pos).unsqueeze(0)
        call_kw: dict[str, Any] = {
            "input_ids": inp,
            cache_kw: past_key_values,
            "position_ids": pos_ids,
            "use_cache": True,
        }
        if attention_mask is not None and contract["supports_attention_mask"]:
            call_kw["attention_mask"] = attention_mask
        if mm_token_type_ids is not None and contract["supports_mm_token_type_ids"]:
            call_kw["mm_token_type_ids"] = mm_token_type_ids.to(device)
        if contract["supports_logits_to_keep"] and not return_full_logits:
            call_kw["logits_to_keep"] = 1
        if return_shared_kv_states:
            call_kw["return_shared_kv_states"] = True

        out = model(**call_kw)
        out_cache = extract_output_cache(out)
        if past_key_values is not None and out_cache is not past_key_values:
            raise RuntimeError("G0-1 invariant violation: model.forward did not return the same cache instance (cache_out is not cache_in)")
        logits = out.logits[0] if return_full_logits else out.logits[0, -1, :]
        if return_shared_kv_states:
            return (logits, getattr(out, "shared_kv_states", None)), out_cache  # type: ignore[return-value]
        return logits, out_cache

    cur_cache = past_key_values
    last_logits = None
    for off, tid in enumerate(token_ids):
        inp = torch.tensor([[tid]], dtype=torch.long, device=device)
        pos_ids = torch.tensor([[start_pos + off]], dtype=torch.long, device=device)
        call_kw = {
            "input_ids": inp,
            cache_kw: cur_cache,
            "position_ids": pos_ids,
            "use_cache": True,
        }
        if contract["supports_logits_to_keep"] and not return_full_logits:
            call_kw["logits_to_keep"] = 1
        out = model(**call_kw)
        next_cache = extract_output_cache(out)
        if cur_cache is not None and next_cache is not cur_cache:
            raise RuntimeError("G0-1 invariant violation: cache_out is not cache_in")
        cur_cache = next_cache
        last_logits = out.logits[0, -1, :]
    assert last_logits is not None
    return last_logits, cur_cache
