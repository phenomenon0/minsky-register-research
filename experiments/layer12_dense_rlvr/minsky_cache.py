"""minsky_cache.py — PyTorch Minsky Register Cache Wrapper for Qwen3.5 (GDN + Full Attn)
and Pure Transformers (DynamicCache).

Implements:
  - Exact block-32 symmetric Q8_0 pack/unpack matching include/llb_minsky_reg.h
    (NaN->0, clamp ±8319008, FP16 re-dequantized scale d_eff to avoid subnormal div0)
  - FP32 (lossless), FP16 (finite-clamped), Q8_0, and HYBRID_Q8 (first N GDN layers
    pinned to FP16/FP32, remaining GDN layers in Q8_0)
  - Introspective adapter supporting both legacy DynamicCache (`key_cache`/`value_cache`/
    `conv_states`/`recurrent_states`) and transformers v5 layer-object caches
  - Exact LIFO PUSH / POP / COMMIT_IN_PLACE + Segment-Tree rollout engine with
    per-token rollout log-prob capture and exact Segment-Tree log-prob verifier.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from minsky_isa import (
    CausalSegment,
    DEFAULT_PAGE_CHARS,
    MinskyVM,
    SegmentTreeRecorder,
    format_file_content_tag,
    format_recalled_tag,
    format_reg_batch_val_tag,
    format_reg_val_tag,
    format_ret_tag,
    format_tool_obs_tag,
    parse_trailing_op,
    slice_file_page,
)

FP16_MAX = 65504.0
Q8_0_CLAMP = 127.0 * FP16_MAX  # 8,319,008.0


def q8_0_pack(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...], torch.dtype]:
    """Exact block-32 symmetric Q8_0 quantization mirroring llb_minsky_reg.h / llb_qwen4.cuh.

    Returns (qs: int8[nblk, 32], scales: float16[nblk, 1], orig_shape, orig_dtype).
    """
    orig_shape = tuple(tensor.shape)
    orig_dtype = tensor.dtype
    flat = tensor.detach().to(torch.float32).reshape(-1)
    n = flat.numel()
    pad = (32 - (n % 32)) % 32
    if pad:
        flat = F.pad(flat, (0, pad), value=0.0)
    # Match C11/CUDA sanitization: NaN -> 0, +/-Inf -> +/-Q8_0_CLAMP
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
    if device is not None:
        qs = qs.to(device, non_blocking=True)
        scales_f16 = scales_f16.to(device, non_blocking=True)
    out = (qs.to(torch.float32) * scales_f16.to(torch.float32)).reshape(-1)
    numel = math.prod(orig_shape)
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


def pack_state_tensor(
    tensor: torch.Tensor,
    fmt: str,
    offload_cpu: bool = False,
) -> dict[str, Any]:
    """Pack a single recurrent/conv state tensor in 'fp32'|'exact'|'fp16'|'q8_0'."""
    if fmt in ("fp32", "exact"):
        t = tensor.detach().clone()
        if offload_cpu:
            t = t.to("cpu", non_blocking=True)
        return {"fmt": "exact", "data": t, "bytes": t.numel() * t.element_size()}
    elif fmt == "fp16":
        p, dt = fp16_pack(tensor)
        if offload_cpu:
            p = p.to("cpu", non_blocking=True)
        return {"fmt": "fp16", "data": p, "orig_dtype": dt, "bytes": p.numel() * 2}
    elif fmt == "q8_0":
        qs, sc, shape, dt = q8_0_pack(tensor)
        if offload_cpu:
            qs = qs.to("cpu", non_blocking=True)
            sc = sc.to("cpu", non_blocking=True)
        nbytes = qs.numel() * 1 + sc.numel() * 2
        return {"fmt": "q8_0", "qs": qs, "scales": sc, "shape": shape, "orig_dtype": dt, "bytes": nbytes}
    else:
        raise ValueError(f"Unsupported snapshot format: {fmt}")


def unpack_state_tensor(packed: dict[str, Any], device: torch.device) -> torch.Tensor:
    fmt = packed["fmt"]
    if fmt == "exact":
        return packed["data"].to(device, non_blocking=True).clone()
    elif fmt == "fp16":
        return fp16_unpack(packed["data"], packed["orig_dtype"], device=device)
    elif fmt == "q8_0":
        return q8_0_unpack(packed["qs"], packed["scales"], packed["shape"], packed["orig_dtype"], device=device)
    raise ValueError(f"Unknown packed format: {fmt}")


@dataclass
class CacheSnapshot:
    saved_pos: int
    fmt: str
    recurrent_snaps: dict[int, dict[str, Any]] = field(default_factory=dict)
    conv_snaps: dict[int, dict[str, Any]] = field(default_factory=dict)
    extra_meta: dict[str, Any] = field(default_factory=dict)
    total_bytes: int = 0
    pack_ms: float = 0.0


def inspect_cache_layout(cache: Any) -> dict[str, Any]:
    """Inspect HF DynamicCache / Qwen3_5DynamicCache structure across transformers versions."""
    info: dict[str, Any] = {"class": type(cache).__name__}
    if hasattr(cache, "conv_states"):
        cs = cache.conv_states
        info["conv_states_len"] = len(cs)
        info["conv_non_none"] = [i for i, t in enumerate(cs) if isinstance(t, torch.Tensor)]
        if info["conv_non_none"]:
            t0 = cs[info["conv_non_none"][0]]
            info["conv_sample_shape"] = list(t0.shape)
            info["conv_sample_dtype"] = str(t0.dtype)
    if hasattr(cache, "recurrent_states"):
        rs = cache.recurrent_states
        info["recurrent_states_len"] = len(rs)
        info["recurrent_non_none"] = [i for i, t in enumerate(rs) if isinstance(t, torch.Tensor)]
        if info["recurrent_non_none"]:
            t0 = rs[info["recurrent_non_none"][0]]
            info["recurrent_sample_shape"] = list(t0.shape)
            info["recurrent_sample_dtype"] = str(t0.dtype)
    if hasattr(cache, "key_cache"):
        kc = cache.key_cache
        info["kv_style"] = "key_cache_list"
        info["kv_non_none"] = [i for i, t in enumerate(kc) if isinstance(t, torch.Tensor) and t.numel() > 0]
        if info["kv_non_none"]:
            t0 = kc[info["kv_non_none"][0]]
            info["kv_sample_shape"] = list(t0.shape)
            info["kv_sample_dtype"] = str(t0.dtype)
    elif hasattr(cache, "layers"):
        info["kv_style"] = "layers_list"
        info["layers_len"] = len(cache.layers)
        kv_layers = []
        rec_layers = []
        conv_layers = []
        for i, lyr in enumerate(cache.layers):
            k = getattr(lyr, "keys", None)
            if isinstance(k, torch.Tensor) and k.numel() > 0:
                kv_layers.append(i)
            rs_dict = getattr(lyr, "recurrent_states", None)
            if isinstance(rs_dict, dict) and isinstance(rs_dict.get(0), torch.Tensor):
                rec_layers.append(i)
            cs_dict = getattr(lyr, "conv_states", None)
            if isinstance(cs_dict, dict) and isinstance(cs_dict.get(0), torch.Tensor):
                conv_layers.append(i)
        info["kv_non_none"] = kv_layers
        info["recurrent_non_none"] = rec_layers
        info["conv_non_none"] = conv_layers
        if kv_layers:
            k0 = cache.layers[kv_layers[0]].keys
            info["kv_sample_shape"] = list(k0.shape)
            info["kv_sample_dtype"] = str(k0.dtype)
        if rec_layers:
            r0 = cache.layers[rec_layers[0]].recurrent_states[0]
            info["recurrent_sample_shape"] = list(r0.shape)
            info["recurrent_sample_dtype"] = str(r0.dtype)
        if conv_layers:
            c0 = cache.layers[conv_layers[0]].conv_states[0]
            info["conv_sample_shape"] = list(c0.shape)
            info["conv_sample_dtype"] = str(c0.dtype)
    if hasattr(cache, "get_seq_length"):
        try:
            info["seq_length"] = int(cache.get_seq_length())
        except Exception as exc:
            info["seq_length_err"] = str(exc)
    return info


def get_cache_seq_len(cache: Any) -> int:
    if cache is None:
        return 0
    if hasattr(cache, "key_cache"):
        for t in cache.key_cache:
            if isinstance(t, torch.Tensor) and t.numel() > 0:
                return int(t.shape[-2])
    if hasattr(cache, "layers"):
        for lyr in cache.layers:
            k = getattr(lyr, "keys", None)
            if isinstance(k, torch.Tensor) and k.numel() > 0:
                return int(k.shape[-2])
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return 0


def snapshot_cache(
    cache: Any,
    saved_pos: int,
    *,
    fmt: str = "q8_0",
    hybrid_fp16_early_layers: int = 6,
    offload_cpu: bool = False,
) -> CacheSnapshot:
    """Capture O(1) recurrent/conv states of a Hybrid Transformer-SSM cache.

    Supports:
      - fmt="exact" / "fp32": lossless clone (0.0 diff oracle)
      - fmt="fp16": FP16 pack of recurrent_states + conv_states
      - fmt="q8_0": Q8_0 pack of recurrent_states + FP16 pack of conv_states
      - fmt="hybrid_q8": first `hybrid_fp16_early_layers` active GDN layers in FP16,
                         remaining GDN layers in Q8_0; conv_states in FP16.
    """
    t0 = time.perf_counter()
    snap = CacheSnapshot(saved_pos=saved_pos, fmt=fmt)
    total_bytes = 0

    # 1. Recurrent states (Gated DeltaNet S_t)
    rec_list = getattr(cache, "recurrent_states", None)
    if rec_list is not None:
        gdn_seen = 0
        for idx, tensor in enumerate(rec_list):
            if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
                continue
            if fmt == "hybrid_q8":
                layer_fmt = "fp16" if gdn_seen < hybrid_fp16_early_layers else "q8_0"
            else:
                layer_fmt = fmt
            p = pack_state_tensor(tensor, layer_fmt, offload_cpu=offload_cpu)
            snap.recurrent_snaps[idx] = p
            total_bytes += p["bytes"]
            gdn_seen += 1

    # 2. Conv states (4-tap causal conv shift register — always FP16 under q8_0/hybrid_q8,
    # matching llb_minsky_reg.h!)
    conv_list = getattr(cache, "conv_states", None)
    if conv_list is not None:
        conv_fmt = "exact" if fmt in ("exact", "fp32") else "fp16"
        for idx, tensor in enumerate(conv_list):
            if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
                continue
            p = pack_state_tensor(tensor, conv_fmt, offload_cpu=offload_cpu)
            snap.conv_snaps[idx] = p
            total_bytes += p["bytes"]

    # Also support transformers v5 layer-object caches (LinearAttentionCacheLayerMixin
    # stores dict[int, Tensor] in lyr.recurrent_states / lyr.conv_states!)
    layers = getattr(cache, "layers", None)
    if layers is not None and rec_list is None:
        gdn_seen = 0
        for idx, lyr in enumerate(layers):
            rs_dict = getattr(lyr, "recurrent_states", None)
            if isinstance(rs_dict, dict):
                rs = rs_dict.get(0)
            else:
                rs = getattr(lyr, "recurrent_state", None)
            if isinstance(rs, torch.Tensor) and rs.numel() > 0:
                layer_fmt = ("fp16" if gdn_seen < hybrid_fp16_early_layers else "q8_0") if fmt == "hybrid_q8" else fmt
                p = pack_state_tensor(rs, layer_fmt, offload_cpu=offload_cpu)
                snap.recurrent_snaps[idx] = p
                total_bytes += p["bytes"]
                gdn_seen += 1

            cs_dict = getattr(lyr, "conv_states", None)
            if isinstance(cs_dict, dict):
                cs = cs_dict.get(0)
            else:
                cs = getattr(lyr, "conv_state", None)
            if isinstance(cs, torch.Tensor) and cs.numel() > 0:
                conv_fmt = "exact" if fmt in ("exact", "fp32") else "fp16"
                p = pack_state_tensor(cs, conv_fmt, offload_cpu=offload_cpu)
                snap.conv_snaps[idx] = p
                total_bytes += p["bytes"]

    if hasattr(cache, "_seen_tokens"):
        snap.extra_meta["_seen_tokens"] = int(cache._seen_tokens)

    snap.total_bytes = total_bytes
    snap.pack_ms = (time.perf_counter() - t0) * 1000.0
    return snap


def restore_cache(cache: Any, snap: CacheSnapshot, device: torch.device) -> float:
    """In-place O(1) KV suffix truncation + recurrent/conv snapshot restore.

    Returns unpack/restore latency in milliseconds.
    """
    t0 = time.perf_counter()
    pos = snap.saved_pos

    # 1. Suffix-only KV cache truncation (RoPE-exact by Prop. 1)
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for idx in range(len(cache.key_cache)):
            k = cache.key_cache[idx]
            v = cache.value_cache[idx]
            if isinstance(k, torch.Tensor) and k.numel() > 0 and k.shape[-2] > pos:
                cache.key_cache[idx] = k[..., :pos, :].contiguous()
            if isinstance(v, torch.Tensor) and v.numel() > 0 and v.shape[-2] > pos:
                cache.value_cache[idx] = v[..., :pos, :].contiguous()
    elif hasattr(cache, "layers"):
        for lyr in cache.layers:
            k = getattr(lyr, "keys", None)
            v = getattr(lyr, "values", None)
            if isinstance(k, torch.Tensor) and k.numel() > 0 and k.shape[-2] > pos:
                lyr.keys = k[..., :pos, :].contiguous()
            if isinstance(v, torch.Tensor) and v.numel() > 0 and v.shape[-2] > pos:
                lyr.values = v[..., :pos, :].contiguous()

    # 2. Restore recurrent states
    rec_list = getattr(cache, "recurrent_states", None)
    if rec_list is not None:
        for idx, packed in snap.recurrent_snaps.items():
            rec_list[idx] = unpack_state_tensor(packed, device=device)
    elif hasattr(cache, "layers"):
        for idx, packed in snap.recurrent_snaps.items():
            lyr = cache.layers[idx]
            unpacked = unpack_state_tensor(packed, device=device)
            rs_dict = getattr(lyr, "recurrent_states", None)
            if isinstance(rs_dict, dict):
                rs_dict[0] = unpacked
                if hasattr(lyr, "has_previous_state") and isinstance(lyr.has_previous_state, dict):
                    lyr.has_previous_state[0] = True
            else:
                lyr.recurrent_state = unpacked

    # 3. Restore conv states
    conv_list = getattr(cache, "conv_states", None)
    if conv_list is not None:
        for idx, packed in snap.conv_snaps.items():
            conv_list[idx] = unpack_state_tensor(packed, device=device)
    elif hasattr(cache, "layers"):
        for idx, packed in snap.conv_snaps.items():
            lyr = cache.layers[idx]
            unpacked = unpack_state_tensor(packed, device=device)
            cs_dict = getattr(lyr, "conv_states", None)
            if isinstance(cs_dict, dict):
                cs_dict[0] = unpacked
                if hasattr(lyr, "has_previous_state") and isinstance(lyr.has_previous_state, dict):
                    lyr.has_previous_state[0] = True
            else:
                lyr.conv_state = unpacked

    if "_seen_tokens" in snap.extra_meta and hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = snap.extra_meta["_seen_tokens"]

    return (time.perf_counter() - t0) * 1000.0


def feed_tokens_to_cache(
    model: Any,
    token_ids: list[int],
    past_key_values: Any,
    start_pos: int,
    device: torch.device,
    *,
    step_by_step: bool = False,
) -> tuple[torch.Tensor, Any]:
    """Feed `token_ids` starting at `start_pos` into `model`, returning (last_logits[V], cache).

    If `step_by_step=True`, feeds 1 token at a time (guaranteed exact even if a model's
    causal_conv1d fast path expects M=1 updates on an already-warm cache).
    """
    assert len(token_ids) > 0
    if not step_by_step or past_key_values is None or len(token_ids) == 1:
        inp = torch.tensor([token_ids], dtype=torch.long, device=device)
        cache_pos = torch.arange(start_pos, start_pos + len(token_ids), dtype=torch.long, device=device)
        pos_ids = cache_pos.unsqueeze(0)
        call_kw: dict[str, Any] = {
            "input_ids": inp,
            "past_key_values": past_key_values,
            "cache_position": cache_pos,
            "position_ids": pos_ids,
            "use_cache": True,
        }
        # Avoid materializing full [B, T, 248320] logits tensor on long prefills when supported
        try:
            out = model(**call_kw, logits_to_keep=1)
        except TypeError:
            out = model(**call_kw)
        return out.logits[0, -1, :], out.past_key_values

    cur_cache = past_key_values
    last_logits = None
    for off, tid in enumerate(token_ids):
        inp = torch.tensor([[tid]], dtype=torch.long, device=device)
        pos = start_pos + off
        cache_pos = torch.tensor([pos], dtype=torch.long, device=device)
        pos_ids = cache_pos.unsqueeze(0)
        out = model(
            input_ids=inp,
            past_key_values=cur_cache,
            cache_position=cache_pos,
            position_ids=pos_ids,
            use_cache=True,
        )
        cur_cache = out.past_key_values
        last_logits = out.logits[0, -1, :]
    assert last_logits is not None
    return last_logits, cur_cache


@dataclass
class RolloutResult:
    segments: list[CausalSegment]
    final_active_text: str
    full_transcript: str
    peak_kv: int
    final_kv: int
    total_generated: int
    op_counts: dict[str, int]
    regs: list[int]
    truncated: bool
    push_ms_total: float
    pop_ms_total: float
    wall_s: float


@torch.no_grad()
def run_minsky_rollout(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 1024,
    temperature: float = 0.0,
    top_p: float = 1.0,
    snap_fmt: str = "q8_0",
    hybrid_fp16_early_layers: int = 6,
    step_by_step_inject: bool = True,
    eos_token_ids: set[int] | None = None,
    max_ops: int = 512,
    working_kv_cap: int = 8192,
    task_env: dict[str, Any] | None = None,
) -> RolloutResult:
    """Execute a live stateful Minsky rollout on `model`, recording exact CausalSegments.

    Every PUSH/POP/COMMIT/LOAD/REG op mutates the live GPU cache and 32-register VM in-place
    while `SegmentTreeRecorder` emits causally exact segments for Segment-Tree GRPO.
    """
    t_wall0 = time.perf_counter()
    device = next(model.parameters()).device
    if eos_token_ids is None:
        eos = getattr(tokenizer, "eos_token_id", None)
        eos_token_ids = {eos} if isinstance(eos, int) else (set(eos) if eos else set())

    vm = MinskyVM()
    rec = SegmentTreeRecorder(prompt_ids)
    snap_stack: list[CacheSnapshot] = []
    push_ms_total = 0.0
    pop_ms_total = 0.0
    truncated = False

    # Initial prompt prefill
    last_logits, cache = feed_tokens_to_cache(
        model, prompt_ids, None, start_pos=0, device=device, step_by_step=False
    )

    # Rolling buffer of recently generated token IDs since last op/injection (for fast tag parse)
    recent_gen_ids: list[int] = []
    full_log_parts: list[str] = []
    ops_executed = 0

    for step in range(max_new_tokens):
        if len(rec.active_ids) >= working_kv_cap:
            truncated = True
            break

        # Sample next token & record exact rollout log-prob under live state!
        logits_f32 = last_logits.float()
        log_probs = F.log_softmax(logits_f32, dim=-1)
        if temperature <= 0.0:
            next_id = int(torch.argmax(log_probs).item())
        else:
            scaled = logits_f32 / temperature
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
                probs = F.softmax(sorted_logits, dim=-1)
                sampled = int(torch.multinomial(probs, num_samples=1).item())
                next_id = int(sorted_idx[sampled].item())
            else:
                probs = F.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

        tok_lp = float(log_probs[next_id].item())
        cur_pos = len(rec.active_ids)
        rec.append_generated([next_id], [tok_lp])
        recent_gen_ids.append(next_id)

        if next_id in eos_token_ids:
            full_log_parts.append(tokenizer.decode(recent_gen_ids, skip_special_tokens=False))
            break

        # Advance live cache by 1 token
        last_logits, cache = feed_tokens_to_cache(
            model, [next_id], cache, start_pos=cur_pos, device=device, step_by_step=False
        )

        # Frame budget tracking (DECJZ hard wrap-up safety)
        if vm.frames:
            vm.frames[-1].tokens_used += 1
            vm.regs[0] = max(0, vm.frames[-1].budget - vm.frames[-1].tokens_used)

        # Check if recent generated text completes a Minsky op or tool call
        recent_txt = tokenizer.decode(recent_gen_ids, skip_special_tokens=False)
        parsed = None
        if (
            "/>" in recent_txt
            or "</minsky_pop>" in recent_txt
            or "</minsky_reg>" in recent_txt
            or "</tool_call>" in recent_txt
        ):
            parsed = parse_trailing_op(recent_txt)

        if parsed is not None and ops_executed < max_ops:
            op = parsed["op"]
            _env = task_env or {}
            # Offline single-turn tool benchmarks (e.g. BFCL AST) have no live tool backend;
            # let <tool_call> stay in normal generated text instead of injecting a fake error!
            if op == "tool_call":
                if not (callable(_env.get("tool_executor")) or _env.get("tool_responses") or _env.get("tool_seq_obs")):
                    parsed = None
            # Manifest-gate <read_file>: ignore completely when task has no attached files!
            elif op == "read_file" and not _env.get("files"):
                parsed = None
        if parsed is not None and ops_executed < max_ops:
            ops_executed += 1
            op = parsed["op"]
            full_log_parts.append(recent_txt)
            recent_gen_ids = []

            if op == "push":
                saved_pos = len(rec.active_ids)
                if vm.depth < vm.max_depth:
                    snap = snapshot_cache(
                        cache,
                        saved_pos=saved_pos,
                        fmt=snap_fmt,
                        hybrid_fp16_early_layers=hybrid_fp16_early_layers,
                    )
                    push_ms_total += snap.pack_ms
                    snap_stack.append(snap)
                    vm.push(saved_pos=saved_pos, budget=parsed["budget"])
                else:
                    vm.op_counts["syntax_err"] += 1

            elif op == "pop":
                if vm.depth > 0 and snap_stack:
                    depth_before = vm.depth
                    snap = snap_stack.pop()
                    summary = parsed["summary"]
                    next_handle = len(vm.spills) + 1
                    ret_str = format_ret_tag(next_handle, summary)
                    ret_ids = tokenizer.encode(ret_str, add_special_tokens=False)
                    evicted_ids = rec.on_pop(snap.saved_pos, depth_before, ret_ids)
                    evicted_text = tokenizer.decode(evicted_ids, skip_special_tokens=False)
                    vm.pop(
                        evicted_ids,
                        evicted_text,
                        summary,
                        rollback_regs=bool(parsed.get("rollback_regs", False)),
                    )
                    pop_ms_total += restore_cache(cache, snap, device=device)
                    # Feed compact return tag into restored cache at saved_pos!
                    last_logits, cache = feed_tokens_to_cache(
                        model,
                        ret_ids,
                        cache,
                        start_pos=snap.saved_pos,
                        device=device,
                        step_by_step=step_by_step_inject,
                    )
                    full_log_parts.append(ret_str)
                else:
                    vm.op_counts["syntax_err"] += 1

            elif op == "commit":
                if vm.depth > 0 and snap_stack:
                    snap_stack.pop()
                    vm.commit()
                else:
                    vm.op_counts["syntax_err"] += 1

            elif op == "load":
                h = parsed["handle"]
                status, entry = vm.load_spill(h, block_duplicate=True)
                if status == "ok" and entry is not None:
                    # Nest a frame before injecting recalled trace so caller can POP it cleanly!
                    if vm.depth < vm.max_depth:
                        saved_pos = len(rec.active_ids)
                        snap = snapshot_cache(
                            cache,
                            saved_pos=saved_pos,
                            fmt=snap_fmt,
                            hybrid_fp16_early_layers=hybrid_fp16_early_layers,
                        )
                        push_ms_total += snap.pack_ms
                        snap_stack.append(snap)
                        vm.push(saved_pos=saved_pos, budget=512)
                    rec_str = format_recalled_tag(h, entry.text)
                elif status == "already_loaded":
                    rec_str = f"\n<minsky_err>already_loaded:{h}</minsky_err>\n"
                else:
                    rec_str = f"\n<minsky_err>invalid_handle:{h}</minsky_err>\n"
                rec_ids = tokenizer.encode(rec_str, add_special_tokens=False)
                # Respect KV cap before injecting spill
                if len(rec.active_ids) + len(rec_ids) < working_kv_cap:
                    start_p = len(rec.active_ids)
                    rec.append_injected(rec_ids)
                    last_logits, cache = feed_tokens_to_cache(
                        model,
                        rec_ids,
                        cache,
                        start_pos=start_p,
                        device=device,
                        step_by_step=step_by_step_inject,
                    )
                    full_log_parts.append(rec_str)
                else:
                    truncated = True
                    break

            elif op == "read_file":
                vm.op_counts["read_file"] += 1
                fname = parsed["name"]
                req_page = int(parsed.get("page", 1))
                files_map = (task_env or {}).get("files", {})
                page_chars = int((task_env or {}).get("page_chars", DEFAULT_PAGE_CHARS))
                if fname in files_map:
                    page_txt, cur_p, tot_p = slice_file_page(str(files_map[fname]), page=req_page, page_chars=page_chars)
                    if 1 <= cur_p <= tot_p and page_txt != "":
                        inj_str = format_file_content_tag(fname, page_txt, page=cur_p, total_pages=tot_p)
                    else:
                        vm.op_counts["syntax_err"] += 1
                        inj_str = f"\n<minsky_err>page_out_of_range:{fname}:{req_page}/{tot_p}</minsky_err>\n"
                else:
                    vm.op_counts["syntax_err"] += 1
                    inj_str = f'\n<minsky_err>file_not_found:{fname}</minsky_err>\n'
                inj_ids = tokenizer.encode(inj_str, add_special_tokens=False)
                if len(rec.active_ids) + len(inj_ids) < working_kv_cap:
                    start_p = len(rec.active_ids)
                    rec.append_injected(inj_ids)
                    last_logits, cache = feed_tokens_to_cache(
                        model,
                        inj_ids,
                        cache,
                        start_pos=start_p,
                        device=device,
                        step_by_step=step_by_step_inject,
                    )
                    full_log_parts.append(inj_str)
                else:
                    truncated = True
                    break

            elif op == "tool_call":
                vm.op_counts["tool_call"] += 1
                raw_payload = parsed["payload"]
                tool_fn = (task_env or {}).get("tool_executor")
                tool_table = (task_env or {}).get("tool_responses", {})
                obs_text = None
                if callable(tool_fn):
                    obs_text = str(tool_fn(raw_payload))
                elif isinstance(tool_table, dict) and tool_table:
                    # Match exact JSON key or sequential tool index fallback
                    obs_text = tool_table.get(raw_payload)
                    if obs_text is None:
                        seq_obs = (task_env or {}).get("tool_seq_obs", [])
                        idx = vm.op_counts["tool_call"] - 1
                        if 0 <= idx < len(seq_obs):
                            obs_text = str(seq_obs[idx])
                if obs_text is None:
                    obs_text = '{"error": "unknown_tool_or_args"}'
                inj_str = format_tool_obs_tag(obs_text)
                inj_ids = tokenizer.encode(inj_str, add_special_tokens=False)
                if len(rec.active_ids) + len(inj_ids) < working_kv_cap:
                    start_p = len(rec.active_ids)
                    rec.append_injected(inj_ids)
                    last_logits, cache = feed_tokens_to_cache(
                        model,
                        inj_ids,
                        cache,
                        start_pos=start_p,
                        device=device,
                        step_by_step=step_by_step_inject,
                    )
                    full_log_parts.append(inj_str)
                else:
                    truncated = True
                    break

            elif op in ("reg", "reg_batch"):
                try:
                    if op == "reg":
                        val, z_flag = vm.exec_reg(parsed["reg_op"], parsed["r"], parsed["v"], parsed["r2"])
                        val_str = format_reg_val_tag(parsed["r"], val, z_flag)
                    else:
                        batch_res = vm.exec_reg_batch(parsed["expr"])
                        val_str = format_reg_batch_val_tag(batch_res)
                except Exception as exc:
                    vm.op_counts["syntax_err"] += 1
                    val_str = f"\n<minsky_err>{type(exc).__name__}</minsky_err>\n"
                val_ids = tokenizer.encode(val_str, add_special_tokens=False)
                if len(rec.active_ids) + len(val_ids) < working_kv_cap:
                    start_p = len(rec.active_ids)
                    rec.append_injected(val_ids)
                    last_logits, cache = feed_tokens_to_cache(
                        model,
                        val_ids,
                        cache,
                        start_pos=start_p,
                        device=device,
                        step_by_step=step_by_step_inject,
                    )
                    full_log_parts.append(val_str)
                else:
                    truncated = True
                    break

        # DECJZ hard-budget wrap-up nudge if active frame exhausted its budget
        elif vm.frames and vm.frames[-1].tokens_used == vm.frames[-1].budget:
            nudge = "\n<minsky_budget_zero/>\n"
            nudge_ids = tokenizer.encode(nudge, add_special_tokens=False)
            if len(rec.active_ids) + len(nudge_ids) < working_kv_cap:
                full_log_parts.append(recent_txt)
                recent_gen_ids = []
                start_p = len(rec.active_ids)
                rec.append_injected(nudge_ids)
                last_logits, cache = feed_tokens_to_cache(
                    model,
                    nudge_ids,
                    cache,
                    start_pos=start_p,
                    device=device,
                    step_by_step=step_by_step_inject,
                )
                full_log_parts.append(nudge)
    else:
        truncated = True

    if recent_gen_ids:
        full_log_parts.append(tokenizer.decode(recent_gen_ids, skip_special_tokens=False))

    segments = rec.finalize()
    final_active_text = tokenizer.decode(rec.active_ids[len(prompt_ids) :], skip_special_tokens=True)
    return RolloutResult(
        segments=segments,
        final_active_text=final_active_text,
        full_transcript="".join(full_log_parts),
        peak_kv=rec.peak_kv,
        final_kv=len(rec.active_ids),
        total_generated=rec.total_generated_tokens,
        op_counts=dict(vm.op_counts),
        regs=list(vm.regs),
        truncated=truncated,
        push_ms_total=push_ms_total,
        pop_ms_total=pop_ms_total,
        wall_s=time.perf_counter() - t_wall0,
    )


def compute_segment_logprobs(
    model: Any,
    segment: CausalSegment,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a standard causal forward pass on one CausalSegment.

    Returns (model_token_logprobs[M], rollout_token_logprobs[M], token_positions[M])
    restricted strictly to indices where `segment.loss_mask[i] == 1`.
    Indexes masked positions in BF16 BEFORE casting to FP32 so long segments
    (e.g. 2K-token `<file_content>` reads) never materialize a 2+ GiB FP32 vocab tensor.
    """
    mask = torch.tensor(segment.loss_mask[1:], dtype=torch.bool, device=device)
    rollout_lps = torch.tensor(segment.rollout_logprobs[1:], dtype=torch.float32, device=device)
    positions = torch.nonzero(mask, as_tuple=False).squeeze(-1) + 1
    if not mask.any():
        empty = torch.empty(0, dtype=torch.float32, device=device)
        return empty, empty, positions

    ids = torch.tensor([segment.token_ids], dtype=torch.long, device=device)
    out = model(input_ids=ids, use_cache=False)
    # logits[:, t, :] predicts token_ids[t + 1]; slice mask BEFORE .float()
    logits_m = out.logits[0, :-1, :][mask].float()
    targets_m = ids[0, 1:][mask]
    log_probs_m = F.log_softmax(logits_m, dim=-1)
    gathered_m = log_probs_m.gather(dim=-1, index=targets_m.unsqueeze(-1)).squeeze(-1)
    return gathered_m, rollout_lps[mask], positions
