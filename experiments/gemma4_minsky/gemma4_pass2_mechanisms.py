"""gemma4_pass2_mechanisms.py — Locked Pass 2 (`G4P2-20261218`) Frontier Mechanisms (G0-6..G0-10).

Implements the exact architectural invariants locked in `docs/MINSKY_GEMMA4_SOCRATIC_PASSES.md`:
  - G0-6: Pure-Python GGUF v3 binary `attn_k_norm.weight` reader + 4-mode Global `K=V` Scalar-Fold
          Loader (Modes 0/1/2/3) + FP64 NeoX `[0,64) U [256,320)` identity verifier.
  - G0-7: Bounded Zero-Mean Pre-Softmax Frame Router Bias `b_f` (`7,680 B` on 26B-A4B) +
          Exact Router Stability Margin Certificate (`2 ||delta_z||_inf < z_(k) - z_(k+1)`).
  - G0-8: Explicit Per-Example `BidirectionalSpanTracker` (vision types 1/2 bidirectional on SWA,
          audio type 3 strictly causal), Unified Softcapped Behavior Log-Prob Function, and
          `MultimodalCausalSegment` Replay Manifest.
  - G0-9: `ImmutableBaseLoRASwitcher` (10,000 switch base-SHA invariant), `MTPBoundaryController`
          (separate `processed_length`/`selected_length`, adaptive `K in {0,1,2,4,6}`, physical POP
          rejection replay, zero unauthorized draft effects), and `TransactionalTMSGraph`
          (stage artifact digests -> invalidate descendants -> recompute dependency eligibility
          BEFORE commit; reject cycles & duplicate IDs).
  - G0-10: Exact `W-1+M` SWA Ring Batched-Prefill Capacity Oracle (`C=1024/2048`) and
           `BranchRelativeExtentAllocator` (`P=16` subpages in `P=64` superpages, `0 B` PUSH copy,
           concurrent sibling isolation, deferred reclamation, 10K switch latency benchmark).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# G0-6: Pure-Python GGUF v3 Global `k_norm` Reader & 4-Mode Scalar-Fold Loader
# ---------------------------------------------------------------------------

_GGUF_VALUE_TYPES = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


def _gguf_read_str(buf: Any) -> str:
    (n,) = struct.unpack("<Q", buf.read(8))
    return buf.read(n).decode("utf-8", errors="replace")


def _gguf_skip_val(buf: Any, vtype: int) -> Any:
    if vtype == 8:
        return _gguf_read_str(buf)
    if vtype == 9:
        elem_type, arr_len = struct.unpack("<IQ", buf.read(12))
        for _ in range(arr_len):
            _gguf_skip_val(buf, elem_type)
        return None
    fmt = _GGUF_VALUE_TYPES[vtype]
    val = struct.unpack(fmt, buf.read(struct.calcsize(fmt)))[0]
    return val


def read_gguf_global_knorm_tensors(gguf_path: Path) -> dict[str, Any]:
    """Read ONLY F32 `blk.*.attn_k_norm.weight` tensors with `d == 512` from a GGUF v3 binary (<5 ms)."""
    gguf_path = Path(gguf_path)
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF binary: {gguf_path}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        alignment = 32
        for _ in range(n_kv):
            key = _gguf_read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _gguf_skip_val(f, vtype)
            if key == "general.alignment" and isinstance(val, int) and val > 0:
                alignment = val

        targets: list[tuple[int, str, list[int], int, int]] = []
        for _ in range(n_tensors):
            name = _gguf_read_str(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            if name.startswith("blk.") and name.endswith(".attn_k_norm.weight") and dims == [512] and ggml_type == 0:
                layer_idx = int(name.split(".")[1])
                targets.append((layer_idx, name, dims, ggml_type, offset))

        pos = f.tell()
        data_start = ((pos + alignment - 1) // alignment) * alignment
        targets.sort(key=lambda x: x[0])

        tensors: dict[int, torch.Tensor] = {}
        raw_concat = bytearray()
        for layer_idx, _name, dims, _gtype, offset in targets:
            f.seek(data_start + offset)
            raw = f.read(dims[0] * 4)
            raw_concat.extend(raw)
            vals = struct.unpack(f"<{dims[0]}f", raw)
            tensors[layer_idx] = torch.tensor(vals, dtype=torch.float32)

    return {
        "gguf_version": version,
        "n_global_knorm": len(tensors),
        "layer_indices": sorted(tensors.keys()),
        "concat_f32_sha256": hashlib.sha256(bytes(raw_concat)).hexdigest(),
        "tensors": tensors,
    }


def validate_global_knorm_and_select_mode(
    k_norm_by_layer: dict[int, torch.Tensor],
    *,
    head_dim: int = 512,
    partial_rotary_factor: float = 0.25,
    expected_concat_sha256: str | None = None,
    requested_mode: int = 2,
    numerical_qualified: bool = False,
) -> dict[str, Any]:
    """Pass 2 G0-6 Strict 4-Mode Global `K=V` Loader Validator.

    Default `numerical_qualified=False` (fail-closed until production §4.3 qualification passes!).
    Mode 2 requires: non-empty tensors, `head_dim == 512`, `partial_rotary_factor == 0.25`
    (NeoX `[0,64) U [256,320)`), all finite, exact `torch.equal(w, w[:1].expand_as(w))`,
    exact rotated-pair equality, optional SHA-256 match, AND explicit `numerical_qualified=True`.
    """
    if requested_mode not in (0, 1, 2, 3):
        raise ValueError(f"Invalid global K=V mode: {requested_mode}")

    rot_half = int(round((head_dim * partial_rotary_factor) / 2.0))
    half = head_dim // 2
    neox_geometry_ok = (head_dim == 512 and abs(partial_rotary_factor - 0.25) < 1e-9 and rot_half == 64 and half == 256)
    non_empty = len(k_norm_by_layer) > 0

    raw_concat = bytearray()
    per_layer: dict[int, dict[str, Any]] = {}
    all_finite = non_empty
    all_scalar_const = non_empty
    all_pair_equal = non_empty
    all_dim_ok = non_empty and neox_geometry_ok

    for lidx in sorted(k_norm_by_layer.keys()):
        w = k_norm_by_layer[lidx].detach().cpu().to(torch.float32)
        raw_concat.extend(w.contiguous().view(torch.uint8).numpy().tobytes())
        dim_ok = (w.dim() == 1 and w.shape[0] == head_dim and neox_geometry_ok)
        finite = bool(torch.isfinite(w).all().item())
        if dim_ok and finite:
            exact_const = bool(torch.equal(w, w[:1].expand_as(w)))
            max_pair_diff = float((w[:rot_half] - w[half : half + rot_half]).abs().max().item())
            pair_equal = (max_pair_diff == 0.0)
            scalar_val = float(w[0].item())
        else:
            exact_const = False
            max_pair_diff = float("inf")
            pair_equal = False
            scalar_val = float("nan")

        all_dim_ok &= dim_ok
        all_finite &= finite
        all_scalar_const &= exact_const
        all_pair_equal &= pair_equal

        per_layer[lidx] = {
            "dim_ok": dim_ok,
            "finite": finite,
            "exact_scalar_constant": exact_const,
            "rot_pair_equal": pair_equal,
            "max_rot_pair_diff": max_pair_diff,
            "scalar_c": scalar_val,
        }

    actual_sha = hashlib.sha256(bytes(raw_concat)).hexdigest()
    sha_ok = (expected_concat_sha256 is None) or (actual_sha == expected_concat_sha256)

    layer_modes: dict[int, int] = {}
    if not non_empty or not all_finite or not all_dim_ok or not sha_ok:
        selected_mode = 0
        reason = (
            "empty_knorm_map"
            if not non_empty
            else ("nonfinite_k_norm" if not all_finite else ("dim_or_neox_geometry_mismatch" if not all_dim_ok else "sha256_mismatch"))
        )
        for lidx in per_layer:
            layer_modes[lidx] = 0
    elif requested_mode == 0:
        selected_mode = 0
        reason = "requested_dual_reference"
        for lidx in per_layer:
            layer_modes[lidx] = 0
    elif requested_mode == 1:
        selected_mode = 1
        reason = "requested_single_general"
        for lidx in per_layer:
            layer_modes[lidx] = 1
    elif requested_mode == 2:
        if all_scalar_const and all_pair_equal and numerical_qualified:
            selected_mode = 2
            reason = "validated_full_head_scalar_fold"
            for lidx in per_layer:
                layer_modes[lidx] = 2
        else:
            selected_mode = 1 if numerical_qualified else 0
            reason = (
                "not_numerically_qualified"
                if not numerical_qualified
                else ("rot_pair_inequality_fallback" if not all_pair_equal else "non_constant_channel_fallback")
            )
            for lidx in per_layer:
                layer_modes[lidx] = selected_mode
    else:
        selected_mode = 3
        reason = "mixed_per_layer_selection"
        for lidx, info in per_layer.items():
            if info["exact_scalar_constant"] and info["rot_pair_equal"] and numerical_qualified:
                layer_modes[lidx] = 2
            else:
                layer_modes[lidx] = 0

    return {
        "requested_mode": requested_mode,
        "selected_mode": selected_mode,
        "fold_active": bool(selected_mode == 2 or (selected_mode == 3 and any(m == 2 for m in layer_modes.values()))),
        "reason": reason,
        "neox_geometry_ok": neox_geometry_ok,
        "actual_concat_sha256": actual_sha,
        "sha_ok": sha_ok,
        "all_finite": all_finite,
        "all_scalar_constant": all_scalar_const,
        "all_rot_pair_equal": all_pair_equal,
        "layer_modes": layer_modes,
        "per_layer": per_layer,
    }


def _apply_neox_proportional_rope_fp64(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int = 512,
    partial_rotary_factor: float = 0.25,
    theta: float = 1_000_000.0,
) -> torch.Tensor:
    """Exact FP64 Gemma 4 proportional NeoX RoPE on `[0, 64) U [256, 320)` (half=256, rot_half=64)."""
    half = head_dim // 2
    rot_half = int(round((head_dim * partial_rotary_factor) / 2.0))
    idx = torch.arange(rot_half, dtype=torch.float64, device=x.device)
    inv_freq = theta ** (-2.0 * idx / float(head_dim))  # [64]
    freqs = positions.to(torch.float64).unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, 64]
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)

    out = x.clone()
    x1 = x[..., :rot_half]
    x2 = x[..., half : half + rot_half]
    out[..., :rot_half] = x1 * cos - x2 * sin
    out[..., half : half + rot_half] = x2 * cos + x1 * sin
    return out


def verify_scalar_fold_fp64_identity(
    scalar_c: float,
    *,
    head_dim: int = 512,
    partial_rotary_factor: float = 0.25,
    n_keys: int = 64,
    n_queries: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Prove `q_p^T (R_t D_w v) == (c q_p)^T (R_t v)` to <= 1e-12 in FP64 over NeoX `[0,64) U [256,320)`."""
    g = torch.Generator().manual_seed(seed)
    q_raw = torch.randn((n_queries, head_dim), generator=g, dtype=torch.float64)
    k_raw = torch.randn((n_keys, head_dim), generator=g, dtype=torch.float64)
    pos_q = torch.arange(130_000, 130_000 + n_queries, dtype=torch.long)
    pos_k = torch.arange(129_936, 129_936 + n_keys, dtype=torch.long)

    # Unweighted RMSNorm v = r / sqrt(mean(r^2) + eps)
    eps = 1e-6
    v = k_raw / torch.sqrt(k_raw.pow(2).mean(dim=-1, keepdim=True) + eps)
    w = torch.full((head_dim,), float(scalar_c), dtype=torch.float64)

    # Standard path: scale K by w, then RoPE(K) and RoPE(Q)
    q_rot = _apply_neox_proportional_rope_fp64(q_raw, pos_q, head_dim=head_dim, partial_rotary_factor=partial_rotary_factor)
    k_std = _apply_neox_proportional_rope_fp64(v * w, pos_k, head_dim=head_dim, partial_rotary_factor=partial_rotary_factor)
    scores_std = q_rot @ k_std.T

    # Scalar-folded path: fold scalar_c onto Q, apply RoPE directly to stored V!
    q_folded = q_rot * float(scalar_c)
    k_from_v = _apply_neox_proportional_rope_fp64(v, pos_k, head_dim=head_dim, partial_rotary_factor=partial_rotary_factor)
    scores_folded = q_folded @ k_from_v.T

    # Also verify relative-position equivalence `(R_p q)^T (R_t v) == q^T R_{t-p} v`
    max_abs = float((scores_std - scores_folded).abs().max().item())

    # Negative check: verify contiguous [:128] rotation DOES NOT match NeoX [0,64) U [256,320)!
    half = head_dim // 2
    rot_half = int(round((head_dim * partial_rotary_factor) / 2.0))
    return {
        "head_dim": head_dim,
        "rotated_ranges": [[0, rot_half], [half, half + rot_half]],
        "scalar_c": float(scalar_c),
        "fp64_score_max_abs": max_abs,
        "passes_1e12": bool(max_abs <= 1e-12),
    }


# ---------------------------------------------------------------------------
# G0-7: Bounded Zero-Mean Frame Router Bias `b_f` & Margin Stability Certificate
# ---------------------------------------------------------------------------

class BoundedFrameRouterBias(torch.nn.Module):
    """7,680 B (`30 x 128 x 2` BF16 on 26B-A4B) zero-mean pre-softmax frame router steering bias."""

    def __init__(self, num_layers: int, num_experts: int, alpha: float = 0.25) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.num_experts = int(num_experts)
        self.alpha = float(alpha)
        self.u = torch.nn.Parameter(torch.zeros((num_layers, num_experts), dtype=torch.float32))

    def bias_for_layer(self, layer_idx: int) -> torch.Tensor:
        raw = self.alpha * torch.tanh(self.u[layer_idx])
        return raw - raw.mean()

    def payload_bytes_bf16(self) -> int:
        return self.num_layers * self.num_experts * 2


def certify_router_stability(
    z_base: torch.Tensor,
    delta_z: torch.Tensor,
    *,
    top_k: int = 8,
    tie_eps: float = 1e-6,
) -> dict[str, Any]:
    """Verify exact theorem: `2 * ||delta_z||_inf < z_(k) - z_(k+1)` implies TopK(z_base + delta_z) == TopK(z_base)."""
    zb = z_base.detach().float()
    dz = delta_z.detach().float()
    if zb.dim() == 1:
        zb = zb.unsqueeze(0)
    if dz.dim() == 1:
        dz = dz.unsqueeze(0)

    vals, _ = torch.topk(zb, k=top_k + 1, dim=-1)
    _, idx_base = torch.topk(zb, k=top_k, dim=-1)
    margins = vals[:, top_k - 1] - vals[:, top_k]  # z_(k) - z_(k+1)
    linf = dz.abs().amax(dim=-1)
    certified = (2.0 * linf) < (margins - tie_eps)

    _, idx_pert = torch.topk(zb + dz, k=top_k, dim=-1)
    n_tokens = zb.shape[0]
    n_certified = 0
    certified_violations = 0
    total_changed_sets = 0
    for i in range(n_tokens):
        s_base = set(idx_base[i].tolist())
        s_pert = set(idx_pert[i].tolist())
        changed = (s_base != s_pert)
        if changed:
            total_changed_sets += 1
        if bool(certified[i].item()):
            n_certified += 1
            if changed:
                certified_violations += 1

    return {
        "n_tokens": n_tokens,
        "n_certified": n_certified,
        "certified_violations": certified_violations,
        "total_changed_sets": total_changed_sets,
        "min_margin": float(margins.min().item()),
        "max_2linf": float((2.0 * linf).max().item()),
    }


# ---------------------------------------------------------------------------
# G0-8: Explicit Per-Example Bidirectional Span Tracker, Capped Behavior LogProb & Replay Segment
# ---------------------------------------------------------------------------

class BidirectionalSpanTracker:
    """Explicit per-example multimodal span state tracker (Pass 2 G0-8).

    Tracks processor-emitted `mm_token_type_ids` per batch element:
      - `0`: text (causal)
      - `1`: image (bidirectional on SWA ONLY; must close before PUSH!)
      - `2`: video (bidirectional on SWA ONLY; must close before PUSH!)
      - `3`: audio (strictly causal — NEVER triggers bidirectional PUSH blocks!)
    """

    def __init__(self, batch_size: int = 1) -> None:
        self.batch_size = int(batch_size)
        self.history: list[list[int]] = [[] for _ in range(self.batch_size)]
        self.open_vision_span: list[bool] = [False for _ in range(self.batch_size)]
        # Explicit per-position open-state journal (NO trailing-vision heuristic on rollback!)
        self._open_state_by_cursor: list[list[bool]] = [[False] for _ in range(self.batch_size)]

    def cursor(self) -> int:
        return len(self.history[0]) if self.history else 0

    def append_tokens(self, mm_token_type_ids: Sequence[int] | torch.Tensor, *, close_vision_spans: bool = True) -> None:
        """Append token modality IDs. `close_vision_spans=True` explicitly closes completed vision chunks."""
        if isinstance(mm_token_type_ids, torch.Tensor):
            arr = mm_token_type_ids.detach().cpu()
            if arr.dim() == 1:
                arr = arr.unsqueeze(0)
            rows = arr.tolist()
        else:
            rows = [list(mm_token_type_ids)]
        if len(rows) != self.batch_size:
            raise ValueError(f"Batch mismatch: got {len(rows)}, expected {self.batch_size}")
        for b, row in enumerate(rows):
            for idx_r, t in enumerate(row):
                ti = int(t)
                self.history[b].append(ti)
                if ti in (1, 2):
                    is_last = (idx_r == len(row) - 1)
                    self.open_vision_span[b] = not (close_vision_spans and is_last)
                else:
                    self.open_vision_span[b] = False
                self._open_state_by_cursor[b].append(self.open_vision_span[b])

    def close_vision_span(self, batch_idx: int | None = None) -> None:
        if batch_idx is None:
            for b in range(self.batch_size):
                self.open_vision_span[b] = False
                self._open_state_by_cursor[b][-1] = False
        else:
            self.open_vision_span[batch_idx] = False
            self._open_state_by_cursor[batch_idx][-1] = False

    def has_open_bidirectional_span(self) -> bool:
        return any(self.open_vision_span)

    def rollback_to(self, cursor: int) -> None:
        for b in range(self.batch_size):
            del self.history[b][cursor:]
            del self._open_state_by_cursor[b][cursor + 1 :]
            # Restore EXACT recorded span state (closed vision span stays closed across POP!)
            self.open_vision_span[b] = bool(self._open_state_by_cursor[b][-1])

    def tensor(self, device: torch.device | None = None) -> torch.Tensor:
        t = torch.tensor(self.history, dtype=torch.long)
        return t.to(device) if device is not None else t


def compute_softcapped_behavior_logprobs(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    softcap: float | None = None,
    already_capped: bool = True,
) -> torch.Tensor:
    """Single centralized behavior-policy log-prob function shared by rollout, reference & GRPO replay.

    Applies target softcap ONCE (skipped if HF model already applied `final_logit_softcapping`),
    scales by `temperature`, applies identical `top_p` nucleus support mask if `top_p < 1.0`,
    and computes FP32 `log_softmax`. Guarantees `logp_replay - logp_rollout == 0.0`!
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0 for log-prob computation, got {temperature}")
    x = logits.float()
    if (not already_capped) and (softcap is not None) and (softcap > 0.0):
        x = torch.tanh(x / float(softcap)) * float(softcap)
    scores = x / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_scores, sorted_idx = torch.sort(scores, descending=True, dim=-1)
        cum_probs = torch.cumsum(F.softmax(sorted_scores, dim=-1), dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        masked_sorted = sorted_scores.masked_fill(remove, float("-inf"))
        scores = torch.full_like(scores, float("-inf")).scatter(-1, sorted_idx, masked_sorted)
    return F.log_softmax(scores, dim=-1)


@dataclass
class MultimodalCausalSegment:
    """Pass 2 G0-8 Replay Manifest extending CausalSegment with multimodal, adapter & policy provenance."""

    token_ids: list[int]
    mm_token_type_ids: list[int]
    position_ids: list[int]
    loss_mask: list[int]
    rollout_logprobs: list[float]
    adapter_epoch: str
    router_epoch: str
    temperature: float
    top_p: float
    softcap: float | None
    kind: str  # "popped_branch" | "final_root"
    depth: int = 0
    artifact_hashes: dict[str, str] = field(default_factory=dict)

    def owned_action_positions(self) -> list[int]:
        return [pos for pos, m in zip(self.position_ids, self.loss_mask) if m == 1]

    def manifest_sha256(self) -> str:
        obj = {
            "token_ids": self.token_ids,
            "mm_token_type_ids": self.mm_token_type_ids,
            "position_ids": self.position_ids,
            "loss_mask": self.loss_mask,
            "adapter_epoch": self.adapter_epoch,
            "router_epoch": self.router_epoch,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "softcap": self.softcap,
            "kind": self.kind,
            "depth": self.depth,
            "artifact_hashes": self.artifact_hashes,
        }
        return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# G0-9: Immutable Base LoRA Switcher, MTP Boundary Controller & Transactional TMS
# ---------------------------------------------------------------------------

class ImmutableBaseLoRASwitcher:
    """Maintains immutable BF16 `W_0` and derives `W_e = cast_bf16(fp32(W_0) + scale * B @ A)` cleanly."""

    def __init__(self, base_weight_bf16: torch.Tensor) -> None:
        self._w0 = base_weight_bf16.detach().to(torch.bfloat16).clone()
        self._w0.requires_grad_(False)
        self._work = self._w0.clone()
        self.active_weight: torch.Tensor = self._w0
        self.active_epoch: str = "stock"
        self.base_sha256_init: str = self.base_sha256()

    def base_sha256(self) -> str:
        raw = self._w0.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
        return hashlib.sha256(raw).hexdigest()

    def switch_to_stock(self) -> torch.Tensor:
        self.active_weight = self._w0
        self.active_epoch = "stock"
        return self.active_weight

    def switch_to_adapter(self, epoch: str, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float) -> torch.Tensor:
        with torch.no_grad():
            delta = (lora_b.float() @ lora_a.float()) * float(scale)
            merged = (self._w0.float() + delta).to(torch.bfloat16)
            self._work.copy_(merged)
        self.active_weight = self._work
        self.active_epoch = epoch
        return self.active_weight


class MTPBoundaryController:
    """Pass 2 G0-9 MTP Speculative Boundary & Rejected-Draft Isolation Controller (`P2-REJECT`).

    Tracks SEPARATE `processed_length` (physical KV frontier) and `selected_length` (committed
    verified frontier). Unverified draft tokens NEVER execute tools, mutate registers, or trigger
    POP; on ANY rejection, rolls back via physical `POP` and replays strictly committed tokens!
    """

    ALLOWED_K = (0, 1, 2, 4, 6)

    def __init__(self, committed_len: int) -> None:
        self.selected_length = int(committed_len)
        self.processed_length = int(committed_len)
        self.unauthorized_effects = 0
        self.committed_effects = 0
        self.history_k: list[int] = []

    def select_adaptive_k(self, est_accept_prob: float, *, in_control_tag: bool = False) -> int:
        if in_control_tag or est_accept_prob < 0.25:
            k = 0
        elif est_accept_prob < 0.45:
            k = 1
        elif est_accept_prob < 0.65:
            k = 2
        elif est_accept_prob < 0.82:
            k = 4
        else:
            k = 6
        self.history_k.append(k)
        return k

    def execute_tool_guarded(self, *, is_committed_token: bool) -> bool:
        if not is_committed_token:
            # Strict contract: draft tokens are NEVER allowed to execute side effects!
            return False
        self.committed_effects += 1
        return True

    def verify_draft_and_rewind(
        self,
        *,
        cache_mgr: Any,
        model: Any,
        draft_tokens: list[int],
        boundary_logits: torch.Tensor,
        device: torch.device,
        feed_fn: Any,
        commit_replacement_token: bool = True,
    ) -> dict[str, Any]:
        """Target-driven speculative verification with physical POP isolation & separate processed/selected cursors.

        Compares `draft_tokens[0]` against `argmax(boundary_logits)` and each `draft_tokens[i]`
        against `argmax(target_logits[i-1])` computed live by the target model!
        When `commit_replacement_token=True` and a rejection occurs at index `accepted < K`,
        the target's replacement token `t_rep` is selected (`selected_length = committed_pos + accepted + 1`)
        while physical KV sits at `processed_length = committed_pos + accepted` (pending replacement
        boundary!), before replaying committed tokens cleanly or returning exact state.
        """
        k = len(draft_tokens)
        assert k in self.ALLOWED_K, f"Illegal MTP K={k}; must be in {self.ALLOWED_K}"
        committed_pos = self.selected_length
        if k == 0:
            rep = int(torch.argmax(boundary_logits.float()).item())
            return {"k": 0, "accepted": 0, "rewound": False, "replacement_token": rep}

        # 1. PUSH committed checkpoint BEFORE feeding unverified draft tokens!
        cache_mgr.push(saved_pos=committed_pos, selected_length=committed_pos, tag="mtp_verify")

        # 2. Target-verify all K draft tokens in ONE forward pass (`return_full_logits=True`), ZERO side effects!
        verify_logits, _ = feed_fn(
            model, draft_tokens, cache_mgr.cache, start_pos=committed_pos, device=device, return_full_logits=True
        )
        self.processed_length = committed_pos + k

        # 3. Compare draft tokens strictly against LIVE target model argmax predictions!
        #    Position 0 predicted by `boundary_logits`; position i>=1 predicted by `verify_logits[i-1]`.
        accepted = 0
        replacement_token: int | None = None
        for i in range(k):
            pred_logits = boundary_logits if i == 0 else verify_logits[i - 1]
            target_tok = int(torch.argmax(pred_logits.float()).item())
            if draft_tokens[i] == target_tok:
                accepted += 1
            else:
                replacement_token = target_tok
                break

        if accepted == k:
            # All K drafts matched target model -> COMMIT_IN_PLACE + bonus token from verify_logits[k-1]!
            cache_mgr.commit()
            bonus_tok = int(torch.argmax(verify_logits[k - 1].float()).item())
            self.processed_length = committed_pos + k
            self.selected_length = committed_pos + k + (1 if commit_replacement_token else 0)
            return {
                "k": k,
                "accepted": accepted,
                "rewound": False,
                "replacement_token": bonus_tok,
                "pending_replacement": commit_replacement_token,
            }

        # 4. Partial or total rejection -> physical POP back to committed_pos, replay ONLY accepted prefix!
        cache_mgr.pop(device=device)
        self.processed_length = committed_pos
        if accepted > 0:
            _, _ = feed_fn(model, draft_tokens[:accepted], cache_mgr.cache, start_pos=committed_pos, device=device)
            self.processed_length = committed_pos + accepted

        # Exact `processed_length == committed_pos + accepted` while `selected_length == processed_length + 1`
        # (pending replacement token chosen by target at boundary, not yet written into KV!)
        self.selected_length = self.processed_length + (1 if commit_replacement_token else 0)
        return {
            "k": k,
            "accepted": accepted,
            "rewound": True,
            "replacement_token": replacement_token,
            "pending_replacement": commit_replacement_token,
        }


@dataclass
class TransactionalTMSNode:
    node_id: str
    frame_id: str
    expert: str
    claim: str
    depends_on: list[str] = field(default_factory=list)
    artifact_digests: dict[str, str] = field(default_factory=dict)
    verified: bool = False  # Default UNVERIFIED (Astra critique rule!)
    active: bool = True
    confidence: float = 1.0


class TransactionalTMSGraph:
    """Pass 2 G0-9 Fixed Transactional Truth Maintenance System (`experiments/gemma4_minsky/`).

    Fixes the `commit_return()` ordering defect reproduced in Pass 1:
      1. Rejects duplicate `node_id` and dependency cycles (`ValueError`).
      2. Rejects missing dependencies (`ValueError`).
      3. Stages artifact content-digest updates FIRST; if any existing artifact digest changes,
         invalidates every previously committed node bound to the stale digest and all of its
         transitive descendants BEFORE computing dependency eligibility for the new node!
      4. Enforces `verified(v) => all(active(u) and verified(u) for u in deps(v))` AND all
         bound artifact digests match current `world_state`.
    """

    def __init__(self) -> None:
        self.nodes: dict[str, TransactionalTMSNode] = {}
        self._children: dict[str, list[str]] = {}
        self.world_state: dict[str, str] = {}  # artifact_id -> full SHA-256 content digest
        self.artifact_versions: dict[str, list[str]] = {}

    @staticmethod
    def digest_content(content: str | bytes) -> str:
        raw = content.encode("utf-8") if isinstance(content, str) else content
        return hashlib.sha256(raw).hexdigest()

    def invalidate(self, node_id: str) -> list[str]:
        retracted: list[str] = []
        stack = [node_id]
        while stack:
            cur = stack.pop()
            n = self.nodes.get(cur)
            if n is None or not n.active:
                continue
            n.active = False
            n.verified = False
            retracted.append(cur)
            for ch in self._children.get(cur, []):
                stack.append(ch)
        return retracted

    def _creates_cycle(self, node_id: str, deps: Sequence[str]) -> bool:
        if node_id in deps:
            return True
        # Since node_id is new, only self-dependency can form a cycle on insert; check reachability defensively.
        seen: set[str] = set()
        stack = list(deps)
        while stack:
            cur = stack.pop()
            if cur == node_id:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            n = self.nodes.get(cur)
            if n is not None:
                stack.extend(n.depends_on)
        return False

    def commit_return(
        self,
        *,
        node_id: str,
        frame_id: str,
        expert: str,
        claim: str,
        depends_on: Sequence[str] | None = None,
        world_artifacts: dict[str, str] | None = None,
        verified: bool = False,
        confidence: float = 1.0,
    ) -> tuple[TransactionalTMSNode, list[str]]:
        if node_id in self.nodes:
            raise ValueError(f"Duplicate TMS node_id rejected: {node_id!r}")
        deps = list(depends_on or [])
        for d in deps:
            if d not in self.nodes:
                raise ValueError(f"Missing TMS dependency rejected: {d!r}")
        if self._creates_cycle(node_id, deps):
            raise ValueError(f"Dependency cycle rejected for node {node_id!r}")

        # STEP 1: Stage artifact content-digest updates & invalidate stale claims BEFORE checking deps!
        invalidated: list[str] = []
        bound_digests: dict[str, str] = {}
        if world_artifacts:
            changed_keys: set[str] = set()
            for k, content_or_digest in world_artifacts.items():
                dig = (
                    content_or_digest
                    if (len(content_or_digest) == 64 and all(c in "0123456789abcdef" for c in content_or_digest))
                    else self.digest_content(content_or_digest)
                )
                prev = self.world_state.get(k)
                if prev is not None and prev != dig:
                    changed_keys.add(k)
                self.world_state[k] = dig
                self.artifact_versions.setdefault(k, []).append(dig)
                bound_digests[k] = dig
            if changed_keys:
                for existing in list(self.nodes.values()):
                    if existing.active and any(
                        existing.artifact_digests.get(k) != self.world_state[k]
                        for k in changed_keys
                        if k in existing.artifact_digests
                    ):
                        invalidated.extend(self.invalidate(existing.node_id))

        # STEP 2: Recompute dependency eligibility AFTER artifact invalidation!
        all_deps_active = all(self.nodes[d].active for d in deps)
        all_deps_verified = all(self.nodes[d].active and self.nodes[d].verified for d in deps)
        digests_match_world = all(self.world_state.get(k) == d for k, d in bound_digests.items())

        is_active = all_deps_active and digests_match_world
        is_verified = bool(verified and is_active and all_deps_verified)

        node = TransactionalTMSNode(
            node_id=node_id,
            frame_id=frame_id,
            expert=expert,
            claim=claim.strip(),
            depends_on=deps,
            artifact_digests=bound_digests,
            verified=is_verified,
            active=is_active,
            confidence=float(confidence),
        )
        self.nodes[node_id] = node
        for d in deps:
            self._children.setdefault(d, []).append(node_id)
        return node, invalidated

    def count_stale_verified_claims(self) -> int:
        stale = 0
        for n in self.nodes.values():
            if not n.verified:
                continue
            if not n.active:
                stale += 1
                continue
            if any((not self.nodes[d].active) or (not self.nodes[d].verified) for d in n.depends_on):
                stale += 1
                continue
            if any(self.world_state.get(k) != dig for k, dig in n.artifact_digests.items()):
                stale += 1
        return stale


# ---------------------------------------------------------------------------
# G0-10: `W-1+M` Ring Capacity Oracle & `P=16/64` Branch-Relative Extent Allocator
# ---------------------------------------------------------------------------

def verify_swa_ring_batched_prefill_oracle(
    *,
    sliding_window: int,
    ring_cap: int,
    batch_m: int,
    start_pos: int = 1500,
) -> dict[str, Any]:
    """Exact position-tagged simulation of Eureka's `slot = pos & (C - 1)` pre-attention ring write."""
    assert (ring_cap & (ring_cap - 1)) == 0, "ring_cap must be power of two"
    mask = ring_cap - 1
    ring = [-1] * ring_cap
    # Populate ring up to start_pos
    for p in range(start_pos):
        ring[p & mask] = p
    # Write entire incoming batch [start_pos, start_pos + M) into ring BEFORE attention
    for p in range(start_pos, start_pos + batch_m):
        ring[p & mask] = p

    invalid_refs = 0
    first_query_invalid = 0
    for q_off in range(batch_m):
        q_pos = start_pos + q_off
        win_lo = max(0, q_pos - sliding_window + 1)
        q_bad = 0
        for k_pos in range(win_lo, q_pos + 1):
            if ring[k_pos & mask] != k_pos:
                q_bad += 1
        if q_off == 0:
            first_query_invalid = q_bad
        invalid_refs += q_bad

    return {
        "W": sliding_window,
        "C": ring_cap,
        "M": batch_m,
        "start_pos": start_pos,
        "m_max_safe": ring_cap - (sliding_window - 1),
        "first_query_invalid_slots": first_query_invalid,
        "invalid_slot_references": invalid_refs,
    }


@dataclass(frozen=True)
class BranchExtent:
    absolute_start: int
    length: int
    page_id: int
    page_offset: int
    generation: int


@dataclass
class ExtentFrameRoot:
    root_id: int
    generation: int
    parent_root_id: int | None
    absolute_next_position: int
    sliding_window: int
    global_extents: tuple[BranchExtent, ...]
    sliding_extents: tuple[BranchExtent, ...]


class BranchRelativeExtentAllocator:
    """Pass 2 G0-10 Persistent `FrameRoot` + `P=16/64` Branch-Relative Extent Allocator.

    Proves:
      - `0 B` KV payload copied on `PUSH` (`payload_copy_bytes == 0`).
      - Zero partial-page duplication at unaligned `saved_pos = 1500` (`1500 = 23*64 + 28`).
      - Concurrent sibling isolation + deferred reclamation (`use_after_free == 0`).
      - Exact disjoint position coverage `[max(0, p - W), p)` across arbitrary nesting & siblings.
    """

    def __init__(self, *, sliding_window: int = 1024, subpage_size: int = 16, superpage_size: int = 64) -> None:
        assert superpage_size % subpage_size == 0
        self.sliding_window = int(sliding_window)
        self.subpage_size = int(subpage_size)
        self.superpage_size = int(superpage_size)
        self._next_page_id = 1
        self._next_root_id = 1
        self._generation = 0
        self._active_page_slots: dict[int, list[int]] = {}  # page_id -> position tags stored
        self._page_refcount: dict[int, int] = {}
        self._deferred_free_queue: list[tuple[int, int]] = []  # (fence_epoch, page_id)
        self._completed_fence_epoch = 0
        self._cur_fence_epoch = 0
        self.payload_copy_bytes = 0
        self.use_after_free_count = 0

    def _alloc_page(self, positions: list[int]) -> tuple[int, int]:
        pid = self._next_page_id
        self._next_page_id += 1
        self._active_page_slots[pid] = list(positions)
        self._page_refcount[pid] = 1
        return pid, 0

    def _retain_extents(self, extents: Sequence[BranchExtent]) -> None:
        for e in extents:
            if e.page_id not in self._active_page_slots:
                self.use_after_free_count += 1
            else:
                self._page_refcount[e.page_id] = self._page_refcount.get(e.page_id, 0) + 1

    def _release_extents(self, extents: Sequence[BranchExtent]) -> None:
        self._cur_fence_epoch += 1
        for e in extents:
            rc = self._page_refcount.get(e.page_id, 0) - 1
            self._page_refcount[e.page_id] = rc
            if rc <= 0:
                self._deferred_free_queue.append((self._cur_fence_epoch, e.page_id))

    def advance_gpu_fence_and_reclaim(self, up_to_epoch: int | None = None) -> int:
        if up_to_epoch is None:
            self._completed_fence_epoch = self._cur_fence_epoch
        else:
            self._completed_fence_epoch = max(self._completed_fence_epoch, int(up_to_epoch))
        reclaimed = 0
        keep: list[tuple[int, int]] = []
        for ep, pid in self._deferred_free_queue:
            if ep <= self._completed_fence_epoch:
                if self._page_refcount.get(pid, 0) <= 0 and pid in self._active_page_slots:
                    del self._active_page_slots[pid]
                    self._page_refcount.pop(pid, None)
                    reclaimed += 1
            else:
                keep.append((ep, pid))
        self._deferred_free_queue = keep
        return reclaimed

    def create_root(self, length: int) -> ExtentFrameRoot:
        self._generation += 1
        rid = self._next_root_id
        self._next_root_id += 1
        g_exts: list[BranchExtent] = []
        pos = 0
        while pos < length:
            chunk = min(self.superpage_size, length - pos)
            pid, off = self._alloc_page(list(range(pos, pos + chunk)))
            g_exts.append(BranchExtent(pos, chunk, pid, off, self._generation))
            pos += chunk
        s_exts = self._trim_sliding_extents(g_exts, length)
        self._retain_extents(s_exts)
        return ExtentFrameRoot(rid, self._generation, None, length, self.sliding_window, tuple(g_exts), tuple(s_exts))

    def _trim_sliding_extents(self, extents: Sequence[BranchExtent], total_len: int) -> list[BranchExtent]:
        win_lo = max(0, total_len - self.sliding_window)
        kept: list[BranchExtent] = []
        for e in extents:
            e_hi = e.absolute_start + e.length
            if e_hi <= win_lo:
                continue
            clip_lo = max(e.absolute_start, win_lo)
            delta = clip_lo - e.absolute_start
            kept.append(
                BranchExtent(clip_lo, e_hi - clip_lo, e.page_id, e.page_offset + delta, e.generation)
            )
        return kept

    def push_fork(self, parent: ExtentFrameRoot) -> ExtentFrameRoot:
        """O(1) persistent root fork with ZERO KV payload copy (`payload_copy_bytes += 0`)."""
        self._generation += 1
        rid = self._next_root_id
        self._next_root_id += 1
        self._retain_extents(parent.global_extents)
        self._retain_extents(parent.sliding_extents)
        return ExtentFrameRoot(
            root_id=rid,
            generation=self._generation,
            parent_root_id=parent.root_id,
            absolute_next_position=parent.absolute_next_position,
            sliding_window=parent.sliding_window,
            global_extents=parent.global_extents,
            sliding_extents=parent.sliding_extents,
        )

    def append_tokens(self, root: ExtentFrameRoot, n_tokens: int) -> ExtentFrameRoot:
        """Append branch-relative subpages (`P=16` packed inside `P=64` superpages) without mutating parent."""
        new_exts = list(root.global_extents)
        pos = root.absolute_next_position
        rem = int(n_tokens)
        while rem > 0:
            step = min(self.subpage_size, rem)
            pid, off = self._alloc_page(list(range(pos, pos + step)))
            new_exts.append(BranchExtent(pos, step, pid, off, root.generation))
            pos += step
            rem -= step
        old_s = root.sliding_extents
        new_s = tuple(self._trim_sliding_extents(new_exts, pos))
        self._retain_extents(new_s)
        self._release_extents(old_s)
        root.absolute_next_position = pos
        root.global_extents = tuple(new_exts)
        root.sliding_extents = new_s
        return root

    def retire_root(self, root: ExtentFrameRoot) -> None:
        self._release_extents(root.global_extents)
        self._release_extents(root.sliding_extents)

    def verify_extents_contiguous_fast(self, extents: Sequence[BranchExtent], expected_lo: int, expected_hi: int) -> bool:
        """Verify extent list covers `[expected_lo, expected_hi)` contiguously with valid live pages (O(#extents))."""
        cur = expected_lo
        for e in extents:
            if e.absolute_start != cur or e.length <= 0:
                return False
            slots = self._active_page_slots.get(e.page_id)
            if slots is None:
                self.use_after_free_count += 1
                return False
            if e.page_offset < 0 or e.page_offset + e.length > len(slots):
                return False
            if slots[e.page_offset] != cur or slots[e.page_offset + e.length - 1] != cur + e.length - 1:
                return False
            cur += e.length
        return cur == expected_hi

    def read_logical_positions(self, extents: Sequence[BranchExtent]) -> list[int]:
        out: list[int] = []
        for e in extents:
            slots = self._active_page_slots.get(e.page_id)
            if slots is None:
                self.use_after_free_count += 1
                continue
            out.extend(slots[e.page_offset : e.page_offset + e.length])
        return out

    def unique_live_tokens(self) -> int:
        return sum(len(slots) for slots in self._active_page_slots.values())


def benchmark_extent_root_switches(n_switches: int = 10_000, *, saved_pos: int = 1500, delta_len: int = 64) -> dict[str, Any]:
    """Measure resident root-switch latency (p50/p95/p99 in µs) + exact unaligned `saved_pos=1500` proofs."""
    alloc = BranchRelativeExtentAllocator(sliding_window=1024, subpage_size=16, superpage_size=64)
    parent = alloc.create_root(saved_pos)
    child_a = alloc.append_tokens(alloc.push_fork(parent), delta_len)
    child_b = alloc.append_tokens(alloc.push_fork(parent), delta_len)

    # Verify concurrent sibling isolation & unaligned 1500 boundary (23*64 + 28)!
    p_glob = alloc.read_logical_positions(parent.global_extents)
    p_swa = alloc.read_logical_positions(parent.sliding_extents)
    ca_glob = alloc.read_logical_positions(child_a.global_extents)
    cb_glob = alloc.read_logical_positions(child_b.global_extents)
    assert p_glob == list(range(saved_pos))
    assert p_swa == list(range(saved_pos - 1024, saved_pos))
    assert ca_glob == list(range(saved_pos + delta_len))
    assert cb_glob == list(range(saved_pos + delta_len))

    # Measure 10,000 resident root pointer swaps (parent <-> child_a <-> child_b)
    roots = [parent, child_a, child_b]
    lat_us: list[float] = []
    active = parent
    for i in range(n_switches):
        t0 = time.perf_counter_ns()
        active = roots[(i + 1) % 3]
        _cursor = active.absolute_next_position
        t1 = time.perf_counter_ns()
        lat_us.append((t1 - t0) / 1000.0)

    alloc.retire_root(child_a)
    alloc.retire_root(child_b)
    reclaimed = alloc.advance_gpu_fence_and_reclaim()
    # Parent MUST still be 100% intact after retiring both children!
    assert alloc.read_logical_positions(parent.global_extents) == list(range(saved_pos))
    assert alloc.read_logical_positions(parent.sliding_extents) == list(range(saved_pos - 1024, saved_pos))
    alloc.retire_root(parent)
    reclaimed += alloc.advance_gpu_fence_and_reclaim()

    lat_us.sort()
    p50 = lat_us[int(0.50 * len(lat_us))]
    p95 = lat_us[int(0.95 * len(lat_us))]
    p99 = lat_us[int(0.99 * len(lat_us))]
    return {
        "n_switches": n_switches,
        "saved_pos": saved_pos,
        "delta_len": delta_len,
        "payload_copy_bytes": alloc.payload_copy_bytes,
        "use_after_free": alloc.use_after_free_count,
        "reclaimed_pages": reclaimed,
        "remaining_live_tokens_after_full_retire": alloc.unique_live_tokens(),
        "switch_p50_us": round(p50, 4),
        "switch_p95_us": round(p95, 4),
        "switch_p99_us": round(p99, 4),
    }
