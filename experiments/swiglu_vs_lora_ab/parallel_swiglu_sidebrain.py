"""parallel_swiglu_sidebrain.py — Universal, Architecture-Agnostic Parallel Residual SwiGLU Side-Brain.

Attaches cleanly onto ANY decoder model's residual stream (`x <- x + scale * B(silu(G(rms(x))) * A(rms(x)))`)
without touching internal Attention, Gated DeltaNet, Mamba, or FFN weights!

Key properties:
  - 100% Architecture-Agnostic: discovers decoder layer list automatically (Qwen3.5 VLM/text, Qwen3, Llama, Gemma).
  - Exact Step-0 Identity: `B` is zero-initialized, so untrained side-brain produces bit-exact base logits.
  - True Private Nonlinear Capacity: adds `r` private SwiGLU key-value neurons per layer (`32 * r` total on 32L).
  - Dual-Slot Composable: supports Slot 1 (Domain Side-Brain) + Slot 2 (Personal/Session Overlay) simultaneously!
  - Cold Read-Only NVMe Streaming: single `.safetensors` pack loaded directly into pre-allocated GPU slot
    with optional `posix_fadvise(POSIX_FADV_DONTNEED)` page-cache eviction (`0 B` SSD writes).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


def discover_decoder_layers(model: nn.Module) -> tuple[nn.ModuleList, int]:
    """Find the decoder `layers` ModuleList and hidden size `d_model` across HF architectures."""
    candidates = [
        ("model", "language_model", "layers"),
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("transformer", "h"),
        ("layers",),
    ]
    for path in candidates:
        cur: Any = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and isinstance(cur, (nn.ModuleList, list)) and len(cur) > 0:
            # Determine hidden size from config (handling multimodal text_config cleanly!)
            cfg = getattr(model, "config", None)
            d_model = None
            for obj in (getattr(cfg, "text_config", None), cfg):
                if obj is not None:
                    for key in ("hidden_size", "n_embd", "d_model"):
                        val = getattr(obj, key, None)
                        if isinstance(val, int) and val > 0:
                            d_model = val
                            break
                if d_model:
                    break
            if d_model is None:
                # Fallback: inspect first layer norm weight
                for p in cur[0].parameters():
                    if p.ndim == 1 and p.numel() >= 64:
                        d_model = int(p.numel())
                        break
            assert d_model is not None, "Could not infer hidden_size d_model"
            return cur, int(d_model)
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


class SwiGLULayerBlock(nn.Module):
    """Single-layer RMSNorm-preconditioned parallel SwiGLU residual block:
        delta = scale * B(silu(G(rms(x))) * A(rms(x)))
    """

    def __init__(self, d_model: int, width_r: int, *, scale: float = 1.0, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.d_model = d_model
        self.width_r = width_r
        self.scale = float(scale)
        self.rms_weight = nn.Parameter(torch.ones(d_model, dtype=dtype))
        self.w_gate = nn.Linear(d_model, width_r, bias=False, dtype=dtype)
        self.w_up = nn.Linear(d_model, width_r, bias=False, dtype=dtype)
        self.w_down = nn.Linear(width_r, d_model, bias=False, dtype=dtype)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.ones_(self.rms_weight)
        # Kaiming init for fresh nonlinear key detectors (A, G); exact ZERO for B (step-0 identity!)
        nn.init.kaiming_uniform_(self.w_gate.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_up.weight, a=math.sqrt(5))
        nn.init.zeros_(self.w_down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Lightweight RMSNorm keeps incoming residual scale uniform across all layers 0..L-1.
        # Compute in `x.dtype` (BF16 tensor cores!) while keeping master parameters in FP32 during training
        # so small AdamW updates never underflow 7-bit BF16 mantissa ULP!
        comp_dtype = x.dtype
        x_f32 = x.float()
        rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = (x_f32 * rms).to(comp_dtype) * self.rms_weight.to(comp_dtype)
        w_g = self.w_gate.weight.to(comp_dtype)
        w_u = self.w_up.weight.to(comp_dtype)
        w_d = self.w_down.weight.to(comp_dtype)
        h = F.silu(F.linear(xn, w_g)) * F.linear(xn, w_u)
        out = F.linear(h, w_d)
        if self.scale != 1.0:
            out = out * self.scale
        return out


class ParallelSwiGLUSideBrain(nn.Module):
    """Full-model parallel residual SwiGLU side-brain attached via non-invasive layer hooks."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        width_r: int,
        *,
        scale: float = 1.0,
        dtype: torch.dtype = torch.bfloat16,
        name: str = "sidebrain",
    ):
        super().__init__()
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.width_r = int(width_r)
        self.scale = float(scale)
        self.name = name
        self.enabled = True
        self.blocks = nn.ModuleList(
            [SwiGLULayerBlock(d_model, width_r, scale=scale, dtype=dtype) for _ in range(n_layers)]
        )
        self._handles: list[Any] = []

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def attach(self, model: nn.Module) -> "ParallelSwiGLUSideBrain":
        """Register forward hooks adding `block(x_out)` directly onto each decoder layer's residual output."""
        self.detach()
        layers, d_model = discover_decoder_layers(model)
        assert len(layers) == self.n_layers, f"Layer mismatch: {len(layers)} vs {self.n_layers}"
        assert d_model == self.d_model, f"d_model mismatch: {d_model} vs {self.d_model}"

        for idx, layer in enumerate(layers):
            blk = self.blocks[idx]

            def _make_hook(block: SwiGLULayerBlock):
                def _hook(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                    if not self.enabled:
                        return output
                    if isinstance(output, tuple):
                        h = output[0]
                        delta = block(h)
                        return (h + delta,) + output[1:]
                    return output + block(output)

                return _hook

            self._handles.append(layer.register_forward_hook(_make_hook(blk)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def save_pack(self, out_dir: Path, *, dtype: torch.dtype = torch.bfloat16) -> float:
        """Save read-only safetensors pack + JSON manifest; returns file size in MB."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: (v.detach().to(dtype=dtype, device="cpu") if v.is_floating_point() else v.detach().cpu()) for k, v in self.state_dict().items()}
        sf = out_dir / "sidebrain_model.safetensors"
        save_file(sd, str(sf))
        cfg = {
            "format": "minsky_parallel_swiglu_v1",
            "name": self.name,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "width_r": self.width_r,
            "scale": self.scale,
            "dtype": str(dtype).replace("torch.", ""),
            "num_parameters": self.num_parameters(),
        }
        (out_dir / "sidebrain_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return round(sf.stat().st_size / 1e6, 2)

    @classmethod
    def from_pack(cls, pack_dir: Path, *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.bfloat16) -> "ParallelSwiGLUSideBrain":
        pack_dir = Path(pack_dir)
        cfg = json.loads((pack_dir / "sidebrain_config.json").read_text(encoding="utf-8"))
        sb = cls(
            n_layers=cfg["n_layers"],
            d_model=cfg["d_model"],
            width_r=cfg["width_r"],
            scale=cfg.get("scale", 1.0),
            dtype=dtype,
            name=cfg.get("name", "sidebrain"),
        ).to(device)
        sb.load_pack_inplace(pack_dir, evict_page_cache=False)
        return sb

    def load_pack_inplace(self, pack_dir: Path, *, evict_page_cache: bool = True) -> dict[str, Any]:
        """Stream safetensors read-only from NVMe directly into pre-allocated GPU slot (0 B SSD writes!)."""
        sf = Path(pack_dir) / "sidebrain_model.safetensors"
        nbytes = sf.stat().st_size
        if evict_page_cache and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            fd = os.open(str(sf), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, nbytes, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        dev = next(self.parameters()).device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        st = load_file(str(sf), device="cpu")
        with torch.no_grad():
            own = self.state_dict()
            for k, v in st.items():
                own[k].copy_(v, non_blocking=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ms = (time.perf_counter() - t0) * 1000.0
        gb_s = (nbytes / 1e9) / max(1e-6, ms / 1000.0)
        return {"nbytes": nbytes, "load_ms": round(ms, 2), "gb_s": round(gb_s, 2), "evicted": evict_page_cache}


def build_param_groups_for_sidebrain(sb: ParallelSwiGLUSideBrain, lr: float, *, b_lr_mult: float = 2.0) -> list[dict[str, Any]]:
    """Give zero-initialized `w_down` (B) a clean `b_lr_mult` warm step so nonlinear keys wake quickly on small datasets."""
    b_params, other_params = [], []
    for n, p in sb.named_parameters():
        if not p.requires_grad:
            continue
        if "w_down" in n:
            b_params.append(p)
        else:
            other_params.append(p)
    return [
        {"params": other_params, "lr": lr, "weight_decay": 0.01},
        {"params": b_params, "lr": lr * b_lr_mult, "weight_decay": 0.01},
    ]
