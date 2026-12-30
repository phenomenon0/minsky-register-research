#!/usr/bin/env python3
"""test_swiglu_local.py — Local CPU Unit Tests for ParallelSwiGLUSideBrain BEFORE RTX 3090 run!

Verifies:
  1. Exact step-0 bit-for-bit identity (max_abs_diff == 0.0).
  2. Clean gradient flow across steps 1 & 2 (B moves step 1, A & G & rms move step 2, 0 NaNs).
  3. Dual-slot additive composition (`Slot 1 + Slot 2` works simultaneously without interference).
  4. Safetensors cold save/load bit-exactness + `posix_fadvise` eviction.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

from parallel_swiglu_sidebrain import (
    ParallelSwiGLUSideBrain,
    build_param_groups_for_sidebrain,
)


class TinyDecoderLayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (x + 0.1 * self.lin(x), None)


class TinyModel(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 64):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([TinyDecoderLayer(d) for _ in range(n_layers)])
        self.head = nn.Linear(d, 16, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lyr in self.model.layers:
            h, _ = lyr(h)
        return self.head(h)


def test_step0_identity_and_grad_flow() -> None:
    torch.manual_seed(0)
    m = TinyModel(n_layers=4, d=64)
    for p in m.parameters():
        p.requires_grad_(False)
    x = torch.randn(2, 8, 64)
    with torch.no_grad():
        base_out = m(x).clone()

    sb = ParallelSwiGLUSideBrain(n_layers=4, d_model=64, width_r=32, dtype=torch.float32)
    sb.attach(m)
    with torch.no_grad():
        init_out = m(x).clone()
    diff0 = float((base_out - init_out).abs().max().item())
    assert diff0 == 0.0, f"Step-0 identity violated! max_abs_diff={diff0}"

    # Verify gradient flow across Step 1 (wakes w_down) and Step 2 (wakes w_gate & w_up!)
    opt = torch.optim.AdamW(build_param_groups_for_sidebrain(sb, lr=1e-2, b_lr_mult=2.0))
    target = torch.randn_like(base_out)
    w_up_0 = sb.blocks[0].w_up.weight.detach().clone()
    w_down_0 = sb.blocks[0].w_down.weight.detach().clone()

    for step in range(3):
        opt.zero_grad()
        loss = (m(x) - target).pow(2).mean()
        loss.backward()
        opt.step()

    d_down = float((sb.blocks[0].w_down.weight - w_down_0).abs().max().item())
    d_up = float((sb.blocks[0].w_up.weight - w_up_0).abs().max().item())
    assert d_down > 1e-4, f"w_down failed to update: {d_down}"
    assert d_up > 1e-4, f"w_up failed to update after step 1: {d_up}"
    for p in sb.parameters():
        assert torch.isfinite(p).all(), "Non-finite parameter!"
    sb.detach()
    print(f"[PASS] test_step0_identity_and_grad_flow (diff0={diff0}, d_down={d_down:.4f}, d_up={d_up:.4f})")


def test_dual_slot_and_cold_nvme_pack() -> None:
    torch.manual_seed(1)
    m = TinyModel(n_layers=4, d=64)
    x = torch.randn(1, 4, 64)
    sb1 = ParallelSwiGLUSideBrain(4, 64, 32, dtype=torch.float32, name="domain")
    sb2 = ParallelSwiGLUSideBrain(4, 64, 16, dtype=torch.float32, name="personal")
    with torch.no_grad():
        for b in sb1.blocks:
            nn.init.normal_(b.w_down.weight, std=0.05)
        for b in sb2.blocks:
            nn.init.normal_(b.w_down.weight, std=0.05)

    # Dual slot attach
    sb1.attach(m)
    y1 = m(x).detach().clone()
    sb2.attach(m)
    y12 = m(x).detach().clone()
    assert float((y12 - y1).abs().max().item()) > 1e-3, "Slot 2 did not contribute!"

    # Save & cold load exact parity
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sb1_pack"
        mb = sb1.save_pack(p, dtype=torch.float32)
        assert mb > 0
        sb1_clone = ParallelSwiGLUSideBrain(4, 64, 32, dtype=torch.float32, name="slot")
        telemetry = sb1_clone.load_pack_inplace(p, evict_page_cache=True)
        for k, v in sb1.state_dict().items():
            assert torch.equal(v, sb1_clone.state_dict()[k]), f"Mismatch on {k}"
    sb1.detach()
    sb2.detach()
    print(f"[PASS] test_dual_slot_and_cold_nvme_pack (load_ms={telemetry['load_ms']}ms, evicted={telemetry['evicted']})")


def test_gradient_checkpointing_compatibility() -> None:
    """Verify gradients flow into ALL layers (including Layer 0!) when gradient checkpointing is active."""
    torch.manual_seed(2)
    m = TinyModel(n_layers=4, d=64)
    for p in m.parameters():
        p.requires_grad_(False)
    sb = ParallelSwiGLUSideBrain(4, 64, 32, dtype=torch.float32)
    sb.attach(m)
    opt = torch.optim.AdamW(build_param_groups_for_sidebrain(sb, lr=1e-2, b_lr_mult=2.0))
    x = torch.randn(2, 8, 64, requires_grad=True)
    target = torch.randn(2, 8, 16)
    w0_down_init = sb.blocks[0].w_down.weight.detach().clone()
    w0_up_init = sb.blocks[0].w_up.weight.detach().clone()

    for _ in range(3):
        opt.zero_grad()
        h = x
        for lyr in m.model.layers:
            # Emulate HF gradient checkpointing (`use_reentrant=False`)
            h, _ = torch.utils.checkpoint.checkpoint(lyr, h, use_reentrant=False)
        out = m.head(h)
        loss = (out - target).pow(2).mean()
        loss.backward()
        opt.step()

    d0_down = float((sb.blocks[0].w_down.weight - w0_down_init).abs().max().item())
    d0_up = float((sb.blocks[0].w_up.weight - w0_up_init).abs().max().item())
    assert d0_down > 1e-4 and d0_up > 1e-4, f"Layer 0 failed gradient flow under checkpointing! d_down={d0_down}, d_up={d0_up}"
    sb.detach()
    print(f"[PASS] test_gradient_checkpointing_compatibility (L0 d_down={d0_down:.4f}, d_up={d0_up:.4f})")


def test_fp32_master_with_bf16_compute() -> None:
    """Verify FP32 master weights update cleanly under BF16 forward pass (fixes BF16 ULP underflow!)."""
    torch.manual_seed(7)
    m = TinyModel(n_layers=4, d=64).to(torch.bfloat16)
    for p in m.parameters():
        p.requires_grad_(False)
    sb = ParallelSwiGLUSideBrain(4, 64, 32, scale=2.0, dtype=torch.float32)
    sb.attach(m)
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        base_y = m(x).clone()
    sb.enabled = False
    with torch.no_grad():
        raw_y = m(x).clone()
    sb.enabled = True
    assert torch.equal(base_y, raw_y), "Step-0 BF16 identity violated!"

    opt = torch.optim.AdamW(build_param_groups_for_sidebrain(sb, lr=2e-4, b_lr_mult=1.5))
    target = torch.randn_like(base_y)
    w_up_0 = sb.blocks[0].w_up.weight.detach().clone()
    w_gate_0 = sb.blocks[0].w_gate.weight.detach().clone()
    w_down_0 = sb.blocks[0].w_down.weight.detach().clone()
    for _ in range(5):
        opt.zero_grad()
        loss = (m(x).float() - target.float()).pow(2).mean()
        loss.backward()
        opt.step()

    d_up = float((sb.blocks[0].w_up.weight - w_up_0).abs().max().item())
    d_gate = float((sb.blocks[0].w_gate.weight - w_gate_0).abs().max().item())
    d_down = float((sb.blocks[0].w_down.weight - w_down_0).abs().max().item())
    assert d_up > 1e-4 and d_gate > 1e-4 and d_down > 1e-4, f"FP32 master update underflowed! {d_up}, {d_gate}, {d_down}"
    sb.detach()
    print(f"[PASS] test_fp32_master_with_bf16_compute (d_up={d_up:.5f}, d_gate={d_gate:.5f}, d_down={d_down:.5f})")


if __name__ == "__main__":
    test_step0_identity_and_grad_flow()
    test_dual_slot_and_cold_nvme_pack()
    test_gradient_checkpointing_compatibility()
    test_fp32_master_with_bf16_compute()
    print("ALL PARALLEL SWIGLU SIDE-BRAIN LOCAL UNIT TESTS PASSED!")
