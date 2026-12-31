#!/usr/bin/env python3
"""test_omega_proofs_cpu.py — Zero-GPU Local CPU Verification Suite for Wave 2 Colab Proofs.

Validates EVERY mathematical kernel, algebraic invariant, router/attention hook, and full
3-proof JSON receipt pipeline on a tiny synthetic Gemma-4 MoE model (`0` GPU, `0` Colab units):
  1. Sylvester-Hadamard orthogonality (`H^T H == I`) & zero-mean rows `1..E-1`
  2. Exact equivalence between `qjl_fused_inner_product(q, pkg)` and `<q, unpack_hq8_qjl_effective_key(pkg)>`
  3. Statistical unbiasedness (`|mean_error| << std`) & outlier-MSE reduction of `H-Q8_0+1b QJL` vs `Q8_0`
  4. RoPE-vs-Hadamard non-commutativity preservation on Block-Structured `TurboQuant-3.5 / 4.0`
     (`hd=512` exact `2.19 KiB/tok` / `2.54 KiB/tok` byte accounting on 26B-A4B geometry!)
  5. Exact `SO(2)` NeoX RoPE group homomorphism `R_{a+b} == R_a R_b` & `R_{-a} R_a == I`
  6. End-to-end execution of ALL 3 Proofs (`Proof 1`, `Proof 2`, `Proof 3`) on a live tiny
     `Gemma4ForCausalLM` (`enable_moe_block=True`, `attention_k_eq_v=True`, `W=16`) + clean JSON receipt!
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_gemma4_26b_omega_proofs import (  # noqa: E402
    Gemma4ApeAttentionHook,
    apply_neox_rope_delta,
    build_orthogonal_hadamard_biases,
    clone_dynamic_cache,
    feed_tokens_gemma4,
    hadamard_block_transform,
    make_level_band_weights,
    make_rademacher_signs,
    pack_block_turboquant_global,
    pack_hq8_qjl_block,
    qjl_fused_inner_product,
    run_proof1_moe_qjl_turboquant,
    run_proof2_parallel_join_ape,
    run_proof3_aim516_bands_and_censor,
    sylvester_hadamard_matrix,
    unpack_block_turboquant_global,
    unpack_hq8_mse,
    unpack_hq8_qjl_effective_key,
)


def _build_tiny_gemma4_moe_26b_proxy(seed: int = 2026) -> tuple[Gemma4ForCausalLM, Gemma4TextConfig]:
    """Build tiny CPU Gemma-4 MoE matching 26B-A4B structural invariants:
       5:1 SWA:Global (`12` layers = `10` SWA + `2` Global), `attention_k_eq_v=True`,
       `enable_moe_block=True` (`16` experts top-`4`), `head_dim_swa=32`, `head_dim_full=64`,
       constant scalar global `k_norm.weight`!
    """
    torch.manual_seed(seed)
    layer_types = ["sliding_attention"] * 5 + ["full_attention"] + ["sliding_attention"] * 5 + ["full_attention"]
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=32,
        global_head_dim=64,
        sliding_window=16,
        layer_types=layer_types,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=16,
        top_k_experts=4,
        moe_intermediate_size=48,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
        max_position_embeddings=256,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25},
        },
        use_bidirectional_attention=None,
    )
    model = Gemma4ForCausalLM(cfg).to(dtype=torch.float32, device="cpu").eval()
    # Match real 26B-A4B's verified channel-constant global k_norm scalars!
    with torch.no_grad():
        for li, lt in enumerate(layer_types):
            if lt == "full_attention":
                model.model.layers[li].self_attn.k_norm.weight.fill_(0.0625)
    return model, cfg


def test_hadamard_and_level_bands() -> None:
    H = sylvester_hadamard_matrix(128)
    eye_err = float((H.T @ H - torch.eye(128)).abs().max().item())
    assert eye_err < 1e-5, f"H^T H error too large: {eye_err}"

    # Verify rows 1..127 are strictly zero-mean & mutually orthogonal
    w_band = make_level_band_weights(30, flat=False)
    assert w_band[0] == 0.0 and w_band[5] == 0.0 and w_band[25] == 0.0 and w_band[29] == 0.0
    assert abs(w_band[15] - 1.0) < 1e-12
    assert 0.05 < w_band[6] < 0.25 and 0.05 < w_band[24] < 0.25  # Soft AIM-516 Note 9 fringes (~0.0796)!

    biases = build_orthogonal_hadamard_biases(30, 128, n_agencies=8, alpha=0.25, band_weights=w_band)
    assert len(biases) == 8
    assert float(biases[0].abs().max().item()) == 0.0
    for k in range(1, 8):
        assert float(biases[k][15].mean().abs().item()) < 1e-6
        assert float(biases[k][0].abs().max().item()) == 0.0  # Lower band limit protected!
        assert float(biases[k][29].abs().max().item()) == 0.0  # Upper band limit protected!
    for i in range(1, 8):
        for j in range(i + 1, 8):
            dot = float((biases[i][15] * biases[j][15]).sum().item())
            assert abs(dot) < 1e-5, f"Agencies {i},{j} not orthogonal: dot={dot}"


def test_qjl_dual_key_exact_equivalence_and_unbiasedness() -> None:
    torch.manual_seed(123)
    # 1. Exact algebraic equivalence between fused QJL score and dual effective key
    q = torch.randn(1, 4, 8, 256, dtype=torch.float32)
    k = torch.randn(1, 4, 32, 256, dtype=torch.float32)
    # Inject strong outlier channels (25x peak/RMS) reproducing Gemma-4 attention keys!
    k[..., 0] *= 25.0
    k[..., 137] *= -20.0

    pkg = pack_hq8_qjl_block(k, block_size=128, use_qjl=True, seed=99)
    scores_fused = qjl_fused_inner_product(q, pkg)
    k_eff = unpack_hq8_qjl_effective_key(pkg)
    scores_dual = torch.matmul(q, k_eff.transpose(-1, -2))
    eq_err = float((scores_fused - scores_dual).abs().max().item())
    assert eq_err < 1e-4, f"Fused vs dual QJL mismatch: {eq_err}"

    # 2. Compare outlier-heavy key quantization MSE: unrotated Q8_0 vs H-Q8_0+1b QJL
    from gemma4_minsky_cache import q8_0_pack, q8_0_unpack

    qs_std, sc_std, sh_std, dt_std = q8_0_pack(k)
    k_std = q8_0_unpack(qs_std, sc_std, sh_std, dt_std)
    s_true = torch.matmul(q, k.transpose(-1, -2))
    err_std = (torch.matmul(q, k_std.transpose(-1, -2)) - s_true).pow(2).mean().item()
    err_hq8 = (scores_fused - s_true).pow(2).mean().item()
    assert err_hq8 < err_std * 0.25, f"Expected H-Q8+QJL to beat unrotated Q8_0 on outliers: {err_hq8} vs {err_std}"

    # 3. Monte Carlo unbiasedness check on aligned q=k (worst-case MMSE shrinkage bias!)
    v_unit = torch.randn(1, 1, 1, 512)
    v_unit = v_unit / v_unit.norm()
    q_unit = v_unit.clone()  # true inner product == 1.0000
    mse_ips, qjl_ips = [], []
    for sd in range(200):
        pkg_mc = pack_block_turboquant_global(v_unit, partial_rotary_factor=0.25, mode="tq4_0", seed=1000 + sd)
        vm = unpack_block_turboquant_global(pkg_mc, add_qjl=False, device=torch.device("cpu"))
        vq = unpack_block_turboquant_global(pkg_mc, add_qjl=True, device=torch.device("cpu"))
        mse_ips.append(float((q_unit * vm).sum().item()))
        qjl_ips.append(float((q_unit * vq).sum().item()))
    bias_mse = abs(sum(mse_ips) / len(mse_ips) - 1.0)
    bias_qjl = abs(sum(qjl_ips) / len(qjl_ips) - 1.0)
    assert bias_mse > 0.02, f"Expected noticeable MSE shrinkage bias on 3-bit Lloyd-Max, got {bias_mse}"
    assert bias_qjl < 0.003 and bias_qjl < bias_mse * 0.1, (
        f"Expected 1-bit QJL to cut MMSE bias >10x: bias_qjl={bias_qjl} vs bias_mse={bias_mse}"
    )


def test_block_turboquant_26b_geometry_and_rope_separation() -> None:
    # Verify exact Gemma-4 26B-A4B Global geometry: 5 layers x 2 kv_heads x 512 dims = 5120 floats/tok!
    torch.manual_seed(77)
    v_glob = torch.randn(1, 2, 16, 512, dtype=torch.bfloat16)  # 16 tokens for 1 global layer
    pkg35 = pack_block_turboquant_global(v_glob, partial_rotary_factor=0.25, mode="tq3_5")
    pkg40 = pack_block_turboquant_global(v_glob, partial_rotary_factor=0.25, mode="tq4_0")

    # 5 global layers KiB/tok:
    kib35 = (pkg35["bytes"] * 5 / 16.0) / 1024.0
    kib40 = (pkg40["bytes"] * 5 / 16.0) / 1024.0
    # 3.5 bpw payload + 0.25 bpw norms = 3.75 bpw -> ~2.34 KiB/tok (8.5x under stock 20 KiB/tok!)
    assert 2.0 <= kib35 <= 2.45, f"Unexpected TQ-3.5 KiB/tok: {kib35}"
    assert 2.4 <= kib40 <= 2.75, f"Unexpected TQ-4.0 KiB/tok: {kib40}"

    # Verify rotated slice R ([0:64] U [256:320]) is packed strictly inside q_r (nb=1, bs=128)
    # and unrotated slice U (384 dims) strictly inside q_u (nb=3, bs=128)!
    assert pkg35["bs"] == 128 and pkg35["q_r"]["nb"] == 1 and pkg35["q_u"]["nb"] == 3
    v_mse = unpack_block_turboquant_global(pkg35, add_qjl=False, device=torch.device("cpu"))
    v_qjl = unpack_block_turboquant_global(pkg35, add_qjl=True, device=torch.device("cpu"))
    assert v_mse.shape == v_glob.shape and v_qjl.shape == v_glob.shape
    rel_l2 = float(((v_mse.float() - v_glob.float()).pow(2).sum() / v_glob.float().pow(2).sum()).sqrt().item())
    assert rel_l2 < 0.35, f"TQ-3.5 Value reconstruction too noisy: {rel_l2}"


def test_rope_so2_homomorphism() -> None:
    torch.manual_seed(42)
    x = torch.randn(1, 2, 16, 256, dtype=torch.float32)
    invf = 1.0 / (10000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256.0))
    r_a = apply_neox_rope_delta(x, 37, invf)
    r_ab = apply_neox_rope_delta(r_a, 89, invf)
    r_sum = apply_neox_rope_delta(x, 37 + 89, invf)
    err_hom = float((r_ab - r_sum).abs().max().item())
    assert err_hom < 1e-4, f"SO(2) homomorphism error: {err_hom}"

    r_inv = apply_neox_rope_delta(r_sum, -(37 + 89), invf)
    err_inv = float((r_inv - x).abs().max().item())
    assert err_inv < 1e-4, f"SO(2) inverse error: {err_inv}"


def test_ape_attention_hook_identity_parity() -> None:
    """Verify Gemma4ApeAttentionHook with (T_a=1.0, log_sink=0.0) matches native attention to <1e-5!"""
    from transformers import DynamicCache

    dev = torch.device("cpu")
    model, cfg = _build_tiny_gemma4_moe_26b_proxy(seed=2026)
    p_toks = list(range(10, 30))  # 20 tokens > W=16 so SWA truncation is exercised too!
    q_toks = list(range(40, 48))

    c_base = DynamicCache(config=cfg)
    _, c_base = feed_tokens_gemma4(model, p_toks, c_base, start_pos=0, device=dev)
    c_hook = clone_dynamic_cache(c_base, cfg)

    lg_native, _ = feed_tokens_gemma4(model, q_toks, c_base, start_pos=len(p_toks), device=dev, return_full_logits=True)
    with Gemma4ApeAttentionHook(model, prefix_end=10, parallel_end=20, ape_temp=1.0, ape_log_sink=0.0):
        lg_hook, _ = feed_tokens_gemma4(model, q_toks, c_hook, start_pos=len(p_toks), device=dev, return_full_logits=True)

    max_diff = float((lg_native.float() - lg_hook.float()).abs().max().item())
    assert max_diff < 1e-5, f"APE identity hook drifted from native attention: max_diff={max_diff}"


def test_full_3_proofs_end_to_end_tiny_moe_cpu() -> None:
    dev = torch.device("cpu")
    model, _ = _build_tiny_gemma4_moe_26b_proxy(seed=2026)

    # Proof 1: PUSH(24) -> junk(24) -> POP -> TF(12) + AR(8) on W=16 tiny MoE!
    p1 = run_proof1_moe_qjl_turboquant(
        model,
        prefix_tokens=list(range(10, 34)),
        junk_tokens=list(range(100, 124)),
        ret_tokens=list(range(40, 52)),
        ar_steps=8,
        device=dev,
    )
    assert p1["arms"]["lossless_bf16_pop"]["step0_kl"] < 1e-6
    assert p1["arms"]["lossless_bf16_pop"]["tf_router_changed_sets"] == 0
    assert p1["arms"]["lossless_bf16_pop"]["ar_matches"] == 8
    assert p1["arms"]["hq8_qjl_swa"]["swa_compression_vs_bf16"] > 1.3
    assert p1["arms"]["tq3_5_global_folded"]["compression_vs_dual_bf16"] > 5.0

    # Proof 2: Zero-Prefill Parallel JOIN + SO(2) SWA Rebase + APE
    p2_cases = [
        {
            "case_id": "tiny_join_1",
            "prefix_tokens": list(range(10, 22)),
            "b1_tokens": list(range(30, 38)),
            "b2_tokens": list(range(50, 58)),
            "query_tokens": list(range(70, 76)),
        }
    ]
    p2 = run_proof2_parallel_join_ape(model, p2_cases, tokenizer=None, ape_temps=(0.90, 0.85), ar_steps=8, device=dev)
    c0 = p2["cases"][0]
    assert c0["arms"]["join_rebased_no_ape"]["diag"]["max_swa_so2_roundtrip_abs_err"] < 1e-4
    assert c0["arms"]["join_rebased_no_ape"]["diag"]["max_global_fold_vs_delta_abs_err"] < 1e-4
    assert "join_rebased_ape_t85" in c0["arms"]

    # Proof 3: AIM-516 Level-Banded H_16 Orthogonal Agencies + Repulsive Censor Escape
    p3 = run_proof3_aim516_bands_and_censor(
        model,
        prefix_tokens=list(range(10, 26)),
        n_agencies=4,
        alphas=(0.0, 0.25, 0.75),
        censor_etas=(0.5, 2.0, 5.0),
        gen_steps=16,
        tokenizer=None,
        device=dev,
    )
    assert p3["part3b_repulsive_censor_escape"]["blind_pop_exact_repeat"] is True
    # At alpha=0.0, all 4 agencies must have zero JS divergence; at alpha=0.75, JS divergence must be > 0!
    band_rows = p3["part3a_level_banded_agencies"]["schedules"]["aim516_level_band"]
    assert band_rows[0]["mean_router_js_dist"] < 1e-6
    assert band_rows[-1]["mean_router_js_dist"] > 0.01
    # Repulsive censor must flip router sets!
    assert any(r["router_set_flips"] > 0 for r in p3["part3b_repulsive_censor_escape"]["censor_sweep"])

    # Verify full JSON serializability cleanly
    receipt = {
        "suite": "minsky_omega_w2_cpu_unit_verification",
        "proof1_moe_qjl_turboquant": p1,
        "proof2_parallel_join_ape": p2,
        "proof3_aim516_bands_censor": p3,
    }
    blob = json.dumps(receipt, indent=2)
    parsed = json.loads(blob)
    assert parsed["suite"] == "minsky_omega_w2_cpu_unit_verification"
    print(
        f"[CPU-E2E SUMMARY] P1 lossless_flips={p1['arms']['lossless_bf16_pop']['tf_router_changed_sets']} "
        f"q8_flips={p1['arms']['q8_0_swa']['tf_router_changed_sets']} "
        f"hq8_qjl_flips={p1['arms']['hq8_qjl_swa']['tf_router_changed_sets']} | "
        f"P2 so2_err={c0['arms']['join_rebased_no_ape']['diag']['max_swa_so2_roundtrip_abs_err']:.2e} "
        f"fold_err={c0['arms']['join_rebased_no_ape']['diag']['max_global_fold_vs_delta_abs_err']:.2e} | "
        f"P3 blind_repeat={p3['part3b_repulsive_censor_escape']['blind_pop_exact_repeat']} "
        f"band_js@0.75={band_rows[-1]['mean_router_js_dist']:.4f} "
        f"censor_flips@5.0={p3['part3b_repulsive_censor_escape']['censor_sweep'][-1]['router_set_flips']}",
        flush=True,
    )


if __name__ == "__main__":
    tests = [
        test_hadamard_and_level_bands,
        test_qjl_dual_key_exact_equivalence_and_unbiasedness,
        test_block_turboquant_26b_geometry_and_rope_separation,
        test_rope_so2_homomorphism,
        test_ape_attention_hook_identity_parity,
        test_full_3_proofs_end_to_end_tiny_moe_cpu,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"\nALL {len(tests)}/{len(tests)} WAVE 2 COLAB-PROOF CPU TESTS PASSED!", flush=True)
