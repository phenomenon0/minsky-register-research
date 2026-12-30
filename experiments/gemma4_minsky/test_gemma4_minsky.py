"""test_gemma4_minsky.py — Comprehensive Unit & Integration Test Suite for Locked Pass 2
(`G4P2-20261218`) Gemma 4 Minsky Cache, Mechanisms & Modality-Separated K-Line Router.

Runnable cleanly across BOTH `transformers 5.19.0` (CUDA/CPU) AND `transformers 5.24.1` (CPU `DummyLayer`)!
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from transformers import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))

from frozen_kline_router import (
    FrozenDirectionalEncoder,
    FrozenKLineRouter,
    RouterManifestError,
    SafeKLineDispatcher,
    default_hook_layer_idx,
)
from gate0_gemma4_parity import (
    EXPECTED_GATE0_CASE_IDS,
    _build_tiny_unified,
    recompute_gate0_verdict,
    run_full_gate0,
    run_gemma4_rollback_case,
)
from gemma4_minsky_cache import (
    ARCHITECTURE_LOCK_ID,
    PREREG_BUDGET_SHA256,
    BidirectionalVisionBlockError,
    CANONICAL_MODEL_SPECS,
    Gemma4MinskyCacheManager,
    compute_model_minsky_metrics,
    feed_tokens_gemma4,
    get_gemma4_cache_seq_len,
    q8_0_nbytes,
    q8_0_pack,
    q8_0_unpack,
)
from gemma4_pass2_mechanisms import (
    BidirectionalSpanTracker,
    BoundedFrameRouterBias,
    TransactionalTMSGraph,
    benchmark_extent_root_switches,
    certify_router_stability,
    compute_softcapped_behavior_logprobs,
    verify_scalar_fold_fp64_identity,
    verify_swa_ring_batched_prefill_oracle,
)


def test_prereg_budget_sha256_lock() -> None:
    assert ARCHITECTURE_LOCK_ID == "G4P2-20261218"
    assert PREREG_BUDGET_SHA256 == "422fb312afe28da6e9b2b969ca811ee2810d21f6960627b18ac74c17c92ca3b4"


def test_q8_0_exact_byte_accounting_and_sanitization() -> None:
    x = torch.randn(1, 8, 17, 256, dtype=torch.float32) * 3.0
    x[0, 0, 0, 0] = float("nan")
    x[0, 0, 0, 1] = float("inf")
    x[0, 0, 0, 2] = float("-inf")
    qs, sc, shape, dt = q8_0_pack(x)
    assert qs.dtype == torch.int8 and sc.dtype == torch.float16
    assert qs.numel() * 1 + sc.numel() * 2 == q8_0_nbytes(x.numel())
    rec = q8_0_unpack(qs, sc, shape, dt)
    assert rec.shape == x.shape and torch.isfinite(rec).all() and rec[0, 0, 0, 0].item() == 0.0
    rel_l2 = float(((x[:, :, 1:, :] - rec[:, :, 1:, :]).pow(2).sum() / x[:, :, 1:, :].pow(2).sum()).sqrt().item())
    assert rel_l2 < 0.01


def test_analytical_scaling_exact_formulas() -> None:
    s12 = CANONICAL_MODEL_SPECS["gemma-4-12B-unified"]
    m_hf = compute_model_minsky_metrics(s12, prefix_len=4096, junk_len=64, k_eq_v_single_buffer=False)
    m_kv = compute_model_minsky_metrics(s12, prefix_len=4096, junk_len=64, k_eq_v_single_buffer=True)
    assert m_hf["global_kv_kib_per_tok_f16"] == 16.0
    assert m_kv["global_kv_kib_per_tok_f16"] == 8.0
    assert m_hf["swa_kib_per_tok_f16"] == 320.0
    assert m_hf["delta_evicted_tokens"] == 64 and m_hf["delta_undo_mib_f16"] == 20.0

    # 12B vs 26B crossover at L = 61,440 tokens (fused F16)!
    s26 = CANONICAL_MODEL_SPECS["gemma-4-26B-A4B"]
    m12_60k = compute_model_minsky_metrics(s12, prefix_len=61440, swa_window_effective_minus_one=False, k_eq_v_single_buffer=True)
    m26_60k = compute_model_minsky_metrics(s26, prefix_len=61440, swa_window_effective_minus_one=False, k_eq_v_single_buffer=True)
    assert m12_60k["warm_session_mib_f16"] == m26_60k["warm_session_mib_f16"] == 800.0


def test_native_crop_fails_past_swa_while_minsky_succeeds() -> None:
    dev = torch.device("cpu")
    model, cfg = _build_tiny_unified(torch.float32, dev)
    cache = DynamicCache(config=cfg)
    _, cache = feed_tokens_gemma4(model, list(range(20, 44)), cache, start_pos=0, device=dev)
    native_crashed = False
    try:
        cache.crop(-8)
    except RuntimeError as exc:
        native_crashed = "activate_past_recording" in str(exc)
    assert native_crashed
    res = run_gemma4_rollback_case(
        model, cfg, list(range(20, 44)), list(range(100, 148)), [150, 151, 152], fmt="exact", delta_evict=True, device=dev
    )
    assert res["kv_max_abs_diff"] == 0.0 and res["pos_drift"] == 0 and res["step0_max_abs"] == 0.0 and res["ar_match_n"] == 16


def test_pass2_mechanisms_standalone() -> None:
    # Scalar fold FP64 <= 1e-12
    assert verify_scalar_fold_fp64_identity(0.0634765625)["passes_1e12"]

    # Bounded router bias 7,680 B + stability cert
    bf = BoundedFrameRouterBias(30, 128, alpha=0.25)
    assert bf.payload_bytes_bf16() == 7680
    cert = certify_router_stability(torch.randn(64, 128), torch.randn(64, 128) * 0.03, top_k=8)
    assert cert["certified_violations"] == 0

    # Softcapped behavior logp idempotence when already_capped=True vs False
    raw = torch.randn(256) * 50.0
    capped = torch.tanh(raw / 30.0) * 30.0
    lp_a = compute_softcapped_behavior_logprobs(raw, temperature=0.9, top_p=1.0, softcap=30.0, already_capped=False)
    lp_b = compute_softcapped_behavior_logprobs(capped, temperature=0.9, top_p=1.0, softcap=30.0, already_capped=True)
    assert float((lp_a - lp_b).abs().max().item()) == 0.0

    # Transactional TMS ordering invariant
    tms = TransactionalTMSGraph()
    n0, _ = tms.commit_return(node_id="a", frame_id="f0", expert="E", claim="v1", world_artifacts={"f": "v1"}, verified=True)
    n1, _ = tms.commit_return(node_id="b", frame_id="f1", expert="E", claim="dep a", depends_on=["a"], world_artifacts={"f": "v2"}, verified=True)
    assert (not n0.active) and (not n1.active) and (not n1.verified) and tms.count_stale_verified_claims() == 0

    # Ring capacity oracle + branch-relative extent allocator
    assert verify_swa_ring_batched_prefill_oracle(sliding_window=1024, ring_cap=2048, batch_m=1025)["invalid_slot_references"] == 0
    assert verify_swa_ring_batched_prefill_oracle(sliding_window=1024, ring_cap=2048, batch_m=1026)["invalid_slot_references"] == 1
    eb = benchmark_extent_root_switches(n_switches=1000)
    assert eb["payload_copy_bytes"] == 0 and eb["use_after_free"] == 0


def test_bidirectional_span_tracker_audio_never_blocked() -> None:
    tr = BidirectionalSpanTracker(batch_size=1)
    tr.append_tokens([0, 0, 3, 3, 3])
    assert not tr.has_open_bidirectional_span()
    tr.append_tokens([1, 1], close_vision_spans=False)
    assert tr.has_open_bidirectional_span()
    tr.append_tokens([0])
    assert not tr.has_open_bidirectional_span()
    tr.rollback_to(5)
    assert tr.cursor() == 5 and not tr.has_open_bidirectional_span()


def test_frozen_kline_router_fail_closed_and_stock_dispatcher() -> None:
    assert default_hook_layer_idx(48) == 31 and default_hook_layer_idx(36) == 23
    dev = torch.device("cpu")
    model, _ = _build_tiny_unified(torch.float32, dev)
    enc = FrozenDirectionalEncoder(model, backbone_model_id="unit-test")
    r = FrozenKLineRouter(
        backbone_model_id="unit-test",
        layer_idx=enc.layer_idx,
        hidden_size=enc.hidden_size,
        required_experts=["E_a", "E_b"],
        required_subskills={"E_a": ["s1", "s2"], "E_b": ["s1", "s2"]},
        margin_threshold=0.15,
    )
    dim = enc.feature_dim
    e1, e2 = torch.zeros(dim), torch.zeros(dim)
    e1[0], e2[1] = 1.0, 1.0
    r.fit(
        {
            "E_a": {"s1": e1.unsqueeze(0).repeat(4, 1) + 0.01 * torch.randn(4, dim), "s2": (e1 + 0.2 * e2).unsqueeze(0).repeat(4, 1)},
            "E_b": {"s1": e2.unsqueeze(0).repeat(4, 1) + 0.01 * torch.randn(4, dim), "s2": (e2 + 0.2 * e1).unsqueeze(0).repeat(4, 1)},
        },
        ridge_lambda=0.5,
    )
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td)
        r.save_bundle(bdir)
        disp = SafeKLineDispatcher(bdir, stock_fallback_policy="stock_safe", expected_backbone_model_id="wrong-backbone")
        assert not disp.learned_dispatch_enabled
        dec = disp.dispatch(e1 + r.mu_train)
        assert dec.policy_mode == "stock_fail_closed" and dec.primary_expert == "stock_safe"


def test_full_gate0_all_10_subgates_cpu() -> None:
    receipt = run_full_gate0(device_str="cpu", dtype_str="float32", out_path=None)
    assert receipt["observed_case_ids"] == EXPECTED_GATE0_CASE_IDS
    assert receipt["optional_qualification_flags"]["resident_10us_qualified"] is False
    assert recompute_gate0_verdict(receipt) == receipt["verdict"]
    assert receipt["verdict"]["OVERALL_GATE0_PASS"] is True, json.dumps(receipt["verdict"], indent=2)


if __name__ == "__main__":
    tests = [
        test_prereg_budget_sha256_lock,
        test_q8_0_exact_byte_accounting_and_sanitization,
        test_analytical_scaling_exact_formulas,
        test_native_crop_fails_past_swa_while_minsky_succeeds,
        test_pass2_mechanisms_standalone,
        test_bidirectional_span_tracker_audio_never_blocked,
        test_frozen_kline_router_fail_closed_and_stock_dispatcher,
        test_full_gate0_all_10_subgates_cpu,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"\nALL {len(tests)}/{len(tests)} PASS-2 TESTS PASSED!", flush=True)
