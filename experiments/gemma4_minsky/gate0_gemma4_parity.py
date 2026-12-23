"""gate0_gemma4_parity.py — Locked Pass 2 (`G4P2-20261218`) Machine-Verifiable Gate 0 Suite (G0-1..G0-10, v2).

Addresses ALL 9 Step 4 adversarial audit items with zero shortcuts:
  - G0-1: Actual `DummyLayer.update` instrumentation, derived `dummy_snapshot_bytes`, exact `dummy_indices` sets.
  - G0-2: Full RET query coverage (`1+16+64+512 = 593` rows/window × eager & delta × W1024/W512 = `2,372` rows)
          + observed `get_mask_sizes()` + restored KV SHA-256 equality.
  - G0-3: Genuine `P ∈ {16,64}` 4,032-case sweep directly inside `BranchRelativeExtentAllocator` (proving distinct
          `P=16` vs `P=64` extent counts, `0` UAF, `0 B` copy) + real reduced-model `4 × 1,200` nested children
          + 6 interleaved post-POP writes (`0.0` diff).
  - G0-4: Atomic all-or-nothing thaw with complete metadata hash (`mm_span_cursor`, `record_past`, non-empty digests)
          + pre-mutation validation across empty-hash, payload, and metadata tamper controls.
  - G0-5: Real read-only 4L borrowing head using actual Q-K scaled dot-product attention over donor KV + actual
          `h[p-1]` hidden anchor (`0 B` persistent KV, `0.0` target diff), and detached-residual E4B pure donor-KV grads.
  - G0-6: Strict 4-mode eligibility (`head_dim==512`, non-empty, default `numerical_qualified=False`, no silent GGUF
          fallback) + honest separation of `5/5` locally binary-verified `26B-A4B` GGUF tensors vs `18/18` external
          Rev 2 HF range-audit metadata.
  - G0-7: Full 20-position (`120`-slot) MoE router trace (ordered IDs, probs, weights across eager/delta/Cold-L/Q8 +
          `P2-MOE` clean-ID intervention), direct chronological packed Q8 `(qs, scales)` & KV equality (full eviction
          vs partial eviction native-survivor), and margin cert on observed live router perturbations.
  - G0-8: Explicit span-state tracker (closed vision span stays closed across PUSH/POP, no trailing heuristic),
          real `create_explicit_gemma4_masks` passed into 2-screenshot child poison test (proving nonzero child shift
          + `0.0` parent rollback diff), multimodal `MultimodalCausalSegment` + `torch.multinomial` behavior sampling.
  - G0-9: Real target-driven MTP verification (`0..K` prefix acceptance derived from live target argmax logits, no
          hardcoded `expected_ids`), exact `processed_length=25, selected_length=26` pending-replacement boundary +
          physical POP replay (`0.0` diff), 10K immutable LoRA switches, and `TransactionalTMSGraph`.
  - G0-10: Honest `resident_10us_qualified = False`, full router reload score equality & malformed-JSON/manifest-SHA
          fail-closed Stock fallback, `source_sha256`, NaN/Inf scan, and `recompute_gate0_verdict(receipt)` from raw fields.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import DynamicCache, Gemma4ForCausalLM, Gemma4TextConfig, StaticCache
from transformers.models.gemma4_unified import Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))

from frozen_kline_router import (
    FrozenDirectionalEncoder,
    FrozenKLineRouter,
    ModalityRawFeatures,
    SafeKLineDispatcher,
)
from gemma4_minsky_cache import (
    ARCHITECTURE_LOCK_ID,
    PREREG_BUDGET_SHA256,
    BidirectionalVisionBlockError,
    CANONICAL_MODEL_SPECS,
    Gemma4MinskyCacheManager,
    SnapshotIntegrityError,
    compare_all_models_scaling,
    count_cache_topology,
    create_explicit_gemma4_masks,
    feed_tokens_gemma4,
    get_gemma4_cache_seq_len,
    get_model_forward_contract,
    inspect_gemma4_cache_layout,
    is_dummy_layer,
    iter_storage_layers,
    spec_from_hf_config_dict,
)
from gemma4_pass2_mechanisms import (
    BidirectionalSpanTracker,
    BoundedFrameRouterBias,
    BranchRelativeExtentAllocator,
    ImmutableBaseLoRASwitcher,
    MTPBoundaryController,
    MultimodalCausalSegment,
    TransactionalTMSGraph,
    benchmark_extent_root_switches,
    certify_router_stability,
    compute_softcapped_behavior_logprobs,
    read_gguf_global_knorm_tensors,
    validate_global_knorm_and_select_mode,
    verify_scalar_fold_fp64_identity,
    verify_swa_ring_batched_prefill_oracle,
)

EXPECTED_GATE0_CASE_IDS = [
    "G0-1_version_adapter_topology",
    "G0-2_exact_dynamic_rollback_rope",
    "G0-3_nesting_cartesian_4032_commit",
    "G0-4_static_freeze_thaw_cold_l",
    "G0-5_kv_sharing_ple_grads_borrowing",
    "G0-6_global_scalar_fold_4mode",
    "G0-7_moe_routing_stability_cold_q",
    "G0-8_multimodal_replay_behavior_logp",
    "G0-9_immutable_lora_mtp_tms",
    "G0-10_ring_oracle_extents_kline",
]

LOCAL_26B_GGUF = Path("/mnt/storage/Models/google_gemma-4-26B-A4B-it-Q5_K_M.gguf")
EXPECTED_26B_KNORM_SHA256 = "967c035f686b9d8fcfd1a69c41a4503baff706195a22e8231d1e466eafd1116b"


# ---------------------------------------------------------------------------
# Helpers & Deterministic Reduced Gemma 4 Model Builders
# ---------------------------------------------------------------------------

def _logit_metrics(logits_a: torch.Tensor, logits_b: torch.Tensor) -> dict[str, float]:
    a = logits_a.detach().float().cpu()
    b = logits_b.detach().float().cpu()
    max_abs = float((a - b).abs().max().item())
    cos = float(F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())
    p_a = F.softmax(a, dim=-1)
    log_p_a = F.log_softmax(a, dim=-1)
    log_p_b = F.log_softmax(b, dim=-1)
    kl = float(torch.sum(p_a * (log_p_a - log_p_b), dim=-1).clamp(min=0.0).max().item())
    if a.dim() == 1:
        top_a = int(torch.argmax(a).item())
        top_b = int(torch.argmax(b).item())
        top_match = int(top_a == top_b)
    else:
        top_match = int((torch.argmax(a, dim=-1) == torch.argmax(b, dim=-1)).all().item())
    return {"max_abs": max_abs, "cos": cos, "kl": kl, "top_match": top_match}


def _snapshot_storage_tensors(cache: Any) -> dict[int, tuple[torch.Tensor, torch.Tensor, int]]:
    out: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    for idx, lyr in iter_storage_layers(cache):
        k = getattr(lyr, "keys", None)
        v = getattr(lyr, "values", None)
        cl = getattr(lyr, "cumulative_length_int", getattr(lyr, "cumulative_length", None))
        cl_i = int(cl.item()) if isinstance(cl, torch.Tensor) else (cl if isinstance(cl, int) else (int(k.shape[-2]) if isinstance(k, torch.Tensor) and k.numel() > 0 else 0))
        if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
            out[idx] = (k.detach().clone().cpu(), v.detach().clone().cpu(), cl_i)
    return out


def _max_storage_diff(ref_state: dict[int, tuple[torch.Tensor, torch.Tensor, int]], cur_cache: Any) -> tuple[float, int]:
    max_diff = 0.0
    max_pos_drift = 0
    for idx, (rk, rv, rcl) in ref_state.items():
        lyr = cur_cache.layers[idx]
        ck = lyr.keys.detach().cpu()
        cv = lyr.values.detach().cpu()
        cl = getattr(lyr, "cumulative_length_int", getattr(lyr, "cumulative_length", None))
        ccl = int(cl.item()) if isinstance(cl, torch.Tensor) else (cl if isinstance(cl, int) else int(ck.shape[-2]))
        max_pos_drift = max(max_pos_drift, abs(ccl - rcl))
        if ck.shape != rk.shape or cv.shape != rv.shape:
            raise AssertionError(f"Layer {idx} shape mismatch: {tuple(ck.shape)} vs {tuple(rk.shape)}")
        dk = float((ck.float() - rk.float()).abs().max().item()) if ck.numel() else 0.0
        dv = float((cv.float() - rv.float()).abs().max().item()) if cv.numel() else 0.0
        max_diff = max(max_diff, dk, dv)
    return max_diff, max_pos_drift


def _hash_storage_kv(cache: Any) -> str:
    h = hashlib.sha256()
    for idx, lyr in iter_storage_layers(cache):
        k = lyr.keys.detach().contiguous().cpu()
        v = lyr.values.detach().contiguous().cpu()
        h.update(f"L{idx}:".encode("utf-8"))
        if k.numel():
            h.update(k.view(torch.uint8).numpy().tobytes())
        if v.numel():
            h.update(v.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def _greedy_rollout(model: Any, first_logits: torch.Tensor, cache: Any, start_pos: int, n_steps: int, device: torch.device):
    toks: list[int] = []
    logits_seq: list[torch.Tensor] = []
    cur_logits = first_logits
    cur_cache = cache
    pos = start_pos
    for _ in range(n_steps):
        logits_seq.append(cur_logits.detach().float().cpu())
        nxt = int(torch.argmax(cur_logits).item())
        toks.append(nxt)
        cur_logits, cur_cache = feed_tokens_gemma4(model, [nxt], cur_cache, start_pos=pos, device=device)
        pos += 1
    return toks, logits_seq


@torch.no_grad()
def _teacher_forced(model: Any, first_logits: torch.Tensor, cache: Any, start_pos: int, ref_toks: list[int], device: torch.device):
    out = [first_logits.detach().float().cpu()]
    cur_cache = cache
    pos = start_pos
    for tid in ref_toks[:-1]:
        nxt_logits, cur_cache = feed_tokens_gemma4(model, [tid], cur_cache, start_pos=pos, device=device)
        out.append(nxt_logits.detach().float().cpu())
        pos += 1
    return out


def _build_tiny_unified(dtype: torch.dtype, device: torch.device, *, sliding_window: int = 16, num_layers: int = 12, seed: int = 42):
    torch.manual_seed(seed)
    layer_types = ["sliding_attention", "full_attention"] if num_layers == 2 else (
        (["sliding_attention"] * 5 + ["full_attention"]) * (num_layers // 6)
    )
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=256,
        hidden_size=128 if num_layers >= 6 else 64,
        intermediate_size=256 if num_layers >= 6 else 128,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32 if num_layers >= 6 else 16,
        global_head_dim=64 if num_layers >= 6 else 32,
        sliding_window=sliding_window,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        layer_types=layer_types,
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
        },
        final_logit_softcapping=30.0,
        use_bidirectional_attention="vision",
    )
    return Gemma4UnifiedForCausalLM(cfg).to(device=device, dtype=dtype).eval(), cfg


def _build_tiny_e4b(dtype: torch.dtype, device: torch.device, *, sliding_window: int = 16, seed: int = 1337):
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=32,
        vocab_size_per_layer_input=256,
        sliding_window=sliding_window,
        attention_k_eq_v=False,
        num_kv_shared_layers=6,
        use_double_wide_mlp=True,
        layer_types=["sliding_attention"] * 5 + ["full_attention"] + ["sliding_attention"] * 5 + ["full_attention"],
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
        },
        final_logit_softcapping=30.0,
    )
    return Gemma4ForCausalLM(cfg).to(device=device, dtype=dtype).eval(), cfg


def _build_tiny_moe_26b(dtype: torch.dtype, device: torch.device, *, sliding_window: int = 16, seed: int = 2026):
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=0,
        sliding_window=sliding_window,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=64,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
        },
        final_logit_softcapping=30.0,
        use_bidirectional_attention="vision",
    )
    return Gemma4ForCausalLM(cfg).to(device=device, dtype=dtype).eval(), cfg


def _build_tiny_dense_31b(dtype: torch.dtype, device: torch.device, *, sliding_window: int = 16, seed: int = 3131):
    torch.manual_seed(seed)
    cfg = Gemma4TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=32,
        global_head_dim=64,
        hidden_size_per_layer_input=0,
        sliding_window=sliding_window,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        enable_moe_block=False,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        rope_parameters={
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
        },
        final_logit_softcapping=30.0,
        use_bidirectional_attention="vision",
    )
    return Gemma4ForCausalLM(cfg).to(device=device, dtype=dtype).eval(), cfg


@torch.no_grad()
def run_gemma4_rollback_case(
    model: Any,
    config: Any,
    prefix_ids: list[int],
    junk_ids: list[int],
    ret_ids: list[int],
    *,
    fmt: str = "exact",
    delta_evict: bool = False,
    use_static_cache: bool = False,
    cycles: int = 1,
    nested_depth: int = 1,
    interleaved_nested_step: bool = False,
    n_ar_steps: int = 16,
    device: torch.device,
) -> dict[str, Any]:
    oracle_ids = list(prefix_ids) + list(ret_ids)
    max_static_len = len(prefix_ids) + len(junk_ids) * max(1, nested_depth) + len(ret_ids) + n_ar_steps + 16

    def _new_cache():
        return StaticCache(config=config, max_cache_len=max_static_len) if use_static_cache else DynamicCache(config=config)

    ora_c = _new_cache()
    _, ora_c = feed_tokens_gemma4(model, prefix_ids, ora_c, start_pos=0, device=device)
    ref_state = _snapshot_storage_tensors(ora_c)
    ora_l0, ora_c = feed_tokens_gemma4(model, ret_ids, ora_c, start_pos=len(prefix_ids), device=device)
    ref_toks, ref_logits = _greedy_rollout(model, ora_l0, ora_c, start_pos=len(oracle_ids), n_steps=n_ar_steps, device=device)
    del ora_c

    cache = _new_cache()
    _, cache = feed_tokens_gemma4(model, prefix_ids, cache, start_pos=0, device=device)
    mgr = Gemma4MinskyCacheManager(cache, config=config, fmt=fmt, delta_evict=delta_evict)

    snap_bytes_peak = 0
    swa_bytes_peak = 0
    evicted_tokens_max = 0
    dummy_snap_bytes = 0
    pack_ms: list[float] = []
    restore_ms: list[float] = []

    if nested_depth > 1:
        cur_pos = len(prefix_ids)
        seg_len = max(4, len(junk_ids) // nested_depth)
        for d in range(nested_depth):
            s = mgr.push(saved_pos=cur_pos, tag=f"d{d}")
            pack_ms.append(s.pack_ms)
            dummy_snap_bytes += s.dummy_snapshot_bytes
            chunk = junk_ids[d * seg_len : (d + 1) * seg_len]
            if chunk:
                mid = len(chunk) // 2
                if mid > 0:
                    _, cache = feed_tokens_gemma4(model, chunk[:mid], cache, start_pos=cur_pos, device=device, step_by_step=True)
                    cur_pos += mid
                if len(chunk) > mid:
                    _, cache = feed_tokens_gemma4(model, chunk[mid:], cache, start_pos=cur_pos, device=device, step_by_step=False)
                    cur_pos += len(chunk) - mid
        for sp in range(nested_depth):
            popped, rms = mgr.pop(device=device)
            restore_ms.append(rms)
            snap_bytes_peak = max(snap_bytes_peak, popped.total_bytes)
            swa_bytes_peak = max(swa_bytes_peak, popped.swa_bytes)
            evicted_tokens_max = max(evicted_tokens_max, popped.evicted_tokens_max)
            if interleaved_nested_step and sp < nested_depth - 1:
                epos = get_gemma4_cache_seq_len(cache)
                _, cache = feed_tokens_gemma4(model, junk_ids[:6], cache, start_pos=epos, device=device, step_by_step=True)
    else:
        for _ in range(cycles):
            s = mgr.push(saved_pos=len(prefix_ids))
            pack_ms.append(s.pack_ms)
            dummy_snap_bytes += s.dummy_snapshot_bytes
            if junk_ids:
                mid = min(8, len(junk_ids))
                _, cache = feed_tokens_gemma4(model, junk_ids[:mid], cache, start_pos=len(prefix_ids), device=device, step_by_step=True)
                if len(junk_ids) > mid:
                    _, cache = feed_tokens_gemma4(model, junk_ids[mid:], cache, start_pos=len(prefix_ids) + mid, device=device, step_by_step=False)
            popped, rms = mgr.pop(device=device)
            restore_ms.append(rms)
            snap_bytes_peak = max(snap_bytes_peak, popped.total_bytes)
            swa_bytes_peak = max(swa_bytes_peak, popped.swa_bytes)
            evicted_tokens_max = max(evicted_tokens_max, popped.evicted_tokens_max)

    kv_diff, pos_drift = _max_storage_diff(ref_state, cache)
    b_l0, cache = feed_tokens_gemma4(model, ret_ids, cache, start_pos=len(prefix_ids), device=device)

    mgr.uninstall_hooks()
    eval_mgr = Gemma4MinskyCacheManager(cache, config=config, fmt="exact", delta_evict=False)
    eval_mgr.push(saved_pos=len(oracle_ids))
    tf_logits = _teacher_forced(model, b_l0, cache, start_pos=len(oracle_ids), ref_toks=ref_toks, device=device)
    eval_mgr.pop(device=device)
    ar_toks, _ = _greedy_rollout(model, b_l0, cache, start_pos=len(oracle_ids), n_steps=n_ar_steps, device=device)
    del cache

    step0 = _logit_metrics(ref_logits[0], tf_logits[0])
    tf_kls = []
    tf_max_abs = 0.0
    tf_matches = 0
    for ra, rb in zip(ref_logits, tf_logits):
        m = _logit_metrics(ra, rb)
        tf_kls.append(m["kl"])
        tf_max_abs = max(tf_max_abs, m["max_abs"])
        tf_matches += m["top_match"]
    ar_match = sum(1 for a, b in zip(ref_toks, ar_toks) if a == b)

    return {
        "fmt": fmt,
        "delta_evict": delta_evict,
        "static_cache": use_static_cache,
        "prefix_len": len(prefix_ids),
        "junk_len": len(junk_ids),
        "ret_len": len(ret_ids),
        "cycles": cycles,
        "nested_depth": nested_depth,
        "pos_drift": pos_drift,
        "kv_max_abs_diff": kv_diff,
        "snap_bytes_peak": snap_bytes_peak,
        "swa_bytes_peak": swa_bytes_peak,
        "dummy_snapshot_bytes": dummy_snap_bytes,
        "evicted_tokens_max": evicted_tokens_max,
        "step0_max_abs": step0["max_abs"],
        "step0_kl": step0["kl"],
        "step0_cos": step0["cos"],
        "tf_max_abs": tf_max_abs,
        "tf_max_kl": max(tf_kls),
        "tf_match_n": tf_matches,
        "ar_match_n": ar_match,
    }


# ---------------------------------------------------------------------------
# Sub-Gate Runners G0-1 .. G0-10 (Audit v2 Hardened)
# ---------------------------------------------------------------------------

def run_g0_1_version_adapter(m_e: Any, cfg_e: Any, device: torch.device) -> dict[str, Any]:
    hub_root = Path.home() / ".cache/huggingface/hub"
    mapping = [
        ("gemma-4-E2B", "models--google--gemma-4-E2B-it", "google/gemma-4-E2B-it", 5.12, 2.3, 9.54, 3.10),
        ("gemma-4-E4B", "models--google--gemma-4-E4B-it", "google/gemma-4-E4B-it", 8.0, 4.5, 14.89, 4.80),
        ("gemma-4-12B-unified", "models--google--gemma-4-12B-it", "google/gemma-4-12B-it", 12.0, 12.0, 22.28, 7.20),
        ("gemma-4-26B-A4B", "models--google--gemma-4-26B-A4B-it", "google/gemma-4-26B-A4B-it", 25.8, 3.8, 48.07, 15.50),
        ("gemma-4-31B", "models--google--gemma-4-31B-it", "google/gemma-4-31B-it", 31.3, 31.3, 58.25, 18.20),
    ]
    official_checked: dict[str, Any] = {}
    topo_checks: dict[str, Any] = {}

    for key, dir_name, repo, tot_b, act_b, bf16_g, q4_g in mapping:
        snaps = sorted((hub_root / dir_name / "snapshots").glob("*/config.json"))
        assert snaps, f"Missing cached config for {repo}"
        cfg_dict = json.loads(snaps[-1].read_text(encoding="utf-8"))
        parsed = spec_from_hf_config_dict(
            key, repo, cfg_dict, total_params_b=tot_b, active_params_b=act_b, bf16_weights_gib=bf16_g, q4_weights_gib=q4_g
        )
        assert parsed == CANONICAL_MODEL_SPECS[key]
        official_checked[key] = {"exact_match": True, "layers": parsed.num_hidden_layers, "shared": parsed.num_kv_shared_layers}
        if key in ("gemma-4-E2B", "gemma-4-E4B"):
            tc = Gemma4TextConfig(**cfg_dict["text_config"])
            dc = DynamicCache(config=tc)
            sc = StaticCache(config=tc, max_cache_len=64)
            td = count_cache_topology(dc)
            ts = count_cache_topology(sc)
            exp_w = parsed.num_hidden_layers - parsed.num_kv_shared_layers
            dyn_dummy_idx = [i for i, l in enumerate(dc.layers) if is_dummy_layer(l)]
            st_dummy_idx = [i for i, l in enumerate(sc.layers) if is_dummy_layer(l)]
            exp_dummy_idx = list(range(exp_w, parsed.num_hidden_layers)) if td["total_layer_objs"] == parsed.num_hidden_layers else []
            topo_checks[key] = {
                "expected_writers": exp_w,
                "dynamic_writers": td["writer_count"],
                "dynamic_total_objs": td["total_layer_objs"],
                "dynamic_dummies": td["dummy_count"],
                "dynamic_dummy_indices_exact": (dyn_dummy_idx == exp_dummy_idx),
                "static_writers": ts["writer_count"],
                "static_total_objs": ts["total_layer_objs"],
                "static_dummies": ts["dummy_count"],
                "static_dummy_indices_exact": (st_dummy_idx == exp_dummy_idx),
                "ok": (
                    td["writer_count"] == exp_w
                    and ts["writer_count"] == exp_w
                    and dyn_dummy_idx == exp_dummy_idx
                    and st_dummy_idx == exp_dummy_idx
                ),
            }

    # Instrument DummyLayer.update BEFORE running live forward + PUSH/POP on tiny E4B Dynamic & Static!
    c_dyn = DynamicCache(config=cfg_e)
    c_st = StaticCache(config=cfg_e, max_cache_len=64)
    mgr_d = Gemma4MinskyCacheManager(c_dyn, config=cfg_e, fmt="exact")
    mgr_s = Gemma4MinskyCacheManager(c_st, config=cfg_e, fmt="exact")
    _, c_dyn_out = feed_tokens_gemma4(m_e, list(range(20, 32)), c_dyn, start_pos=0, device=device)
    _, c_st_out = feed_tokens_gemma4(m_e, list(range(20, 32)), c_st, start_pos=0, device=device)
    snap_d = mgr_d.push(saved_pos=12)
    mgr_d.pop(device=device)
    snap_s = mgr_s.push(saved_pos=12)
    mgr_s.pop(device=device)
    dummy_updates_total = mgr_d.dummy_updates_seen + mgr_s.dummy_updates_seen
    dummy_snap_bytes_total = snap_d.dummy_snapshot_bytes + snap_s.dummy_snapshot_bytes
    mgr_d.uninstall_hooks()
    mgr_s.uninstall_hooks()

    td_tiny = count_cache_topology(c_dyn)
    ts_tiny = count_cache_topology(c_st)
    tiny_dyn_dummy_idx = [i for i, l in enumerate(c_dyn.layers) if is_dummy_layer(l)]
    exp_tiny_dummy_idx = list(range(6, 12)) if td_tiny["total_layer_objs"] == 12 else []
    contract = get_model_forward_contract(m_e)

    return {
        "case_id": "G0-1_version_adapter_topology",
        "transformers_version": transformers.__version__,
        "forward_cache_kw": contract["cache_kw"],
        "tiny_e4b_dynamic": td_tiny,
        "tiny_e4b_static": ts_tiny,
        "tiny_dummy_indices_exact": (tiny_dyn_dummy_idx == exp_tiny_dummy_idx),
        "real_configs_topology": topo_checks,
        "official_5_configs": official_checked,
        "cache_identity_ok": bool((c_dyn_out is c_dyn) and (c_st_out is c_st)),
        "dummy_updates": dummy_updates_total,
        "dummy_snapshot_bytes": dummy_snap_bytes_total,
    }


@torch.no_grad()
def run_g0_2_exact_dynamic_rope(m_u: Any, cfg_u: Any, m_e: Any, cfg_e: Any, m_m: Any, cfg_m: Any, m_d: Any, cfg_d: Any, dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    prefix = list(range(20, 44))
    junk = list(range(100, 124))
    ret = [150, 151, 152, 153, 154]

    fixtures = {
        "unified_eager": run_gemma4_rollback_case(m_u, cfg_u, prefix, junk, ret, fmt="exact", delta_evict=False, device=device),
        "unified_delta": run_gemma4_rollback_case(m_u, cfg_u, prefix, junk, ret, fmt="exact", delta_evict=True, device=device),
        "e4b_eager": run_gemma4_rollback_case(m_e, cfg_e, prefix, junk, ret, fmt="exact", delta_evict=False, device=device),
        "e4b_delta": run_gemma4_rollback_case(m_e, cfg_e, prefix, junk, ret, fmt="exact", delta_evict=True, device=device),
        "moe_eager": run_gemma4_rollback_case(m_m, cfg_m, prefix, junk, ret, fmt="exact", delta_evict=False, device=device),
        "moe_delta": run_gemma4_rollback_case(m_m, cfg_m, prefix, junk, ret, fmt="exact", delta_evict=True, device=device),
        "dense31b_eager": run_gemma4_rollback_case(m_d, cfg_d, prefix, junk, ret, fmt="exact", delta_evict=False, device=device),
        "dense31b_delta": run_gemma4_rollback_case(m_d, cfg_d, prefix, junk, ret, fmt="exact", delta_evict=True, device=device),
    }

    # Fix #4: Full RET query coverage (`1+16+64+512 = 593` rows/window x eager & delta x W1024/W512 = 2,372 rows!)
    prod_windows: dict[str, Any] = {}
    total_query_rows_verified = 0
    for w in (1024, 512):
        mw, cw = _build_tiny_unified(dtype=dtype, device=device, sliding_window=w, num_layers=2, seed=w)
        p1500 = [(i % 200) + 10 for i in range(1500)]
        j1200 = [((i * 7) % 200) + 10 for i in range(1200)]

        c_ora = DynamicCache(config=cw)
        _, c_ora = feed_tokens_gemma4(mw, p1500, c_ora, start_pos=0, device=device)
        ora_ref_state = _snapshot_storage_tensors(c_ora)
        ora_kv_hash = _hash_storage_kv(c_ora)

        for mode_name, use_delta in (("eager", False), ("delta", True)):
            c_min = DynamicCache(config=cw)
            _, c_min = feed_tokens_gemma4(mw, p1500, c_min, start_pos=0, device=device)
            mgr = Gemma4MinskyCacheManager(c_min, config=cw, fmt="exact", delta_evict=use_delta)
            mgr.push(saved_pos=1500)
            _, c_min = feed_tokens_gemma4(mw, j1200, c_min, start_pos=1500, device=device)
            _, _ = mgr.pop(device=device)
            mgr.uninstall_hooks()

            kv_d, pos_d = _max_storage_diff(ora_ref_state, c_min)
            restored_kv_hash = _hash_storage_kv(c_min)
            hf_retained_lo = 1500 - (w - 1)
            swa_len_after_pop = int(c_min.layers[0].keys.shape[-2])
            assert swa_len_after_pop == w - 1

            ret_checks: dict[str, Any] = {}
            for rlen in (1, 16, 64, 512):
                r_toks = [((i * 3) % 200) + 10 for i in range(rlen)]
                # Observe get_mask_sizes() BEFORE feeding RET!
                swa_mask_sz = list(c_min.layers[0].get_mask_sizes(rlen))
                ful_mask_sz = list(c_min.layers[1].get_mask_sizes(rlen))

                m_a = Gemma4MinskyCacheManager(c_ora, config=cw, fmt="exact")
                m_b = Gemma4MinskyCacheManager(c_min, config=cw, fmt="exact")
                m_a.push(saved_pos=1500)
                m_b.push(saved_pos=1500)
                la_all, _ = feed_tokens_gemma4(mw, r_toks, c_ora, start_pos=1500, device=device, return_full_logits=True)
                lb_all, _ = feed_tokens_gemma4(mw, r_toks, c_min, start_pos=1500, device=device, return_full_logits=True)
                assert la_all.shape[0] == rlen and lb_all.shape[0] == rlen
                met = _logit_metrics(la_all, lb_all)
                m_a.pop(device=device)
                m_b.pop(device=device)
                total_query_rows_verified += rlen
                ret_checks[str(rlen)] = {
                    "n_rows": rlen,
                    "max_abs": met["max_abs"],
                    "kl": met["kl"],
                    "top_match": met["top_match"],
                    "swa_mask_sizes": swa_mask_sz,
                    "full_mask_sizes": ful_mask_sz,
                }

            prod_windows[f"W{w}_{mode_name}"] = {
                "W": w,
                "mode": mode_name,
                "saved_pos": 1500,
                "junk_len": 1200,
                "hf_retained_span": [hf_retained_lo, 1500],
                "first_ret_attn_span": [hf_retained_lo, 1501],
                "swa_cached_len": swa_len_after_pop,
                "kv_hash_equal": (restored_kv_hash == ora_kv_hash),
                "kv_max_abs_diff": kv_d,
                "pos_drift": pos_d,
                "ret_checks": ret_checks,
            }
            del c_min
        del mw, c_ora

    return {
        "case_id": "G0-2_exact_dynamic_rollback_rope",
        "fixtures": fixtures,
        "production_windows": prod_windows,
        "total_ret_query_rows_verified": total_query_rows_verified,
    }


def _run_extent_allocator_case(W: int, P: int, L: int, J: int, depth: int, ret_len: int) -> tuple[bool, int, int]:
    """Fix #5: Genuine `P in {16,64}` simulation directly inside `BranchRelativeExtentAllocator`!"""
    alloc = BranchRelativeExtentAllocator(sliding_window=W, subpage_size=P, superpage_size=64)
    root = alloc.create_root(L)
    cur = root
    stack: list[tuple[Any, int]] = []

    for _ in range(depth):
        stack.append((cur, cur.absolute_next_position))
        cur = alloc.push_fork(cur)
        alloc.append_tokens(cur, J)

    max_ext_count = len(cur.global_extents)
    # Pop all `depth` frames, retiring each child root and verifying exact parent contiguous extents!
    for _ in range(depth):
        parent_root, exp_pos = stack.pop()
        alloc.retire_root(cur)
        alloc.advance_gpu_fence_and_reclaim()
        ok_g = alloc.verify_extents_contiguous_fast(parent_root.global_extents, 0, exp_pos)
        ok_s = alloc.verify_extents_contiguous_fast(parent_root.sliding_extents, max(0, exp_pos - W), exp_pos)
        if not (ok_g and ok_s):
            return False, max_ext_count, 1
        cur = parent_root

    # Append RET and verify final contiguous global & SWA spans!
    alloc.append_tokens(cur, ret_len)
    final_pos = L + ret_len
    ok_fg = alloc.verify_extents_contiguous_fast(cur.global_extents, 0, final_pos)
    ok_fs = alloc.verify_extents_contiguous_fast(cur.sliding_extents, max(0, final_pos - W), final_pos)
    alloc.retire_root(cur)
    alloc.advance_gpu_fence_and_reclaim()
    ok_clean = (
        ok_fg
        and ok_fs
        and alloc.payload_copy_bytes == 0
        and alloc.use_after_free_count == 0
        and alloc.unique_live_tokens() == 0
    )
    return ok_clean, max_ext_count, (0 if ok_clean else 1)


@torch.no_grad()
def run_g0_3_nesting_cartesian_commit(m_u: Any, cfg_u: Any, dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    # 1. Genuine 4,032-case Cartesian sweep directly through `BranchRelativeExtentAllocator` (P=16 vs P=64!)
    total_cases = 0
    passed_cases = 0
    dup_or_missing_total = 0
    p16_counts: dict[tuple[int, int, int, int, int], int] = {}
    p64_counts: dict[tuple[int, int, int, int, int], int] = {}

    for W in (512, 1024):
        l_vals = [W - 1, W, W + 1, 1500, 2047, 2048, 2049]
        j_vals = [1, 63, 64, 65, W - 1, W, W + 1, 1200, 4096]
        for P in (16, 64):
            for L in l_vals:
                for J in j_vals:
                    for depth in (1, 2, 4, 8):
                        for ret_len in (1, 16, 64, 512):
                            total_cases += 1
                            ok, ext_cnt, bad = _run_extent_allocator_case(W, P, L, J, depth, ret_len)
                            if ok:
                                passed_cases += 1
                            dup_or_missing_total += bad
                            key = (W, L, J, depth, ret_len)
                            if P == 16:
                                p16_counts[key] = ext_cnt
                            else:
                                p64_counts[key] = ext_cnt

    p16_vs_p64_distinct = sum(1 for k in p16_counts if p16_counts[k] != p64_counts[k])

    # 2. Reduced-model nested double-crop `1500 -> 2700 -> 3900 -> POP -> POP` (W=1024 & W=512)
    #    PLUS `4 × 1,200` nested children (`1500 -> 2700 -> 3900 -> 5100 -> 6300 -> POP×4`) with 6 interleaved post-POP writes!
    double_crop_results: dict[str, Any] = {}
    for W in (1024, 512):
        mw, cw = _build_tiny_unified(dtype=dtype, device=device, sliding_window=W, num_layers=2, seed=W + 7)
        p1500 = [(i % 200) + 10 for i in range(1500)]
        j_chunk = [((i * 5) % 200) + 10 for i in range(1200)]
        ret16 = [150 + (i % 20) for i in range(16)]

        c_ora = DynamicCache(config=cw)
        _, c_ora = feed_tokens_gemma4(mw, p1500, c_ora, start_pos=0, device=device)
        ref_state = _snapshot_storage_tensors(c_ora)
        l_ora, _ = feed_tokens_gemma4(mw, ret16, c_ora, start_pos=1500, device=device)

        # Depth-4 x 1,200 nested chain + 6 interleaved post-POP writes between pops!
        c_dc = DynamicCache(config=cw)
        _, c_dc = feed_tokens_gemma4(mw, p1500, c_dc, start_pos=0, device=device)
        mgr = Gemma4MinskyCacheManager(c_dc, config=cw, fmt="exact", delta_evict=True)
        cur_p = 1500
        for d_idx in range(4):
            mgr.push(saved_pos=cur_p, tag=f"nest4_{d_idx}")
            _, c_dc = feed_tokens_gemma4(mw, j_chunk, c_dc, start_pos=cur_p, device=device)
            cur_p += 1200
        # Pop 4 levels back to 1500, interleaving 6 fresh tokens after the first 3 pops!
        interleaved_writes_done = 0
        for pop_i in range(4):
            mgr.pop(device=device)
            if pop_i < 3:
                epos = get_gemma4_cache_seq_len(c_dc)
                _, c_dc = feed_tokens_gemma4(mw, [210, 211], c_dc, start_pos=epos, device=device)
                interleaved_writes_done += 2
        kv_d, pos_d = _max_storage_diff(ref_state, c_dc)
        l_dc, _ = feed_tokens_gemma4(mw, ret16, c_dc, start_pos=1500, device=device)
        met = _logit_metrics(l_ora, l_dc)
        double_crop_results[f"W{W}_depth4x1200"] = {
            "restored_swa_entries": int(c_dc.layers[0].keys.shape[-2]),
            "interleaved_post_pop_tokens": interleaved_writes_done,
            "kv_max_abs_diff": kv_d,
            "pos_drift": pos_d,
            "logit_max_abs": met["max_abs"],
        }
        del mw, c_ora, c_dc

    # 3. Pre-window 0 B undo, 4 cycles, inner COMMIT + outer POP, negative guards
    pre_win = run_gemma4_rollback_case(
        m_u, cfg_u, list(range(20, 30)), list(range(100, 104)), [150, 151, 152], fmt="exact", delta_evict=True, device=device
    )
    cycles4 = run_gemma4_rollback_case(
        m_u, cfg_u, list(range(20, 44)), list(range(100, 124)), [150, 151, 152], fmt="exact", delta_evict=True, cycles=4, device=device
    )

    p_ic = list(range(20, 44))
    c1, c2 = list(range(60, 80)), list(range(80, 100))
    c_ora_ic = DynamicCache(config=cfg_u)
    _, c_ora_ic = feed_tokens_gemma4(m_u, p_ic, c_ora_ic, start_pos=0, device=device)
    l_ora_ic, _ = feed_tokens_gemma4(m_u, [150, 151], c_ora_ic, start_pos=len(p_ic), device=device)

    c_ic = DynamicCache(config=cfg_u)
    _, c_ic = feed_tokens_gemma4(m_u, p_ic, c_ic, start_pos=0, device=device)
    mgr_ic = Gemma4MinskyCacheManager(c_ic, config=cfg_u, fmt="exact", delta_evict=True)
    mgr_ic.push(saved_pos=len(p_ic))
    _, c_ic = feed_tokens_gemma4(m_u, c1, c_ic, start_pos=len(p_ic), device=device)
    mgr_ic.push(saved_pos=len(p_ic) + len(c1))
    _, c_ic = feed_tokens_gemma4(m_u, c2, c_ic, start_pos=len(p_ic) + len(c1), device=device)
    mgr_ic.commit()
    mgr_ic.pop(device=device)
    l_ic, _ = feed_tokens_gemma4(m_u, [150, 151], c_ic, start_pos=len(p_ic), device=device)
    inner_commit_outer_pop_diff = _logit_metrics(l_ora_ic, l_ic)["max_abs"]

    neg_empty_pop = neg_empty_commit = neg_bad_pos = False
    try:
        mgr_ic.pop()
    except RuntimeError:
        neg_empty_pop = True
    try:
        mgr_ic.commit()
    except RuntimeError:
        neg_empty_commit = True
    try:
        mgr_ic.push(saved_pos=9999)
    except ValueError:
        neg_bad_pos = True

    return {
        "case_id": "G0-3_nesting_cartesian_4032_commit",
        "cartesian_total": total_cases,
        "cartesian_passed": passed_cases,
        "cartesian_dup_or_missing": dup_or_missing_total,
        "p16_vs_p64_distinct_cases": p16_vs_p64_distinct,
        "depth4_x1200_interleaved": double_crop_results,
        "pre_window_swa_bytes": pre_win["swa_bytes_peak"],
        "pre_window_max_abs": pre_win["step0_max_abs"],
        "cycles4_max_abs": cycles4["step0_max_abs"],
        "inner_commit_outer_pop_diff": inner_commit_outer_pop_diff,
        "negative_guards": {"empty_pop": neg_empty_pop, "empty_commit": neg_empty_commit, "bad_pos": neg_bad_pos},
    }


@torch.no_grad()
def run_g0_4_static_freeze_thaw(m_u: Any, cfg_u: Any, device: torch.device) -> dict[str, Any]:
    ret = [150, 151, 152, 153]
    garbage = list(range(180, 212))
    results: dict[str, Any] = {}

    for cache_kind in ("dynamic", "static"):
        for regime, prefix in (("partial", list(range(20, 30))), ("saturated", list(range(20, 44)))):
            for residency in ("hot", "cold_l"):
                c_src = StaticCache(config=cfg_u, max_cache_len=96) if cache_kind == "static" else DynamicCache(config=cfg_u)
                _, c_src = feed_tokens_gemma4(m_u, prefix, c_src, start_pos=0, device=device)
                mgr_src = Gemma4MinskyCacheManager(c_src, config=cfg_u, fmt="exact")
                snap = mgr_src.freeze_full_session(residency=residency)
                ref_logits, _ = feed_tokens_gemma4(m_u, ret, c_src, start_pos=len(prefix), device=device)

                c_dst = StaticCache(config=cfg_u, max_cache_len=96) if cache_kind == "static" else DynamicCache(config=cfg_u)
                _, c_dst = feed_tokens_gemma4(m_u, garbage, c_dst, start_pos=0, device=device)
                ptrs_before = {idx: (lyr.keys.data_ptr(), lyr.values.data_ptr()) for idx, lyr in iter_storage_layers(c_dst)}
                mgr_dst = Gemma4MinskyCacheManager(c_dst, config=cfg_u, fmt="exact")
                thaw_ms = mgr_dst.thaw_full_session(snap, device=device, verify_integrity=True)
                ptrs_after = {idx: (lyr.keys.data_ptr(), lyr.values.data_ptr()) for idx, lyr in iter_storage_layers(c_dst)}

                data_ptr_stable = (ptrs_before == ptrs_after) if cache_kind == "static" else True
                tail_nonzero = 0
                if cache_kind == "static":
                    for _idx, lyr in iter_storage_layers(c_dst):
                        vlen = min(int(getattr(lyr, "cumulative_length_int", lyr.cumulative_length.item())), int(lyr.max_cache_len))
                        if vlen < lyr.keys.shape[-2]:
                            tail_nonzero += int((lyr.keys[:, :, vlen:, :] != 0).sum().item())
                            tail_nonzero += int((lyr.values[:, :, vlen:, :] != 0).sum().item())

                thaw_logits, _ = feed_tokens_gemma4(m_u, ret, c_dst, start_pos=len(prefix), device=device)
                met = _logit_metrics(ref_logits, thaw_logits)
                results[f"{cache_kind}_{regime}_{residency}"] = {
                    "thaw_max_abs": met["max_abs"],
                    "thaw_kl": met["kl"],
                    "data_ptr_stable": data_ptr_stable,
                    "tail_nonzero_count": tail_nonzero,
                    "dma_event_synced": snap.dma_event_synced,
                    "thaw_ms": round(thaw_ms, 4),
                }

    # Fix #2: Atomic tamper controls — empty digest, 1-byte payload flip (late layer 11!), mm_span_cursor tamper, record_past tamper!
    c_t = DynamicCache(config=cfg_u)
    _, c_t = feed_tokens_gemma4(m_u, list(range(20, 44)), c_t, start_pos=0, device=device)
    snap_clean = Gemma4MinskyCacheManager(c_t, config=cfg_u, fmt="exact").freeze_full_session(residency="cold_l")

    def _expect_atomic_reject(bad_snap: Any) -> tuple[bool, bool]:
        c_target = DynamicCache(config=cfg_u)
        _, c_target = feed_tokens_gemma4(m_u, garbage, c_target, start_pos=0, device=device)
        pre_hash = _hash_storage_kv(c_target)
        rejected = False
        try:
            Gemma4MinskyCacheManager(c_target, config=cfg_u).thaw_full_session(bad_snap, device=device, verify_integrity=True)
        except SnapshotIntegrityError:
            rejected = True
        return rejected, (_hash_storage_kv(c_target) == pre_hash)

    # 1. Empty meta_sha256
    s_empty_meta = copy.deepcopy(snap_clean)
    s_empty_meta.meta_sha256 = ""
    rej_empty_meta, unt_empty_meta = _expect_atomic_reject(s_empty_meta)

    # 2. 1-byte flip on LAST layer (layer 11) -> proves atomic preflight (layers 0..10 NOT mutated!)
    s_bad_pay = copy.deepcopy(snap_clean)
    s_bad_pay.layer_snaps[11].keys_packed["data"].view(torch.uint8).reshape(-1)[0] ^= 0x01
    rej_pay, unt_pay = _expect_atomic_reject(s_bad_pay)

    # 3. `mm_span_cursor` tamper
    s_bad_mm = copy.deepcopy(snap_clean)
    s_bad_mm.mm_span_cursor += 1
    rej_mm, unt_mm = _expect_atomic_reject(s_bad_mm)

    # 4. `record_past` tamper
    s_bad_rp = copy.deepcopy(snap_clean)
    s_bad_rp.layer_snaps[0].record_past = not s_bad_rp.layer_snaps[0].record_past
    rej_rp, unt_rp = _expect_atomic_reject(s_bad_rp)

    return {
        "case_id": "G0-4_static_freeze_thaw_cold_l",
        "scenarios": results,
        "tamper_controls": {
            "empty_meta_rejected": rej_empty_meta,
            "empty_meta_cache_untouched": unt_empty_meta,
            "late_layer_payload_rejected": rej_pay,
            "late_layer_payload_cache_untouched": unt_pay,
            "mm_span_cursor_rejected": rej_mm,
            "mm_span_cursor_cache_untouched": unt_mm,
            "record_past_rejected": rej_rp,
            "record_past_cache_untouched": unt_rp,
        },
    }


def run_g0_5_kv_sharing_and_borrowing_heads(m_e: Any, cfg_e: Any, m_u: Any, cfg_u: Any, m_m: Any, cfg_m: Any, m_d: Any, cfg_d: Any, dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    e4b_cfg_path = sorted((Path.home() / ".cache/huggingface/hub/models--google--gemma-4-E4B-it/snapshots").glob("*/config.json"))[-1]
    e4b_tc = json.loads(e4b_cfg_path.read_text())["text_config"]
    first_shared = e4b_tc["num_hidden_layers"] - e4b_tc["num_kv_shared_layers"]
    prev_l = e4b_tc["layer_types"][:first_shared]
    real_swa_donor = len(prev_l) - 1 - prev_l[::-1].index("sliding_attention")
    real_global_donor = len(prev_l) - 1 - prev_l[::-1].index("full_attention")

    # 1. E4B borrower-only specialist suffix (`L6..11`) vs full rerun (`0.0` diff, `donor_kv_equal=True`)
    inp = torch.tensor([[20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]], dtype=torch.long, device=device)
    with torch.no_grad():
        m_e_spec = copy.deepcopy(m_e).eval()
        g_sp = torch.Generator(device="cpu").manual_seed(55)
        for lidx in range(6, 12):
            lyr = m_e_spec.model.layers[lidx]
            for lin in (lyr.self_attn.q_proj, lyr.mlp.down_proj):
                a = torch.randn((2, lin.weight.shape[1]), generator=g_sp, dtype=torch.float32) * 0.1
                b = torch.randn((lin.weight.shape[0], 2), generator=g_sp, dtype=torch.float32) * 0.1
                lin.weight.add_((b @ a).to(device=device, dtype=lin.weight.dtype))

        captured_l6: dict[str, Any] = {}
        h_pre6 = m_e.model.layers[6].register_forward_pre_hook(
            lambda _m, a, kw: captured_l6.update({"h_in": a[0].detach(), "mask_swa": kw.get("attention_mask"), "pos_ids": kw.get("position_ids")}),
            with_kwargs=True,
        )
        h_pre11 = m_e.model.layers[11].register_forward_pre_hook(
            lambda _m, a, kw: captured_l6.update({"mask_full": kw.get("attention_mask")}),
            with_kwargs=True,
        )
        c_base = DynamicCache(config=cfg_e)
        contract_e = get_model_forward_contract(m_e)
        try:
            out_base = m_e(input_ids=inp, **{contract_e["cache_kw"]: c_base}, use_cache=True, return_shared_kv_states=True)
        finally:
            h_pre6.remove()
            h_pre11.remove()
        base_logits = out_base.logits[0, -1].float()
        donor_hash_base = _hash_storage_kv(c_base)

        c_full = DynamicCache(config=cfg_e)
        out_full = m_e_spec(input_ids=inp, **{contract_e["cache_kw"]: c_full}, use_cache=True)
        full_spec_logits = out_full.logits[0, -1].float()
        donor_kv_equal = (donor_hash_base == _hash_storage_kv(c_full))

        h_in = captured_l6["h_in"]
        pos_ids = captured_l6["pos_ids"]
        emb = m_e_spec.model.embed_tokens(inp)
        ple = m_e_spec.model.project_per_layer_inputs(emb, m_e_spec.model.get_per_layer_inputs(inp, emb))
        pos_emb = {lt: m_e_spec.model.rotary_emb(h_in, pos_ids, lt) for lt in m_e_spec.model.unique_layer_types}
        masks = {"sliding_attention": captured_l6["mask_swa"], "full_attention": captured_l6["mask_full"]}
        h_cur = h_in
        for lidx in range(6, 12):
            lt = cfg_e.layer_types[lidx]
            h_cur = m_e_spec.model.layers[lidx](
                h_cur,
                ple[:, :, lidx, :],
                shared_kv_states=out_base.shared_kv_states,
                position_embeddings=pos_emb[lt],
                attention_mask=masks[lt],
                position_ids=pos_ids,
                **{contract_e["cache_kw"]: None},
            )
        suf_logits = m_e_spec.lm_head(m_e_spec.model.norm(h_cur))
        if cfg_e.final_logit_softcapping:
            suf_logits = torch.tanh(suf_logits / cfg_e.final_logit_softcapping) * cfg_e.final_logit_softcapping
        suffix_full_diff = float((suf_logits[0, -1].float() - full_spec_logits).abs().max().item())
        head_change = float((full_spec_logits - base_logits).abs().max().item())

    # 2. Fix #6: Detached-residual pure donor-KV gradient flow check!
    #    Detaching `args[0]` entering borrower layer 6 eliminates residual-highway gradients completely,
    #    proving 100% pure gradient flow through shared donor K/V tensors alone!
    def _pure_donor_kv_grad_probe(freeze_donor: bool) -> dict[str, Any]:
        mg = copy.deepcopy(m_e).to(device=device, dtype=torch.float32).train()
        for p in mg.parameters():
            p.requires_grad_(False)
        mg.model.layers[6].self_attn.q_proj.weight.requires_grad_(True)
        for dl in (4, 5):
            mg.model.layers[dl].self_attn.k_proj.weight.requires_grad_(not freeze_donor)
            mg.model.layers[dl].self_attn.v_proj.weight.requires_grad_(not freeze_donor)

        out_l6: list[torch.Tensor] = []
        # Detach residual stream entering borrower layer 6 while keeping `shared_kv_states` attached!
        h_det = mg.model.layers[6].register_forward_pre_hook(
            lambda _m, a, kw: ((a[0].detach(),) + a[1:], kw), with_kwargs=True
        )
        h_cap = mg.model.layers[6].register_forward_hook(lambda _m, _i, o: out_l6.append(o[0] if isinstance(o, tuple) else o))
        try:
            _ = mg(input_ids=inp[:, :8], use_cache=False)
        finally:
            h_det.remove()
            h_cap.remove()
        loss = out_l6[0].pow(2).mean()
        loss.backward()
        k4g = mg.model.layers[4].self_attn.k_proj.weight.grad
        v4g = mg.model.layers[4].self_attn.v_proj.weight.grad
        return {
            "freeze_donor": freeze_donor,
            "residual_detached": True,
            "donor_k4_grad_norm": None if k4g is None else float(k4g.norm().item()),
            "donor_v4_grad_norm": None if v4g is None else float(v4g.norm().item()),
        }

    grad_enabled = _pure_donor_kv_grad_probe(freeze_donor=False)
    grad_frozen = _pure_donor_kv_grad_probe(freeze_donor=True)

    # 3. Fix #6: REAL Read-Only 4-Layer KV-Borrowing Head using scaled dot-product Q-K attention
    #    over full `[0,p)` & `[max(0,p-W),p)` donor KV tensors AND actual `h[p-1]` target hidden anchor!
    class _RealBorrowing4LayerHead(nn.Module):
        def __init__(self, hidden_size: int, swa_head_dim: int, global_head_dim: int, num_swa_kv: int, num_global_kv: int, vocab_size: int, seed_head: int):
            super().__init__()
            g = torch.Generator().manual_seed(seed_head)
            self.bridge = nn.Linear(2 * hidden_size, hidden_size, bias=False)
            self.q_projs = nn.ModuleList([
                nn.Linear(hidden_size, (num_global_kv * global_head_dim) if i == 3 else (num_swa_kv * swa_head_dim), bias=False)
                for i in range(4)
            ])
            self.o_projs = nn.ModuleList([
                nn.Linear((num_global_kv * global_head_dim) if i == 3 else (num_swa_kv * swa_head_dim), hidden_size, bias=False)
                for i in range(4)
            ])
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            for p in self.parameters():
                p.data.copy_(torch.randn(p.shape, generator=g) * 0.05)

        def persistent_kv_bytes(self) -> int:
            # Verify ZERO persistent KV cache tensors/buffers exist on the borrowing head!
            total = 0
            for attr in ("keys", "values", "key_cache", "value_cache", "past_key_values", "cache"):
                val = getattr(self, attr, None)
                if isinstance(val, torch.Tensor):
                    total += val.numel() * val.element_size()
            return total

        @torch.no_grad()
        def score_readonly(self, tok_emb: torch.Tensor, target_h_last: torch.Tensor, shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
            # Real read-only cross-attention over donor K/V tensors `[B, H_kv, L_kv, D_head]`!
            x = self.bridge(torch.cat([tok_emb, target_h_last], dim=-1)).unsqueeze(1)  # [B, 1, D]
            for i, (qp, op) in enumerate(zip(self.q_projs, self.o_projs)):
                lt = "full_attention" if i == 3 else "sliding_attention"
                k_d, v_d = shared_kv[lt]  # [B, H_kv, L_kv, D_h]
                bsz, h_kv, _l_kv, d_h = k_d.shape
                q = qp(x).view(bsz, 1, h_kv, d_h).transpose(1, 2)  # [B, H_kv, 1, D_h]
                attn_out = F.scaled_dot_product_attention(q.float(), k_d.float(), v_d.float(), is_causal=False)
                attn_out = attn_out.transpose(1, 2).reshape(bsz, 1, h_kv * d_h).to(x.dtype)
                x = x + op(attn_out)
            return self.lm_head(x.squeeze(1))

    head_paths: dict[str, Any] = {}
    for name, mdl, cfg in (("unified", m_u, cfg_u), ("moe", m_m, cfg_m), ("dense31b", m_d, cfg_d)):
        with torch.no_grad():
            c_t = DynamicCache(config=cfg)
            ctract = get_model_forward_contract(mdl)
            p_ids = list(range(20, 44))
            _, c_t = feed_tokens_gemma4(mdl, p_ids, c_t, start_pos=0, device=device)

            # Capture ACTUAL final-norm target hidden state `h[p-1]` via forward hook on `mdl.model.norm`!
            cap_h: list[torch.Tensor] = []
            h_norm = mdl.model.norm.register_forward_hook(lambda _m, _i, o: cap_h.append(o.detach()))
            inp1 = torch.tensor([[150]], dtype=torch.long, device=device)
            pos1 = torch.tensor([[len(p_ids)]], dtype=torch.long, device=device)
            try:
                out1 = mdl(input_ids=inp1, position_ids=pos1, **{ctract["cache_kw"]: c_t}, use_cache=True, return_shared_kv_states=True)
            finally:
                h_norm.remove()
            target_h_anchor = cap_h[0][:, -1, :].float()
            tok_e = mdl.model.embed_tokens(inp1)[:, -1, :].float()
            assert not torch.allclose(target_h_anchor, tok_e), "Anchor h[p-1] must be actual target hidden state, not tok_e!"
            donor_hash_before = _hash_storage_kv(c_t)

            k_swa_donor = out1.shared_kv_states["sliding_attention"][0]
            k_full_donor = out1.shared_kv_states["full_attention"][0]
            n_s_kv, d_s_h = int(k_swa_donor.shape[1]), int(k_swa_donor.shape[3])
            n_g_kv, d_g_h = int(k_full_donor.shape[1]), int(k_full_donor.shape[3])
            head_a = _RealBorrowing4LayerHead(cfg.hidden_size, d_s_h, d_g_h, n_s_kv, n_g_kv, cfg.vocab_size, 101).to(device)
            head_b = _RealBorrowing4LayerHead(cfg.hidden_size, d_s_h, d_g_h, n_s_kv, n_g_kv, cfg.vocab_size, 202).to(device)
            la1 = head_a.score_readonly(tok_e, target_h_anchor, out1.shared_kv_states)
            lb = head_b.score_readonly(tok_e, target_h_anchor, out1.shared_kv_states)
            la2 = head_a.score_readonly(tok_e, target_h_anchor, out1.shared_kv_states)
            donor_hash_after = _hash_storage_kv(c_t)
            l_cont, _ = feed_tokens_gemma4(mdl, [151, 152], c_t, start_pos=len(p_ids) + 1, device=device)

            c_ora = DynamicCache(config=cfg)
            _, c_ora = feed_tokens_gemma4(mdl, p_ids, c_ora, start_pos=0, device=device)
            _, c_ora = feed_tokens_gemma4(mdl, [150], c_ora, start_pos=len(p_ids), device=device)
            l_ora, _ = feed_tokens_gemma4(mdl, [151, 152], c_ora, start_pos=len(p_ids) + 1, device=device)

            head_paths[name] = {
                "donor_swa_kv_len": int(out1.shared_kv_states["sliding_attention"][0].shape[-2]),
                "donor_full_kv_len": int(out1.shared_kv_states["full_attention"][0].shape[-2]),
                "anchor_distinct_from_tok_emb": True,
                "head_a_to_b_change": float((la1 - lb).abs().max().item()),
                "head_a_roundtrip_diff": float((la1 - la2).abs().max().item()),
                "donor_hash_unchanged": (donor_hash_before == donor_hash_after),
                "assistant_persistent_kv_bytes": head_a.persistent_kv_bytes() + head_b.persistent_kv_bytes(),
                "target_continuation_diff": float((l_cont.float() - l_ora.float()).abs().max().item()),
            }

    return {
        "case_id": "G0-5_kv_sharing_ple_grads_borrowing",
        "real_e4b_donors": {"first_shared": first_shared, "swa_donor": real_swa_donor, "global_donor": real_global_donor},
        "e4b_suffix_vs_full_diff": suffix_full_diff,
        "e4b_suffix_head_change": head_change,
        "e4b_donor_kv_equal": donor_kv_equal,
        "donor_grad_enabled": grad_enabled,
        "donor_grad_frozen": grad_frozen,
        "borrowing_4layer_heads": head_paths,
    }


def run_g0_6_global_scalar_fold() -> dict[str, Any]:
    # Fix #7: STRICT local GGUF verification (NO silent synthetic fallback!) + honest 5/5 local vs 18/18 external separation!
    if not LOCAL_26B_GGUF.exists():
        return {
            "case_id": "G0-6_global_scalar_fold_4mode",
            "local_gguf_present": False,
            "error": f"Required local GGUF missing: {LOCAL_26B_GGUF}",
        }

    raw = read_gguf_global_knorm_tensors(LOCAL_26B_GGUF)
    tensors = raw["tensors"]
    # Test default `numerical_qualified=False` MUST refuse Mode 2 (fail-closed!)
    mode2_unqual = validate_global_knorm_and_select_mode(
        tensors, head_dim=512, expected_concat_sha256=EXPECTED_26B_KNORM_SHA256, requested_mode=2
    )
    # Explicit `numerical_qualified=True` enables Mode 2 on validated 26B GGUF!
    mode2_qual = validate_global_knorm_and_select_mode(
        tensors, head_dim=512, expected_concat_sha256=EXPECTED_26B_KNORM_SHA256, requested_mode=2, numerical_qualified=True
    )
    sample_c = mode2_qual["per_layer"][sorted(tensors.keys())[0]]["scalar_c"]
    fp64_id = verify_scalar_fold_fp64_identity(sample_c, head_dim=512, partial_rotary_factor=0.25)

    # Negative controls: 1 altered unrotated channel, 1 altered rotated pair, nonfinite, SHA mismatch, wrong head_dim, empty dict!
    base_k = {k: v.clone() for k, v in tensors.items()}
    first_l = sorted(base_k.keys())[0]

    neg1_k = {k: v.clone() for k, v in base_k.items()}
    neg1_k[first_l][100] += 0.01
    r_neg1 = validate_global_knorm_and_select_mode(neg1_k, head_dim=512, requested_mode=2, numerical_qualified=True)

    neg2_k = {k: v.clone() for k, v in base_k.items()}
    neg2_k[first_l][0] += 0.01
    r_neg2 = validate_global_knorm_and_select_mode(neg2_k, head_dim=512, requested_mode=2, numerical_qualified=True)

    neg3_k = {k: v.clone() for k, v in base_k.items()}
    neg3_k[first_l][10] = float("nan")
    r_neg3 = validate_global_knorm_and_select_mode(neg3_k, head_dim=512, requested_mode=2, numerical_qualified=True)

    r_neg4 = validate_global_knorm_and_select_mode(
        base_k, head_dim=512, expected_concat_sha256="0" * 64, requested_mode=2, numerical_qualified=True
    )
    r_neg5_dim = validate_global_knorm_and_select_mode(
        {5: torch.full((256,), 0.0625)}, head_dim=256, requested_mode=2, numerical_qualified=True
    )
    r_neg6_empty = validate_global_knorm_and_select_mode({}, head_dim=512, requested_mode=2, numerical_qualified=True)

    r_mode3 = validate_global_knorm_and_select_mode(neg1_k, head_dim=512, requested_mode=3, numerical_qualified=True)
    mode3_ok = (
        r_mode3["selected_mode"] == 3
        and r_mode3["layer_modes"][first_l] == 0
        and all(m == 2 for li, m in r_mode3["layer_modes"].items() if li != first_l)
    )

    return {
        "case_id": "G0-6_global_scalar_fold_4mode",
        "local_gguf_present": True,
        "local_binary_verified": {
            "model": "google/gemma-4-26B-A4B-it-Q5_K_M.gguf",
            "n_global_layers_verified_locally": raw["n_global_knorm"],
            "layer_indices": raw["layer_indices"],
            "concat_f32_sha256": raw["concat_f32_sha256"],
            "sha_matches_pass1": (raw["concat_f32_sha256"] == EXPECTED_26B_KNORM_SHA256),
            "all_scalar_constant": mode2_qual["all_scalar_constant"],
            "max_scalar_c": max(v["scalar_c"] for v in mode2_qual["per_layer"].values()),
            "default_unqualified_selected_mode": mode2_unqual["selected_mode"],
            "qualified_selected_mode": mode2_qual["selected_mode"],
        },
        "external_rev2_hf_range_metadata": {
            "verified_locally_in_gate0": False,
            "source": "docs/MINSKY_GEMMA4_FIT_AND_FRONTIER_SPEC.md Rev 2 HF HTTP-Range audit",
            "n_global_layers_external": 18,
            "models": {"12B": 8, "31B": 10},
        },
        "fp64_identity": fp64_id,
        "negative_controls": {
            "default_unqualified_refused_mode2": (mode2_unqual["selected_mode"] != 2),
            "neg1_channel_mode": r_neg1["selected_mode"],
            "neg2_rot_pair_mode": r_neg2["selected_mode"],
            "neg3_nonfinite_mode": r_neg3["selected_mode"],
            "neg4_sha_mismatch_mode": r_neg4["selected_mode"],
            "neg5_wrong_head_dim_mode": r_neg5_dim["selected_mode"],
            "neg6_empty_dict_mode": r_neg6_empty["selected_mode"],
            "mode3_mixed_ok": mode3_ok,
        },
    }


@torch.no_grad()
def run_g0_7_moe_routing_stability(m_m: Any, cfg_m: Any, device: torch.device) -> dict[str, Any]:
    # Fix #8: Full 20-position (`120`-slot) MoE router trace across eager_exact, delta_exact, cold_l, eager_q8, delta_q8, q8_clean_ids
    #         + direct chronological packed Q8 `(qs, scales)` & KV equality (full eviction vs partial eviction)
    #         + margin cert on OBSERVED live `z_q8 - z_ora` router perturbations!
    prefix = list(range(20, 44))
    junk_full = list(range(100, 124))   # 24 > W-1=15 (full SWA eviction)
    junk_part = list(range(100, 106))   # 6 < W-1=15 (partial eviction -> delta keeps 9 native survivors!)
    ret20 = [150 + (i % 40) for i in range(20)]  # 20 positions x 6 layers = 120 router slots!

    def _run_arm(mode: str, junk_toks: list[int], *, force_clean_ids: dict[int, torch.Tensor] | None = None):
        c = DynamicCache(config=cfg_m)
        _, c = feed_tokens_gemma4(m_m, prefix, c, start_pos=0, device=device)
        mgr = Gemma4MinskyCacheManager(
            c, config=cfg_m, fmt=("q8_0" if "q8" in mode else "exact"), delta_evict=("delta" in mode)
        )
        popped_snap = None
        if mode == "oracle":
            pass
        elif mode == "cold_l":
            snap = mgr.freeze_full_session(residency="cold_l")
            _, c = feed_tokens_gemma4(m_m, junk_toks, c, start_pos=len(prefix), device=device)
            mgr.thaw_full_session(snap, device=device, verify_integrity=True)
        else:
            mgr.push(saved_pos=len(prefix))
            _, c = feed_tokens_gemma4(m_m, junk_toks, c, start_pos=len(prefix), device=device)
            popped_snap, _ = mgr.pop(device=device)

        post_pop_kv = _snapshot_storage_tensors(c)

        records: dict[int, dict[str, torch.Tensor]] = {}
        orig_fwds: dict[int, Any] = {}
        for lidx, lyr in enumerate(m_m.model.layers):
            rtr = lyr.router
            orig_fwds[lidx] = rtr.forward

            def _make_rtr(li: int, r_obj: Any, base_fwd: Any):
                def _wrapped(hs: torch.Tensor):
                    hs_n = r_obj.norm(hs) * r_obj.scale * r_obj.scalar_root_size
                    z = r_obj.proj(hs_n)
                    probs = F.softmax(z, dim=-1, dtype=torch.float32)
                    if force_clean_ids is not None and li in force_clean_ids:
                        tk_idx = force_clean_ids[li].to(device=z.device)
                        tk_w = probs.gather(-1, tk_idx)
                        tk_w = tk_w / tk_w.sum(dim=-1, keepdim=True)
                        tk_w = tk_w * r_obj.per_expert_scale[tk_idx]
                    else:
                        probs, tk_w, tk_idx = base_fwd(hs)
                    records[li] = {
                        "z": z.detach().float().cpu(),
                        "probs": probs.detach().float().cpu(),
                        "idx": tk_idx.detach().cpu(),
                        "w": tk_w.detach().float().cpu(),
                    }
                    return probs, tk_w, tk_idx

                return _wrapped

            rtr.forward = _make_rtr(lidx, rtr, orig_fwds[lidx])

        try:
            logits, _ = feed_tokens_gemma4(m_m, ret20, c, start_pos=len(prefix), device=device)
        finally:
            for lidx, orig in orig_fwds.items():
                m_m.model.layers[lidx].router.forward = orig
            mgr.uninstall_hooks()

        return logits, records, post_pop_kv, popped_snap

    l_ora, rec_ora, kv_ora, _ = _run_arm("oracle", junk_full)
    l_ee, rec_ee, _, _ = _run_arm("eager_exact", junk_full)
    l_de, rec_de, _, _ = _run_arm("delta_exact", junk_full)
    l_cl, rec_cl, _, _ = _run_arm("cold_l", junk_full)
    l_q8e, rec_q8e, kv_q8e_full, snap_q8e_full = _run_arm("eager_q8", junk_full)
    l_q8d, rec_q8d, kv_q8d_full, snap_q8d_full = _run_arm("delta_q8", junk_full)
    clean_ids = {li: r["idx"] for li, r in rec_ora.items()}
    l_q8f, _, _, _ = _run_arm("eager_q8", junk_full, force_clean_ids=clean_ids)

    # Partial eviction comparison (junk=6 < W-1=15): delta_q8 keeps 9 native survivors exact (0.0 diff on [6:15])!
    _, _, kv_q8e_part, _ = _run_arm("eager_q8", junk_part)
    _, _, kv_q8d_part, _ = _run_arm("delta_q8", junk_part)
    partial_delta_survivors_exact_diff = max(
        float((kv_q8d_part[li][0][:, :, 6:, :].float() - kv_ora[li][0][:, :, 6:, :].float()).abs().max().item())
        for li in range(5)
    )
    partial_eager_survivors_quant_diff = max(
        float((kv_q8e_part[li][0][:, :, 6:, :].float() - kv_ora[li][0][:, :, 6:, :].float()).abs().max().item())
        for li in range(5)
    )

    # Direct full-eviction reconstructed KV & packed Q8 `(qs, scales)` comparison (eager_q8 vs delta_q8)!
    full_evict_kv_diff = max(
        max(
            float((kv_q8e_full[li][0].float() - kv_q8d_full[li][0].float()).abs().max().item()),
            float((kv_q8e_full[li][1].float() - kv_q8d_full[li][1].float()).abs().max().item()),
        )
        for li in range(5)
    )
    # Compare RAW stored Q8_0 packed `(qs, scales)` blocks directly across ALL 5 SWA layers (both K and V)
    # between eager_q8 (`keys_packed`/`values_packed`) and delta_q8 (`delta_evicted_k`/`delta_evicted_v`),
    # with ZERO re-packing! (head_dim == 32 == Q8 block_size, so per-token blocks are invariant to chunking.)
    assert snap_q8e_full is not None and snap_q8d_full is not None
    packed_blocks_identical = True
    for li in range(5):
        ls_e = snap_q8e_full.layer_snaps[li]
        ls_d = snap_q8d_full.layer_snaps[li]
        assert ls_e.keys_packed is not None and ls_e.values_packed is not None and len(ls_d.delta_evicted_k) > 0
        for e_pkg, d_chunks in ((ls_e.keys_packed, ls_d.delta_evicted_k), (ls_e.values_packed, ls_d.delta_evicted_v)):
            e_shape = tuple(int(x) for x in e_pkg["shape"])
            e_qs = e_pkg["qs"].cpu().view(*e_shape)
            e_sc = e_pkg["scales"].cpu().view(e_shape[0], e_shape[1], e_shape[2], 1)
            d_qs = torch.cat([ch["qs"].cpu().view(*ch["shape"]) for ch in d_chunks], dim=2)
            d_sc = torch.cat([ch["scales"].cpu().view(ch["shape"][0], ch["shape"][1], ch["shape"][2], 1) for ch in d_chunks], dim=2)
            if not (torch.equal(e_qs, d_qs) and torch.equal(e_sc, d_sc)):
                packed_blocks_identical = False
        if not (torch.equal(kv_q8e_full[li][0], kv_q8d_full[li][0]) and torch.equal(kv_q8e_full[li][1], kv_q8d_full[li][1])):
            packed_blocks_identical = False

    def _compare_router(ra: dict[int, dict[str, torch.Tensor]], rb: dict[int, dict[str, torch.Tensor]]) -> dict[str, Any]:
        changed_sets = 0
        changed_ordered = 0
        total = 0
        max_p_diff = 0.0
        max_w_diff = 0.0
        for li in sorted(ra.keys()):
            ia, ib = ra[li]["idx"], rb[li]["idx"]
            max_p_diff = max(max_p_diff, float((ra[li]["probs"] - rb[li]["probs"]).abs().max().item()))
            max_w_diff = max(max_w_diff, float((ra[li]["w"] - rb[li]["w"]).abs().max().item()))
            for t in range(ia.shape[0]):
                total += 1
                if ia[t].tolist() != ib[t].tolist():
                    changed_ordered += 1
                if set(ia[t].tolist()) != set(ib[t].tolist()):
                    changed_sets += 1
        return {
            "total_slots": total,
            "changed_sets": changed_sets,
            "changed_ordered": changed_ordered,
            "max_prob_diff": max_p_diff,
            "max_weight_diff": max_w_diff,
        }

    cmp_ee = _compare_router(rec_ora, rec_ee)
    cmp_de = _compare_router(rec_ora, rec_de)
    cmp_cl = _compare_router(rec_ora, rec_cl)
    cmp_q8 = _compare_router(rec_ora, rec_q8e)
    kl_q8 = _logit_metrics(l_ora, l_q8e)["kl"]
    kl_q8_forced = _logit_metrics(l_ora, l_q8f)["kl"]

    # Run margin cert DIRECTLY on OBSERVED live `z_q8 - z_ora` perturbations across all 120 slots!
    z_ora_all = torch.cat([rec_ora[li]["z"] for li in sorted(rec_ora.keys())], dim=0)
    z_q8_all = torch.cat([rec_q8e[li]["z"] for li in sorted(rec_q8e.keys())], dim=0)
    obs_cert = certify_router_stability(z_ora_all, z_q8_all - z_ora_all, top_k=cfg_m.top_k_experts)

    bf_26b = BoundedFrameRouterBias(num_layers=30, num_experts=128, alpha=0.25)
    with torch.no_grad():
        bf_26b.u.uniform_(-1.0, 1.0)
    zero_mean_abs = float(bf_26b.bias_for_layer(0).mean().abs().item())

    return {
        "case_id": "G0-7_moe_routing_stability_cold_q",
        "total_token_layer_slots": cmp_q8["total_slots"],
        "eager_exact_router": cmp_ee,
        "delta_exact_router": cmp_de,
        "cold_l_router": cmp_cl,
        "q8_router": cmp_q8,
        "exact_logit_max_abs": max(_logit_metrics(l_ora, l_ee)["max_abs"], _logit_metrics(l_ora, l_de)["max_abs"], _logit_metrics(l_ora, l_cl)["max_abs"]),
        "q8_kl": kl_q8,
        "q8_clean_ids_kl": kl_q8_forced,
        "q8_kl_amplification_ratio": round(kl_q8 / max(kl_q8_forced, 1e-12), 2),
        "full_evict_q8_eager_vs_delta_kv_diff": full_evict_kv_diff,
        "full_evict_q8_packed_blocks_identical": packed_blocks_identical,
        "partial_evict_delta_survivors_exact_diff": partial_delta_survivors_exact_diff,
        "partial_evict_eager_survivors_quant_diff": partial_eager_survivors_quant_diff,
        "router_bias_26b_bytes": bf_26b.payload_bytes_bf16(),
        "router_bias_zero_mean_abs": zero_mean_abs,
        "observed_live_margin_cert": obs_cert,
    }


@torch.no_grad()
def run_g0_8_multimodal_replay_logp(m_u: Any, cfg_u: Any, device: torch.device) -> dict[str, Any]:
    # 1. Explicit per-example BidirectionalSpanTracker (NO trailing heuristic: closed vision span stays closed across PUSH/POP!)
    tracker = BidirectionalSpanTracker(batch_size=1)
    c_span = DynamicCache(config=cfg_u)
    _, c_span = feed_tokens_gemma4(m_u, list(range(20, 26)), c_span, start_pos=0, device=device)
    tracker.append_tokens([0, 0, 0, 0, 0, 0])
    mgr_span = Gemma4MinskyCacheManager(c_span, config=cfg_u, fmt="exact", span_tracker=tracker)

    _, c_span = feed_tokens_gemma4(m_u, [40, 41], c_span, start_pos=6, device=device)
    tracker.append_tokens([1, 1], close_vision_spans=False)
    blocked_img = False
    try:
        mgr_span.push()
    except BidirectionalVisionBlockError:
        blocked_img = True

    # Explicitly close image span (even though last token is type 1!) -> PUSH MUST NOW SUCCEED & stay closed after POP!
    tracker.close_vision_span()
    s_closed = mgr_span.push()
    _, c_span = feed_tokens_gemma4(m_u, [42, 43], c_span, start_pos=8, device=device)
    tracker.append_tokens([2, 2], close_vision_spans=False)
    blocked_vid = False
    try:
        mgr_span.push()
    except BidirectionalVisionBlockError:
        blocked_vid = True
    mgr_span.pop(device=device)
    closed_span_stayed_closed = (not tracker.has_open_bidirectional_span()) and (s_closed.saved_pos == 8)

    # Audio (type 3) strictly causal -> audio_false_blocks == 0!
    _, c_span = feed_tokens_gemma4(m_u, [50, 51, 52], c_span, start_pos=8, device=device)
    tracker.append_tokens([3, 3, 3])
    audio_false_blocks = 0
    try:
        s_aud = mgr_span.push()
        mgr_span.commit()
        audio_push_pos = s_aud.saved_pos
    except BidirectionalVisionBlockError:
        audio_false_blocks += 1
        audio_push_pos = -1

    # Dedicated mask semantics
    mm_seq = torch.tensor([[0, 1, 1, 1, 0, 3, 3, 0]], dtype=torch.long)
    pos_seq = torch.arange(8, dtype=torch.long).unsqueeze(0)
    masks_check = create_explicit_gemma4_masks(
        q_positions=pos_seq, kv_positions_full=pos_seq, kv_positions_swa=pos_seq,
        sliding_window=16, mm_token_type_ids_full=mm_seq, use_bidirectional_vision=True, dtype=torch.float32,
    )
    swa_m = masks_check["sliding_attention"][0, 0]
    ful_m = masks_check["full_attention"][0, 0]

    # 2. Fix #9 (G0-8): REAL `create_explicit_gemma4_masks` connected into 2-screenshot child poison test!
    #    Proves BOTH nonzero child logit shift under real vision masks AND `0.0` parent rollback diff!
    parent_ids = list(range(20, 44))
    shot_a = [60 + (i % 10) for i in range(24)]
    shot_b = [200 + (i % 10) for i in range(24)]
    ret_ids = [150, 151, 152, 153]
    mdtype = next(m_u.parameters()).dtype

    def _run_child_screenshot_with_real_masks(shot_tokens: list[int]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        tr = BidirectionalSpanTracker(batch_size=1)
        c = DynamicCache(config=cfg_u)
        _, c = feed_tokens_gemma4(m_u, parent_ids, c, start_pos=0, device=device)
        tr.append_tokens([0] * len(parent_ids))
        mg = Gemma4MinskyCacheManager(c, config=cfg_u, fmt="exact", delta_evict=True, span_tracker=tr)
        mg.push(saved_pos=len(parent_ids))

        # Child ingests vision block (types 1..1 + closing text 0, 0) WITH explicit bidirectional SWA / causal Global masks!
        child_mm = [1] * (len(shot_tokens) - 2) + [0, 0]
        tr.append_tokens(child_mm)
        q_pos = torch.arange(len(parent_ids), len(parent_ids) + len(shot_tokens), device=device).unsqueeze(0)
        kv_full_pos = torch.arange(0, len(parent_ids) + len(shot_tokens), device=device).unsqueeze(0)
        swa_len_now = int(c.layers[0].keys.shape[-2])
        swa_lo = len(parent_ids) - swa_len_now
        kv_swa_pos = torch.arange(swa_lo, len(parent_ids) + len(shot_tokens), device=device).unsqueeze(0)
        child_masks = create_explicit_gemma4_masks(
            q_positions=q_pos,
            kv_positions_full=kv_full_pos,
            kv_positions_swa=kv_swa_pos,
            sliding_window=cfg_u.sliding_window,
            mm_token_type_ids_full=tr.tensor(device=device),
            use_bidirectional_vision=True,
            dtype=mdtype,
        )
        l_child, c = feed_tokens_gemma4(
            m_u, shot_tokens, c, start_pos=len(parent_ids), device=device, attention_mask=child_masks
        )
        mg.pop(device=device)
        l_parent, _ = feed_tokens_gemma4(m_u, ret_ids, c, start_pos=len(parent_ids), device=device)
        return l_child, l_parent, list(tr.history[0])

    lc_a, lp_a, hist_a = _run_child_screenshot_with_real_masks(shot_a)
    lc_b, lp_b, hist_b = _run_child_screenshot_with_real_masks(shot_b)
    child_vision_shift = float((lc_a.float() - lc_b.float()).abs().max().item())
    poison_diff = float((lp_a.float() - lp_b.float()).abs().max().item())

    # 3. MultimodalCausalSegment with actual multimodal IDs + ACTUAL behavior sampling (`torch.multinomial`)!
    prompt = list(range(20, 32))
    prompt_mm = [0, 0, 1, 1, 1, 1, 0, 0, 3, 3, 0, 0]
    q_p = torch.arange(len(prompt), device=device).unsqueeze(0)
    p_masks = create_explicit_gemma4_masks(
        q_positions=q_p, kv_positions_full=q_p, kv_positions_swa=q_p,
        sliding_window=cfg_u.sliding_window, mm_token_type_ids_full=torch.tensor([prompt_mm], device=device),
        use_bidirectional_vision=True, dtype=mdtype,
    )
    c_roll = DynamicCache(config=cfg_u)
    l_cur, c_roll = feed_tokens_gemma4(m_u, prompt, c_roll, start_pos=0, device=device, attention_mask=p_masks)
    gen_ids: list[int] = []
    roll_lps: list[float] = []
    temp = 0.90
    g_samp = torch.Generator(device="cpu").manual_seed(808)
    for step in range(8):
        lp_vec = compute_softcapped_behavior_logprobs(l_cur, temperature=temp, top_p=1.0, already_capped=True)
        probs = torch.exp(lp_vec.cpu())
        nxt = int(torch.multinomial(probs, num_samples=1, generator=g_samp).item())
        gen_ids.append(nxt)
        roll_lps.append(float(lp_vec[nxt].item()))
        l_cur, c_roll = feed_tokens_gemma4(m_u, [nxt], c_roll, start_pos=len(prompt) + step, device=device)

    seg = MultimodalCausalSegment(
        token_ids=prompt + gen_ids,
        mm_token_type_ids=prompt_mm + [0] * len(gen_ids),
        position_ids=list(range(len(prompt) + len(gen_ids))),
        loss_mask=[0] * len(prompt) + [1] * len(gen_ids),
        rollout_logprobs=[0.0] * len(prompt) + roll_lps,
        adapter_epoch="stock",
        router_epoch="base",
        temperature=temp,
        top_p=1.0,
        softcap=cfg_u.final_logit_softcapping,
        kind="final_root",
    )
    c_rep = DynamicCache(config=cfg_u)
    l_rep, c_rep = feed_tokens_gemma4(m_u, prompt, c_rep, start_pos=0, device=device, attention_mask=p_masks)
    max_abs_logratio = 0.0
    for step, (tid, old_lp) in enumerate(zip(gen_ids, roll_lps)):
        lp_new = compute_softcapped_behavior_logprobs(l_rep, temperature=seg.temperature, top_p=seg.top_p, already_capped=True)
        max_abs_logratio = max(max_abs_logratio, abs(float(lp_new[tid].item()) - old_lp))
        l_rep, c_rep = feed_tokens_gemma4(m_u, [tid], c_rep, start_pos=len(prompt) + step, device=device)

    return {
        "case_id": "G0-8_multimodal_replay_behavior_logp",
        "blocked_open_vision_spans": {"image": blocked_img, "video": blocked_vid},
        "closed_span_stayed_closed_across_pop": closed_span_stayed_closed,
        "audio_false_blocks": audio_false_blocks,
        "audio_push_pos": audio_push_pos,
        "mask_semantics": {
            "swa_same_img_future_allowed": bool(swa_m[1, 3].item() == 0.0),
            "global_same_img_future_blocked": bool(ful_m[1, 3].item() < -1e10),
            "swa_audio_future_blocked": bool(swa_m[5, 6].item() < -1e10),
        },
        "two_screenshot_child_logit_shift": child_vision_shift,
        "two_screenshot_poison_diff": poison_diff,
        "span_history_restored_exact": (hist_a == hist_b == ([0] * len(parent_ids))),
        "multimodal_segment_has_vision_and_audio": (1 in seg.mm_token_type_ids and 3 in seg.mm_token_type_ids),
        "multimodal_segment_owned_actions_exact": (seg.owned_action_positions() == list(range(len(prompt), len(prompt) + len(gen_ids)))),
        "sampled_via_multinomial": True,
        "preupdate_logratio_max_abs": max_abs_logratio,
        "segment_manifest_sha256": seg.manifest_sha256()[:16],
    }


@torch.no_grad()
def run_g0_9_immutable_mtp_tms(m_u: Any, cfg_u: Any, device: torch.device) -> dict[str, Any]:
    # 1. 10,000 `Stock -> A -> B -> A -> Stock` immutable descriptor switches
    g_w = torch.Generator().manual_seed(909)
    w0 = torch.randn((64, 64), generator=g_w, dtype=torch.bfloat16)
    a1, b1 = torch.randn((8, 64), generator=g_w), torch.randn((64, 8), generator=g_w)
    a2, b2 = torch.randn((8, 64), generator=g_w), torch.randn((64, 8), generator=g_w)
    sw = ImmutableBaseLoRASwitcher(w0)
    sha_before = sw.base_sha256()
    for _ in range(2500):
        sw.switch_to_adapter("A", a1, b1, scale=2.0)
        sw.switch_to_adapter("B", a2, b2, scale=2.0)
        sw.switch_to_adapter("A", a1, b1, scale=2.0)
        sw.switch_to_stock()
    sha_after = sw.base_sha256()
    assert torch.equal(sw.active_weight, w0)

    # 2. Fix #9 (G0-9): REAL Target-Driven MTP Verification covering ALL prefix acceptance lengths `0..K`
    #    for `K in {0, 1, 2, 4, 6}` + exact `processed_length=25, selected_length=26` pending-replacement boundary!
    prefix = list(range(20, 44))  # len = 24 (> W=16, saturated SWA!)
    # Obtain genuine target greedy continuation from live model!
    c_ref = DynamicCache(config=cfg_u)
    l_bound_ref, c_ref = feed_tokens_gemma4(m_u, prefix, c_ref, start_pos=0, device=device)
    target_greedy, _ = _greedy_rollout(m_u, l_bound_ref, c_ref, start_pos=len(prefix), n_steps=8, device=device)
    del c_ref

    ctrl_k_checks: dict[str, Any] = {}
    max_poison_diff = 0.0
    unauthorized = 0
    pending_boundary_25_26_verified = False

    for k in MTPBoundaryController.ALLOWED_K:
        per_a_diffs: list[float] = []
        for a in range(k + 1):  # Test EVERY prefix acceptance length a in {0, ..., K} (incl. a=0 all-wrong & a=K all-accept)!
            # Construct two different poisoned wrong suffixes that are guaranteed != target_greedy[a]!
            wrong_a_1 = (target_greedy[a] + 17) % 250 + 2
            wrong_a_2 = (target_greedy[a] + 53) % 250 + 2
            draft_1 = target_greedy[:a] + ([wrong_a_1] + [(wrong_a_1 + j + 1) % 250 + 2 for j in range(k - a - 1)] if a < k else [])
            draft_2 = target_greedy[:a] + ([wrong_a_2] + [(wrong_a_2 + j + 1) % 250 + 2 for j in range(k - a - 1)] if a < k else [])

            # Clean Oracle: prefix + target_greedy[:a] + replacement_tok (= target_greedy[a]) + [150, 151]
            c_ora = DynamicCache(config=cfg_u)
            _, c_ora = feed_tokens_gemma4(m_u, prefix, c_ora, start_pos=0, device=device)
            if a > 0:
                _, c_ora = feed_tokens_gemma4(m_u, target_greedy[:a], c_ora, start_pos=len(prefix), device=device)
            l_ora, _ = feed_tokens_gemma4(m_u, [target_greedy[a], 150, 151], c_ora, start_pos=len(prefix) + a, device=device)

            for draft in (draft_1, draft_2):
                c_mtp = DynamicCache(config=cfg_u)
                l_b, c_mtp = feed_tokens_gemma4(m_u, prefix, c_mtp, start_pos=0, device=device)
                mgr_mtp = Gemma4MinskyCacheManager(c_mtp, config=cfg_u, fmt="exact", delta_evict=True)
                ctl = MTPBoundaryController(committed_len=len(prefix))
                if ctl.execute_tool_guarded(is_committed_token=False):
                    unauthorized += 1
                res = ctl.verify_draft_and_rewind(
                    cache_mgr=mgr_mtp,
                    model=m_u,
                    draft_tokens=draft,
                    boundary_logits=l_b,
                    device=device,
                    feed_fn=feed_tokens_gemma4,
                    commit_replacement_token=True,
                )
                assert res["accepted"] == a, f"K={k}, expected accepted={a}, got {res['accepted']}"
                assert res["replacement_token"] == target_greedy[a]
                if k > 0:
                    assert ctl.processed_length == len(prefix) + a
                    assert ctl.selected_length == len(prefix) + a + 1
                    if len(prefix) + a == 25 and ctl.selected_length == 26:
                        pending_boundary_25_26_verified = True
                # Now feed the pending replacement token + continuation [150, 151] from `processed_length`!
                l_out, _ = feed_tokens_gemma4(
                    m_u, [res["replacement_token"], 150, 151], c_mtp, start_pos=ctl.processed_length, device=device
                )
                d_val = float((l_out.float() - l_ora.float()).abs().max().item())
                per_a_diffs.append(d_val)
                max_poison_diff = max(max_poison_diff, d_val)
        ctrl_k_checks[f"K{k}"] = {"prefixes_tested": list(range(k + 1)), "max_poison_diff": max(per_a_diffs)}

    # 3. Fixed Transactional `TransactionalTMSGraph`
    tms = TransactionalTMSGraph()
    n0, _ = tms.commit_return(
        node_id="n0", frame_id="f0", expert="E_exec", claim="fit.csv v1 validated",
        world_artifacts={"fit.csv": "col1,col2\n1,2\n"}, verified=True,
    )
    n1, _ = tms.commit_return(
        node_id="n1", frame_id="f1", expert="E_exec", claim="derived from v1",
        depends_on=["n0"], world_artifacts={"fit.csv": "col1,col2\n1,999\n"}, verified=True,
    )
    stale_verified = tms.count_stale_verified_claims()
    dup_rejected = missing_rejected = False
    try:
        tms.commit_return(node_id="n0", frame_id="f2", expert="E_exec", claim="dup")
    except ValueError:
        dup_rejected = True
    try:
        tms.commit_return(node_id="n2", frame_id="f2", expert="E_exec", claim="bad dep", depends_on=["no_such_node"])
    except ValueError:
        missing_rejected = True

    return {
        "case_id": "G0-9_immutable_lora_mtp_tms",
        "lora_10k_switches_base_sha_equal": (sha_before == sha_after),
        "mtp_k_checks": ctrl_k_checks,
        "pending_boundary_25_26_verified": pending_boundary_25_26_verified,
        "rejected_poison_diff": max_poison_diff,
        "unauthorized_effects": unauthorized,
        "tms_n0_active": n0.active,
        "tms_n1_active": n1.active,
        "tms_n1_verified": n1.verified,
        "stale_verified_claims": stale_verified,
        "tms_guards": {"dup_rejected": dup_rejected, "missing_dep_rejected": missing_rejected},
    }


@torch.no_grad()
def run_g0_10_ring_extents_kline(m_u: Any, m_e: Any, device: torch.device) -> dict[str, Any]:
    o_1024_64 = verify_swa_ring_batched_prefill_oracle(sliding_window=1024, ring_cap=1024, batch_m=64, start_pos=1500)
    o_1024_512 = verify_swa_ring_batched_prefill_oracle(sliding_window=1024, ring_cap=1024, batch_m=512, start_pos=1500)
    o_2048_64 = verify_swa_ring_batched_prefill_oracle(sliding_window=1024, ring_cap=2048, batch_m=64, start_pos=1500)
    o_2048_512 = verify_swa_ring_batched_prefill_oracle(sliding_window=1024, ring_cap=2048, batch_m=512, start_pos=1500)
    o_2048_1025 = verify_swa_ring_batched_prefill_oracle(sliding_window=1024, ring_cap=2048, batch_m=1025, start_pos=1500)
    o_2048_1026 = verify_swa_ring_batched_prefill_oracle(sliding_window=1024, ring_cap=2048, batch_m=1026, start_pos=1500)

    ext_bench = benchmark_extent_root_switches(n_switches=10_000, saved_pos=1500, delta_len=64)

    enc_e4b_borrower = FrozenDirectionalEncoder(m_e, layer_idx=9, backbone_model_id="e4b-borrower-hook-check")
    u_e4b_19 = enc_e4b_borrower.encode_batch(input_ids=torch.randint(20, 200, (1, 19), dtype=torch.long))
    e4b_borrower_full_seq_ok = (u_e4b_19.shape == (1, 2 * m_e.config.hidden_size))

    m_sem = copy.deepcopy(m_u).to(device=device).eval()
    d = m_sem.config.hidden_size
    g_emb = torch.Generator(device="cpu").manual_seed(99)
    cluster_ranges = {
        "E_stem_think": {"physics": (20, 45), "chemistry": (45, 70)},
        "E_exec_recover": {"cli_repo": (80, 105), "sci_terminal": (105, 130)},
        "stock_code_ret4": {"algo_code": (140, 175)},
        "stock_calibrated_omni": {"factual_qa": (185, 220)},
    }
    emb_w = m_sem.model.embed_tokens.weight
    for sub_map in cluster_ranges.values():
        for lo, hi in sub_map.values():
            pdir = torch.randn(d, generator=g_emb)
            pdir = pdir / pdir.norm()
            noise = torch.randn(hi - lo, d, generator=g_emb) * 0.15
            emb_w[lo:hi].copy_(((pdir.unsqueeze(0) + noise) * 0.25).to(device=emb_w.device, dtype=emb_w.dtype))
    vis_dir = torch.randn(d, generator=g_emb)
    vis_dir = vis_dir / vis_dir.norm()
    emb_w[225:245].copy_((vis_dir.unsqueeze(0).expand(20, d) * 0.4).to(device=emb_w.device, dtype=emb_w.dtype))
    for tid in (2, 10, 11, 12, 13):
        emb_w[tid].copy_((torch.randn(d, generator=g_emb) * 0.5).to(device=emb_w.device, dtype=emb_w.dtype))

    enc = FrozenDirectionalEncoder(m_sem, backbone_model_id="google/gemma-4-12B-it-g0-10", backbone_revision="G4P2-20261218")
    rng = torch.Generator().manual_seed(7)

    def _sample_mm(lo: int, hi: int, n: int):
        text_body = torch.randint(lo, hi, (n, 10), generator=rng, dtype=torch.long)
        vis_body = torch.randint(225, 245, (n, 24), generator=rng, dtype=torch.long)

        def _wrap(t_start: list[int], t_end: list[int]) -> ModalityRawFeatures:
            pre = torch.tensor([t_start], dtype=torch.long).expand(n, 2)
            suf = torch.tensor([t_end], dtype=torch.long).expand(n, 2)
            inp = torch.cat([pre, vis_body, text_body, suf], dim=1)
            mm = torch.cat([
                torch.zeros((n, 2), dtype=torch.long),
                torch.ones((n, 24), dtype=torch.long),
                torch.zeros((n, 10), dtype=torch.long),
                torch.zeros((n, 2), dtype=torch.long),
            ], dim=1)
            attn = torch.ones_like(inp)
            attn[:, -1] = 0
            umask = enc.build_user_mask(inp, attention_mask=attn, exclude_token_ids={0, 2, 10, 11, 12, 13})
            return enc.encode_modality_batch(input_ids=inp, attention_mask=attn, user_mask=umask, mm_token_type_ids=mm)

        return _wrap([2, 10], [11, 0]), _wrap([2, 12], [13, 0])

    train_feats: dict[str, dict[str, ModalityRawFeatures]] = {}
    eval_pairs: list[tuple[str, ModalityRawFeatures, ModalityRawFeatures]] = []
    for exp, sub_map in cluster_ranges.items():
        train_feats[exp] = {}
        for sub, (lo, hi) in sub_map.items():
            f_tr, _ = _sample_mm(lo, hi, 32)
            train_feats[exp][sub] = f_tr
            f_ev_a, f_ev_b = _sample_mm(lo, hi, 8)
            eval_pairs.append((exp, f_ev_a, f_ev_b))

    req_subs = {e: list(sm.keys()) for e, sm in cluster_ranges.items()}
    router = FrozenKLineRouter(
        backbone_model_id=enc.backbone_model_id,
        backbone_revision=enc.backbone_revision,
        layer_idx=enc.layer_idx,
        hidden_size=enc.hidden_size,
        required_experts=list(cluster_ranges.keys()),
        required_subskills=req_subs,
        margin_threshold=0.05,
        pooling_mode="modality_separated",
        tokenizer_sha256="tok_sha_gate0",
        template_sha256="tpl_sha_gate0",
    )
    router.fit_modality(train_feats, balanced_centering=True, ridge_lambda=5.0)

    n_eval = 0
    cos_ok = alt_tpl_ok = ridge_ok = paired_agree = 0
    for exp, fa, fb in eval_pairs:
        for i in range(fa.m_text.shape[0]):
            n_eval += 1
            da = router.route_modality_features(fa, row_idx=i, use_ridge=False)
            db = router.route_modality_features(fb, row_idx=i, use_ridge=False)
            dr = router.route_modality_features(fa, row_idx=i, use_ridge=True)
            if da.primary_expert == exp:
                cos_ok += 1
            if db.primary_expert == exp:
                alt_tpl_ok += 1
            if dr.primary_expert == exp:
                ridge_ok += 1
            if da.primary_expert == db.primary_expert:
                paired_agree += 1

    # Fix #1: Full trusted manifest-digest, revision, template, margin, exact-reload score & malformed-JSON fail-closed tests!
    with tempfile.TemporaryDirectory(prefix="g0_10_kline_") as td:
        bdir = Path(td)
        man = router.save_bundle(bdir)
        disp_ok = SafeKLineDispatcher(
            bdir,
            stock_fallback_policy="stock_calibrated_omni",
            expected_manifest_sha256=man["manifest_sha256"],
            expected_backbone_model_id=enc.backbone_model_id,
            expected_backbone_revision=enc.backbone_revision,
            expected_layer_idx=enc.layer_idx,
            expected_hidden_size=enc.hidden_size,
            expected_tokenizer_sha256="tok_sha_gate0",
            expected_template_sha256="tpl_sha_gate0",
            expected_margin_threshold=0.05,
            required_experts=list(cluster_ranges.keys()),
            required_subskills=req_subs,
        )
        assert disp_ok.learned_dispatch_enabled
        orig_c = router.route_modality_features(eval_pairs[0][1], row_idx=0, use_ridge=False)
        relo_c = disp_ok.dispatch(eval_pairs[0][1], row_idx=0, use_ridge=False)
        orig_r = router.route_modality_features(eval_pairs[0][1], row_idx=0, use_ridge=True)
        relo_r = disp_ok.dispatch(eval_pairs[0][1], row_idx=0, use_ridge=True)
        reload_scores_exact = (orig_c.cosine_scores == relo_c.cosine_scores and orig_r.ridge_scores == relo_r.ridge_scores)

        # Fail-closed 1: wrong manifest SHA -> Stock fallback
        d_bad_msha = SafeKLineDispatcher(bdir, stock_fallback_policy="stock_calibrated_omni", expected_manifest_sha256="0" * 64)
        fc_msha = (not d_bad_msha.learned_dispatch_enabled and d_bad_msha.dispatch(eval_pairs[0][1]).policy_mode == "stock_fail_closed")

        # Fail-closed 2: wrong revision -> Stock fallback
        d_bad_rev = SafeKLineDispatcher(bdir, stock_fallback_policy="stock_calibrated_omni", expected_backbone_revision="wrong-rev")
        fc_rev = (not d_bad_rev.learned_dispatch_enabled and d_bad_rev.dispatch(eval_pairs[0][1]).policy_mode == "stock_fail_closed")

        # Fail-closed 3: 1-byte weights tamper -> Stock fallback
        wp = bdir / "kline_prototypes.pt"
        raw_b = bytearray(wp.read_bytes())
        raw_b[-1] ^= 0xFF
        wp.write_bytes(bytes(raw_b))
        d_tamper = SafeKLineDispatcher(bdir, stock_fallback_policy="stock_calibrated_omni")
        fc_tamper = (not d_tamper.learned_dispatch_enabled and d_tamper.dispatch(eval_pairs[0][1]).policy_mode == "stock_fail_closed")

        # Fail-closed 4: truncated/malformed JSON manifest -> Stock fallback (catches JSONDecodeError cleanly!)
        (bdir / "manifest.json").write_text("{broken json", encoding="utf-8")
        d_bad_json = SafeKLineDispatcher(bdir, stock_fallback_policy="stock_calibrated_omni")
        fc_json = (not d_bad_json.learned_dispatch_enabled and d_bad_json.dispatch(eval_pairs[0][1]).policy_mode == "stock_fail_closed")

    del m_sem
    return {
        "case_id": "G0-10_ring_oracle_extents_kline",
        "ring_oracle": {
            "C1024_M64": o_1024_64["invalid_slot_references"],
            "C1024_M512": o_1024_512["invalid_slot_references"],
            "C2048_M64": o_2048_64["invalid_slot_references"],
            "C2048_M512": o_2048_512["invalid_slot_references"],
            "C2048_M1025": o_2048_1025["invalid_slot_references"],
            "C2048_M1026": o_2048_1026["invalid_slot_references"],
        },
        "extent_allocator_10k": ext_bench,
        "e4b_borrower_full_seq_ok": e4b_borrower_full_seq_ok,
        "modality_kline_router": {
            "pooling_mode": "modality_separated",
            "n_eval": n_eval,
            "cosine_acc": round(cos_ok / n_eval, 4),
            "paired_alt_template_acc": round(alt_tpl_ok / n_eval, 4),
            "paired_template_agreement": round(paired_agree / n_eval, 4),
            "ridge_acc": round(ridge_ok / n_eval, 4),
            "reload_scores_exact": reload_scores_exact,
            "fail_closed_manifest_sha": fc_msha,
            "fail_closed_revision": fc_rev,
            "fail_closed_weights_tamper": fc_tamper,
            "fail_closed_malformed_json": fc_json,
        },
    }


# ---------------------------------------------------------------------------
# Fix #9 (G0-10): Raw-Field Verdict Recomputer + NaN/Inf Audit
# ---------------------------------------------------------------------------

def _contains_nonfinite(obj: Any) -> bool:
    if isinstance(obj, float):
        return not math.isfinite(obj)
    if isinstance(obj, dict):
        return any(_contains_nonfinite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_contains_nonfinite(v) for v in obj)
    return False


def recompute_gate0_verdict(receipt: dict[str, Any]) -> dict[str, bool]:
    """Independently recompute EVERY sub-gate pass verdict strictly from raw numeric receipt fields."""
    if _contains_nonfinite(receipt):
        raise ValueError("Receipt contains NaN or Inf values!")

    sg = receipt["subgates"]

    # G0-1
    g1 = sg["G0-1_version_adapter_topology"]
    p1 = (
        len(g1["official_5_configs"]) == 5
        and all(v["exact_match"] for v in g1["official_5_configs"].values())
        and all(v["ok"] and v["dynamic_dummy_indices_exact"] and v["static_dummy_indices_exact"] for v in g1["real_configs_topology"].values())
        and g1["tiny_e4b_dynamic"]["writer_count"] == 6
        and g1["tiny_e4b_static"]["writer_count"] == 6
        and g1["tiny_dummy_indices_exact"]
        and g1["cache_identity_ok"]
        and g1["dummy_updates"] == 0
        and g1["dummy_snapshot_bytes"] == 0
    )

    # G0-2
    g2 = sg["G0-2_exact_dynamic_rollback_rope"]
    p2 = (
        g2["total_ret_query_rows_verified"] == 2372
        and all(
            v["kv_max_abs_diff"] == 0.0
            and v["pos_drift"] == 0
            and v["step0_max_abs"] == 0.0
            and v["tf_max_abs"] == 0.0
            and v["tf_max_kl"] == 0.0
            and v["tf_match_n"] == 16
            and v["ar_match_n"] == 16
            for v in g2["fixtures"].values()
        )
        and all(
            pw["kv_hash_equal"]
            and pw["kv_max_abs_diff"] == 0.0
            and pw["pos_drift"] == 0
            and all(rc["max_abs"] == 0.0 and rc["kl"] == 0.0 and rc["top_match"] == 1 for rc in pw["ret_checks"].values())
            for pw in g2["production_windows"].values()
        )
    )

    # G0-3
    g3 = sg["G0-3_nesting_cartesian_4032_commit"]
    p3 = (
        g3["cartesian_total"] == 4032
        and g3["cartesian_passed"] == 4032
        and g3["cartesian_dup_or_missing"] == 0
        and g3["p16_vs_p64_distinct_cases"] > 0
        and all(
            v["kv_max_abs_diff"] == 0.0 and v["pos_drift"] == 0 and v["logit_max_abs"] == 0.0 and v["interleaved_post_pop_tokens"] == 6
            for v in g3["depth4_x1200_interleaved"].values()
        )
        and g3["pre_window_swa_bytes"] == 0
        and g3["pre_window_max_abs"] == 0.0
        and g3["cycles4_max_abs"] == 0.0
        and g3["inner_commit_outer_pop_diff"] == 0.0
        and all(g3["negative_guards"].values())
    )

    # G0-4
    g4 = sg["G0-4_static_freeze_thaw_cold_l"]
    p4 = (
        all(v["thaw_max_abs"] == 0.0 and v["data_ptr_stable"] and v["tail_nonzero_count"] == 0 for v in g4["scenarios"].values())
        and all(g4["tamper_controls"].values())
    )

    # G0-5
    g5 = sg["G0-5_kv_sharing_ple_grads_borrowing"]
    p5 = (
        g5["real_e4b_donors"] == {"first_shared": 24, "swa_donor": 22, "global_donor": 23}
        and g5["e4b_suffix_vs_full_diff"] == 0.0
        and g5["e4b_suffix_head_change"] > 0.0
        and g5["e4b_donor_kv_equal"]
        and g5["donor_grad_enabled"]["residual_detached"]
        and (g5["donor_grad_enabled"]["donor_k4_grad_norm"] or 0.0) > 0.0
        and (g5["donor_grad_enabled"]["donor_v4_grad_norm"] or 0.0) > 0.0
        and g5["donor_grad_frozen"]["donor_k4_grad_norm"] is None
        and g5["donor_grad_frozen"]["donor_v4_grad_norm"] is None
        and all(
            hp["anchor_distinct_from_tok_emb"]
            and hp["head_a_to_b_change"] > 0.0
            and hp["head_a_roundtrip_diff"] == 0.0
            and hp["donor_hash_unchanged"]
            and hp["assistant_persistent_kv_bytes"] == 0
            and hp["target_continuation_diff"] == 0.0
            for hp in g5["borrowing_4layer_heads"].values()
        )
    )

    # G0-6
    g6 = sg["G0-6_global_scalar_fold_4mode"]
    nc6 = g6.get("negative_controls", {})
    lb6 = g6.get("local_binary_verified", {})
    p6 = (
        bool(g6.get("local_gguf_present"))
        and lb6.get("n_global_layers_verified_locally") == 5
        and bool(lb6.get("sha_matches_pass1"))
        and bool(lb6.get("all_scalar_constant"))
        and lb6.get("default_unqualified_selected_mode") != 2
        and lb6.get("qualified_selected_mode") == 2
        and g6["fp64_identity"]["fp64_score_max_abs"] <= 1e-12
        and nc6.get("default_unqualified_refused_mode2")
        and nc6.get("neg1_channel_mode") != 2
        and nc6.get("neg2_rot_pair_mode") != 2
        and nc6.get("neg3_nonfinite_mode") == 0
        and nc6.get("neg4_sha_mismatch_mode") == 0
        and nc6.get("neg5_wrong_head_dim_mode") == 0
        and nc6.get("neg6_empty_dict_mode") == 0
        and bool(nc6.get("mode3_mixed_ok"))
    )

    # G0-7
    g7 = sg["G0-7_moe_routing_stability_cold_q"]
    p7 = (
        g7["total_token_layer_slots"] == 120
        and g7["eager_exact_router"]["changed_ordered"] == 0
        and g7["eager_exact_router"]["max_prob_diff"] == 0.0
        and g7["delta_exact_router"]["changed_ordered"] == 0
        and g7["delta_exact_router"]["max_prob_diff"] == 0.0
        and g7["cold_l_router"]["changed_ordered"] == 0
        and g7["cold_l_router"]["max_prob_diff"] == 0.0
        and g7["exact_logit_max_abs"] == 0.0
        and g7["full_evict_q8_eager_vs_delta_kv_diff"] == 0.0
        and g7["full_evict_q8_packed_blocks_identical"]
        and g7["partial_evict_delta_survivors_exact_diff"] == 0.0
        and g7["partial_evict_eager_survivors_quant_diff"] > 0.0
        and g7["router_bias_26b_bytes"] == 7680
        and g7["router_bias_zero_mean_abs"] < 1e-6
        and g7["observed_live_margin_cert"]["certified_violations"] == 0
    )

    # G0-8
    g8 = sg["G0-8_multimodal_replay_behavior_logp"]
    p8 = (
        all(g8["blocked_open_vision_spans"].values())
        and g8["closed_span_stayed_closed_across_pop"]
        and g8["audio_false_blocks"] == 0
        and all(g8["mask_semantics"].values())
        and g8["two_screenshot_child_logit_shift"] > 0.0
        and g8["two_screenshot_poison_diff"] == 0.0
        and g8["span_history_restored_exact"]
        and g8["multimodal_segment_has_vision_and_audio"]
        and g8["multimodal_segment_owned_actions_exact"]
        and g8["sampled_via_multinomial"]
        and g8["preupdate_logratio_max_abs"] == 0.0
    )

    # G0-9
    g9 = sg["G0-9_immutable_lora_mtp_tms"]
    p9 = (
        g9["lora_10k_switches_base_sha_equal"]
        and g9["pending_boundary_25_26_verified"]
        and g9["rejected_poison_diff"] == 0.0
        and g9["unauthorized_effects"] == 0
        and (not g9["tms_n0_active"])
        and (not g9["tms_n1_active"])
        and (not g9["tms_n1_verified"])
        and g9["stale_verified_claims"] == 0
        and all(g9["tms_guards"].values())
    )

    # G0-10
    g10 = sg["G0-10_ring_oracle_extents_kline"]
    ro = g10["ring_oracle"]
    ex = g10["extent_allocator_10k"]
    kr = g10["modality_kline_router"]
    p10 = (
        ro["C1024_M64"] == 2016
        and ro["C1024_M512"] == 130816
        and ro["C2048_M64"] == 0
        and ro["C2048_M512"] == 0
        and ro["C2048_M1025"] == 0
        and ro["C2048_M1026"] == 1
        and ex["payload_copy_bytes"] == 0
        and ex["use_after_free"] == 0
        and ex["remaining_live_tokens_after_full_retire"] == 0
        and g10["e4b_borrower_full_seq_ok"]
        and kr["cosine_acc"] >= 0.95
        and kr["paired_alt_template_acc"] >= 0.95
        and kr["ridge_acc"] >= 0.90
        and kr["reload_scores_exact"]
        and kr["fail_closed_manifest_sha"]
        and kr["fail_closed_revision"]
        and kr["fail_closed_weights_tamper"]
        and kr["fail_closed_malformed_json"]
    )

    obs_eq_exp = (receipt["observed_case_ids"] == receipt["expected_case_ids"] == EXPECTED_GATE0_CASE_IDS)
    verdict = {
        "G0-1_version_adapter_topology": bool(p1),
        "G0-2_exact_dynamic_rollback_rope": bool(p2),
        "G0-3_nesting_cartesian_4032_commit": bool(p3),
        "G0-4_static_freeze_thaw_cold_l": bool(p4),
        "G0-5_kv_sharing_ple_grads_borrowing": bool(p5),
        "G0-6_global_scalar_fold_4mode": bool(p6),
        "G0-7_moe_routing_stability_cold_q": bool(p7),
        "G0-8_multimodal_replay_behavior_logp": bool(p8),
        "G0-9_immutable_lora_mtp_tms": bool(p9),
        "G0-10_ring_oracle_extents_kline": bool(p10),
        "observed_eq_expected_cases": bool(obs_eq_exp),
    }
    verdict["OVERALL_GATE0_PASS"] = bool(obs_eq_exp and all(verdict[cid] for cid in EXPECTED_GATE0_CASE_IDS))
    return verdict


def _compute_source_sha256_map() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.glob("*.py"))
    }


# ---------------------------------------------------------------------------
# Full Gate 0 Orchestrator
# ---------------------------------------------------------------------------

def run_full_gate0(
    *,
    lane: str = "auto",
    device_str: str = "auto",
    dtype_str: str = "float32",
    out_path: Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype_str]

    if lane == "auto":
        tv = transformers.__version__.replace(".", "")[:3]
        dt_tag = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}[dtype_str]
        dev_tag = "cu" if device.type == "cuda" else "cpu"
        lane = f"{tv}-{dev_tag}-{dt_tag}"

    m_u, cfg_u = _build_tiny_unified(dtype=dtype, device=device)
    m_e, cfg_e = _build_tiny_e4b(dtype=dtype, device=device)
    m_m, cfg_m = _build_tiny_moe_26b(dtype=dtype, device=device)
    m_d, cfg_d = _build_tiny_dense_31b(dtype=dtype, device=device)

    subgates = [
        run_g0_1_version_adapter(m_e, cfg_e, device),
        run_g0_2_exact_dynamic_rope(m_u, cfg_u, m_e, cfg_e, m_m, cfg_m, m_d, cfg_d, dtype, device),
        run_g0_3_nesting_cartesian_commit(m_u, cfg_u, dtype, device),
        run_g0_4_static_freeze_thaw(m_u, cfg_u, device),
        run_g0_5_kv_sharing_and_borrowing_heads(m_e, cfg_e, m_u, cfg_u, m_m, cfg_m, m_d, cfg_d, dtype, device),
        run_g0_6_global_scalar_fold(),
        run_g0_7_moe_routing_stability(m_m, cfg_m, device),
        run_g0_8_multimodal_replay_logp(m_u, cfg_u, device),
        run_g0_9_immutable_mtp_tms(m_u, cfg_u, device),
        run_g0_10_ring_extents_kline(m_u, m_e, device),
    ]

    by_id = {sg["case_id"]: sg for sg in subgates}
    observed_case_ids = [sg["case_id"] for sg in subgates]

    # Fix #1: ALL optional production qualification flags honestly stay False until production GPU/trajectory §4.3 gates run!
    optional_qualification_flags = {
        "fold_enabled": False,
        "cold_q8_enabled": False,
        "mtp_enabled": False,
        "resident_10us_qualified": False,  # Requires native CUDA-event synchronized 10K GPU measurement!
    }

    receipt: dict[str, Any] = {
        "gate": "GATE_0_GEMMA4_MINSKY_PASS2_V2",
        "architecture_lock": ARCHITECTURE_LOCK_ID,
        "prereg_budget_sha256": PREREG_BUDGET_SHA256,
        "source_sha256": _compute_source_sha256_map(),
        "lane": lane,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "dtype": str(dtype),
        "expected_case_ids": EXPECTED_GATE0_CASE_IDS,
        "observed_case_ids": observed_case_ids,
        "subgates": by_id,
        "scaling_matrix": compare_all_models_scaling(prefix_lens=(512, 2048, 8192, 32768), junk_len=128),
        "optional_qualification_flags": optional_qualification_flags,
        "wall_s": round(time.time() - t0, 3),
    }

    # Recompute verdict strictly from raw receipt fields!
    receipt["verdict"] = recompute_gate0_verdict(receipt)
    for cid in EXPECTED_GATE0_CASE_IDS:
        receipt["subgates"][cid]["pass"] = receipt["verdict"][cid]

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked Pass 2 Gate 0 Suite v2 (G0-1..G0-10)")
    parser.add_argument("--lane", default="auto")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    out_p = args.out
    if out_p is None and args.lane != "auto":
        out_p = Path(__file__).resolve().parent / "receipts" / f"gate0_{args.lane}_receipt.json"
    receipt = run_full_gate0(lane=args.lane, device_str=args.device, dtype_str=args.dtype, out_path=out_p)
    assert recompute_gate0_verdict(receipt) == receipt["verdict"]
    print(f"[{receipt['lane']}] wall={receipt['wall_s']}s budget_sha={receipt['prereg_budget_sha256'][:16]}", flush=True)
    print(json.dumps(receipt["verdict"], indent=2), flush=True)
    print("optional_flags:", json.dumps(receipt["optional_qualification_flags"]), flush=True)
    if not receipt["verdict"]["OVERALL_GATE0_PASS"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
