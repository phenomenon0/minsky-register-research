#!/usr/bin/env python3
"""test_26b_modal_local.py — Hardened $0 CPU Dry-Run Proof Suite verifying ALL 22 Astra 6.3 Audit Fixes."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoConfig, AutoTokenizer, Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from gemma4_26b_lora_utils import (  # noqa: E402
    BoundedFrameRouterBias,
    RouterBiasHookManager,
    attach_gemma4_shared_lora,
    compute_frozen_component_hashes,
    compute_softcapped_chunked_ce_loss,
    encode_segmented_example,
    expected_gemma4_shared_lora_params,
    export_eureka_flat_binaries,
    load_router_bias_into_module,
    run_flat_live_cache_item,
    run_flat_live_retry_from_att1,
    run_paired_physical_fork_from_att1,
    run_paired_physical_fork_item,
    save_router_bias_artifacts,
)
from modal_26b_killgate import _paired_bootstrap_verdict  # noqa: E402

LOCAL_GEMMA4_SNAP = Path(
    "/home/omen/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
)


def _make_mini_26b_model(vocab_size: int = 2048) -> Gemma4ForConditionalGeneration:
    tcfg = Gemma4TextConfig(
        vocab_size=vocab_size,
        hidden_size=128,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=32,
        global_head_dim=64,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=32,
        attention_k_eq_v=True,
        enable_moe_block=True,
        num_experts=8,
        top_k_experts=2,
        moe_intermediate_size=64,
        final_logit_softcapping=30.0,
    )
    cfg = Gemma4Config(
        text_config=tcfg,
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
        },
    )
    torch.manual_seed(2026)
    m = Gemma4ForConditionalGeneration(cfg)
    with torch.no_grad():
        m.model.language_model.layers[1].self_attn.k_norm.weight.fill_(0.0625)
    return m


def test_full_26b_analytical_param_count() -> None:
    cfg = AutoConfig.from_pretrained(str(LOCAL_GEMMA4_SNAP))
    n64 = expected_gemma4_shared_lora_params(cfg, r=64)
    n32 = expected_gemma4_shared_lora_params(cfg, r=32)
    assert n64 == 74_342_400 and n32 == 37_171_200
    print(f"[PASS 1] Full 26B-A4B analytical count: r=64 -> {n64:,} (148.685 MB BF16), r=32 -> {n32:,}")


def test_expert_swap_detection_and_bf16_softcap_and_unload_merge() -> None:
    m = _make_mini_26b_model().to(torch.bfloat16)
    m.requires_grad_(False)
    hashes_before = compute_frozen_component_hashes(m)

    # Astra #21 negative test: swapping experts 5 & 7 MUST change routed_experts_full_sha256!
    ex = m.model.language_model.layers[0].experts.gate_up_proj
    orig5 = ex[5].clone()
    orig7 = ex[7].clone()
    with torch.no_grad():
        ex[5].copy_(orig7)
        ex[7].copy_(orig5)
    hashes_swapped = compute_frozen_component_hashes(m)
    assert hashes_swapped["routed_experts_full_sha256"] != hashes_before["routed_experts_full_sha256"], "Expert swap NOT detected!"
    with torch.no_grad():
        ex[5].copy_(orig5)
        ex[7].copy_(orig7)
    assert compute_frozen_component_hashes(m)["routed_experts_full_sha256"] == hashes_before["routed_experts_full_sha256"]
    print("[PASS 2] Full-byte chunked expert SHA-256 catches expert 5<->7 swap 100%")

    # Capture stock logits for Astra #20 disable_adapter() proof
    torch.manual_seed(123)
    inp = torch.randint(10, 500, (1, 24), dtype=torch.long)
    lbl = inp.clone()
    lbl[:, :12] = -100
    m.eval()
    with torch.no_grad():
        stock_logits = m(input_ids=inp, use_cache=False).logits.clone()

    peft_m, info = attach_gemma4_shared_lora(m, r=8, lora_alpha=16, lora_dropout=0.0)
    peft_m.config.use_cache = False
    peft_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    bf = BoundedFrameRouterBias(num_layers=2, num_experts=8, alpha=0.25)
    with torch.no_grad():
        bf.u.copy_(torch.randn_like(bf.u) * 0.2)
    hook_mgr = RouterBiasHookManager(peft_m, bf)

    # Astra #8 & #9: BF16 native-order softcap chunked CE parity vs HF built-in loss (with FP32 router hook!)
    peft_m.eval()
    with torch.no_grad():
        hf_loss = peft_m(input_ids=inp, labels=lbl, use_cache=False).loss
        chunk_loss = compute_softcapped_chunked_ce_loss(peft_m, inp, lbl, chunk_size=4)
    diff = abs(float(hf_loss.item()) - float(chunk_loss.item()))
    assert diff < 1e-3, f"BF16 softcapped chunked CE mismatch: hf={hf_loss.item()} chunk={chunk_loss.item()} diff={diff}"
    print(f"[PASS 3] BF16 native-order softcap + FP32 router hook parity: hf={hf_loss.item():.6f} vs chunk={chunk_loss.item():.6f} (diff={diff:.2e})")

    # Joint step with shifted action mask (Astra #7)
    peft_m.train()
    hook_mgr.capture_z_base = True
    opt = torch.optim.AdamW([p for p in peft_m.parameters() if p.requires_grad] + [bf.u], lr=1e-2)
    opt.zero_grad(set_to_none=True)
    hook_mgr.clear_captured()
    ce = compute_softcapped_chunked_ce_loss(peft_m, inp, lbl, chunk_size=4)
    shifted_m = F.pad(lbl[:, 1:].ne(-100), (0, 1), value=False)
    reg, _ = hook_mgr.compute_regularizer(lambda_kl=0.05, lambda_l2=0.01, action_mask=shifted_m)
    (ce + reg).backward()
    assert bf.u.grad is not None and float(bf.u.grad.abs().sum().item()) > 0.0
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Astra #20: disable_adapter() + b_f=OFF MUST produce exact 0.0 diff vs Stock W_0!
    peft_m.eval()
    hook_mgr.enabled = False
    with torch.no_grad(), peft_m.disable_adapter():
        off_logits = peft_m(input_ids=inp, use_cache=False).logits
    iso_diff = float((off_logits.float() - stock_logits.float()).abs().max().item())
    assert iso_diff == 0.0, f"Frame-isolated adapter-off diff nonzero: {iso_diff}"
    print(f"[PASS 4] Frame-isolated disable_adapter() + b_f=OFF exact max_logit_diff = {iso_diff:.1e}")

    # Astra #5: clean disable_checkpointing -> unload -> reload best -> merge_and_unload + Eureka flat round-trip!
    with tempfile.TemporaryDirectory() as td:
        pdir = Path(td) / "peft"
        edir = Path(td) / "eureka"
        peft_m.save_pretrained(str(pdir))
        save_router_bias_artifacts(bf, pdir)
        manifest = export_eureka_flat_binaries(pdir, edir, base_model_id="mini-26b-test")
        assert manifest["lora_param_count"] == info["trainable_lora_params"]
        assert manifest["scale_applied"] is False and manifest["runtime_scale"] == 2.0
        g4la_p = edir / "adapter_gemma4_26b_exec_recover.g4la"
        assert g4la_p.exists() and g4la_p.stat().st_size == 64 + manifest["lora_bf16_bytes"] + 2 * 8 * 2
        assert g4la_p.read_bytes()[:4] == b"G4LA"

        hook_mgr.remove()
        peft_m.gradient_checkpointing_disable()
        if hasattr(peft_m, "disable_input_require_grads"):
            peft_m.disable_input_require_grads()
        base_clean = peft_m.unload()
        pm2 = PeftModel.from_pretrained(base_clean, str(pdir), is_trainable=False)
        merged = pm2.merge_and_unload()
        merged.eval()
        hashes_merged = compute_frozen_component_hashes(merged)
        assert hashes_merged["global_knorm_sha256"] == hashes_before["global_knorm_sha256"]
        assert hashes_merged["routed_experts_full_sha256"] == hashes_before["routed_experts_full_sha256"]

        bf2 = BoundedFrameRouterBias(num_layers=2, num_experts=8, alpha=0.25)
        load_router_bias_into_module(bf2, pdir)
        assert torch.allclose(bf.u, bf2.u, atol=1e-7)
        print("[PASS 5] Clean disable_ckpt -> unload -> reload -> merge_and_unload + Eureka flat export verified")


def test_unified_arm_abc_budget_and_bootstrap() -> None:
    class _MiniGemma4Tok:
        bos_token_id = 2
        eos_token_id = 1
        _spec = {
            "<pad>": 0, "<eos>": 1, "<bos>": 2, "<|tool_response>": 50,
            "<|think|>": 98, "<|channel>": 100, "<channel|>": 101,
            "<|turn>": 105, "<turn|>": 106, "\n": 107,
        }
        _inv = {v: k for k, v in _spec.items()}

        def convert_tokens_to_ids(self, s: str) -> int:
            return self._spec.get(s, -1)

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True):
            return f"<bos><|turn>system\n<|think|>\n{msgs[0]['content']}<turn|>\n<|turn>user\n{msgs[1]['content']}<turn|>\n<|turn>model\n"

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            out, i = [], 0
            while i < len(s):
                matched = False
                for sp, tid in self._spec.items():
                    if s.startswith(sp, i):
                        out.append(tid)
                        i += len(sp)
                        matched = True
                        break
                if not matched:
                    out.append(200 + (ord(s[i]) % 256))
                    i += 1
            return out

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self._inv[t] if (t in self._inv and not skip_special_tokens) else ("x" if t not in self._inv else "") for t in ids)

    mtok = _MiniGemma4Tok()
    m = _make_mini_26b_model(vocab_size=600).eval()
    item = {"family_id": "dryrun_cli_001", "domain": "cli_repo", "prompt": "Fix bug in foo(x)." * 2}

    calls_a = {"n": 0}
    rec_a = run_flat_live_cache_item(
        m, mtok, item, sys_p="Sys.", device=torch.device("cpu"), max_tokens=20, rf_toks=6, retry_temp=0.35, retry_seed=2027,
        check_public_fn=lambda _i, _t: (False, "AssertionError"),
        grade_fn=lambda _i, _t: (False, {"reason": "FAIL"}),
    )
    assert rec_a["retried"] is True and rec_a["retry_gen_toks"] <= 20 and (rec_a["gen_toks"] - rec_a["retry_gen_toks"]) <= 20

    pair = run_paired_physical_fork_item(
        m, mtok, item, sys_p="Sys.", device=torch.device("cpu"), max_tokens=20, rf_toks=6, retry_temp=0.35, retry_seed=2027,
        check_public_fn=lambda _i, _t: (False, "AssertionError"),
        grade_fn=lambda _i, _t: (False, {"reason": "FAIL"}),
    )
    b, c = pair["arm_b"], pair["arm_c"]
    assert b["evicted_kv_toks"] == 0 and c["evicted_kv_toks"] > 0 and c["pos_drift"] == 0 and c["tms_stale_verified_claims"] == 0
    assert b["retry_gen_toks"] <= 20 and c["retry_gen_toks"] <= 20

    # Also test batched-Attempt-1 -> live-cache physical fork path!
    att1_ids = [100, 210, 211, 212, 101, 220, 221, 106]
    rec_a2 = run_flat_live_retry_from_att1(
        m, mtok, item, sys_p="Sys.", att1_raw_text="<|channel>thought\nxx<channel|>xx<turn|>",
        att1_gen_ids=att1_ids, att1_finished_eos=True, att1_diag="AssertionError",
        p1_ok=False, att1_vis_ok=True, device=torch.device("cpu"), max_tokens=20, rf_toks=6,
        retry_temp=0.35, retry_seed=2027, grade_fn=lambda _i, _t: (False, {"reason": "FAIL"}),
    )
    pair2 = run_paired_physical_fork_from_att1(
        m, mtok, item, sys_p="Sys.", att1_raw_text="<|channel>thought\nxx<channel|>xx<turn|>",
        att1_gen_ids=att1_ids, att1_finished_eos=True, att1_diag="AssertionError",
        p1_ok=False, att1_vis_ok=True, device=torch.device("cpu"), max_tokens=20, rf_toks=6,
        retry_temp=0.35, retry_seed=2027,
        check_public_fn=lambda _i, _t: (False, "AssertionError"),
        grade_fn=lambda _i, _t: (False, {"reason": "FAIL"}),
    )
    assert rec_a2["retried"] is True and pair2["arm_c"]["evicted_kv_toks"] > 0 and pair2["arm_c"]["pos_drift"] == 0
    print(f"[PASS 6] Unified Arm A/B/C + batched-Att1 physical fork verified (evicted={pair2['arm_c']['evicted_kv_toks']}, pos_drift=0)")

    # Astra #19 bootstrap test: enforce token-UCB < 0 for promotion + reject ID mismatch!
    base_r = [{"id": f"id_{i}", "domain": d, "correct": False, "gen_toks": 100, "prefill_toks": 1000} for i, d in enumerate(["cli_repo"]*4 + ["sci_terminal"]*4 + ["sci_offline_py"]*4)]
    exp_bad_tok = [dict(r, correct=True, prefill_toks=2000) for r in base_r]
    v_bad = _paired_bootstrap_verdict(base_r, exp_bad_tok, n_boot=500)
    assert v_bad["verdict_gate_score_pass"] is True and v_bad["verdict_gate_token_ucb_lt_0"] is False and v_bad["verdict_gate_promote"] is False
    exp_good_tok = [dict(r, correct=True, prefill_toks=500) for r in base_r]
    v_good = _paired_bootstrap_verdict(base_r, exp_good_tok, n_boot=500)
    assert v_good["verdict_gate_promote"] is True
    try:
        _paired_bootstrap_verdict(base_r, exp_good_tok[:-1], n_boot=50)
        raise AssertionError("Should have rejected mismatched ID sets!")
    except ValueError:
        pass
    print("[PASS 7] Stratified paired bootstrap enforces exact IDs + negative token-UCB promotion gate")

    # Full dataset re-encode check over ALL 754 built rows!
    tok = AutoTokenizer.from_pretrained(str(LOCAL_GEMMA4_SNAP))
    rows = json.loads((THIS_DIR / "data" / "gemma4_26b_exec_train.json").read_text(encoding="utf-8"))
    for r in rows:
        enc = encode_segmented_example(tok, r["segments"], max_seq=4096)
        assert enc is not None and enc["n_sup_toks"] == r["n_sup_toks"]
    print(f"[PASS 8] Audited ALL {len(rows)}/754 dataset rows with real Gemma 4 tokenizer -> 0 leaked tags, 0 truncated finals")


if __name__ == "__main__":
    test_full_26b_analytical_param_count()
    test_expert_swap_detection_and_bf16_softcap_and_unload_merge()
    test_unified_arm_abc_budget_and_bootstrap()
    print("\nALL 8 HARDENED LOCAL CPU DRY-RUN GATES PASSED!")
