"""test_minsky_local.py — Zero-GPU Local PyTorch Unit Tests for Minsky ISA, Q8_0 Pack/Unpack,
Mock Hybrid GDN+Attention Cache Rollback, and Exact 0.0 Segment-Tree Log-Prob Parity.

Run locally with:
  /home/omen/.cache/halo-cpu-venv/bin/python experiments/layer12_dense_rlvr/test_minsky_local.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gate0_dense_parity import run_rollback_case, run_segment_logprob_parity_test
from minsky_cache import (
    compute_segment_logprobs,
    q8_0_pack,
    q8_0_unpack,
    restore_cache,
    run_minsky_rollout,
    snapshot_cache,
)
from minsky_isa import (
    MinskyVM,
    SegmentTreeRecorder,
    compute_correctness_gated_reward,
    parse_trailing_op,
    slice_file_page,
)


class MockHybridCache:
    """Mimics HF Qwen3_5DynamicCache (2 GDN layers + 1 Full Attn layer)."""

    def __init__(self, n_layers: int = 3):
        self.key_cache: list[torch.Tensor | None] = [None] * n_layers
        self.value_cache: list[torch.Tensor | None] = [None] * n_layers
        self.recurrent_states: list[torch.Tensor | None] = [None] * n_layers
        self.conv_states: list[torch.Tensor | None] = [None] * n_layers

    def get_seq_length(self) -> int:
        for k in self.key_cache:
            if isinstance(k, torch.Tensor) and k.numel() > 0:
                return int(k.shape[-2])
        return 0


class MockHybridLM(nn.Module):
    """Exact deterministic mini 3-layer Hybrid GDN+Attn LM (2 GDN + 1 Full Attn) for unit tests."""

    def __init__(self, vocab_size: int = 256, d: int = 32):
        super().__init__()
        torch.manual_seed(42)
        self.vocab_size = vocab_size
        self.d = d
        self.emb = nn.Embedding(vocab_size, d)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_gdn_k = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.w_gdn_v = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.w_gdn_q = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.conv_w = nn.Parameter(torch.randn(2, d, 4) * 0.1)
        self.head = nn.Linear(d, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: MockHybridCache | None = None,
        cache_position: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        use_cache: bool = True,
    ) -> SimpleNamespace:
        B, T = input_ids.shape
        device = input_ids.device
        cache = past_key_values if past_key_values is not None else MockHybridCache(3)
        h = self.emb(input_ids)  # [B, T, d]

        # Layers 0, 1: Gated DeltaNet + 4-tap causal conv
        for lyr in (0, 1):
            conv = cache.conv_states[lyr]
            if conv is None:
                conv = torch.zeros(B, self.d, 4, device=device, dtype=h.dtype)
            S = cache.recurrent_states[lyr]
            if S is None:
                S = torch.zeros(B, 1, self.d, self.d, device=device, dtype=h.dtype)
            else:
                S = S.clone()
            conv = conv.clone()
            outs = []
            for t in range(T):
                xt = h[:, t, :]  # [B, d]
                conv = torch.cat([conv[:, :, 1:], xt.unsqueeze(-1)], dim=-1)
                ct = (conv * self.conv_w[lyr].unsqueeze(0)).sum(dim=-1)
                k = F.normalize(self.w_gdn_k[lyr](ct), dim=-1)
                v = self.w_gdn_v[lyr](ct)
                q = self.w_gdn_q[lyr](ct)
                # Delta rule update S = 0.9 * S * (I - 0.5 k k^T) + 0.5 v k^T
                Sk = torch.einsum("bhij,bj->bhi", S, k).squeeze(1)
                S = 0.9 * S + 0.5 * torch.einsum("bi,bj->bij", v - 0.9 * Sk, k).unsqueeze(1)
                yt = torch.einsum("bhij,bj->bhi", S, q).squeeze(1)
                outs.append(xt + 0.25 * yt)
            h = torch.stack(outs, dim=1)
            if use_cache:
                cache.conv_states[lyr] = conv
                cache.recurrent_states[lyr] = S

        # Layer 2: Full Causal Softmax Attention with RoPE-like position bias
        q = self.w_q(h).unsqueeze(1)  # [B, 1, T, d]
        k = self.w_k(h).unsqueeze(1)
        v = self.w_v(h).unsqueeze(1)
        if cache.key_cache[2] is not None:
            k_all = torch.cat([cache.key_cache[2], k], dim=-2)
            v_all = torch.cat([cache.value_cache[2], v], dim=-2)
        else:
            k_all, v_all = k, v
        if use_cache:
            cache.key_cache[2] = k_all
            cache.value_cache[2] = v_all

        S_len = k_all.shape[-2]
        start_p = S_len - T
        scores = torch.matmul(q, k_all.transpose(-1, -2)) / math.sqrt(self.d)
        # Causal mask
        q_pos = torch.arange(start_p, S_len, device=device).unsqueeze(1)
        k_pos = torch.arange(0, S_len, device=device).unsqueeze(0)
        # Add deterministic RoPE-style relative phase decay so wrong positions immediately diverge!
        rel = (q_pos - k_pos).float()
        scores = scores + 0.05 * torch.cos(0.37 * rel).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = torch.matmul(F.softmax(scores, dim=-1), v_all).squeeze(1)
        h = h + 0.25 * attn
        logits = self.head(h)
        return SimpleNamespace(logits=logits, past_key_values=cache if use_cache else None)


class ByteTokenizer:
    eos_token_id = 0
    bos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [max(2, b % 256) for b in text.encode("utf-8")]
        return ([1] + ids) if add_special_tokens else ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        bs = bytes(i for i in ids if (not skip_special_tokens or i >= 2))
        return bs.decode("utf-8", errors="replace")


def test_vm_and_parser() -> None:
    vm = MinskyVM()
    assert vm.exec_reg("set", 3, 10) == (10, 0)
    assert vm.exec_reg("inc", 3, 5) == (15, 0)
    assert vm.exec_reg("dec", 3, 15) == (0, 0)  # Exact C llb_minsky_decjz parity: pre-dec > 0 takes nonzero branch (z=0)
    assert vm.exec_reg("dec", 3, 1) == (0, 1)  # DECJZ floor at 0 (z=1)
    vm.push(saved_pos=100, budget=256)
    assert vm.depth == 1 and vm.regs[0] == 256 and vm.regs[1] == 1
    vm.push(saved_pos=150, budget=64)
    assert vm.depth == 2
    vm.commit()
    assert vm.depth == 1
    frame, entry = vm.pop([1, 2, 3], "abc", "sum=6")
    assert frame.saved_pos == 100 and entry.handle == 1 and vm.regs[2] == 1
    st, ent = vm.load_spill(1)
    assert st == "ok" and ent is not None and ent.text == "abc"
    assert vm.op_counts["wasted_load"] == 0
    st2, ent2 = vm.load_spill(1)
    assert st2 == "already_loaded" and ent2 is None
    assert vm.op_counts["wasted_load"] == 1

    # v3 CPU Register ABI: R[3..31] persist across default pop(), restore ONLY on rollback_regs=True!
    vm2 = MinskyVM()
    vm2.exec_reg_batch("set 3 10; set 4 5")
    vm2.push(saved_pos=50, budget=256)
    vm2.exec_reg_batch("add 3 7; mul 4 100; add 4 r3; mod 3 5")
    assert vm2.regs[3] == 2 and vm2.regs[4] == 517
    vm2.pop([1], "chunk", "done")
    assert vm2.regs[3] == 2 and vm2.regs[4] == 517  # persisted across default pop!
    vm2.push(saved_pos=60, budget=128)
    vm2.exec_reg_batch("set 3 999")
    vm2.pop([2], "bad", "abort", rollback_regs=True)
    assert vm2.regs[3] == 2  # explicitly rolled back!

    # Paging tests (line-aligned deterministic slice_file_page)
    big_txt = "\n".join(f"line_{i:04d}: " + ("x" * 80) for i in range(60))
    p1, cp1, tp = slice_file_page(big_txt, page=1, page_chars=1800)
    assert cp1 == 1 and tp >= 3 and "line_0000:" in p1
    p_last, cpl, _ = slice_file_page(big_txt, page=tp, page_chars=1800)
    assert cpl == tp and "line_0059:" in p_last
    p_oob, _, _ = slice_file_page(big_txt, page=tp + 1, page_chars=1800)
    assert p_oob == ""

    # Parser tests
    assert parse_trailing_op('hello <minsky_push budget="128"/>')["budget"] == 128
    assert parse_trailing_op("work <minsky_pop>x = 42</minsky_pop>")["summary"] == "x = 42"
    assert parse_trailing_op('abort <minsky_pop rollback_regs="1">bad</minsky_pop>')["rollback_regs"] is True
    assert parse_trailing_op("done <minsky_commit/>")["op"] == "commit"
    assert parse_trailing_op('<minsky_load h="7"/>')["handle"] == 7
    rf = parse_trailing_op('<read_file name="mod_a00.c" page="3"/>')
    assert rf["op"] == "read_file" and rf["name"] == "mod_a00.c" and rf["page"] == 3
    p = parse_trailing_op('<minsky_reg op="add" r="4" v="9"/>')
    assert p["reg_op"] == "add" and p["r"] == 4 and p["v"] == 9
    pb = parse_trailing_op("step 1-5: <minsky_reg>add 3 10; inc 4</minsky_reg>")
    assert pb["op"] == "reg_batch" and pb["expr"] == "add 3 10; inc 4"
    assert parse_trailing_op("<minsky_commit/> trailing text") is None

    # Correctness-gated reward test: wrong answer MUST NEVER get positive efficiency reward
    r_wrong = compute_correctness_gated_reward(False, peak_kv=100, flat_kv_est=10000, op_counts={"pop": 5})
    assert r_wrong["total"] <= 0.0 and r_wrong["eff_term"] == 0.0
    r_right = compute_correctness_gated_reward(True, peak_kv=1000, flat_kv_est=10000, op_counts={"pop": 2})
    assert r_right["total"] > 1.2
    r_q3_direct = compute_correctness_gated_reward(True, peak_kv=500, flat_kv_est=900, op_counts={}, allow_zero_ops_bonus=True)
    assert r_q3_direct["total"] > 1.15
    print("[PASS] test_vm_and_parser")


def test_q8_0_edge_cases() -> None:
    torch.manual_seed(0)
    x = torch.randn(4, 32, 32)
    x[0, 0, 0] = float("nan")
    x[0, 0, 1] = float("inf")
    x[0, 0, 2] = float("-inf")
    x[0, 1, :] = 0.0
    x[0, 2, :] = 1e-12  # subnormal FP16 scale edge case!
    qs, sc, sh, dt = q8_0_pack(x)
    y = q8_0_unpack(qs, sc, sh, dt)
    assert torch.isfinite(y).all()
    assert y[0, 0, 0].item() == 0.0
    assert y[0, 1, :].abs().max().item() == 0.0
    # Clean random block SNR check
    clean = torch.randn(8, 32, 32)
    qs2, sc2, sh2, dt2 = q8_0_pack(clean)
    rec2 = q8_0_unpack(qs2, sc2, sh2, dt2)
    rel_l2 = float(((clean - rec2).norm() / clean.norm()).item())
    snr_db = -20.0 * math.log10(rel_l2)
    assert snr_db > 36.0, f"low Q8_0 SNR: {snr_db}"
    print(f"[PASS] test_q8_0_edge_cases (SNR={snr_db:.2f} dB)")


def test_mock_hybrid_rollback_and_segment_parity() -> None:
    model = MockHybridLM()
    model.eval()
    tok = ByteTokenizer()
    device = torch.device("cpu")

    prefix = tok.encode("System prompt with context for testing Minsky rollback.", add_special_tokens=True)
    junk = tok.encode("Dead end scratchpad branch that mutates GDN recurrent state and conv history deeply!")
    cont = tok.encode('\n<minsky_ret h="1">clean_answer=42</minsky_ret>\n')

    # Exact rollback MUST be literal 0.0 (within FP32 float eps ~1e-6)
    res_exact = run_rollback_case(model, prefix, junk, cont, fmt="exact", n_ar_steps=16, device=device)
    assert res_exact["ar_match_n"] == 16, res_exact
    assert res_exact["step0_max_abs"] < 1e-5, res_exact

    # Nested depth-3 rollback
    res_nest = run_rollback_case(
        model, prefix, junk * 2, cont, fmt="exact", nested_depth=3, n_ar_steps=16, device=device
    )
    assert res_nest["ar_match_n"] == 16 and res_nest["step0_max_abs"] < 1e-5, res_nest

    # Q8_0 & HYBRID_Q8 rollback
    res_q8 = run_rollback_case(model, prefix, junk, cont, fmt="q8_0", n_ar_steps=16, device=device)
    res_hyb = run_rollback_case(model, prefix, junk, cont, fmt="hybrid_q8", n_ar_steps=16, device=device)
    assert res_q8["step0_kl"] < 1e-3 and res_hyb["step0_kl"] < 1e-3

    # Exact G0.3 Segment-Tree Rollout-vs.-Backprop log-prob parity!
    seg_res = run_segment_logprob_parity_test(model, tok, device=device, step_by_step_inject=False, snap_fmt="exact")
    assert seg_res["exact_token_coverage"], seg_res
    assert seg_res["global_max_abs_lp_diff"] < 1e-5, seg_res
    print(
        f"[PASS] test_mock_hybrid_rollback_and_segment_parity "
        f"(exact_rollback={res_exact['step0_max_abs']:.2e}, "
        f"seg_lp_diff={seg_res['global_max_abs_lp_diff']:.2e}, "
        f"segs={seg_res['n_segments']}, toks={seg_res['total_masked_tokens']})"
    )


if __name__ == "__main__":
    test_vm_and_parser()
    test_q8_0_edge_cases()
    test_mock_hybrid_rollback_and_segment_parity()
    print("=== ALL LOCAL MINSKY LAYER 1/2 UNIT TESTS PASSED ===")
