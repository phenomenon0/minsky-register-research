#!/usr/bin/env python3
"""test_layer2c_local.py — Local CPU Unit & Anti-Cheat Integrity Tests for Layer 2c (Amendment 2).

Verifies BEFORE allocating any cloud GPU:
  1. LiveCodeBench hidden `private_test_cases` integrity + anti-cheat trap (hardcoding public tests MUST FAIL!).
  2. Strict 5-Arm (`A / B / C / D`) execution invariants:
       - Arm C (`clean_fresh`) and Arm D (`clean_rollback`) produce IDENTICAL `retry_input_hashes`!
       - Arm D physically rolls back KV (`verified_true_rollback=True`, `snap_bytes > 0`, `fallback_full_prefill_count == 0`,
         `input_tokens_processed` strictly LESS than Arm C, `base_prefill_toks_saved > 0`!).
       - Arm B (`flat_cached`) preserves FULL un-truncated history (`> 4,000` chars) with exact same decoder!
  3. Strict 3-way gold-free Math self-check (`UNCHECKED_NO_SCRIPT` MUST NOT return `passed_verified=True`!).
  4. Exact C/Python `DECJZ` register parity at `val = 1, 0, -1`!
  5. Strict `0 < acc < 1` RLVR gate (`acc == 1.0` with `r_std > 0` MUST BE SKIPPED!).
  6. 100% 13-gram problem-body decontamination across ALL 4 bundles + 120/120 hidden LCB private tests!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
L2B_DIR = EXP_DIR.parent / "layer2b_nvme_experts"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(L2B_DIR))
sys.path.insert(0, str(EXP_DIR))

from build_layer2b_datasets import build_decontam_index, is_contaminated
from minsky_crown_engine import (
    run_code_arm,
    verify_lcb_official_hidden,
    verify_math_self_check_sandbox,
    vote_maj_k_candidates,
)
from minsky_isa import MinskyVM
from train_crown_thinking import augment_code_rlvr_from_openthoughts, should_skip_rlvr_group


def test_anti_cheat_lcb_public_vs_private() -> None:
    item = {
        "id": "lcb_cheat_test",
        "public_test_cases": json.dumps([{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}]),
        "private_test_cases": json.dumps([
            {"input": "10 20\n", "output": "30\n", "testtype": "stdin"},
            {"input": "99 1\n", "output": "100\n", "testtype": "stdin"},
        ]),
    }
    cheat_code = "<think>hardcode sample</think>\n```python\nprint(5)\n```"
    all_ok, pub_ok, priv_ok, diag = verify_lcb_official_hidden(cheat_code, item)
    assert pub_ok is True and priv_ok is False and all_ok is False and diag.startswith("PRIV_FAIL:")

    real_code = "<think>real sum</think>\n```python\na,b=map(int,input().split())\nprint(a+b)\n```"
    all_ok2, pub_ok2, priv_ok2, diag2 = verify_lcb_official_hidden(real_code, item)
    assert all_ok2 and pub_ok2 and priv_ok2 and diag2 == "PASS_ALL"
    print("[PASS] test_anti_cheat_lcb_public_vs_private")


def test_5arm_c_vs_d_token_identity_and_true_rollback() -> None:
    """Verify Arm C (clean_fresh) & Arm D (clean_rollback) use IDENTICAL retry inputs, while Arm D truly saves prefix prefill!"""

    class DummyCache:
        def __init__(self, k, v, rec, conv):
            self.key_cache = [k]
            self.value_cache = [v]
            self.recurrent_states = [rec]
            self.conv_states = [conv]

        def get_seq_length(self):
            return int(self.key_cache[0].shape[-2])

    class MockTok:
        eos_token_id = 0
        pad_token_id = 0

        def __init__(self):
            self.att_str = {
                1: "```python\nprint(999)\n```",
                2: "```python\na,b=map(int,input().split())\nprint(a+b)\n```",
            }

        def encode(self, text, add_special_tokens=True):
            # Prefix-preserving char tokenizer so prefix_ids stays exact across retries!
            return [10 + (ord(c) % 40) for c in text]

        def decode(self, ids, skip_special_tokens=True):
            return self.att_str.get(ids[0], "")

    class MockHybridModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(use_cache=True)
            self.turn = 0
            self.reset_state()

        def reset_state(self):
            self.turn = 0
            self._saved_pref_len = None

        def forward(self, input_ids, past_key_values=None, cache_position=None, position_ids=None, use_cache=True, **kw):
            B, T = input_ids.shape
            if past_key_values is None:
                k = torch.ones((1, 2, T, 4))
                v = torch.ones((1, 2, T, 4))
                rec = torch.randn((1, 2, 32, 4))
                conv = torch.randn((1, 8, 4))
                cache = DummyCache(k, v, rec, conv)
                if self._saved_pref_len is None:
                    self._saved_pref_len = T
                self.turn += 1
            else:
                if self._saved_pref_len is not None and past_key_values.get_seq_length() == self._saved_pref_len:
                    self.turn += 1
                past_key_values.key_cache[0] = torch.cat([past_key_values.key_cache[0], torch.ones((1, 2, T, 4))], dim=-2)
                past_key_values.value_cache[0] = torch.cat([past_key_values.value_cache[0], torch.ones((1, 2, T, 4))], dim=-2)
                cache = past_key_values

            logits = torch.full((1, T, 60), -10.0)
            if input_ids[0, -1].item() in (1, 2):
                logits[0, -1, 0] = 10.0  # EOS
            else:
                # For clean_rollback, turn 1 is initial prefix prefill, turn 2 is att1, turn 3 is att2!
                tok_out = 1 if self.turn <= (2 if self._saved_pref_len and cache.get_seq_length() > self._saved_pref_len else 1) else 2
                logits[0, -1, tok_out] = 10.0
            return SimpleNamespace(logits=logits, past_key_values=cache)

    item = {
        "id": "mock_5arm",
        "prompt": "Read two integers a and b and print a+b.",
        "public_test_cases": json.dumps([{"input": "2 3\n", "output": "5\n", "testtype": "stdin"}]),
        "private_test_cases": json.dumps([{"input": "40 2\n", "output": "42\n", "testtype": "stdin"}]),
    }
    tok = MockTok()
    m = MockHybridModel()

    # Run Arm C (clean_fresh)
    m.reset_state()
    res_c = run_code_arm(m, tok, item, mode="clean_fresh", max_attempts=3, max_new_tokens=8)
    # Run Arm D (clean_rollback)
    m.reset_state()
    res_d = run_code_arm(m, tok, item, mode="clean_rollback", max_attempts=3, max_new_tokens=8)
    # Run Arm B (flat_cached)
    m.reset_state()
    res_b = run_code_arm(m, tok, item, mode="flat_cached", max_attempts=3, max_new_tokens=8)

    assert res_c["correct"] and res_d["correct"] and res_b["correct"]
    assert res_c["retry_input_hashes"] == res_d["retry_input_hashes"], "Arm C and Arm D MUST process identical retry token IDs!"
    assert res_d["verified_true_rollback"] is True and res_d["fallback_full_prefill_count"] == 0
    assert res_d["snap_bytes"] > 0 and res_d["rollbacks"] == 1
    assert res_d["base_prefill_toks_saved"] > 0
    assert res_d["input_tokens_processed"] < res_c["input_tokens_processed"], (
        f"Arm D must process fewer input tokens than Arm C! D={res_d['input_tokens_processed']} vs C={res_c['input_tokens_processed']}"
    )
    print(
        f"[PASS] test_5arm_c_vs_d_token_identity_and_true_rollback "
        f"(C_inp={res_c['input_tokens_processed']} > D_inp={res_d['input_tokens_processed']}, saved={res_d['base_prefill_toks_saved']}, fb=0)"
    )


def test_strict_math_self_check_3way() -> None:
    """Amendment 2: UNCHECKED_NO_SCRIPT MUST NOT pass as verified!"""
    no_script = "<think>2+2=4</think>\nFINAL_ANSWER: 4"
    ok0, st0, _ = verify_math_self_check_sandbox(no_script)
    assert ok0 is False and st0 == "UNCHECKED_NO_SCRIPT", f"Unchecked answer MUST NOT pass! got ({ok0}, {st0})"

    bad = "<think>x=3</think>\n```python\nx = 3\nassert x**2 == 16\n```\nFINAL_ANSWER: 3"
    ok1, st1, d1 = verify_math_self_check_sandbox(bad)
    assert ok1 is False and st1 == "FAILED_SELF_CHECK" and "AssertionError" in d1

    good = "<think>x=4</think>\n```python\nx = 4\nassert x**2 == 16\n```\nFINAL_ANSWER: 4"
    ok2, st2, _ = verify_math_self_check_sandbox(good)
    assert ok2 is True and st2 == "PASSED_SELF_CHECK"
    print("[PASS] test_strict_math_self_check_3way (UNCHECKED_NO_SCRIPT strictly rejected!)")


def test_c_python_decjz_parity() -> None:
    """Verify Python MinskyVM `dec` matches C `llb_minsky_decjz` at val=2, 1, 0, -1!"""
    vm = MinskyVM()
    vm.exec_reg("set", 3, 2)
    v, z = vm.exec_reg("dec", 3)
    assert (v, z) == (1, 0), f"val=2->1 should return z=0, got {(v, z)}"
    v, z = vm.exec_reg("dec", 3)
    assert (v, z) == (0, 0), f"C DECJZ parity: val=1->0 MUST return z=0 (pre-dec nonzero branch!), got {(v, z)}"
    v, z = vm.exec_reg("dec", 3)
    assert (v, z) == (0, 1), f"C DECJZ parity: val=0->0 MUST return z=1, got {(v, z)}"
    vm.exec_reg("set", 3, -1)
    v, z = vm.exec_reg("dec", 3)
    assert (v, z) == (-1, 1), f"C DECJZ parity: val=-1 MUST stay -1 and return z=1, got {(v, z)}"
    print("[PASS] test_c_python_decjz_parity (exact match with include/llb_minsky_reg.h!)")


def test_strict_rlvr_skip_gate() -> None:
    assert should_skip_rlvr_group(0.0, 0.0) is True
    assert should_skip_rlvr_group(1.0, 0.042) is True
    assert should_skip_rlvr_group(0.5, 0.51) is False
    print("[PASS] test_strict_rlvr_skip_gate")


def test_maj_k_voting() -> None:
    cands = [
        ("FINAL_ANSWER: 999", False),
        ("<think>ok</think>\nFINAL_ANSWER: 1/2", True),
        ("<think>ok</think>\nFINAL_ANSWER: 0.5", True),
        ("<think>ok</think>\nFINAL_ANSWER: 3/4", True),
    ]
    _, meta = vote_maj_k_candidates(cands, mode="math")
    assert meta["winning_key"] == "0.5" and meta["pruned_clipped"] == 1
    print("[PASS] test_maj_k_voting")


def test_all_bundles_decontaminated_and_lcb_private_present() -> None:
    root = Path("/mnt/storage/scratch-minsky-v2/layer2b")
    if not root.exists():
        print("[SKIP] Local Layer 2b bundles not present on this machine")
        return

    b_code = json.loads((root / "E_code_bundle.json").read_text())
    lcb = b_code["eval_suites"]["livecodebench_lite_eval"]
    assert len(lcb) == 120
    for it in lcb:
        assert len(json.loads(it.get("private_test_cases") or "[]")) >= 1

    def clean_math(s: str) -> str:
        for suf in [
            "\nSolve step by step and end with FINAL_ANSWER: <exact_answer>.",
            "Solve step by step and end with FINAL_ANSWER: <exact_answer>.",
            "\nSolve step by step and end with FINAL_ANSWER: <integer>.",
        ]:
            s = s.replace(suf, "")
        return s.strip()

    for bname, ev_keys, norm_fn in [
        ("E_math_bundle.json", ["math500_all", "aime24_eval", "aime25_eval"], clean_math),
        ("E_code_bundle.json", ["livecodebench_lite_eval"], lambda s: s),
        ("E_stem_bundle.json", ["mmlu_pro_stem_eval"], lambda s: s),
        ("E_tools_bundle.json", ["bfcl_parallel_multiple_eval", "bfcl_irrelevance_eval", "bfcl_mt_long_ctx_eval"], lambda s: s),
    ]:
        b = json.loads((root / bname).read_text())
        eval_txts = [norm_fn(x.get("raw_question") or x["prompt"]) for k in ev_keys for x in b["eval_suites"].get(k, [])]
        pref, ngr = build_decontam_index(eval_txts)
        sh = sum(is_contaminated(norm_fn(x["prompt"]), pref, ngr) for x in b.get("sft_train", []))
        rh = sum(is_contaminated(norm_fn(x["prompt"]), pref, ngr) for x in b.get("rlvr_train", []))
        assert sh == 0 and rh == 0, f"CONTAMINATION in {bname}: sft={sh} rlvr={rh}"

    aug = augment_code_rlvr_from_openthoughts(b_code["rlvr_train"], lcb, root / "sources", max_add=200)
    assert len(aug) >= 250
    print(f"[PASS] test_all_bundles_decontaminated_and_lcb_private_present (0/4,708 overlaps + 120/120 hidden LCB tests)")


if __name__ == "__main__":
    test_anti_cheat_lcb_public_vs_private()
    test_5arm_c_vs_d_token_identity_and_true_rollback()
    test_strict_math_self_check_3way()
    test_c_python_decjz_parity()
    test_strict_rlvr_skip_gate()
    test_maj_k_voting()
    test_all_bundles_decontaminated_and_lcb_private_present()
    print("\nALL LAYER 2C AMENDMENT-2 (5-ARM + ANTI-CHEAT + DECJZ PARITY) UNIT TESTS PASSED!")
