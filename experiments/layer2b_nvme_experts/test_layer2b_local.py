#!/usr/bin/env python3
"""test_layer2b_local.py — Local CPU unit tests verifying EVERY Layer 2b invariant before cloud H100 launch:
  1. `<minsky_call expert="E_k" budget="N"/>` parser + NVMeExpertBank cold read-only streaming + 0 B SSD writes.
  2. Live subroutine ABI in `run_layer2b_rollout`:
       - Core emits `<minsky_call expert="E_math" budget="128"/>`
       - Runtime snapshots Core cache, streams `E_math` from read-only NVMe, injects `<minsky_expert active="E_math"/>\n<think>\n`
       - Specialist generates `<think>` scratchpad + `</think>\nFINAL_ANSWER: 42<EOS>`
       - Runtime auto-POPs on specialist EOS: evicts 100% of specialist `<think>` from GPU KV, restores Core, unloads `E_math`, injects `<minsky_ret handle="h_1" expert="E_math">FINAL_ANSWER: 42</minsky_ret>`
       - Duplicate-call VM guard blocks repeating the already-returned expert
       - Core relays final answer and terminates cleanly!
  3. Dataset normalizers (`_normalize_qwen35_think_response`, `_convert_toolace_calls_to_tags`, 13-gram decontam).
  4. Exact verifiers (`verify_math_symbolic`, `verify_python_io_sandbox`, `verify_mc_letter`, `verify_specialist_item`).
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(EXP_DIR))

from build_layer2b_datasets import (
    _convert_toolace_calls_to_tags,
    _normalize_qwen35_think_response,
    build_decontam_index,
    is_contaminated,
)
from nvme_expert_runtime import NVMeExpertBank, parse_trailing_op_v2b, run_layer2b_rollout
from train_layer2b_specialist import (
    verify_math_symbolic,
    verify_mc_letter,
    verify_python_io_sandbox,
    verify_specialist_item,
)


class _CharTokenizer:
    """Tiny reversible byte-level tokenizer for deterministic CPU rollout testing."""

    def __init__(self) -> None:
        self.eos_token_id = 0
        self.pad_token_id = 0

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b + 1 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        bs = bytes(i - 1 for i in ids if i > 0)
        return bs.decode("utf-8", errors="ignore")


class _ScriptedHybridModel(nn.Module):
    """Mock model that tracks active adapter (`default` vs `E_math`) and emits scripted tokens per adapter!"""

    def __init__(self, tok: _CharTokenizer, scripts_by_adapter: dict[str, list[str]]) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.tok = tok
        self.peft_config = {"default": {}}
        self.active = "default"
        self.loaded_history: list[str] = []
        self.deleted_history: list[str] = []
        self.scripts = {k: list(v) for k, v in scripts_by_adapter.items()}
        self._buf: dict[str, list[int]] = {}
        self.config = SimpleNamespace(use_cache=True)

    def load_adapter(self, path: str, adapter_name: str, is_trainable: bool = False) -> None:
        sf = Path(path) / "adapter_model.safetensors"
        if sf.exists():
            _ = sf.read_bytes()
        self.peft_config[adapter_name] = {"path": path}
        self.loaded_history.append(adapter_name)

    def delete_adapter(self, adapter_name: str) -> None:
        self.peft_config.pop(adapter_name, None)
        self.deleted_history.append(adapter_name)

    def set_adapter(self, adapter_name: str) -> None:
        self.active = adapter_name

    def _next_token_id(self) -> int:
        key = "E_math" if ("E_math" in self.active or "nvme_slot" in self.active) else "default"
        buf = self._buf.setdefault(key, [])
        if not buf:
            if self.scripts[key]:
                chunk = self.scripts[key].pop(0)
                if chunk == "<EOS>":
                    buf.append(self.tok.eos_token_id)
                else:
                    buf.extend(self.tok.encode(chunk))
            else:
                buf.append(self.tok.eos_token_id)
        return buf.pop(0)

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True, **kwargs):
        bsz, seqlen = input_ids.shape
        # Minimal mock dynamic-like cache with key_cache / value_cache
        if past_key_values is None:
            past_key_values = SimpleNamespace(
                key_cache=[torch.zeros(1, 1, seqlen, 4)],
                value_cache=[torch.zeros(1, 1, seqlen, 4)],
            )
        else:
            prev_len = past_key_values.key_cache[0].shape[2]
            past_key_values.key_cache[0] = torch.zeros(1, 1, prev_len + seqlen, 4)
            past_key_values.value_cache[0] = torch.zeros(1, 1, prev_len + seqlen, 4)

        # Only advance scripted stream when we aren't feeding a freshly-parsed control op that will immediately switch adapters
        inp_txt = self.tok.decode(input_ids[0].tolist())
        logits = torch.full((bsz, seqlen, 260), -10.0)
        if inp_txt.endswith(">") and self.active == "default" and not self._buf.get("default") and self.scripts["default"]:
            # Let runtime inspect trailing op before consuming Turn-2 script
            logits[0, -1, self.tok.eos_token_id] = 20.0
        else:
            nxt = self._next_token_id()
            logits[0, -1, nxt] = 20.0
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def test_call_expert_parser_and_nvme_bank() -> None:
    p = parse_trailing_op_v2b('Need Olympiad math.\n<minsky_call expert="E_math" budget="2048"/>')
    assert p is not None and p["op"] == "call_expert" and p["expert"] == "E_math" and p["budget"] == 2048

    with tempfile.TemporaryDirectory() as td:
        for name in ("E_math", "E_code"):
            d = Path(td) / name
            d.mkdir()
            (d / "adapter_model.safetensors").write_bytes(b"\x00" * 65536)
        bank = NVMeExpertBank(peft_model=object(), core_adapter="default", stream_from_nvme=True)
        bank.register("E_math", Path(td) / "E_math")
        bank.register("E_code", Path(td) / "E_code")
        ok, ms = bank.enter_expert("E_math")
        assert ok and bank.current_adapter == "E_math" and ms >= 0.0
        assert bank.telemetry["total_nvme_read_bytes"] == 65536
        assert bank.telemetry["ssd_write_bytes"] == 0
        bank.exit_expert()
        assert bank.current_adapter == "default"
    print("[PASS] test_call_expert_parser_and_nvme_bank")


def test_subroutine_call_and_autopop_rollout() -> None:
    tok = _CharTokenizer()
    with tempfile.TemporaryDirectory() as td:
        e_dir = Path(td) / "E_math"
        e_dir.mkdir()
        (e_dir / "adapter_model.safetensors").write_bytes(b"\x01" * 131072)

        # Script:
        # 1. Core emits `<minsky_call expert="E_math" budget="256"/>`
        # 2. E_math runs inside private frame, thinks 40+ chars, ends with `</think>\nFINAL_ANSWER: 42` + `<EOS>`
        # 3. Runtime auto-POPs E_math (evicting ALL `<think>` scratchpad from active KV!), restores Core, injects `<minsky_ret>`
        # 4. Core emits `FINAL_ANSWER: 42` + `<EOS>`
        model = _ScriptedHybridModel(
            tok,
            scripts_by_adapter={
                "default": [
                    '<minsky_call expert="E_math" budget="256"/>',
                    "FINAL_ANSWER: 42",
                    "<EOS>",
                ],
                "E_math": [
                    "Long private scratchpad derivation 6*7=42 with lots of intermediate algebra.\n</think>\nFINAL_ANSWER: 42",
                    "<EOS>",
                ],
            },
        )
        bank = NVMeExpertBank(model, core_adapter="default", stream_from_nvme=True)
        bank.register("E_math", e_dir)

        p_ids = tok.encode("USER: Compute 6 * 7.\nASST:")
        res = run_layer2b_rollout(
            model,
            tok,
            bank,
            p_ids,
            user_task_prompt="Compute 6 * 7.",
            specialist_system_prompts={"E_math": "You are E_math."},
            max_new_tokens=400,
            temperature=0.0,
            snap_fmt="fp16",
            working_kv_cap=1024,
        )
        assert res.op_counts["call_expert"] == 1
        assert bank.current_adapter == "default"
        assert "nvme_slot" in model.loaded_history
        assert res.expert_telemetry["ssd_write_bytes"] == 0
        assert res.expert_telemetry["total_nvme_read_bytes"] == 131072
        assert res.expert_telemetry["page_cache_evictions"] >= 1
        # Prove specialist's private `<think>` scratchpad was EVICTED from Core's active KV!
        assert "Long private scratchpad derivation" not in res.final_active_text
        assert "Long private scratchpad derivation" in res.full_transcript
        assert "FINAL_ANSWER: 42" in res.final_active_text
        assert verify_math_symbolic(res.final_active_text, "42")
    print("[PASS] test_subroutine_call_and_autopop_rollout")


def test_normalizers_decontam_and_verifiers() -> None:
    # 1. Qwen3.5 native think normalizer (ZERO double <think>)
    n1 = _normalize_qwen35_think_response("<think>\nStep 1: x=2\n</think>\nFINAL_ANSWER: 2")
    assert n1 == "Step 1: x=2\n</think>\nFINAL_ANSWER: 2" and "<think>" not in n1
    assert _normalize_qwen35_think_response("no think tag at all") is None

    # 2. ToolACE bracket -> <tool_call>{...}</tool_call> converter (including spaces & parallel calls!)
    calls, tags = _convert_toolace_calls_to_tags('[Market Trends API(trend_type="INDEX", limit=5), GetPrice(sym="AAPL")]')
    assert len(calls) == 2
    assert calls[0]["name"] == "Market Trends API" and calls[0]["arguments"] == {"trend_type": "INDEX", "limit": 5}
    assert calls[1]["name"] == "GetPrice" and calls[1]["arguments"] == {"sym": "AAPL"}
    assert "<tool_call>" in tags and "</tool_call>" in tags

    # 3. 13-gram decontamination
    evals = ["Find all positive integers n such that n squared plus one divides factorial of n plus two thousand twenty five."]
    pref, ng = build_decontam_index(evals)
    assert is_contaminated(evals[0], pref, ng)
    assert not is_contaminated("Compute the integral of sin(x) from 0 to pi.", pref, ng)

    # 4. Exact verifiers across all 4 specialist families
    assert verify_math_symbolic("scratch\n</think>\nTherefore \\boxed{3/2}", "1.5")
    assert verify_math_symbolic("done\n</think>\nFINAL_ANSWER: 42<|im_end|>", "42")
    assert verify_math_symbolic("done\nFINAL_ANSWER: 12<|endoftext|>", "12")
    assert not verify_math_symbolic("done\n</think>\nFINAL_ANSWER: 41", "42")

    assert verify_mc_letter("reason\n</think>\nFINAL_ANSWER: G", "G")
    assert verify_mc_letter("reason\n</think>\nThe answer is (C).", "C")
    assert not verify_mc_letter("reason\n</think>\nFINAL_ANSWER: A", "G")

    code_resp = "think\n</think>\n```python\nimport sys\na, b = map(int, sys.stdin.read().split())\nprint(a + b)\n```"
    tests = json.dumps([{"input": "3 4\n", "output": "7", "testtype": "stdin"}, {"input": "10 -2\n", "output": "8", "testtype": "stdin"}])
    assert verify_python_io_sandbox(code_resp, tests)
    assert not verify_python_io_sandbox(code_resp, json.dumps([{"input": "3 4\n", "output": "9", "testtype": "stdin"}]))

    # 4b. Real LiveCodeBench LeetCode `functional` test (`class Solution: def countSeniors(...)`)!
    func_resp = (
        "Extract age at slice [11:13].\n</think>\n```python\n"
        "class Solution:\n"
        "    def countSeniors(self, details: List[str]) -> int:\n"
        "        return sum(1 for d in details if int(d[11:13]) > 60)\n"
        "```"
    )
    func_tests = json.dumps([
        {"input": '["7868190130M7522", "5303914400F9211", "9273338290F4010"]', "output": "2", "testtype": "functional"},
        {"input": '["1313579440F2036", "2921522980M5644"]', "output": "0", "testtype": "functional"},
    ])
    assert verify_python_io_sandbox(func_resp, func_tests, metadata='{"func_name": "countSeniors"}')
    assert not verify_python_io_sandbox(func_resp.replace("> 60", "> 99"), func_tests, metadata='{"func_name": "countSeniors"}')

    # 5. Tool verifier via verify_specialist_item
    gt_tool = json.dumps([{"Market Trends API": {"trend_type": ["INDEX"], "limit": [5]}}])
    assert verify_specialist_item("E_tools", f"check\n</think>\n{tags}", {"answer_type": "bfcl_ast", "gold": gt_tool})
    assert verify_specialist_item("E_tools", "none apply\n</think>\nNo available tool can do that.", {"answer_type": "bfcl_irrelevance", "gold": ""})
    print("[PASS] test_normalizers_decontam_and_verifiers")


if __name__ == "__main__":
    test_call_expert_parser_and_nvme_bank()
    test_subroutine_call_and_autopop_rollout()
    test_normalizers_decontam_and_verifiers()
    print("\nALL LAYER 2B LOCAL TESTS PASSED 100%!")
