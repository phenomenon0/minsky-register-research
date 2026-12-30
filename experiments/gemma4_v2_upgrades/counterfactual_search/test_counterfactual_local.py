#!/usr/bin/env python3
"""test_counterfactual_local.py — CPU-only unit & mock E2E verification for Upgrade #2
(Suite A AIME 2025 Counterfactual + Suite B Terminal-Bench 2.1 Counterfactual)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

CS_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/counterfactual_search")
V2_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_rollback_20task")
ARCH_DIR = Path("/home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default")
for p in (CS_DIR, V2_DIR, ARCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from container_sandbox import ExecResult  # noqa: E402
from run_aime2025_counterfactual import (  # noqa: E402
    MockAimeSession,
    compute_protocol_sha256,
    extract_gemma4_aime_answer,
    extract_python_block,
    render_aime_report,
    run_arm0_vanilla,
    run_arm1_and_arm2_flat,
    run_arm3_minsky_counterfactual,
    run_isolated_python_check,
    summarize_suite_a,
)
from run_arch_matrix_20task import MockArchSession  # noqa: E402
from run_tb20_counterfactual import (  # noqa: E402
    _run_agent_loop_segment,
    has_disk_changes,
    is_clean_readonly_disk,
    select_winning_branch,
)


def test_gemma4_aime_extractor() -> int:
    cases = [
        ("basic_channel_boxed", "<|channel>thought\nwork<channel|>\nTherefore \\boxed{070}.", None, False, 70, True),
        ("unclosed_thought_death", "<|channel>thought\nmaybe \\boxed{70} still thinking...", "", False, None, False),
        ("rf_forced_final_boxed", "<|channel>thought\nderiving...<channel|>\nFinal Answer: \\boxed{504}", "\\boxed{504}", True, 504, True),
        ("rf_forced_bare_int", "<|channel>thought\nderiving...<channel|>\nFinal Answer: 117.", "117.", True, 117, True),
        ("markdown_bold_final", "<|channel>thought\nok<channel|>\nFinal Answer: **049**", None, False, 49, True),
        ("out_of_range_rejected", "<|channel>thought\nok<channel|>\n\\boxed{1000}", None, False, None, True),
        ("negative_rejected", "<|channel>thought\nok<channel|>\n\\boxed{-12}", None, False, None, True),
        ("multiple_boxed_takes_last", "<|channel>thought\n\\boxed{11}<channel|>\n\\boxed{22} no \\boxed{33}", None, False, 33, True),
        ("zero_allowed", "<|channel>thought\nok<channel|>\n\\boxed{000}", None, False, 0, True),
        ("fallback_think_tag", "work</think>\\boxed{821}", None, False, 821, True),
    ]
    for name, full, ans_txt, rf, exp_ans, exp_closed in cases:
        res = extract_gemma4_aime_answer(full, answer_text=ans_txt, rf_triggered=rf)
        assert res["answer"] == exp_ans, f"[{name}] got {res['answer']}, expected {exp_ans} ({res})"
        assert res["closed_think"] == exp_closed, f"[{name}] closed={res['closed_think']}, expected {exp_closed}"
    diag = extract_gemma4_aime_answer("<|channel>thought\ntry \\boxed{70} ...", "", False)
    assert diag["answer"] is None and diag["think_boxed_diagnostic"] == 70
    return len(cases) + 1


def test_python_sandbox() -> int:
    # 1. Valid ANSWER=<int> script
    r1 = run_isolated_python_check("from fractions import Fraction\nprint('debug', 9999)\nprint('ANSWER=237')")
    assert r1["ok"] and r1["answer"] == 237 and r1["extract_source"] == "ANSWER_tag", r1

    # 2. Valid last-line integer fallback
    r2 = run_isolated_python_check("print(sum(range(10)))")
    assert r2["ok"] and r2["answer"] == 45 and r2["extract_source"] == "last_line_int", r2

    # 3. Timeout enforced
    r3 = run_isolated_python_check("while True: pass", timeout_s=0.6)
    assert (not r3["ok"]) and r3["answer"] is None and r3["error"] in ("timeout", "nonzero_exit_-24", "nonzero_exit_-9"), r3

    # 4. Forbidden import blocked
    r4 = run_isolated_python_check("import os\nprint('ANSWER=1')")
    assert (not r4["ok"]) and r4["error"] == "forbidden_import_or_io_blocked", r4

    # 5. File write blocked (both static open() guard AND read-only tmpdir/RLIMIT_FSIZE kernel backstop)
    r5 = run_isolated_python_check("open('evil.txt','w').write('hello')\nprint('ANSWER=1')")
    assert (not r5["ok"]) and r5["answer"] is None, r5
    r5b = run_isolated_python_check("import io\nio.FileIO('evil2.txt','w').write(b'hello')\nprint('ANSWER=1')")
    assert (not r5b["ok"]) and r5b["answer"] is None, r5b

    # 6. Out-of-range integer rejected
    r6 = run_isolated_python_check("print('ANSWER=1234')")
    assert (not r6["ok"]) and r6["answer"] is None, r6

    # 7. Code block extractor handles closed + unclosed DECJZ fence
    c1 = extract_python_block("<|channel>thought\nok<channel|>\n```python\nprint('ANSWER=70')\n```")
    assert c1 == "print('ANSWER=70')", c1
    c2 = extract_python_block("<|channel>thought\nok<channel|>\n```python\nprint('ANSWER=82')", "print('ANSWER=82')", rf_triggered=True)
    assert c2 == "print('ANSWER=82')", c2
    return 8


def test_suite_a_mock_e2e() -> int:
    sess = MockAimeSession(ctx_cap=12288, fold=True)
    probs = [
        {"id": "MOCK-01", "index": 0, "raw_prompt": "MOCK_P1 base problem", "answer": 70, "prompt_sha256": "a" * 64},
        {"id": "MOCK-02", "index": 1, "raw_prompt": "MOCK_P2 pair problem", "answer": 117, "prompt_sha256": "b" * 64},
        {"id": "MOCK-03", "index": 2, "raw_prompt": "MOCK_P3 trap problem", "answer": 504, "prompt_sha256": "c" * 64},
    ]
    records = []
    for p in probs:
        gold = p["answer"]
        r0 = run_arm0_vanilla(sess, p["raw_prompt"], 2048)
        r1, r2 = run_arm1_and_arm2_flat(sess, p["raw_prompt"], 2048, 256)
        r3a, r3b = run_arm3_minsky_counterfactual(sess, p["raw_prompt"], 2048, 256)
        for r in (r0, r1, r2, r3a, r3b):
            r["correct"] = (r["final_pred"] == gold)
        r2["oracle_correct"] = gold in r2["candidates"]
        r3a["oracle_correct"] = gold in r3a["candidates"]
        r3b["oracle_correct"] = gold in r3b["candidates"]
        records.append({"id": p["id"], "index": p["index"], "gold": gold, "Arm0": r0, "Arm1": r1, "Arm2": r2, "Arm3A": r3a, "Arm3B": r3b})

    # Verify expected escalation ladder: Arm0=0 -> Arm1=1 -> Arm2=1 -> Arm3A=2 -> Arm3B=3!
    summ = summarize_suite_a(records)
    assert summ["arms"]["Arm0"]["correct"] == 0, summ["arms"]
    assert summ["arms"]["Arm1"]["correct"] == 1, summ["arms"]
    assert summ["arms"]["Arm2"]["correct"] == 1, summ["arms"]
    assert summ["arms"]["Arm3A"]["correct"] == 2, summ["arms"]
    assert summ["arms"]["Arm3B"]["correct"] == 3, summ["arms"]
    assert summ["determinism_canary"]["arm3_b1_matches_arm1_pred"] == 3
    assert summ["determinism_canary"]["arm3_b1_matches_arm1_text"] == 3
    assert records[0]["Arm3A"]["early_exited"] is True and records[0]["Arm3A"]["num_branches"] == 2
    assert records[1]["Arm3A"]["early_exited"] is False and records[1]["Arm3A"]["num_branches"] == 3
    assert records[2]["Arm3B"]["vote_rule"] == "python_computed"
    # Verify report renders cleanly
    receipt = {
        "protocol_version": "test",
        "protocol_sha256": compute_protocol_sha256(2048, 256, 12288, True),
        "prereg_sha256": "0" * 64,
        "dataset_sha256": "1" * 64,
        "timestamp_utc": "2026-12-21T00:00:00Z",
        "config": {"model_path": "mock", "session_bin": "mock", "ctx_cap": 12288, "fold": True, "budget": 2048, "rf_toks": 256},
        "summary": summ,
        "per_problem": records,
    }
    md = render_aime_report(receipt)
    assert "## SUMMARY" in md and "Arm 3A" in md and "Arm 3B" in md
    return 3


class _FakeSandbox:
    def __init__(self, cmds_behavior: dict[str, tuple[int, str, str, bool]] | None = None) -> None:
        self.initial_pwd = "/app"
        self.initial_ls = "README.md\ndata.txt"
        self.changed = False
        self.behavior = cmds_behavior or {}

    def exec_cmd(self, cmd: str) -> ExecResult:
        if cmd in self.behavior:
            rc, out, err, mut = self.behavior[cmd]
            if mut:
                self.changed = True
            return ExecResult(cmd, rc, out, err, 0.05, False)
        if "touch" in cmd or ">" in cmd:
            self.changed = True
            return ExecResult(cmd, 0, "ok\n", "", 0.05, False)
        if "false" in cmd or "fail" in cmd:
            return ExecResult(cmd, 1, "", "Error: check failed\n", 0.05, False)
        return ExecResult(cmd, 0, "listing ok\n", "", 0.05, False)

    def monotonic_disk_summary(self) -> str:
        return "cwd=/app; changed_paths=A:/app/out.txt" if self.changed else "cwd=/app; changed_paths=none"


def test_suite_b_selector_and_loop() -> int:
    # 1. Selector zero-cheating priority rules
    b1_pass = {"selfcheck_passed": True, "emitted_done": True, "has_disk_changes": True, "stop_reason": "selfcheck_passed", "last_failed": False}
    assert select_winning_branch(b1_pass, None) == ("branch1", "b1_selfcheck_passed_no_b2")

    b1_clean_maxt = {"selfcheck_passed": False, "emitted_done": False, "has_disk_changes": True, "stop_reason": "max_turns", "last_failed": False}
    b2_degraded = {"selfcheck_passed": False, "emitted_done": False, "has_disk_changes": True, "stop_reason": "kv_exhausted", "last_failed": True}
    assert select_winning_branch(b1_clean_maxt, b2_degraded) == ("branch1", "b1_clean_vs_b2_degraded")

    b1_kvexh = {"selfcheck_passed": False, "emitted_done": False, "has_disk_changes": True, "stop_reason": "kv_exhausted", "last_failed": True}
    b2_sc_pass = {"selfcheck_passed": True, "emitted_done": True, "has_disk_changes": True, "stop_reason": "selfcheck_passed", "last_failed": False}
    assert select_winning_branch(b1_kvexh, b2_sc_pass) == ("branch2", "b2_selfcheck_passed")

    # 2. Tier-1 checkpoint advances across read-only recon ONLY while changed_paths=none, then stops advancing on write!
    sess = MockArchSession(
        ctx_cap=12288,
        scripted_replies=[
            "<|channel>thought\nrecon<channel|><bash>ls -A1F</bash>",
            "<|channel>thought\nwrite<channel|><bash>echo hi > /app/out.txt</bash>",
            "<|channel>thought\ndone<channel|><done/>",
            "<|channel>thought\nselfcheck<channel|><bash>cat /app/out.txt</bash>",
        ],
    )
    sb = _FakeSandbox()
    sess.reset()
    r_pf = sess.prefill("system + task", parse_special=True, add_bos=True)
    pr0 = sess.push(slot=0)
    init_t1 = pr0["saved_pos"]
    seg = _run_agent_loop_segment(
        session=sess,
        sb=sb,
        cur_pos=r_pf["pos"],
        max_turns=8,
        max_total_tokens=1280,
        max_think_tokens=512,
        max_answer_tokens=768,
        obs_max_chars=2400,
        diag_max_chars=420,
        min_turn_headroom=1024,
        branch_label="branch1",
        allow_tier1_advance=True,
        max_recon_turns=2,
        escalate_on_selfcheck_fail=True,
    )
    assert seg["selfcheck_passed"] is True, seg
    assert seg["tier1_turn"] == 1 and seg["tier1_pos"] > init_t1, seg
    assert seg["n_push"] == 1 and seg["n_commit"] == 1, seg

    # 3. Failing self-check triggers escalation on Branch 1 cleanly!
    sess2 = MockArchSession(
        ctx_cap=12288,
        scripted_replies=[
            "<|channel>thought\nwrite<channel|><bash>echo bad > /app/out.txt</bash>",
            "<|channel>thought\ndone<channel|><done/>",
            "<|channel>thought\nselfcheck<channel|><bash>false</bash>",
        ],
    )
    sb2 = _FakeSandbox()
    sess2.reset()
    r_pf2 = sess2.prefill("system + task", parse_special=True, add_bos=True)
    sess2.push(slot=0)
    seg2 = _run_agent_loop_segment(
        session=sess2,
        sb=sb2,
        cur_pos=r_pf2["pos"],
        max_turns=8,
        max_total_tokens=1280,
        max_think_tokens=512,
        max_answer_tokens=768,
        obs_max_chars=2400,
        diag_max_chars=420,
        min_turn_headroom=1024,
        branch_label="branch1",
        allow_tier1_advance=True,
        max_recon_turns=2,
        escalate_on_selfcheck_fail=True,
    )
    assert seg2["selfcheck_passed"] is False and seg2["stop_reason"] == "selfcheck_failed", seg2
    assert has_disk_changes("cwd=/app; changed_paths=A:/app/a") and is_clean_readonly_disk("cwd=/app; changed_paths=none")
    return 6


def test_prereg_and_datasets_integrity() -> int:
    prereg_p = CS_DIR / "PREREG_COUNTERFACTUAL.md"
    sha_p = CS_DIR / "PREREG_COUNTERFACTUAL.sha256"
    assert prereg_p.exists() and sha_p.exists(), "Missing PREREG or sha256"
    actual = hashlib.sha256(prereg_p.read_bytes()).hexdigest()
    recorded = sha_p.read_text(encoding="utf-8").strip().split()[0]
    assert actual == recorded, f"PREREG sha mismatch: {actual} != {recorded}"

    aime = json.loads(Path("/home/omen/minsky-register-research/receipts/aime2025_problems.json").read_text(encoding="utf-8"))
    assert aime["count"] == 30 and len(aime["problems"]) == 30
    tb20 = json.loads((V2_DIR / "tasks_20_manifest.json").read_text(encoding="utf-8"))
    assert tb20["n_tasks"] == 20 and len(tb20["tasks"]) == 20
    return 3


def main() -> None:
    n1 = test_gemma4_aime_extractor()
    n2 = test_python_sandbox()
    n3 = test_suite_a_mock_e2e()
    n4 = test_suite_b_selector_and_loop()
    n5 = test_prereg_and_datasets_integrity()
    print(
        f"[ALL PASS] Upgrade #2 CPU unit & mock E2E tests: "
        f"extractor={n1}, py_sandbox={n2}, suiteA_e2e={n3}, suiteB_loop={n4}, integrity={n5}"
    )


if __name__ == "__main__":
    main()
