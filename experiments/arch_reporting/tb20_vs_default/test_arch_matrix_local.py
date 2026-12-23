#!/usr/bin/env python3
"""test_arch_matrix_local.py — CPU-only unit & Podman regression suite for run_arch_matrix_20task.py."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ARCH_DIR = Path("/home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default")
V2_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_rollback_20task")
sys.path.insert(0, str(ARCH_DIR))
sys.path.insert(0, str(V2_DIR))

from container_sandbox import ExecResult
from run_arch_matrix_20task import (
    GEMMA4_TEMPLATE,
    MockArchSession,
    QWEN35_TEMPLATE,
    compare_two_arms,
    load_run2_reference_arms,
    run_task_arm,
    should_selective_rollback,
)


def test_selective_rollback_policy() -> None:
    # 1. Truncated partial code draft (cmd=None) MUST NEVER roll back!
    do_pop, r = should_selective_rollback(None, None, True, "answer_truncated_no_close_tag", 1280, 0)
    assert not do_pop and r == "skip_truncated_or_no_cmd", (do_pop, r)

    # 2. Missing binary exit=127 (e.g. `file /app/vulnerable`) MUST NEVER roll back even if gen_tokens is large!
    e127 = ExecResult("file /app/vulnerable", 127, "", "bash: file: command not found", 0.05, False)
    do_pop, r = should_selective_rollback(e127.command, e127, True, "nonzero_exit_127", 900, 30)
    assert not do_pop and r == "skip_exit127_missing_bin", (do_pop, r)

    # 3. Small exit=1 error (e.g. cheap 150-tok mistake) MUST NOT roll back!
    e_small = ExecResult("git merge c499730", 1, "CONFLICT in about.md", "", 0.05, False)
    do_pop, r = should_selective_rollback(e_small.command, e_small, True, "nonzero_exit_1", 173, 60)
    assert not do_pop and r.startswith("skip_low_bloat"), (do_pop, r)

    # 4. High-KV dead-end failure (`gen + obs >= 700`) MUST roll back!
    e_big_kv = ExecResult("python3 solve.py", 1, "", "ValueError: bad shape", 0.1, False)
    do_pop, r = should_selective_rollback(e_big_kv.command, e_big_kv, True, "nonzero_exit_1", 650, 90)
    assert do_pop and r.startswith("high_bloat_kv_"), (do_pop, r)

    # 5. High-output-bloat dead-end failure (`stdout+stderr >= 1500` chars, e.g. pdflatex overfull hbox or duplicate dump) MUST roll back!
    e_big_out = ExecResult("pdflatex main.tex", 0, "Overfull \\hbox " + ("x" * 1600), "", 0.2, False)
    do_pop, r = should_selective_rollback(e_big_out.command, e_big_out, True, "latex_overfull_hbox", 54, 400)
    assert do_pop and r.startswith("high_bloat_chars_"), (do_pop, r)

    # 6. Duplicate high-bloat file dump MUST roll back!
    e_dup = ExecResult("cat /app/main.cpp", 0, "int main(){}\n" * 200, "", 0.05, False)
    do_pop, r = should_selective_rollback(e_dup.command, e_dup, True, "duplicate_dead_end_cmd", 120, 600)
    assert do_pop and r.startswith("high_bloat_"), (do_pop, r)

    # 7. Clean success MUST NEVER roll back!
    e_ok = ExecResult("cat /app/main.cpp", 0, "x" * 3000, "", 0.05, False)
    do_pop, r = should_selective_rollback(e_ok.command, e_ok, False, "", 900, 900)
    assert not do_pop and r == "not_failed", (do_pop, r)


def test_qwen_and_gemma_templates_and_modes_e2e() -> None:
    task_dir = V2_DIR / "tasks_cache" / "fix-git"
    assert (task_dir / "instruction.md").exists()
    task = {
        "idx": 1,
        "name": "fix-git",
        "category": "software-engineering",
        "difficulty": "easy",
        "docker_image": "docker.io/alexgshaw/fix-git:20260403",
        "task_dir": str(task_dir),
        "tests_dir": str(task_dir / "tests"),
    }

    # Verify Run 2 reference loader matches verified 7/20 & 5/20 exactly!
    ref = load_run2_reference_arms(V2_DIR / "results/ab_20task_run2_receipt.json")
    assert ref["gemma4_armA_decjz"]["summary"]["pass"] == 7
    assert ref["gemma4_armB_blind_rb"]["summary"]["pass"] == 5

    # Scripted Qwen3.5 ChatML turns:
    #   T1: hits [SIM_RF] (unclosed <think> -> Vanilla gets empty answer, DECJZ gets `<bash>pwd</bash>`)
    #   T2: exit=127 missing binary (Selective RB MUST NOT pop!)
    #   T3: truncated heredoc `cmd=None` (Selective RB MUST NOT pop!)
    #   T4: huge 2200-char noisy failing command (Selective RB MUST pop!)
    #   T5: <done/>
    qwen_replies = [
        "thinking forever...[SIM_RF]pwd</bash>",
        "check tool</think><bash>nonexistent_bin_xyz</bash>",
        "writing script</think><bash>cat << 'EOF' > x.py\nprint(1)",
        "trying noisy cmd</think><bash>python3 -c 'import sys; print(\"ERR \"*600); sys.exit(1)'</bash>",
        "finished</think><done/>",
    ]
    with tempfile.TemporaryDirectory(prefix="minsky_arch_test_") as td:
        ld = Path(td)
        # 1. Qwen Vanilla (`use_decjz=False`)
        sv = MockArchSession(ctx_cap=12288, scripted_replies=qwen_replies)
        rv = run_task_arm(
            sv, QWEN35_TEMPLATE, task, "qwen35_arm0_vanilla", "vanilla",
            max_turns=6, max_total_tokens=1280, max_think_tokens=512, max_answer_tokens=768,
            cmd_timeout_s=15, verifier_timeout_s=90, obs_max_chars=2400, diag_max_chars=420,
            min_turn_headroom=1024, kv_bloat_threshold=700, char_bloat_threshold=1500, run_log_dir=ld,
        )
        # Verify ChatML prompt tags & add_bos=False!
        assert sv.prefill_log[0][0].startswith("<|im_start|>system\n") and sv.prefill_log[0][2] is False
        assert sv.prefill_log[2][0] == "<|im_end|>\n<|im_start|>assistant\n<think>\n"
        assert sv.generate_calls[0]["use_decjz"] is False
        assert rv["stage2_triggers"] == 0 and rv["n_push"] == 0 and rv["n_pop"] == 0
        # Turn 1 under Vanilla failed to emit cmd because thinking never closed!
        tr_v = json.loads(Path(rv["trajectory_path"]).read_text())
        assert tr_v[0]["cmd"] is None

        # 2. Qwen Selective Rollback + DECJZ (`mode="selective_rb"`)
        sc = MockArchSession(ctx_cap=12288, scripted_replies=qwen_replies)
        rc = run_task_arm(
            sc, QWEN35_TEMPLATE, task, "qwen35_armC_selective_rb", "selective_rb",
            max_turns=6, max_total_tokens=1280, max_think_tokens=512, max_answer_tokens=768,
            cmd_timeout_s=15, verifier_timeout_s=90, obs_max_chars=2400, diag_max_chars=420,
            min_turn_headroom=1024, kv_bloat_threshold=700, char_bloat_threshold=1500, run_log_dir=ld,
        )
        assert sc.generate_calls[0]["use_decjz"] is True and sc.generate_calls[0]["rf_suffix"] == "</think>\n<bash>"
        assert rc["stage2_triggers"] == 1
        tr_c = json.loads(Path(rc["trajectory_path"]).read_text())
        assert tr_c[0]["cmd"] == "pwd" and tr_c[0]["rolled_back"] is False
        # T2 exit=127 -> skipped (NOT popped)!
        assert tr_c[1]["exit_code"] == 127 and tr_c[1]["rolled_back"] is False and tr_c[1]["rollback_gate"] == "skip_exit127_missing_bin"
        # T3 truncated heredoc -> skipped (NOT popped)!
        assert tr_c[2]["cmd"] is None and tr_c[2]["rolled_back"] is False and tr_c[2]["rollback_gate"] == "skip_truncated_or_no_cmd"
        # T4 2400-char failing command -> POPPED!
        assert tr_c[3]["rolled_back"] is True and tr_c[3]["rollback_gate"].startswith("high_bloat_")
        assert rc["n_pop"] == 1 and rc["n_skipped_exit127"] == 1 and rc["n_skipped_trunc"] == 1
        assert rc["evicted_kv_tokens"] > 0

        # 3. Gemma-4 Vanilla check (`add_bos=True`, `<|turn>model\n`, `rf_toks=0`)
        sg = MockArchSession(ctx_cap=12288, scripted_replies=["<|channel>thought\nDone.<channel|><done/>"])
        rg = run_task_arm(
            sg, GEMMA4_TEMPLATE, task, "gemma4_arm0_vanilla", "vanilla",
            max_turns=3, max_total_tokens=1280, max_think_tokens=512, max_answer_tokens=768,
            cmd_timeout_s=15, verifier_timeout_s=90, obs_max_chars=2400, diag_max_chars=420,
            min_turn_headroom=1024, kv_bloat_threshold=700, char_bloat_threshold=1500, run_log_dir=ld,
        )
        assert sg.prefill_log[0][0].startswith("<|turn>system\n<|think|>\n") and sg.prefill_log[0][2] is True
        assert sg.generate_calls[0]["use_decjz"] is False and rg["stop_reason"] == "agent_done"

        # 4. Pairwise comparator check
        comp = compare_two_arms([rv], [rc], "test")
        assert comp["n_tasks"] == 1 and "verdict" in comp
        print(
            f"[ARCH MATRIX TEST OK] Qwen ChatML + Vanilla(s2=0) vs SelectiveRB(s2=1, pops=1, skip_127=1, skip_trunc=1) + Gemma4 Vanilla PASS!",
            flush=True,
        )


def main() -> None:
    test_selective_rollback_policy()
    test_qwen_and_gemma_templates_and_modes_e2e()
    print("ALL ARCH MATRIX CPU & PODMAN TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
