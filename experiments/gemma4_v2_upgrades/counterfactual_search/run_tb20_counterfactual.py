#!/usr/bin/env python3
r"""run_tb20_counterfactual.py — Suite B: Official Terminal-Bench 2.1 (n=20) Two-Tier
Counterfactual Multi-Branch Recovery vs Compute-Matched Flat Extended Control (Stock Gemma-4 26B-A4B).

Implements PREREG_COUNTERFACTUAL.md §2 on the EXACT SAME frozen 20-task manifest
(`experiments/gemma4_rollback_20task/tasks_20_manifest.json`, sha256 `301b551a...`):
  - Reference Read-Only Baselines (loaded from verified receipts, ZERO re-run / ZERO edits):
      * `gemma4_arm0_vanilla`      (16t Vanilla Default, 6/20)
      * `gemma4_armA_decjz`        (16t Flat DECJZ+Fold, 7/20)
      * `gemma4_armC_selective_rb` (16t Selective High-Bloat Rollback + DECJZ+Fold, 7/20)
  - New Compute-Matched Arms (`ctx_cap=12288`, `fold=1`, `DECJZ` `512+768`, `max_total_turns=28`):
      * `gemma4_armA2_flat28`        : Compute-Matched Flat 28-Turn Control (same 28t cap, same
                                       self-check gate, same 1x strategy-rethink nudge, NO POP/reset)
      * `gemma4_armD_counterfactual` : Minsky Tier-1 Counterfactual Multi-Branch Agent (`K=2`,
                                       `16 + 12 = 28` max turns, Tier-1 `PUSH`/`POP` after read-only
                                       recon, fresh container on Branch 2, zero-cheating selector)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CS_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/counterfactual_search")
V2_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_rollback_20task")
ARCH_DIR = Path("/home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default")

for p in (V2_DIR, ARCH_DIR, CS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from container_sandbox import ExecResult, PodmanTaskSandbox  # noqa: E402
from run_20task_rollback_ab import (  # noqa: E402
    SYSTEM_PROMPT,
    clip_observation,
    detect_execution_failure,
    extract_crisp_diagnosis,
    extract_visible_text,
    format_initial_user_prompt,
    parse_agent_action,
    prefill_segments_checked,
    sanitize_text_for_rpc,
    shorten_cmd,
)
from run_aime2025_counterfactual import resolve_default_session_bin  # noqa: E402
from run_arch_matrix_20task import (  # noqa: E402
    GEMMA4_TEMPLATE,
    MockArchSession,
    UnifiedMinskySession,
    load_run2_reference_arms,
    summarize_arm,
)
from stats_and_verdict import (  # noqa: E402
    exact_mcnemar_pvalue,
    paired_bootstrap_ci,
    paired_bootstrap_ratio_reduction_ci,
)


def compare_two_arms_seeded(
    base_rows: list[dict[str, Any]],
    treat_rows: list[dict[str, Any]],
    label: str,
    seed: int = 20261221,
) -> dict[str, Any]:
    by_b = {r["task"]: r for r in base_rows}
    by_t = {r["task"]: r for r in treat_rows}
    tasks = [r["task"] for r in base_rows if r["task"] in by_t]
    n = len(tasks)
    a_pass = sum(1 for t in tasks if by_b[t]["passed"])
    b_pass = sum(1 for t in tasks if by_t[t]["passed"])
    b_only = [t for t in tasks if (not by_b[t]["passed"]) and by_t[t]["passed"]]
    a_only = [t for t in tasks if by_b[t]["passed"] and (not by_t[t]["passed"])]
    both_pass = [t for t in tasks if by_b[t]["passed"] and by_t[t]["passed"]]

    diffs = [(1.0 if by_t[t]["passed"] else 0.0) - (1.0 if by_b[t]["passed"] else 0.0) for t in tasks]
    acc_ci90 = paired_bootstrap_ci(diffs, alpha=0.10, seed=seed)
    mcnemar_p = exact_mcnemar_pvalue(len(b_only), len(a_only))

    kv_a = [float(by_b[t]["peak_kv_pos"]) for t in tasks]
    kv_b = [float(by_t[t]["peak_kv_pos"]) for t in tasks]
    kv_ci90 = paired_bootstrap_ratio_reduction_ci(kv_a, kv_b, alpha=0.10, seed=seed)

    w_a = [float(by_b[t]["agent_wall_s"]) for t in tasks]
    w_b = [float(by_t[t]["agent_wall_s"]) for t in tasks]
    wall_ci90 = paired_bootstrap_ratio_reduction_ci(w_a, w_b, alpha=0.10, seed=seed)

    net = b_pass - a_pass
    delta_pp = ((b_pass - a_pass) / n * 100.0) if n else 0.0
    gate_acc = (net >= 2) and (delta_pp >= 10.0 - 1e-9)
    gate_eff = (b_pass >= a_pass) and (kv_ci90["reduction_pct"] >= 25.0 or wall_ci90["reduction_pct"] >= 25.0)
    if gate_acc and gate_eff:
        verdict = "PASS_BOTH_ACCURACY_AND_EFFICIENCY"
    elif gate_acc:
        verdict = "PASS_ACCURACY_RESCUE"
    elif gate_eff:
        verdict = "PASS_EFFICIENCY_AT_PARITY"
    else:
        verdict = "FAIL_KILL_GATE"

    return {
        "comparison": label,
        "n_tasks": n,
        "base_pass": a_pass,
        "treat_pass": b_pass,
        "net_rescues": net,
        "delta_pp": round(delta_pp, 2),
        "b_only_wins": b_only,
        "a_only_losses": a_only,
        "both_pass": both_pass,
        "mcnemar_exact_p": round(mcnemar_p, 6),
        "acc_ci90": acc_ci90,
        "kv_reduction_pct": kv_ci90["reduction_pct"],
        "kv_ci90": kv_ci90,
        "wall_reduction_pct": wall_ci90["reduction_pct"],
        "wall_ci90": wall_ci90,
        "verdict": verdict,
    }


SELFCHECK_PROMPT = (
    "[Self-Check Required Before Finalizing]\n"
    "Before finishing, run ONE concise read-only verification <bash>...</bash> command that checks "
    "EVERY required deliverable, output file, syntax/build status, and edge case stated in the task "
    "instruction (exit 0 ONLY if every requirement passes; exit non-zero if anything is missing or wrong)."
)

COUNTERFACTUAL_BRANCH2_DIRECTIVE = (
    "[Strategy Reset — Fresh Workspace Container]\n"
    "Strategy 1 did not finish cleanly ({b1_diag}). The workspace container has been reset to a clean initial state.\n"
    "Take a FUNDAMENTALLY DIFFERENT approach on this fresh attempt:\n"
    "- If Strategy 1 relied on fragile shell/awk/sed one-liners or repeated manual edits, write a clean, "
    "well-structured Python script and test it on concrete edge cases.\n"
    "- If Strategy 1 stalled on missing tools, format parsing, binary/memory inspection, or build/dependency errors, "
    "inspect the exact file/binary/log structure first with short bounded commands before modifying anything.\n"
    "- Keep every command focused and bounded so outputs never exhaust context, and explicitly verify every "
    "requirement on disk before emitting <done/>."
)

FLAT_RETHINK_NUDGE = (
    "\n\n[Strategy Rethink — Change Approach]\n"
    "Your current plan has stalled or taken many turns without passing verification ({diag}).\n"
    "Step back and switch to a FUNDAMENTALLY DIFFERENT approach:\n"
    "- If you relied on fragile shell/awk/sed one-liners or repeated manual edits, write a clean, "
    "well-structured Python script and test it on concrete edge cases.\n"
    "- If you stalled on missing tools, format parsing, binary/memory inspection, or build/dependency errors, "
    "inspect the exact file/binary/log structure concisely before modifying anything.\n"
    "- Keep every command focused and bounded, and explicitly verify every requirement on disk before emitting <done/>."
)


def has_disk_changes(disk_summary: str) -> bool:
    return "changed_paths=none" not in disk_summary


def is_clean_readonly_disk(disk_summary: str) -> bool:
    return "changed_paths=none" in disk_summary


def select_winning_branch(b1: dict[str, Any], b2: dict[str, Any] | None) -> tuple[str, str]:
    """Deterministic zero-cheating branch selector using ONLY observable agent-side signals.

    NEVER reads or runs `/tests`; called strictly BEFORE official verification.
    """
    if b2 is None:
        return "branch1", "b1_selfcheck_passed_no_b2"
    if b2["selfcheck_passed"]:
        return "branch2", "b2_selfcheck_passed"
    if b1["selfcheck_passed"]:
        return "branch1", "b1_selfcheck_passed"

    b1_done_chg = bool(b1["emitted_done"] and b1["has_disk_changes"])
    b2_done_chg = bool(b2["emitted_done"] and b2["has_disk_changes"])
    if b2_done_chg and not b1_done_chg:
        return "branch2", "b2_done_with_changes"
    if b1_done_chg and not b2_done_chg:
        return "branch1", "b1_done_with_changes"

    degraded = ("kv_exhausted", "runtime_error", "stalled_4_consec_failures", "selfcheck_failed")
    b1_clean = (b1["stop_reason"] not in degraded) and (not b1["last_failed"]) and b1["has_disk_changes"]
    b2_clean = (b2["stop_reason"] not in degraded) and (not b2["last_failed"]) and b2["has_disk_changes"]
    if b2_clean and not b1_clean:
        return "branch2", "b2_clean_vs_b1_degraded"
    if b1_clean and not b2_clean:
        return "branch1", "b1_clean_vs_b2_degraded"

    if b2["has_disk_changes"] and not b1["has_disk_changes"]:
        return "branch2", "b2_has_changes_b1_none"
    if b1["has_disk_changes"] and not b2["has_disk_changes"]:
        return "branch1", "b1_has_changes_b2_none"
    return "branch2", "tie_prefer_b2"


def _run_agent_loop_segment(
    session: UnifiedMinskySession | MockArchSession,
    sb: Any,
    cur_pos: int,
    max_turns: int,
    max_total_tokens: int,
    max_think_tokens: int,
    max_answer_tokens: int,
    obs_max_chars: int,
    diag_max_chars: int,
    min_turn_headroom: int,
    branch_label: str,
    allow_tier1_advance: bool = False,
    max_recon_turns: int = 2,
    stall_fail_limit: int = 4,
    stall_min_turn: int = 5,
    flat_rethink_turn: int = 0,
    escalate_on_selfcheck_fail: bool = False,
) -> dict[str, Any]:
    """Execute one bounded multi-turn DECJZ loop inside sandbox `sb`.

    Shared identically by Arm A2 (flat 28t) and Arm D (Branch 1 & Branch 2) so all parsing,
    observation clipping, DECJZ budgeting, and self-check gating are 100% matched.
    """
    template = GEMMA4_TEMPLATE
    trace: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, int, str]] = set()
    peak_kv_pos = cur_pos
    total_gen_tokens = 0
    total_prefill_tokens = 0
    stage2_triggers = 0
    n_push = 0
    n_commit = 0
    push_lats: list[float] = []

    tier1_pos = cur_pos
    tier1_turn = 0
    consec_failures = 0
    last_failed = False
    last_diag = ""
    last_cmd = ""
    emitted_done = False
    selfcheck_attempted = False
    selfcheck_passed = False
    selfcheck_reason = ""
    flat_rethink_used = False
    stop_reason = "max_turns"

    def _prefill_user_msg(body: str) -> tuple[bool, int]:
        nonlocal cur_pos, peak_kv_pos, total_prefill_tokens
        ok, new_p, add = prefill_segments_checked(
            session,
            [(template.asst_close_user_open, True, False), (sanitize_text_for_rpc(body), False, False)],
            cur_pos=cur_pos,
            reserve_tokens=64,
        )
        if ok:
            cur_pos = new_p
            peak_kv_pos = max(peak_kv_pos, cur_pos)
            total_prefill_tokens += add
        return ok, add

    def _run_selfcheck_turn(turn_idx: int) -> tuple[bool, str]:
        """Run 1 agent-initiated read-only verification turn inside `sb` (ZERO /tests access)."""
        nonlocal cur_pos, peak_kv_pos, total_gen_tokens, total_prefill_tokens, stage2_triggers, last_diag, last_cmd
        if (session.ctx_cap - cur_pos) < min_turn_headroom:
            return False, "selfcheck_kv_exhausted"
        ok_u, _ = _prefill_user_msg(SELFCHECK_PROMPT)
        if not ok_u:
            return False, "selfcheck_kv_exhausted"
        ok_m, new_p, add_m = prefill_segments_checked(
            session, [(template.user_close_asst_open, True, False)], cur_pos=cur_pos, reserve_tokens=64,
        )
        if not ok_m:
            return False, "selfcheck_kv_exhausted"
        cur_pos = new_p
        peak_kv_pos = max(peak_kv_pos, cur_pos)
        total_prefill_tokens += add_m

        avail = max(64, session.ctx_cap - cur_pos - 64)
        eff_total = min(max_total_tokens, avail)
        eff_ans = min(max_answer_tokens, max(64, eff_total - min(max_think_tokens, eff_total // 2)))
        eff_think = min(max_think_tokens, max(32, eff_total - eff_ans))

        gen = session.generate_mode(
            use_decjz=True,
            max_total_tokens=eff_total,
            max_think_tokens=eff_think,
            max_answer_tokens=eff_ans,
            rf_suffix=template.rf_suffix,
            stop_seqs=["</bash>", "<done/>"],
        )
        raw_t = str(gen.get("text", ""))
        gtok = int(gen.get("tokens", 0))
        cur_pos = int(gen.get("pos", cur_pos + gtok))
        peak_kv_pos = max(peak_kv_pos, cur_pos, int(gen.get("peak_kv_pos", cur_pos)))
        total_gen_tokens += gtok
        rf_trig = bool(gen.get("stage2_triggered", gen.get("rf_triggered", False)))
        if rf_trig:
            stage2_triggers += 1

        if "answer_text" in gen and isinstance(gen["answer_text"], str):
            vis = gen["answer_text"].strip()
            if rf_trig and vis and not re.match(r"^\s*<(?:bash|done\s*/?)>", vis, re.IGNORECASE):
                vis = "<bash>" + vis
        else:
            vis = extract_visible_text(raw_t)
        sc_cmd, sc_done = parse_agent_action(vis)
        sc_rec: dict[str, Any] = {
            "turn": turn_idx,
            "branch": branch_label,
            "is_selfcheck": True,
            "gen_tokens": gtok,
            "stage2_triggered": rf_trig,
            "cmd": sc_cmd,
            "is_done": sc_done,
        }
        if sc_cmd is None:
            if sc_done:
                sc_rec["selfcheck_outcome"] = "reconfirmed_done"
                trace.append(sc_rec)
                return True, "reconfirmed_done_after_clean_cmd"
            sc_rec["selfcheck_outcome"] = "no_cmd"
            trace.append(sc_rec)
            return False, "selfcheck_no_cmd"

        res = sb.exec_cmd(sc_cmd)
        sc_fail, sc_reason = detect_execution_failure(sc_cmd, res)
        sc_rec["exit_code"] = res.exit_code
        sc_rec["failed"] = sc_fail
        sc_rec["failure_reason"] = sc_reason
        sc_rec["pos_after_step"] = cur_pos
        trace.append(sc_rec)
        if not sc_fail:
            return True, "selfcheck_cmd_exit0"
        last_cmd = shorten_cmd(sc_cmd, 90)
        last_diag = f"self-check `{last_cmd}` exit={res.exit_code} ({sc_reason}): {extract_crisp_diagnosis(sc_cmd, res, diag_max_chars)}"
        # Feed failing self-check output into KV for flat Arm A2 / Branch 2 continuation if needed
        if not escalate_on_selfcheck_fail:
            obs = clip_observation(res.stdout, res.stderr, max_chars=min(obs_max_chars, 1600))
            _prefill_user_msg(f"[Self-Check FAILED | exit={res.exit_code} | {sc_reason}]\n{obs}\nFix the issue and re-verify before <done/>.")
        return False, f"selfcheck_failed:{sc_reason}"

    for turn in range(1, max_turns + 1):
        if (session.ctx_cap - cur_pos) < min_turn_headroom:
            stop_reason = "kv_exhausted"
            break

        pos_before = cur_pos
        ok_m, new_p, add_m = prefill_segments_checked(
            session, [(template.user_close_asst_open, True, False)], cur_pos=cur_pos, reserve_tokens=64,
        )
        if not ok_m:
            stop_reason = "kv_exhausted"
            break
        cur_pos = new_p
        peak_kv_pos = max(peak_kv_pos, cur_pos)
        total_prefill_tokens += add_m

        avail = max(64, session.ctx_cap - cur_pos - 64)
        eff_total = min(max_total_tokens, avail)
        eff_ans = min(max_answer_tokens, max(64, eff_total - min(max_think_tokens, eff_total // 2)))
        eff_think = min(max_think_tokens, max(32, eff_total - eff_ans))

        gen = session.generate_mode(
            use_decjz=True,
            max_total_tokens=eff_total,
            max_think_tokens=eff_think,
            max_answer_tokens=eff_ans,
            rf_suffix=template.rf_suffix,
            stop_seqs=["</bash>", "<done/>"],
        )
        raw_text = str(gen.get("text", ""))
        gen_toks = int(gen.get("tokens", 0))
        cur_pos = int(gen.get("pos", cur_pos + gen_toks))
        peak_kv_pos = max(peak_kv_pos, cur_pos, int(gen.get("peak_kv_pos", cur_pos)))
        total_gen_tokens += gen_toks
        rf_triggered = bool(gen.get("stage2_triggered", gen.get("rf_triggered", False)))
        if rf_triggered:
            stage2_triggers += 1

        if "answer_text" in gen and isinstance(gen["answer_text"], str):
            visible = gen["answer_text"].strip()
            if rf_triggered and visible and not re.match(r"^\s*<(?:bash|done\s*/?)>", visible, re.IGNORECASE):
                visible = "<bash>" + visible
        else:
            visible = extract_visible_text(raw_text)
        cmd, is_done = parse_agent_action(visible)

        step: dict[str, Any] = {
            "turn": turn,
            "branch": branch_label,
            "pos_before": pos_before,
            "gen_tokens": gen_toks,
            "pos_after_gen": cur_pos,
            "stage2_triggered": rf_triggered,
            "finish": str(gen.get("finish", "")),
            "is_done": is_done,
            "cmd": cmd,
        }

        if is_done:
            emitted_done = True
            disk_sum = sb.monotonic_disk_summary()
            step["disk_summary"] = disk_sum
            if not has_disk_changes(disk_sum):
                step["selfcheck_outcome"] = "rejected_no_disk_changes"
                trace.append(step)
                last_failed = True
                last_diag = "emitted <done/> with zero disk modifications"
                if escalate_on_selfcheck_fail:
                    stop_reason = "selfcheck_failed"
                    break
                ok_u, _ = _prefill_user_msg(
                    "[Self-Check FAILED] No workspace files have been modified yet (`changed_paths=none`). "
                    "Implement and verify all requirements before emitting <done/>."
                )
                if not ok_u:
                    stop_reason = "kv_exhausted"
                    break
                continue

            if last_failed:
                step["selfcheck_outcome"] = "rejected_after_failed_cmd"
                trace.append(step)
                if escalate_on_selfcheck_fail:
                    stop_reason = "selfcheck_failed"
                    break
                ok_u, _ = _prefill_user_msg(
                    "[Self-Check FAILED] Your previous command failed; fix and verify the deliverable before emitting <done/>."
                )
                if not ok_u:
                    stop_reason = "kv_exhausted"
                    break
                continue

            trace.append(step)
            if not selfcheck_attempted:
                selfcheck_attempted = True
                sc_ok, sc_why = _run_selfcheck_turn(turn)
                selfcheck_reason = sc_why
                if sc_ok:
                    selfcheck_passed = True
                    stop_reason = "selfcheck_passed"
                    break
                last_failed = True
                if escalate_on_selfcheck_fail:
                    stop_reason = "selfcheck_failed"
                    break
                continue
            else:
                # Already ran selfcheck earlier, now emitted <done/> after clean exit=0 command
                selfcheck_passed = True
                selfcheck_reason = "done_after_clean_followup"
                stop_reason = "selfcheck_passed"
                break

        if cmd is None:
            is_trunc = (str(gen.get("finish", "")) == "length")
            fail_reason = "answer_truncated_no_close_tag" if is_trunc else "no_command_emitted"
            step["failed"] = True
            step["failure_reason"] = fail_reason
            last_failed = True
            consec_failures += 1
            last_diag = f"Turn {turn}: {fail_reason}"
            msg_body = (
                f"[Turn {turn} | {fail_reason}] "
                + (
                    "Output hit token limit before </bash>; write shorter commands/chunks."
                    if is_trunc else
                    "No <bash>...</bash> command or <done/> detected. Emit one <bash>...</bash> command, or <done/>."
                )
            )
            ok_u, _ = _prefill_user_msg(msg_body)
            step["pos_after_step"] = cur_pos
            trace.append(step)
            if not ok_u:
                stop_reason = "kv_exhausted"
                break
            if stall_fail_limit > 0 and turn >= stall_min_turn and consec_failures >= stall_fail_limit:
                if flat_rethink_turn > 0 and not flat_rethink_used:
                    flat_rethink_used = True
                    ok_r, new_p, add_r = prefill_segments_checked(
                        session,
                        [(sanitize_text_for_rpc(FLAT_RETHINK_NUDGE.replace("{diag}", last_diag)), False, False)],
                        cur_pos=cur_pos,
                        reserve_tokens=64,
                    )
                    if ok_r:
                        cur_pos = new_p
                        peak_kv_pos = max(peak_kv_pos, cur_pos)
                        total_prefill_tokens += add_r
                    consec_failures = 0
                elif flat_rethink_turn == 0:
                    stop_reason = "stalled_4_consec_failures"
                    break
            continue

        # Execute command in isolated Podman sandbox
        exec_res: ExecResult = sb.exec_cmd(cmd)
        step["exit_code"] = exec_res.exit_code
        step["timed_out"] = exec_res.timed_out
        step["cmd_wall_s"] = exec_res.wall_s
        step["stdout_chars"] = len(exec_res.stdout)
        step["stderr_chars"] = len(exec_res.stderr)

        norm_cmd = re.sub(r"\s+", " ", cmd.strip())
        out_hash = hashlib.sha256((exec_res.stdout + "\x00" + exec_res.stderr).encode("utf-8", errors="ignore")).hexdigest()[:16]
        sig = (norm_cmd, exec_res.exit_code, out_hash)
        is_dup = sig in seen_sigs
        seen_sigs.add(sig)

        failed, fail_reason = detect_execution_failure(cmd, exec_res)
        if not failed and is_dup:
            failed = True
            fail_reason = "duplicate_dead_end_cmd"

        step["failed"] = failed
        step["failure_reason"] = fail_reason
        last_failed = failed
        if failed:
            consec_failures += 1
            last_cmd = shorten_cmd(cmd, 90)
            last_diag = f"`{last_cmd}` exit={exec_res.exit_code} ({fail_reason}): {extract_crisp_diagnosis(cmd, exec_res, diag_max_chars)}"
        else:
            consec_failures = 0

        # Append bounded observation into user turn
        hdr = f"[Turn {turn} | exit={exec_res.exit_code}]\n"
        extra_nudge = ""
        if flat_rethink_turn > 0 and not flat_rethink_used:
            if turn == flat_rethink_turn or (stall_fail_limit > 0 and turn >= stall_min_turn and consec_failures >= stall_fail_limit):
                flat_rethink_used = True
                consec_failures = 0
                extra_nudge = FLAT_RETHINK_NUDGE.replace("{diag}", last_diag or f"still running at turn {turn}")

        cur_obs_cap = obs_max_chars
        ok_u = False
        while cur_obs_cap >= 120:
            obs = clip_observation(exec_res.stdout, exec_res.stderr, max_chars=cur_obs_cap)
            ok_u, _ = _prefill_user_msg(hdr + obs + extra_nudge)
            if ok_u:
                break
            cur_obs_cap //= 2
        step["pos_after_step"] = cur_pos
        trace.append(step)
        if not ok_u:
            stop_reason = "kv_exhausted"
            break

        # Advance Tier-1 checkpoint cleanly across initial read-only recon turns (ONLY if zero disk mutations!)
        if allow_tier1_advance and turn <= max_recon_turns and (not failed) and cur_pos < (session.ctx_cap // 3):
            ds_now = sb.monotonic_disk_summary()
            if is_clean_readonly_disk(ds_now):
                session.commit(slot=0)
                n_commit += 1
                pr = session.push(slot=0)
                n_push += 1
                push_lats.append(float(pr.get("latency_us", 0.0)))
                tier1_pos = int(pr.get("saved_pos", cur_pos))
                tier1_turn = turn
                step["tier1_advanced_pos"] = tier1_pos

        if flat_rethink_turn == 0 and stall_fail_limit > 0 and turn >= stall_min_turn and consec_failures >= stall_fail_limit:
            stop_reason = "stalled_4_consec_failures"
            break

    final_disk = sb.monotonic_disk_summary()
    return {
        "branch": branch_label,
        "turns": len(trace),
        "stop_reason": stop_reason,
        "emitted_done": emitted_done,
        "selfcheck_attempted": selfcheck_attempted,
        "selfcheck_passed": selfcheck_passed,
        "selfcheck_reason": selfcheck_reason,
        "last_failed": last_failed,
        "last_diag": last_diag,
        "disk_summary": final_disk,
        "has_disk_changes": has_disk_changes(final_disk),
        "tier1_pos": tier1_pos,
        "tier1_turn": tier1_turn,
        "cur_pos": cur_pos,
        "peak_kv_pos": peak_kv_pos,
        "total_gen_tokens": total_gen_tokens,
        "total_prefill_tokens": total_prefill_tokens,
        "stage2_triggers": stage2_triggers,
        "n_push": n_push,
        "n_commit": n_commit,
        "push_latencies_us": push_lats,
        "trace": trace,
    }


def run_task_armA2_flat28(
    session: UnifiedMinskySession | MockArchSession,
    task: dict[str, Any],
    max_turns: int,
    rethink_turn: int,
    max_total_tokens: int,
    max_think_tokens: int,
    max_answer_tokens: int,
    cmd_timeout_s: int,
    verifier_timeout_s: int,
    obs_max_chars: int,
    diag_max_chars: int,
    min_turn_headroom: int,
    run_log_dir: Path,
) -> dict[str, Any]:
    """Arm A2: Compute-Matched Flat 28-Turn Control (same 28t cap, same DECJZ, same self-check & rethink)."""
    arm_id = "gemma4_armA2_flat28"
    instruction = (Path(task["task_dir"]) / "instruction.md").read_text(encoding="utf-8")
    t0 = time.perf_counter()
    error_msg = ""
    seg: dict[str, Any] | None = None
    init_prefill = 0

    with PodmanTaskSandbox(
        task_name=task["name"],
        docker_image=task["docker_image"],
        tests_dir=task["tests_dir"],
        arm=arm_id,
        cmd_timeout_s=cmd_timeout_s,
        verifier_timeout_s=verifier_timeout_s,
    ) as sb:
        try:
            user_prompt = format_initial_user_prompt(task, instruction, sb.initial_pwd, sb.initial_ls)
            session.reset()
            ok_init, cur_pos, init_prefill = prefill_segments_checked(
                session,
                [
                    (f"{GEMMA4_TEMPLATE.sys_open}{SYSTEM_PROMPT}{GEMMA4_TEMPLATE.sys_close_user_open}", True, True),
                    (user_prompt, False, False),
                ],
                cur_pos=0,
                reserve_tokens=64,
            )
            if not ok_init:
                raise RuntimeError("Initial prompt exceeds ctx_cap")

            seg = _run_agent_loop_segment(
                session=session,
                sb=sb,
                cur_pos=cur_pos,
                max_turns=max_turns,
                max_total_tokens=max_total_tokens,
                max_think_tokens=max_think_tokens,
                max_answer_tokens=max_answer_tokens,
                obs_max_chars=obs_max_chars,
                diag_max_chars=diag_max_chars,
                min_turn_headroom=min_turn_headroom,
                branch_label="flat28",
                allow_tier1_advance=False,
                flat_rethink_turn=rethink_turn,
                escalate_on_selfcheck_fail=False,
            )
        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"

        agent_wall_s = round(time.perf_counter() - t0, 2)
        verify_res = sb.verify_official(run_log_dir / arm_id / task["name"])

    traj_path = run_log_dir / arm_id / task["name"] / "trajectory.json"
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj_path.write_text(json.dumps(seg["trace"] if seg else [], indent=2), encoding="utf-8")

    return {
        "arm_id": arm_id,
        "backbone": "gemma4",
        "mode": "flat28_decjz",
        "task": task["name"],
        "category": task["category"],
        "difficulty": task["difficulty"],
        "passed": bool(verify_res.get("passed", False)),
        "reward": float(verify_res.get("reward", 0.0)),
        "reward_raw": verify_res.get("reward_raw", "0"),
        "turns": seg["turns"] if seg else 0,
        "stop_reason": "runtime_error" if error_msg else (seg["stop_reason"] if seg else "runtime_error"),
        "selfcheck_passed": bool(seg["selfcheck_passed"]) if seg else False,
        "error": error_msg,
        "agent_wall_s": agent_wall_s,
        "verifier_wall_s": float(verify_res.get("verifier_wall_s", 0.0)),
        "peak_kv_pos": seg["peak_kv_pos"] if seg else 0,
        "final_kv_pos": seg["cur_pos"] if seg else 0,
        "total_gen_tokens": seg["total_gen_tokens"] if seg else 0,
        "total_prefill_tokens": init_prefill + (seg["total_prefill_tokens"] if seg else 0),
        "stage2_triggers": seg["stage2_triggers"] if seg else 0,
        "n_push": 0,
        "n_pop": 0,
        "n_commit": 0,
        "evicted_kv_tokens": 0,
        "push_latencies_us": [],
        "pop_latencies_us": [],
        "verifier_log_path": verify_res.get("verifier_log_path", ""),
        "trajectory_path": str(traj_path),
    }


def run_task_armD_counterfactual(
    session: UnifiedMinskySession | MockArchSession,
    task: dict[str, Any],
    b1_max_turns: int,
    b2_max_turns: int,
    max_recon_turns: int,
    max_total_tokens: int,
    max_think_tokens: int,
    max_answer_tokens: int,
    cmd_timeout_s: int,
    verifier_timeout_s: int,
    obs_max_chars: int,
    diag_max_chars: int,
    min_turn_headroom: int,
    run_log_dir: Path,
    record_oracle_diag: bool = True,
) -> dict[str, Any]:
    """Arm D: Minsky Two-Tier Counterfactual Multi-Branch Terminal Agent (`K=2`, `16+12=28` max turns)."""
    arm_id = "gemma4_armD_counterfactual"
    instruction = (Path(task["task_dir"]) / "instruction.md").read_text(encoding="utf-8")
    t0 = time.perf_counter()

    error_msg = ""
    init_prefill = 0
    b1: dict[str, Any] | None = None
    b2: dict[str, Any] | None = None
    n_push = 0
    n_pop = 0
    n_commit = 0
    evicted_kv_tokens = 0
    push_lats: list[float] = []
    pop_lats: list[float] = []
    b2_prefill_add = 0
    tier1_pos = 0
    tier1_turn = 0
    selected_branch = "branch1"
    selection_reason = "default"
    verify_res: dict[str, Any] = {"passed": False, "reward": 0.0}
    diag_unselected_passed: bool | None = None

    sb1 = PodmanTaskSandbox(
        task_name=task["name"],
        docker_image=task["docker_image"],
        tests_dir=task["tests_dir"],
        arm=f"{arm_id}-b1",
        cmd_timeout_s=cmd_timeout_s,
        verifier_timeout_s=verifier_timeout_s,
    )
    sb2: PodmanTaskSandbox | None = None

    try:
        sb1.start()
        try:
            user_prompt = format_initial_user_prompt(task, instruction, sb1.initial_pwd, sb1.initial_ls)
            session.reset()
            ok_init, cur_pos, init_prefill = prefill_segments_checked(
                session,
                [
                    (f"{GEMMA4_TEMPLATE.sys_open}{SYSTEM_PROMPT}{GEMMA4_TEMPLATE.sys_close_user_open}", True, True),
                    (user_prompt, False, False),
                ],
                cur_pos=0,
                reserve_tokens=64,
            )
            if not ok_init:
                raise RuntimeError("Initial prompt exceeds ctx_cap")

            # Tier-1 initial checkpoint BEFORE Branch 1 modifies anything!
            pr0 = session.push(slot=0)
            n_push += 1
            push_lats.append(float(pr0.get("latency_us", 0.0)))
            tier1_pos = int(pr0.get("saved_pos", cur_pos))

            # Branch 1 (Direct Strategy, advancing Tier-1 across clean read-only recon turns <= 2)
            b1 = _run_agent_loop_segment(
                session=session,
                sb=sb1,
                cur_pos=cur_pos,
                max_turns=b1_max_turns,
                max_total_tokens=max_total_tokens,
                max_think_tokens=max_think_tokens,
                max_answer_tokens=max_answer_tokens,
                obs_max_chars=obs_max_chars,
                diag_max_chars=diag_max_chars,
                min_turn_headroom=min_turn_headroom,
                branch_label="branch1",
                allow_tier1_advance=True,
                max_recon_turns=max_recon_turns,
                stall_fail_limit=4,
                stall_min_turn=5,
                flat_rethink_turn=0,
                escalate_on_selfcheck_fail=True,
            )
            n_push += b1["n_push"]
            n_commit += b1["n_commit"]
            push_lats.extend(b1["push_latencies_us"])
            tier1_pos = b1["tier1_pos"]
            tier1_turn = b1["tier1_turn"]

            if b1["selfcheck_passed"]:
                session.commit(slot=0)
                n_commit += 1
            else:
                # Escalate to Branch 2: Physical GPU POP(slot=0) back to clean Tier-1 + fresh container!
                kv_before_pop = b1["cur_pos"]
                popr = session.pop(slot=0)
                n_pop += 1
                pop_lat = float(popr.get("latency_us", 0.0))
                pop_lats.append(pop_lat)
                pos_after_pop = int(popr["pos"])
                evicted_kv_tokens += max(0, kv_before_pop - pos_after_pop)

                b1_diag = (
                    f"stop={b1['stop_reason']}; "
                    f"last={b1['last_diag'] or 'reached turn limit without verified <done/>'}; "
                    f"disk={b1['disk_summary']}"
                )
                if len(b1_diag) > 360:
                    b1_diag = b1_diag[:357] + "..."

                sb2 = PodmanTaskSandbox(
                    task_name=task["name"],
                    docker_image=task["docker_image"],
                    tests_dir=task["tests_dir"],
                    arm=f"{arm_id}-b2",
                    cmd_timeout_s=cmd_timeout_s,
                    verifier_timeout_s=verifier_timeout_s,
                )
                sb2.start()

                directive = "\n\n" + COUNTERFACTUAL_BRANCH2_DIRECTIVE.replace("{b1_diag}", b1_diag)
                ok_d, pos_b2_start, b2_prefill_add = prefill_segments_checked(
                    session,
                    [(sanitize_text_for_rpc(directive), False, False)],
                    cur_pos=pos_after_pop,
                    reserve_tokens=64,
                )
                if ok_d:
                    b2 = _run_agent_loop_segment(
                        session=session,
                        sb=sb2,
                        cur_pos=pos_b2_start,
                        max_turns=b2_max_turns,
                        max_total_tokens=max_total_tokens,
                        max_think_tokens=max_think_tokens,
                        max_answer_tokens=max_answer_tokens,
                        obs_max_chars=obs_max_chars,
                        diag_max_chars=diag_max_chars,
                        min_turn_headroom=min_turn_headroom,
                        branch_label="branch2",
                        allow_tier1_advance=False,
                        stall_fail_limit=0,
                        flat_rethink_turn=0,
                        escalate_on_selfcheck_fail=False,
                    )
        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"

        agent_wall_s = round(time.perf_counter() - t0, 2)

        # STRICT ZERO-CHEATING SELECTION BEFORE ANY /tests ACCESS!
        if b1 is not None:
            selected_branch, selection_reason = select_winning_branch(b1, b2)
        else:
            selected_branch, selection_reason = "branch1", "b1_runtime_error"

        sel_sb = sb2 if (selected_branch == "branch2" and sb2 is not None) else sb1
        unsel_sb = sb1 if (selected_branch == "branch2" and sb2 is not None) else sb2

        # Official Arm D verification — STRICTLY ONCE on the selected container!
        verify_res = sel_sb.verify_official(run_log_dir / arm_id / task["name"])

        # Post-hoc oracle diagnostic ONLY (strictly after selection & official grading; never affects `passed`!)
        if record_oracle_diag and unsel_sb is not None:
            unsel_res = unsel_sb.verify_official(run_log_dir / arm_id / task["name"] / "unselected_diag")
            diag_unselected_passed = bool(unsel_res.get("passed", False))
    finally:
        sb1.close()
        if sb2 is not None:
            sb2.close()

    traj_obj = {
        "selected_branch": selected_branch,
        "selection_reason": selection_reason,
        "tier1_pos": tier1_pos,
        "tier1_turn": tier1_turn,
        "branch1_trace": b1["trace"] if b1 else [],
        "branch2_trace": b2["trace"] if b2 else [],
    }
    traj_path = run_log_dir / arm_id / task["name"] / "trajectory.json"
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj_path.write_text(json.dumps(traj_obj, indent=2), encoding="utf-8")

    b1_turns = b1["turns"] if b1 else 0
    b2_turns = b2["turns"] if b2 else 0
    peak_kv = max(b1["peak_kv_pos"] if b1 else 0, b2["peak_kv_pos"] if b2 else 0)
    final_kv = b2["cur_pos"] if b2 else (b1["cur_pos"] if b1 else 0)
    total_gen = (b1["total_gen_tokens"] if b1 else 0) + (b2["total_gen_tokens"] if b2 else 0)
    total_pf = init_prefill + (b1["total_prefill_tokens"] if b1 else 0) + b2_prefill_add + (b2["total_prefill_tokens"] if b2 else 0)
    s2_trig = (b1["stage2_triggers"] if b1 else 0) + (b2["stage2_triggers"] if b2 else 0)
    official_passed = bool(verify_res.get("passed", False))
    oracle_passed = official_passed or bool(diag_unselected_passed)

    return {
        "arm_id": arm_id,
        "backbone": "gemma4",
        "mode": "counterfactual_2branch",
        "task": task["name"],
        "category": task["category"],
        "difficulty": task["difficulty"],
        "passed": official_passed,
        "diagnostic_unselected_branch_passed": diag_unselected_passed,
        "diagnostic_oracle_any_branch_passed": oracle_passed,
        "reward": float(verify_res.get("reward", 0.0)),
        "reward_raw": verify_res.get("reward_raw", "0"),
        "turns": b1_turns + b2_turns,
        "branch1_turns": b1_turns,
        "branch2_turns": b2_turns,
        "branch2_triggered": b2 is not None,
        "selected_branch": selected_branch,
        "selection_reason": selection_reason,
        "tier1_pos": tier1_pos,
        "tier1_turn": tier1_turn,
        "stop_reason": "runtime_error" if error_msg else (b2["stop_reason"] if b2 else (b1["stop_reason"] if b1 else "runtime_error")),
        "b1_stop_reason": b1["stop_reason"] if b1 else "runtime_error",
        "b2_stop_reason": b2["stop_reason"] if b2 else "not_triggered",
        "error": error_msg,
        "agent_wall_s": agent_wall_s,
        "verifier_wall_s": float(verify_res.get("verifier_wall_s", 0.0)),
        "peak_kv_pos": peak_kv,
        "final_kv_pos": final_kv,
        "total_gen_tokens": total_gen,
        "total_prefill_tokens": total_pf,
        "stage2_triggers": s2_trig,
        "n_push": n_push,
        "n_pop": n_pop,
        "n_commit": n_commit,
        "evicted_kv_tokens": evicted_kv_tokens,
        "push_latencies_us": push_lats,
        "pop_latencies_us": pop_lats,
        "verifier_log_path": verify_res.get("verifier_log_path", ""),
        "trajectory_path": str(traj_path),
    }


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def load_reference_arms() -> dict[str, dict[str, Any]]:
    """Load verified read-only Gemma-4 reference receipts (Arm 0, Arm A, Arm C) without editing them."""
    refs: dict[str, dict[str, Any]] = {}
    run2 = load_run2_reference_arms(V2_DIR / "results/ab_20task_run2_receipt.json")
    if "gemma4_armA_decjz" in run2:
        refs["gemma4_armA_decjz"] = run2["gemma4_armA_decjz"]
    for aid, p in [
        ("gemma4_arm0_vanilla", ARCH_DIR / "results/gemma4_arm0_vanilla_receipt.json"),
        ("gemma4_armC_selective_rb", ARCH_DIR / "results/gemma4_armC_selective_rb_receipt.json"),
    ]:
        if p.exists():
            refs[aid] = json.loads(p.read_text(encoding="utf-8"))
    return refs


def _fmt_red(pct: float) -> str:
    return f"-{pct:.1f}%" if pct >= 0 else f"+{abs(pct):.1f}%"


def render_tb20_report(master: dict[str, Any]) -> str:
    arms = master["arms"]
    comps = master["comparisons"]
    order = [
        ("gemma4_arm0_vanilla", "Arm 0 — Vanilla Default (`16t`, `fold=0`, no DECJZ, ref)"),
        ("gemma4_armA_decjz", "Arm A — Flat `DECJZ` + Fold (`16t`, Run 2 ref)"),
        ("gemma4_armC_selective_rb", "Arm C — Selective High-Bloat Rollback (`16t`, ref)"),
        ("gemma4_armA2_flat28", "Arm A2 — Compute-Matched Flat Extended Control (`28t`, `DECJZ` + self-check)"),
        ("gemma4_armD_counterfactual", "Arm D — Minsky Tier-1 Counterfactual Multi-Branch (`16+12=28t`, `PUSH`/`POP`)"),
    ]
    lines = [
        "# Suite B — Official Terminal-Bench 2.1 (`n=20`) Counterfactual Multi-Branch Recovery (Stock Gemma-4 26B-A4B `Q4_K_XL`)",
        "",
        f"- **Timestamp (UTC):** `{master['timestamp_utc']}`",
        f"- **Frozen Manifest:** `tasks_20_manifest.json` (`sha256: {master['manifest_sha256']}`, `20` official `harborframework/terminal-bench-2.1` rootless Podman tasks)",
        f"- **Frozen Pre-Reg:** `PREREG_COUNTERFACTUAL.md` (`sha256: {master['prereg_sha256']}`)",
        "- **Hygiene:** ZERO training/LoRA, local RTX 3090 (`ctx_cap=12288`, `temp=0.0`), ZERO `/tests` access during agent execution or branch selection, `0` stray Podman containers.",
        "",
        "## 1. Scoreboard",
        "",
        "| Arm | Official Pass | Mean Turns | Total Gen Tok | Mean Peak KV | Mean Wall (s) | KV-Exh | Errs | Physical POPs (Evicted KV, Med µs) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aid, lbl in order:
        if aid not in arms:
            continue
        s = arms[aid]["summary"]
        rows = arms[aid]["per_task"]
        mean_turns = sum(int(r.get("turns", 0)) for r in rows) / max(1, len(rows))
        tot_gen = sum(int(r.get("total_gen_tokens", 0)) for r in rows)
        pop_s = f"{s['total_pops']} ({s['total_evicted_kv_tokens']} tok, {s['median_pop_us']:.1f} µs)" if s["total_pops"] else "0"
        extra = ""
        if aid == "gemma4_armD_counterfactual":
            orc = sum(1 for r in rows if r.get("diagnostic_oracle_any_branch_passed", r["passed"]))
            b2t = sum(1 for r in rows if r.get("branch2_triggered"))
            extra = f" *(oracle diag `{orc}/{len(rows)}`, B2 trig `{b2t}`)*"
        lines.append(
            f"| {lbl} | **`{s['pass']}/{s['n_tasks']}` ({s['acc_pct']:.1f}%)**{extra} | "
            f"`{mean_turns:.1f}` | `{tot_gen}` | `{s['mean_peak_kv']:.1f}` | `{s['mean_agent_wall_s']:.2f}` | "
            f"`{s['kv_exhausted']}` | `{s['runtime_errors']}` | {pop_s} |"
        )

    lines.extend([
        "",
        "## 2. Paired Comparisons (Verdict Gates v2 — Exact McNemar + Ratio-of-Means 90% Bootstrap CI)",
        "",
        "| Comparison (Treat vs Base) | Pass (Base -> Treat) | Net Delta (90% CI) | McNemar `p` | Peak KV Delta (90% CI) | Wall Delta (90% CI) | Wins / Losses | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ])
    for c in comps:
        bw = ", ".join(c["b_only_wins"]) if c["b_only_wins"] else "none"
        al = ", ".join(c["a_only_losses"]) if c["a_only_losses"] else "none"
        lines.append(
            f"| `{c['comparison']}` | `{c['base_pass']} -> {c['treat_pass']}` | "
            f"**`{c['net_rescues']:+d}` ({c['delta_pp']:+.1f} pp)** `[{c['acc_ci90']['lo']*100:+.1f}, {c['acc_ci90']['hi']*100:+.1f}]` | "
            f"`{c['mcnemar_exact_p']:.4f}` | "
            f"`{_fmt_red(c['kv_reduction_pct'])}` `[{c['kv_ci90']['lo']:+.1f}%, {c['kv_ci90']['hi']:+.1f}%]` | "
            f"`{_fmt_red(c['wall_reduction_pct'])}` `[{c['wall_ci90']['lo']:+.1f}%, {c['wall_ci90']['hi']:+.1f}%]` | "
            f"+`{bw}` / -`{al}` | **`{c['verdict']}`** |"
        )

    present = [aid for aid, _ in order if aid in arms]
    short = {
        "gemma4_arm0_vanilla": "Arm0(16)",
        "gemma4_armA_decjz": "ArmA(16)",
        "gemma4_armC_selective_rb": "ArmC(16)",
        "gemma4_armA2_flat28": "Flat28",
        "gemma4_armD_counterfactual": "ArmD(CF)",
    }
    lines.extend([
        "",
        "## 3. Per-Task Pass Matrix & Arm D Branch Diagnostics",
        "",
        "| # | Task | Category | " + " | ".join(short[a] for a in present) + " | Arm D Details (Sel / Turns / POP / Evicted) |",
        "|---:|---|---|" + "|".join(["---:"] * len(present)) + "|---|",
    ])
    for idx, tinfo in enumerate(master["task_order"], 1):
        tname = tinfo["name"]
        cells = []
        for aid in present:
            by_t = {r["task"]: r for r in arms[aid]["per_task"]}
            r = by_t.get(tname)
            cells.append("**PASS**" if (r and r["passed"]) else ("fail" if r else "—"))
        d_info = "—"
        if "gemma4_armD_counterfactual" in arms:
            dr = {r["task"]: r for r in arms["gemma4_armD_counterfactual"]["per_task"]}.get(tname)
            if dr:
                d_info = (
                    f"`{dr['selected_branch']}` ({dr['selection_reason']}) | "
                    f"`{dr['branch1_turns']}+{dr['branch2_turns']}t` | "
                    f"POP=`{dr['n_pop']}` (`-{dr['evicted_kv_tokens']}` tok)"
                )
                if dr.get("diagnostic_unselected_branch_passed") is not None:
                    d_info += f" | unsel=`{'PASS' if dr['diagnostic_unselected_branch_passed'] else 'fail'}`"
        lines.append(f"| {idx} | `{tname}` | {tinfo['category']} | " + " | ".join(cells) + f" | {d_info} |")

    lines.extend(["", "## SUMMARY", ""])
    for c in comps:
        lines.append(
            f"- **`{c['comparison']}`:** `{c['base_pass']}/{c['n_tasks']} -> {c['treat_pass']}/{c['n_tasks']}` "
            f"(`{c['delta_pp']:+.1f} pp`, McNemar `p={c['mcnemar_exact_p']:.4f}`), "
            f"Peak KV `{_fmt_red(c['kv_reduction_pct'])}`, Wall `{_fmt_red(c['wall_reduction_pct'])}` -> **`{c['verdict']}`**."
        )
    lines.append("- **Receipts:** `results/tb20_gemma4_counterfactual_receipt.json`, `results/gemma4_armA2_flat28_receipt.json`, `results/gemma4_armD_counterfactual_receipt.json`.")
    return "\n".join(lines) + "\n"


def rebuild_tb20_master(
    manifest: dict[str, Any],
    manifest_p: Path,
    results_dir: Path,
    out_report: Path,
) -> dict[str, Any]:
    arms: dict[str, dict[str, Any]] = {}
    arms.update(load_reference_arms())
    for aid in ("gemma4_armA2_flat28", "gemma4_armD_counterfactual"):
        rp = results_dir / f"{aid}_receipt.json"
        if rp.exists():
            arms[aid] = json.loads(rp.read_text(encoding="utf-8"))

    comps: list[dict[str, Any]] = []
    pair_specs = [
        ("gemma4_armA2_flat28", "gemma4_armD_counterfactual", "Arm D (Counterfactual 28t) vs Arm A2 (Flat 28t Control)"),
        ("gemma4_armA_decjz", "gemma4_armD_counterfactual", "Arm D (Counterfactual 28t) vs Arm A (Flat DECJZ 16t)"),
        ("gemma4_arm0_vanilla", "gemma4_armD_counterfactual", "Arm D (Counterfactual 28t) vs Arm 0 (Vanilla Default 16t)"),
        ("gemma4_armC_selective_rb", "gemma4_armD_counterfactual", "Arm D (Counterfactual 28t) vs Arm C (Selective Rollback 16t)"),
        ("gemma4_armA_decjz", "gemma4_armA2_flat28", "Arm A2 (Flat 28t Control) vs Arm A (Flat DECJZ 16t)"),
    ]
    for b_id, t_id, label in pair_specs:
        if b_id in arms and t_id in arms:
            if len(arms[b_id]["per_task"]) == len(arms[t_id]["per_task"]) and len(arms[b_id]["per_task"]) > 0:
                comps.append(compare_two_arms_seeded(arms[b_id]["per_task"], arms[t_id]["per_task"], label))

    master = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prereg_sha256": _sha256_file(CS_DIR / "PREREG_COUNTERFACTUAL.md"),
        "manifest_sha256": _sha256_file(manifest_p),
        "task_order": [{"idx": t["idx"], "name": t["name"], "category": t["category"]} for t in manifest["tasks"]],
        "arms": arms,
        "comparisons": comps,
    }
    master_p = results_dir / "tb20_gemma4_counterfactual_receipt.json"
    master_p.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    out_report.write_text(render_tb20_report(master), encoding="utf-8")
    return master


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite B: Official Terminal-Bench 2.1 Counterfactual Multi-Branch Eval")
    ap.add_argument("--manifest", default=str(V2_DIR / "tasks_20_manifest.json"))
    ap.add_argument("--arm-id", required=True, choices=["gemma4_armA2_flat28", "gemma4_armD_counterfactual", "both", "rebuild_only"])
    ap.add_argument("--session-bin", default=resolve_default_session_bin())
    ap.add_argument("--model", default="/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--no-fold", action="store_true")
    ap.add_argument("--b1-max-turns", type=int, default=16)
    ap.add_argument("--b2-max-turns", type=int, default=12)
    ap.add_argument("--max-recon-turns", type=int, default=2)
    ap.add_argument("--max-total-tokens", type=int, default=1280)
    ap.add_argument("--max-think-tokens", type=int, default=512)
    ap.add_argument("--max-answer-tokens", type=int, default=768)
    ap.add_argument("--cmd-timeout", type=int, default=45)
    ap.add_argument("--verifier-timeout", type=int, default=180)
    ap.add_argument("--obs-max-chars", type=int, default=2400)
    ap.add_argument("--diag-max-chars", type=int, default=420)
    ap.add_argument("--min-turn-headroom", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mock-session", action="store_true")
    ap.add_argument("--no-oracle-diag", action="store_true")
    ap.add_argument("--results-dir", default=str(CS_DIR / "results"))
    ap.add_argument("--out-report", default=str(CS_DIR / "TB20_REPORT.md"))
    args = ap.parse_args()

    manifest_p = Path(args.manifest)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_report = Path(args.out_report)

    if args.arm_id == "rebuild_only":
        master = rebuild_tb20_master(manifest, manifest_p, results_dir, out_report)
        print(f"[REBUILT] {len(master['arms'])} arms, {len(master['comparisons'])} comps -> {out_report}", flush=True)
        return

    arms_to_run = ["gemma4_armD_counterfactual", "gemma4_armA2_flat28"] if args.arm_id == "both" else [args.arm_id]
    tasks = manifest["tasks"]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    run_log_dir = results_dir / "tb20_runs"
    run_log_dir.mkdir(parents=True, exist_ok=True)

    extra_args = [] if args.no_fold else ["--fold"]
    if args.mock_session:
        session: UnifiedMinskySession | MockArchSession = MockArchSession(ctx_cap=args.ctx)
    else:
        session = UnifiedMinskySession(
            session_bin=args.session_bin,
            model_path=args.model,
            ctx_cap=args.ctx,
            extra_args=extra_args,
        )

    try:
        for aid in arms_to_run:
            arm_receipt_p = results_dir / f"{aid}_receipt.json"
            done_by_task: dict[str, dict[str, Any]] = {}
            if args.resume and arm_receipt_p.exists():
                prev = json.loads(arm_receipt_p.read_text(encoding="utf-8"))
                for row in prev.get("per_task", []):
                    done_by_task[row["task"]] = row
                print(f"[RESUME] Loaded {len(done_by_task)} tasks for {aid}", flush=True)

            t0 = time.time()
            for i, task in enumerate(tasks, 1):
                tname = task["name"]
                if tname in done_by_task:
                    print(f"[{aid}] [{i:2d}/{len(tasks)}] SKIP (cached) {tname}", flush=True)
                    continue
                print(f"[{aid}] [{i:2d}/{len(tasks)}] {tname} ({task['category']}, {task['difficulty']})...", flush=True)
                if aid == "gemma4_armA2_flat28":
                    res = run_task_armA2_flat28(
                        session=session,
                        task=task,
                        max_turns=args.b1_max_turns + args.b2_max_turns,
                        rethink_turn=args.b1_max_turns,
                        max_total_tokens=args.max_total_tokens,
                        max_think_tokens=args.max_think_tokens,
                        max_answer_tokens=args.max_answer_tokens,
                        cmd_timeout_s=args.cmd_timeout,
                        verifier_timeout_s=args.verifier_timeout,
                        obs_max_chars=args.obs_max_chars,
                        diag_max_chars=args.diag_max_chars,
                        min_turn_headroom=args.min_turn_headroom,
                        run_log_dir=run_log_dir,
                    )
                else:
                    res = run_task_armD_counterfactual(
                        session=session,
                        task=task,
                        b1_max_turns=args.b1_max_turns,
                        b2_max_turns=args.b2_max_turns,
                        max_recon_turns=args.max_recon_turns,
                        max_total_tokens=args.max_total_tokens,
                        max_think_tokens=args.max_think_tokens,
                        max_answer_tokens=args.max_answer_tokens,
                        cmd_timeout_s=args.cmd_timeout,
                        verifier_timeout_s=args.verifier_timeout,
                        obs_max_chars=args.obs_max_chars,
                        diag_max_chars=args.diag_max_chars,
                        min_turn_headroom=args.min_turn_headroom,
                        run_log_dir=run_log_dir,
                        record_oracle_diag=not args.no_oracle_diag,
                    )
                print(
                    f"  -> pass={res['passed']} turns={res['turns']:2d} peak_kv={res['peak_kv_pos']:5d} "
                    f"wall={res['agent_wall_s']:5.1f}s pops={res['n_pop']} evict={res['evicted_kv_tokens']:5d} "
                    f"stop={res['stop_reason']}"
                    + (f" sel={res['selected_branch']}({res['selection_reason']})" if aid == "gemma4_armD_counterfactual" else ""),
                    flush=True,
                )
                done_by_task[tname] = res

                ordered = [done_by_task[t["name"]] for t in tasks if t["name"] in done_by_task]
                arm_rec = {
                    "arm_id": aid,
                    "backbone": "gemma4",
                    "mode": "counterfactual_2branch" if aid == "gemma4_armD_counterfactual" else "flat28_decjz",
                    "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "total_wall_s": round(time.time() - t0, 2),
                    "prereg_sha256": _sha256_file(CS_DIR / "PREREG_COUNTERFACTUAL.md"),
                    "manifest_sha256": _sha256_file(manifest_p),
                    "config": {
                        "model_path": args.model,
                        "session_bin": args.session_bin,
                        "session_bin_sha256": _sha256_file(Path(args.session_bin)) if not args.mock_session else "",
                        "extra_args": extra_args,
                        "ctx_cap": session.ctx_cap,
                        "fold_enabled": session.fold_enabled,
                        "b1_max_turns": args.b1_max_turns,
                        "b2_max_turns": args.b2_max_turns,
                        "max_recon_turns": args.max_recon_turns,
                        "max_total_tokens": args.max_total_tokens,
                        "max_think_tokens": args.max_think_tokens,
                        "max_answer_tokens": args.max_answer_tokens,
                        "min_turn_headroom": args.min_turn_headroom,
                    },
                    "summary": summarize_arm(ordered),
                    "per_task": ordered,
                }
                arm_receipt_p.write_text(json.dumps(arm_rec, indent=2) + "\n", encoding="utf-8")
                rebuild_tb20_master(manifest, manifest_p, results_dir, out_report)

            ordered = [done_by_task[t["name"]] for t in tasks if t["name"] in done_by_task]
            s = summarize_arm(ordered)
            print(
                f"\n[{aid} COMPLETE] pass={s['pass']}/{s['n_tasks']} ({s['acc_pct']:.1f}%) | "
                f"mean_kv={s['mean_peak_kv']:.1f} | mean_wall={s['mean_agent_wall_s']:.2f}s | "
                f"kv_exh={s['kv_exhausted']} | pops={s['total_pops']} (evict={s['total_evicted_kv_tokens']})",
                flush=True,
            )
    finally:
        session.close()


if __name__ == "__main__":
    main()
