"""Blind48 flat, compact reprompt and interactive policies for a shared first decode.

Adapted from modal_e_exec_recover_train_and_gate.py and modal_aa_public_part_a.py.
No physical cache rollback is claimed. Keep thought text out of both the verifier
and retry prompts, including the flat arm. Commit before any withheld grading.
"""

import ast
import csv
import hashlib
import io
import json
import math
import os
import re
import secrets
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PANEL = Path(os.environ.get("MINSKY_AA_DIR", "/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover")) / "blind_panel.json"
WEIGHTS = {"cli_repo": 10, "sci_terminal": 15, "sci_offline_py": 10}
LIVE_LIMIT = {"cli_repo": 4, "sci_terminal": 2, "sci_offline_py": 3}
EXEC_RECOVER_SYSTEM_PROMPT = (
    "You are E_exec_recover, a Minsky-native execution, verification, and recovery specialist. "
    "Rules:\n"
    "1. Keep reasoning crisp and grounded in observed tool outputs.\n"
    "2. Distinguish reversible KV state (`<minsky_push>`/`<minsky_pop>`/`<minsky_ret>`) from monotonic disk/process state: "
    "popping a noisy log does NOT undo files or running background jobs on disk.\n"
    "3. Keep a first answer if verification passes (STOP without unnecessary edits); "
    "trigger recovery ONLY when a test, invariant, timeout, or unit/schema check fails.\n"
    "4. Always end after `</think>` with the exact required deliverable format."
)


@dataclass(frozen=True)
class Attempt:
    visible: str
    code: str
    tokens: int
    failure: str = ""
    retry: str = ""
    live: str = ""


def _load():
    raw = PANEL.read_bytes()
    rows = json.loads(raw)
    counts = Counter(row["domain"] for row in rows)
    if counts != {d: 16 for d in WEIGHTS} or len({r["family_id"] for r in rows}) != 48:
        raise ValueError("Blind48 requires 16 unique rows per domain")
    for r in rows:
        if r["domain"] == "cli_repo":
            if not r["public_tests"].strip() or not r["withheld_tests"].strip():
                raise ValueError(f"Missing test data for {r['family_id']}")
        elif r["domain"] == "sci_terminal":
            if r["expected_action"] == "POLL" and not r["job_id"]:
                raise ValueError("Missing polling ID")
            if not math.isfinite(r["expected_value"]):
                raise ValueError("Invalid reference measurement")
        elif not math.isfinite(r["gold_float"]):
            raise ValueError("Invalid reference answer")
    return rows, hashlib.sha256(raw).hexdigest()


def _visible(raw):
    # A completion can begin inside the template's implicit thinking span.
    if "</think>" not in raw:
        return ""
    depth = 0
    for tag in re.findall(r"</?think>", raw):
        depth = depth + 1 if tag == "<think>" else max(0, depth - 1)
    if depth:
        return ""
    tail = raw.rsplit("</think>", 1)[1]
    for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<eos>", "</s>"):
        tail = tail.replace(tok, "")
    return tail.strip()


def _execute(isolated_run, code, tests=""):
    # A clean exit before the tests (e.g. sys.exit(0)) is still a failure.
    marker = "__CHECKS_REACHED_" + secrets.token_hex(16)
    program = code + "\n\n" + tests + f"\n\nprint('\\n{marker}')\n"
    rc, out, err, _ = isolated_run(program, timeout_s=5.0)
    if rc == 125:
        raise RuntimeError("Isolated grader unavailable: " + err[-250:])
    if rc == 0 and not out.rstrip().endswith(marker):
        return 1, out, "CHECKS_NOT_REACHED"
    if rc == 0:
        out = out.rstrip()[:-len(marker)].rstrip()
    return rc, out, err


def _public(item, text, tokens, isolated_run):
    """Only public inputs and candidate observations inform retries."""
    vis = _visible(text)
    if item["domain"] == "sci_terminal":
        if "FINAL_ACTION:" in vis:
            return Attempt(vis, "", tokens)
        return Attempt(vis, "", tokens, "missing_final_action_json", "MISSING_FINAL_ACTION_JSON",
                       "Missing valid FINAL_ACTION JSON after </think>.")

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", vis, re.S)
    code = blocks[-1].strip() if blocks else ""
    if item["domain"] == "cli_repo":
        if not code:
            return Attempt(vis, "", tokens, "no_visible_code_block", "NO_VISIBLE_CODE_BLOCK",
                           "NO_VISIBLE_CODE_BLOCK: Output complete fixed Python module inside ```python ... ``` after </think>.")
        rc, _, err = _execute(isolated_run, code, item["public_tests"])
        if not rc:
            return Attempt(vis, code, tokens)
        line = (err.splitlines() or [""])[-1]
        diag = f"Public tests failed rc={rc}: {(line or 'AssertionError')[:180]}"
        return Attempt(vis, code, tokens, f"public_fail_rc_{rc}", (line or "public_test_failed")[:160], diag)

    short = "NO_ASSERT_OR_MISSING_FINAL"
    failure = "missing_assert_script"
    obs = "NO_PYTHON_CODE_BLOCK_FOUND"
    if code:
        rc, out, err = _execute(isolated_run, code)
        try:
            has_assert = any(isinstance(n, ast.Assert) for n in ast.walk(ast.parse(code)))
        except (ValueError, SyntaxError, RecursionError):
            has_assert = False
        if not rc and has_assert and "FINAL_ANSWER:" in vis:
            return Attempt(vis, code, tokens)
        line = (err.splitlines() or [""])[-1]
        obs = f"rc={rc} stdout={out[-300:]!r} stderr={line[:200]!r} has_assert={has_assert}"
        if has_assert:
            short = (line or "assert_failed")[:160]
            failure = f"exec_fail_rc_{rc}" if rc else "missing_final_answer_tag"
    diag = (f"Live Python REPL observation: {obs}. Use the exact numerical output above, "
            "include a passing `assert` in ```python ... ```, and end with `FINAL_ANSWER: <exact_number>`.")
    return Attempt(vis, code, tokens, failure, short, diag)


def _terminal(item, visible):
    """Return strict and legacy decisions for the same visible terminal action."""
    matches = re.findall(r"FINAL_ACTION\s*:\s*(\{[^\n]+\})", visible)
    if not matches:
        return False, False, "missing_final_action_json"
    try:
        action = json.loads(matches[-1])
    except (ValueError, RecursionError):
        return False, False, "invalid_action_json"
    if str(action.get("action", "")).strip().upper() != item["expected_action"]:
        return False, False, "wrong_action"
    if item["expected_action"] == "POLL":
        job = action.get("job_id")
        if not job:
            return False, False, "poll_missing_job_id"
        if job != item["job_id"]:
            return False, True, "wrong_job_id"
        return True, True, "PASS_POLL_WORLDSTATE"

    path = item["expected_path"]
    if str(action.get("output_path", "")).strip() != path:
        return False, False, "wrong_path"
    if str(action.get("units", "")).strip().lower() != item["expected_units"].strip().lower():
        return False, False, "wrong_units"
    if path not in item["disk_files"]:
        return False, False, "submitted_file_missing_on_disk"
    rows = list(csv.reader(io.StringIO(item["disk_files"][path].strip())))
    if len(rows) < 2:
        return False, False, "empty_csv"
    if len(set(map(tuple, rows[1:]))) != len(rows) - 1:
        return False, False, "duplicate_csv_rows"
    try:
        value = float(action["value"])
    except (ValueError, TypeError, KeyError, OverflowError):
        return False, False, "missing_numeric_value"
    expected = item["expected_value"]
    # The legacy comparison accepted NaN, because abs(NaN) > tol is false.
    legacy = not abs(value - expected) > max(1e-6, .001 * abs(expected))
    if not math.isfinite(value):
        return False, legacy, "non_finite"
    if not legacy:
        return False, False, "value_mismatch"
    return True, True, "PASS_SUBMIT_WORLDSTATE"


def _grade(item, result, isolated_run):
    if item["domain"] == "sci_terminal":
        return _terminal(item, result.visible)
    if result.failure:
        return False, False, result.failure
    if item["domain"] == "cli_repo":
        rc, _, _ = _execute(isolated_run, result.code, item["withheld_tests"])
        if rc:
            return False, False, f"withheld_fail_rc_{rc}"
        return True, True, "PASS_PUBLIC_AND_WITHHELD"
    finals = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", result.visible)
    if not finals:
        return False, False, "missing_final_answer_tag"
    value = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", finals[-1].replace(",", ""))
    if not value:
        return False, False, "non_numeric_final"
    number = float(value[0])
    if not math.isfinite(number):
        return False, False, "non_finite"
    if abs(number - item["gold_float"]) > max(1e-6, .001 * abs(item["gold_float"])):
        return False, False, "tolerance_exceeded"
    return True, True, "PASS_SCI_EXACT"


def _prompt(kind, prompt, result, history):
    vis = result.visible[-2400:]
    if kind == "flat":
        return (prompt + f"\n\nPrevious attempt:\n{vis}\n\nVerification error: {result.retry}"
                "\nPlease fix and emit the final deliverable.")
    if kind == "compact":
        hint = f"\nPrior visible attempt (think scratchpad evicted):\n{vis}" if vis else ""
        return (prompt + "\n\n[Minsky Rollback Frame — prior <think> evicted from KV]:\n"
                f'<minsky_ret handle="h_att1">Attempt 1 check failed: {result.retry}</minsky_ret>{hint}\n'
                "Fix ONLY the exact failure cleanly and emit the required final deliverable.")
    hints = "\n".join(f'<minsky_ret handle="h_t{k}">{d}</minsky_ret>'
                      for k, d in enumerate(history[-2:], 1))
    return (prompt + f"\n\n[Minsky Live Execution Frame — prior <think> evicted, visible code retained]:\n{hints}\n"
            + (f"\nPrior visible attempt:\n{vis}\n" if vis else "")
            + "Fix the exact issue using the live execution output above and emit the complete verified deliverable.")


def _decode(generate, prompts, seed, temp):
    outputs = list(generate([(EXEC_RECOVER_SYSTEM_PROMPT, p) for p in prompts],
                            max_tokens=6144, rf_toks=256, temp=temp, seed=seed))
    if len(outputs) != len(prompts):
        raise ValueError("Generator response count mismatch")
    return outputs


def _followup(kind, rows, first, generate, isolated_run):
    current = first.copy()
    tokens = [r.tokens for r in first]
    histories = [[] for _ in rows]
    for turn in range(2, 5 if kind == "live" else 3):
        active, prompts = [], []
        for i, (item, result) in enumerate(zip(rows, current)):
            if not result.failure or turn > LIVE_LIMIT[item["domain"]]:
                continue
            histories[i].append(result.live)
            active.append(i)
            prompts.append(_prompt(kind, item["prompt"], result, histories[i]))
        if not active:
            break
        seed = 2026 + turn * 31 if kind == "live" else 2027
        outputs = _decode(generate, prompts, seed, 0.35)
        for i, (text, nt) in zip(active, outputs):
            current[i] = _public(rows[i], text, nt, isolated_run)
            tokens[i] += nt
    return current, tokens, [len(h) + 1 for h in histories]


def _summary(kind, arm, rows, digest, outcome, first_scores, first, isolated_run):
    current, tokens, attempts = outcome
    records = []
    for i, (item, result) in enumerate(zip(rows, current)):
        grade = first_scores[i] if attempts[i] == 1 else _grade(item, result, isolated_run)
        record = {
            "id": item["family_id"], "domain": item["domain"], "correct": grade[0],
            "pass_at_1": first_scores[i][0], "p1_visible": bool(first[i].visible),
            "toks": tokens[i], "attempts": attempts[i], "retried": attempts[i] > 1, "reason": grade[2],
        }
        if item["domain"] == "sci_terminal":
            record["original_terminal_pass_at_1"] = first_scores[i][1]
            record["original_terminal_correct"] = grade[1]
        records.append(record)
    rates = {}
    for domain in WEIGHTS:
        group = [r["correct"] for r in records if r["domain"] == domain]
        rates[domain] = sum(group) / len(group)
    terminal = [r["original_terminal_correct"] for r in records if r["domain"] == "sci_terminal"]
    weighted = sum(rates[d] * w for d, w in WEIGHTS.items()) / sum(WEIGHTS.values())
    old_terminal = sum(terminal) / len(terminal)
    n = len(rows)
    return {
        "arm": arm, "policy": kind, "panel_sha256": digest, "n": n,
        "domain_rates": {d: round(v, 4) for d, v in rates.items()},
        "weighted_primary": round(weighted, 4), "original_terminal_rate": round(old_terminal, 4),
        "p1_rate": round(sum(r[0] for r in first_scores) / n, 4),
        "retry_rate": round(sum(a > 1 for a in attempts) / n, 4),
        "avg_toks": round(sum(tokens) / n, 1), "records": records,
    }


def run(generate, isolated_run, arm):
    """One shared greedy decode per arm, then independent public-only retry paths."""
    rows, digest = _load()
    outputs = _decode(generate, [it["prompt"].strip() for it in rows], 2026, 0.0)
    first = [_public(it, text, nt, isolated_run) for it, (text, nt) in zip(rows, outputs)]
    outcomes = {k: _followup(k, rows, first, generate, isolated_run) for k in ("flat", "compact", "live")}
    first_scores = [_grade(it, attempt, isolated_run) for it, attempt in zip(rows, first)]
    return {
        k: _summary(k, arm, rows, digest, outcome, first_scores, first, isolated_run)
        for k, outcome in outcomes.items()
    }
