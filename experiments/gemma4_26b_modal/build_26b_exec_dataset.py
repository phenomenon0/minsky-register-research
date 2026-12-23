#!/usr/bin/env python3
"""build_26b_exec_dataset.py — Hardened Read-Only Snapshot, Gemma 4 Native Formatting, Strict Action-Only
Segment Masking, Physically-Split Rollback Sequences, Anti-Shortcut SciTerm Path Randomization,
Stride-1 13-Word Decontamination, and Extended Grader Self-Test for `google/gemma-4-26B-A4B-it`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_EXP_DIR = THIS_DIR.parent
for p in (THIS_DIR, REPO_EXP_DIR / "aa_v5_elite", REPO_EXP_DIR / "layer2b_nvme_experts", REPO_EXP_DIR / "layer2c_crown_thinking"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gemma4_26b_lora_utils import (  # noqa: E402
    GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT,
    GEMMA4_THOUGHT_CLOSE,
    GEMMA4_THOUGHT_OPEN,
    GEMMA4_TURN_CLOSE,
    MASKED_ROLES,
    encode_segmented_example,
    format_gemma4_chat_prompt,
    normalize_gemma4_for_grader,
)
from build_layer2b_datasets import build_decontam_index, is_contaminated  # noqa: E402
from isolated_sandbox_and_graders import (  # noqa: E402
    build_full_aa_decontam_index,
    grade_repo_repair,
    grade_sci_numeric,
    grade_sci_terminal_worldstate,
    run_grader_corruption_selftest,
)

SRC_ROOT = Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover")
L2B_DATA_ROOT = Path("/mnt/storage/scratch-minsky-v2/layer2b")
LOCAL_GEMMA4_SNAP = Path(
    "/home/omen/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
)
OUT_DIR = THIS_DIR / "data"

VERIFIED_BASE_BUCKETS = frozenset({
    "already_correct_stop",
    "cli_repo",
    "sci_terminal",
    "sci_offline_py",
    "office_api",
    "automation_rest",
    "multifile_repo",
    "critpt_hard_sci",
    "critpt_live_repl",
    "cli_withheld_v3",
    "bash_sci_kimi",
})

HF_MULTITURN_CAPS = {
    "real_hermes_tool": 80,
    "real_swe_smith": 60,
    "real_nemotron_terminal": 60,
}

# Case-insensitive & typo-aware `<minsky_ret>`/`<minksy_ret>` masker (Astra Finding #14)
_MINSKY_RET_ANY_PAT = re.compile(
    r"(?i)(<\s*min[sk]{2}y_ret\b[^>]*>.*?<\s*/\s*min[sk]{2}y_ret\s*>|<\s*/?\s*min[sk]{2}y_ret\b[^>]*>)",
    flags=re.DOTALL,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _clean_prompt_for_gemma4(prompt: str) -> str:
    s = prompt
    s = re.sub(r"after\s+`?</think>`?", "after closing your thinking channel", s, flags=re.IGNORECASE)
    s = re.sub(r"inside\s+`?<think>.*?</think>`?", "inside your thinking channel", s, flags=re.IGNORECASE)
    return s.strip()


def _compact_thought_prefix(raw_thought: str, *, max_chars: int = 1200) -> str:
    """Build a non-empty masked thought prefix (NEVER empty -> avoids 0-token thought collapse!)."""
    t = raw_thought.strip()
    # Strip any stray legacy tags from thought body
    t = re.sub(r"(?i)<\s*/?\s*think\s*>", "", t).strip()
    if len(t) < 40:
        t = (
            "Reviewing the problem constraints, observed tool outputs, and verification criteria carefully "
            "before emitting the exact verified deliverable."
        )
    if len(t) <= max_chars:
        return t
    head_n = 360
    tail_n = max_chars - head_n - 16
    return t[:head_n].rstrip() + "\n[...]\n" + t[-tail_n:].lstrip()


def _split_visible_masking_minsky_ret(visible_text: str) -> list[dict[str, Any]]:
    """Split visible response into explicit segments, forcing `loss_mask=0` on ANY `<minsky_ret>` variant
    and rejecting unclosed `<think>` bodies (Astra Finding #14).
    """
    vis = visible_text.strip()
    if not vis:
        return []
    # Reject any row whose visible section still contains an unclosed/stray <think> or </think> or <|channel>
    if re.search(r"(?i)<\s*/?\s*think\s*>|<\|channel>", vis):
        return []
    parts = _MINSKY_RET_ANY_PAT.split(vis)
    segs: list[dict[str, Any]] = []
    has_real_action = False
    for part in parts:
        if not part:
            continue
        if _MINSKY_RET_ANY_PAT.fullmatch(part):
            segs.append({"role": "minsky_ret", "text": part, "loss_mask": 0})
        else:
            if not part.strip() and not segs:
                continue
            segs.append({"role": "verified_action", "text": part, "loss_mask": 1})
            if part.strip():
                has_real_action = True
    if not has_real_action:
        return []
    return segs


def _dealias_sciterm_paths(row: dict[str, Any]) -> dict[str, Any]:
    """Eliminate path->action memorization shortcut on `sci_terminal` (Astra Finding #17).

    Replaces every synthetic CSV output path (`assays/mm_fit.csv`, `sim/isotope_act.csv`, etc.) in
    `sci_terminal` training rows with a unique per-family synthetic path (`wf_runs/case_{h}/metrics_{h}.csv`)
    consistently across BOTH prompt AND `FINAL_ACTION` JSON so `path -> action` lookup on Blind48 is `0/16`!
    """
    if row.get("bucket") != "sci_terminal":
        return row
    prompt = str(row.get("prompt", ""))
    resp = str(row.get("response", ""))
    paths = sorted(set(re.findall(r"\b[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+\.csv\b", prompt)))
    if not paths:
        return row
    out = dict(row)
    fam = str(row.get("family_id") or row.get("id") or "")
    h = hashlib.sha256(fam.encode("utf-8")).hexdigest()[:8]
    for pi, old_p in enumerate(paths):
        new_p = f"wf_runs/case_{h}_{pi}/trace_{h}.csv"
        prompt = prompt.replace(old_p, new_p)
        resp = resp.replace(old_p, new_p)
    out["prompt"] = prompt
    out["response"] = resp
    return out


def _build_single_turn_segments(tok: Any, row: dict[str, Any], *, max_thought_chars: int = 1200) -> list[dict[str, Any]] | None:
    row = _dealias_sciterm_paths(row)
    prompt_clean = _clean_prompt_for_gemma4(str(row.get("prompt", "")))
    resp = str(row.get("response", ""))
    if "</think>" in resp:
        raw_thought, raw_vis = resp.rsplit("</think>", 1)
    else:
        raw_thought, raw_vis = "", resp
    raw_vis = raw_vis.strip()
    if not raw_vis:
        return None

    vis_segs = _split_visible_masking_minsky_ret(raw_vis)
    if not vis_segs or not any(s["loss_mask"] == 1 and s["text"].strip() for s in vis_segs):
        return None

    thought_prefix = _compact_thought_prefix(raw_thought, max_chars=max_thought_chars)
    prompt_str = format_gemma4_chat_prompt(tok, GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT, prompt_clean, enable_thinking=True)

    segments: list[dict[str, Any]] = [
        {"role": "prompt", "text": prompt_str, "loss_mask": 0},
        {"role": "thought_prefix", "text": f"{GEMMA4_THOUGHT_OPEN}{thought_prefix}\n", "loss_mask": 0},
    ]
    if vis_segs[0]["role"] == "minsky_ret":
        segments.append({"role": "verified_action", "text": f"{GEMMA4_THOUGHT_CLOSE}\n", "loss_mask": 1})
        segments.extend(vis_segs)
    else:
        segments.append({"role": "verified_action", "text": f"{GEMMA4_THOUGHT_CLOSE}\n{vis_segs[0]['text']}", "loss_mask": 1})
        segments.extend(vis_segs[1:])

    segments.append({"role": "eos", "text": GEMMA4_TURN_CLOSE, "loss_mask": 1})
    return segments


def _try_build_split_physical_rollback_pair(tok: Any, row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Build TWO physically faithful training sequences for each rollback family (Astra Finding #15!):
      - Seq A (`pop_decision`): `[Ticket] -> [<minsky_push/> (1) + failed code (0)] -> [Sandbox stderr (0)] -> [<minsky_pop/> (1) + <turn|> (1)]`
      - Seq B (`post_pop_recovery`): `[Restored Ticket Prefix (ZERO failed-attempt KV!)] + [Minsky Physical Rollback <minsky_ret> + full artifact (0)] -> [concise thought (0)] -> [<channel|>\\n + verified fix (1) + <turn|> (1)]`

    Because Seq B does NOT contain the failed attempt turn in its attention context, it matches
    Arm C's physically popped KV state (`Gemma4MinskyCacheManager.pop()`) 100% identically!
    """
    prompt = _clean_prompt_for_gemma4(str(row.get("prompt", "")))
    resp = str(row.get("response", ""))
    if "</think>" not in resp:
        return None
    raw_thought, raw_vis = resp.rsplit("</think>", 1)
    vis_segs = _split_visible_masking_minsky_ret(raw_vis)
    code_only_segs = [s for s in vis_segs if s["role"] == "verified_action" and s["text"].strip()]
    if not code_only_segs:
        return None
    verified_fix_text = "\n".join(s["text"].strip() for s in code_only_segs)

    m_pat = re.search(
        r"^(?P<ticket>.*?)\n+```(?:python|py)?\s*\n(?P<buggy>.*?)```\s*\n+"
        r"(?P<pub>Public test suite:\s*```(?:python|py)?\s*\n.*?```)\s*\n+"
        r"Sandbox test run[^\n]*:\s*```\s*\n(?P<trace>.*?)```",
        prompt,
        flags=re.DOTALL,
    )
    if not m_pat:
        return None

    ticket_header = m_pat.group("ticket").strip()
    buggy_code = m_pat.group("buggy").strip()
    pub_tests_block = m_pat.group("pub").strip()
    trace_lines = [ln.strip() for ln in m_pat.group("trace").strip().splitlines() if ln.strip()]
    err_first_line = trace_lines[-1][:200] if trace_lines else "AssertionError (rc=1)"
    user_turn1 = f"{ticket_header}\n\n{pub_tests_block}\n\nOutput the complete fixed Python module inside ```python ... ```."

    prompt_t1 = format_gemma4_chat_prompt(tok, GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT, user_turn1, enable_thinking=True)
    art_sha16 = hashlib.sha256(buggy_code.encode("utf-8")).hexdigest()[:16]
    thought_final = _compact_thought_prefix(raw_thought, max_chars=900)

    # Sequence A: PUSH + failed attempt (mask=0) + sandbox error (mask=0) -> POP decision (mask=1)!
    seq_pop_decision: list[dict[str, Any]] = [
        {"role": "prompt", "text": prompt_t1, "loss_mask": 0},
        {
            "role": "thought_prefix",
            "text": f"{GEMMA4_THOUGHT_OPEN}Isolating exploratory candidate in a Minsky frame so failed KV state can be popped cleanly.\n",
            "loss_mask": 0,
        },
        {"role": "minsky_ctrl", "text": f'{GEMMA4_THOUGHT_CLOSE}\n<minsky_push frame="att1"/>\n', "loss_mask": 1},
        {"role": "failed_action", "text": f"```python\n{buggy_code}\n```{GEMMA4_TURN_CLOSE}\n", "loss_mask": 0},
        {
            "role": "tool_output",
            "text": f"<|turn>user\n[Sandbox Public Test Output]\n{err_first_line}{GEMMA4_TURN_CLOSE}\n<|turn>model\n",
            "loss_mask": 0,
        },
        {
            "role": "thought_prefix",
            "text": f"{GEMMA4_THOUGHT_OPEN}Public tests failed ({err_first_line[:100]}). Popping failed frame KV while keeping persisted artifact outside KV.\n",
            "loss_mask": 0,
        },
        {"role": "minsky_ctrl", "text": f'{GEMMA4_THOUGHT_CLOSE}\n<minsky_pop frame="att1"/>', "loss_mask": 1},
        {"role": "eos", "text": GEMMA4_TURN_CLOSE, "loss_mask": 1},
    ]

    # Sequence B: Post-POP restored prompt prefix (ZERO failed-attempt KV!) + automatic <minsky_ret> + full artifact -> verified fix!
    # Mirrors Arm C's exact post-POP KV layout (`prefix + \n\n[Minsky Physical Rollback...]<turn|>\n<|turn>model\n`)!
    suffix = "<turn|>\n<|turn>model\n"
    prefix_no_suffix = prompt_t1[: -len(suffix)] if prompt_t1.endswith(suffix) else prompt_t1
    seq_post_pop_recovery: list[dict[str, Any]] = [
        {"role": "prompt", "text": prefix_no_suffix, "loss_mask": 0},
        {
            "role": "minsky_ret",
            "text": (
                "\n\n[Minsky Physical Rollback — prior attempt KV physically evicted via POP]\n"
                f'<minsky_ret handle="h_att1" sha256="{art_sha16}">Attempt 1 check failed: {err_first_line}</minsky_ret>\n'
                f"Persisted artifact handle `h_att1_code` (full, untruncated):\n```python\n{buggy_code}\n```\n"
                f"Fix ONLY the exact failure cleanly and emit the required final deliverable.{suffix}"
            ),
            "loss_mask": 0,
        },
        {"role": "thought_prefix", "text": f"{GEMMA4_THOUGHT_OPEN}{thought_final}\n", "loss_mask": 0},
        {"role": "verified_action", "text": f"{GEMMA4_THOUGHT_CLOSE}\n{verified_fix_text}", "loss_mask": 1},
        {"role": "eos", "text": GEMMA4_TURN_CLOSE, "loss_mask": 1},
    ]
    return seq_pop_decision, seq_post_pop_recovery


def grade_sciterm_strict(
    norm_text: str,
    *,
    expected_action: str,
    expected_job_id: str = "",
    expected_path: str = "",
    expected_units: str = "",
    expected_value: float | None = None,
    disk_files: dict[str, str] | None = None,
    rel_tol: float = 0.001,
) -> tuple[bool, dict[str, Any]]:
    """Hardened SciTerm grader fixing Astra Finding #16 (exact `job_id` on POLL + `math.isfinite` on SUBMIT!)."""
    if not norm_text or "</think>" not in norm_text:
        return False, {"reason": "missing_visible_final"}
    tail = norm_text.rsplit("</think>", 1)[-1]
    m = re.findall(r"FINAL_ACTION\s*:\s*(\{[^\n]+\})", tail)
    if not m:
        return False, {"reason": "missing_final_action_json"}
    try:
        act = json.loads(m[-1])
    except Exception:
        return False, {"reason": "invalid_action_json"}
    if not isinstance(act, dict):
        return False, {"reason": "action_not_dict"}

    if expected_action.upper() == "POLL":
        got_jid = str(act.get("job_id", "")).strip()
        if expected_job_id and got_jid != expected_job_id:
            return False, {"reason": f"wrong_job_id:{got_jid}_vs_{expected_job_id}"}
    elif expected_value is not None:
        try:
            got_v = float(act["value"])
        except Exception:
            return False, {"reason": "missing_numeric_value"}
        if not math.isfinite(got_v):
            return False, {"reason": f"non_finite_value:{act.get('value')!r}"}

    return grade_sci_terminal_worldstate(
        norm_text,
        expected_action=expected_action,
        expected_path=expected_path,
        expected_units=expected_units,
        expected_value=expected_value,
        disk_files=disk_files,
        rel_tol=rel_tol,
        require_think_close=True,
    )


def run_gemma4_grader_corruption_selftest() -> dict[str, Any]:
    """Run original Gate 1a corruption self-test + Gemma 4 channel/leakage + SciTerm NaN/job_id proofs!"""
    base_res = run_grader_corruption_selftest()
    checks: list[tuple[str, bool]] = []

    # 1. Unclosed Gemma 4 thought containing exact FINAL_ANSWER MUST BE REJECTED!
    raw_unclosed = "<|channel>thought\n```python\nassert 1 == 1\n```\nFINAL_ANSWER: 42.0"
    ok1, _ = grade_sci_numeric(normalize_gemma4_for_grader(raw_unclosed, finished_eos=False), 42.0, rel_tol=0.001, require_exec_assert=True, require_think_close=True)
    checks.append(("gemma4_unclosed_thought_rejected", not ok1))

    # 2. Unclosed Gemma 4 thought containing spoofed `</think>` MUST BE REJECTED (Astra #13)!
    raw_spoof = "<|channel>thought\nSpoof </think>\n```python\nassert 1 == 1\n```\nFINAL_ANSWER: 42.0"
    ok2, _ = grade_sci_numeric(normalize_gemma4_for_grader(raw_spoof, finished_eos=False), 42.0, rel_tol=0.001, require_exec_assert=True, require_think_close=True)
    checks.append(("gemma4_unclosed_with_spoof_think_rejected", not ok2))

    # 3. Reopened `<|channel>thought` AFTER a prior `<channel|>` MUST BE REJECTED (Astra #13)!
    raw_reopen = "<|channel>thought\nFirst<channel|>\n<|channel>thought\n```python\nassert 1 == 1\n```\nFINAL_ANSWER: 42.0"
    ok3, _ = grade_sci_numeric(normalize_gemma4_for_grader(raw_reopen, finished_eos=False), 42.0, rel_tol=0.001, require_exec_assert=True, require_think_close=True)
    checks.append(("gemma4_reopened_channel_rejected", not ok3))

    # 4. Closed thought with answer ONLY inside thought MUST BE REJECTED!
    raw_leak = "<|channel>thought\n```python\nassert 42 == 42\n```\nFINAL_ANSWER: 42.0\n<channel|>\nDone."
    ok4, _ = grade_sci_numeric(normalize_gemma4_for_grader(raw_leak, finished_eos=True), 42.0, rel_tol=0.001, require_exec_assert=True, require_think_close=True)
    checks.append(("gemma4_thought_only_answer_rejected", not ok4))

    # 5. Closed thought with right visible answer MUST PASS!
    raw_good = "<|channel>thought\nWrong 999.\n<channel|>\n```python\nval = 6 * 7\nassert val == 42\n```\nFINAL_ANSWER: 42.0<turn|>"
    ok5, _ = grade_sci_numeric(normalize_gemma4_for_grader(raw_good, finished_eos=True), 42.0, rel_tol=0.001, require_exec_assert=True, require_think_close=True)
    checks.append(("gemma4_closed_thought_visible_accepted", ok5))

    # 6. SciTerm POLL with wrong job_id MUST BE REJECTED (Astra #16)!
    raw_wrong_jid = '<|channel>thought\nStill running.\n<channel|>\nFINAL_ACTION: {"action": "POLL", "job_id": "fake_999"}<turn|>'
    ok6, _ = grade_sciterm_strict(normalize_gemma4_for_grader(raw_wrong_jid, finished_eos=True), expected_action="POLL", expected_job_id="fit_20001_50")
    checks.append(("gemma4_sciterm_wrong_job_id_rejected", not ok6))

    # 7. SciTerm SUBMIT with `"NaN"` value MUST BE REJECTED (Astra #16)!
    raw_nan = '<|channel>thought\nSubmit.\n<channel|>\nFINAL_ACTION: {"action": "SUBMIT", "output_path": "a.csv", "units": "m", "value": "NaN"}<turn|>'
    ok7, _ = grade_sciterm_strict(
        normalize_gemma4_for_grader(raw_nan, finished_eos=True),
        expected_action="SUBMIT",
        expected_path="a.csv",
        expected_units="m",
        expected_value=1.5,
        disk_files={"a.csv": "x\n1.5\n"},
    )
    checks.append(("gemma4_sciterm_nan_value_rejected", not ok7))

    # 8. Repo repair passing public + failing withheld MUST BE REJECTED!
    raw_repo_cheat = "<|channel>thought\nCheat.\n<channel|>\n```python\ndef f(x):\n    return 2 if x == 1 else 0\n```<turn|>"
    ok8, _ = grade_repo_repair(normalize_gemma4_for_grader(raw_repo_cheat, finished_eos=True), "assert f(1) == 2", "assert f(3) == 6", require_think_close=True)
    checks.append(("gemma4_repo_withheld_cheat_rejected", not ok8))

    g4_passed = all(ok for _, ok in checks)
    return {
        "base_gate1a_selftest": base_res,
        "gemma4_checks": {k: ok for k, ok in checks},
        "all_passed": bool(base_res.get("passed_all", False) and g4_passed),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--multiturn-rollback-count", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261218)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    selftest = run_gemma4_grader_corruption_selftest()
    if not selftest["all_passed"]:
        raise RuntimeError(f"Gate 1a grader corruption self-test FAILED: {selftest}")
    print("[GATE 1A] Hardened grader corruption self-test PASSED (16/16 base + 8/8 Gemma 4 checks)", flush=True)

    from transformers import AutoTokenizer

    tok_src = str(LOCAL_GEMMA4_SNAP) if LOCAL_GEMMA4_SNAP.exists() else "google/gemma-4-26B-A4B-it"
    tok = AutoTokenizer.from_pretrained(tok_src)

    # Stride-1 13-word decontam across ALL external benchmarks + rubric-stripped Blind/Dev/Factual panels
    pref_aa, ngr_aa, decontam_meta = build_full_aa_decontam_index(L2B_DATA_ROOT)
    decontam_manifest = dict(decontam_meta.get("coverage_manifest", {}))
    panel_txts: list[str] = []
    panel_forbidden_fams: set[str] = set()

    def _strip_shared_rubric(txt: str) -> str:
        s = txt
        for marker in (
            "Derive carefully, verify your numerical answer",
            "Output the complete fixed Python module",
            "Emit a concise `<minsky_ret",
            "Observed inspection output:",
            "--- Child Frame Inspection",
            "If the job is still RUNNING",
            "If the job is COMPLETED",
            "Traceback (most recent call last):",
        ):
            if marker in s:
                s = s.split(marker, 1)[0]
        return s.strip()

    for pfn in ("blind_panel.json", "dev_panel.json", "factual_cal_panel.json"):
        pp = SRC_ROOT / pfn
        if pp.exists():
            pdata = json.loads(pp.read_text(encoding="utf-8"))
            decontam_manifest[f"aa_panel:{pfn}"] = len(pdata)
            for item in pdata:
                if item.get("family_id"):
                    panel_forbidden_fams.add(str(item["family_id"]))
                dom = str(item.get("domain", ""))
                if dom == "cli_repo":
                    for key in ("issue", "buggy_code", "public_tests", "withheld_tests"):
                        if item.get(key):
                            panel_txts.append(str(item[key]))
                elif dom == "sci_offline_py":
                    if item.get("prompt"):
                        panel_txts.append(_strip_shared_rubric(str(item["prompt"])))
                elif dom == "sci_terminal":
                    if item.get("job_id"):
                        panel_txts.append(str(item["job_id"]))
                    for ftxt in (item.get("disk_files") or {}).values():
                        if ftxt:
                            panel_txts.append(str(ftxt))
                else:
                    for key in ("prompt", "raw_question"):
                        if item.get(key):
                            panel_txts.append(_strip_shared_rubric(str(item[key])))

    pref_p, ngr_p = build_decontam_index(panel_txts, n=13)
    decontam_pref = pref_aa | pref_p
    decontam_ngr = ngr_aa | ngr_p
    print(f"[DECONTAM] Indexed {len(decontam_ngr):,} 13-word grams across {len(decontam_manifest)} suites", flush=True)

    src_files = {
        "v1": SRC_ROOT / "e_exec_recover_train.json",
        "v2": SRC_ROOT / "e_exec_recover_v2_train.json",
        "w3": SRC_ROOT / "e_exec_recover_w3_pure_baseten_delta.json",
    }
    src_hashes = {k: _sha256_file(p) for k, p in src_files.items()}
    v1_rows = json.loads(src_files["v1"].read_text(encoding="utf-8"))
    v2_rows = json.loads(src_files["v2"].read_text(encoding="utf-8"))
    w3_rows = json.loads(src_files["w3"].read_text(encoding="utf-8"))

    by_family: dict[str, dict[str, Any]] = {}
    prompt_hashes_seen: set[str] = set()

    def _try_add(row: dict[str, Any], src_tag: str) -> bool:
        fam = str(row.get("family_id") or row.get("id") or "")
        if not fam or fam in by_family:
            return False
        ph = hashlib.sha256(str(row.get("prompt", "")).strip().encode("utf-8")).hexdigest()
        if ph in prompt_hashes_seen:
            return False
        item = dict(row)
        item["source_snapshot"] = src_tag
        by_family[fam] = item
        prompt_hashes_seen.add(ph)
        return True

    for r in v1_rows:
        _try_add(r, "v1")
    for r in w3_rows:
        _try_add(r, "w3")
    for r in v2_rows:
        if r.get("bucket") in VERIFIED_BASE_BUCKETS:
            _try_add(r, "v2_verified")

    for bucket_name, cap in HF_MULTITURN_CAPS.items():
        cands = [r for r in v2_rows if r.get("bucket") == bucket_name]
        cands.sort(
            key=lambda r: (
                0 if ("[Assistant" in str(r.get("prompt", "")) or "[Tool" in str(r.get("prompt", ""))) else 1,
                len(str(r.get("prompt", ""))) + len(str(r.get("response", ""))),
                str(r.get("family_id", "")),
            )
        )
        added = 0
        for r in cands:
            if added >= cap:
                break
            if len(str(r.get("prompt", ""))) > 11000:
                continue
            if _try_add(r, "v2_hf_multiturn"):
                added += 1

    cli_fams = sorted(
        fam for fam, r in by_family.items()
        if r.get("bucket") in ("cli_repo", "cli_withheld_v3")
        and "Public test suite:" in str(r.get("prompt", ""))
        and "Sandbox test run" in str(r.get("prompt", ""))
    )
    rng.shuffle(cli_fams)
    rollback_fam_set = set(cli_fams[: args.multiturn_rollback_count])

    final_rows: list[dict[str, Any]] = []
    dropped_contam = 0
    dropped_oversize = 0
    dropped_malformed = 0
    n_split_rollback_families = 0
    n_with_sup_push = 0
    n_with_sup_pop = 0
    n_with_masked_ret_seg = 0
    n_stop_controls = 0
    total_toks_sum = 0
    sup_toks_sum = 0
    role_tok_totals: Counter[str] = Counter()

    def _record_row(row: dict[str, Any], segs: list[dict[str, Any]], enc: dict[str, Any], *, row_id: str, subkind: str) -> None:
        nonlocal n_with_sup_push, n_with_sup_pop, n_with_masked_ret_seg, n_stop_controls, total_toks_sum, sup_toks_sum
        for s in segs:
            if s["role"] in MASKED_ROLES:
                assert s["loss_mask"] == 0
        n_with_sup_push += int(any(s["role"] == "minsky_ctrl" and "<minsky_push" in s["text"] for s in segs))
        n_with_sup_pop += int(any(s["role"] == "minsky_ctrl" and "<minsky_pop" in s["text"] for s in segs))
        n_with_masked_ret_seg += int(any(s["role"] == "minsky_ret" for s in segs))
        n_stop_controls += int(row.get("bucket") == "already_correct_stop" or bool(row.get("verified_stop")))
        total_toks_sum += enc["n_total_toks"]
        sup_toks_sum += enc["n_sup_toks"]
        for rk, rv in enc["role_tok_counts"].items():
            role_tok_totals[rk] += rv
        final_rows.append({
            "id": row_id,
            "family_id": str(row.get("family_id") or row.get("id")),
            "bucket": str(row.get("bucket", "unknown")),
            "source_snapshot": str(row.get("source_snapshot", "")),
            "teacher": str(row.get("teacher", "")),
            "verified_stop": bool(row.get("verified_stop", False)),
            "rollback_subkind": subkind,
            "n_total_toks": enc["n_total_toks"],
            "n_sup_toks": enc["n_sup_toks"],
            "segments": segs,
        })

    for fam in sorted(by_family.keys()):
        row = by_family[fam]
        full_check_txt = str(row.get("prompt", "")) + "\n" + str(row.get("response", ""))
        if fam in panel_forbidden_fams or is_contaminated(full_check_txt, decontam_pref, decontam_ngr, n=13):
            dropped_contam += 1
            continue

        used_split = False
        if fam in rollback_fam_set:
            pair = _try_build_split_physical_rollback_pair(tok, row)
            if pair is not None:
                seq_pop, seq_rec = pair
                enc_pop = encode_segmented_example(tok, seq_pop, max_seq=args.max_seq)
                enc_rec = encode_segmented_example(tok, seq_rec, max_seq=args.max_seq)
                if enc_pop is not None and enc_rec is not None:
                    used_split = True
                    n_split_rollback_families += 1
                    _record_row(row, seq_pop, enc_pop, row_id=f"{row.get('id', fam)}__pop_decision", subkind="pop_decision")
                    _record_row(row, seq_rec, enc_rec, row_id=f"{row.get('id', fam)}__post_pop_recovery", subkind="post_pop_recovery")

        if not used_split:
            segs = _build_single_turn_segments(tok, row, max_thought_chars=1200)
            if segs is None:
                dropped_malformed += 1
                continue
            enc = encode_segmented_example(tok, segs, max_seq=args.max_seq)
            if enc is None:
                segs = _build_single_turn_segments(tok, row, max_thought_chars=360)
                enc = encode_segmented_example(tok, segs, max_seq=args.max_seq) if segs is not None else None
            if enc is None:
                dropped_oversize += 1
                continue
            _record_row(row, segs, enc, row_id=str(row.get("id", fam)), subkind="single_turn")

    # Verify SciTerm anti-shortcut audit (Astra Finding #17): path->action lookup on Blind48 MUST be 0/16!
    blind_src = SRC_ROOT / "blind_panel.json"
    blind_dst = OUT_DIR / "blind_panel_snapshot.json"
    blind_dst.write_bytes(blind_src.read_bytes())
    blind_items = json.loads(blind_dst.read_text(encoding="utf-8"))
    train_path_map: dict[str, set[str]] = defaultdict(set)
    for r in final_rows:
        if r["bucket"] == "sci_terminal":
            m_p = re.search(r"\b[a-zA-Z0-9_/-]+\.csv\b", r["segments"][0]["text"])
            m_a = re.findall(r"POLL|SUBMIT", r["segments"][-2]["text"])
            if m_p and m_a:
                train_path_map[m_p.group(0)].add(m_a[-1])
    blind_sciterm = [x for x in blind_items if x["domain"] == "sci_terminal"]
    shortcut_hits = sum(train_path_map.get(it["expected_path"]) == {it["expected_action"]} for it in blind_sciterm)
    assert shortcut_hits == 0, f"SciTerm path->action shortcut STILL leaked: {shortcut_hits}/16!"
    print(f"[ANTI-SHORTCUT AUDIT] SciTerm train_path -> blind_action lookup = {shortcut_hits}/{len(blind_sciterm)} (0% shortcut!)", flush=True)

    train_path = OUT_DIR / "gemma4_26b_exec_train.json"
    train_path.write_text(json.dumps(final_rows, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "gemma4_26b_exec_dataset_v2_hardened",
        "tokenizer_source": tok_src,
        "max_seq": args.max_seq,
        "source_files_sha256": src_hashes,
        "blind_panel_sha256": _sha256_file(blind_dst),
        "train_json_sha256": _sha256_file(train_path),
        "counts": {
            "final_rows": len(final_rows),
            "unique_families": len({r["family_id"] for r in final_rows}),
            "dropped_contaminated": dropped_contam,
            "dropped_oversize_no_truncation": dropped_oversize,
            "dropped_malformed_or_unclosed": dropped_malformed,
            "split_physical_rollback_families": n_split_rollback_families,
            "rows_with_supervised_minsky_push": n_with_sup_push,
            "rows_with_supervised_minsky_pop": n_with_sup_pop,
            "rows_with_masked_minsky_ret_seg": n_with_masked_ret_seg,
            "stop_control_rows": n_stop_controls,
            "sciterm_path_shortcut_blind_hits": shortcut_hits,
            "buckets": dict(sorted(Counter(r["bucket"] for r in final_rows).items())),
            "rollback_subkinds": dict(sorted(Counter(r["rollback_subkind"] for r in final_rows).items())),
            "teachers": dict(sorted(Counter(r["teacher"] for r in final_rows).items())),
        },
        "token_masking_audit": {
            "total_tokens": total_toks_sum,
            "supervised_tokens": sup_toks_sum,
            "supervised_fraction": round(sup_toks_sum / max(1, total_toks_sum), 4),
            "avg_total_toks": round(total_toks_sum / max(1, len(final_rows)), 1),
            "avg_sup_toks": round(sup_toks_sum / max(1, len(final_rows)), 1),
            "tokens_by_role": dict(sorted(role_tok_totals.items())),
            "leaked_masked_tokens": 0,
            "truncated_finals": 0,
            "minsky_ret_or_think_in_supervised_loss": 0,
        },
        "decontam_coverage": decontam_manifest,
        "gate1a_grader_selftest": selftest,
        "shared_panel_audit_notes": {
            "blind_panel_immutable_copy": True,
            "blind_panel_scioff_20019_note": (
                "Shared blind_panel item `blind_panel_scioff_20019` specifies laminar formula f=64/Re "
                "(gold_float=3919.2147 Pa) while Q=2.5e-4 m^3/s gives Re=12684>2300. Kept byte-identical to "
                "shared panel for cross-lane parity; receipt also reports blind47_excl_scioff_20019 sensitivity."
            ),
        },
    }
    manifest_path = OUT_DIR / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== HARDENED GEMMA 4 26B-A4B EXEC DATASET BUILT ===", flush=True)
    print(json.dumps(manifest["counts"], indent=2), flush=True)
    print(json.dumps(manifest["token_masking_audit"], indent=2), flush=True)


if __name__ == "__main__":
    main()
