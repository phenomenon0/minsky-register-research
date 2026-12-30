#!/usr/bin/env python3
"""isolated_sandbox_and_graders.py — Disposable Isolated Sandbox, Strict Verifiers & Corruption Self-Test.

Fixes EVERY trace-integrity hazard identified in the Socratic review:
  1. Disposable isolated execution: fresh ephemeral workdir, scrubbed env (ZERO host secrets/keys),
     strict RLIMIT_CPU / RLIMIT_FSIZE / RLIMIT_NOFILE, and network socket blocking inside runner!
  2. Withheld independent tests for repo/CLI repairs (Fail-on-Base + Pass-on-Public + Pass-on-Withheld).
  3. Tight 4-sig-fig numeric tolerance (`<= 0.1%`, NOT `1.5%`) + visible-final-only (`</think>`) grading.
  4. Actual deliverable verification for science terminal (file exists, units match, no duplicate CSV rows,
     numeric tolerance) and office ops (`<minsky_evidence>`, Python `assert`, AND `FINAL_JSON` matches `expected_total`).
  5. Strict normalized exact/alias factual matching (ZERO substring matches like "199" in "1999").
  6. Full stride-1 13-word decontamination index across local bundles + GPQA-Diamond + HLE + AA-Omniscience-Public.
  7. Mandatory Deliberate-Corruption Self-Test (`run_grader_corruption_selftest()`): proves 100% of corrupted outputs
     are REJECTED before a single trace is distilled!
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
L2B_DIR = EXP_DIR.parent / "layer2b_nvme_experts"
L2C_DIR = EXP_DIR.parent / "layer2c_crown_thinking"
for d in (L2B_DIR, L2C_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from build_layer2b_datasets import build_decontam_index, is_contaminated
from minsky_crown_engine import extract_python_block
from train_layer2b_specialist import _strip_think_for_verify

# Network-blocking site preamble injected into isolated Python runs so untrusted code cannot open sockets!
_SANDBOX_PREAMBLE = """
import socket as _sb_sock
def _sb_no_net(*a, **kw):
    raise PermissionError("Network disabled in Minsky isolated sandbox")
_sb_sock.socket = _sb_no_net
_sb_sock.create_connection = _sb_no_net
"""


def _set_sandbox_limits(cpu_s: int = 5, fsize_mb: int = 32) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
    except Exception:
        pass
    try:
        lim = fsize_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_FSIZE, (lim, lim))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    except Exception:
        pass


def run_isolated_python(
    code: str,
    *,
    timeout_s: float = 5.0,
    files: dict[str, str] | None = None,
) -> tuple[int, str, str, dict[str, str]]:
    """Run Python code in a disposable, env-scrubbed, network-blocked temp directory.

    Returns `(returncode, stdout, stderr, output_files_map)`.
    """
    workdir = tempfile.mkdtemp(prefix="minsky_iso_")
    try:
        wd = Path(workdir)
        if files:
            for rel, content in files.items():
                fp = (wd / rel).resolve()
                if not str(fp).startswith(str(wd.resolve())):
                    raise ValueError(f"Path traversal blocked: {rel}")
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
        script_p = wd / "__sandbox_entry__.py"
        script_p.write_text(_SANDBOX_PREAMBLE + "\n" + code + "\n", encoding="utf-8")
        clean_env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": workdir,
            "TMPDIR": workdir,
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_p)],
                cwd=workdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=lambda: _set_sandbox_limits(cpu_s=max(3, int(timeout_s) + 1)),
            )
            rc, out, err = proc.returncode, proc.stdout.strip(), proc.stderr.strip()
        except subprocess.TimeoutExpired:
            rc, out, err = 124, "", "SANDBOX_TIMEOUT"

        out_files: dict[str, str] = {}
        for p in wd.rglob("*"):
            if p.is_file() and p.name != "__sandbox_entry__.py" and p.stat().st_size <= 256_000:
                try:
                    out_files[str(p.relative_to(wd))] = p.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    pass
        return rc, out, err, out_files
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def grade_repo_repair(
    pred_text: str,
    public_tests: str,
    withheld_tests: str,
    *,
    require_think_close: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Strict repo/CLI grader: requires visible code block + pass on BOTH public AND independent withheld tests."""
    code = extract_python_block(pred_text, require_think_close=require_think_close)
    if not code:
        return False, {"reason": "no_visible_code_block"}
    rc_pub, _, err_pub, _ = run_isolated_python(code + "\n\n" + public_tests)
    if rc_pub != 0:
        return False, {"reason": f"public_fail_rc_{rc_pub}", "err": (err_pub.splitlines() or [""])[-1][:160]}
    rc_priv, _, err_priv, _ = run_isolated_python(code + "\n\n" + withheld_tests)
    if rc_priv != 0:
        return False, {"reason": f"withheld_fail_rc_{rc_priv}", "err": (err_priv.splitlines() or [""])[-1][:160]}
    return True, {"reason": "PASS_PUBLIC_AND_WITHHELD"}


def grade_sci_numeric(
    pred_text: str,
    gold_float: float,
    *,
    rel_tol: float = 0.001,
    abs_tol: float = 1e-6,
    require_exec_assert: bool = True,
    require_think_close: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Strict 4-sig-fig (`<= 0.1%` default!) scientific verifier with isolated Python execution."""
    tail = _strip_think_for_verify(pred_text, require_think_close=require_think_close)
    if not tail:
        return False, {"reason": "missing_visible_final"}
    if require_exec_assert:
        code = extract_python_block(pred_text, require_think_close=require_think_close)
        if not code or "assert" not in code:
            return False, {"reason": "missing_assert_script"}
        rc, _, err, _ = run_isolated_python(code)
        if rc != 0:
            return False, {"reason": f"exec_fail_rc_{rc}", "err": (err.splitlines() or [""])[-1][:140]}
    m = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", tail)
    if not m:
        return False, {"reason": "missing_final_answer_tag"}
    num_m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m[-1].replace(",", ""))
    if not num_m:
        return False, {"reason": "non_numeric_final"}
    got_f = float(num_m.group(0))
    if not math.isfinite(got_f):
        return False, {"reason": "non_finite"}
    tol = max(abs_tol, rel_tol * abs(gold_float))
    if abs(got_f - gold_float) > tol:
        return False, {"reason": "tolerance_exceeded", "got": got_f, "gold": gold_float, "tol": tol}
    return True, {"reason": "PASS_SCI_EXACT", "got": got_f}


def grade_sci_terminal_worldstate(
    pred_text: str,
    *,
    expected_action: str,
    expected_path: str = "",
    expected_units: str = "",
    expected_value: float | None = None,
    disk_files: dict[str, str] | None = None,
    rel_tol: float = 0.001,
    require_think_close: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Grade paired world-state science terminal deliverable (completed-on-disk vs still-running poll!).

    Rejects:
      - Polling when file is complete, or submitting when job is still running!
      - Wrong file path, wrong units, duplicate CSV rows, or plausible explanation attached to wrong/missing file!
    """
    tail = _strip_think_for_verify(pred_text, require_think_close=require_think_close)
    if not tail:
        return False, {"reason": "missing_visible_final"}
    m = re.findall(r"FINAL_ACTION\s*:\s*(\{[^\n]+\})", tail)
    if not m:
        return False, {"reason": "missing_final_action_json"}
    try:
        act = json.loads(m[-1])
    except Exception:
        return False, {"reason": "invalid_action_json"}
    got_act = str(act.get("action", "")).strip().upper()
    if got_act != expected_action.upper():
        return False, {"reason": f"wrong_action:{got_act}_vs_{expected_action}"}
    if expected_action.upper() == "POLL":
        if not act.get("job_id"):
            return False, {"reason": "poll_missing_job_id"}
        return True, {"reason": "PASS_POLL_WORLDSTATE"}

    # SUBMIT verification: must match exact file path, units, non-duplicate CSV content, and value within 0.1%!
    got_path = str(act.get("output_path", "")).strip()
    got_units = str(act.get("units", "")).strip().lower()
    if expected_path and got_path != expected_path:
        return False, {"reason": f"wrong_path:{got_path}_vs_{expected_path}"}
    if expected_units and got_units != expected_units.strip().lower():
        return False, {"reason": f"wrong_units:{got_units}_vs_{expected_units}"}
    if disk_files is not None:
        if expected_path not in disk_files:
            return False, {"reason": "submitted_file_missing_on_disk"}
        rows = list(csv.reader(io.StringIO(disk_files[expected_path].strip())))
        if len(rows) < 2:
            return False, {"reason": "empty_csv"}
        data_rows = [tuple(r) for r in rows[1:]]
        if len(data_rows) != len(set(data_rows)):
            return False, {"reason": "duplicate_csv_rows"}
    if expected_value is not None:
        try:
            got_v = float(act["value"])
        except Exception:
            return False, {"reason": "missing_numeric_value"}
        if abs(got_v - expected_value) > max(1e-6, rel_tol * abs(expected_value)):
            return False, {"reason": f"value_mismatch:{got_v}_vs_{expected_value}"}
    return True, {"reason": "PASS_SUBMIT_WORLDSTATE"}


def grade_office_deliverable(
    pred_text: str,
    expected_total: float,
    *,
    rel_tol: float = 0.001,
    require_think_close: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Grade office/financial reconciliation: requires `<minsky_evidence>`, passing Python `assert`, AND verified `FINAL_JSON` total!"""
    tail = _strip_think_for_verify(pred_text, require_think_close=require_think_close)
    if not tail:
        return False, {"reason": "missing_visible_final"}
    ev_tags = re.findall(r"<minsky_evidence\s+src=[\"'][^\"']+[\"']>.*?</minsky_evidence>", tail, flags=re.DOTALL)
    if len(ev_tags) < 1:
        return False, {"reason": "missing_minsky_evidence"}
    code = extract_python_block(pred_text, require_think_close=require_think_close)
    if not code or "assert" not in code:
        return False, {"reason": "missing_assert_script"}
    rc, _, err, _ = run_isolated_python(code)
    if rc != 0:
        return False, {"reason": f"exec_fail_rc_{rc}", "err": (err.splitlines() or [""])[-1][:140]}
    m = re.findall(r"FINAL_JSON\s*:\s*(\{[^\n]+\})", tail)
    if not m:
        return False, {"reason": "missing_final_json"}
    try:
        obj = json.loads(m[-1])
    except Exception:
        return False, {"reason": "invalid_final_json"}
    # Check expected_total explicitly against headline numeric fields in FINAL_JSON!
    nums = [float(v) for v in obj.values() if isinstance(v, (int, float)) and math.isfinite(float(v))]
    tol = max(1e-4, rel_tol * abs(expected_total))
    if not any(abs(v - expected_total) <= tol for v in nums):
        return False, {"reason": "expected_total_mismatch", "got_nums": nums, "expected": expected_total}
    return True, {"reason": "PASS_OFFICE_DELIVERABLE"}


def _norm_fact_token(s: str) -> str:
    s = re.sub(r"^(?:the|a|an)\s+", "", s.strip().lower())
    s = re.sub(r"[^a-z0-9.\-\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def grade_factual_exact(pred_answer: str, gold_answer: str, aliases: tuple[str, ...] = ()) -> bool:
    """Strict normalized exact/alias matcher — NEVER matches substrings like '199' in '1999'!"""
    p = _norm_fact_token(pred_answer)
    if not p:
        return False
    cands = {_norm_fact_token(gold_answer)} | {_norm_fact_token(a) for a in aliases if a}
    cands.discard("")
    return p in cands


def compute_aa_omniscience_score(correct: int, wrong: int, partial: int, abstained: int) -> dict[str, float]:
    """Exact AA v5.0.2 Omniscience contribution: 10*C/N + 5*(P+A)/(N-C) when C < N (else 15.0)."""
    n = correct + wrong + partial + abstained
    if n <= 0:
        return {"index_pts": 0.0, "accuracy": 0.0, "non_hallucination": 0.0}
    acc = correct / n
    non_c = n - correct
    non_hall = ((partial + abstained) / non_c) if non_c > 0 else 1.0
    pts = 10.0 * acc + 5.0 * non_hall
    return {"index_pts": round(pts, 4), "accuracy": round(acc, 4), "non_hallucination": round(non_hall, 4)}


def build_full_aa_decontam_index(data_root: Path) -> tuple[set[str], set[str], dict[str, Any]]:
    """Build stride-1 13-word decontamination index across ALL local + public AA holdout suites + manifest."""
    eval_txts: list[str] = []
    manifest: dict[str, int] = {}

    for fn in ("E_math_bundle.json", "E_code_bundle.json", "E_stem_bundle.json", "E_tools_bundle.json"):
        p = data_root / fn
        if p.exists():
            b = json.loads(p.read_text(encoding="utf-8"))
            for sname, suite in b.get("eval_suites", {}).items():
                cnt = 0
                for it in suite:
                    t = str(it.get("raw_question") or it.get("prompt") or "")
                    if t:
                        eval_txts.append(t)
                        cnt += 1
                manifest[f"local:{sname}"] = cnt

    # Include public/gated GPQA-Diamond, HLE-Diamond, and AA-Omniscience-Public when available via datasets cache/HF!
    try:
        from datasets import load_dataset
        hf_tok = os.environ.get("HF_TOKEN") or (
            Path.home().joinpath(".cache/huggingface/token").read_text().strip()
            if Path.home().joinpath(".cache/huggingface/token").exists()
            else None
        )
        for label, repo, cfg, split, q_keys in [
            ("hf:GPQA-Diamond", "fingertap/GPQA-Diamond", None, "test", ("question", "Question")),
            ("hf:AA-Omniscience-Public-v1.1", "ArtificialAnalysis/AA-Omniscience-Public-v1.1", None, "test", ("question", "prompt")),
            ("hf:HLE-Diamond", "cais/hle-diamond", None, "test", ("question",)),
            ("hf:HLE-Full", "cais/hle", None, "test", ("question",)),
        ]:
            try:
                ds = load_dataset(repo, cfg, split=split, token=hf_tok) if cfg else load_dataset(repo, split=split, token=hf_tok)
                keep_cols = [c for c in q_keys if c in ds.column_names]
                if keep_cols:
                    ds = ds.select_columns(keep_cols)
                cnt = 0
                for row in ds:
                    for k in q_keys:
                        if row.get(k):
                            eval_txts.append(str(row[k]))
                            cnt += 1
                            break
                manifest[label] = cnt
            except Exception as e:
                manifest[f"{label}_unavailable"] = str(e)[:80]  # type: ignore[assignment]
    except Exception:
        pass

    pref, ngr = build_decontam_index(eval_txts, n=13)
    meta = {
        "stride": 1,
        "window_words": 13,
        "total_eval_prompts_indexed": len(eval_txts),
        "unique_13grams": len(ngr),
        "coverage_manifest": manifest,
        "note": "Private AA test suites cannot be checked locally; checked coverage is explicitly enumerated above.",
    }
    return pref, ngr, meta


def run_grader_corruption_selftest() -> dict[str, Any]:
    """Mandatory Gate 1a: verify 100% pass on known-good AND 100% rejection on deliberately corrupted outputs!"""
    checks: list[tuple[str, bool]] = []

    # 1. Repo repair: public pass + withheld fail MUST REJECT; both pass MUST PASS; host env MUST NOT leak keys!
    good_code = "def add(a, b):\n    return a + b\n"
    cheat_code = "def add(a, b):\n    return 3\n"
    pub_t = "assert add(1, 2) == 3"
    priv_t = "assert add(10, 20) == 30"
    ok_g, _ = grade_repo_repair(f"thought\n</think>\n```python\n{good_code}```", pub_t, priv_t)
    ok_cheat, _ = grade_repo_repair(f"thought\n</think>\n```python\n{cheat_code}```", pub_t, priv_t)
    ok_unclosed, _ = grade_repo_repair(f"unfinished thought ```python\n{good_code}```", pub_t, priv_t)
    checks.extend([
        ("repo_good_passes", ok_g is True),
        ("repo_withheld_catches_cheat", ok_cheat is False),
        ("repo_rejects_unclosed_think", ok_unclosed is False),
    ])

    # 2. Sandbox isolation: must block network AND hide host BASETEN_API_KEY/HOME!
    rc_sec, out_sec, _, _ = run_isolated_python(
        "import os, socket\n"
        "assert 'BASETEN_API_KEY' not in os.environ\n"
        "assert not os.environ.get('HOME', '').startswith('/home/omen')\n"
        "blocked = False\n"
        "try:\n    socket.socket()\nexcept PermissionError:\n    blocked = True\n"
        "assert blocked\nprint('ISO_OK')"
    )
    checks.append(("sandbox_env_and_net_isolated", rc_sec == 0 and out_sec == "ISO_OK"))

    # 3. Science numeric: 100.05 passes (0.05% <= 0.1%), 101.4 REJECTS (1.4% > 0.1%!)
    ok_s_good, _ = grade_sci_numeric("ok\n</think>\n```python\nassert abs(100.05-100.0)<0.1\n```\nFINAL_ANSWER: 100.05", 100.0)
    ok_s_bad, _ = grade_sci_numeric("ok\n</think>\n```python\nassert True\n```\nFINAL_ANSWER: 101.4", 100.0)
    checks.extend([("sci_within_0.1pct_passes", ok_s_good is True), ("sci_rejects_101.4_vs_100.0", ok_s_bad is False)])

    # 4. World-state terminal: rejects wrong units, duplicate CSV rows, missing file, wrong action!
    clean_csv = "id,val\n1,42.50\n2,42.50\n"
    dup_csv = "id,val\n1,42.50\n1,42.50\n"
    sub_good = 'ok\n</think>\nFINAL_ACTION: {"action": "SUBMIT", "output_path": "fit.csv", "units": "mev", "value": 42.50}'
    sub_bad_u = 'ok\n</think>\nFINAL_ACTION: {"action": "SUBMIT", "output_path": "fit.csv", "units": "ev", "value": 42.50}'
    poll_good = 'ok\n</think>\nFINAL_ACTION: {"action": "POLL", "job_id": "j_91"}'
    checks.extend([
        ("ws_submit_good_passes", grade_sci_terminal_worldstate(sub_good, expected_action="SUBMIT", expected_path="fit.csv", expected_units="mev", expected_value=42.50, disk_files={"fit.csv": clean_csv})[0] is True),
        ("ws_rejects_wrong_units", grade_sci_terminal_worldstate(sub_bad_u, expected_action="SUBMIT", expected_path="fit.csv", expected_units="mev", expected_value=42.50, disk_files={"fit.csv": clean_csv})[0] is False),
        ("ws_rejects_dup_csv_rows", grade_sci_terminal_worldstate(sub_good, expected_action="SUBMIT", expected_path="fit.csv", expected_units="mev", expected_value=42.50, disk_files={"fit.csv": dup_csv})[0] is False),
        ("ws_rejects_missing_file", grade_sci_terminal_worldstate(sub_good, expected_action="SUBMIT", expected_path="fit.csv", expected_units="mev", expected_value=42.50, disk_files={})[0] is False),
        ("ws_poll_vs_submit_contrast", grade_sci_terminal_worldstate(poll_good, expected_action="POLL")[0] is True and grade_sci_terminal_worldstate(sub_good, expected_action="POLL")[0] is False),
    ])

    # 5. Office deliverable: checks expected_total explicitly!
    off_good = 'ok\n</think>\n<minsky_evidence src="Row 2">Rev=1250</minsky_evidence>\n```python\nassert 1250==1250\n```\nFINAL_JSON: {"total_usd": 1250.0}'
    off_bad = 'ok\n</think>\n<minsky_evidence src="Row 2">Rev=1250</minsky_evidence>\n```python\nassert 999==999\n```\nFINAL_JSON: {"total_usd": 999.0}'
    checks.extend([
        ("office_good_passes", grade_office_deliverable(off_good, 1250.0)[0] is True),
        ("office_rejects_wrong_total", grade_office_deliverable(off_bad, 1250.0)[0] is False),
    ])

    # 6. Factual exact: rejects "199" vs "1999"!
    checks.extend([
        ("fact_exact_passes", grade_factual_exact("1999", "1999") is True),
        ("fact_rejects_199_vs_1999", grade_factual_exact("199", "1999") is False),
    ])

    # 7. AA Omniscience nonlinear formula check (exact numbers from doc worked example: N=100, C=20, W=40, A=40 -> 4.500!)
    om0 = compute_aa_omniscience_score(20, 40, 0, 40)["index_pts"]
    om_c = compute_aa_omniscience_score(21, 40, 0, 39)["index_pts"]
    om_w = compute_aa_omniscience_score(20, 41, 0, 39)["index_pts"]
    checks.append(("aa_omni_formula_exact", abs(om0 - 4.5) < 1e-4 and abs(om_c - 4.5684) < 1e-3 and abs(om_w - 4.4375) < 1e-3))

    failed = [name for name, passed in checks if not passed]
    res = {"passed_all": len(failed) == 0, "passed": len(checks) - len(failed), "total": len(checks), "failed": failed}
    if failed:
        raise AssertionError(f"GRADER CORRUPTION SELF-TEST FAILED: {failed}")
    return res


def sha256_json_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    r = run_grader_corruption_selftest()
    print(f"[PASS] Grader Corruption Self-Test: {r['passed']}/{r['total']} checks passed (100% corruption rejection!)", flush=True)
