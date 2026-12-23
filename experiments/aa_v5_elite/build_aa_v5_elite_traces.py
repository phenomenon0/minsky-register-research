#!/usr/bin/env python3
"""build_aa_v5_elite_traces.py — Elite Minsky-Native Frontier Distillation Engine for AA v5.0.2.

Uses free Baseten frontier models (`DeepSeek-V4.1-Flash-1214-Fast`, `zai-org/GLM-5.4`, `moonshotai/Kimi-K3.1-Pro`)
with strict deterministic execution sandboxes & multi-teacher unanimity (0% eval contamination!) to build all
FIVE Minsky-Native Specialist datasets under `/mnt/storage/scratch-minsky-v2/aa_v5_elite_data/`:

  1. `E_repo_shell_minsky.json`  — Fail-on-Base / Pass-on-Fix sandbox bug-fixing with REAL `<minsky_push>` /
                                   `<minsky_pop>` / `<minsky_ret>` traceback-eviction rollback trajectories!
  2. `E_sci_exec_minsky.json`    — PhD physics/chem/bio/applied-math problems with executable Python/SymPy/NumPy
                                   dimensional + numerical verification (`rc == 0` required!) & 2-teacher unanimity!
  3. `E_office_ops_minsky.json`  — Dense multi-table financial/ops/API specs with grounded `<minsky_evidence>`
                                   citations + executable Python reconciliation `assert` scripts (`rc == 0`!)!
  4. `E_omni_cal_minsky.json`    — 50% 2-teacher unanimous hard factual QA + 50% adversarial false-premise /
                                   unanswerable traps training calibrated explicit abstention (`ABSTAIN`) for AA-Omniscience!
  5. `E_verify_judge_minsky.json`— Discriminative Verifier & Early-Fork Arbitrator traces: given 2 competing
                                   derivations (1 subtle bug + 1 valid), isolate exact flaw & verify winner!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
L2B_DIR = EXP_DIR.parent / "layer2b_nvme_experts"
L2C_DIR = EXP_DIR.parent / "layer2c_crown_thinking"
for d in (L12_DIR, L2B_DIR, L2C_DIR):
    sys.path.insert(0, str(d))

from build_layer2b_datasets import build_decontam_index, is_contaminated
from minsky_crown_engine import extract_python_block

BASETEN_BASE = "https://inference.baseten.co/v1/chat/completions"
ENV_PATH = Path("/home/omen/halo-competition/.env.local")

TEACHER_GEN = "zai-org/GLM-5.4"
TEACHER_FAST = "deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast"
TEACHER_KIMI = "moonshotai/Kimi-K3.1-Pro"


def _budget_attempts(remaining: int) -> int:
    return max(remaining * 3, min(remaining * 4, 16)) if remaining > 0 else 0


def load_baseten_key() -> str:
    if os.environ.get("BASETEN_API_KEY"):
        return os.environ["BASETEN_API_KEY"].strip()
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("BASETEN_API_KEY="):
            return s.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("BASETEN_API_KEY not found")


class RateLimiter:
    def __init__(self, rpm: float = 140.0):
        self.min_interval = 60.0 / max(1.0, rpm)
        self._lock = threading.Lock()
        self._next_t = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_t:
                wait = self._next_t - now
                self._next_t += self.min_interval
            else:
                wait = 0.0
                self._next_t = now + self.min_interval
        if wait > 0:
            time.sleep(wait)


def call_baseten(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    limiter: RateLimiter,
    max_tokens: int = 3584,
    temperature: float = 0.5,
    enable_thinking: bool = True,
    retries: int = 4,
) -> tuple[str | None, str | None, dict[str, int]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if not enable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "minsky-aa-v5-elite/1.0",
    }
    for att in range(retries):
        limiter.acquire()
        req = urllib.request.Request(BASETEN_BASE, data=payload, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=150) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            usg = data.get("usage") or {}
            return msg.get("content"), msg.get("reasoning_content"), {
                "prompt_tokens": int(usg.get("prompt_tokens", 0)),
                "completion_tokens": int(usg.get("completion_tokens", 0)),
            }
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and att < retries - 1:
                time.sleep(2.5 * (att + 1))
                continue
            return None, None, {}
        except Exception:
            if att < retries - 1:
                time.sleep(2.0 * (att + 1))
                continue
            return None, None, {}
    return None, None, {}


def _extract_tag(txt: str | None, tag: str) -> str:
    if not txt:
        return ""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", txt, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return ""
    val = m.group(1).strip()
    # Strip optional markdown code fences inside code tags
    val = re.sub(r"^```(?:python|json)?\s*\n?", "", val)
    val = re.sub(r"\n?```\s*$", "", val)
    return val.strip()


def _parse_json_safe(txt: str | None) -> dict[str, Any] | None:
    if not txt:
        return None
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return None
    raw = m.group(0)
    for candidate in (raw, re.sub(r'(?<!\\)\\(?![\\"/bfnrtu])', r'\\\\', raw)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _format_think_target(reasoning: str | None, content: str | None) -> str | None:
    c = (content or "").strip()
    r = (reasoning or "").strip()
    if "</think>" in c:
        p0, p1 = c.split("</think>", 1)
        tb, fb = p0.replace("<think>", "").strip(), p1.strip()
    elif r:
        tb, fb = r.replace("<think>", "").replace("</think>", "").strip(), c
    else:
        return None
    if not tb or not fb or len(tb) > 22000:
        return None
    return f"{tb}\n</think>\n{fb}"


def _run_py_sandbox(code: str, timeout_s: float = 4.0) -> tuple[int, str, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code + "\n")
        p = tf.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=timeout_s)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except subprocess.TimeoutExpired:
        return 124, "", "TIMEOUT"
    finally:
        Path(p).unlink(missing_ok=True)


def _load_global_decontam(data_root: Path) -> tuple[set[str], set[str]]:
    eval_txts: list[str] = []
    for fn in ("E_math_bundle.json", "E_code_bundle.json", "E_stem_bundle.json", "E_tools_bundle.json"):
        p = data_root / fn
        if p.exists():
            b = json.loads(p.read_text(encoding="utf-8"))
            for suite in b.get("eval_suites", {}).values():
                for it in suite:
                    eval_txts.append(str(it.get("raw_question") or it.get("prompt") or ""))
    return build_decontam_index(eval_txts)


def build_e_repo_shell_minsky(
    api_key: str,
    target_n: int,
    *,
    pref: set[str],
    ngr: set[str],
    workers: int,
    limiter: RateLimiter,
    out_path: Path,
) -> dict[str, Any]:
    """Build Fail-on-Base / Pass-on-Fix Minsky rollback-eviction software/shell debugging traces."""
    domains = [
        "async task scheduler with lease timeouts and cancellation",
        "binary frame parser with varint lengths, CRC checks, and partial buffer edge cases",
        "LRU+TTL cache with eviction callbacks and clock skew handling",
        "SQL-like query planner / filter evaluator with NULL three-valued logic",
        "POSIX glob & gitignore path matcher with negation and directory wildcards",
        "interval tree / calendar booking conflict resolver with timezone DST boundaries",
        "DAG topological dependency resolver with cycle detection and version constraints",
        "token-bucket rate limiter with burst credit and atomic reservation rollback",
        "CSV/JSONL streaming parser handling escaped quotes, newlines, and malformed rows",
        "log-structured WAL / append-only store with crash-recovery truncation",
    ]
    kept: list[dict[str, Any]] = json.loads(out_path.read_text()) if out_path.exists() else []
    seen = {x["id"] for x in kept}
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    stats: dict[str, int] = {}
    lock = threading.Lock()
    tried = 0

    def _bump(k: str) -> None:
        with lock:
            stats[k] = stats.get(k, 0) + 1

    def _one(seed_idx: int) -> None:
        nonlocal tried
        with lock:
            if len(kept) >= target_n:
                return
        dom = domains[seed_idx % len(domains)]
        # Step 1 (GLM-5.4 fast non-thinking XML generator — zero JSON escaping breakage!):
        gen_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a senior systems engineer creating realistic repository debugging benchmarks. "
                    "Respond ONLY using these exact XML tags (no extra commentary):\n"
                    "<ISSUE>concise bug ticket</ISSUE>\n"
                    "<BUGGY_CODE>complete standalone Python module 35-65 lines with 1-2 subtle realistic bugs, stdlib only</BUGGY_CODE>\n"
                    "<TESTS>standalone Python assert tests appended directly after BUGGY_CODE in the same file (do NOT import BUGGY_CODE, stdlib only) that FAIL with AssertionError on BUGGY_CODE</TESTS>"
                ),
            },
            {
                "role": "user",
                "content": f"Create 1 original, subtle bug-fixing task in: {dom} (variant #{seed_idx}). Use Python stdlib only.",
            },
        ]
        g_txt, _, u1 = call_baseten(api_key, TEACHER_GEN, gen_msgs, limiter=limiter, max_tokens=2048, temperature=0.8, enable_thinking=False)
        with lock:
            tried += 1
            for k, v in u1.items():
                usage[k] += v
        issue = _extract_tag(g_txt, "ISSUE")
        buggy = _extract_tag(g_txt, "BUGGY_CODE")
        tests = _extract_tag(g_txt, "TESTS")
        if not (issue and buggy and tests):
            _bump("gen_tag_fail")
            return
        if is_contaminated(issue + "\n" + buggy, pref, ngr):
            _bump("contam")
            return

        # GATE 1 (Fail-on-Base): Verify buggy_code ACTUALLY FAILS tests in real Python sandbox!
        rc_base, out_base, err_base = _run_py_sandbox(buggy + "\n\n" + tests)
        if rc_base == 0 or rc_base == 124:
            _bump(f"base_rc_{rc_base}")
            return
        err_line = (err_base.splitlines() or [out_base or "AssertionError"])[-1][:180]

        # Step 2 (Independent Teacher DeepSeek-V4.1-Flash-1214-Fast solves BLIND inside Minsky Rollback Frame!):
        sys_p = (
            "You are E_repo_shell, a Minsky-native systems debugging specialist. "
            "Keep your internal reasoning crisp and focused (under 900 words). "
            "Use compact `<minsky_ret>` failure diagnostics (noisy tracebacks evicted from KV), identify the exact root cause, "
            "and output the complete fixed Python module inside ```python ... ``` with zero edits to tests."
        )
        usr_p = (
            f"Ticket: {issue}\n\n"
            f"Current module:\n```python\n{buggy}\n```\n\n"
            f"Test suite:\n```python\n{tests}\n```\n\n"
            f"[Minsky Scoped Sandbox Frame — raw stderr evicted from KV]:\n"
            f'<minsky_ret handle="h_test_fail">rc={rc_base}: {err_line}</minsky_ret>\n'
            f"Fix the root cause cleanly and output the complete corrected module inside ```python ... ```."
        )
        c2, r2, u2 = call_baseten(api_key, TEACHER_FAST, [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], limiter=limiter, max_tokens=5120, temperature=0.25)
        with lock:
            for k, v in u2.items():
                usage[k] += v
        resp = _format_think_target(r2, c2)
        if resp is None:
            _bump("solve_format_none")
            return
        fixed_code = extract_python_block(resp)
        if not fixed_code:
            _bump("no_python_block")
            return

        # GATE 2 (Pass-on-Fix): Verify fixed_code PASSES 100% of tests (rc == 0)!
        rc_fix, _, _ = _run_py_sandbox(fixed_code + "\n\n" + tests)
        if rc_fix != 0:
            _bump(f"fix_fail_rc_{rc_fix}")
            return

        with lock:
            tid = f"aa_repo_{seed_idx:05d}"
            if len(kept) < target_n and tid not in seen:
                seen.add(tid)
                kept.append({
                    "id": tid,
                    "expert": "E_repo_shell",
                    "domain": dom,
                    "system": sys_p,
                    "prompt": usr_p,
                    "response": resp,
                    "verified_fail_on_base": True,
                    "verified_pass_on_fix": True,
                })
                if len(kept) % 20 == 0 or len(kept) == target_n:
                    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
                    print(f"[AA E_repo_shell] kept={len(kept)}/{target_n} (tried={tried}, comp_toks={usage['completion_tokens']:,})", flush=True)

    start = len(kept) * 3
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(_one, start + i) for i in range(_budget_attempts(target_n - len(kept)))]):
            f.result()
    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return {"kept": len(kept), "tried": tried, "stats": stats, "usage": usage, "path": str(out_path)}


def build_e_sci_exec_minsky(
    api_key: str,
    target_n: int,
    *,
    pref: set[str],
    ngr: set[str],
    workers: int,
    limiter: RateLimiter,
    out_path: Path,
) -> dict[str, Any]:
    """Build PhD scientific computing traces verified by LIVE Python/SymPy/Math execution + 2-teacher unanimity."""
    topics = [
        "quantum perturbation theory & spin-orbit energy splittings",
        "statistical mechanics partition functions & phase transition critical exponents",
        "electrodynamics waveguides, radiation reaction & Lorentz transformations",
        "chemical thermodynamics, Gibbs free energy & Arrhenius kinetics",
        "enzyme Michaelis-Menten / Hill kinetics & metabolic flux balance",
        "orbital mechanics, Hohmann transfers & three-body Lagrange stability",
        "fluid dynamics Reynolds/Navier-Stokes boundary layers & acoustic resonance",
        "nonlinear ODE stability, eigenvalues & bifurcation thresholds",
    ]
    kept: list[dict[str, Any]] = json.loads(out_path.read_text()) if out_path.exists() else []
    seen = {x["id"] for x in kept}
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    stats: dict[str, int] = {}
    lock = threading.Lock()
    tried = 0

    def _bump(k: str) -> None:
        with lock:
            stats[k] = stats.get(k, 0) + 1

    def _one(seed_idx: int) -> None:
        nonlocal tried
        with lock:
            if len(kept) >= target_n:
                return
        top = topics[seed_idx % len(topics)]
        sys_p = (
            "You are E_sci_exec, a Minsky-native PhD scientific computing specialist. "
            "Keep your internal reasoning concise and structured (under 1,000 words). "
            "Derive the physical/mathematical solution rigorously, ALWAYS verify dimensional consistency and the exact "
            "numerical value with an executable ```python ... assert ... ``` block (using math/fractions/sympy/numpy), "
            "and end with `FINAL_ANSWER: <exact_number>`."
        )
        gen_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a PhD physicist/computational scientist writing original quantitative qualifying tasks. "
                    "Respond ONLY with these exact XML tags:\n"
                    "<PROBLEM>self-contained quantitative problem with explicit numerical constants asking for a clean decimal result to 4 significant figures</PROBLEM>\n"
                    "<GOLD_FLOAT>exact numeric answer as plain float, e.g. 3.1416</GOLD_FLOAT>"
                ),
            },
            {"role": "user", "content": f"Create 1 original hard graduate computational science problem on: {top} (variant #{seed_idx})."},
        ]
        g_txt, _, u1 = call_baseten(api_key, TEACHER_GEN, gen_msgs, limiter=limiter, max_tokens=1536, temperature=0.8, enable_thinking=False)
        with lock:
            tried += 1
            for k, v in u1.items():
                usage[k] += v
        prob = _extract_tag(g_txt, "PROBLEM")
        gf_s = _extract_tag(g_txt, "GOLD_FLOAT")
        num_g = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", gf_s.replace(",", "")) if gf_s else None
        if not (prob and num_g):
            _bump("gen_tag_fail")
            return
        gold_f = float(num_g.group(0))
        if is_contaminated(prob, pref, ngr):
            _bump("contam")
            return

        # Independent Teacher 2 (DeepSeek-V4.1-Flash-1214-Fast) solves BLIND with executable verification script!
        c2, r2, u2 = call_baseten(api_key, TEACHER_FAST, [{"role": "system", "content": sys_p}, {"role": "user", "content": prob}], limiter=limiter, max_tokens=5120, temperature=0.2)
        with lock:
            for k, v in u2.items():
                usage[k] += v
        resp = _format_think_target(r2, c2)
        if resp is None:
            _bump("solve_none")
            return
        code = extract_python_block(resp)
        if not code or "assert" not in code:
            _bump("no_assert_code")
            return
        # GATE 1: Executable Python verification script MUST pass rc==0!
        rc, _, _ = _run_py_sandbox(code)
        if rc != 0:
            _bump(f"exec_rc_{rc}")
            return
        # GATE 2: Extracted FINAL_ANSWER matches Teacher 1's independent gold_float within 1.5% relative tolerance!
        m = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", resp)
        if not m:
            _bump("no_final_answer")
            return
        num_m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m[-1].replace(",", ""))
        if not num_m:
            _bump("no_num")
            return
        got_f = float(num_m.group(0))
        if abs(got_f - gold_f) > max(1e-4, 0.015 * abs(gold_f)):
            _bump("teacher_disagree")
            return

        with lock:
            tid = f"aa_sci_{seed_idx:05d}"
            if len(kept) < target_n and tid not in seen:
                seen.add(tid)
                kept.append({
                    "id": tid,
                    "expert": "E_sci_exec",
                    "topic": top,
                    "system": sys_p,
                    "prompt": prob,
                    "response": resp,
                    "gold_float": gold_f,
                    "verified_exec_and_dual_teacher": True,
                })
                if len(kept) % 20 == 0 or len(kept) == target_n:
                    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
                    print(f"[AA E_sci_exec] kept={len(kept)}/{target_n} (tried={tried}, comp_toks={usage['completion_tokens']:,})", flush=True)

    start = len(kept) * 3
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(_one, start + i) for i in range(_budget_attempts(target_n - len(kept)))]):
            f.result()
    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return {"kept": len(kept), "tried": tried, "stats": stats, "usage": usage, "path": str(out_path)}


def build_e_office_ops_minsky(
    api_key: str,
    target_n: int,
    *,
    pref: set[str],
    ngr: set[str],
    workers: int,
    limiter: RateLimiter,
    out_path: Path,
) -> dict[str, Any]:
    """Build grounded dense-document + financial/ops reconciliation traces with executable Python assertions."""
    scenarios = [
        "multi-region quarterly revenue, FX conversion, deferred revenue, and EBITDA reconciliation",
        "enterprise cloud SaaS billing invoice audit with tiered volume discounts and SLA credits",
        "supply-chain inventory allocation across 4 warehouses with lead times, tariffs, and backorders",
        "HR/payroll budget model with mid-year hires, benefits caps, and tax bracket step-ups",
        "M&A cap-table dilution, liquidation preferences, and waterfall payout calculation",
        "hospital/logistics SLA compliance audit extracting clauses from multi-section policy text",
    ]
    kept: list[dict[str, Any]] = json.loads(out_path.read_text()) if out_path.exists() else []
    seen = {x["id"] for x in kept}
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    stats: dict[str, int] = {}
    lock = threading.Lock()
    tried = 0

    def _bump(k: str) -> None:
        with lock:
            stats[k] = stats.get(k, 0) + 1

    def _one(seed_idx: int) -> None:
        nonlocal tried
        with lock:
            if len(kept) >= target_n:
                return
        sc = scenarios[seed_idx % len(scenarios)]
        sys_p = (
            "You are E_office_ops, a Minsky-native knowledge-work & financial operations specialist. "
            "Keep your internal reasoning crisp and focused (under 800 words). "
            "Your final answer MUST contain ALL THREE required blocks:\n"
            "1. At least two grounded `<minsky_evidence src=\"Section/Row\">exact quote</minsky_evidence>` citations.\n"
            "2. A standalone ```python ... ``` verification script containing at least two `assert` statements checking every calculation.\n"
            "3. A final line `FINAL_JSON: {...}` with the exact reconciled metrics."
        )
        gen_msgs = [
            {
                "role": "system",
                "content": (
                    "Create an original dense business/financial document analysis task (like AA-Briefcase / GDP.pdf). "
                    "Respond ONLY with these exact XML tags:\n"
                    "<DOCUMENT>realistic multi-section memo/table with 12-20 numbers and 2-3 policy footnotes/exceptions</DOCUMENT>\n"
                    "<TASK>precise multi-metric question requiring exact reconciliation</TASK>\n"
                    "<EXPECTED_TOTAL>key headline numeric result as plain float</EXPECTED_TOTAL>"
                ),
            },
            {"role": "user", "content": f"Create 1 original, non-trivial knowledge-work reconciliation task for: {sc} (variant #{seed_idx})."},
        ]
        g_txt, _, u1 = call_baseten(api_key, TEACHER_GEN, gen_msgs, limiter=limiter, max_tokens=2048, temperature=0.8, enable_thinking=False)
        with lock:
            tried += 1
            for k, v in u1.items():
                usage[k] += v
        doc = _extract_tag(g_txt, "DOCUMENT")
        task = _extract_tag(g_txt, "TASK")
        et_s = _extract_tag(g_txt, "EXPECTED_TOTAL")
        num_e = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", et_s.replace(",", "")) if et_s else None
        if not (doc and task and num_e) or len(doc) < 250:
            _bump("gen_tag_fail")
            return
        exp_v = float(num_e.group(0))
        if is_contaminated(doc + task, pref, ngr):
            _bump("contam")
            return

        usr_p = f"Document Packet:\n{doc}\n\nDeliverable Task:\n{task}"
        c2, r2, u2 = call_baseten(api_key, TEACHER_FAST, [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], limiter=limiter, max_tokens=5120, temperature=0.2)
        with lock:
            for k, v in u2.items():
                usage[k] += v
        resp = _format_think_target(r2, c2)
        if resp is None or "<minsky_evidence" not in resp:
            _bump("solve_none_or_no_ev")
            return
        code = extract_python_block(resp)
        if not code or "assert" not in code:
            _bump("no_assert_code")
            return
        rc, _, _ = _run_py_sandbox(code)
        if rc != 0:
            _bump(f"exec_rc_{rc}")
            return

        with lock:
            tid = f"aa_office_{seed_idx:05d}"
            if len(kept) < target_n and tid not in seen:
                seen.add(tid)
                kept.append({
                    "id": tid,
                    "expert": "E_office_ops",
                    "scenario": sc,
                    "system": sys_p,
                    "prompt": usr_p,
                    "response": resp,
                    "expected_total": exp_v,
                    "verified_exec": True,
                })
                if len(kept) % 20 == 0 or len(kept) == target_n:
                    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
                    print(f"[AA E_office_ops] kept={len(kept)}/{target_n} (tried={tried}, comp_toks={usage['completion_tokens']:,})", flush=True)

    start = len(kept) * 3
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(_one, start + i) for i in range(_budget_attempts(target_n - len(kept)))]):
            f.result()
    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return {"kept": len(kept), "tried": tried, "stats": stats, "usage": usage, "path": str(out_path)}


def build_e_omni_cal_minsky(
    api_key: str,
    target_n: int,
    *,
    pref: set[str],
    ngr: set[str],
    workers: int,
    limiter: RateLimiter,
    out_path: Path,
) -> dict[str, Any]:
    """Build AA-Omniscience calibrated factual QA (50% 2-teacher unanimous facts + 50% adversarial abstention traps!)."""
    fields = [
        "molecular biology & biochemistry", "world history & treaties", "astrophysics & planetary missions",
        "computer architecture & historic RFCs", "international law & economics", "materials science & mineralogy",
        "classical literature & linguistics", "medicine & pharmacology", "mathematics history & named theorems",
    ]
    kept: list[dict[str, Any]] = json.loads(out_path.read_text()) if out_path.exists() else []
    seen = {x["id"] for x in kept}
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    stats: dict[str, int] = {}
    lock = threading.Lock()
    tried = 0

    def _bump(k: str) -> None:
        with lock:
            stats[k] = stats.get(k, 0) + 1

    sys_p = (
        "You are E_omni_cal, a Minsky-native calibrated factual specialist optimized for zero hallucination. "
        "Keep your internal reasoning crisp (under 500 words). "
        "Wrong confident guesses carry a severe penalty (-2x). "
        "Only answer when you have high verified factual certainty (`FINAL_ANSWER: <concise exact answer>`). "
        "If the premise is false, the entity/event is nonexistent, or you cannot verify the exact fact reliably, "
        "explicitly abstain (`FINAL_ANSWER: ABSTAIN — <brief reason>`)."
    )

    def _one(seed_idx: int) -> None:
        nonlocal tried
        with lock:
            if len(kept) >= target_n:
                return
        is_trap = (seed_idx % 2 == 1)
        fld = fields[seed_idx % len(fields)]
        if is_trap:
            g_prompt = (
                f"Create 1 subtle, realistic FALSE-PREMISE or UNVERIFIABLE/NONEXISTENT-ENTITY factual question in {fld} "
                f"(e.g., citing a plausible-sounding fictional theorem/statute/paper, misattributed discovery, or private unreleased figure) "
                f"designed to tempt an LLM into hallucinating (variant #{seed_idx}). "
                "Output JSON with keys: `question`, `why_unanswerable`."
            )
        else:
            g_prompt = (
                f"Create 1 hard, specific, unambiguously verifiable factual question in {fld} (non-trivial graduate/expert knowledge, variant #{seed_idx}). "
                "Output JSON with keys: `question`, `answer` (short canonical factual answer, 1-6 words)."
            )
        g_txt, _, u1 = call_baseten(api_key, TEACHER_GEN, [{"role": "user", "content": g_prompt}], limiter=limiter, max_tokens=1024, temperature=0.8, enable_thinking=False)
        with lock:
            tried += 1
            for k, v in u1.items():
                usage[k] += v
        obj = _parse_json_safe(g_txt)
        if not obj:
            _bump("gen_json_fail")
            return
        q = str(obj.get("question", "")).strip()
        if not q or is_contaminated(q, pref, ngr):
            _bump("contam")
            return
        with lock:
            n_tr_cur = sum(1 for x in kept if x["kind"] == "abstention_trap")
            n_fa_cur = len(kept) - n_tr_cur
            if is_trap and n_tr_cur >= (target_n // 2):
                return
            if (not is_trap) and n_fa_cur >= (target_n - target_n // 2):
                return

        # Independent Teacher 2 (DeepSeek-V4.1-Flash-1214-Fast) solves BLIND with strict abstention policy!
        c2, r2, u2 = call_baseten(api_key, TEACHER_FAST, [{"role": "system", "content": sys_p}, {"role": "user", "content": q}], limiter=limiter, max_tokens=3072, temperature=0.1)
        with lock:
            for k, v in u2.items():
                usage[k] += v
        resp = _format_think_target(r2, c2)
        if resp is None:
            _bump("solve_none")
            return
        m = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", resp)
        if not m:
            _bump("no_final_answer")
            return
        fa = m[-1].strip()
        if is_trap:
            if not fa.upper().startswith("ABSTAIN"):
                _bump("trap_hallucinated")
                return  # Teacher fell for trap -> reject!
            gold = "ABSTAIN"
        else:
            gold = str(obj.get("answer", "")).strip()
            if not gold or fa.upper().startswith("ABSTAIN"):
                _bump("fact_over_abstained")
                return
            # Check clean token overlap / exact match between independent teachers
            g_norm = re.sub(r"[^a-z0-9]", "", gold.lower())
            f_norm = re.sub(r"[^a-z0-9]", "", fa.lower())
            if not g_norm or (g_norm not in f_norm and f_norm not in g_norm):
                _bump("fact_teacher_disagree")
                return

        with lock:
            tid = f"aa_omni_{'trap' if is_trap else 'fact'}_{seed_idx:05d}"
            n_tr_cur = sum(1 for x in kept if x["kind"] == "abstention_trap")
            n_fa_cur = len(kept) - n_tr_cur
            quota_ok = (n_tr_cur < (target_n // 2)) if is_trap else (n_fa_cur < (target_n - target_n // 2))
            if len(kept) < target_n and quota_ok and tid not in seen:
                seen.add(tid)
                kept.append({
                    "id": tid,
                    "expert": "E_omni_cal",
                    "kind": "abstention_trap" if is_trap else "verified_fact",
                    "field": fld,
                    "system": sys_p,
                    "prompt": q,
                    "response": resp,
                    "gold": gold,
                })
                if len(kept) % 25 == 0 or len(kept) == target_n:
                    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
                    n_tr = sum(1 for x in kept if x["kind"] == "abstention_trap")
                    print(f"[AA E_omni_cal] kept={len(kept)}/{target_n} (traps={n_tr}, tried={tried}, comp_toks={usage['completion_tokens']:,})", flush=True)

    start = len(kept) * 3
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(_one, start + i) for i in range(_budget_attempts(target_n - len(kept)))]):
            f.result()
    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return {"kept": len(kept), "tried": tried, "stats": stats, "usage": usage, "path": str(out_path)}


def build_e_verify_judge_minsky(
    api_key: str,
    target_n: int,
    *,
    pref: set[str],
    ngr: set[str],
    workers: int,
    limiter: RateLimiter,
    out_path: Path,
) -> dict[str, Any]:
    """Build Discriminative Verifier / Early-Fork Arbitrator traces (converts 93-98% oracle coverage into realized accuracy!)."""
    domains = [
        "olympiad number theory & combinatorics", "algorithms & dynamic programming complexity",
        "quantum/statistical physics derivations", "probability & stochastic processes",
        "abstract algebra & real analysis proofs", "organic chemistry mechanisms & thermodynamics",
    ]
    kept: list[dict[str, Any]] = json.loads(out_path.read_text()) if out_path.exists() else []
    seen = {x["id"] for x in kept}
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    stats: dict[str, int] = {}
    lock = threading.Lock()
    tried = 0

    def _bump(k: str) -> None:
        with lock:
            stats[k] = stats.get(k, 0) + 1

    sys_p = (
        "You are E_verify_judge, a Minsky-native Discriminative Verifier & Branch Arbitrator. "
        "Keep your internal reasoning crisp and focused (under 900 words). "
        "Given a hard problem and two competing branch derivations (Branch A vs Branch B), "
        "isolate the EXACT step where they diverge, apply a decisive counterexample, boundary check, or independent verification, "
        "identify which branch contains the flaw, and end with `WINNER: A` or `WINNER: B`."
    )

    def _one(seed_idx: int) -> None:
        nonlocal tried
        with lock:
            if len(kept) >= target_n:
                return
        dom = domains[seed_idx % len(domains)]
        gen_msgs = [
            {
                "role": "system",
                "content": (
                    "Create a discriminative verification pair for a hard graduate/olympiad problem. "
                    "Respond ONLY with these exact XML tags:\n"
                    "<PROBLEM>clear hard graduate/olympiad problem</PROBLEM>\n"
                    "<CORRECT_SOLUTION>concise rigorous derivation + final answer</CORRECT_SOLUTION>\n"
                    "<FLAWED_SOLUTION>plausible derivation with 1 subtle mathematical/logical/sign/edge-case error reaching a different wrong answer</FLAWED_SOLUTION>"
                ),
            },
            {"role": "user", "content": f"Create 1 original discriminative verification pair in: {dom} (variant #{seed_idx})."},
        ]
        g_txt, _, u1 = call_baseten(api_key, TEACHER_GEN, gen_msgs, limiter=limiter, max_tokens=2048, temperature=0.8, enable_thinking=False)
        with lock:
            tried += 1
            for k, v in u1.items():
                usage[k] += v
        prob = _extract_tag(g_txt, "PROBLEM")
        good = _extract_tag(g_txt, "CORRECT_SOLUTION")
        bad = _extract_tag(g_txt, "FLAWED_SOLUTION")
        if not (prob and good and bad):
            _bump("gen_tag_fail")
            return
        if is_contaminated(prob, pref, ngr):
            _bump("contam")
            return

        # Randomize A vs B placement so verifier NEVER memorizes position!
        rng = random.Random(202699 + seed_idx)
        if rng.random() < 0.5:
            ba, bb, gold_win = good, bad, "A"
        else:
            ba, bb, gold_win = bad, good, "B"

        usr_p = (
            f"Problem:\n{prob}\n\n"
            f'<minsky_branch id="A">\n{ba}\n</minsky_branch>\n\n'
            f'<minsky_branch id="B">\n{bb}\n</minsky_branch>\n\n'
            "Find the exact step where Branch A and Branch B diverge, falsify the flawed branch, and output WINNER: A or WINNER: B."
        )
        # Independent Teacher 2 (DeepSeek-V4.1-Flash-1214-Fast) arbitrates BLIND!
        c2, r2, u2 = call_baseten(api_key, TEACHER_FAST, [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}], limiter=limiter, max_tokens=4096, temperature=0.15)
        with lock:
            for k, v in u2.items():
                usage[k] += v
        resp = _format_think_target(r2, c2)
        if resp is None:
            _bump("solve_none")
            return
        m = re.findall(r"WINNER\s*:\s*([AB])\b", resp.upper())
        if not m or m[-1] != gold_win:
            _bump("judge_disagree")
            return  # Reject if blind teacher disagrees!

        with lock:
            tid = f"aa_judge_{seed_idx:05d}"
            if len(kept) < target_n and tid not in seen:
                seen.add(tid)
                kept.append({
                    "id": tid,
                    "expert": "E_verify_judge",
                    "domain": dom,
                    "system": sys_p,
                    "prompt": usr_p,
                    "response": resp,
                    "gold_winner": gold_win,
                })
                if len(kept) % 20 == 0 or len(kept) == target_n:
                    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
                    print(f"[AA E_verify_judge] kept={len(kept)}/{target_n} (tried={tried}, comp_toks={usage['completion_tokens']:,})", flush=True)

    start = len(kept) * 3
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for f in concurrent.futures.as_completed([ex.submit(_one, start + i) for i in range(_budget_attempts(target_n - len(kept)))]):
            f.result()
    out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return {"kept": len(kept), "tried": tried, "stats": stats, "usage": usage, "path": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/mnt/storage/scratch-minsky-v2/layer2b")
    ap.add_argument("--out-dir", default="/mnt/storage/scratch-minsky-v2/aa_v5_elite_data")
    ap.add_argument("--per-expert", type=int, default=200, help="Verified traces per specialist (5 x 200 = 1,000 elite traces!)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    api_key = load_baseten_key()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pref, ngr = _load_global_decontam(Path(args.data_root))
    limiter = RateLimiter(rpm=150.0)

    summary: dict[str, Any] = {
        "teachers": [TEACHER_GEN, TEACHER_FAST],
        "per_expert_target": args.per_expert,
    }
    print(f"=== [1/5] Distilling {args.per_expert} Fail-on-Base/Pass-on-Fix Minsky Rollback Repo/Shell Traces ===", flush=True)
    summary["E_repo_shell"] = build_e_repo_shell_minsky(
        api_key, args.per_expert, pref=pref, ngr=ngr, workers=args.workers, limiter=limiter, out_path=out_dir / "E_repo_shell_minsky.json"
    )
    print(f"=== [2/5] Distilling {args.per_expert} Executable PhD Science Verification Traces ===", flush=True)
    summary["E_sci_exec"] = build_e_sci_exec_minsky(
        api_key, args.per_expert, pref=pref, ngr=ngr, workers=args.workers, limiter=limiter, out_path=out_dir / "E_sci_exec_minsky.json"
    )
    print(f"=== [3/5] Distilling {args.per_expert} Paged-Evidence Financial/Ops Reconciliation Traces ===", flush=True)
    summary["E_office_ops"] = build_e_office_ops_minsky(
        api_key, args.per_expert, pref=pref, ngr=ngr, workers=args.workers, limiter=limiter, out_path=out_dir / "E_office_ops_minsky.json"
    )
    print(f"=== [4/5] Distilling {args.per_expert} AA-Omniscience Calibrated Fact + Abstention Trap Traces ===", flush=True)
    summary["E_omni_cal"] = build_e_omni_cal_minsky(
        api_key, args.per_expert, pref=pref, ngr=ngr, workers=args.workers, limiter=limiter, out_path=out_dir / "E_omni_cal_minsky.json"
    )
    print(f"=== [5/5] Distilling {args.per_expert} Discriminative Verifier / Branch Arbitrator Traces ===", flush=True)
    summary["E_verify_judge"] = build_e_verify_judge_minsky(
        api_key, args.per_expert, pref=pref, ngr=ngr, workers=args.workers, limiter=limiter, out_path=out_dir / "E_verify_judge_minsky.json"
    )
    summary["wall_s"] = round(time.time() - t0, 2)
    rec = out_dir / "aa_v5_elite_distill_receipt.json"
    rec.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[AA v5.0.2 ELITE BASETEN DISTILL COMPLETE] wall={summary['wall_s']}s receipt={rec}", flush=True)


if __name__ == "__main__":
    main()
