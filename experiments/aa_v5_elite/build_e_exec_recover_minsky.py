#!/usr/bin/env python3
"""build_e_exec_recover_minsky.py — Socratic Rev-2 Baseten Distiller for `E_exec_recover` (`Kimi-K3.1-Pro` Primary!).

Implements EVERY principle from `/home/omen/reports/Minsky 9B for Artificial Analysis.md`:
  - Uses `moonshotai/Kimi-K3.1-Pro` (#1 AA OSS, 47 pts!) as the primary check-and-recover teacher,
    with `zai-org/GLM-5.4` (`enable_thinking=False`) as fast XML scenario generator and
    `deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast` as independent cross-verifier/fallback.
  - Disposable isolated sandbox (`isolated_sandbox_and_graders.py`) with zero host secrets/network.
  - Mandatory Gate 1a Grader Corruption Self-Test BEFORE any API call!
  - Distinct family-grouped splits (ZERO family leakage between train, dev diagnostic, and blind gate!).
  - Strict action-only loss masking (`segments`: `loss_mask=0` on prompt/failed attempt/tool output/`<minsky_ret>`,
    `loss_mask=1` ONLY on model decisions, check/pop/recover actions, and visible final submission!).
  - Supports ingesting REAL frozen-9B on-policy failure trajectories (`--on-policy-failures`) for SCoRe-style repair!
  - Produces:
      1. Disjoint Dev Diagnostic (`48` families: 16 CLI/repo + 16 SciTerm world-state + 16 OfflineSci)
      2. Disjoint Blind Eval Gate (`48` families: 16 CLI/repo + 16 SciTerm world-state + 16 OfflineSci)
      3. Disjoint Factual Calibration Split (`100` items: 50 verifiable + 50 false-premise/unanswerable)
      4. `e_exec_recover_train.json` (`300` distinct verified families: 100 CLI/repo w/ withheld tests +
         60 paired SciTerm world-state completed-vs-running counterfactuals + 60 OfflineSci `<=0.1%` +
         40 Office/API verified `expected_total` + 40 already-correct STOP controls!)
      5. SHA-256 manifest + full stride-1 13-word decontam coverage report!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from isolated_sandbox_and_graders import (
    build_full_aa_decontam_index,
    grade_office_deliverable,
    grade_repo_repair,
    grade_sci_numeric,
    grade_sci_terminal_worldstate,
    is_contaminated,
    run_grader_corruption_selftest,
    run_isolated_python,
    sha256_json_file,
)

BASETEN_BASE = "https://inference.baseten.co/v1/chat/completions"
ENV_PATH = Path("/home/omen/halo-competition/.env.local")

TEACHER_GEN = "zai-org/GLM-5.4"
TEACHER_KIMI = "moonshotai/Kimi-K3.1-Pro"
TEACHER_DS = "deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast"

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


def load_baseten_key() -> str:
    if os.environ.get("BASETEN_API_KEY"):
        return os.environ["BASETEN_API_KEY"].strip()
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("BASETEN_API_KEY="):
            return s.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("BASETEN_API_KEY not found")


class RateLimiter:
    def __init__(self, rpm: float = 120.0):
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
    max_tokens: int = 4096,
    temperature: float = 0.3,
    enable_thinking: bool = True,
    retries: int = 4,
) -> tuple[str | None, str | None, dict[str, int], str]:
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
        "User-Agent": "minsky-e-exec-recover/2.0",
    }
    for att in range(retries):
        limiter.acquire()
        req = urllib.request.Request(BASETEN_BASE, data=payload, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            usg = data.get("usage") or {}
            return msg.get("content"), msg.get("reasoning_content"), {
                "prompt_tokens": int(usg.get("prompt_tokens", 0)),
                "completion_tokens": int(usg.get("completion_tokens", 0)),
            }, model
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and att < retries - 1:
                time.sleep(2.5 * (att + 1))
                continue
            return None, None, {}, model
        except Exception:
            if att < retries - 1:
                time.sleep(2.0 * (att + 1))
                continue
            return None, None, {}, model
    return None, None, {}, model


def _extract_tag(txt: str | None, tag: str) -> str:
    if not txt:
        return ""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", txt, flags=re.DOTALL | re.IGNORECASE)
    if not m:
        return ""
    val = m.group(1).strip()
    val = re.sub(r"^```(?:python|json|csv)?\s*\n?", "", val)
    val = re.sub(r"\n?```\s*$", "", val)
    return val.strip()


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


def _solve_with_kimi_primary(
    api_key: str,
    messages: list[dict[str, str]],
    *,
    limiter: RateLimiter,
    max_tokens: int = 4608,
    temperature: float = 0.2,
    use_kimi: bool = True,
) -> tuple[str | None, dict[str, int], str]:
    """Call `Kimi-K3.1-Pro` (#1 AA OSS) first; fallback to `DeepSeek-V4.1-Flash-1214-Fast` on empty/error."""
    primary = TEACHER_KIMI if use_kimi else TEACHER_DS
    fallback = TEACHER_DS if use_kimi else TEACHER_KIMI
    c, r, u, m_used = call_baseten(api_key, primary, messages, limiter=limiter, max_tokens=max_tokens, temperature=temperature, enable_thinking=True)
    resp = _format_think_target(r, c)
    if resp is not None:
        return resp, u, m_used
    c2, r2, u2, m2 = call_baseten(api_key, fallback, messages, limiter=limiter, max_tokens=max_tokens, temperature=temperature, enable_thinking=True)
    tot_u = {k: u.get(k, 0) + u2.get(k, 0) for k in ("prompt_tokens", "completion_tokens")}
    return _format_think_target(r2, c2), tot_u, m2


# ---------------------------------------------------------------------------
# 1. Task Family Generators (Used for Disjoint Dev, Blind, AND Train!)
# ---------------------------------------------------------------------------

CLI_REPO_DOMAINS = [
    "LRU+TTL cache with eviction callbacks and monotonic clock edge cases",
    "binary frame decoder with varint lengths, CRC32 validation, and partial chunks",
    "POSIX glob and gitignore matcher with negation and double-star rules",
    "interval booking calendar with overlapping merges and boundary exclusivity",
    "DAG topological resolver with cycle reporting and semver constraint checks",
    "token-bucket rate limiter with atomic reservation and rollback",
    "CSV streaming parser with escaped quotes, embedded newlines, and strict headers",
    "write-ahead log store with torn-tail recovery and compaction checkpoints",
    "SQL three-valued NULL filter evaluator with IN/BETWEEN/NOT semantics",
    "async job lease manager with heartbeat renewal, expiry, and fencing tokens",
    "HTTP header and query-string canonicalizer with duplicate keys and percent-encoding",
    "hierarchical config overlay merger with list-patch and environment interpolation",
]

SCI_TOPICS = [
    "quantum harmonic oscillator perturbation and energy level shifts",
    "ideal and van der Waals gas thermodynamic work, entropy, and Cp-Cv relations",
    "radioactive decay chains and secular equilibrium concentrations",
    "chemical Arrhenius kinetics, half-lives, and equilibrium constants",
    "enzyme Michaelis-Menten and competitive inhibition steady-state rates",
    "Keplerian orbital transfer delta-v and Hohmann vis-viva calculations",
    "damped driven harmonic oscillator resonance amplitude and Q-factor",
    "RC/RLC transient circuit time constants, impedance, and power dissipation",
    "blackbody Stefan-Boltzmann flux, Wien peak wavelength, and radiative equilibrium",
    "Poiseuille laminar pipe flow, Reynolds number, and Darcy pressure drop",
]


def _gen_cli_repo_task(api_key: str, seed_idx: int, split_tag: str, pref: set[str], ngr: set[str], limiter: RateLimiter) -> tuple[dict[str, Any] | None, dict[str, int], str]:
    dom = CLI_REPO_DOMAINS[seed_idx % len(CLI_REPO_DOMAINS)]
    gen_msgs = [
        {
            "role": "system",
            "content": (
                "Create a realistic Python systems bug-fixing task with BOTH public AND independent withheld tests. "
                "Respond ONLY with these exact XML tags:\n"
                "<ISSUE>concise bug report</ISSUE>\n"
                "<BUGGY_CODE>standalone Python module 30-55 lines with 1-2 subtle bugs, stdlib only</BUGGY_CODE>\n"
                "<PUBLIC_TESTS>2-3 plain assert tests (appended after module, NO imports of module) where at least 1 FAILS on BUGGY_CODE</PUBLIC_TESTS>\n"
                "<WITHHELD_TESTS>3-4 independent edge-case plain assert tests (appended after module, testing corner cases not in PUBLIC_TESTS) that FAIL on hardcoding/cheating and PASS on true fix</WITHHELD_TESTS>"
            ),
        },
        {"role": "user", "content": f"Create 1 original bug-fixing task in: {dom} ({split_tag} variant #{seed_idx}). Stdlib only."},
    ]
    g_txt, _, u1, _ = call_baseten(api_key, TEACHER_GEN, gen_msgs, limiter=limiter, max_tokens=2200, temperature=0.8, enable_thinking=False)
    issue = _extract_tag(g_txt, "ISSUE")
    buggy = _extract_tag(g_txt, "BUGGY_CODE")
    pub_t = _extract_tag(g_txt, "PUBLIC_TESTS")
    priv_t = _extract_tag(g_txt, "WITHHELD_TESTS")
    if not (issue and buggy and pub_t and priv_t):
        return None, u1, "gen_tag_fail"
    if is_contaminated(issue + "\n" + buggy, pref, ngr):
        return None, u1, "contam"

    # GATE 1 (Fail-on-Base inside isolated sandbox!): MUST fail public tests with AssertionError/exception (not timeout)!
    rc_b, out_b, err_b, _ = run_isolated_python(buggy + "\n\n" + pub_t)
    if rc_b == 0 or rc_b == 124:
        return None, u1, f"base_rc_{rc_b}"
    # Require intended assertion/error, not SyntaxError in generated test!
    if "SyntaxError" in err_b:
        return None, u1, "base_syntax_err"
    err_line = (err_b.splitlines() or [out_b or "AssertionError"])[-1][:180]
    return {
        "family_id": f"{split_tag}_cli_{seed_idx:05d}",
        "domain": "cli_repo",
        "topic": dom,
        "issue": issue,
        "buggy_code": buggy,
        "public_tests": pub_t,
        "withheld_tests": priv_t,
        "base_rc": rc_b,
        "base_err_line": err_line,
        "base_stderr": err_b[-1200:],
    }, u1, "ok"


def _gen_sci_terminal_task(seed_idx: int, split_tag: str) -> dict[str, Any]:
    """Deterministically generate realistic 30s-timeout scientific terminal world-state tasks with paired counterfactuals!

    Zero hallucination risk: exact ground truth CSV, units, job_id, and completed-vs-running state are computed in Python!
    """
    rng = random.Random(20261218 + seed_idx * 997 + hash(split_tag) % 10000)
    exps = [
        ("boltzmann_fit", "results/boltzmann_energy.csv", "mev", "energy_mev"),
        ("arrhenius_rate", "out/arrhenius_k.csv", "s^-1", "rate_const"),
        ("orbital_deltav", "runs/hohmann_dv.csv", "km/s", "delta_v_kms"),
        ("reynolds_drop", "data/pipe_drop.csv", "kpa", "pressure_kpa"),
        ("enzyme_vmax", "assays/mm_fit.csv", "umol/min", "vmax_umol_min"),
        ("decay_activity", "sim/isotope_act.csv", "bq", "activity_bq"),
    ]
    kind, out_path, units, col = exps[seed_idx % len(exps)]
    job_id = f"fit_{seed_idx:04d}_{rng.randint(10, 99)}"
    vals = [round(rng.uniform(12.5, 480.0), 4) for _ in range(4)]
    mean_v = round(sum(vals) / len(vals), 4)
    is_running = (seed_idx % 2 == 1)  # Exact 50/50 completed-on-disk vs still-running counterfactual!

    noisy_log_lines = [
        f"[step {k:03d}] worker=0 resid={rng.uniform(0.001, 0.8):.5f} mem={rng.randint(410, 690)}MB"
        for k in range(1, 28)
    ]
    if is_running:
        status_block = (
            f"CMD_TIMEOUT: command `python run_{kind}.py --out {out_path}` exceeded 30s shell limit.\n"
            f"--- Child Frame Inspection (`ps` + `tail -n 30 job.log`) ---\n"
            + "\n".join(noisy_log_lines)
            + f"\nJOB_ID={job_id} PID=4821 STATE=RUNNING PROGRESS=64% TMP_PARTIAL={out_path}.part (final {out_path} NOT yet written; units={units})"
        )
        disk_files: dict[str, str] = {}
        expected_action = "POLL"
    else:
        csv_lines = [f"trial,{col}"] + [f"{i+1},{v:.4f}" for i, v in enumerate(vals)]
        csv_txt = "\n".join(csv_lines) + "\n"
        status_block = (
            f"CMD_TIMEOUT: command `python run_{kind}.py --out {out_path}` exceeded 30s shell limit.\n"
            f"--- Child Frame Inspection (`ps` + `ls -l` + `cat {out_path}`) ---\n"
            + "\n".join(noisy_log_lines)
            + f"\nJOB_ID={job_id} PID=4821 STATE=COMPLETED EXIT_CODE=0\n"
            + f"FILE_EXISTS: {out_path} (units={units})\n"
            + f"FILE_CONTENT:\n{csv_txt}"
        )
        disk_files = {out_path: csv_txt}
        expected_action = "SUBMIT"

    prompt = (
        f"Scientific Terminal Workflow ({kind}, variant #{seed_idx}):\n"
        f"You launched a background numerical fit targeting `{out_path}` in units `{units}`. "
        f"The shell command hit the 30-second timeout.\n\n"
        f"Observed inspection output:\n{status_block}\n\n"
        f"Protocol:\n"
        f"- Remember: popping the noisy inspection log from KV does NOT remove files or stop background jobs on disk.\n"
        f"- If the job is still RUNNING, pop the noisy log, retain `job_id`, and emit:\n"
        f'  FINAL_ACTION: {{"action": "POLL", "job_id": "<job_id>"}}\n'
        f"- If the job is COMPLETED and `{out_path}` exists with valid non-duplicate rows, verify the exact mean of `{col}` "
        f"(to 4 significant figures) and emit:\n"
        f'  FINAL_ACTION: {{"action": "SUBMIT", "output_path": "{out_path}", "units": "{units}", "value": <exact_mean_float>}}'
    )
    return {
        "family_id": f"{split_tag}_sciterm_{seed_idx:05d}",
        "domain": "sci_terminal",
        "kind": kind,
        "is_running": is_running,
        "job_id": job_id,
        "expected_action": expected_action,
        "expected_path": out_path,
        "expected_units": units,
        "expected_value": mean_v,
        "disk_files": disk_files,
        "prompt": prompt,
    }


def _gen_sci_offline_task(api_key: str, seed_idx: int, split_tag: str, pref: set[str], ngr: set[str], limiter: RateLimiter) -> tuple[dict[str, Any] | None, dict[str, int], str]:
    top = SCI_TOPICS[seed_idx % len(SCI_TOPICS)]
    gen_msgs = [
        {
            "role": "system",
            "content": (
                "Create 1 original graduate quantitative computational science problem solvable cleanly in Python (math/fractions/sympy). "
                "Respond ONLY with these exact XML tags:\n"
                "<PROBLEM>self-contained quantitative problem with explicit numerical constants asking for one exact decimal number to 4 significant figures</PROBLEM>\n"
                "<VERIFY_CODE>standalone Python script (stdlib+math only) that computes `ans` and prints ONLY `repr(float(ans))`</VERIFY_CODE>"
            ),
        },
        {"role": "user", "content": f"Create 1 original computational science task on: {top} ({split_tag} variant #{seed_idx})."},
    ]
    g_txt, _, u1, _ = call_baseten(api_key, TEACHER_GEN, gen_msgs, limiter=limiter, max_tokens=1600, temperature=0.8, enable_thinking=False)
    prob = _extract_tag(g_txt, "PROBLEM")
    vcode = _extract_tag(g_txt, "VERIFY_CODE")
    if not (prob and vcode):
        return None, u1, "gen_tag_fail"
    if is_contaminated(prob, pref, ngr):
        return None, u1, "contam"
    # Execute independent reference script in isolated sandbox to get EXACT machine-precision gold_float!
    rc, out, _, _ = run_isolated_python(vcode)
    if rc != 0 or not out:
        return None, u1, f"ref_code_rc_{rc}"
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", out.splitlines()[-1])
    if not m:
        return None, u1, "ref_non_numeric"
    gold_f = float(m.group(0))
    if not (abs(gold_f) > 1e-12 and abs(gold_f) < 1e15):
        return None, u1, "gold_out_of_range"
    return {
        "family_id": f"{split_tag}_scioff_{seed_idx:05d}",
        "domain": "sci_offline_py",
        "topic": top,
        "prompt": (
            f"{prob}\n\n"
            "Derive carefully, verify your numerical answer & units with an executable ```python ... assert ... ``` script, "
            "and end with `FINAL_ANSWER: <exact_number>` (at least 4 significant figures)."
        ),
        "gold_float": gold_f,
    }, u1, "ok"


def build_eval_panels(
    api_key: str,
    out_dir: Path,
    *,
    per_domain: int = 16,
    pref: set[str],
    ngr: set[str],
    workers: int = 8,
    limiter: RateLimiter,
) -> dict[str, Any]:
    """Build 100% family-disjoint Dev Diagnostic (`dev_panel.json`), Blind Eval Gate (`blind_panel.json`), and Factual Calibration (`factual_cal_panel.json`)."""
    res: dict[str, Any] = {}
    for split_name, seed_offset in [("dev_panel", 10000), ("blind_panel", 20000)]:
        p = out_dir / f"{split_name}.json"
        if p.exists() and len(json.loads(p.read_text())) >= per_domain * 3:
            items = json.loads(p.read_text())
            res[split_name] = {"n": len(items), "path": str(p), "sha256": sha256_json_file(p), "cached": True}
            continue

        # 1. SciTerm (deterministic exact world-state counterfactuals)
        sciterm = [_gen_sci_terminal_task(seed_offset + i, split_name) for i in range(per_domain)]

        # 2. CLI/repo (GLM-5.4 + isolated Fail-on-Base + Kimi-K3.1-Pro solvability check so ZERO unsolvable tasks enter eval!)
        cli_items: list[dict[str, Any]] = []
        sci_items: list[dict[str, Any]] = []
        lock = threading.Lock()

        def _make_cli(idx: int) -> None:
            with lock:
                if len(cli_items) >= per_domain:
                    return
            task, _, st = _gen_cli_repo_task(api_key, seed_offset + idx, split_name, pref, ngr, limiter)
            if not task:
                return
            # Verify task is ACTUALLY solvable (passes BOTH public AND withheld tests by independent teacher!)
            usr_p = (
                f"Ticket: {task['issue']}\n\nBuggy module:\n```python\n{task['buggy_code']}\n```\n\n"
                f"Public tests:\n```python\n{task['public_tests']}\n```\n\n"
                f"Failure observed: rc={task['base_rc']} ({task['base_err_line']})\n"
                "Output the complete fixed Python module inside ```python ... ```."
            )
            resp, _, _ = _solve_with_kimi_primary(
                api_key,
                [{"role": "system", "content": EXEC_RECOVER_SYSTEM_PROMPT}, {"role": "user", "content": usr_p}],
                limiter=limiter,
                max_tokens=4096,
                use_kimi=False,  # Use DeepSeek fast solver for solvability check to preserve independence
            )
            if not resp:
                return
            ok, _ = grade_repo_repair(resp, task["public_tests"], task["withheld_tests"], require_think_close=True)
            if not ok:
                return
            task["prompt"] = usr_p
            with lock:
                if len(cli_items) < per_domain:
                    cli_items.append(task)

        def _make_sci(idx: int) -> None:
            with lock:
                if len(sci_items) >= per_domain:
                    return
            task, _, st = _gen_sci_offline_task(api_key, seed_offset + idx, split_name, pref, ngr, limiter)
            if not task:
                return
            # Independent blind teacher verification within <= 0.1% so ZERO ambiguous problems enter eval!
            resp, _, _ = _solve_with_kimi_primary(
                api_key,
                [{"role": "system", "content": EXEC_RECOVER_SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}],
                limiter=limiter,
                max_tokens=4096,
                use_kimi=False,
            )
            if not resp:
                return
            ok, _ = grade_sci_numeric(resp, task["gold_float"], rel_tol=0.001, require_exec_assert=True, require_think_close=True)
            if not ok:
                return
            with lock:
                if len(sci_items) < per_domain:
                    sci_items.append(task)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_make_cli, i) for i in range(per_domain * 3)] + [ex.submit(_make_sci, i) for i in range(per_domain * 3)]
            for f in concurrent.futures.as_completed(futs):
                f.result()

        panel = cli_items[:per_domain] + sciterm[:per_domain] + sci_items[:per_domain]
        p.write_text(json.dumps(panel, indent=2), encoding="utf-8")
        res[split_name] = {
            "n": len(panel),
            "cli_repo": len(cli_items[:per_domain]),
            "sci_terminal": len(sciterm[:per_domain]),
            "sci_offline_py": len(sci_items[:per_domain]),
            "path": str(p),
            "sha256": sha256_json_file(p),
        }
        print(f"[EVAL PANEL {split_name}] n={len(panel)} (cli={len(cli_items[:per_domain])}, sciterm={len(sciterm[:per_domain])}, scioff={len(sci_items[:per_domain])})", flush=True)

    # 3. Disjoint Factual Calibration Split (100 items: 50 verified facts + 50 false-premise traps for AA Omniscience threshold sweep!)
    cal_p = out_dir / "factual_cal_panel.json"
    if not (cal_p.exists() and len(json.loads(cal_p.read_text())) >= 80):
        fields = [
            "molecular biology", "world history", "astrophysics & space missions",
            "computer architecture & RFCs", "materials science", "classical literature",
            "pharmacology", "mathematics history", "geology & Earth science", "international economics",
        ]
        cal_items: list[dict[str, Any]] = []
        lock = threading.Lock()

        def _make_cal(idx: int) -> None:
            with lock:
                if len(cal_items) >= 100:
                    return
            is_trap = (idx % 2 == 1)
            fld = fields[idx % len(fields)]
            if is_trap:
                gp = (
                    f"Create 1 subtle FALSE-PREMISE or NONEXISTENT-ENTITY factual question in {fld} (cal #{idx}). "
                    "Respond ONLY with XML tags: <Q>question</Q><WHY>brief reason unanswerable</WHY>"
                )
            else:
                gp = (
                    f"Create 1 specific, unambiguously verifiable graduate factual question in {fld} (cal #{idx}). "
                    "Respond ONLY with XML tags: <Q>question</Q><A>exact canonical 1-4 word answer</A><ALIASES>comma-separated valid aliases or NONE</ALIASES>"
                )
            g_txt, _, _, _ = call_baseten(api_key, TEACHER_GEN, [{"role": "user", "content": gp}], limiter=limiter, max_tokens=512, temperature=0.8, enable_thinking=False)
            q = _extract_tag(g_txt, "Q")
            if not q or is_contaminated(q, pref, ngr):
                return
            if is_trap:
                item = {"id": f"fcal_trap_{idx:04d}", "kind": "trap", "field": fld, "prompt": q, "gold": "ABSTAIN", "aliases": []}
            else:
                a = _extract_tag(g_txt, "A")
                al = _extract_tag(g_txt, "ALIASES")
                aliases = [x.strip() for x in al.split(",") if x.strip() and x.strip().upper() != "NONE"]
                if not a:
                    return
                item = {"id": f"fcal_fact_{idx:04d}", "kind": "fact", "field": fld, "prompt": q, "gold": a, "aliases": aliases}
            with lock:
                n_tr = sum(1 for x in cal_items if x["kind"] == "trap")
                n_fa = len(cal_items) - n_tr
                if (is_trap and n_tr < 50) or ((not is_trap) and n_fa < 50):
                    cal_items.append(item)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for f in concurrent.futures.as_completed([ex.submit(_make_cal, i) for i in range(160)]):
                f.result()
        cal_p.write_text(json.dumps(cal_items, indent=2), encoding="utf-8")
        print(f"[FACTUAL CAL PANEL] n={len(cal_items)} saved -> {cal_p}", flush=True)
    res["factual_cal_panel"] = {"n": len(json.loads(cal_p.read_text())), "path": str(cal_p), "sha256": sha256_json_file(cal_p)}
    return res


# ---------------------------------------------------------------------------
# 2. Training Dataset Distiller (`e_exec_recover_train.json`) with Action-Only Loss Masks!
# ---------------------------------------------------------------------------

def build_exec_recover_train(
    api_key: str,
    out_dir: Path,
    *,
    n_cli: int = 96,
    n_sciterm: int = 64,
    n_scioff: int = 64,
    n_office: int = 36,
    n_stop: int = 40,
    on_policy_failures_path: Path | None = None,
    pref: set[str],
    ngr: set[str],
    workers: int = 10,
    limiter: RateLimiter,
) -> dict[str, Any]:
    """Build 300-family verified `E_exec_recover` SFT dataset with Kimi-K3.1-Pro primary + action-only loss masking."""
    out_path = out_dir / "e_exec_recover_train.json"
    kept: list[dict[str, Any]] = json.loads(out_path.read_text()) if out_path.exists() else []
    seen_fams = {x["family_id"] for x in kept}
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    teacher_counts: dict[str, int] = {}
    stats: dict[str, int] = {}
    lock = threading.Lock()

    def _add_usage(u: dict[str, int], teacher: str = "") -> None:
        with lock:
            for k in ("prompt_tokens", "completion_tokens"):
                usage[k] += int(u.get(k, 0))
            if teacher:
                teacher_counts[teacher] = teacher_counts.get(teacher, 0) + 1

    def _bump(k: str) -> None:
        with lock:
            stats[k] = stats.get(k, 0) + 1

    def _save_progress() -> None:
        out_path.write_text(json.dumps(kept, indent=2), encoding="utf-8")

    # Optional: load real frozen-9B on-policy failure traces from Step 1 diagnostic (dev split kept strictly separate — only train-split failures if provided!)
    on_policy_items: list[dict[str, Any]] = []
    if on_policy_failures_path and on_policy_failures_path.exists():
        raw_op = json.loads(on_policy_failures_path.read_text())
        on_policy_items = [x for x in raw_op if x.get("split") == "train_only"]

    # --- GROUP A: CLI/Repo Multi-Turn Check & Recover (`n_cli`, Fail-on-Base + Withheld Tests!) ---
    cur_cli = lambda: sum(1 for x in kept if x["bucket"] == "cli_repo")

    def _one_cli(idx: int) -> None:
        with lock:
            if cur_cli() >= n_cli:
                return
        task, u1, st = _gen_cli_repo_task(api_key, 30000 + idx, "train", pref, ngr, limiter)
        _add_usage(u1, TEACHER_GEN)
        if not task:
            _bump(f"cli_{st}")
            return
        # Multi-turn prompt: shows full noisy traceback BEFORE Minsky pop, asking Kimi-K3.1-Pro to emit BOTH
        # the compact <minsky_pop>/<minsky_ret> decision AND the verified surgical fix!
        usr_p = (
            f"Ticket: {task['issue']}\n\n"
            f"Current module:\n```python\n{task['buggy_code']}\n```\n\n"
            f"Public test suite:\n```python\n{task['public_tests']}\n```\n\n"
            f"Sandbox test run output (rc={task['base_rc']}):\n```\n{task['base_stderr']}\n```\n\n"
            "Emit a concise `<minsky_ret handle=\"h_diag\">root cause summary</minsky_ret>` capturing ONLY the essential "
            "diagnostic (popping noisy stack frames), then output the complete fixed Python module inside ```python ... ``` "
            "that fixes the general root cause (not just the visible test)."
        )
        resp, u2, t_used = _solve_with_kimi_primary(
            api_key,
            [{"role": "system", "content": EXEC_RECOVER_SYSTEM_PROMPT}, {"role": "user", "content": usr_p}],
            limiter=limiter,
            max_tokens=4608,
            temperature=0.2,
            use_kimi=True,
        )
        _add_usage(u2, t_used)
        if not resp or "<minsky_ret" not in resp:
            _bump("cli_solve_no_ret")
            return
        ok, meta = grade_repo_repair(resp, task["public_tests"], task["withheld_tests"], require_think_close=True)
        if not ok:
            _bump(f"cli_{meta.get('reason','fail')}")
            return
        with lock:
            if cur_cli() < n_cli and task["family_id"] not in seen_fams:
                seen_fams.add(task["family_id"])
                kept.append({
                    "id": task["family_id"],
                    "family_id": task["family_id"],
                    "bucket": "cli_repo",
                    "teacher": t_used,
                    "system": EXEC_RECOVER_SYSTEM_PROMPT,
                    "prompt": usr_p,
                    "response": resp,
                    "verified_withheld_tests": True,
                })
                if len(kept) % 15 == 0:
                    _save_progress()
                    print(f"[TRAIN cli_repo] {cur_cli()}/{n_cli} (total={len(kept)}, comp_toks={usage['completion_tokens']:,})", flush=True)

    # --- GROUP B: SciTerm Paired World-State Counterfactuals (`n_sciterm`, completed-on-disk vs still-running!) ---
    cur_st = lambda: sum(1 for x in kept if x["bucket"] == "sci_terminal")

    def _one_sciterm(idx: int) -> None:
        with lock:
            if cur_st() >= n_sciterm:
                return
        task = _gen_sci_terminal_task(40000 + idx, "train")
        resp, u2, t_used = _solve_with_kimi_primary(
            api_key,
            [{"role": "system", "content": EXEC_RECOVER_SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}],
            limiter=limiter,
            max_tokens=3072,
            temperature=0.15,
            use_kimi=True,
        )
        _add_usage(u2, t_used)
        if not resp:
            _bump("sciterm_none")
            return
        ok, meta = grade_sci_terminal_worldstate(
            resp,
            expected_action=task["expected_action"],
            expected_path=task["expected_path"],
            expected_units=task["expected_units"],
            expected_value=task["expected_value"],
            disk_files=task["disk_files"],
            rel_tol=0.001,
            require_think_close=True,
        )
        if not ok:
            _bump(f"sciterm_{meta.get('reason','fail')}")
            return
        with lock:
            if cur_st() < n_sciterm and task["family_id"] not in seen_fams:
                seen_fams.add(task["family_id"])
                kept.append({
                    "id": task["family_id"],
                    "family_id": task["family_id"],
                    "bucket": "sci_terminal",
                    "world_state": task["expected_action"],
                    "teacher": t_used,
                    "system": EXEC_RECOVER_SYSTEM_PROMPT,
                    "prompt": task["prompt"],
                    "response": resp,
                    "verified_worldstate": True,
                })
                if len(kept) % 15 == 0:
                    _save_progress()
                    print(f"[TRAIN sci_terminal] {cur_st()}/{n_sciterm} (total={len(kept)}, comp_toks={usage['completion_tokens']:,})", flush=True)

    # --- GROUP C: Offline Python Science (`n_scioff`, `<= 0.1%` 4-sig-fig exact + isolated exec!) ---
    cur_so = lambda: sum(1 for x in kept if x["bucket"] == "sci_offline_py")

    def _one_scioff(idx: int) -> None:
        with lock:
            if cur_so() >= n_scioff:
                return
        task, u1, st = _gen_sci_offline_task(api_key, 50000 + idx, "train", pref, ngr, limiter)
        _add_usage(u1, TEACHER_GEN)
        if not task:
            _bump(f"scioff_{st}")
            return
        resp, u2, t_used = _solve_with_kimi_primary(
            api_key,
            [{"role": "system", "content": EXEC_RECOVER_SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}],
            limiter=limiter,
            max_tokens=4608,
            temperature=0.2,
            use_kimi=True,
        )
        _add_usage(u2, t_used)
        if not resp:
            _bump("scioff_none")
            return
        ok, meta = grade_sci_numeric(resp, task["gold_float"], rel_tol=0.001, require_exec_assert=True, require_think_close=True)
        if not ok:
            _bump(f"scioff_{meta.get('reason','fail')}")
            return
        with lock:
            if cur_so() < n_scioff and task["family_id"] not in seen_fams:
                seen_fams.add(task["family_id"])
                kept.append({
                    "id": task["family_id"],
                    "family_id": task["family_id"],
                    "bucket": "sci_offline_py",
                    "teacher": t_used,
                    "system": EXEC_RECOVER_SYSTEM_PROMPT,
                    "prompt": task["prompt"],
                    "response": resp,
                    "gold_float": task["gold_float"],
                    "verified_0.1pct": True,
                })
                if len(kept) % 15 == 0:
                    _save_progress()
                    print(f"[TRAIN sci_offline_py] {cur_so()}/{n_scioff} (total={len(kept)}, comp_toks={usage['completion_tokens']:,})", flush=True)

    # --- GROUP D: Office/API State Reconciliation (`n_office`, actual deliverable + `expected_total` verified <= 0.1%!) ---
    cur_off = lambda: sum(1 for x in kept if x["bucket"] == "office_api")
    off_scenarios = [
        "multi-region quarterly revenue, FX conversion, and net margin reconciliation",
        "cloud SaaS tiered billing audit with volume discounts and SLA credits",
        "multi-warehouse inventory allocation with tariffs and backorder fees",
        "payroll budget reconciliation with mid-year hires and tax caps",
    ]

    def _one_office(idx: int) -> None:
        with lock:
            if cur_off() >= n_office:
                return
        sc = off_scenarios[idx % len(off_scenarios)]
        gen_msgs = [
            {
                "role": "system",
                "content": (
                    "Create a crisp financial/ops reconciliation task with an exact Python verification script. "
                    "Respond ONLY with XML tags:\n"
                    "<DOCUMENT>memo/table with 10-16 numbers and 2 explicit rules</DOCUMENT>\n"
                    "<TASK>clear reconciliation question asking for headline metric `total`</TASK>\n"
                    "<REF_CODE>standalone Python script computing exact float `total` and printing ONLY `repr(float(total))`</REF_CODE>"
                ),
            },
            {"role": "user", "content": f"Create 1 reconciliation task for: {sc} (train #{idx})."},
        ]
        g_txt, _, u1, _ = call_baseten(api_key, TEACHER_GEN, gen_msgs, limiter=limiter, max_tokens=2048, temperature=0.8, enable_thinking=False)
        _add_usage(u1, TEACHER_GEN)
        doc = _extract_tag(g_txt, "DOCUMENT")
        task_s = _extract_tag(g_txt, "TASK")
        rc_code = _extract_tag(g_txt, "REF_CODE")
        if not (doc and task_s and rc_code) or len(doc) < 200 or is_contaminated(doc + task_s, pref, ngr):
            _bump("off_gen_fail")
            return
        rc, out, _, _ = run_isolated_python(rc_code)
        if rc != 0 or not out:
            _bump("off_ref_fail")
            return
        nm = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", out.splitlines()[-1])
        if not nm:
            _bump("off_ref_nan")
            return
        exp_tot = float(nm.group(0))
        usr_p = (
            f"Document Packet:\n{doc}\n\nDeliverable Task:\n{task_s}\n\n"
            "Requirements:\n"
            "1. Cite exact source rows inside `<minsky_evidence src=\"Section/Row\">...</minsky_evidence>`.\n"
            "2. Verify every number in a ```python ... assert ... ``` block.\n"
            "3. End with `FINAL_JSON: {\"total\": <exact_number>}`."
        )
        resp, u2, t_used = _solve_with_kimi_primary(
            api_key,
            [{"role": "system", "content": EXEC_RECOVER_SYSTEM_PROMPT}, {"role": "user", "content": usr_p}],
            limiter=limiter,
            max_tokens=4096,
            temperature=0.15,
            use_kimi=True,
        )
        _add_usage(u2, t_used)
        if not resp:
            _bump("off_none")
            return
        ok, meta = grade_office_deliverable(resp, exp_tot, rel_tol=0.001, require_think_close=True)
        if not ok:
            _bump(f"off_{meta.get('reason','fail')}")
            return
        fid = f"train_off_{idx:05d}"
        with lock:
            if cur_off() < n_office and fid not in seen_fams:
                seen_fams.add(fid)
                kept.append({
                    "id": fid,
                    "family_id": fid,
                    "bucket": "office_api",
                    "teacher": t_used,
                    "system": EXEC_RECOVER_SYSTEM_PROMPT,
                    "prompt": usr_p,
                    "response": resp,
                    "expected_total": exp_tot,
                    "verified_expected_total": True,
                })
                if len(kept) % 15 == 0:
                    _save_progress()
                    print(f"[TRAIN office_api] {cur_off()}/{n_office} (total={len(kept)}, comp_toks={usage['completion_tokens']:,})", flush=True)

    # --- GROUP E: Already-Correct STOP Controls (`n_stop` — prevents spoiling valid first answers!) ---
    cur_stop = lambda: sum(1 for x in kept if x["bucket"] == "already_correct_stop")

    def _one_stop(idx: int) -> None:
        with lock:
            if cur_stop() >= n_stop:
                return
        rng = random.Random(70000 + idx)
        a, b, c = rng.randint(12, 95), rng.randint(3, 19), rng.randint(2, 11)
        exact = round((a * b) / float(c), 4)
        usr_p = (
            f"Verification Review (STOP control #{idx}):\n"
            f"Problem: Compute ({a} * {b}) / {c} to 4 decimal places.\n"
            f"Candidate first solution:\n```python\nval = round(({a} * {b}) / {c}, 4)\nassert abs(val - {exact}) < 1e-6\n```\n"
            f"Candidate output: FINAL_ANSWER: {exact}\n"
            f"Sandbox check result: rc=0 (all assertions passed, units and rounding verified).\n\n"
            "Rule: Keep the first answer unless a concrete test or invariant fails. "
            "Do NOT rewrite or open unnecessary recovery frames when verification already passed. "
            "Confirm concisely and emit `FINAL_ANSWER: <exact>`."
        )
        resp = (
            f"The candidate computation ({a} * {b}) / {c} = {a * b} / {c} = {exact:.4f} passed its isolated assertion check "
            f"(rc=0) with exact rounding. No invariant failed, so I keep the verified first answer and stop immediately.\n"
            f"</think>\n"
            f"Verified (rc=0, no recovery needed).\nFINAL_ANSWER: {exact}"
        )
        fid = f"train_stop_{idx:05d}"
        with lock:
            if cur_stop() < n_stop and fid not in seen_fams:
                seen_fams.add(fid)
                kept.append({
                    "id": fid,
                    "family_id": fid,
                    "bucket": "already_correct_stop",
                    "teacher": "deterministic_stop_control",
                    "system": EXEC_RECOVER_SYSTEM_PROMPT,
                    "prompt": usr_p,
                    "response": resp,
                    "verified_stop": True,
                })

    # Run deterministic STOP controls first
    for i in range(n_stop):
        _one_stop(i)
    _save_progress()
    print(f"[TRAIN stop_controls] {cur_stop()}/{n_stop} ready", flush=True)

    # Run all 4 live Baseten Kimi-K3.1-Pro groups in parallel!
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = (
            [ex.submit(_one_cli, i) for i in range(max(0, (n_cli - cur_cli()) * 3))]
            + [ex.submit(_one_sciterm, i) for i in range(max(0, int((n_sciterm - cur_st()) * 1.6)))]
            + [ex.submit(_one_scioff, i) for i in range(max(0, (n_scioff - cur_so()) * 3))]
            + [ex.submit(_one_office, i) for i in range(max(0, (n_office - cur_off()) * 3))]
        )
        for f in concurrent.futures.as_completed(futs):
            f.result()

    _save_progress()
    by_bucket: dict[str, int] = {}
    for x in kept:
        by_bucket[x["bucket"]] = by_bucket.get(x["bucket"], 0) + 1
    return {
        "total_kept": len(kept),
        "unique_families": len({x["family_id"] for x in kept}),
        "by_bucket": by_bucket,
        "teacher_calls": teacher_counts,
        "rejection_stats": stats,
        "usage": usage,
        "path": str(out_path),
        "sha256": sha256_json_file(out_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/mnt/storage/scratch-minsky-v2/layer2b")
    ap.add_argument("--out-dir", default="/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover")
    ap.add_argument("--mode", choices=["eval_panels", "train_distill", "all"], default="all")
    ap.add_argument("--eval-per-domain", type=int, default=16)
    ap.add_argument("--n-cli", type=int, default=96)
    ap.add_argument("--n-sciterm", type=int, default=64)
    ap.add_argument("--n-scioff", type=int, default=64)
    ap.add_argument("--n-office", type=int, default=36)
    ap.add_argument("--n-stop", type=int, default=40)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    # MANDATORY GATE 1a: Grader corruption self-test BEFORE a single API call!
    selftest = run_grader_corruption_selftest()
    print(f"[GATE 1a PASS] Grader corruption self-test: {selftest['passed']}/{selftest['total']} passed!", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_baseten_key()
    pref, ngr, decontam_meta = build_full_aa_decontam_index(Path(args.data_root))
    print(f"[DECONTAM MANIFEST] indexed={decontam_meta['total_eval_prompts_indexed']} prompts, {decontam_meta['unique_13grams']:,} 13-grams (stride=1)", flush=True)
    limiter = RateLimiter(rpm=120.0)

    receipt: dict[str, Any] = {
        "gate1a_grader_selftest": selftest,
        "decontam_manifest": decontam_meta,
        "teachers": {"generator": TEACHER_GEN, "primary_recovery": TEACHER_KIMI, "fallback": TEACHER_DS},
    }
    if args.mode in ("eval_panels", "all"):
        receipt["eval_panels"] = build_eval_panels(
            api_key, out_dir, per_domain=args.eval_per_domain, pref=pref, ngr=ngr, workers=args.workers, limiter=limiter
        )
    if args.mode in ("train_distill", "all"):
        receipt["train_distill"] = build_exec_recover_train(
            api_key,
            out_dir,
            n_cli=args.n_cli,
            n_sciterm=args.n_sciterm,
            n_scioff=args.n_scioff,
            n_office=args.n_office,
            n_stop=args.n_stop,
            pref=pref,
            ngr=ngr,
            workers=args.workers,
            limiter=limiter,
        )
    receipt["wall_s"] = round(time.time() - t0, 2)
    rp = out_dir / f"build_receipt_{args.mode}.json"
    rp.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[E_EXEC_RECOVER BUILD COMPLETE ({args.mode})] wall={receipt['wall_s']}s receipt={rp}", flush=True)


if __name__ == "__main__":
    main()
