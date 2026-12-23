#!/usr/bin/env python3
r"""run_aime2025_counterfactual.py — Suite A: Official AIME 2025 (n=30) Two-Tier Pre-Question
Counterfactual Multi-Branch Search + Discriminative Executable Verification on Stock Gemma-4 26B-A4B.

Implements PREREG_COUNTERFACTUAL.md §1 (grounded in Minsky-Runtime-Strategy.pdf §3 & §8):
  - Arm 0  (Single-Shot Vanilla Default):        B=2048, rf_toks=0, 0 tools
  - Arm 1  (Single-Shot DECJZ):                  B=2048, rf_toks=256 (1792+256), 0 tools
  - Arm 2  (Compute-Matched Flat 3-Attempt):     <=6144, DECJZ, growing KV, 0 tools
  - Arm 3A (Minsky Tier-1 Counterfactual Pure):  <=6144, DECJZ + Tier-1 PUSH/POP pre-question framing, 0 tools
  - Arm 3B (Minsky Tier-1 + Python Adjudicator): <=6144, DECJZ + Tier-1 PUSH/POP + isolated 5s Python check
            on disagreements/missing ONLY (clearly separated from 0-tool arms — zero confound!)

Determinism & zero-drift canary built-in:
  Arm 1 is recorded directly from Arm 2 Attempt 1 (fresh RESET, no PUSH), while Arm 3 Branch 1
  runs the identical prompt after Tier-1 PUSH(slot=0) — verifying 30/30 bit-exact zero-drift parity!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

CS_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_v2_upgrades/counterfactual_search")
V2_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_rollback_20task")
ARCH_DIR = Path("/home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default")
BENCH_DIR = Path("/home/omen/minsky-register-research/benchmarks")

for p in (V2_DIR, ARCH_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_aime2025 import (  # noqa: E402
    find_all_braced_macros,
    mcnemar_exact,
    parse_aime_integer_token,
    vote_three_candidates,
)
from run_20task_rollback_ab import sanitize_text_for_rpc  # noqa: E402
from stats_and_verdict import (  # noqa: E402
    paired_bootstrap_ci,
    paired_bootstrap_ratio_reduction_ci,
)


# ============================================================================
# FROZEN PROTOCOL CONSTANTS (SHA-256 hashed into every receipt BEFORE GPU run)
# ============================================================================

PROTOCOL_VERSION = "gemma4-aime2025-counterfactual.v1"

AIME_SYSTEM_PROMPT = (
    "You are an expert competition mathematician solving AIME problems. "
    "Every AIME answer is an integer from 0 to 999. "
    "Work carefully and put your final integer answer inside \\boxed{}."
)

# Pre-question counterfactual directive (injected BEFORE the problem statement in Arm 3 Branch 2
# after Tier-1 POP, so the model reads every problem token through an alternative representation).
B2_PREQUESTION_METHOD_PREFIX = (
    "METHOD DIRECTIVE (INDEPENDENT ALTERNATIVE REPRESENTATION):\n"
    "Before computing, deliberately reframe the problem using an alternative representation "
    "rather than the most obvious brute setup:\n"
    "- For geometry: consider coordinates, vectors, complex numbers, or area/similarity ratios.\n"
    "- For combinatorics/probability: consider complement counting, symmetry, bijections, "
    "recurrence, or testing small n cases first.\n"
    "- For number theory/algebra: consider modular arithmetic, substitution/factorization, "
    "generating functions, or testing small values.\n"
    "Cross-check your formula on a tiny hand-verifiable case before computing the final integer "
    "(0-999) inside \\boxed{}.\n\n"
    "Problem:\n"
)

# Matched Flat Arm 2 Attempt 2 prompt (same alternative-representation guidance, appended flatly).
A2_ATTEMPT2_USER = (
    "Now solve the same problem again from scratch using an INDEPENDENT ALTERNATIVE REPRESENTATION "
    "rather than your first setup:\n"
    "- For geometry: consider coordinates, vectors, complex numbers, or area/similarity ratios.\n"
    "- For combinatorics/probability: consider complement counting, symmetry, bijections, "
    "recurrence, or testing small n cases first.\n"
    "- For number theory/algebra: consider modular arithmetic, substitution/factorization, "
    "generating functions, or testing small values.\n"
    "Cross-check your formula on a tiny hand-verifiable case and put your final integer (0-999) inside \\boxed{}."
)

# Pre-question discriminative adjudicator prompts for Arm 3A Branch 3A (0 tools, compact candidate(s) only!)
B3A_BOTH_VALID_PREFIX = (
    "METHOD DIRECTIVE (DISCRIMINATIVE VERIFICATION):\n"
    "Two independent derivations of the problem below disagreed, yielding candidate integers {a1} and {a2}.\n"
    "Your job is to determine which exact integer (0-999) is right (it may be {a1}, {a2}, or a third integer if both erred).\n"
    "Read the problem carefully from scratch, identify the exact potential pitfall (edge case, double-counting, "
    "sign/modulus error, or missing case) that separates {a1} from {a2}, verify by an independent sanity check "
    "or small-case test, and put the verified integer (0-999) inside \\boxed{}.\n\n"
    "Problem:\n"
)

B3A_ONE_VALID_PREFIX = (
    "METHOD DIRECTIVE (CONCISE INDEPENDENT VERIFICATION):\n"
    "One derivation of the problem below yielded candidate integer {a_valid}, while another did not finish in time.\n"
    "Solve the problem concisely from first principles with clean algebraic steps (avoiding redundant expansion), "
    "verify whether {a_valid} satisfies every condition of the problem, and put the verified integer (0-999) inside \\boxed{}.\n\n"
    "Problem:\n"
)

B3A_NONE_VALID_PREFIX = (
    "METHOD DIRECTIVE (CONCISE DIRECT REDUCTION):\n"
    "Solve the problem below as concisely and cleanly as possible: write down only the key invariant, "
    "substitution, or formula, avoid verbose case dumps, and compute the exact integer (0-999) inside \\boxed{}.\n\n"
    "Problem:\n"
)

# Matched Flat Arm 2 Attempt 3 prompts (exact 3-case adaptive wording appended flatly).
A2_ATTEMPT3_BOTH_VALID = (
    "Your two attempts produced different candidate integers: {a1} and {a2}. "
    "Determine which exact integer (0-999) is right (it may be {a1}, {a2}, or a third integer if both erred). "
    "Identify the exact potential pitfall (edge case, double-counting, sign/modulus error, or missing case) "
    "that separates {a1} from {a2}, verify by an independent sanity check or small-case test, "
    "and put the verified integer (0-999) inside \\boxed{}."
)

A2_ATTEMPT3_ONE_VALID = (
    "An earlier attempt suggested candidate integer {a_valid}, while the other attempt did not finish with a boxed integer. "
    "Solve the problem concisely from first principles with clean algebraic steps, verify whether {a_valid} satisfies "
    "every condition of the problem, and put the verified integer (0-999) inside \\boxed{}."
)

A2_ATTEMPT3_NONE_VALID = (
    "Neither previous attempt produced a final boxed integer. Solve the problem as concisely and cleanly as possible: "
    "write down only the key invariant, substitution, or formula, avoid verbose case dumps, and compute the exact "
    "integer (0-999) inside \\boxed{}."
)

# Arm 3B Branch 3B (Executable Python Adjudicator — clearly separated tool-augmented row!)
B3B_PYTHON_BOTH_VALID_PREFIX = (
    "METHOD DIRECTIVE (EXECUTABLE PYTHON VERIFICATION):\n"
    "Two pure-math derivations of the problem below disagreed, giving candidate integers {a1} and {a2}.\n"
    "Write ONE short, flat, self-contained Python 3 script inside ```python ... ``` (NO comments, NO unnecessary "
    "helper classes, using only stdlib math/fractions/itertools/decimal/collections/functools or numpy) that directly "
    "computes or verifies the exact AIME integer answer (0-999) and prints it on the final line strictly as:\n"
    "ANSWER=<integer>\n"
    "Keep the script concise (<30 lines, <2 seconds, exact integer/Fraction arithmetic where possible). "
    "Also state your final integer inside \\boxed{} after the code block.\n\n"
    "Problem:\n"
)

B3B_PYTHON_ONE_VALID_PREFIX = (
    "METHOD DIRECTIVE (EXECUTABLE PYTHON VERIFICATION):\n"
    "One pure-math derivation of the problem below suggested candidate integer {a_valid}, while another did not finish.\n"
    "Write ONE short, flat, self-contained Python 3 script inside ```python ... ``` (NO comments, NO unnecessary "
    "helper classes, using only stdlib math/fractions/itertools/decimal/collections/functools or numpy) that directly "
    "computes or verifies the exact AIME integer answer (0-999) and prints it on the final line strictly as:\n"
    "ANSWER=<integer>\n"
    "Keep the script concise (<30 lines, <2 seconds, exact integer/Fraction arithmetic where possible). "
    "Also state your final integer inside \\boxed{} after the code block.\n\n"
    "Problem:\n"
)

B3B_PYTHON_NONE_VALID_PREFIX = (
    "METHOD DIRECTIVE (EXECUTABLE PYTHON COMPUTATION):\n"
    "Write ONE short, flat, self-contained Python 3 script inside ```python ... ``` (NO comments, NO unnecessary "
    "helper classes, using only stdlib math/fractions/itertools/decimal/collections/functools or numpy) that directly "
    "computes the exact AIME integer answer (0-999) for the problem below and prints it on the final line strictly as:\n"
    "ANSWER=<integer>\n"
    "Keep the script concise (<30 lines, <2 seconds, exact integer/Fraction arithmetic where possible). "
    "Also state your final integer inside \\boxed{} after the code block.\n\n"
    "Problem:\n"
)

GEMMA4_SYS_OPEN = "<|turn>system\n<|think|>\n"
GEMMA4_TURN_END = "<turn|>\n"
GEMMA4_USER_OPEN = "<|turn>user\n"
GEMMA4_MODEL_OPEN = "<|turn>model\n"
RF_SUFFIX_PURE = "<channel|>\nFinal Answer: "
RF_SUFFIX_PYTHON = "<channel|>\n```python\n"


def compute_protocol_sha256(budget: int, rf_toks: int, ctx_cap: int, fold: bool, py_rf_toks: int = 512) -> str:
    payload = {
        "protocol_version": PROTOCOL_VERSION,
        "system_prompt": AIME_SYSTEM_PROMPT,
        "b2_prequestion_prefix": B2_PREQUESTION_METHOD_PREFIX,
        "a2_attempt2_user": A2_ATTEMPT2_USER,
        "b3a_both_valid": B3A_BOTH_VALID_PREFIX,
        "b3a_one_valid": B3A_ONE_VALID_PREFIX,
        "b3a_none_valid": B3A_NONE_VALID_PREFIX,
        "a2_attempt3_both_valid": A2_ATTEMPT3_BOTH_VALID,
        "a2_attempt3_one_valid": A2_ATTEMPT3_ONE_VALID,
        "a2_attempt3_none_valid": A2_ATTEMPT3_NONE_VALID,
        "b3b_both_valid": B3B_PYTHON_BOTH_VALID_PREFIX,
        "b3b_one_valid": B3B_PYTHON_ONE_VALID_PREFIX,
        "b3b_none_valid": B3B_PYTHON_NONE_VALID_PREFIX,
        "rf_suffix_pure": RF_SUFFIX_PURE,
        "rf_suffix_python": RF_SUFFIX_PYTHON,
        "budget_per_branch": budget,
        "rf_toks": rf_toks,
        "py_rf_toks": py_rf_toks,
        "ctx_cap": ctx_cap,
        "fold": fold,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ============================================================================
# GEMMA-4 AIME INTEGER EXTRACTOR & ISOLATED PYTHON SANDBOX
# ============================================================================

_EXPLICIT_FINAL_G4_RE = re.compile(
    r"(?:final\s+answer|the\s+answer\s+is|answer\s*(?:is|:|=))\s*(?:is|:|=)?\s*"
    r"(?:\*\*|\$)?\s*([0-9]{1,3})\s*(?:\*\*|\$)?[\.\!\s]*$",
    re.IGNORECASE | re.MULTILINE,
)

_PY_ANSWER_RE = re.compile(r"ANSWER\s*=\s*([0-9]{1,3})\b")


def split_gemma4_thought_and_answer(raw_text: str) -> tuple[str, str, bool]:
    """Split Gemma-4 output into (thought_part, answer_part, closed_thought).

    Handles Gemma-4 native `<channel|>` (and `</think>` fallback). If an unclosed
    `<|channel>thought` or `<think>` block is present with no closing tag, returns
    `closed_thought=False` and `answer_part=""` (truncation death inside thought!).
    """
    cleaned = raw_text.replace("<turn|>", "").replace("<eos>", "").replace("<|im_end|>", "")
    if "<channel|>" in cleaned:
        pos = cleaned.rfind("<channel|>")
        return cleaned[:pos], cleaned[pos + len("<channel|>"):], True
    if "</think>" in cleaned:
        pos = cleaned.rfind("</think>")
        return cleaned[:pos], cleaned[pos + len("</think>"):], True
    if "<|channel>thought" in cleaned or "<think>" in cleaned:
        return cleaned, "", False
    # If neither thought-open nor thought-close appears and output is non-empty, treat as answer
    # ONLY if it did not hit length inside thought; caller may also pass closed_thought explicitly.
    return "", cleaned, True


def extract_gemma4_aime_answer(
    full_text: str,
    answer_text: str | None = None,
    rf_triggered: bool = False,
    rf_suffix: str = RF_SUFFIX_PURE,
) -> dict[str, Any]:
    """Strict deterministic AIME integer extractor (0..999) for Gemma-4 26B-A4B.

    Matches `benchmarks/eval_aime2025.py` rules exactly:
      - NEVER scores unclosed thought traces (`closed_thought == False` -> `answer = None`).
      - Searches ONLY post-`<channel|>` / post-`</think>` visible answer text.
      - Priority: last valid `\\boxed{...}` -> last valid `\\fbox{...}` -> explicit `Final Answer: NNN` line.
      - Also records `think_boxed_diagnostic` when truncated (strictly diagnostic, NEVER scored).
    """
    thought_part, resp_part, closed = split_gemma4_thought_and_answer(full_text)
    if not closed and answer_text and answer_text.strip():
        # Session explicitly populated Stage-2 answer_text (e.g., rf_triggered=True)
        resp_part = (rf_suffix.split("<channel|>", 1)[-1] if rf_triggered and "<channel|>" in rf_suffix else "") + answer_text
        closed = True

    def _extract_seg(seg: str) -> tuple[int | None, str | None, str | None]:
        if not seg.strip():
            return None, None, None
        for macro, src in ((r"\boxed", "boxed"), (r"\fbox", "fbox")):
            items = find_all_braced_macros(seg, macro)
            for item in reversed(items):
                val = parse_aime_integer_token(item)
                if val is not None:
                    return val, src, item
        matches = list(_EXPLICIT_FINAL_G4_RE.finditer(seg))
        if matches:
            raw_num = matches[-1].group(1)
            val = parse_aime_integer_token(raw_num)
            if val is not None:
                return val, "explicit_final_line", raw_num
        # If rf_suffix ended with "Final Answer: " and model emitted bare integer right after it
        if rf_triggered:
            m_bare = re.match(r"^\s*(?:Final\s+Answer\s*:\s*)?(?:\*\*|\$)?\s*([0-9]{1,3})\s*(?:\*\*|\$)?(?:[\.\!\s]|$)", seg, re.IGNORECASE)
            if m_bare:
                val = parse_aime_integer_token(m_bare.group(1))
                if val is not None:
                    return val, "rf_final_answer_bare", m_bare.group(1)
        return None, None, None

    ans, src, raw_m = _extract_seg(resp_part) if closed else (None, None, None)
    think_diag = None
    if not closed:
        td, _, _ = _extract_seg(thought_part)
        think_diag = td

    return {
        "answer": ans,
        "source": src,
        "raw_match": raw_m,
        "closed_think": closed,
        "think_boxed_diagnostic": think_diag,
    }


def extract_python_block(full_text: str, answer_text: str | None = None, rf_triggered: bool = False) -> str | None:
    """Extract the last Python code block from post-thought visible response text."""
    _, resp_part, closed = split_gemma4_thought_and_answer(full_text)
    if not closed and answer_text:
        resp_part = ("```python\n" if rf_triggered else "") + answer_text
        closed = True
    if not closed or not resp_part.strip():
        return None

    # Prefer fenced ```python ... ``` (closed)
    blocks = re.findall(r"```(?:python3?|py)\s*\n(.*?)```", resp_part, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        code = blocks[-1].strip()
        if code:
            return code
    # Generic fenced ``` ... ```
    blocks2 = re.findall(r"```\s*\n(.*?)```", resp_part, flags=re.DOTALL)
    if blocks2:
        code = blocks2[-1].strip()
        if code:
            return code
    # Unclosed ```python\n... (e.g., DECJZ hit 256-token Stage-2 limit right after print)
    m_open = re.search(r"```(?:python3?|py)?\s*\n(.*)$", resp_part, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        code = m_open.group(1).strip()
        if code:
            return code
    return None


def run_isolated_python_check(code: str, timeout_s: float = 5.0) -> dict[str, Any]:
    """Execute a disposable Python verification script in a strict isolated subprocess.

    Safety bounds:
      - Fresh empty temp working directory (deleted immediately).
      - `RLIMIT_CPU = 5s`, `RLIMIT_FSIZE = 0` (blocks regular file writes while allowing stdout/stderr pipes),
        `RLIMIT_AS = 2 GiB` (allows stdlib/numpy mmap while capping runaway allocations).
      - Sanitized minimal environment, `PYTHONDONTWRITEBYTECODE=1`, hard host `timeout_s=5.0`.
      - Parses ONLY `ANSWER=<0..999>` (last match) or final stdout line if strictly pure `0..999`.
    """
    if not code or not code.strip():
        return {"ok": False, "answer": None, "error": "empty_code", "stdout": "", "stderr": "", "wall_ms": 0.0}

    # Block unsafe module imports and direct file/eval builtins before spawning
    forbidden_re = re.compile(
        r"(?:\b(?:import|from)\s+(?:os|subprocess|socket|urllib|http|requests|shutil|pathlib|ctypes|"
        r"multiprocessing|signal|importlib|pty|fcntl|resource)\b|\b(?:__import__|open)\s*\()"
    )
    if forbidden_re.search(code):
        return {
            "ok": False,
            "answer": None,
            "error": "forbidden_import_or_io_blocked",
            "stdout": "",
            "stderr": "",
            "wall_ms": 0.0,
        }

    def _set_limits() -> None:
        cpu_lim = max(1, int(math.ceil(timeout_s)))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        try:
            mem_lim = 2 * 1024 * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (mem_lim, mem_lim))
        except Exception:
            pass

    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LC_ALL": "C.UTF-8",
    }

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="aime_py_sandbox_") as tmpdir:
        os.chmod(tmpdir, 0o500)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=tmpdir,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_s,
                preexec_fn=_set_limits,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = (proc.stdout or "")[:2000]
            err = (proc.stderr or "")[:1000]
            if proc.returncode != 0:
                return {
                    "ok": False,
                    "answer": None,
                    "error": f"nonzero_exit_{proc.returncode}",
                    "returncode": proc.returncode,
                    "stdout": out,
                    "stderr": err,
                    "wall_ms": wall_ms,
                }
        except subprocess.TimeoutExpired as e:
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            out = (e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""))[:1000]
            err = (e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))[:1000]
            return {
                "ok": False,
                "answer": None,
                "error": "timeout",
                "returncode": 124,
                "stdout": out,
                "stderr": err,
                "wall_ms": wall_ms,
            }
        finally:
            try:
                os.chmod(tmpdir, 0o700)
            except Exception:
                pass

    # Strict stdout integer extraction
    ans: int | None = None
    src = None
    matches = list(_PY_ANSWER_RE.finditer(out))
    if matches:
        val = parse_aime_integer_token(matches[-1].group(1))
        if val is not None:
            ans = val
            src = "ANSWER_tag"
    if ans is None:
        non_empty = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if non_empty and re.fullmatch(r"[0-9]{1,3}", non_empty[-1]):
            val = parse_aime_integer_token(non_empty[-1])
            if val is not None:
                ans = val
                src = "last_line_int"

    return {
        "ok": ans is not None,
        "answer": ans,
        "extract_source": src,
        "error": "" if ans is not None else "no_valid_aime_int_in_stdout",
        "returncode": 0,
        "stdout": out,
        "stderr": err,
        "wall_ms": wall_ms,
    }


# ============================================================================
# GEMMA-4 MINSKY SESSION CLIENT (LIVE + DETERMINISTIC CPU MOCK)
# ============================================================================

def resolve_default_session_bin() -> str:
    for cand in ("/tmp/gemma4_minsky_session", "/var/tmp/eureka-gemma4-minsky/gemma4_minsky_session"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return "/var/tmp/eureka-gemma4-minsky/gemma4_minsky_session"


class Gemma4CounterfactualSession:
    """Persistent JSON-lines RPC client for `gemma4_minsky_session` (native CUDA or upgraded CoW/MTP)."""

    def __init__(
        self,
        session_bin: str,
        model_path: str,
        ctx_cap: int = 12288,
        fold: bool = True,
        tmp_dir: str = "/var/tmp/eureka-gemma4-minsky",
    ) -> None:
        self.session_bin = session_bin
        self.model_path = model_path
        self.ctx_cap = ctx_cap
        self.fold_enabled = fold
        cmd = [session_bin, "--model", model_path, "--ctx", str(ctx_cap)]
        if fold:
            cmd.append("--fold")
        env = os.environ.copy()
        env.setdefault("TMPDIR", tmp_dir)
        env.setdefault("BEND_GPU_CACHE_DIR", f"{tmp_dir}/nvrtc")
        env.setdefault("CUDA_CACHE_PATH", f"{tmp_dir}/cuda-cache")
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        st = self.stats()
        self.ctx_cap = int(st.get("ctx_cap", ctx_cap))
        self.fold_enabled = bool(st.get("fold_enabled", fold))

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"session EOF ({self.session_bin}) on {payload.get('cmd')}: {err[-500:]}")
        resp = json.loads(line)
        if not resp.get("ok", True):
            raise RuntimeError(f"session error ({self.session_bin}) on {payload.get('cmd')}: {resp}")
        return resp

    def reset(self) -> dict[str, Any]:
        return self._rpc({"cmd": "RESET"})

    def prefill(self, text: str, parse_special: bool = True, add_bos: bool = False) -> dict[str, Any]:
        return self._rpc({
            "cmd": "PREFILL",
            "text": sanitize_text_for_rpc(text),
            "parse_special": parse_special,
            "add_bos": add_bos,
        })

    def prefill_segments(self, segments: list[tuple[str, bool, bool]]) -> dict[str, Any]:
        total_added = 0
        total_us = 0.0
        pos = 0
        peak = 0
        for txt, parse_sp, add_bos in segments:
            if not txt and not add_bos:
                continue
            r = self.prefill(txt, parse_special=parse_sp, add_bos=add_bos)
            total_added += int(r.get("added_tokens", r.get("tokens", 0)))
            total_us += float(r.get("elapsed_us", 0.0))
            pos = int(r.get("pos", pos))
            peak = max(peak, int(r.get("peak_kv_pos", pos)))
        return {"added_tokens": total_added, "elapsed_us": total_us, "pos": pos, "peak_kv_pos": peak}

    def push(self, slot: int = 0) -> dict[str, Any]:
        return self._rpc({"cmd": "PUSH", "slot": slot})

    def pop(self, slot: int = 0) -> dict[str, Any]:
        return self._rpc({"cmd": "POP", "slot": slot})

    def commit(self, slot: int = 0) -> dict[str, Any]:
        return self._rpc({"cmd": "COMMIT", "slot": slot})

    def generate_aime(
        self,
        budget: int,
        rf_toks: int = 0,
        rf_suffix: str = RF_SUFFIX_PURE,
    ) -> dict[str, Any]:
        if rf_toks > 0:
            think_budget = max(32, budget - rf_toks)
            return self._rpc({
                "cmd": "GENERATE",
                "max_tokens": budget,
                "max_think_tokens": think_budget,
                "rf_toks": rf_toks,
                "rf_suffix": rf_suffix,
                "think": True,
            })
        return self._rpc({
            "cmd": "GENERATE",
            "max_tokens": budget,
            "rf_toks": 0,
            "think": True,
        })

    def stats(self) -> dict[str, Any]:
        return self._rpc({"cmd": "STATS"})

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write('{"cmd":"QUIT"}\n')
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()


class MockAimeSession:
    """Deterministic CPU-only mock simulating Gemma-4 + Tier-1 PUSH/POP + DECJZ for unit tests."""

    def __init__(self, ctx_cap: int = 12288, fold: bool = True) -> None:
        self.ctx_cap = ctx_cap
        self.fold_enabled = fold
        self.pos = 0
        self.peak_pos = 0
        self.slots: dict[int, tuple[int, str]] = {}
        self.context = ""
        self.gen_calls = 0

    def reset(self) -> dict[str, Any]:
        self.pos = 0
        self.peak_pos = 0
        self.slots.clear()
        self.context = ""
        self.gen_calls = 0
        return {"ok": True, "pos": 0}

    def prefill(self, text: str, parse_special: bool = True, add_bos: bool = False) -> dict[str, Any]:
        n = max(1, len(text) // 4) + (1 if add_bos else 0)
        if self.pos + n > self.ctx_cap:
            raise RuntimeError(f"Mock overflow: {self.pos} + {n} > {self.ctx_cap}")
        self.pos += n
        self.peak_pos = max(self.peak_pos, self.pos)
        self.context += text
        return {"ok": True, "added_tokens": n, "pos": self.pos, "peak_kv_pos": self.peak_pos, "elapsed_us": 50.0}

    def prefill_segments(self, segments: list[tuple[str, bool, bool]]) -> dict[str, Any]:
        total = 0
        for txt, sp, bos in segments:
            if txt or bos:
                r = self.prefill(txt, parse_special=sp, add_bos=bos)
                total += r["added_tokens"]
        return {"added_tokens": total, "elapsed_us": 100.0, "pos": self.pos, "peak_kv_pos": self.peak_pos}

    def push(self, slot: int = 0) -> dict[str, Any]:
        if slot in self.slots:
            raise RuntimeError(f"slot {slot} already active")
        self.slots[slot] = (self.pos, self.context)
        return {"ok": True, "slot": slot, "saved_pos": self.pos, "saved_bytes": 0, "latency_us": 12.0}

    def pop(self, slot: int = 0) -> dict[str, Any]:
        if slot not in self.slots:
            raise RuntimeError(f"slot {slot} not active")
        old_pos = self.pos
        saved_pos, saved_ctx = self.slots.pop(slot)
        self.pos = saved_pos
        self.context = saved_ctx
        return {
            "ok": True,
            "slot": slot,
            "pos": self.pos,
            "pos_before": old_pos,
            "erased_tokens": old_pos - self.pos,
            "restored_bytes": 0,
            "latency_us": 18.5,
        }

    def commit(self, slot: int = 0) -> dict[str, Any]:
        self.slots.pop(slot, None)
        return {"ok": True, "slot": slot, "pos": self.pos}

    def generate_aime(self, budget: int, rf_toks: int = 0, rf_suffix: str = RF_SUFFIX_PURE) -> dict[str, Any]:
        self.gen_calls += 1
        ctx = self.context
        use_rf = rf_toks > 0
        is_preq_b2 = "METHOD DIRECTIVE (INDEPENDENT ALTERNATIVE REPRESENTATION)" in ctx
        is_preq_b3a = "METHOD DIRECTIVE (DISCRIMINATIVE VERIFICATION)" in ctx
        is_preq_b3b = "METHOD DIRECTIVE (EXECUTABLE PYTHON" in ctx
        is_flat_a2 = "INDEPENDENT ALTERNATIVE REPRESENTATION" in ctx and not is_preq_b2
        is_flat_a3 = "produced different candidate integers" in ctx

        # Mock problem P1 (gold=70): truncates in Vanilla, solved cleanly under DECJZ + consensus early exit
        if "MOCK_P1" in ctx:
            if not use_rf:
                full = "<|channel>thought\nstill deriving algebra..."
                ans = ""
                toks = budget
                rf_trig = False
                fin = "length"
            else:
                full = "<|channel>thought\nderiving..." + rf_suffix + "\\boxed{70}"
                ans = "\\boxed{70}"
                toks = budget - 10
                rf_trig = True
                fin = "stop"
        # Mock problem P2 (gold=117): B1 wrong (116), Flat A2 stuck on 116, Pre-Question B2 finds 117,
        # B3A pure adjudicator picks 117, B3B Python computes 117!
        elif "MOCK_P2" in ctx:
            if is_preq_b3b:
                code = "```python\nprint('ANSWER=' + str(100 + 17))\n```\n\\boxed{117}"
                full = "<|channel>thought\ncheck via script<channel|>\n" + code
                ans = code
                toks, rf_trig, fin = 90, False, "stop"
            elif is_preq_b3a:
                full = "<|channel>thought\ncompare 116 vs 117<channel|>\nFound missing case (0,0): \\boxed{117}"
                ans = "Found missing case (0,0): \\boxed{117}"
                toks, rf_trig, fin = 120, False, "stop"
            elif is_preq_b2:
                full = "<|channel>thought\nfactoring alternative<channel|>\nTotal pairs: \\boxed{117}"
                ans = "Total pairs: \\boxed{117}"
                toks, rf_trig, fin = 110, False, "stop"
            elif is_flat_a2 or is_flat_a3:
                full = "<|channel>thought\nsame setup gives 116<channel|>\n\\boxed{116}"
                ans = "\\boxed{116}"
                toks, rf_trig, fin = 115, False, "stop"
            else:
                full = "<|channel>thought\ndirect setup misses (0,0)<channel|>\n\\boxed{116}"
                ans = "\\boxed{116}"
                toks, rf_trig, fin = 100, False, "stop"
        # Mock problem P3 (gold=504): B1=500, B2=502, B3A wrong (500), B3B Python computes exact 504!
        else:
            if is_preq_b3b:
                code = "```python\nans = 18**2 + 180\nprint(f'ANSWER={ans}')\n```\n\\boxed{504}"
                full = "<|channel>thought\nsolve exact<channel|>\n" + code
                ans = code
                toks, rf_trig, fin = 85, False, "stop"
            elif is_preq_b2:
                full = "<|channel>thought\nalt guess<channel|>\n\\boxed{502}"
                ans = "\\boxed{502}"
                toks, rf_trig, fin = 95, False, "stop"
            else:
                full = "<|channel>thought\ndirect guess<channel|>\n\\boxed{500}"
                ans = "\\boxed{500}"
                toks, rf_trig, fin = 95, False, "stop"

        self.pos += toks
        self.peak_pos = max(self.peak_pos, self.pos)
        self.context += full
        return {
            "ok": True,
            "text": full,
            "full_text": full,
            "answer_text": ans,
            "tokens": toks,
            "stage1_tokens": toks // 2,
            "stage2_tokens": toks - toks // 2,
            "rf_triggered": rf_trig,
            "stage2_triggered": rf_trig,
            "finish": fin,
            "pos": self.pos,
            "peak_kv_pos": self.peak_pos,
            "wall_ms": 15.0,
            "tok_s": 120.0,
        }

    def stats(self) -> dict[str, Any]:
        return {"ok": True, "ctx_cap": self.ctx_cap, "fold_enabled": self.fold_enabled}

    def close(self) -> None:
        pass


# ============================================================================
# ARM RUNNERS (ARM 0, ARM 1 + ARM 2, ARM 3A + ARM 3B)
# ============================================================================

def _sys_segments() -> list[tuple[str, bool, bool]]:
    return [
        (f"{GEMMA4_SYS_OPEN}{AIME_SYSTEM_PROMPT}{GEMMA4_TURN_END}", True, True),
    ]


def _user_and_model_segments(user_text: str) -> list[tuple[str, bool, bool]]:
    return [
        (GEMMA4_USER_OPEN, True, False),
        (user_text, False, False),
        (f"{GEMMA4_TURN_END}{GEMMA4_MODEL_OPEN}", True, False),
    ]


def run_arm0_vanilla(
    session: Gemma4CounterfactualSession | MockAimeSession,
    raw_prompt: str,
    budget: int,
) -> dict[str, Any]:
    """Arm 0: Single-shot vanilla default (budget B, rf_toks=0, NO DECJZ, NO PUSH/POP)."""
    t0 = time.perf_counter()
    session.reset()
    pf = session.prefill_segments(_sys_segments() + _user_and_model_segments(raw_prompt))
    gen = session.generate_aime(budget=budget, rf_toks=0)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    full = str(gen.get("full_text", gen.get("text", "")))
    ans_txt = str(gen.get("answer_text", ""))
    ext = extract_gemma4_aime_answer(full, answer_text=ans_txt, rf_triggered=False)
    toks = int(gen.get("tokens", 0))
    fin = str(gen.get("finish", "unknown"))
    peak_kv = int(gen.get("peak_kv_pos", gen.get("pos", pf["pos"])))
    trunc = (not ext["closed_think"]) and (fin == "length" or toks >= budget)

    return {
        "arm": "Arm0_vanilla_single_shot",
        "final_pred": ext["answer"],
        "vote_rule": "single_shot",
        "truncated_in_think": trunc,
        "closed_think": ext["closed_think"],
        "total_tokens": toks,
        "prefill_tokens": pf["added_tokens"],
        "peak_kv_tokens": peak_kv,
        "total_wall_ms": wall_ms,
        "attempts": [{
            "index": 1,
            "extracted": ext["answer"],
            "extract_source": ext["source"],
            "closed_think": ext["closed_think"],
            "think_boxed_diagnostic": ext["think_boxed_diagnostic"],
            "rf_triggered": False,
            "finish": fin,
            "tokens": toks,
            "stage1_tokens": int(gen.get("stage1_tokens", 0)),
            "stage2_tokens": int(gen.get("stage2_tokens", 0)),
            "pos_end": int(gen.get("pos", peak_kv)),
            "wall_ms": float(gen.get("wall_ms", wall_ms)),
            "raw_text": full,
        }],
    }


def run_arm1_and_arm2_flat(
    session: Gemma4CounterfactualSession | MockAimeSession,
    raw_prompt: str,
    budget: int,
    rf_toks: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Arm 2 (Compute-Matched Flat 3-Attempt with DECJZ, growing KV) and extract
    Arm 1 (Single-Shot DECJZ) directly from Attempt 1 (fresh RESET, identical standalone pass!).
    """
    t0 = time.perf_counter()
    total_budget = 3 * budget
    session.reset()
    pf1 = session.prefill_segments(_sys_segments() + _user_and_model_segments(raw_prompt))
    total_prefill = pf1["added_tokens"]
    peak_kv = pf1["pos"]

    # Attempt 1 == standalone Arm 1 (Single-Shot DECJZ, <= B)
    g1 = session.generate_aime(budget=budget, rf_toks=rf_toks, rf_suffix=RF_SUFFIX_PURE)
    wall1_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    full1 = str(g1.get("full_text", g1.get("text", "")))
    rf1 = bool(g1.get("rf_triggered", g1.get("stage2_triggered", False)))
    e1 = extract_gemma4_aime_answer(full1, answer_text=str(g1.get("answer_text", "")), rf_triggered=rf1)
    tok1 = int(g1.get("tokens", 0))
    pos1 = int(g1.get("pos", peak_kv))
    peak_kv = max(peak_kv, int(g1.get("peak_kv_pos", pos1)))
    fin1 = str(g1.get("finish", "unknown"))

    att1 = {
        "index": 1,
        "extracted": e1["answer"],
        "extract_source": e1["source"],
        "closed_think": e1["closed_think"],
        "think_boxed_diagnostic": e1["think_boxed_diagnostic"],
        "rf_triggered": rf1,
        "finish": fin1,
        "tokens": tok1,
        "stage1_tokens": int(g1.get("stage1_tokens", 0)),
        "stage2_tokens": int(g1.get("stage2_tokens", 0)),
        "pos_end": pos1,
        "wall_ms": float(g1.get("wall_ms", wall1_ms)),
        "raw_text": full1,
    }

    arm1_rec = {
        "arm": "Arm1_decjz_single_shot",
        "final_pred": e1["answer"],
        "vote_rule": "single_shot_decjz",
        "truncated_in_think": (not e1["closed_think"]) and (fin1 == "length" or tok1 >= budget),
        "closed_think": e1["closed_think"],
        "rf_triggered": rf1,
        "total_tokens": tok1,
        "prefill_tokens": pf1["added_tokens"],
        "peak_kv_tokens": pos1,
        "total_wall_ms": wall1_ms,
        "attempts": [att1],
    }

    # Attempt 2 (flatly appended onto SAME growing KV cache!)
    attempts = [att1]
    used_gen = tok1
    close1 = "<channel|>\n" if not e1["closed_think"] else ""
    pf2 = session.prefill_segments([
        (f"{close1}{GEMMA4_TURN_END}{GEMMA4_USER_OPEN}", True, False),
        (A2_ATTEMPT2_USER, False, False),
        (f"{GEMMA4_TURN_END}{GEMMA4_MODEL_OPEN}", True, False),
    ])
    total_prefill += pf2["added_tokens"]
    peak_kv = max(peak_kv, pf2["pos"])

    rem2 = min(budget, max(64, total_budget - used_gen))
    g2 = session.generate_aime(budget=rem2, rf_toks=min(rf_toks, rem2 // 2), rf_suffix=RF_SUFFIX_PURE)
    full2 = str(g2.get("full_text", g2.get("text", "")))
    rf2 = bool(g2.get("rf_triggered", g2.get("stage2_triggered", False)))
    e2 = extract_gemma4_aime_answer(full2, answer_text=str(g2.get("answer_text", "")), rf_triggered=rf2)
    tok2 = int(g2.get("tokens", 0))
    used_gen += tok2
    pos2 = int(g2.get("pos", peak_kv))
    peak_kv = max(peak_kv, int(g2.get("peak_kv_pos", pos2)))

    att2 = {
        "index": 2,
        "extracted": e2["answer"],
        "extract_source": e2["source"],
        "closed_think": e2["closed_think"],
        "think_boxed_diagnostic": e2["think_boxed_diagnostic"],
        "rf_triggered": rf2,
        "finish": str(g2.get("finish", "unknown")),
        "tokens": tok2,
        "stage1_tokens": int(g2.get("stage1_tokens", 0)),
        "stage2_tokens": int(g2.get("stage2_tokens", 0)),
        "pos_end": pos2,
        "wall_ms": float(g2.get("wall_ms", 0.0)),
        "raw_text": full2,
    }
    attempts.append(att2)

    a1, a2 = e1["answer"], e2["answer"]
    a3: int | None = None
    early_exited = (a1 is not None and a2 is not None and a1 == a2)

    if not early_exited:
        if a1 is not None and a2 is not None:
            u3 = A2_ATTEMPT3_BOTH_VALID.replace("{a1}", str(a1)).replace("{a2}", str(a2))
        elif a1 is not None or a2 is not None:
            u3 = A2_ATTEMPT3_ONE_VALID.replace("{a_valid}", str(a1 if a1 is not None else a2))
        else:
            u3 = A2_ATTEMPT3_NONE_VALID
        close2 = "<channel|>\n" if not e2["closed_think"] else ""
        pf3 = session.prefill_segments([
            (f"{close2}{GEMMA4_TURN_END}{GEMMA4_USER_OPEN}", True, False),
            (u3, False, False),
            (f"{GEMMA4_TURN_END}{GEMMA4_MODEL_OPEN}", True, False),
        ])
        total_prefill += pf3["added_tokens"]
        peak_kv = max(peak_kv, pf3["pos"])

        rem3 = min(budget, max(64, total_budget - used_gen))
        g3 = session.generate_aime(budget=rem3, rf_toks=min(rf_toks, rem3 // 2), rf_suffix=RF_SUFFIX_PURE)
        full3 = str(g3.get("full_text", g3.get("text", "")))
        rf3 = bool(g3.get("rf_triggered", g3.get("stage2_triggered", False)))
        e3 = extract_gemma4_aime_answer(full3, answer_text=str(g3.get("answer_text", "")), rf_triggered=rf3)
        tok3 = int(g3.get("tokens", 0))
        used_gen += tok3
        pos3 = int(g3.get("pos", peak_kv))
        peak_kv = max(peak_kv, int(g3.get("peak_kv_pos", pos3)))
        a3 = e3["answer"]
        attempts.append({
            "index": 3,
            "extracted": a3,
            "extract_source": e3["source"],
            "closed_think": e3["closed_think"],
            "think_boxed_diagnostic": e3["think_boxed_diagnostic"],
            "rf_triggered": rf3,
            "finish": str(g3.get("finish", "unknown")),
            "tokens": tok3,
            "stage1_tokens": int(g3.get("stage1_tokens", 0)),
            "stage2_tokens": int(g3.get("stage2_tokens", 0)),
            "pos_end": pos3,
            "wall_ms": float(g3.get("wall_ms", 0.0)),
            "raw_text": full3,
        })

    final_pred, vote_rule = vote_three_candidates(a1, a2, a3)
    wall2_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    cands = [x for x in (a1, a2, a3) if x is not None]

    arm2_rec = {
        "arm": "Arm2_flat_3attempt_decjz",
        "final_pred": final_pred,
        "vote_rule": vote_rule,
        "candidates": cands,
        "early_exited": early_exited,
        "num_attempts": len(attempts),
        "truncation_count": sum(1 for a in attempts if not a["closed_think"]),
        "wrapup_trigger_count": sum(1 for a in attempts if a["rf_triggered"]),
        "total_tokens": used_gen,
        "prefill_tokens": total_prefill,
        "peak_kv_tokens": peak_kv,
        "total_wall_ms": wall2_ms,
        "attempts": attempts,
    }
    return arm1_rec, arm2_rec


def run_arm3_minsky_counterfactual(
    session: Gemma4CounterfactualSession | MockAimeSession,
    raw_prompt: str,
    budget: int,
    rf_toks: int,
    py_rf_toks: int = 512,
    py_timeout_s: float = 5.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Arm 3A (Pure-Reasoning Tier-1 Pre-Question Counterfactual 3-Branch, 0 tools)
    AND Arm 3B (Same Branches 1 & 2 + Tier-1 Executable Python Adjudicator Branch 3B on
    disagreements/missing ONLY).

    Strict budget accounting:
      - Arm 3A uses ONLY B1 + B2 (+ B3A on disagreement) -> strictly <= 3 * B tokens, 0 tools.
      - Arm 3B uses ONLY B1 + B2 (+ B3B on disagreement) -> strictly <= 3 * B tokens, isolated 5s Python
        (NEVER peeks at B3A!).
    """
    t_shared0 = time.perf_counter()
    session.reset()
    # Tier-1 checkpoint BEFORE the problem is even read! (Minsky-Runtime-Strategy.pdf §3)
    pf_sys = session.prefill_segments(_sys_segments())
    tier1_pos = pf_sys["pos"]
    sys_prefill = pf_sys["added_tokens"]

    push_lats: list[float] = []
    pop_lats: list[float] = []
    erased_total = 0

    def _run_branch(
        branch_idx: int,
        label: str,
        user_content: str,
        rf_suffix: str,
        branch_rf_toks: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        nonlocal erased_total
        tb0 = time.perf_counter()
        pr = session.push(slot=0)
        push_us = float(pr.get("latency_us", 0.0))
        push_lats.append(push_us)

        pfb = session.prefill_segments(_user_and_model_segments(user_content))
        eff_rf = rf_toks if branch_rf_toks is None else min(branch_rf_toks, budget // 2)
        gen = session.generate_aime(budget=budget, rf_toks=eff_rf, rf_suffix=rf_suffix)
        full = str(gen.get("full_text", gen.get("text", "")))
        ans_txt = str(gen.get("answer_text", ""))
        rf_trig = bool(gen.get("rf_triggered", gen.get("stage2_triggered", False)))
        pos_end = int(gen.get("pos", pfb["pos"]))

        popr = session.pop(slot=0)
        pop_us = float(popr.get("latency_us", 0.0))
        pop_lats.append(pop_us)
        if int(popr.get("pos", tier1_pos)) != tier1_pos:
            raise RuntimeError(f"Tier-1 POP pos mismatch on {label}: got {popr.get('pos')}, expected {tier1_pos}")
        erased = int(popr.get("erased_tokens", max(0, pos_end - tier1_pos)))
        erased_total += erased

        ext = extract_gemma4_aime_answer(full, answer_text=ans_txt, rf_triggered=rf_trig, rf_suffix=rf_suffix)
        rec = {
            "index": branch_idx,
            "label": label,
            "extracted": ext["answer"],
            "extract_source": ext["source"],
            "closed_think": ext["closed_think"],
            "think_boxed_diagnostic": ext["think_boxed_diagnostic"],
            "rf_triggered": rf_trig,
            "finish": str(gen.get("finish", "unknown")),
            "tokens": int(gen.get("tokens", 0)),
            "stage1_tokens": int(gen.get("stage1_tokens", 0)),
            "stage2_tokens": int(gen.get("stage2_tokens", 0)),
            "prefill_tokens": pfb["added_tokens"],
            "pos_end": pos_end,
            "push_us": round(push_us, 3),
            "pop_us": round(pop_us, 3),
            "erased_tokens": erased,
            "restored_bytes": int(popr.get("restored_bytes", 0)),
            "wall_ms": round((time.perf_counter() - tb0) * 1000.0, 2),
            "raw_text": full,
            "answer_text": ans_txt,
        }
        return rec, gen

    # Branch 1: Direct constructive (exact same prompt as Arm 1 -> live 30/30 zero-drift canary!)
    b1, _ = _run_branch(1, "B1_direct", raw_prompt, RF_SUFFIX_PURE)
    # Branch 2: Pre-question counterfactual alternative representation (after Tier-1 POP!)
    b2, _ = _run_branch(2, "B2_prequestion_alt", B2_PREQUESTION_METHOD_PREFIX + raw_prompt, RF_SUFFIX_PURE)
    shared_wall_ms = round((time.perf_counter() - t_shared0) * 1000.0, 2)

    a1, a2 = b1["extracted"], b2["extracted"]
    early_exited = (a1 is not None and a2 is not None and a1 == a2)

    branches_3a = [b1, b2]
    branches_3b = [b1, b2]
    a3_pure: int | None = None
    py_check_rec: dict[str, Any] | None = None

    wall_3a_ms = shared_wall_ms
    wall_3b_ms = shared_wall_ms

    if early_exited:
        final_3a, vote_3a = a1, "consensus_12_early_exit"
        final_3b, vote_3b = a1, "consensus_12_early_exit"
    else:
        # Branch 3A: Pure-reasoning pre-question discriminative adjudicator (0 tools!)
        if a1 is not None and a2 is not None:
            p3a = B3A_BOTH_VALID_PREFIX.replace("{a1}", str(a1)).replace("{a2}", str(a2)) + raw_prompt
            p3b = B3B_PYTHON_BOTH_VALID_PREFIX.replace("{a1}", str(a1)).replace("{a2}", str(a2)) + raw_prompt
        elif a1 is not None or a2 is not None:
            av = a1 if a1 is not None else a2
            p3a = B3A_ONE_VALID_PREFIX.replace("{a_valid}", str(av)) + raw_prompt
            p3b = B3B_PYTHON_ONE_VALID_PREFIX.replace("{a_valid}", str(av)) + raw_prompt
        else:
            p3a = B3A_NONE_VALID_PREFIX + raw_prompt
            p3b = B3B_PYTHON_NONE_VALID_PREFIX + raw_prompt

        b3a, _ = _run_branch(3, "B3A_prequestion_pure_adjudicator", p3a, RF_SUFFIX_PURE)
        branches_3a.append(b3a)
        a3_pure = b3a["extracted"]
        final_3a, vote_3a = vote_three_candidates(a1, a2, a3_pure)
        wall_3a_ms = round(shared_wall_ms + b3a["wall_ms"], 2)

        # Branch 3B: Executable Python pre-question adjudicator (isolated 5s sandbox, NEVER peeks at B3A!)
        tb3_0 = time.perf_counter()
        b3b, _ = _run_branch(3, "B3B_prequestion_python_adjudicator", p3b, RF_SUFFIX_PYTHON, branch_rf_toks=py_rf_toks)
        code = extract_python_block(
            b3b["raw_text"],
            answer_text=b3b["answer_text"],
            rf_triggered=b3b["rf_triggered"],
        )
        py_check_rec = run_isolated_python_check(code or "", timeout_s=py_timeout_s)
        py_check_rec["code_extracted"] = bool(code)
        py_check_rec["code_chars"] = len(code) if code else 0
        b3b["python_check"] = py_check_rec
        branches_3b.append(b3b)
        wall_3b_ms = round(shared_wall_ms + (time.perf_counter() - tb3_0) * 1000.0, 2)

        py_ans = py_check_rec.get("answer")
        if py_ans is not None:
            if (a1 is not None and py_ans == a1) or (a2 is not None and py_ans == a2):
                final_3b, vote_3b = py_ans, "python_verified_match"
            else:
                final_3b, vote_3b = py_ans, "python_computed"
        else:
            # Strict fallback using ONLY B1, B2, and B3B's own boxed answer (never B3A)
            final_3b, vote_3b = vote_three_candidates(a1, a2, b3b["extracted"])
            vote_3b = f"python_fail_fallback_{vote_3b}"

    def _pack_arm3(
        arm_name: str,
        final_pred: int | None,
        vote_rule: str,
        brs: list[dict[str, Any]],
        wall_ms: float,
        extra_cands: list[int] | None = None,
    ) -> dict[str, Any]:
        cands = [b["extracted"] for b in brs if b["extracted"] is not None]
        if extra_cands:
            cands.extend(extra_cands)
        pop_list = [b["pop_us"] for b in brs]
        push_list = [b["push_us"] for b in brs]
        return {
            "arm": arm_name,
            "final_pred": final_pred,
            "vote_rule": vote_rule,
            "branch1_pred": a1,
            "branch1_raw_text": b1["raw_text"],
            "candidates": cands,
            "early_exited": early_exited,
            "num_branches": len(brs),
            "tier1_pos": tier1_pos,
            "truncation_count": sum(1 for b in brs if not b["closed_think"]),
            "wrapup_trigger_count": sum(1 for b in brs if b["rf_triggered"]),
            "total_tokens": sum(b["tokens"] for b in brs),
            "prefill_tokens": sys_prefill + sum(b["prefill_tokens"] for b in brs),
            "peak_kv_tokens": max(b["pos_end"] for b in brs),
            "total_wall_ms": wall_ms,
            "n_push": len(brs),
            "n_pop": len(brs),
            "erased_kv_tokens": sum(b["erased_tokens"] for b in brs),
            "push_latencies_us": push_list,
            "pop_latencies_us": pop_list,
            "branches": brs,
        }

    arm3a_rec = _pack_arm3("Arm3A_minsky_counterfactual_pure", final_3a, vote_3a, branches_3a, wall_3a_ms)
    py_extra = [py_check_rec["answer"]] if (py_check_rec and py_check_rec.get("answer") is not None) else []
    arm3b_rec = _pack_arm3("Arm3B_minsky_counterfactual_python", final_3b, vote_3b, branches_3b, wall_3b_ms, extra_cands=py_extra)
    if py_check_rec is not None:
        arm3b_rec["python_check_summary"] = {
            "ok": py_check_rec["ok"],
            "answer": py_check_rec["answer"],
            "error": py_check_rec["error"],
            "wall_ms": py_check_rec["wall_ms"],
        }
    return arm3a_rec, arm3b_rec


# ============================================================================
# SUMMARY, VERDICT GATES V2 & REPORT RENDERING
# ============================================================================

def _compare_suite_a(
    records: list[dict[str, Any]],
    base_key: str,
    treat_key: str,
    label: str,
    seed: int = 20261221,
) -> dict[str, Any]:
    n = len(records)
    b_ok = [bool(r[base_key]["correct"]) for r in records]
    t_ok = [bool(r[treat_key]["correct"]) for r in records]
    mc = mcnemar_exact(b_ok, t_ok)
    diffs = [(1.0 if t else 0.0) - (1.0 if b else 0.0) for b, t in zip(b_ok, t_ok)]
    acc_ci90 = paired_bootstrap_ci(diffs, alpha=0.10, seed=seed)

    kv_b = [float(r[base_key]["peak_kv_tokens"]) for r in records]
    kv_t = [float(r[treat_key]["peak_kv_tokens"]) for r in records]
    kv_ci90 = paired_bootstrap_ratio_reduction_ci(kv_b, kv_t, alpha=0.10, seed=seed)

    w_b = [float(r[base_key]["total_wall_ms"]) for r in records]
    w_t = [float(r[treat_key]["total_wall_ms"]) for r in records]
    wall_ci90 = paired_bootstrap_ratio_reduction_ci(w_b, w_t, alpha=0.10, seed=seed)

    wins = [r["id"] for r, b, t in zip(records, b_ok, t_ok) if (not b) and t]
    losses = [r["id"] for r, b, t in zip(records, b_ok, t_ok) if b and (not t)]
    net = sum(t_ok) - sum(b_ok)
    delta_pp = (net / n * 100.0) if n else 0.0

    gate_acc = (net >= 2) or (net > 0 and mc["p_exact_two_sided"] <= 0.10)
    gate_eff = (sum(t_ok) >= sum(b_ok)) and (
        kv_ci90["reduction_pct"] >= 25.0 or wall_ci90["reduction_pct"] >= 25.0
    )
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
        "base": base_key,
        "treat": treat_key,
        "n": n,
        "base_correct": sum(b_ok),
        "treat_correct": sum(t_ok),
        "net_delta": net,
        "delta_pp": round(delta_pp, 2),
        "treat_only_wins": wins,
        "base_only_losses": losses,
        "mcnemar_exact_p": round(mc["p_exact_two_sided"], 6),
        "acc_ci90": acc_ci90,
        "kv_reduction_pct": kv_ci90["reduction_pct"],
        "kv_ci90": kv_ci90,
        "wall_reduction_pct": wall_ci90["reduction_pct"],
        "wall_ci90": wall_ci90,
        "verdict": verdict,
    }


def summarize_suite_a(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    arm_keys = ["Arm0", "Arm1", "Arm2", "Arm3A", "Arm3B"]

    def _med(xs: list[float]) -> float:
        if not xs:
            return 0.0
        ys = sorted(xs)
        m = len(ys)
        return ys[m // 2] if m % 2 == 1 else 0.5 * (ys[m // 2 - 1] + ys[m // 2])

    arms_summary: dict[str, Any] = {}
    for k in arm_keys:
        corr = sum(1 for r in records if r[k]["correct"])
        oracle = sum(1 for r in records if r[k].get("oracle_correct", r[k]["correct"]))
        kvs = [float(r[k]["peak_kv_tokens"]) for r in records]
        walls = [float(r[k]["total_wall_ms"]) for r in records]
        toks = sum(int(r[k]["total_tokens"]) for r in records)
        pfs = sum(int(r[k]["prefill_tokens"]) for r in records)
        pops = sum(int(r[k].get("n_pop", 0)) for r in records)
        erased = sum(int(r[k].get("erased_kv_tokens", 0)) for r in records)
        pop_lats: list[float] = []
        for r in records:
            pop_lats.extend(r[k].get("pop_latencies_us", []))
        pop_lats.sort()
        med_pop = pop_lats[len(pop_lats) // 2] if pop_lats else 0.0
        p95_pop = pop_lats[min(len(pop_lats) - 1, int(0.95 * len(pop_lats)))] if pop_lats else 0.0
        arms_summary[k] = {
            "correct": corr,
            "total": n,
            "acc_pct": round(corr / n * 100.0, 2) if n else 0.0,
            "oracle_correct": oracle,
            "oracle_pct": round(oracle / n * 100.0, 2) if n else 0.0,
            "mean_peak_kv": round(sum(kvs) / n, 1) if n else 0.0,
            "median_peak_kv": round(_med(kvs), 1),
            "max_peak_kv": int(max(kvs)) if kvs else 0,
            "total_wall_s": round(sum(walls) / 1000.0, 2),
            "mean_wall_s": round((sum(walls) / 1000.0) / n, 2) if n else 0.0,
            "total_gen_tokens": toks,
            "total_prefill_tokens": pfs,
            "early_exits": sum(1 for r in records if r[k].get("early_exited", False)),
            "truncations": sum(
                int(r[k].get("truncation_count", 1 if r[k].get("truncated_in_think") else 0))
                for r in records
            ),
            "wrapups": sum(
                int(r[k].get("wrapup_trigger_count", 1 if r[k].get("rf_triggered") else 0))
                for r in records
            ),
            "total_pops": pops,
            "total_erased_kv_tokens": erased,
            "median_pop_us": round(med_pop, 2),
            "p95_pop_us": round(p95_pop, 2),
        }

    # Live GPU zero-drift canary: Arm 3 Branch 1 vs Arm 1 (Arm 2 Attempt 1)
    canary_pred = sum(1 for r in records if r["Arm3A"]["branch1_pred"] == r["Arm1"]["final_pred"])
    canary_text = sum(
        1 for r in records
        if r["Arm3A"].get("branch1_raw_text", "") == r["Arm1"]["attempts"][0]["raw_text"]
    )

    py_ran = sum(1 for r in records if "python_check_summary" in r["Arm3B"])
    py_ok = sum(1 for r in records if r["Arm3B"].get("python_check_summary", {}).get("ok"))

    comparisons = [
        _compare_suite_a(records, "Arm0", "Arm1", "Arm 1 (DECJZ) vs Arm 0 (Vanilla)"),
        _compare_suite_a(records, "Arm0", "Arm3A", "Arm 3A (Minsky Counterfactual Pure) vs Arm 0 (Vanilla)"),
        _compare_suite_a(records, "Arm1", "Arm3A", "Arm 3A (Minsky Counterfactual Pure) vs Arm 1 (DECJZ)"),
        _compare_suite_a(records, "Arm2", "Arm3A", "Arm 3A (Minsky Pure, 0-tool) vs Arm 2 (Flat 3-Attempt, 0-tool)"),
        _compare_suite_a(records, "Arm3A", "Arm3B", "Arm 3B (+5s Python Adjudicator) vs Arm 3A (Pure, 0-tool)"),
        _compare_suite_a(records, "Arm2", "Arm3B", "Arm 3B (+5s Python Adjudicator) vs Arm 2 (Flat 3-Attempt, 0-tool)"),
    ]

    return {
        "n_problems": n,
        "arms": arms_summary,
        "determinism_canary": {
            "arm3_b1_matches_arm1_pred": canary_pred,
            "arm3_b1_matches_arm1_text": canary_text,
            "total": n,
        },
        "python_adjudicator": {
            "invoked": py_ran,
            "valid_int_returned": py_ok,
        },
        "comparisons": comparisons,
    }


def _fmt_red(pct: float) -> str:
    return f"-{pct:.1f}%" if pct >= 0 else f"+{abs(pct):.1f}%"


def render_aime_report(receipt: dict[str, Any]) -> str:
    s = receipt["summary"]
    cfg = receipt["config"]
    arms = s["arms"]
    rows = receipt["per_problem"]

    labels = [
        ("Arm0", "Arm 0 — Vanilla Single-Shot (`<=2048`, no DECJZ)", "0"),
        ("Arm1", "Arm 1 — Single-Shot `DECJZ` (`<=2048`, `rf=256`)", "0"),
        ("Arm2", "Arm 2 — Compute-Matched Flat 3-Attempt (`<=6144`, `DECJZ`)", "0"),
        ("Arm3A", "Arm 3A — Minsky Tier-1 Counterfactual 3-Branch (`<=6144`, `DECJZ` + `PUSH`/`POP`)", "0"),
        ("Arm3B", "Arm 3B — Minsky Tier-1 + Isolated 5s Python Adjudicator (`<=6144`, tool-augmented)", "5s Python (disagreements)"),
    ]

    lines = [
        "# Suite A — Official AIME 2025 (`n=30`) Two-Tier Pre-Question Counterfactual Multi-Branch Search (Stock Gemma-4 26B-A4B `Q4_K_XL`)",
        "",
        f"- **Timestamp (UTC):** `{receipt['timestamp_utc']}`",
        f"- **Model:** `{cfg['model_path']}` (Stock `Q4_K_XL`, **ZERO training / ZERO LoRA**, greedy `temp=0.0`)",
        f"- **Session Binary:** `{cfg['session_bin']}` (`sha256: {cfg.get('session_bin_sha256', '')[:16]}...`, `ctx_cap={cfg['ctx_cap']}`, `fold={cfg['fold']}`)",
        f"- **Budget:** `B={cfg['budget']}` per branch (`rf_toks={cfg['rf_toks']}`), total ceiling `<= {3 * cfg['budget']}`",
        f"- **Dataset / Protocol SHA-256:** `aime2025_problems.json`=`{receipt['dataset_sha256']}`, `protocol`=`{receipt['protocol_sha256']}`, `PREREG`=`{receipt.get('prereg_sha256', '')}`",
        f"- **Live Tier-1 Zero-Drift Canary (`Arm 3 B1 == Arm 1`):** `text={s['determinism_canary']['arm3_b1_matches_arm1_text']}/{s['n_problems']}`, `pred={s['determinism_canary']['arm3_b1_matches_arm1_pred']}/{s['n_problems']}`",
        "",
        "## 1. Scoreboard (Zero-Tool Apples-to-Apples + Clearly Separated Tool Row)",
        "",
        "| Arm | Tools | Final Accuracy | Oracle Coverage (Any Branch) | Mean Peak KV (Max) | Total Gen Tok | Mean Wall (s) | Early Exit | POPs (Med µs, Erased KV) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, lbl, tool_str in labels:
        a = arms[k]
        pop_s = f"{a['total_pops']} ({a['median_pop_us']:.1f} µs, {a['total_erased_kv_tokens']} tok)" if a["total_pops"] else "0"
        lines.append(
            f"| {lbl} | {tool_str} | **`{a['correct']}/{a['total']}` ({a['acc_pct']:.1f}%)** | "
            f"`{a['oracle_correct']}/{a['total']}` ({a['oracle_pct']:.1f}%) | "
            f"`{a['mean_peak_kv']:.1f}` (`{a['max_peak_kv']}`) | `{a['total_gen_tokens']}` | "
            f"`{a['mean_wall_s']:.2f}` | `{a['early_exits']}/{a['total']}` | {pop_s} |"
        )

    lines.extend([
        "",
        "## 2. Paired Verdict Gates v2 Comparisons (Exact McNemar + 90% Paired Bootstrap CI)",
        "",
        "| Comparison (Treat vs Base) | Correct (Base -> Treat) | Net Delta (90% CI) | McNemar `p` | Peak KV Delta (90% CI) | Wall Delta (90% CI) | Wins / Losses | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ])
    for c in s["comparisons"]:
        w = ", ".join(c["treat_only_wins"]) if c["treat_only_wins"] else "none"
        l = ", ".join(c["base_only_losses"]) if c["base_only_losses"] else "none"
        lines.append(
            f"| `{c['comparison']}` | `{c['base_correct']} -> {c['treat_correct']}` | "
            f"**`{c['net_delta']:+d}` ({c['delta_pp']:+.1f} pp)** `[{c['acc_ci90']['lo']*100:+.1f}, {c['acc_ci90']['hi']*100:+.1f}]` | "
            f"`{c['mcnemar_exact_p']:.4f}` | "
            f"`{_fmt_red(c['kv_reduction_pct'])}` `[{c['kv_ci90']['lo']:+.1f}%, {c['kv_ci90']['hi']:+.1f}%]` | "
            f"`{_fmt_red(c['wall_reduction_pct'])}` `[{c['wall_ci90']['lo']:+.1f}%, {c['wall_ci90']['hi']:+.1f}%]` | "
            f"+`{w}` / -`{l}` | **`{c['verdict']}`** |"
        )

    lines.extend([
        "",
        "## 3. Per-Problem Receipt Table (All 30 Official AIME 2025 Problems)",
        "",
        "| # | ID | Gold | Arm 0 | Arm 1 | Arm 2 (cands) | Arm 3A (cands) | Arm 3B (py) | KV A2 / 3A |",
        "|---:|---|---:|---:|---:|---|---|---|---:|",
    ])
    for i, r in enumerate(rows, 1):
        def _fmt_p(arm_d: dict[str, Any]) -> str:
            p = arm_d["final_pred"]
            mark = "**OK**" if arm_d["correct"] else "no"
            return f"`{p}` ({mark})"
        a2_c = ",".join(str(x) for x in r["Arm2"]["candidates"]) or "—"
        a3a_c = ",".join(str(x) for x in r["Arm3A"]["candidates"]) or "—"
        py_s = r["Arm3B"].get("python_check_summary")
        py_str = f"py={py_s['answer']}" if py_s and py_s["ok"] else (f"py:{py_s['error']}" if py_s else "early")
        lines.append(
            f"| {i} | `{r['id']}` | `{r['gold']}` | {_fmt_p(r['Arm0'])} | {_fmt_p(r['Arm1'])} | "
            f"{_fmt_p(r['Arm2'])} `[{a2_c}]` | {_fmt_p(r['Arm3A'])} `[{a3a_c}]` | "
            f"{_fmt_p(r['Arm3B'])} `({py_str})` | `{r['Arm2']['peak_kv_tokens']}` / `{r['Arm3A']['peak_kv_tokens']}` |"
        )

    lines.extend(["", "## SUMMARY", ""])
    lines.append(
        f"- **Zero-Tool Accuracy Ladder:** Arm 0 Vanilla `{arms['Arm0']['correct']}/{s['n_problems']}` ({arms['Arm0']['acc_pct']:.1f}%) -> "
        f"Arm 1 DECJZ `{arms['Arm1']['correct']}/{s['n_problems']}` ({arms['Arm1']['acc_pct']:.1f}%) -> "
        f"Arm 2 Flat 3-Attempt `{arms['Arm2']['correct']}/{s['n_problems']}` ({arms['Arm2']['acc_pct']:.1f}%, oracle `{arms['Arm2']['oracle_correct']}/{s['n_problems']}`) -> "
        f"Arm 3A Minsky Tier-1 Counterfactual `{arms['Arm3A']['correct']}/{s['n_problems']}` ({arms['Arm3A']['acc_pct']:.1f}%, oracle `{arms['Arm3A']['oracle_correct']}/{s['n_problems']}`)."
    )
    lines.append(
        f"- **Tool-Augmented Separate Row (Arm 3B +5s Python Adjudicator):** `{arms['Arm3B']['correct']}/{s['n_problems']}` ({arms['Arm3B']['acc_pct']:.1f}%, oracle `{arms['Arm3B']['oracle_correct']}/{s['n_problems']}`, Python invoked `{s['python_adjudicator']['invoked']}` times, valid int `{s['python_adjudicator']['valid_int_returned']}`)."
    )
    for c in s["comparisons"]:
        lines.append(
            f"- **`{c['comparison']}`:** `{c['base_correct']} -> {c['treat_correct']}` (`{c['delta_pp']:+.1f} pp`, McNemar `p={c['mcnemar_exact_p']:.4f}`), "
            f"Peak KV `{_fmt_red(c['kv_reduction_pct'])}`, Wall `{_fmt_red(c['wall_reduction_pct'])}` -> **`{c['verdict']}`**."
        )
    return "\n".join(lines) + "\n"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def main() -> None:
    ap = argparse.ArgumentParser(description="Suite A: Official AIME 2025 Counterfactual Multi-Branch Eval (Gemma-4 26B-A4B)")
    ap.add_argument("--dataset", default="/home/omen/minsky-register-research/receipts/aime2025_problems.json")
    ap.add_argument("--session-bin", default=resolve_default_session_bin())
    ap.add_argument("--model", default="/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--no-fold", action="store_true")
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--rf-toks", type=int, default=256)
    ap.add_argument("--py-rf-toks", type=int, default=512)
    ap.add_argument("--py-timeout", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mock-session", action="store_true")
    ap.add_argument("--out-json", default=str(CS_DIR / "results/aime2025_gemma4_counterfactual_receipt.json"))
    ap.add_argument("--out-report", default=str(CS_DIR / "AIME_REPORT.md"))
    args = ap.parse_args()

    fold = not args.no_fold
    ds_path = Path(args.dataset)
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    problems = ds["problems"][args.start : args.start + args.limit]
    assert problems, "No problems selected"

    proto_sha = compute_protocol_sha256(args.budget, args.rf_toks, args.ctx, fold, py_rf_toks=args.py_rf_toks)
    out_json = Path(args.out_json)
    out_report = Path(args.out_report)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    done_by_id: dict[str, dict[str, Any]] = {}
    if args.resume and out_json.exists():
        prev = json.loads(out_json.read_text(encoding="utf-8"))
        for row in prev.get("per_problem", []):
            done_by_id[row["id"]] = row
        print(f"[RESUME] Loaded {len(done_by_id)} completed AIME problems", flush=True)

    if args.mock_session:
        session: Gemma4CounterfactualSession | MockAimeSession = MockAimeSession(ctx_cap=args.ctx, fold=fold)
    else:
        session = Gemma4CounterfactualSession(
            session_bin=args.session_bin,
            model_path=args.model,
            ctx_cap=args.ctx,
            fold=fold,
        )

    t0 = time.time()
    try:
        for i, prob in enumerate(problems, 1):
            pid = prob["id"]
            if pid in done_by_id:
                print(f"[AIME] [{i:02d}/{len(problems):02d}] SKIP (cached) {pid}", flush=True)
                continue
            gold = int(prob["answer"])
            raw_p = prob["raw_prompt"]

            r0 = run_arm0_vanilla(session, raw_p, args.budget)
            r1, r2 = run_arm1_and_arm2_flat(session, raw_p, args.budget, args.rf_toks)
            r3a, r3b = run_arm3_minsky_counterfactual(
                session, raw_p, args.budget, args.rf_toks, py_rf_toks=args.py_rf_toks, py_timeout_s=args.py_timeout
            )

            for r in (r0, r1, r2, r3a, r3b):
                r["correct"] = (r["final_pred"] == gold)
            r2["oracle_correct"] = gold in r2["candidates"]
            r3a["oracle_correct"] = gold in r3a["candidates"]
            r3b["oracle_correct"] = gold in r3b["candidates"]

            done_by_id[pid] = {
                "id": pid,
                "index": prob["index"],
                "gold": gold,
                "prompt_sha256": prob["prompt_sha256"],
                "Arm0": r0,
                "Arm1": r1,
                "Arm2": r2,
                "Arm3A": r3a,
                "Arm3B": r3b,
            }

            print(
                f"[{i:02d}/{len(problems):02d}] {pid} gold={gold:03d} | "
                f"A0={str(r0['final_pred']):>4s}({'OK' if r0['correct'] else 'NO'}) | "
                f"A1={str(r1['final_pred']):>4s}({'OK' if r1['correct'] else 'NO'}) | "
                f"A2={str(r2['final_pred']):>4s}({'OK' if r2['correct'] else 'NO'},att={r2['num_attempts']},kv={r2['peak_kv_tokens']}) | "
                f"3A={str(r3a['final_pred']):>4s}({'OK' if r3a['correct'] else 'NO'},br={r3a['num_branches']},kv={r3a['peak_kv_tokens']}) | "
                f"3B={str(r3b['final_pred']):>4s}({'OK' if r3b['correct'] else 'NO'},{r3b['vote_rule']})",
                flush=True,
            )

            ordered = [done_by_id[p["id"]] for p in problems if p["id"] in done_by_id]
            receipt = {
                "protocol_version": PROTOCOL_VERSION,
                "protocol_sha256": proto_sha,
                "prereg_sha256": _sha256_file(CS_DIR / "PREREG_COUNTERFACTUAL.md"),
                "dataset_sha256": ds["dataset_sha256"],
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "total_wall_s": round(time.time() - t0, 2),
                "completed": len(ordered),
                "target_total": len(problems),
                "config": {
                    "model_path": args.model,
                    "session_bin": args.session_bin,
                    "session_bin_sha256": _sha256_file(Path(args.session_bin)) if not args.mock_session else "",
                    "ctx_cap": session.ctx_cap,
                    "fold": session.fold_enabled,
                    "budget": args.budget,
                    "rf_toks": args.rf_toks,
                    "py_rf_toks": args.py_rf_toks,
                    "py_timeout_s": args.py_timeout,
                },
                "summary": summarize_suite_a(ordered),
                "per_problem": ordered,
            }
            out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            out_report.write_text(render_aime_report(receipt), encoding="utf-8")

        ordered = [done_by_id[p["id"]] for p in problems if p["id"] in done_by_id]
        summ = summarize_suite_a(ordered)
        arms = summ["arms"]
        print(
            f"\n[SUITE A COMPLETE] n={summ['n_problems']} | "
            f"A0={arms['Arm0']['correct']}/{summ['n_problems']} | "
            f"A1={arms['Arm1']['correct']}/{summ['n_problems']} | "
            f"A2={arms['Arm2']['correct']}/{summ['n_problems']} (orc={arms['Arm2']['oracle_correct']}) | "
            f"3A={arms['Arm3A']['correct']}/{summ['n_problems']} (orc={arms['Arm3A']['oracle_correct']}) | "
            f"3B={arms['Arm3B']['correct']}/{summ['n_problems']} (orc={arms['Arm3B']['oracle_correct']})",
            flush=True,
        )
    finally:
        session.close()


if __name__ == "__main__":
    main()
