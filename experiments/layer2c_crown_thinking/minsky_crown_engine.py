"""minsky_crown_engine.py — Layer 2c Decisive 5-Arm (A/B/C/D/E) Anti-Cheat Engine (Amendment 2).

Incorporates every Engineering Review rigor fix BEFORE GPU execution:
  1. **Unified Decoder & Seeded Sampler (`_decode_from_live_cache`)** across ALL 5 arms (A, B, C, D, E):
       - Eliminates decoder mismatch between Minsky rollback and Flat multi-turn retry!
       - Deterministic per-attempt `torch.Generator` seeding for paired comparability.
  2. **Strict 5-Arm Separation (`run_code_arm`):**
       - Arm A (`single_attempt`):        K=1 greedy baseline.
       - Arm B (`flat_cached_retry`):     K=4 full-history cached multi-turn retry (ZERO 3,500-char truncation!).
       - Arm C (`clean_fresh_prefill`):   K=4 clean retry (evict failed attempt, inject 1-line `<minsky_ret>`,
                                          fresh full prefill from scratch) -> isolates clean-retry reasoning value (`C vs B`).
       - Arm D (`clean_rollback`):        K=4 IDENTICAL retry input token IDs as Arm C, restored from `HYBRID_Q8`
                                          (or `exact`) checkpoint -> isolates rollback time/memory savings (`D vs C`),
                                          strictly counting `fallback_full_prefill_count` and NEVER crediting
                                          `base_prefill_toks_saved` on fallbacks!
       - Arm E (`specialist_rollback`):   Arm D with trained `E_code_think` LoRA specialist -> isolates specialist lift (`E vs D`).
     ALL 5 arms see ONLY `public_test_cases` inside attempts 1..K and are graded strictly on BOTH
     `public_test_cases` AND hidden `private_test_cases` after final commit!
  3. **Strict Gold-Free Math Self-Check Verifier:**
       - Explicitly distinguishes `PASSED_SELF_CHECK`, `FAILED_SELF_CHECK`, and `UNCHECKED_NO_SCRIPT`
         (NEVER silently accepting an unchecked answer as verified!).
  4. **Honest `pass@1` + `maj@K` Suite:**
       - Transparent same-compute `pass@1` and `maj@K` (clipped-branch pruned SymPy/MC voting).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
L2B_DIR = EXP_DIR.parent / "layer2b_nvme_experts"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(L2B_DIR))

from minsky_cache import feed_tokens_to_cache, get_cache_seq_len, restore_cache, snapshot_cache
from tasks_and_verifiers import extract_final_answer
from train_layer2b_specialist import (
    SPECIALIST_SYSTEM_PROMPTS,
    _strip_think_for_verify,
    format_prompt_ids,
    verify_math_symbolic,
    verify_mc_letter,
)

MATH_SELF_CHECK_SYSTEM_PROMPT = (
    "You are E_math, an Olympiad and competition mathematics specialist. "
    "Derive rigorously step by step. Before giving your final answer, you MUST write ONE concise ```python ... ``` "
    "verification script (using standard Python / math / fractions / sympy) that checks your derived result "
    "directly against the problem's equations or small cases using `assert`. "
    "End your response with FINAL_ANSWER: <exact_answer>."
)


def extract_python_block(pred_text: str, *, require_think_close: bool = False) -> str | None:
    tail = _strip_think_for_verify(pred_text, require_think_close=require_think_close)
    if not tail:
        return None
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", tail, flags=re.DOTALL)
    return blocks[-1].strip() if blocks else None


def verify_python_io_detailed(
    pred_text: str,
    tests_json: str,
    *,
    metadata: Any = None,
    timeout_s: float = 2.5,
    max_tests: int = 24,
) -> tuple[bool, str]:
    """Deterministic sandbox verifier returning `(passed, concise_1line_diagnostic)`."""
    code = extract_python_block(pred_text)
    if not code:
        return False, "NO_CODE_BLOCK: Output must include a complete ```python ... ``` solution after </think>."
    try:
        tests = json.loads(tests_json) if isinstance(tests_json, str) else tests_json
    except Exception:
        return False, "BAD_TEST_JSON"
    if not isinstance(tests, list) or not tests:
        return False, "NO_TESTS"

    tests = tests[:max_tests]
    meta_obj: dict[str, Any] = {}
    if isinstance(metadata, dict):
        meta_obj = metadata
    elif isinstance(metadata, str) and metadata.strip():
        try:
            parsed_m = json.loads(metadata)
            if isinstance(parsed_m, dict):
                meta_obj = parsed_m
        except Exception:
            pass
    func_name = str(meta_obj.get("func_name", "")).strip()
    first_tt = str(tests[0].get("testtype", "stdin")).strip().lower() if isinstance(tests[0], dict) else "stdin"

    if first_tt == "functional":
        preamble = (
            "from typing import *\n"
            "import math, collections, heapq, bisect, itertools, functools, string, re, json, sys\n"
            "from collections import Counter, defaultdict, deque\n"
            "if hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n\n"
        )
        runner = (
            "\n\n# --- LCB Functional Diagnostic Harness ---\n"
            f"_FUNC_NAME = {func_name!r}\n"
            f"_TESTS = {json.dumps(tests)}\n"
            "_fn = None\n"
            "if 'Solution' in globals():\n"
            "    _sol = Solution()\n"
            "    if _FUNC_NAME and hasattr(_sol, _FUNC_NAME):\n"
            "        _fn = getattr(_sol, _FUNC_NAME)\n"
            "    else:\n"
            "        _meths = [m for m in dir(_sol) if not m.startswith('_') and callable(getattr(_sol, m))]\n"
            "        if _meths: _fn = getattr(_sol, _meths[0])\n"
            "if _fn is None and _FUNC_NAME and _FUNC_NAME in globals():\n"
            "    _fn = globals()[_FUNC_NAME]\n"
            "if _fn is None:\n"
            "    print('__DIAG__:MISSING_FUNC')\n"
            "    sys.exit(2)\n"
            "for _idx, _tc in enumerate(_TESTS):\n"
            "    _lines = [ln for ln in str(_tc['input']).splitlines() if ln.strip() != '']\n"
            "    _args = [json.loads(ln) for ln in _lines]\n"
            "    _exp = json.loads(str(_tc['output']).strip())\n"
            "    _got = _fn(*_args)\n"
            "    if _got != _exp:\n"
            "        print(f'__DIAG__:WRONG_ANSWER test {_idx+1}: input={str(_args)[:80]} expected={str(_exp)[:60]} got={str(_got)[:60]}')\n"
            "        sys.exit(1)\n"
            "print('__LCB_FUNC_PASS__')\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(preamble + code + runner)
            script_path = tf.name
        try:
            total_to = max(6.0, timeout_s * min(len(tests), 6))
            res = subprocess.run([sys.executable, script_path], capture_output=True, text=True, timeout=total_to)
            if res.returncode == 0 and "__LCB_FUNC_PASS__" in res.stdout:
                return True, "PASS"
            for ln in res.stdout.splitlines():
                if ln.startswith("__DIAG__:"):
                    return False, ln[len("__DIAG__:") :]
            err_tail = (res.stderr.strip().splitlines() or ["unknown error"])[-1][:140]
            return False, f"RUNTIME_ERR: {err_tail}"
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT: Solution exceeded time limit (optimize time complexity)."
        finally:
            Path(script_path).unlink(missing_ok=True)

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write("import sys\nif hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n" + code)
        script_path = tf.name
    try:
        checked = 0
        for idx, tc in enumerate(tests):
            if not isinstance(tc, dict) or "input" not in tc or "output" not in tc:
                continue
            checked += 1
            try:
                res = subprocess.run(
                    [sys.executable, script_path],
                    input=str(tc["input"]),
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            except subprocess.TimeoutExpired:
                return False, f"TIMEOUT on test {idx+1}: optimize algorithm complexity or avoid slow I/O."
            if res.returncode != 0:
                err_tail = (res.stderr.strip().splitlines() or ["nonzero exit"])[-1][:140]
                return False, f"RUNTIME_ERR on test {idx+1}: {err_tail}"
            got = res.stdout.strip()
            exp = str(tc["output"]).strip()
            if got != exp:
                return False, f"WRONG_ANSWER on test {idx+1}: input={str(tc['input']).strip()[:60]!r} expected={exp[:60]!r} got={got[:60]!r}"
        return (checked > 0), ("PASS" if checked > 0 else "NO_TESTS")
    finally:
        Path(script_path).unlink(missing_ok=True)


def verify_lcb_official_hidden(
    pred_text: str,
    item: dict[str, Any],
    *,
    timeout_s: float = 2.5,
) -> tuple[bool, bool, bool, str]:
    """Official anti-cheat LiveCodeBench grader: checks BOTH public AND hidden `private_test_cases`!"""
    meta = item.get("metadata")
    pub = item.get("public_test_cases") or item.get("tests") or "[]"
    priv = item.get("private_test_cases")
    assert priv, f"ANTI-CHEAT ASSERTION FAILED: item {item.get('id')} is missing hidden private_test_cases!"
    pub_ok, pub_diag = verify_python_io_detailed(pred_text, pub, metadata=meta, timeout_s=timeout_s, max_tests=12)
    priv_ok, priv_diag = verify_python_io_detailed(pred_text, priv, metadata=meta, timeout_s=timeout_s, max_tests=24)
    all_ok = bool(pub_ok and priv_ok)
    diag = "PASS_ALL" if all_ok else (f"PRIV_FAIL:{priv_diag}" if pub_ok else f"PUB_FAIL:{pub_diag}")
    return all_ok, pub_ok, priv_ok, diag


def verify_math_self_check_sandbox(pred_text: str, *, timeout_s: float = 3.0) -> tuple[bool, str, str]:
    """100% GOLD-FREE math self-check verifier (Amendment 2: strict 3-way status!).

    NEVER receives or inspects gold answer.
    Returns `(passed_verified, status, concise_1line_diag)` where `status` is strictly one of:
      - `PASSED_SELF_CHECK`: Python check script ran cleanly (rc=0, no mismatch) AND FINAL_ANSWER present.
      - `FAILED_SELF_CHECK`: Python check script raised AssertionError/runtime/timeout or printed mismatch,
                             or FINAL_ANSWER missing.
      - `UNCHECKED_NO_SCRIPT`: No Python verification script was emitted -> `passed_verified=False`!
    """
    code = extract_python_block(pred_text)
    if not code:
        ans = canonicalize_math_answer(pred_text)
        if ans is None:
            return False, "FAILED_SELF_CHECK", "NO_FINAL_ANSWER: Output was clipped or omitted FINAL_ANSWER: <exact_answer>."
        return False, "UNCHECKED_NO_SCRIPT", "UNCHECKED_NO_SCRIPT: Must include a ```python ... assert ... ``` verification block before FINAL_ANSWER."

    wrapper = (
        "import math, fractions, itertools, functools, collections, sys\n"
        "if hasattr(sys, 'set_int_max_str_digits'): sys.set_int_max_str_digits(0)\n"
        + code
        + "\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(wrapper)
        script_path = tf.name
    try:
        res = subprocess.run([sys.executable, script_path], capture_output=True, text=True, timeout=timeout_s)
        if res.returncode != 0:
            err_tail = (res.stderr.strip().splitlines() or ["assertion/runtime error"])[-1][:160]
            return False, "FAILED_SELF_CHECK", f"SELF_CHECK_FAILED: {err_tail}"
        out_u = res.stdout.upper()
        if "VERIFY_FAIL" in out_u or "MISMATCH" in out_u:
            line = (res.stdout.strip().splitlines() or ["mismatch"])[-1][:140]
            return False, "FAILED_SELF_CHECK", f"SELF_CHECK_MISMATCH: {line}"
        ans = canonicalize_math_answer(pred_text)
        if ans is None:
            return False, "FAILED_SELF_CHECK", "NO_FINAL_ANSWER: Self-check ran, but missing FINAL_ANSWER: <exact_answer>."
        return True, "PASSED_SELF_CHECK", "SELF_CHECK_PASS"
    except subprocess.TimeoutExpired:
        return False, "FAILED_SELF_CHECK", "SELF_CHECK_TIMEOUT: Verification script exceeded 3s."
    finally:
        Path(script_path).unlink(missing_ok=True)


def canonicalize_math_answer(pred_text: str, *, require_think_close: bool = False) -> str | None:
    tail = _strip_think_for_verify(pred_text, require_think_close=require_think_close)
    if not tail:
        return None
    cand = extract_final_answer(tail)
    if cand is None:
        m = re.findall(r"\\boxed\{([^{}]+)\}", tail)
        cand = m[-1].strip() if m else None
    if cand is None:
        return None
    c = cand.replace(",", "").replace("$", "").strip().rstrip(".")
    try:
        from fractions import Fraction

        if "/" in c and all(p.lstrip("+-").isdigit() for p in c.split("/", 1)):
            fv = float(Fraction(c))
        else:
            fv = float(c)
        if abs(fv - round(fv)) < 1e-9:
            return str(int(round(fv)))
        return f"{fv:.8g}"
    except Exception:
        pass
    try:
        import sympy as sp

        expr = sp.simplify(sp.sympify(c))
        if expr.is_number and expr.is_real:
            fv = float(expr.evalf())
            if abs(fv - round(fv)) < 1e-9:
                return str(int(round(fv)))
            return f"{fv:.8g}"
        return str(expr)
    except Exception:
        return c.lower()


def extract_mc_letter(pred_text: str, *, require_think_close: bool = False) -> str | None:
    tail = _strip_think_for_verify(pred_text, require_think_close=require_think_close)
    if not tail:
        return None
    cand = extract_final_answer(tail)
    if cand is not None:
        m = re.search(r"\b([A-J])\b", cand.upper())
        if m:
            return m.group(1)
    m2 = re.findall(r"(?:answer(?:\s+is)?|choice(?:\s+is)?|option)\s*[:\-]?\s*\(?([A-J])\)?", tail, flags=re.IGNORECASE)
    if m2:
        return m2[-1].upper()
    m3 = re.findall(r"\\boxed\{\(?([A-J])\)?\}", tail)
    if m3:
        return m3[-1].upper()
    return None


def vote_maj_k_candidates(
    completions: list[tuple[str, bool]],
    *,
    mode: str = "math",
) -> tuple[str, dict[str, Any]]:
    finished = [(txt, eos) for txt, eos in completions if eos]
    pool = finished if finished else completions
    extractor = canonicalize_math_answer if mode == "math" else extract_mc_letter

    buckets: dict[str, list[str]] = {}
    counts: Counter[str] = Counter()
    for txt, eos in pool:
        key = extractor(txt)
        if key is None:
            continue
        w = 2 if eos else 1
        counts[key] += w
        buckets.setdefault(key, []).append(txt)

    if not counts:
        return pool[0][0], {"pruned_clipped": len(completions) - len(finished), "unique_answers": 0, "top_votes": 0}
    best_key, best_w = counts.most_common(1)[0]
    return buckets[best_key][0], {
        "pruned_clipped": len(completions) - len(finished),
        "unique_answers": len(counts),
        "winning_key": best_key,
        "top_votes": best_w,
        "total_weight": sum(counts.values()),
    }


vote_fork_join_candidates = vote_maj_k_candidates


def _lcp_len(seqs: list[list[int]]) -> int:
    if not seqs:
        return 0
    lim = min(len(s) for s in seqs)
    i = 0
    while i < lim and all(s[i] == seqs[0][i] for s in seqs[1:]):
        i += 1
    return i


def _split_prompt_for_rollback(
    tokenizer: Any,
    sys_prompt: str,
    user_prompt: str,
    *,
    enable_thinking: bool = True,
) -> tuple[list[int], list[int]]:
    base_user = user_prompt.rstrip() + "\n"
    ids_base = format_prompt_ids(tokenizer, sys_prompt, base_user, enable_thinking=enable_thinking)
    ids_p1 = format_prompt_ids(tokenizer, sys_prompt, base_user + "\n[Minsky", enable_thinking=enable_thinking)
    ids_p2 = format_prompt_ids(tokenizer, sys_prompt, base_user + "\n<minsky_ret", enable_thinking=enable_thinking)
    lcp = _lcp_len([ids_base, ids_p1, ids_p2])
    lcp = max(1, min(lcp, len(ids_base) - 1))
    prefix_ids = ids_base[:lcp]
    close_ids = ids_base[lcp:]
    assert prefix_ids + close_ids == ids_base
    return prefix_ids, close_ids


def build_clean_retry_prompt_ids(
    tokenizer: Any,
    sys_prompt: str,
    base_user_prompt: str,
    diagnostics: list[str],
    *,
    enable_thinking: bool = True,
    domain: str = "code",
) -> list[int]:
    """Canonical retry prompt builder shared IDENTICALLY by Arm C (fresh prefill) and Arm D/E (rollback)!"""
    base_user = base_user_prompt.rstrip() + "\n"
    if not diagnostics:
        return format_prompt_ids(tokenizer, sys_prompt, base_user, enable_thinking=enable_thinking)
    hints = "\n".join(
        f'<minsky_ret handle="h_{i+1}">Attempt {i+1} rolled back: {d}</minsky_ret>'
        for i, d in enumerate(diagnostics)
    )
    if domain == "math":
        tail_instr = "\nRe-derive cleanly from scratch, verify with a ```python ... assert ... ``` block, and end with FINAL_ANSWER: <exact_answer>."
    else:
        tail_instr = "\nDerive a clean, bug-free solution fixing the exact failure above."
    hint_block = (
        "\n[Minsky Verified Rollback Hints — prior broken attempts evicted from KV]:\n"
        + hints
        + tail_instr
    )
    return format_prompt_ids(tokenizer, sys_prompt, base_user + hint_block, enable_thinking=enable_thinking)


def _format_multiturn_ids(tokenizer: Any, msgs: list[dict[str, str]], *, enable_thinking: bool) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            p_ids = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            p_ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        return list(p_ids) if isinstance(p_ids, list) else list(p_ids["input_ids"])
    return tokenizer.encode("\n".join(m["content"] for m in msgs), add_special_tokens=True)


@torch.no_grad()
def _decode_from_live_cache(
    model: Any,
    live_cache: Any,
    first_logits: torch.Tensor,
    start_pos: int,
    *,
    eos_ids: set[int],
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: float = 0.95,
    device: torch.device,
    seed: int = 42,
) -> tuple[list[int], bool, int, Any]:
    """Unified, seeded decoder used IDENTICALLY across ALL 5 arms (A, B, C, D, E)!"""
    gen_ids: list[int] = []
    hit_eos = False
    cur_logits = first_logits
    cur_cache = live_cache
    cur_pos = start_pos
    rng_gen = torch.Generator(device=device)
    rng_gen.manual_seed(int(seed))

    for _ in range(max_new_tokens):
        logits_f32 = cur_logits.float()
        if temperature <= 0.0:
            next_id = int(torch.argmax(logits_f32).item())
        else:
            scaled = logits_f32 / temperature
            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cum_probs > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
                probs = F.softmax(sorted_logits, dim=-1)
                sampled = int(torch.multinomial(probs, num_samples=1, generator=rng_gen).item())
                next_id = int(sorted_idx[sampled].item())
            else:
                probs = F.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1, generator=rng_gen).item())

        if next_id in eos_ids:
            hit_eos = True
            break
        gen_ids.append(next_id)

        inp = torch.tensor([[next_id]], dtype=torch.long, device=device)
        cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
        pos_ids = cache_pos.unsqueeze(0)
        kw = {
            "input_ids": inp,
            "past_key_values": cur_cache,
            "cache_position": cache_pos,
            "position_ids": pos_ids,
            "use_cache": True,
        }
        try:
            out = model(**kw, logits_to_keep=1)
        except TypeError:
            out = model(**kw)
        cur_logits = out.logits[0, -1, :]
        cur_cache = out.past_key_values
        cur_pos += 1

    return gen_ids, hit_eos, cur_pos, cur_cache


@torch.no_grad()
def run_code_arm(
    model: Any,
    tokenizer: Any,
    item: dict[str, Any],
    *,
    mode: str,
    max_attempts: int = 4,
    max_new_tokens: int = 3584,
    enable_thinking: bool = True,
    snap_fmt: str = "hybrid_q8",
    base_seed: int = 2026,
    prefix_context: str = "",
    delta_step_by_step: bool = False,
) -> dict[str, Any]:
    """Unified 5-Arm LiveCodeBench Execution Engine (Arms A, B, C, D, E).

    Modes:
      - `single` (Arm A):              K=1 greedy attempt.
      - `flat_cached` (Arm B):         Full-history multi-turn retry (ZERO 3,500-char truncation!), exact same decoder!
      - `clean_fresh` (Arm C):         Clean retry (discard failed attempt + 1-line `<minsky_ret>`), fresh full prefill!
      - `clean_rollback` (Arm D / E):  IDENTICAL retry input token IDs as Arm C, restored via `restore_cache` (`HYBRID_Q8`
                                       or `exact`), strictly tracking fallbacks and true saved prefill tokens!
    """
    assert mode in ("single", "flat_cached", "clean_fresh", "clean_rollback"), f"Unknown mode: {mode}"
    t0 = time.time()
    device = next(model.parameters()).device
    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    eos = getattr(tokenizer, "eos_token_id", None)
    eos_ids = {eos} if isinstance(eos, int) else (set(eos) if eos else set())

    sys_p = SPECIALIST_SYSTEM_PROMPTS["E_code"]
    full_user_prompt = (prefix_context + "\n\n" + item["prompt"]) if prefix_context else item["prompt"]
    public_tests = item.get("public_test_cases") or item.get("tests") or "[]"
    meta = item.get("metadata")

    effective_attempts = 1 if mode == "single" else max_attempts
    diagnostics: list[str] = []
    peak_kv = 0
    total_gen = 0
    input_tokens_processed = 0
    prefill_ms_total = 0.0
    restore_ms_total = 0.0
    rollbacks = 0
    fallback_full_prefill_count = 0
    base_prefill_toks_saved = 0
    snap_bytes = 0
    att1_txt = ""
    committed_txt = ""
    pub_passed = False
    passed_at = 0
    retry_input_hashes: list[int] = []

    live_cache = None
    clean_snap = None
    prefix_ids: list[int] = []
    close_ids: list[int] = []
    flat_msgs: list[dict[str, str]] = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": full_user_prompt.rstrip() + "\n"},
    ]

    if mode == "clean_rollback":
        prefix_ids, close_ids = _split_prompt_for_rollback(
            tokenizer, sys_p, full_user_prompt, enable_thinking=enable_thinking
        )
        t_pf = time.perf_counter()
        _l0, live_cache = feed_tokens_to_cache(
            model, prefix_ids, None, start_pos=0, device=device, step_by_step=False
        )
        prefill_ms_total += (time.perf_counter() - t_pf) * 1000.0
        input_tokens_processed += len(prefix_ids)
        clean_snap = snapshot_cache(live_cache, saved_pos=len(prefix_ids), fmt=snap_fmt)
        snap_bytes = int(clean_snap.total_bytes)
        del _l0

    for att in range(1, effective_attempts + 1):
        if mode in ("single", "clean_fresh"):
            p_ids = build_clean_retry_prompt_ids(
                tokenizer, sys_p, full_user_prompt, diagnostics, enable_thinking=enable_thinking, domain="code"
            )
            retry_input_hashes.append(hash(tuple(p_ids)))
            t_pf = time.perf_counter()
            first_logits, live_cache = feed_tokens_to_cache(
                model, p_ids, None, start_pos=0, device=device, step_by_step=False
            )
            prefill_ms_total += (time.perf_counter() - t_pf) * 1000.0
            input_tokens_processed += len(p_ids)
            start_pos = len(p_ids)

        elif mode == "flat_cached":
            # Full-history cached multi-turn retry (ZERO 3,500-char truncation! Exact same decoder!)
            p_ids = _format_multiturn_ids(tokenizer, flat_msgs, enable_thinking=enable_thinking)
            retry_input_hashes.append(hash(tuple(p_ids)))
            t_pf = time.perf_counter()
            first_logits, live_cache = feed_tokens_to_cache(
                model, p_ids, None, start_pos=0, device=device, step_by_step=False
            )
            prefill_ms_total += (time.perf_counter() - t_pf) * 1000.0
            input_tokens_processed += len(p_ids)
            start_pos = len(p_ids)

        else:  # clean_rollback (Arm D / E)
            expected_full = build_clean_retry_prompt_ids(
                tokenizer, sys_p, full_user_prompt, diagnostics, enable_thinking=enable_thinking, domain="code"
            )
            retry_input_hashes.append(hash(tuple(expected_full)))
            if att == 1:
                assert expected_full == prefix_ids + close_ids
                t_pf = time.perf_counter()
                first_logits, live_cache = feed_tokens_to_cache(
                    model, close_ids, live_cache, start_pos=len(prefix_ids), device=device, step_by_step=delta_step_by_step
                )
                prefill_ms_total += (time.perf_counter() - t_pf) * 1000.0
                input_tokens_processed += len(close_ids)
                start_pos = len(expected_full)
            else:
                if expected_full[: len(prefix_ids)] == prefix_ids and live_cache is not None and clean_snap is not None:
                    # TRUE O(1) checkpoint restore + delta-only feed!
                    restore_ms_total += restore_cache(live_cache, clean_snap, device=device)
                    rollbacks += 1
                    cur_len = get_cache_seq_len(live_cache)
                    if cur_len > 0:
                        assert cur_len == clean_snap.saved_pos, f"Rollback len mismatch: {cur_len} != {clean_snap.saved_pos}"
                    delta_ids = expected_full[len(prefix_ids) :]
                    t_pf = time.perf_counter()
                    first_logits, live_cache = feed_tokens_to_cache(
                        model, delta_ids, live_cache, start_pos=len(prefix_ids), device=device, step_by_step=delta_step_by_step
                    )
                    prefill_ms_total += (time.perf_counter() - t_pf) * 1000.0
                    input_tokens_processed += len(delta_ids)
                    # ONLY credit saved prefix tokens when true rollback actually succeeded!
                    base_prefill_toks_saved += len(prefix_ids)
                    start_pos = len(expected_full)
                else:
                    # Honest fallback accounting: NEVER inflate base_prefill_toks_saved!
                    fallback_full_prefill_count += 1
                    t_pf = time.perf_counter()
                    first_logits, live_cache = feed_tokens_to_cache(
                        model, expected_full, None, start_pos=0, device=device, step_by_step=False
                    )
                    prefill_ms_total += (time.perf_counter() - t_pf) * 1000.0
                    input_tokens_processed += len(expected_full)
                    start_pos = len(expected_full)

        temp = 0.0 if att == 1 else 0.6
        comp, _hit_eos, end_pos, live_cache = _decode_from_live_cache(
            model,
            live_cache,
            first_logits,
            start_pos,
            eos_ids=eos_ids,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_p=0.95,
            device=device,
            seed=base_seed + att * 97,
        )
        total_gen += len(comp)
        peak_kv = max(peak_kv, end_pos)
        txt = tokenizer.decode(comp, skip_special_tokens=True)
        if att == 1:
            att1_txt = txt
        committed_txt = txt

        # Free single-turn cache for non-rollback modes before next turn
        if mode != "clean_rollback":
            del live_cache
            live_cache = None

        pub_ok, diag = verify_python_io_detailed(txt, public_tests, metadata=meta, max_tests=12)
        if pub_ok:
            pub_passed = True
            passed_at = att
            break
        # Real Minsky scoped frame return: evict 100% of raw <think> scratchpad, preserve ONLY compact code + 1-line diag!
        prev_code = extract_python_block(txt)
        if prev_code:
            compact_diag = f"{diag}\nPrior buggy code (think evicted):\n```python\n{prev_code[:1000]}\n```"
        else:
            compact_diag = f"{diag} (Prior attempt clipped before writing code — keep reasoning concise and output ```python ... ``` promptly.)"
        diagnostics.append(compact_diag)
        if mode == "flat_cached":
            # Full un-truncated history (NO txt[-3500:] cap!)
            flat_msgs.append({"role": "assistant", "content": txt})
            flat_msgs.append({"role": "user", "content": f"Your solution failed sample test: {diag}\nPlease fix it and output a corrected ```python ... ``` solution."})

    if live_cache is not None:
        del live_cache

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0

    # OFFICIAL ANTI-CHEAT GRADING on HIDDEN private_test_cases (+ public)!
    p1_all, p1_pub, p1_priv, _ = verify_lcb_official_hidden(att1_txt, item)
    if passed_at == 1 or committed_txt == att1_txt:
        fin_all, fin_pub, fin_priv, fin_diag = p1_all, p1_pub, p1_priv, ("PASS_ALL" if p1_all else "FAIL")
    else:
        fin_all, fin_pub, fin_priv, fin_diag = verify_lcb_official_hidden(committed_txt, item)

    return {
        "id": item["id"],
        "mode": mode,
        "correct": bool(fin_all),
        "pass_at_1": bool(p1_all),
        "public_passed": bool(fin_pub),
        "private_passed": bool(fin_priv),
        "attempts_used": passed_at if pub_passed else effective_attempts,
        "rollbacks": rollbacks,
        "fallback_full_prefill_count": fallback_full_prefill_count,
        "verified_true_rollback": (mode == "clean_rollback" and fallback_full_prefill_count == 0),
        "snap_bytes": snap_bytes,
        "restore_ms_total": round(restore_ms_total, 3),
        "prefill_ms_total": round(prefill_ms_total, 2),
        "input_tokens_processed": input_tokens_processed,
        "base_prefill_toks_saved": base_prefill_toks_saved,
        "peak_kv": peak_kv,
        "peak_vram_mb": peak_vram_mb,
        "total_gen_toks": total_gen,
        "retry_input_hashes": retry_input_hashes,
        "final_hidden_diag": fin_diag,
        "public_diagnostics": diagnostics,
        "wall_s": round(time.time() - t0, 2),
    }


# Clean wrappers preserving backward compatibility while using unified 5-arm engine!
def run_minsky_verified_backtrack(model: Any, tokenizer: Any, item: dict[str, Any], **kw) -> dict[str, Any]:
    return run_code_arm(model, tokenizer, item, mode="clean_rollback", **kw)


def run_clean_fresh_prefill_baseline(model: Any, tokenizer: Any, item: dict[str, Any], **kw) -> dict[str, Any]:
    return run_code_arm(model, tokenizer, item, mode="clean_fresh", **kw)


def run_flat_retry_baseline(model: Any, tokenizer: Any, item: dict[str, Any], **kw) -> dict[str, Any]:
    return run_code_arm(model, tokenizer, item, mode="flat_cached", **kw)


@torch.no_grad()
def run_minsky_math_verified_backtrack(
    model: Any,
    tokenizer: Any,
    item: dict[str, Any],
    *,
    max_attempts: int = 3,
    max_new_tokens: int = 4096,
    enable_thinking: bool = True,
    snap_fmt: str = "hybrid_q8",
    base_seed: int = 2026,
) -> dict[str, Any]:
    """100% GOLD-FREE Minsky Verified Math Self-Check Backtrack (Amendment 2: strict UNCHECKED_NO_SCRIPT handling!)."""
    t0 = time.time()
    device = next(model.parameters()).device
    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    eos = getattr(tokenizer, "eos_token_id", None)
    eos_ids = {eos} if isinstance(eos, int) else (set(eos) if eos else set())

    sys_p = MATH_SELF_CHECK_SYSTEM_PROMPT
    prefix_ids, close_ids = _split_prompt_for_rollback(
        tokenizer, sys_p, item["prompt"], enable_thinking=enable_thinking
    )
    _logits_pref, live_cache = feed_tokens_to_cache(
        model, prefix_ids, None, start_pos=0, device=device, step_by_step=False
    )
    clean_snap = snapshot_cache(live_cache, saved_pos=len(prefix_ids), fmt=snap_fmt)
    snap_bytes = int(clean_snap.total_bytes)
    del _logits_pref

    diagnostics: list[str] = []
    peak_kv = len(prefix_ids) + len(close_ids)
    total_gen = 0
    restore_ms_total = 0.0
    rollbacks = 0
    fallback_full_prefill_count = 0
    base_prefill_toks_saved = 0
    att1_txt = ""
    committed_txt = ""
    final_check_status = "UNCHECKED_NO_SCRIPT"
    passed_at = 0

    for att in range(1, max_attempts + 1):
        expected_full = build_clean_retry_prompt_ids(
            tokenizer, sys_p, item["prompt"], diagnostics, enable_thinking=enable_thinking, domain="math"
        )
        if att == 1:
            first_logits, live_cache = feed_tokens_to_cache(
                model, close_ids, live_cache, start_pos=len(prefix_ids), device=device, step_by_step=True
            )
            start_pos = len(expected_full)
        else:
            if expected_full[: len(prefix_ids)] == prefix_ids:
                restore_ms_total += restore_cache(live_cache, clean_snap, device=device)
                rollbacks += 1
                cur_len = get_cache_seq_len(live_cache)
                if cur_len > 0:
                    assert cur_len == clean_snap.saved_pos
                delta_ids = expected_full[len(prefix_ids) :]
                first_logits, live_cache = feed_tokens_to_cache(
                    model, delta_ids, live_cache, start_pos=len(prefix_ids), device=device, step_by_step=True
                )
                base_prefill_toks_saved += len(prefix_ids)
                start_pos = len(expected_full)
            else:
                fallback_full_prefill_count += 1
                first_logits, live_cache = feed_tokens_to_cache(
                    model, expected_full, None, start_pos=0, device=device, step_by_step=False
                )
                start_pos = len(expected_full)

        temp = 0.0 if att == 1 else 0.65
        comp, _hit_eos, end_pos, live_cache = _decode_from_live_cache(
            model,
            live_cache,
            first_logits,
            start_pos,
            eos_ids=eos_ids,
            max_new_tokens=max_new_tokens,
            temperature=temp,
            top_p=0.95,
            device=device,
            seed=base_seed + att * 97,
        )
        total_gen += len(comp)
        peak_kv = max(peak_kv, end_pos)
        txt = tokenizer.decode(comp, skip_special_tokens=True)
        if att == 1:
            att1_txt = txt
        committed_txt = txt

        # Amendment 2: Strict 3-way check (`UNCHECKED_NO_SCRIPT` does NOT pass!)
        chk_ok, status, diag = verify_math_self_check_sandbox(txt)
        final_check_status = status
        if chk_ok:
            passed_at = att
            break
        diagnostics.append(diag)

    del live_cache

    gold = str(item.get("gold", ""))
    p1_ok = verify_math_symbolic(att1_txt, gold)
    fin_ok = p1_ok if committed_txt == att1_txt else verify_math_symbolic(committed_txt, gold)

    return {
        "id": item["id"],
        "correct": bool(fin_ok),
        "pass_at_1": bool(p1_ok),
        "attempts_used": passed_at if passed_at > 0 else max_attempts,
        "rollbacks": rollbacks,
        "fallback_full_prefill_count": fallback_full_prefill_count,
        "base_prefill_toks_saved": base_prefill_toks_saved,
        "final_check_status": final_check_status,
        "verified_self_check": (final_check_status == "PASSED_SELF_CHECK"),
        "snap_bytes": snap_bytes,
        "restore_ms_total": round(restore_ms_total, 3),
        "peak_kv": peak_kv,
        "total_gen_toks": total_gen,
        "self_check_diags": diagnostics,
        "wall_s": round(time.time() - t0, 2),
    }


@torch.no_grad()
def run_batched_maj_k_suite(
    model: Any,
    tokenizer: Any,
    expert_name: str,
    suite_name: str,
    items: list[dict[str, Any]],
    *,
    k_branches: int = 6,
    problems_per_batch: int = 2,
    max_new_tokens: int = 4096,
    temperature: float = 0.65,
    enable_thinking: bool = True,
    arm_tag: str = "crown",
) -> dict[str, Any]:
    """Transparent batched `pass@1` (greedy) + standard `maj@K` self-consistency (with clipped-branch pruning)."""
    t0 = time.time()
    device = next(model.parameters()).device
    model.eval()
    if getattr(model, "config", None) is not None and hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if isinstance(eos_id, int) else 0

    orig_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    sys_p = SPECIALIST_SYSTEM_PROMPTS[expert_name]
    mode = "mc" if expert_name == "E_stem" or (items and items[0].get("answer_type") == "mc_letter") else "math"
    verify_fn = verify_mc_letter if mode == "mc" else verify_math_symbolic

    p1_bs = max(4, min(12, problems_per_batch * max(2, k_branches)))
    pass1_txts: list[tuple[str, bool, int]] = []
    for bs in range(0, len(items), p1_bs):
        chunk = items[bs : bs + p1_bs]
        pl = [format_prompt_ids(tokenizer, sys_p, it["prompt"], enable_thinking=enable_thinking) for it in chunk]
        mp = max(len(p) for p in pl)
        in_ids = torch.full((len(chunk), mp), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(chunk), mp), dtype=torch.long, device=device)
        for i, p in enumerate(pl):
            in_ids[i, mp - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            attn[i, mp - len(p) :] = 1
        gen = model.generate(
            input_ids=in_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for i in range(len(chunk)):
            c = gen[i, mp:].tolist()
            he = isinstance(eos_id, int) and eos_id in c
            if he:
                c = c[: c.index(eos_id)]
            pass1_txts.append((tokenizer.decode(c, skip_special_tokens=True), he, len(c)))
        del in_ids, attn, gen

    all_branches: list[list[tuple[str, bool]]] = [[(t, he)] for t, he, _ in pass1_txts]
    total_toks = sum(ln for _, _, ln in pass1_txts)
    p1_toks = total_toks
    p1_eos = sum(1 for _, he, _ in pass1_txts if he)
    n_extra = max(0, k_branches - 1)
    if n_extra > 0:
        for bs in range(0, len(items), problems_per_batch):
            chunk = items[bs : bs + problems_per_batch]
            pl = [format_prompt_ids(tokenizer, sys_p, it["prompt"], enable_thinking=enable_thinking) for it in chunk]
            rep_pl = [p for p in pl for _ in range(n_extra)]
            mp = max(len(p) for p in rep_pl)
            in_ids = torch.full((len(rep_pl), mp), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(rep_pl), mp), dtype=torch.long, device=device)
            for i, p in enumerate(rep_pl):
                in_ids[i, mp - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
                attn[i, mp - len(p) :] = 1
            gen = model.generate(
                input_ids=in_ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            for ci in range(len(chunk)):
                for ki in range(n_extra):
                    row = ci * n_extra + ki
                    c = gen[row, mp:].tolist()
                    he = isinstance(eos_id, int) and eos_id in c
                    if he:
                        c = c[: c.index(eos_id)]
                    total_toks += len(c)
                    all_branches[bs + ci].append((tokenizer.decode(c, skip_special_tokens=True), he))
            del in_ids, attn, gen

    tokenizer.padding_side = orig_side

    records = []
    n_p1 = n_maj = n_or = n_eos = 0
    for idx, it in enumerate(items):
        gold = str(it.get("gold", ""))
        brs = all_branches[idx]
        p1_ok = verify_fn(brs[0][0], gold)
        or_ok = any(verify_fn(t, gold) for t, _ in brs)
        win_txt, vmeta = vote_maj_k_candidates(brs, mode=mode)
        maj_ok = verify_fn(win_txt, gold)
        n_p1 += int(p1_ok)
        n_maj += int(maj_ok)
        n_or += int(or_ok)
        n_eos += sum(1 for _, he in brs if he)
        records.append({
            "id": it["id"],
            "pass_at_1": bool(p1_ok),
            "maj_k_ok": bool(maj_ok),
            "oracle_pass_at_k": bool(or_ok),
            "vote_meta": vmeta,
        })

    n = max(1, len(items))
    wall_s = round(time.time() - t0, 2)
    avg_p1_tok = p1_toks / n
    res = {
        "arm": arm_tag,
        "expert": expert_name,
        "suite": suite_name,
        "n": len(items),
        "k_branches": k_branches,
        "max_new_tokens": max_new_tokens,
        "pass_at_1": round(n_p1 / n, 4),
        "pass_at_1_eos_rate": round(p1_eos / n, 4),
        "pass_at_1_avg_toks": round(avg_p1_tok, 1),
        "maj_k_acc": round(n_maj / n, 4),
        "oracle_pass_at_k": round(n_or / n, 4),
        "eos_rate": round(n_eos / max(1, len(items) * k_branches), 4),
        "avg_branch_toks": round(total_toks / max(1, len(items) * k_branches), 1),
        "wall_s": wall_s,
        "records": records,
    }
    print(
        f"[CROWN {arm_tag:14s}] {suite_name:18s} @{max_new_tokens}t | "
        f"pass@1={res['pass_at_1']*100:5.1f}% ({n_p1}/{len(items)}, eos={res['pass_at_1_eos_rate']*100:.0f}%, tok={avg_p1_tok:.0f}) | "
        f"maj@{k_branches}={res['maj_k_acc']*100:5.1f}% ({n_maj}/{len(items)}) | "
        f"oracle@{k_branches}={res['oracle_pass_at_k']*100:5.1f}% | wall={wall_s}s",
        flush=True,
    )
    return res


run_batched_fork_join_suite = run_batched_maj_k_suite
