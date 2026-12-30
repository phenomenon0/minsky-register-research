"""Local Q8 controls corresponding to the original Step 3 retention checks.

Use the same ordered MMLU-Pro STEM and LCB Lite subsets, prompts, token limits
and public-only retry policy. Decoding and forced finalization belong to the
caller's generator. Both graders require a visible </think> boundary here.
The older LCB extractor also accepted bare completions. Candidate execution
goes exclusively through the supplied isolation runner. Expected outputs stay
outside the worker, and only public failures can trigger or inform a retry.
"""

import hashlib
import json
import os
import re
from pathlib import Path

LAYER2B = Path(os.environ.get("MINSKY_LAYER2B_DIR", "/mnt/storage/scratch-minsky-v2/layer2b"))
STEM = (
    "You are E_stem, a PhD-level physics, chemistry, and biology reasoning specialist. "
    "Derive quantitatively from first principles, eliminate inconsistent options, and end with FINAL_ANSWER: <exact_answer>."
)
CODE = (
    "You are E_code, a competitive programming and algorithms specialist. "
    "Analyze constraints, edge cases, and time complexity carefully, then output a complete, bug-free Python 3 solution inside ```python ... ```."
)
MAX_TOKENS = 8192
TIMEOUT = 2.5
NO_CODE = "NO_CODE_BLOCK: Output must include a complete ```python ... ``` solution after </think>."


def _load(expert, suite, count):
    bundle = json.loads((LAYER2B / f"{expert}_bundle.json").read_bytes())
    rows = bundle["eval_suites"][suite][:count]
    if len(rows) != count or len({r["id"] for r in rows}) != count:
        raise ValueError(f"Expected {count} distinct {suite} rows")
    return rows


def _digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _visible(text):
    if "</think>" not in text:
        return ""
    tail = text.rsplit("</think>", 1)[1]
    if "<think>" in tail:
        return ""
    for token in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<eos>", "</s>"):
        tail = tail.replace(token, "")
    return tail.strip()


def _letter(tail):
    # Same precedence as minsky_crown_engine.extract_mc_letter.
    finals = re.findall(r"FINAL_ANSWER:\s*([^\n\r]+)", tail)
    if finals:
        first = re.search(r"\b([A-J])\b", finals[-1].upper())
        if first:
            return first[1]
    options = re.findall(
        r"(?:answer(?:\s+is)?|choice(?:\s+is)?|option)\s*[:\-]?\s*\(?([A-J])\)?", tail, re.I
    )
    if not options:
        options = re.findall(r"\\boxed\{\(?([A-J])\)?\}", tail)
    return options[-1].upper() if options else None


def _generate(generate, prompts, *, rf_toks, temp, seed):
    outputs = list(generate(prompts, max_tokens=MAX_TOKENS, rf_toks=rf_toks, temp=temp, seed=seed))
    if len(outputs) != len(prompts):
        raise ValueError("Generator returned a different number of responses than prompts")
    return outputs


def _mmlu(generate, rows):
    outputs = _generate(generate, [(STEM, r["prompt"]) for r in rows], rf_toks=256, temp=0.0, seed=2026)
    records = []
    for item, (text, tokens) in zip(rows, outputs):
        letter = _letter(_visible(text))
        ok = letter == item["gold"].strip().upper()
        records.append({
            "id": item["id"], "pass_at_1": ok, "correct": ok, "predicted": letter,
            "p1_visible_final": "</think>" in text, "p1_toks": tokens,
        })
    n = len(rows)
    return {
        "suite": "mmlu_pro_stem_eval", "n": n, "items_sha256": _digest(rows),
        "max_tokens": MAX_TOKENS, "reserved_finish_toks": 256,
        "pass_at_1": round(sum(r["correct"] for r in records) / n, 4),
        "pass_at_1_visible_rate": round(sum(r["p1_visible_final"] for r in records) / n, 4),
        "pass_at_1_avg_toks": round(sum(r["p1_toks"] for r in records) / n, 1),
        "records": records,
    }


def _cases(item, field, limit):
    raw = item[field]
    tests = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(tests, list) or not tests:
        raise ValueError(f"Missing {field} for {item['id']}")
    for case in tests[:limit]:
        if not {"input", "output"} <= case.keys() or case.get("testtype", "stdin") != item["testtype"]:
            raise ValueError(f"Invalid {field} case for {item['id']}")
    return tests[:limit]


# Provide real fd 0 to submissions that read input(), sys.stdin.buffer or os.read.
_STDIN = """import os, sys
with open('stdin.txt', 'rb') as _input:
    os.dup2(_input.fileno(), 0)
if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)
"""
_FUNCTION = """from typing import *
import math, collections, heapq, bisect, itertools, functools, string, re, json, sys
from collections import Counter, defaultdict, deque
if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)
"""
_CALL = """
with open('arguments.json', encoding='utf-8') as _fp:
    _name, _cases = json.load(_fp)
_fn = None
if 'Solution' in globals():
    _obj = Solution()
    _fn = getattr(_obj, _name, None)
    if _fn is None:
        _fn = next((getattr(_obj, k) for k in dir(_obj)
                    if not k.startswith('_') and callable(getattr(_obj, k))), None)
if _fn is None:
    _fn = globals().get(_name)
if _fn is None:
    raise ValueError('MISSING_FUNC')
for _args in _cases:
    _value = _fn(*_args)
    if isinstance(_value, tuple):
        raise TypeError('tuple cannot satisfy LCB list equality')
    print('__LCB_RESULT__' + json.dumps(_value, separators=(',', ':')))
"""


def _execute(isolated_run, code, files, timeout):
    rc, out, err, _ = isolated_run(code, timeout_s=timeout, files=files)
    if rc == 125:
        raise RuntimeError("Isolated grader unavailable: " + err[-250:])
    if rc == 124:
        return None, "TIMEOUT"
    if rc != 0:
        return None, "RUNTIME_ERR: " + (err.strip().splitlines() or ["nonzero exit"])[-1][:140]
    return out, None


def _functional(isolated_run, code, tests, metadata):
    meta = json.loads(metadata) if isinstance(metadata, str) else metadata
    args = [[json.loads(line) for line in c["input"].splitlines() if line.strip()] for c in tests]
    payload = json.dumps([meta["func_name"], args])
    timeout = max(6.0, TIMEOUT * min(len(tests), 6))
    out, err = _execute(isolated_run, _FUNCTION + code + "\n" + _CALL, {"arguments.json": payload}, timeout)
    if err:
        return err
    marker = "__LCB_RESULT__"
    results = [line[len(marker):] for line in out.splitlines() if line.startswith(marker)]
    if len(results) != len(tests):
        return "MISSING_OR_EXTRA_RESULTS"
    for idx, (value, test) in enumerate(zip(results, tests)):
        try:
            got = json.loads(value)
        except (ValueError, RecursionError):
            return "INVALID_RESULT_JSON"
        expected = json.loads(test["output"])
        if got != expected:
            return (f"WRONG_ANSWER test {idx+1}: input={str(args[idx])[:80]} "
                    f"expected={str(expected)[:60]} got={str(got)[:60]}")
    return None


def _grade(isolated_run, code, tests, item):
    if not code:
        return NO_CODE
    if item["testtype"] == "functional":
        return _functional(isolated_run, code, tests, item["metadata"])
    if item["testtype"] != "stdin":
        raise ValueError(f"Unsupported LCB format for {item['id']}")
    for n, test in enumerate(tests, 1):
        out, err = _execute(isolated_run, _STDIN + code, {"stdin.txt": test["input"]}, TIMEOUT)
        if err == "TIMEOUT":
            return f"TIMEOUT on test {n}: optimize algorithm complexity or avoid slow I/O."
        if err:
            return err.replace("RUNTIME_ERR:", f"RUNTIME_ERR on test {n}:")
        got, expected = out.strip(), str(test["output"]).strip()
        if got != expected:
            return (f"WRONG_ANSWER on test {n}: input={test['input'].strip()[:60]!r} "
                    f"expected={expected[:60]!r} got={got[:60]!r}")
    return None


def _retry(prompt, code, diag):
    if code:
        hint = f"{diag}\nPrior buggy code (think evicted):\n```python\n{code[:1000]}\n```"
    else:
        hint = (f"{diag} (Prior attempt clipped before writing code — keep reasoning concise "
                "and output ```python ... ``` promptly.)")
    return (
        prompt.rstrip() + "\n\n[Minsky Verified Rollback Hints — prior <think> evicted from KV]:\n"
        + f'<minsky_ret handle="h_1">Attempt 1 rolled back: {hint}</minsky_ret>\n'
        + "Derive a clean, bug-free solution fixing the exact failure above."
    )


def _lcb(generate, isolated_run, rows, tests):
    attempts = [[] for _ in rows]
    active = list(range(len(rows)))
    prompts = [(CODE, row["prompt"].rstrip() + "\n") for row in rows]
    for attempt in (1, 2):
        outputs = _generate(generate, prompts, rf_toks=0, temp=0.0 if attempt == 1 else 0.6,
                            seed=2026 + attempt * 97)
        prompts, retry = [], []
        for i, (text, tokens) in zip(active, outputs):
            blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", _visible(text), flags=re.S)
            code = blocks[-1].strip() if blocks else ""
            diag = _grade(isolated_run, code, tests[i][0], rows[i])
            attempts[i].append((code, diag, tokens))
            if attempt == 1 and diag:
                retry.append(i)
                prompts.append((CODE, _retry(rows[i]["prompt"], code, diag)))
        if not retry:
            break
        active = retry

    # All outputs have been committed. A first attempt that failed public tests
    # cannot pass both sets. No private test influences a retry or its prompt.
    records = []
    for row, history, (_, private) in zip(rows, attempts, tests):
        code, public_error, _ = history[-1]
        private_error = _grade(isolated_run, code, private, row)
        correct = not (public_error or private_error)
        reason = "PASS_ALL" if correct else ("PUB_FAIL" if public_error else "PRIV_FAIL")
        records.append({
            "id": row["id"], "pass_at_1": correct and len(history) == 1, "correct": correct,
            "public_passed": not public_error, "private_passed": not private_error,
            "attempts": len(history), "toks": sum(t for _, _, t in history), "diag": reason,
        })
    n = len(rows)
    return {
        "suite": "livecodebench_lite_eval", "n": n, "items_sha256": _digest(rows),
        "max_tokens": MAX_TOKENS, "max_attempts": 2, "reserved_finish_toks": 0,
        "pass_at_1": round(sum(r["pass_at_1"] for r in records) / n, 4),
        "final_hidden_acc": round(sum(r["correct"] for r in records) / n, 4),
        "public_only_rate": round(sum(r["public_passed"] for r in records) / n, 4),
        "avg_attempts": round(sum(r["attempts"] for r in records) / n, 2),
        "records": records,
    }


def run(generate, isolated_run, arm):
    """Return raw per-ID decisions for one arm, with no prompts, code or hidden tests."""
    stem = _load("E_stem", "mmlu_pro_stem_eval", 60)
    code = _load("E_code", "livecodebench_lite_eval", 40)
    tests = [(_cases(r, "public_test_cases", 12), _cases(r, "private_test_cases", 24)) for r in code]
    return {
        "arm": arm,
        "protocol": "Local Q8, visible finals only, public retry, hidden verification after commit",
        "mmlu60": _mmlu(generate, stem),
        "lcb40": _lcb(generate, isolated_run, code, tests),
    }
