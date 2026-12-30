#!/usr/bin/env python3
"""augment_q3_baseten.py — Synthesize diverse, deterministically verified Q3 multi-step math
trajectories with natural <minsky_push>/<minsky_pop>/<minsky_commit/>/<minsky_reg> usage via
Baseten DeepSeek-V4.1-Flash-1017-Fast (~$0.20 of Baseten credit).

Zero AIME 2025 leakage: generates fresh algebraic/combinatorial/number-theory problems with
independent Python ground-truth verification, and rejects any trace whose answer fails
exact verification or fails build_gold_sft_segments() simulation.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from minsky_isa import RE_ANY_OP, MinskyVM, parse_trailing_op
from tasks_and_verifiers import MINSKY_SYSTEM_PROMPT, verify_answer

BASETEN_URL = "https://inference.baseten.co/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast"


def _load_baseten_key() -> str:
    env_p = Path("/home/omen/halo-competition/.env.local")
    for line in env_p.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("BASETEN_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("BASETEN_API_KEY", "")


def _make_fresh_math_problems(seed: int = 7777, n: int = 48) -> list[dict[str, Any]]:
    """Generate fresh, diverse verifiable math problems (combinatorics, geometry, algebra, NT)."""
    rng = random.Random(seed)
    probs = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            # Diophantine count: non-negative integer solutions to a*x + b*y + c*z = N
            a, b, c = sorted(rng.sample([2, 3, 4, 5, 7], 3))
            N = rng.randint(25, 65)
            ans = sum(
                1
                for x in range(N // a + 1)
                for y in range((N - a * x) // b + 1)
                if (N - a * x - b * y) % c == 0
            )
            prompt = (
                f"How many triples of non-negative integers (x, y, z) satisfy "
                f"{a}x + {b}y + {c}z = {N}?\n"
                f"Use <minsky_push>/<minsky_pop> to isolate casework (and <minsky_reg> to tally exact counts "
                f"or <minsky_commit/> when a derivation directly closes). End with FINAL_ANSWER: <integer>."
            )
        elif kind == 1:
            # Polynomial remainder / sum of squares of roots
            r1 = rng.randint(-9, 12)
            r2 = rng.randint(-9, 12)
            r3 = rng.randint(1, 11)
            e1 = r1 + r2 + r3
            e2 = r1 * r2 + r2 * r3 + r3 * r1
            e3 = r1 * r2 * r3
            ans = r1**3 + r2**3 + r3**3
            prompt = (
                f"The cubic polynomial P(t) = t^3 - ({e1})t^2 + ({e2})t - ({e3}) has roots r1, r2, r3. "
                f"Find the exact integer value of r1^3 + r2^3 + r3^3.\n"
                f"Use <minsky_push>/<minsky_pop> to prune dead ends or <minsky_commit/> to keep a winning "
                f"Newton-sums derivation live. End with FINAL_ANSWER: <integer>."
            )
        elif kind == 2:
            # Grid path count avoiding a blocked cell
            W = rng.randint(4, 7)
            H = rng.randint(4, 7)
            bx = rng.randint(1, W - 1)
            by = rng.randint(1, H - 1)
            import math
            total = math.comb(W + H, W)
            through_b = math.comb(bx + by, bx) * math.comb((W - bx) + (H - by), W - bx)
            ans = total - through_b
            prompt = (
                f"Find the number of shortest lattice paths from (0, 0) to ({W}, {H}) moving only right (+1,0) "
                f"or up (0,+1) that do NOT pass through the blocked point ({bx}, {by}).\n"
                f"Use <minsky_push>/<minsky_pop> or <minsky_commit/> cleanly. End with FINAL_ANSWER: <integer>."
            )
        else:
            # Sum of integers in [1, N] divisible by p or q but not r
            p, q, r = rng.sample([3, 4, 5, 6, 7, 8, 9], 3)
            N = rng.randint(120, 350)
            ans = sum(k for k in range(1, N + 1) if (k % p == 0 or k % q == 0) and (k % r != 0))
            prompt = (
                f"Find the sum of all positive integers k <= {N} that are divisible by {p} or {q}, "
                f"but NOT divisible by {r}.\n"
                f"Use <minsky_push>/<minsky_pop> for inclusion-exclusion sub-sums and <minsky_reg> for exact "
                f"addition/subtraction. End with FINAL_ANSWER: <integer>."
            )
        probs.append(
            {
                "id": f"q3_baseten_{kind}_{i:03d}",
                "quadrant": "Q3",
                "subtask": f"baseten_math_k{kind}",
                "prompt": prompt,
                "gold": str(ans),
                "answer_type": "int",
                "flat_kv_est": 1200,
            }
        )
    return probs


def _split_trace_to_actions(text: str) -> list[tuple[str, str]] | None:
    """Split a teacher trace into verified sequential ('gen', span) actions ending at each op tag."""
    # Remove any hallucinated runtime feedback tags if teacher emitted them
    cleaned = re.sub(r"<minsky_(?:ret|val|recalled|err)[^>]*>.*?</minsky_(?:ret|val|recalled|err)>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<minsky_budget_zero\s*/>", "", cleaned)
    actions: list[tuple[str, str]] = []
    pos = 0
    vm = MinskyVM()
    for m in RE_ANY_OP.finditer(cleaned):
        chunk = cleaned[pos : m.end()].strip()
        pos = m.end()
        if not chunk:
            continue
        parsed = parse_trailing_op(chunk)
        if parsed is None:
            return None
        op = parsed["op"]
        try:
            if op == "push":
                vm.push(saved_pos=len(actions), budget=parsed["budget"])
            elif op == "pop":
                if vm.depth == 0:
                    return None
                vm.pop([1], "scratch", parsed["summary"])
            elif op == "commit":
                if vm.depth == 0:
                    return None
                vm.commit()
            elif op == "load":
                if vm.load_spill(parsed["handle"]) is None:
                    return None
                vm.push(saved_pos=len(actions), budget=512)
            elif op == "reg":
                vm.exec_reg(parsed["reg_op"], parsed["r"], parsed["v"], parsed["r2"])
        except Exception:
            return None
        actions.append(("gen", chunk))

    tail = cleaned[pos:].strip()
    if tail:
        actions.append(("gen", tail))
    if vm.depth != 0:
        return None
    if (vm.op_counts["push"] + vm.op_counts["reg"]) == 0:
        return None
    actions.append(("eos", ""))
    return actions


def _synth_one(api_key: str, prob: dict[str, Any]) -> dict[str, Any] | None:
    user_msg = (
        f"{prob['prompt']}\n\n"
        f"IMPORTANT FORMATTING FOR TRAINING TRACE:\n"
        f"- Emit ONLY assistant text and valid Minsky ops (<minsky_push budget=\"256\"/>, <minsky_pop>...</minsky_pop>, "
        f"<minsky_commit/>, <minsky_reg op=\"...\" r=\"3\" v=\"...\"/>).\n"
        f"- Do NOT emit <minsky_ret> or <minsky_val> tags (the runtime injects those).\n"
        f"- Make sure every <minsky_push> is closed by either <minsky_pop>...</minsky_pop> or <minsky_commit/>.\n"
        f"- Keep reasoning concise (<= 350 words) and end with FINAL_ANSWER: <exact_integer>."
    )
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": MINSKY_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.4,
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        BASETEN_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "minsky-layer2a-synth/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
    except Exception as exc:
        print(f"[warn] {prob['id']} API err: {exc}", flush=True)
        return None

    if not verify_answer(content, prob["gold"], "int"):
        return None
    actions = _split_trace_to_actions(content)
    if actions is None:
        return None
    out = dict(prob)
    out["gold_actions"] = actions
    return out


def main() -> None:
    api_key = _load_baseten_key()
    assert api_key, "Missing BASETEN_API_KEY"
    probs = _make_fresh_math_problems(seed=7777, n=48)
    t0 = time.time()
    verified: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_synth_one, api_key, p) for p in probs]
        for f in concurrent.futures.as_completed(futs):
            res = f.result()
            if res is not None:
                verified.append(res)

    print(f"[Baseten Q3] Verified {len(verified)}/{len(probs)} traces in {time.time()-t0:.1f}s", flush=True)
    bundle_path = EXP_DIR / "data" / "layer2a_bundle_v1.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    # Merge verified Baseten traces cleanly into train (dedup by id)
    existing_ids = {x["id"] for x in bundle["train"]}
    added = [x for x in verified if x["id"] not in existing_ids]
    bundle["train"].extend(added)
    bundle["train_count"] = len(bundle["train"])
    bundle["baseten_q3_added"] = len(added)
    bundle_path.write_text(json.dumps(bundle))
    print(f"[SAVED] {bundle_path}: train_count={bundle['train_count']} (+{len(added)} Baseten verified Q3)", flush=True)


if __name__ == "__main__":
    main()
