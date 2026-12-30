#!/usr/bin/env python3
"""train_layer2b_specialist.py — Modular r=64 NVMe Frame Specialist Trainer
(Stage-1 SFT + Stage-2 Online Verifiable RLVR GRPO with frozen `sft_ref` KL anchor)
+ Layer 2b Controller Router Calibration (`--mode router`).

Trains each specialist (`E_math`, `E_code`, `E_tools`, `E_stem`) independently on `Qwen/Qwen3.5-9B`
in Qwen3.5's exact native `enable_thinking=True` distribution with zero cross-domain gradient bleed,
saving a compact read-only `r=64` safetensors pack (`~346 MB` BF16) for `<minsky_call expert="..."/>`!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

EXP_DIR = Path(__file__).resolve().parent
L12_DIR = EXP_DIR.parent / "layer12_dense_rlvr"
sys.path.insert(0, str(L12_DIR))
sys.path.insert(0, str(EXP_DIR))

from colab_driver import load_hf_model_and_tokenizer
from tasks_and_verifiers import MINSKY_SYSTEM_PROMPT, extract_final_answer, verify_answer
from train_layer2a import _discover_lora_targets

SPECIALIST_SYSTEM_PROMPTS = {
    "E_math": (
        "You are E_math, an Olympiad and competition mathematics specialist. "
        "Derive rigorously step by step, verify edge cases and arithmetic, and end with FINAL_ANSWER: <exact_answer>."
    ),
    "E_code": (
        "You are E_code, a competitive programming and algorithms specialist. "
        "Analyze constraints, edge cases, and time complexity carefully, then output a complete, bug-free Python 3 solution inside ```python ... ```."
    ),
    "E_tools": (
        "You are E_tools, a precision API and function-calling specialist. "
        'Emit exact schema-valid <tool_call>{"name": "...", "arguments": {...}}</tool_call> calls when provided tools apply, '
        "or abstain cleanly with zero tool calls when no provided tool can fulfill the request."
    ),
    "E_stem": (
        "You are E_stem, a PhD-level physics, chemistry, and biology reasoning specialist. "
        "Derive quantitatively from first principles, eliminate inconsistent options, and end with FINAL_ANSWER: <exact_answer>."
    ),
}

ROUTER_SYSTEM_PROMPT = (
    MINSKY_SYSTEM_PROMPT
    + "\n\nRead-Only NVMe Frame Specialists available via <minsky_call expert=\"NAME\" budget=\"2048\"/>:\n"
    "- E_math  : competition / Olympiad / multi-step symbolic mathematics\n"
    "- E_code  : algorithmic / competitive Python programming & debugging\n"
    "- E_tools : API schema matching, parallel function calls, and tool irrelevance checks\n"
    "- E_stem  : graduate physics, chemistry, and biology reasoning\n"
    "For hard domain problems, immediately emit <minsky_call expert=\"E_k\" budget=\"2048\"/> to delegate to the specialist frame. "
    "For trivial/short general questions, answer directly with zero runtime ops."
)


def _strip_think_for_verify(text: str, *, require_think_close: bool = False) -> str:
    s = text
    if "</think>" in s:
        s = s.split("</think>")[-1]
    elif require_think_close or "<think>" in s:
        return ""
    for sp_tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<eos>", "</s>"):
        s = s.replace(sp_tok, "")
    return s.strip()


def verify_math_symbolic(pred_text: str, gold: str, *, require_think_close: bool = False) -> bool:
    """Exact symbolic/numeric math verifier (visible final only — never leaks from unfinished <think>)."""
    tail = _strip_think_for_verify(pred_text, require_think_close=require_think_close)
    if not tail:
        return False
    cand = extract_final_answer(tail)
    if cand is None:
        m = re.findall(r"\\boxed\{([^{}]+)\}", tail)
        cand = m[-1].strip() if m else None
    if cand is None:
        return False
    c_clean = cand.replace(",", "").replace("$", "").strip().rstrip(".")
    g_clean = str(gold).replace(",", "").replace("$", "").strip().rstrip(".")
    if c_clean.lower() == g_clean.lower():
        return True
    try:
        return abs(float(c_clean) - float(g_clean)) < 1e-6
    except Exception:
        pass
    try:
        import sympy as sp

        return sp.simplify(sp.sympify(c_clean) - sp.sympify(g_clean)) == 0
    except Exception:
        return False


def verify_mc_letter(pred_text: str, gold: str, *, require_think_close: bool = False) -> bool:
    """Verify multiple-choice option letter (A..J) from visible final only."""
    tail = _strip_think_for_verify(pred_text, require_think_close=require_think_close)
    if not tail:
        return False
    g = str(gold).strip().upper()[:1]
    cand = extract_final_answer(tail)
    if cand is not None:
        m = re.search(r"\b([A-J])\b", cand.upper())
        if m:
            return m.group(1) == g
    m2 = re.findall(r"(?:answer(?:\s+is)?|choice(?:\s+is)?|option)\s*[:\-]?\s*\(?([A-J])\)?", tail, flags=re.IGNORECASE)
    if m2:
        return m2[-1].upper() == g
    m3 = re.findall(r"\\boxed\{\(?([A-J])\)?\}", tail)
    if m3:
        return m3[-1].upper() == g
    return False


def verify_python_io_sandbox(
    pred_text: str,
    tests_json: str,
    *,
    metadata: Any = None,
    timeout_s: float = 2.5,
) -> bool:
    """Deterministic subprocess sandbox verifying extracted ```python ... ``` against BOTH `stdin` and LeetCode `functional` tests."""
    tail = _strip_think_for_verify(pred_text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", tail, flags=re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", pred_text, flags=re.DOTALL)
    if not blocks:
        return False
    code = blocks[-1].strip()
    try:
        tests = json.loads(tests_json) if isinstance(tests_json, str) else tests_json
    except Exception:
        return False
    if not isinstance(tests, list) or not tests:
        return False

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
    is_functional = first_tt == "functional"

    if is_functional:
        # Build isolated Python runner calling Solution().<func_name>(*args) (or top-level <func_name>(*args))
        preamble = (
            "from typing import *\n"
            "import math, collections, heapq, bisect, itertools, functools, string, re, json, sys\n"
            "from collections import Counter, defaultdict, deque\n\n"
        )
        runner = (
            "\n\n# --- LCB Functional Verifier Harness ---\n"
            f"_FUNC_NAME = {func_name!r}\n"
            f"_TESTS = {json.dumps(tests[:6])}\n"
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
            "    sys.exit(2)\n"
            "for _tc in _TESTS:\n"
            "    _lines = [ln for ln in str(_tc['input']).splitlines() if ln.strip() != '']\n"
            "    _args = [json.loads(ln) for ln in _lines]\n"
            "    _exp = json.loads(str(_tc['output']).strip())\n"
            "    _got = _fn(*_args)\n"
            "    if _got != _exp:\n"
            "        sys.exit(1)\n"
            "print('__LCB_FUNC_PASS__')\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(preamble + code + runner)
            script_path = tf.name
        try:
            res = subprocess.run([sys.executable, script_path], capture_output=True, text=True, timeout=timeout_s * 2)
            return res.returncode == 0 and "__LCB_FUNC_PASS__" in res.stdout
        except Exception:
            return False
        finally:
            try:
                Path(script_path).unlink(missing_ok=True)
            except Exception:
                pass

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code)
        script_path = tf.name
    try:
        passed = 0
        checked = 0
        for tc in tests[:6]:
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
                if res.returncode == 0 and res.stdout.strip() == str(tc["output"]).strip():
                    passed += 1
                else:
                    return False
            except subprocess.TimeoutExpired:
                return False
        return checked > 0 and passed == checked
    finally:
        try:
            Path(script_path).unlink(missing_ok=True)
        except Exception:
            pass


def verify_specialist_item(expert_name: str, pred_text: str, item: dict[str, Any]) -> bool:
    atype = str(item.get("answer_type", ""))
    if expert_name == "E_math" or atype == "math_sym":
        return verify_math_symbolic(pred_text, str(item.get("gold", "")))
    if expert_name == "E_code" or atype == "python_io":
        tests = item.get("public_test_cases") or item.get("tests") or "[]"
        return verify_python_io_sandbox(pred_text, tests, metadata=item.get("metadata"))
    if expert_name == "E_stem" or atype == "mc_letter":
        return verify_mc_letter(pred_text, str(item.get("gold", "")))
    if expert_name == "E_tools" or atype in ("bfcl_ast", "bfcl_irrelevance", "bfcl_turn0"):
        tail = _strip_think_for_verify(pred_text)
        return verify_answer(tail, str(item.get("gold", "")), answer_type=atype, full_transcript=tail)
    return verify_answer(_strip_think_for_verify(pred_text), str(item.get("gold", "")), answer_type=atype or "str")


def format_prompt_ids(tokenizer: Any, sys_prompt: str, user_prompt: str, *, enable_thinking: bool = True) -> list[int]:
    msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            p_ids = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            p_ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if not isinstance(p_ids, list):
            p_ids = list(p_ids["input_ids"])
        return p_ids
    tag = "<think>\n" if enable_thinking else ""
    return tokenizer.encode(f"SYS:{sys_prompt}\nUSER:{user_prompt}\nASST:{tag}", add_special_tokens=True)


def _format_sft_pair(
    tokenizer: Any,
    sys_prompt: str,
    prompt: str,
    response: str,
    *,
    max_seq_len: int,
    enable_thinking: bool = False,
) -> tuple[list[int], list[int]] | None:
    p_ids = format_prompt_ids(tokenizer, sys_prompt, prompt, enable_thinking=enable_thinking)
    clean_resp = response
    if not enable_thinking and "</think>" in clean_resp:
        clean_resp = clean_resp.split("</think>", 1)[1].strip()
    r_ids = tokenizer.encode(clean_resp, add_special_tokens=False)
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        r_ids.append(eos)
    ids = p_ids + r_ids
    mask = [0] * len(p_ids) + [1] * len(r_ids)
    if len(ids) > max_seq_len:
        return None
    return ids, mask


def train_specialist_sft(
    model: Any,
    tokenizer: Any,
    expert_name: str,
    sft_items: list[dict[str, Any]],
    *,
    output_dir: Path,
    lora_r: int = 64,
    lora_alpha: int = 128,
    lr: float = 4e-5,
    epochs: int = 1,
    grad_accum: int = 8,
    max_seq_len: int = 4096,
    enable_thinking: bool = False,
    seed: int = 42,
) -> tuple[Any, dict[str, Any]]:
    """Stage-1 Specialist SFT (`r=64`, `~173M` params, crisp step-by-step CoT by default)."""
    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(model.parameters()).device

    targets = _discover_lora_targets(model)
    cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    peft_model = get_peft_model(model, cfg)
    peft_model.print_trainable_parameters()
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        try:
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            peft_model.gradient_checkpointing_enable()
    if getattr(peft_model, "config", None) is not None and hasattr(peft_model.config, "use_cache"):
        peft_model.config.use_cache = False

    sys_p = SPECIALIST_SYSTEM_PROMPTS[expert_name]
    samples = []
    skipped = 0
    for it in sft_items:
        pair = _format_sft_pair(
            tokenizer, sys_p, it["prompt"], it["response"], max_seq_len=max_seq_len, enable_thinking=enable_thinking
        )
        if pair is not None:
            samples.append(pair)
        else:
            skipped += 1
    print(f"[{expert_name} SFT] Prepared {len(samples)} traces (skipped_long={skipped}) r={lora_r}", flush=True)
    assert samples, f"No valid SFT samples for {expert_name}"

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(samples) * epochs + grad_accum - 1) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    peft_model.train()
    opt.zero_grad(set_to_none=True)
    losses, step_i, acc_n = [], 0, 0
    for ep in range(epochs):
        rng.shuffle(samples)
        ep_sum, ep_c = 0.0, 0
        for idx, (tok_ids, lmask) in enumerate(samples):
            ids = torch.tensor([tok_ids], dtype=torch.long, device=device)
            mask = torch.tensor(lmask[1:], dtype=torch.bool, device=device)
            if not mask.any():
                continue
            out = peft_model(input_ids=ids, use_cache=False)
            logits_m = out.logits[0, :-1, :][mask].float()
            ce = F.cross_entropy(logits_m, ids[0, 1:][mask], reduction="mean")
            (ce / grad_accum).backward()
            lv = float(ce.item())
            del out, logits_m, ce
            ep_sum += lv
            ep_c += 1
            acc_n += 1
            if acc_n >= grad_accum or idx == len(samples) - 1:
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step_i += 1
                acc_n = 0
                losses.append(lv)
                if step_i % 20 == 0 or step_i == 1:
                    print(
                        f"[{expert_name} SFT] ep={ep+1}/{epochs} step={step_i}/{total_steps} "
                        f"loss={lv:.4f} ep_avg={ep_sum/max(1,ep_c):.4f}",
                        flush=True,
                    )
                if step_i % 100 == 0:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(str(output_dir))

    output_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(output_dir))
    metrics = {
        "expert": expert_name,
        "lora_r": lora_r,
        "n_samples": len(samples),
        "skipped_long": skipped,
        "epochs": epochs,
        "opt_steps": step_i,
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "wall_s": round(time.time() - t0, 2),
        "adapter_dir": str(output_dir),
    }
    (output_dir / "sft_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[{expert_name} SFT DONE] saved={output_dir} wall_s={metrics['wall_s']}", flush=True)
    return peft_model, metrics


def _seq_token_logprobs(model: Any, full_ids: list[int], prompt_len: int, device: torch.device, *, no_grad: bool) -> torch.Tensor:
    """Compute exact per-token log-probabilities for completion tokens `[prompt_len:]` in BF16->FP32."""
    ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    ctx = torch.no_grad() if no_grad else torch.enable_grad()
    with ctx:
        out = model(input_ids=ids, use_cache=False)
        comp_logits = out.logits[0, prompt_len - 1 : -1, :].float()
        targets = ids[0, prompt_len:]
        lp = -F.cross_entropy(comp_logits, targets, reduction="none")
        del out, comp_logits
        return lp


def _save_default_adapter_clean(peft_model: Any, output_dir: Path) -> None:
    """Save ONLY the `default` adapter directly into `output_dir/` across all PEFT versions."""
    import shutil

    output_dir.mkdir(parents=True, exist_ok=True)
    peft_model.set_adapter("default")
    try:
        peft_model.save_pretrained(str(output_dir), selected_adapters=["default"])
    except TypeError:
        peft_model.save_pretrained(str(output_dir))
    nested = output_dir / "default"
    if nested.is_dir() and (nested / "adapter_config.json").exists() and not (output_dir / "adapter_config.json").exists():
        for child in nested.iterdir():
            shutil.move(str(child), str(output_dir / child.name))
        shutil.rmtree(nested, ignore_errors=True)
    # Remove any accidentally saved sft_ref subfolder
    if (output_dir / "sft_ref").is_dir():
        shutil.rmtree(output_dir / "sft_ref", ignore_errors=True)


def train_specialist_rlvr(
    peft_model: Any,
    tokenizer: Any,
    expert_name: str,
    rlvr_items: list[dict[str, Any]],
    *,
    sft_dir: Path | None,
    output_dir: Path,
    steps: int = 48,
    group_size: int = 6,
    max_new_tokens: int = 1664,
    temperature: float = 0.7,
    lr: float = 1.5e-5,
    kl_beta: float = 0.02,
    clip_eps: float = 0.2,
    enable_thinking: bool = False,
    seed: int = 1337,
) -> dict[str, Any]:
    """Stage-2 Specialist Verifiable RLVR (GRPO/DAPO with frozen KL anchor & true dynamic zero-variance sampling!)."""
    t0 = time.time()
    rng = random.Random(seed)
    torch.manual_seed(seed)
    device = next(peft_model.parameters()).device
    sys_p = SPECIALIST_SYSTEM_PROMPTS[expert_name]

    use_sft_ref = sft_dir is not None and (sft_dir / "adapter_config.json").exists()
    if use_sft_ref and "sft_ref" not in getattr(peft_model, "peft_config", {}):
        peft_model.load_adapter(str(sft_dir), adapter_name="sft_ref", is_trainable=False)
    peft_model.set_adapter("default")

    trainable_params = [p for n, p in peft_model.named_parameters() if p.requires_grad and "sft_ref" not in n]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    pool = list(rlvr_items)
    rng.shuffle(pool)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id if isinstance(eos_id, int) else 0

    history: list[dict[str, Any]] = []
    opt_updates = 0
    skipped_zero_var = 0
    max_attempts = max(steps, int(steps * 1.75))

    for attempt in range(1, max_attempts + 1):
        if opt_updates >= steps:
            break
        item = pool[(attempt - 1) % len(pool)]
        p_ids = format_prompt_ids(tokenizer, sys_p, item["prompt"], enable_thinking=enable_thinking)
        if len(p_ids) > 2500:
            p_ids = p_ids[:2500]
        p_tensor = torch.tensor([p_ids], dtype=torch.long, device=device)

        # 1. Batched online rollouts (G completions in parallel on H100!)
        peft_model.eval()
        peft_model.set_adapter("default")
        if getattr(peft_model, "config", None) is not None:
            peft_model.config.use_cache = True
        with torch.no_grad():
            batch_p = p_tensor.repeat(group_size, 1)
            gen = peft_model.generate(
                input_ids=batch_p,
                attention_mask=torch.ones_like(batch_p),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        completions_ids: list[list[int]] = []
        rewards: list[float] = []
        correct_flags: list[bool] = []
        for g_i in range(group_size):
            comp = gen[g_i, len(p_ids) :].tolist()
            hit_eos = isinstance(eos_id, int) and eos_id in comp
            if hit_eos:
                comp = comp[: comp.index(eos_id) + 1]
            if not comp:
                comp = [eos_id] if isinstance(eos_id, int) else [pad_id]
            txt = tokenizer.decode(comp, skip_special_tokens=True)
            ok = verify_specialist_item(expert_name, txt, item)
            # STRICT correctness-gated reward: ZERO reward for ANY wrong answer (prevents short-wrong reward hacking!)
            r = (1.0 + (0.05 if hit_eos else 0.0)) if ok else 0.0
            completions_ids.append(comp)
            rewards.append(r)
            correct_flags.append(ok)
        del batch_p, gen

        r_mean = sum(rewards) / group_size
        r_var = sum((r - r_mean) ** 2 for r in rewards) / group_size
        r_std = math.sqrt(r_var)
        acc = sum(1 for c in correct_flags if c) / group_size

        # True DAPO dynamic zero-variance skip (keeps drawing fresh prompts until `steps` real updates!)
        if r_std < 1e-4:
            skipped_zero_var += 1
            history.append({"attempt": attempt, "upd": opt_updates, "acc": acc, "r_mean": round(r_mean, 4), "r_std": 0.0, "kl": 0.0, "skipped": True})
            if attempt % 5 == 0 or attempt == 1:
                print(
                    f"[{expert_name} RLVR] att={attempt}/{max_attempts} upd={opt_updates}/{steps} acc={acc:.2f} r={r_mean:.3f}±0.000 (DAPO skip)",
                    flush=True,
                )
            continue

        advs = [(r - r_mean) / (r_std + 1e-6) for r in rewards]

        if getattr(peft_model, "config", None) is not None:
            peft_model.config.use_cache = False
        peft_model.train()
        opt.zero_grad(set_to_none=True)
        kl_vals: list[float] = []
        valid_g = 0

        for comp, adv in zip(completions_ids, advs):
            full_ids = p_ids + comp
            if len(full_ids) > 5120:
                full_ids = full_ids[:5120]
                if len(full_ids) <= len(p_ids) + 1:
                    continue
            if use_sft_ref:
                peft_model.set_adapter("sft_ref")
                lp_ref = _seq_token_logprobs(peft_model, full_ids, len(p_ids), device, no_grad=True)
                peft_model.set_adapter("default")
            else:
                with peft_model.disable_adapter():
                    lp_ref = _seq_token_logprobs(peft_model, full_ids, len(p_ids), device, no_grad=True)
            lp_cur = _seq_token_logprobs(peft_model, full_ids, len(p_ids), device, no_grad=False)
            lp_old = lp_cur.detach()

            ratio = torch.exp(torch.clamp(lp_cur - lp_old, -10.0, 10.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -torch.minimum(surr1, surr2).mean()
            log_r = torch.clamp(lp_ref - lp_cur, -10.0, 10.0)
            kl_est = (torch.exp(log_r) - log_r - 1.0).mean()
            loss = (pg_loss + kl_beta * kl_est) / group_size
            loss.backward()
            kl_vals.append(float(kl_est.detach().item()))
            valid_g += 1
            del lp_ref, lp_cur, lp_old, ratio, surr1, surr2, pg_loss, log_r, kl_est, loss

        if valid_g > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            opt_updates += 1

        mean_kl = sum(kl_vals) / max(1, len(kl_vals))
        history.append({"attempt": attempt, "upd": opt_updates, "acc": acc, "r_mean": round(r_mean, 4), "r_std": round(r_std, 4), "kl": round(mean_kl, 5), "skipped": False})
        if opt_updates % 4 == 0 or opt_updates == 1:
            print(
                f"[{expert_name} RLVR] att={attempt}/{max_attempts} upd={opt_updates}/{steps} acc={acc:.2f} "
                f"r={r_mean:.3f}±{r_std:.3f} kl={mean_kl:.5f}",
                flush=True,
            )
        if opt_updates % 16 == 0:
            _save_default_adapter_clean(peft_model, output_dir)

    _save_default_adapter_clean(peft_model, output_dir)
    metrics = {
        "expert": expert_name,
        "steps": steps,
        "group_size": group_size,
        "opt_updates": opt_updates,
        "skipped_zero_var": skipped_zero_var,
        "mean_acc": round(sum(h["acc"] for h in history) / max(1, len(history)), 4),
        "mean_kl": round(sum(h["kl"] for h in history if not h["skipped"]) / max(1, opt_updates), 5),
        "wall_s": round(time.time() - t0, 2),
        "adapter_dir": str(output_dir),
        "history": history,
    }
    (output_dir / "rlvr_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"[{expert_name} RLVR DONE] saved={output_dir} mean_acc={metrics['mean_acc']:.3f} "
        f"mean_kl={metrics['mean_kl']:.5f} upd={opt_updates} wall_s={metrics['wall_s']}",
        flush=True,
    )
    return metrics


def train_controller_router(
    model: Any,
    tokenizer: Any,
    core_adapter_dir: Path,
    router_items: list[dict[str, Any]],
    *,
    output_dir: Path,
    lr: float = 5e-5,
    epochs: int = 1,
    grad_accum: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Gently calibrate the Layer 2a v3 Minsky Controller to emit `<minsky_call expert="E_k"/>` vs 0-op NONE."""
    t0 = time.time()
    rng = random.Random(seed)
    device = next(model.parameters()).device

    peft_model = PeftModel.from_pretrained(model, str(core_adapter_dir), is_trainable=True)
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        try:
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            peft_model.gradient_checkpointing_enable()
    if getattr(peft_model, "config", None) is not None and hasattr(peft_model.config, "use_cache"):
        peft_model.config.use_cache = False

    samples = []
    eos = getattr(tokenizer, "eos_token_id", None)
    for it in router_items:
        # Core controller runs with enable_thinking=False (matching Layer 2a v3!)
        p_ids = format_prompt_ids(tokenizer, ROUTER_SYSTEM_PROMPT, it["prompt"], enable_thinking=False)
        t1_ids = tokenizer.encode(it.get("turn1_call") or it["gold_call"], add_special_tokens=False)
        env_ret = str(it.get("env_ret", ""))
        t2_fin = str(it.get("turn2_final", ""))
        if env_ret and t2_fin:
            e_ids = tokenizer.encode(env_ret, add_special_tokens=False)
            t2_ids = tokenizer.encode(t2_fin, add_special_tokens=False)
            if isinstance(eos, int):
                t2_ids.append(eos)
            ids = p_ids + t1_ids + e_ids + t2_ids
            # Train loss on Turn-1 <minsky_call> AND Turn-2 relay+EOS; mask env-injected <minsky_ret> to 0!
            mask = [0] * len(p_ids) + [1] * len(t1_ids) + [0] * len(e_ids) + [1] * len(t2_ids)
        else:
            if isinstance(eos, int):
                t1_ids.append(eos)
            ids = p_ids + t1_ids
            mask = [0] * len(p_ids) + [1] * len(t1_ids)
        if len(ids) <= 3584 and any(mask[1:]):
            samples.append((ids, mask))
    print(f"[ROUTER CALIB] Prepared {len(samples)} 5-way 2-turn routing examples from {core_adapter_dir}", flush=True)
    assert samples

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    peft_model.train()
    opt.zero_grad(set_to_none=True)
    losses, step_i, acc_n = [], 0, 0
    for ep in range(epochs):
        rng.shuffle(samples)
        for idx, (tok_ids, lmask) in enumerate(samples):
            ids = torch.tensor([tok_ids], dtype=torch.long, device=device)
            mask = torch.tensor(lmask[1:], dtype=torch.bool, device=device)
            if not mask.any():
                continue
            out = peft_model(input_ids=ids, use_cache=False)
            ce = F.cross_entropy(out.logits[0, :-1, :][mask].float(), ids[0, 1:][mask], reduction="mean")
            (ce / grad_accum).backward()
            lv = float(ce.item())
            del out, ce
            acc_n += 1
            if acc_n >= grad_accum or idx == len(samples) - 1:
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step_i += 1
                acc_n = 0
                losses.append(lv)
                if step_i % 10 == 0 or step_i == 1:
                    print(f"[ROUTER CALIB] ep={ep+1}/{epochs} step={step_i} loss={lv:.4f}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(output_dir))
    metrics = {
        "n_samples": len(samples),
        "opt_steps": step_i,
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "wall_s": round(time.time() - t0, 2),
        "adapter_dir": str(output_dir),
    }
    (output_dir / "router_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[ROUTER CALIB DONE] saved={output_dir} wall_s={metrics['wall_s']}", flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["specialist", "router"], default="specialist")
    ap.add_argument("--expert", choices=["E_math", "E_code", "E_tools", "E_stem"], default="E_math")
    ap.add_argument("--out-name", default="", help="Optional custom output folder name (default: --expert)")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--core-adapter", default="", help="Required for --mode router (Layer 2a v3 grpo_lora)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--sft-lr", type=float, default=4e-5, help="Gentle LR preserving frontier Qwen3.5 reasoning!")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-seq-len", type=int, default=6144)
    ap.add_argument("--skip-sft", action="store_true", help="Pure online verifiable RLVR directly on Qwen3.5-9B (0-SFT!)")
    ap.add_argument("--init-adapter", default="", help="Resume RLVR directly from an existing saved SFT adapter (skips SFT!)")
    ap.add_argument("--rlvr-steps", type=int, default=48, help="0 to skip Stage-2 RLVR")
    ap.add_argument("--rlvr-group", type=int, default=6)
    ap.add_argument("--rlvr-max-new", type=int, default=1664)
    ap.add_argument("--kl-beta", type=float, default=0.02)
    ap.add_argument("--enable-thinking", action="store_true", help="Enable Qwen3.5 long <think> mode (default False = concise CoT)")
    args = ap.parse_args()

    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    model, tok = load_hf_model_and_tokenizer(args.model, dtype_str="bfloat16")

    if args.mode == "router":
        assert args.core_adapter, "--core-adapter is required for --mode router"
        train_controller_router(
            model,
            tok,
            Path(args.core_adapter),
            bundle["router_sft"],
            output_dir=Path(args.out_dir) / (args.out_name or "core_router_lora"),
            epochs=args.epochs,
        )
        return

    out_tag = args.out_name or args.expert
    sft_dir = Path(args.out_dir) / f"{out_tag}_sft"
    final_dir = Path(args.out_dir) / out_tag

    if args.init_adapter:
        init_p = Path(args.init_adapter)
        peft_model = PeftModel.from_pretrained(model, str(init_p), adapter_name="default", is_trainable=True)
        peft_model.print_trainable_parameters()
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()
        if hasattr(peft_model, "gradient_checkpointing_enable"):
            try:
                peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                peft_model.gradient_checkpointing_enable()
        ref_dir = init_p
    elif args.skip_sft:
        # Pure Online RLVR directly from Qwen3.5-9B (zero foreign-teacher SFT drift!)
        targets = _discover_lora_targets(model)
        cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )
        peft_model = get_peft_model(model, cfg)
        peft_model.print_trainable_parameters()
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()
        if hasattr(peft_model, "gradient_checkpointing_enable"):
            try:
                peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                peft_model.gradient_checkpointing_enable()
        ref_dir = None
    else:
        peft_model, _sft_m = train_specialist_sft(
            model,
            tok,
            args.expert,
            bundle["sft_train"],
            output_dir=sft_dir,
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lr=args.sft_lr,
            epochs=args.epochs,
            max_seq_len=args.max_seq_len,
            enable_thinking=args.enable_thinking,
        )
        ref_dir = sft_dir

    rlvr_pool = bundle.get("rlvr_train", [])
    if args.rlvr_steps > 0 and rlvr_pool:
        train_specialist_rlvr(
            peft_model,
            tok,
            args.expert,
            rlvr_pool,
            sft_dir=ref_dir,
            output_dir=final_dir,
            steps=args.rlvr_steps,
            group_size=args.rlvr_group,
            max_new_tokens=args.rlvr_max_new,
            kl_beta=args.kl_beta,
            enable_thinking=args.enable_thinking,
        )
    else:
        _save_default_adapter_clean(peft_model, final_dir)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
