"""train_layer2a.py — Stage-1 Segment-Exact SFT LoRA + Stage-2 Online Multi-Turn Segment-Tree GRPO
+ Head-to-Head Evaluation (Stock Flat vs. KV-Capped Flat vs. SFT vs. Segment-GRPO) for Layer 2a.

Matches frozen PREREG.md (SHA-256: 4228139487a4c12c4d9a52a15368fa93b08297eb7dca58d8038ed6a00e89246e).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minsky_cache import (
    compute_segment_logprobs,
    feed_tokens_to_cache,
    run_minsky_rollout,
)
from minsky_isa import (
    DEFAULT_PAGE_CHARS,
    compute_correctness_gated_reward,
    format_file_content_tag,
    format_tool_obs_tag,
    parse_trailing_op,
    slice_file_page,
)
from tasks_and_verifiers import (
    FLAT_SYSTEM_PROMPT,
    MINSKY_SYSTEM_PROMPT,
    build_gold_sft_segments,
    verify_answer,
)


def _discover_lora_targets(model: nn.Module) -> list[str]:
    preferred = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_b",
        "in_proj_a",
        "in_proj_qkvz",
        "in_proj_ba",
        "out_proj",
    }
    found = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in preferred:
                found.add(leaf)
    return sorted(found)


def _format_prompt_ids(tokenizer: Any, system_prompt: str, user_prompt: str) -> list[int]:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            ids = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])
        return ids
    return tokenizer.encode(f"SYSTEM:\n{system_prompt}\nUSER:\n{user_prompt}\nASSISTANT:\n", add_special_tokens=True)


def run_stage1_sft(
    model: Any,
    tokenizer: Any,
    train_items: list[dict[str, Any]],
    *,
    output_dir: Path,
    lora_r: int = 32,
    lora_alpha: int = 64,
    lr: float = 2e-4,
    epochs: int = 2,
    grad_accum: int = 8,
    max_seq_len: int = 4096,
    seed: int = 42,
    action_key: str = "gold_actions",
    system_prompt: str = MINSKY_SYSTEM_PROMPT,
    tag: str = "SFT",
) -> tuple[Any, dict[str, Any]]:
    """Stage-1 Cold-Start Segment-Exact SFT LoRA."""
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = next(model.parameters()).device

    targets = _discover_lora_targets(model)
    print(f"[SFT] LoRA targets={targets} r={lora_r} alpha={lora_alpha}", flush=True)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()

    # Enable gradient checkpointing for memory safety on 4K-8K segments
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()
    if hasattr(peft_model, "gradient_checkpointing_enable"):
        try:
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            peft_model.gradient_checkpointing_enable()
    cfg = getattr(peft_model, "config", None)
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = False

    # Pre-build exact CausalSegments from every gold trajectory!
    all_segments: list[dict[str, Any]] = []
    skipped_long = 0
    for item in train_items:
        gold_actions = item.get(action_key)
        if not gold_actions:
            continue
        segs = build_gold_sft_segments(
            tokenizer,
            item["prompt"],
            gold_actions,
            task_env=item.get("task_env"),
            system_prompt=system_prompt,
        )
        for s in segs:
            if len(s["token_ids"]) <= max_seq_len and any(s["loss_mask"][1:]):
                all_segments.append(s)
            else:
                skipped_long += 1

    print(
        f"[{tag}] Built {len(all_segments)} causal segments from {len(train_items)} tasks "
        f"(skipped_long={skipped_long})",
        flush=True,
    )
    assert len(all_segments) > 0, "No SFT segments constructed!"

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(all_segments) * epochs + grad_accum - 1) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.1)

    peft_model.train()
    opt.zero_grad(set_to_none=True)
    losses: list[float] = []
    step_i = 0
    accum_count = 0

    for ep in range(epochs):
        rng.shuffle(all_segments)
        ep_loss_sum = 0.0
        ep_n = 0
        for idx, seg in enumerate(all_segments):
            ids = torch.tensor([seg["token_ids"]], dtype=torch.long, device=device)
            mask = torch.tensor(seg["loss_mask"][1:], dtype=torch.bool, device=device)
            if not mask.any():
                continue
            out = peft_model(input_ids=ids, use_cache=False)
            logits_m = out.logits[0, :-1, :][mask].float()
            targets_m = ids[0, 1:][mask]
            ce = F.cross_entropy(logits_m, targets_m, reduction="mean")
            (ce / grad_accum).backward()
            loss_val = float(ce.item())
            del out, logits_m, targets_m, ce
            ep_loss_sum += loss_val
            ep_n += 1
            accum_count += 1

            if accum_count >= grad_accum or (idx == len(all_segments) - 1):
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step_i += 1
                accum_count = 0
                losses.append(loss_val)
                if step_i % 80 == 0:
                    output_dir.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(str(output_dir))
                    print(f"[SFT CKPT] saved opt_step={step_i} -> {output_dir}", flush=True)
                if step_i % 10 == 0 or step_i == 1:
                    print(
                        f"[SFT] ep={ep+1}/{epochs} opt_step={step_i}/{total_opt_steps} "
                        f"loss={loss_val:.4f} ep_avg={ep_loss_sum/max(1,ep_n):.4f} "
                        f"lr={sched.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

    output_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(output_dir), selected_adapters=["default"])
    metrics = {
        "n_segments": len(all_segments),
        "skipped_long": skipped_long,
        "epochs": epochs,
        "opt_steps": step_i,
        "first_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "mean_last10_loss": sum(losses[-10:]) / max(1, len(losses[-10:])),
        "wall_s": round(time.time() - t0, 2),
        "adapter_dir": str(output_dir),
    }
    (output_dir / "sft_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[SFT DONE] saved={output_dir} final_loss={metrics['final_loss']} wall_s={metrics['wall_s']}", flush=True)
    return peft_model, metrics


def run_stage2_segment_grpo(
    peft_model: Any,
    tokenizer: Any,
    train_items: list[dict[str, Any]],
    *,
    output_dir: Path,
    num_steps: int = 30,
    group_size: int = 4,
    lr: float = 2e-5,
    kl_beta: float = 0.04,
    eps_clip: float = 0.2,
    snap_fmt: str = "hybrid_q8",
    step_by_step_inject: bool = False,
    max_new_tokens: int = 1536,
    max_ops: int = 512,
    working_kv_cap: int = 4096,
    temperature: float = 0.90,
    ref_adapter_name: str | None = None,
    seed: int = 123,
) -> tuple[Any, dict[str, Any]]:
    """Stage-2 Online Multi-Turn Segment-Tree GRPO with exact rollout-vs.-backprop causality."""
    t0 = time.time()
    rng = random.Random(seed)
    device = next(peft_model.parameters()).device

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)

    step_logs: list[dict[str, Any]] = []
    skipped_zero_var = 0
    nan_steps = 0
    max_parity_diff_seen = 0.0

    for step in range(1, num_steps + 1):
        item = train_items[(step - 1) % len(train_items)]
        prompt_ids = _format_prompt_ids(tokenizer, MINSKY_SYSTEM_PROMPT, item["prompt"])

        # 1. Sample G live stateful Minsky rollouts under current policy (eval mode, no_grad)
        peft_model.eval()
        cfg = getattr(peft_model, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = True

        rollouts = []
        rewards = []
        for g in range(group_size):
            torch.manual_seed(seed + step * 100 + g)
            rr = run_minsky_rollout(
                peft_model,
                tokenizer,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                max_ops=max_ops,
                temperature=temperature,
                top_p=0.95,
                snap_fmt=snap_fmt,
                step_by_step_inject=step_by_step_inject,
                working_kv_cap=working_kv_cap,
                task_env=item.get("task_env"),
            )
            ok = verify_answer(
                rr.final_active_text,
                item["gold"],
                item.get("answer_type", "int"),
                full_transcript=rr.full_transcript,
            )
            rew = compute_correctness_gated_reward(
                ok,
                peak_kv=rr.peak_kv,
                flat_kv_est=item.get("flat_kv_est", rr.peak_kv),
                op_counts=rr.op_counts,
                require_reg_use=(item["quadrant"] == "Q1"),
                require_pop_use=(item["quadrant"] in ("Q2", "Q4_TOOL")),
                allow_zero_ops_bonus=(item["quadrant"] == "Q3"),
            )
            # Negative control (Q0): penalize unnecessary Minsky ops on trivial/irrelevance prompts!
            if item["quadrant"].startswith("Q0") and (
                rr.op_counts.get("push", 0) + rr.op_counts.get("reg", 0) > 0
            ):
                rew["total"] -= 0.15
            rollouts.append((rr, ok, rew))
            rewards.append(rew["total"])

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)

        if std_r < 1e-4:
            skipped_zero_var += 1
            step_logs.append(
                {
                    "step": step,
                    "quadrant": item["quadrant"],
                    "mean_reward": round(mean_r, 4),
                    "std_reward": round(std_r, 4),
                    "acc": sum(1 for _, ok, _ in rollouts if ok) / group_size,
                    "skipped_zero_var": True,
                }
            )
            if step % 15 == 0:
                output_dir.mkdir(parents=True, exist_ok=True)
                peft_model.save_pretrained(str(output_dir), selected_adapters=["default"])
                (output_dir / "grpo_progress.json").write_text(json.dumps(step_logs, indent=2))
                print(f"[GRPO CKPT] saved step={step} -> {output_dir}", flush=True)
            if step % 5 == 0 or step == 1:
                print(
                    f"[GRPO] step={step}/{num_steps} ({item['quadrant']}) mean_r={mean_r:.3f} std=0 (DAPO skip)",
                    flush=True,
                )
            continue

        advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]

        # 2. Exact Segment-Tree Policy Gradient Backward Pass!
        peft_model.train()
        cfg = getattr(peft_model, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = False
        opt.zero_grad(set_to_none=True)

        total_loss_val = 0.0
        total_kl_val = 0.0
        total_toks = 0
        step_parity_diff = 0.0
        step_lp_diffs: list[float] = []

        for (rr, _ok, _rew), adv in zip(rollouts, advs):
            if abs(adv) < 1e-4:
                continue
            for seg in rr.segments:
                # Reference policy log-probs FIRST (no autograd graph held while running ref)
                # Prefer frozen SFT adapter ("sft_ref") so KL regularizes against SFT rather than fighting Minsky XML syntax!
                with torch.no_grad():
                    if ref_adapter_name:
                        peft_model.set_adapter(ref_adapter_name)
                        try:
                            lp_ref, lp_old, _ = compute_segment_logprobs(peft_model, seg, device=device)
                        finally:
                            peft_model.set_adapter("default")
                    else:
                        with peft_model.disable_adapter():
                            lp_ref, lp_old, _ = compute_segment_logprobs(peft_model, seg, device=device)
                if lp_ref.numel() == 0:
                    continue

                # Forward current policy with gradients
                lp_cur, _, _ = compute_segment_logprobs(peft_model, seg, device=device)
                if lp_cur.numel() == 0:
                    continue

                # Check exact rollout-vs.-backprop parity before any gradient update!
                abs_d = (lp_cur.detach() - lp_old).abs()
                diff_now = float(abs_d.max().item())
                step_parity_diff = max(step_parity_diff, diff_now)
                step_lp_diffs.extend(abs_d.cpu().tolist())

                # PPO/GRPO clipped surrogate + unbiased approx KL (Schulman k3)
                log_ratio = (lp_cur - lp_old).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip) * adv_t
                pg_loss = -torch.min(surr1, surr2)

                kl_log_r = (lp_ref - lp_cur).clamp(-10.0, 10.0)
                kl = torch.exp(kl_log_r) - kl_log_r - 1.0
                seg_loss = (pg_loss + kl_beta * kl).mean() / group_size

                if torch.isfinite(seg_loss):
                    seg_loss.backward()
                    total_loss_val += float(seg_loss.item())
                    total_kl_val += float(kl.mean().item()) * lp_cur.numel()
                    total_toks += int(lp_cur.numel())
                else:
                    nan_steps += 1
                del lp_cur, lp_old, lp_ref, seg_loss, pg_loss, kl

        max_parity_diff_seen = max(max_parity_diff_seen, step_parity_diff)
        if total_toks > 0:
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        mean_kl = total_kl_val / max(1, total_toks)
        acc = sum(1 for _, ok, _ in rollouts if ok) / group_size
        pop_avg = sum(rr.op_counts["pop"] for rr, _, _ in rollouts) / group_size
        com_avg = sum(rr.op_counts["commit"] for rr, _, _ in rollouts) / group_size
        reg_avg = sum(rr.op_counts["reg"] for rr, _, _ in rollouts) / group_size
        peak_kv_avg = sum(rr.peak_kv for rr, _, _ in rollouts) / group_size

        step_lp_diffs.sort()
        med_lp = step_lp_diffs[len(step_lp_diffs) // 2] if step_lp_diffs else 0.0
        p95_lp = step_lp_diffs[int(0.95 * (len(step_lp_diffs) - 1))] if step_lp_diffs else 0.0
        step_logs.append(
            {
                "step": step,
                "quadrant": item["quadrant"],
                "mean_reward": round(mean_r, 4),
                "std_reward": round(std_r, 4),
                "acc": round(acc, 3),
                "loss": round(total_loss_val, 5),
                "mean_kl": round(mean_kl, 5),
                "parity_diff": round(step_parity_diff, 5),
                "parity_med": round(med_lp, 5),
                "parity_p95": round(p95_lp, 5),
                "pop_avg": round(pop_avg, 2),
                "commit_avg": round(com_avg, 2),
                "reg_avg": round(reg_avg, 2),
                "peak_kv_avg": round(peak_kv_avg, 1),
            }
        )
        if step % 15 == 0:
            output_dir.mkdir(parents=True, exist_ok=True)
            peft_model.save_pretrained(str(output_dir), selected_adapters=["default"])
            (output_dir / "grpo_progress.json").write_text(json.dumps(step_logs, indent=2))
            print(f"[GRPO CKPT] saved step={step} -> {output_dir}", flush=True)

        if step % 5 == 0 or step == 1:
            print(
                f"[GRPO] step={step}/{num_steps} ({item['quadrant']}) r={mean_r:.3f}±{std_r:.3f} "
                f"acc={acc:.2f} kl={mean_kl:.4f} lp_diff={step_parity_diff:.2e} "
                f"ops(p={pop_avg:.1f},c={com_avg:.1f},r={reg_avg:.1f}) kv={peak_kv_avg:.0f}",
                flush=True,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(output_dir), selected_adapters=["default"])
    non_skip = [x for x in step_logs if not x.get("skipped_zero_var")]
    metrics = {
        "num_steps": num_steps,
        "group_size": group_size,
        "updated_steps": len(non_skip),
        "skipped_zero_var": skipped_zero_var,
        "nan_steps": nan_steps,
        "max_rollout_vs_train_lp_diff": round(max_parity_diff_seen, 6),
        "mean_kl": round(sum(x["mean_kl"] for x in non_skip) / max(1, len(non_skip)), 5),
        "mean_std_reward": round(sum(x["std_reward"] for x in step_logs) / max(1, len(step_logs)), 4),
        "wall_s": round(time.time() - t0, 2),
        "adapter_dir": str(output_dir),
        "step_logs": step_logs,
    }
    return peft_model, metrics


@torch.no_grad()
def evaluate_arm(
    model: Any,
    tokenizer: Any,
    items: list[dict[str, Any]],
    *,
    mode: str,  # "flat_unbounded" | "flat_kv_cap" | "minsky"
    max_new_tokens: int = 2560,
    max_ops: int = 512,
    working_kv_cap: int = 4096,
    snap_fmt: str = "hybrid_q8",
    step_by_step_inject: bool = False,
) -> dict[str, Any]:
    """Evaluate one model arm across a slice of tasks."""
    model.eval()
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = True
    device = next(model.parameters()).device
    eos = getattr(tokenizer, "eos_token_id", None)
    eos_set = {eos} if isinstance(eos, int) else (set(eos) if eos else set())

    results = []
    t0 = time.time()
    for item in items:
        sys_p = MINSKY_SYSTEM_PROMPT if mode == "minsky" else FLAT_SYSTEM_PROMPT
        prompt_ids = _format_prompt_ids(tokenizer, sys_p, item["prompt"])
        if mode == "flat_kv_cap" and len(prompt_ids) > working_kv_cap - 256:
            # Left-truncate middle/prefix to stay inside the matched working-KV cap
            keep_tail = working_kv_cap - 256
            prompt_ids = prompt_ids[:128] + prompt_ids[-(keep_tail - 128) :]

        if mode == "minsky":
            rr = run_minsky_rollout(
                model,
                tokenizer,
                prompt_ids,
                max_new_tokens=max_new_tokens,
                max_ops=max_ops,
                temperature=0.0,
                snap_fmt=snap_fmt,
                step_by_step_inject=step_by_step_inject,
                working_kv_cap=working_kv_cap,
                task_env=item.get("task_env"),
            )
            ok = verify_answer(
                rr.final_active_text,
                item["gold"],
                item.get("answer_type", "int"),
                full_transcript=rr.full_transcript,
            )
            results.append(
                {
                    "id": item["id"],
                    "ok": ok,
                    "peak_kv": rr.peak_kv,
                    "final_kv": rr.final_kv,
                    "gen_toks": rr.total_generated,
                    "truncated": rr.truncated,
                    "ops": rr.op_counts,
                    "wall_s": round(rr.wall_s, 3),
                }
            )
        else:
            # Fair apples-to-apples flat baseline: ALSO executes <read_file> and <tool_call>
            # into flat append-only KV (no Minsky push/pop/reg)!
            t_item = time.perf_counter()
            last_logits, cache = feed_tokens_to_cache(model, prompt_ids, None, start_pos=0, device=device)
            gen_ids: list[int] = []
            recent_ids: list[int] = []
            transcript_parts: list[str] = []
            cur_pos = len(prompt_ids)
            trunc = False
            cap = 32768 if mode == "flat_unbounded" else working_kv_cap
            env = item.get("task_env") or {}
            tool_calls_seen = 0
            for _ in range(max_new_tokens):
                if cur_pos >= cap:
                    trunc = True
                    break
                nxt = int(torch.argmax(last_logits).item())
                gen_ids.append(nxt)
                recent_ids.append(nxt)
                if nxt in eos_set:
                    transcript_parts.append(tokenizer.decode(recent_ids, skip_special_tokens=False))
                    break
                last_logits, cache = feed_tokens_to_cache(model, [nxt], cache, start_pos=cur_pos, device=device)
                cur_pos += 1
                rec_txt = tokenizer.decode(recent_ids, skip_special_tokens=False)
                if "/>" in rec_txt or "</tool_call>" in rec_txt:
                    parsed = parse_trailing_op(rec_txt)
                    if parsed and parsed["op"] in ("read_file", "tool_call"):
                        if parsed["op"] == "tool_call" and not (
                            callable(env.get("tool_executor")) or env.get("tool_responses") or env.get("tool_seq_obs")
                        ):
                            parsed = None
                        elif parsed["op"] == "read_file" and not env.get("files"):
                            parsed = None
                    if parsed and parsed["op"] in ("read_file", "tool_call"):
                        transcript_parts.append(rec_txt)
                        recent_ids = []
                        if parsed["op"] == "read_file":
                            body = env.get("files", {}).get(parsed["name"], "")
                            if body:
                                req_p = int(parsed.get("page", 1))
                                p_chars = int(env.get("page_chars", DEFAULT_PAGE_CHARS))
                                ptxt, cp, tp = slice_file_page(str(body), page=req_p, page_chars=p_chars)
                                inj = (
                                    format_file_content_tag(parsed["name"], ptxt, page=cp, total_pages=tp)
                                    if ptxt
                                    else f'\n<minsky_err>page_out_of_range:{parsed["name"]}:{req_p}/{tp}</minsky_err>\n'
                                )
                            else:
                                inj = f'\n<minsky_err>file_not_found:{parsed["name"]}</minsky_err>\n'
                        else:
                            tool_calls_seen += 1
                            obs = env.get("tool_responses", {}).get(parsed["payload"])
                            if obs is None:
                                seq = env.get("tool_seq_obs", [])
                                obs = seq[tool_calls_seen - 1] if 0 <= tool_calls_seen - 1 < len(seq) else '{"error":"unknown"}'
                            inj = format_tool_obs_tag(str(obs))
                        inj_ids = tokenizer.encode(inj, add_special_tokens=False)
                        if cur_pos + len(inj_ids) >= cap:
                            trunc = True
                            break
                        last_logits, cache = feed_tokens_to_cache(
                            model, inj_ids, cache, start_pos=cur_pos, device=device, step_by_step=step_by_step_inject
                        )
                        cur_pos += len(inj_ids)
                        transcript_parts.append(inj)
            else:
                trunc = True
            if recent_ids:
                transcript_parts.append(tokenizer.decode(recent_ids, skip_special_tokens=False))
            del cache
            txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            full_t = "".join(transcript_parts)
            ok = verify_answer(txt, item["gold"], item.get("answer_type", "int"), full_transcript=full_t)
            results.append(
                {
                    "id": item["id"],
                    "ok": ok,
                    "peak_kv": cur_pos,
                    "final_kv": cur_pos,
                    "gen_toks": len(gen_ids),
                    "truncated": trunc,
                    "ops": {},
                    "wall_s": round(time.perf_counter() - t_item, 3),
                }
            )

    n = max(1, len(results))
    return {
        "mode": mode,
        "n": len(results),
        "acc": round(sum(1 for r in results if r["ok"]) / n, 4),
        "trunc_rate": round(sum(1 for r in results if r["truncated"]) / n, 4),
        "mean_peak_kv": round(sum(r["peak_kv"] for r in results) / n, 1),
        "mean_final_kv": round(sum(r["final_kv"] for r in results) / n, 1),
        "mean_wall_s": round(sum(r["wall_s"] for r in results) / n, 3),
        "total_wall_s": round(time.time() - t0, 2),
        "op_totals": {
            k: sum(r["ops"].get(k, 0) for r in results)
            for k in ("push", "pop", "commit", "load", "reg", "syntax_err", "wasted_load")
        },
        "items": results,
    }


def run_layer2a_pipeline(
    *,
    model_id: str,
    stage: str,
    dataset_payload: dict[str, Any],
    config: dict[str, Any],
    run_dir: Path,
    loader_fn: Any,
) -> dict[str, Any]:
    """Unified Layer-2a entrypoint (stage='gate1' or 'full')."""
    t0 = time.time()
    model, tok = loader_fn(model_id, dtype_str=config.get("dtype", "bfloat16"))
    sft_items = dataset_payload.get("sft_train", dataset_payload.get("train", []))
    rlvr_items = dataset_payload.get("rlvr_train", dataset_payload.get("train", []))
    eval_suites = dataset_payload["eval_suites"]

    snap_fmt = config.get("snap_fmt", "hybrid_q8")
    step_inject = bool(config.get("step_by_step_inject", False))
    kv_cap = int(config.get("working_kv_cap", 4096))

    # 0. Matched Steelmanned Flat-SFT Baseline (identical tasks & paged <read_file>/<tool_call>, 0 Minsky ops!)
    flat_sft_dir = config.get("flat_sft_adapter_dir") or str(run_dir / "flat_sft_lora")
    flat_sft_metrics: dict[str, Any] = {}
    if bool(config.get("train_flat_sft", False)) and not Path(flat_sft_dir).exists():
        print(f"[FLAT-SFT] Training matched steelmanned Flat-SFT baseline -> {flat_sft_dir}", flush=True)
        peft_flat, flat_sft_metrics = run_stage1_sft(
            model,
            tok,
            sft_items,
            output_dir=Path(flat_sft_dir),
            lora_r=int(config.get("lora_r", 32)),
            lora_alpha=int(config.get("lora_alpha", 64)),
            lr=float(config.get("sft_lr", 2e-4)),
            epochs=int(config.get("flat_sft_epochs", 1)),
            grad_accum=int(config.get("grad_accum", 8)),
            max_seq_len=int(config.get("flat_sft_max_seq_len", 4096)),
            action_key="flat_gold_actions",
            system_prompt=FLAT_SYSTEM_PROMPT,
            tag="FLAT-SFT",
        )
        # Cleanly unload Flat-SFT LoRA from base weights before training Minsky-v3!
        model = peft_flat.unload()
        del peft_flat
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif Path(flat_sft_dir).exists():
        flat_sft_metrics = {"resumed_from": str(flat_sft_dir)}

    # 1. Stage-1 Minsky SFT LoRA (or resume from existing adapter for stage='full')
    resume_dir = config.get("resume_adapter_dir")
    if resume_dir and Path(resume_dir).exists():
        from peft import PeftModel

        print(f"[RESUME] Loading existing LoRA adapter from {resume_dir}", flush=True)
        peft_model = PeftModel.from_pretrained(model, resume_dir, is_trainable=True)
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()
        if hasattr(peft_model, "gradient_checkpointing_enable"):
            try:
                peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                peft_model.gradient_checkpointing_enable()
        sft_metrics = {"resumed_from": str(resume_dir)}
    else:
        peft_model, sft_metrics = run_stage1_sft(
            model,
            tok,
            sft_items,
            output_dir=run_dir / "sft_lora",
            lora_r=int(config.get("lora_r", 32)),
            lora_alpha=int(config.get("lora_alpha", 64)),
            lr=float(config.get("sft_lr", 2e-4)),
            epochs=int(config.get("sft_epochs", 1)),
            grad_accum=int(config.get("grad_accum", 8)),
            max_seq_len=int(config.get("max_seq_len", 3072)),
            action_key="gold_actions",
            system_prompt=MINSKY_SYSTEM_PROMPT,
            tag="SFT",
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Load frozen SFT reference adapter for true KL-from-SFT regularization during GRPO
    ref_adapter_name: str | None = None
    sft_ref_dir = config.get("sft_ref_dir") or (str(resume_dir) if resume_dir else str(run_dir / "sft_lora"))
    if sft_ref_dir and Path(sft_ref_dir).exists():
        print(f"[GRPO] Loading frozen SFT reference adapter 'sft_ref' from {sft_ref_dir}", flush=True)
        peft_model.load_adapter(str(sft_ref_dir), adapter_name="sft_ref", is_trainable=False)
        peft_model.set_adapter("default")
        ref_adapter_name = "sft_ref"

    # 2. Stage-2 Online Segment-Tree GRPO
    grpo_steps = int(config.get("grpo_steps", 30 if stage == "gate1" else 96))
    peft_model, grpo_metrics = run_stage2_segment_grpo(
        peft_model,
        tok,
        rlvr_items,
        output_dir=run_dir / "grpo_lora",
        num_steps=grpo_steps,
        group_size=int(config.get("group_size", 6)),
        lr=float(config.get("grpo_lr", 1.5e-5)),
        kl_beta=float(config.get("kl_beta", 0.04)),
        snap_fmt=snap_fmt,
        step_by_step_inject=step_inject,
        max_new_tokens=int(config.get("rollout_max_new_tokens", 1536)),
        max_ops=int(config.get("max_ops", 512)),
        working_kv_cap=kv_cap,
        temperature=float(config.get("grpo_temperature", 0.95)),
        ref_adapter_name=ref_adapter_name,
    )

    # Optionally attach Flat-SFT adapter for apples-to-apples steelmanned eval!
    has_flat_sft = Path(flat_sft_dir).exists()
    if has_flat_sft:
        print(f"[EVAL] Attaching steelmanned 'flat_sft' adapter from {flat_sft_dir}", flush=True)
        peft_model.load_adapter(str(flat_sft_dir), adapter_name="flat_sft", is_trainable=False)
        peft_model.set_adapter("default")

    # 3. Head-to-Head Eval (Stock Flat + Steelmanned Flat-SFT vs. Minsky-v3 GRPO)
    eval_limit = int(config.get("eval_limit_per_suite", 8 if stage == "gate1" else 12))
    eval_max_new = int(config.get("eval_max_new_tokens", 2560))
    eval_max_ops = int(config.get("max_ops", 512))
    eval_report: dict[str, Any] = {}
    for suite_name, suite_items in eval_suites.items():
        if not suite_items:
            continue
        sub = suite_items[:eval_limit]
        # Uniform strict working-KV cap across ALL suites (including Q1 OOD 4x!)
        suite_kv_cap = kv_cap
        print(f"[EVAL] Suite {suite_name} (n={len(sub)}, kv_cap={suite_kv_cap})...", flush=True)
        # Stock flat (disable ALL adapters!)
        with peft_model.disable_adapter():
            flat_unb = evaluate_arm(peft_model, tok, sub, mode="flat_unbounded", max_new_tokens=eval_max_new, max_ops=eval_max_ops, working_kv_cap=suite_kv_cap)
        flat_sft_unb = None
        flat_sft_cap = None
        if has_flat_sft:
            peft_model.set_adapter("flat_sft")
            flat_sft_unb = evaluate_arm(peft_model, tok, sub, mode="flat_unbounded", max_new_tokens=eval_max_new, max_ops=eval_max_ops, working_kv_cap=suite_kv_cap)
            flat_sft_cap = evaluate_arm(peft_model, tok, sub, mode="flat_kv_cap", max_new_tokens=eval_max_new, max_ops=eval_max_ops, working_kv_cap=suite_kv_cap)
        peft_model.set_adapter("default")
        minsky_grpo = evaluate_arm(
            peft_model,
            tok,
            sub,
            mode="minsky",
            max_new_tokens=eval_max_new,
            max_ops=eval_max_ops,
            working_kv_cap=suite_kv_cap,
            snap_fmt=snap_fmt,
            step_by_step_inject=step_inject,
        )
        entry: dict[str, Any] = {
            "flat_unbounded": flat_unb,
            "minsky_grpo": minsky_grpo,
        }
        if flat_sft_unb is not None and flat_sft_cap is not None:
            entry["flat_sft_unbounded"] = flat_sft_unb
            entry["flat_sft_kv_cap"] = flat_sft_cap
        eval_report[suite_name] = entry
        f_sft_str = (
            f"FlatSFTUnb={flat_sft_unb['acc']*100:5.1f}% (kv={flat_sft_unb['mean_peak_kv']:.0f}) | "
            f"FlatSFTCap={flat_sft_cap['acc']*100:5.1f}% | "
            if flat_sft_unb is not None
            else ""
        )
        print(
            f"[EVAL] {suite_name:28s} | StockFlat={flat_unb['acc']*100:5.1f}% | {f_sft_str}"
            f"MinskyGRPO={minsky_grpo['acc']*100:5.1f}% (kv={minsky_grpo['mean_peak_kv']:.0f}, ops={minsky_grpo['op_totals']})",
            flush=True,
        )

    receipt = {
        "stage": stage,
        "model_id": model_id,
        "config": config,
        "flat_sft": flat_sft_metrics,
        "sft": sft_metrics,
        "grpo": grpo_metrics,
        "eval": eval_report,
        "wall_s": round(time.time() - t0, 2),
    }
    (run_dir / f"receipt_{stage}.json").write_text(json.dumps(receipt, indent=2))
    return receipt
