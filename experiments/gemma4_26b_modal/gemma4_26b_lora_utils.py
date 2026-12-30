#!/usr/bin/env python3
"""gemma4_26b_lora_utils.py — Hardened Shared Architecture, Masking, FP32 Router-Bias `b_f`,
Native-Order Softcapped CE Loss, Exact Chunked Expert Hashing, Eureka Flat Export,
and Unified Live-Cache Stateful Decoder (Arm A / Arm B / Arm C Physical `PUSH`/`POP`/`RET`).

Imports read-only Pass 2 primitives from `experiments/gemma4_minsky/`:
  - `Gemma4MinskyCacheManager`, `feed_tokens_gemma4`, `get_gemma4_cache_seq_len`
  - `BoundedFrameRouterBias`, `certify_router_stability`, `TransactionalTMSGraph`
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
REPO_EXP_DIR = THIS_DIR.parent


def _ensure_readonly_imports() -> None:
    candidates = [
        REPO_EXP_DIR / "gemma4_minsky",
        REPO_EXP_DIR / "aa_v5_elite",
        REPO_EXP_DIR / "layer2b_nvme_experts",
        REPO_EXP_DIR / "layer2c_crown_thinking",
        REPO_EXP_DIR / "layer12_dense_rlvr",
        Path("/tmp/minsky_g4_26b/gemma4_minsky"),
        Path("/tmp/minsky_g4_26b/aa_v5_elite"),
        Path("/tmp/minsky_g4_26b/experiments/layer2b_nvme_experts"),
        Path("/tmp/minsky_g4_26b/experiments/layer2c_crown_thinking"),
        Path("/tmp/minsky_g4_26b/experiments/layer12_dense_rlvr"),
    ]
    for p in candidates:
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


_ensure_readonly_imports()

from gemma4_minsky_cache import (  # noqa: E402
    Gemma4MinskyCacheManager,
    feed_tokens_gemma4,
    get_gemma4_cache_seq_len,
)
from gemma4_pass2_mechanisms import (  # noqa: E402
    BoundedFrameRouterBias,
    TransactionalTMSGraph,
    certify_router_stability,
)

# ---------------------------------------------------------------------------
# 1. Gemma 4 Native Prompting, Thinking Channel Normalization & Masking Rules
# ---------------------------------------------------------------------------

GEMMA4_EXEC_RECOVER_SYSTEM_PROMPT = (
    "You are E_exec_recover, a Minsky-native execution, verification, and recovery specialist.\n"
    "Rules:\n"
    "1. Reason concisely inside your thinking channel and ground every step in observed tool or sandbox outputs.\n"
    "2. Distinguish reversible KV state (`<minsky_push>`/`<minsky_pop>`/`<minsky_ret>`) from monotonic disk/process state: "
    "popping a noisy trace evicts KV scratchpad tokens but does NOT undo files or running background jobs on disk.\n"
    "3. Keep a first answer if verification passes (STOP without unnecessary edits); "
    "trigger recovery ONLY when a test, invariant, timeout, or unit/schema check fails.\n"
    "4. Always close your thinking channel and emit the exact required final deliverable cleanly."
)

GEMMA4_TURN_OPEN = "<|turn>"
GEMMA4_TURN_CLOSE = "<turn|>"
GEMMA4_THOUGHT_OPEN = "<|channel>thought\n"
GEMMA4_THOUGHT_CLOSE = "<channel|>"
GEMMA4_TOOL_RESP_STOP = "<|tool_response>"
GEMMA4_EOS_STRINGS = ("<turn|>", "<eos>", "<pad>", "<|tool_response>")

MASKED_ROLES = frozenset({"prompt", "thought_prefix", "failed_action", "tool_output", "minsky_ret"})
SUPERVISED_ROLES = frozenset({"minsky_ctrl", "verified_action", "eos"})

# Exact PEFT regex targeting ONLY text-backbone Attention + Shared Dense MLP (0 vision, 0 experts, 0 router, 0 k_norm!)
SHARED_LORA_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))$"
)

# Forbidden leak patterns inside decoded supervised training tokens
_FORBIDDEN_SUP_PAT = re.compile(
    r"(?i)<\s*/?\s*min[sk]{2}y_ret\b|<\s*/?\s*think\s*>|<\|channel>",
)


def get_gemma4_eos_ids(tok: Any, model: Any | None = None) -> set[int]:
    """Return complete Gemma 4 generation EOS IDs (`[1, 106, 50]` = `<eos>`, `<turn|>`, `<|tool_response>`)."""
    eos_ids: set[int] = set()
    if model is not None:
        gcfg = getattr(model, "generation_config", None)
        g_eos = getattr(gcfg, "eos_token_id", None) if gcfg is not None else None
        if isinstance(g_eos, int):
            eos_ids.add(g_eos)
        elif isinstance(g_eos, (list, tuple, set)):
            eos_ids.update(int(x) for x in g_eos)
    raw_eos = getattr(tok, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_ids.add(raw_eos)
    elif isinstance(raw_eos, (list, tuple, set)):
        eos_ids.update(int(x) for x in raw_eos)
    for sp in (GEMMA4_TURN_CLOSE, GEMMA4_TOOL_RESP_STOP):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    if not eos_ids:
        eos_ids.add(1)
    return eos_ids


def get_gemma4_turn_close_id(tok: Any) -> int:
    tid = tok.convert_tokens_to_ids(GEMMA4_TURN_CLOSE)
    if isinstance(tid, int) and tid >= 0:
        return tid
    raw_eos = getattr(tok, "eos_token_id", 1)
    return int(raw_eos[0] if isinstance(raw_eos, (list, tuple)) else raw_eos)


def format_gemma4_chat_prompt(tok: Any, sys_p: str, usr_p: str, *, enable_thinking: bool = True) -> str:
    """Format prompt using Gemma 4's official `chat_template.jinja` (`<bos><|turn>system...<|turn>model\\n`)."""
    msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def split_gemma4_prompt_for_push(prompt_str: str) -> tuple[str, str]:
    """Split `<bos>...<|turn>user\\n{usr}<turn|>\\n<|turn>model\\n` right BEFORE `<turn|>\\n<|turn>model\\n`."""
    suffix = "<turn|>\n<|turn>model\n"
    if prompt_str.endswith(suffix):
        return prompt_str[: -len(suffix)], suffix
    alt_suffix = "<|turn>model\n"
    if prompt_str.endswith(alt_suffix):
        return prompt_str[: -len(alt_suffix)], alt_suffix
    return prompt_str, ""


def strip_gemma4_special_tail(text: str) -> str:
    s = text
    for tok_s in GEMMA4_EOS_STRINGS:
        s = s.replace(tok_s, "")
    return s


def extract_gemma4_visible_and_thought(raw_text: str, *, finished_eos: bool = True) -> tuple[str, str, bool]:
    """Strict zero-leakage Gemma 4 thought/visible parser (Astra Audit Finding #13 hardened!).

    Rejects:
      - Any unmatched `<|channel>` opening (`n_open != n_close` or `<|channel>` occurring AFTER last `<channel|>`)
      - Any empty visible suffix after `<channel|>`
      - Any unclosed `<think>` tag
      - Truncated outputs without EOS and without a closed channel
    """
    s = strip_gemma4_special_tail(raw_text)
    n_open = s.count("<|channel>")
    n_close = s.count(GEMMA4_THOUGHT_CLOSE)

    if n_open > 0 or n_close > 0:
        # Reject unmatched openings or reopened channel after last close!
        if n_open > n_close:
            return s.strip(), "", False
        last_close = s.rfind(GEMMA4_THOUGHT_CLOSE)
        last_open = s.rfind("<|channel>")
        if last_open > last_close:
            return s.strip(), "", False
        before = s[:last_close]
        after = s[last_close + len(GEMMA4_THOUGHT_CLOSE) :]
        if "<|channel>" in after or "<think>" in after:
            return s.strip(), "", False
        thought = before.replace("<|channel>thought", "", 1).strip()
        vis = after.strip()
        return thought, vis, bool(vis)

    # No Gemma 4 channel tags present: reject legacy unclosed <think>
    if "<think>" in s and "</think>" not in s:
        return s.strip(), "", False
    if "</think>" in s:
        if s.rfind("<think>") > s.rfind("</think>"):
            return s.strip(), "", False
        before, after = s.rsplit("</think>", 1)
        vis = after.strip()
        return before.strip(), vis, bool(vis)
    if finished_eos:
        vis = s.strip()
        return "", vis, bool(vis)
    return s.strip(), "", False


def normalize_gemma4_for_grader(raw_text: str, *, finished_eos: bool = True) -> str:
    """Bridge Gemma 4 output to `isolated_sandbox_and_graders.py` with ZERO thought-body leakage!

    Returns `""` on any invalid/unclosed thought (discarding thought body completely so an embedded
    `</think>` inside an unclosed Gemma thought can NEVER fool downstream graders!).
    When valid, returns strictly `"</think>\\n" + vis` (thought body completely stripped!).
    """
    _thought, vis, ok_vis = extract_gemma4_visible_and_thought(raw_text, finished_eos=finished_eos)
    if not ok_vis:
        return ""
    # Strip any stray legacy think tags from visible text only if paired/empty; never rescue from thoughts!
    return f"</think>\n{vis}"


# ---------------------------------------------------------------------------
# 2. Segment-Exact Action-Only Tokenization & Zero-Leakage Assertions
# ---------------------------------------------------------------------------

def encode_segmented_example(
    tok: Any,
    segments: list[dict[str, Any]],
    *,
    max_seq: int = 4096,
) -> dict[str, Any] | None:
    """Encode typed segments independently so token boundaries NEVER bleed loss across masked/supervised spans.

    Returns `None` if `len(input_ids) > max_seq` (NEVER silently truncates the final deliverable!).
    Raises `AssertionError` if ANY masked role leaks into loss OR if decoded supervised spans contain
    case/typo variants of `<minsky_ret>`, `<think>`, `</think>`, or `<|channel>`.
    """
    input_ids: list[int] = []
    labels: list[int] = []
    role_tok_counts: dict[str, int] = {}

    for seg in segments:
        role = str(seg["role"])
        mask = int(seg["loss_mask"])
        text = str(seg["text"])
        if role in MASKED_ROLES and mask != 0:
            raise AssertionError(f"Masked role {role!r} illegally given loss_mask={mask}")
        if role not in MASKED_ROLES and role not in SUPERVISED_ROLES:
            raise AssertionError(f"Unknown segment role: {role!r}")
        if not text:
            continue
        ids = tok.encode(text, add_special_tokens=False)
        if not ids:
            continue
        input_ids.extend(ids)
        if mask == 1:
            labels.extend(ids)
        else:
            labels.extend([-100] * len(ids))
        role_tok_counts[role] = role_tok_counts.get(role, 0) + len(ids)

    if not input_ids or len(input_ids) > max_seq:
        return None

    if labels[-1] == -100:
        raise AssertionError("Final token is masked (-100) — EOS/final deliverable lost!")
    sup_toks = sum(1 for x in labels if x != -100)
    expected_sup = sum(cnt for r, cnt in role_tok_counts.items() if r in SUPERVISED_ROLES)
    if sup_toks != expected_sup or sup_toks < 2:
        raise AssertionError(f"Supervised token mismatch: actual={sup_toks} != expected={expected_sup}")

    sup_only_ids = [tid for tid, lb in zip(input_ids, labels) if lb != -100]
    sup_decoded = tok.decode(sup_only_ids, skip_special_tokens=False)
    bad_m = _FORBIDDEN_SUP_PAT.search(sup_decoded)
    if bad_m:
        raise AssertionError(f"Forbidden masked/thought tag leaked into supervised loss: {bad_m.group(0)!r}")

    return {
        "input_ids": input_ids,
        "labels": labels,
        "n_total_toks": len(input_ids),
        "n_sup_toks": sup_toks,
        "role_tok_counts": role_tok_counts,
    }


# ---------------------------------------------------------------------------
# 3. Exact Shared-Trunk LoRA + FP32-Parity Bounded Frame Router Bias `b_f`
# ---------------------------------------------------------------------------

def expected_gemma4_shared_lora_params(config: Any, r: int = 64) -> int:
    """Analytical exact parameter count for `r`-rank LoRA on Attention + Shared Dense MLP only."""
    tc = config.get_text_config() if hasattr(config, "get_text_config") else config
    td = tc.to_dict() if hasattr(tc, "to_dict") else dict(tc.__dict__)
    d_model = int(td["hidden_size"])
    d_ff = int(td["intermediate_size"])
    h_q_def = int(td["num_attention_heads"])
    h_kv_swa_def = int(td["num_key_value_heads"])
    h_kv_glob_def = int(td.get("num_global_key_value_heads") or h_kv_swa_def)
    d_swa_def = int(td["head_dim"])
    d_glob_def = int(td.get("global_head_dim") or d_swa_def)
    k_eq_v = bool(td.get("attention_k_eq_v", False))
    layer_types = list(td["layer_types"])
    per_layer = getattr(tc, "per_layer_config", None)

    total = 0
    for idx, lt in enumerate(layer_types):
        is_full = (lt == "full_attention")
        if per_layer is not None and idx < len(per_layer):
            lc = per_layer[idx]
            h_q = int(getattr(lc, "num_attention_heads", h_q_def))
            h_kv = int(getattr(lc, "num_key_value_heads", h_kv_glob_def if is_full else h_kv_swa_def))
            hd = int(getattr(lc, "head_dim", d_glob_def if is_full else d_swa_def))
        else:
            h_q = h_q_def
            h_kv = h_kv_glob_def if is_full else h_kv_swa_def
            hd = d_glob_def if is_full else d_swa_def
        q_out = h_q * hd
        kv_out = h_kv * hd
        total += r * (d_model + q_out)  # q_proj
        total += r * (q_out + d_model)  # o_proj
        total += r * (d_model + kv_out)  # k_proj
        if not (is_full and k_eq_v):
            total += r * (d_model + kv_out)  # v_proj
        total += 3 * r * (d_model + d_ff)  # gate_proj, up_proj, down_proj
    return int(total)


def attach_gemma4_shared_lora(
    model: Any,
    *,
    r: int = 64,
    lora_alpha: int = 128,
    lora_dropout: float = 0.05,
) -> tuple[Any, dict[str, Any]]:
    """Attach exact Attn + Shared-MLP LoRA (`74,342,400` params at r=64 on 26B-A4B); keep all else frozen."""
    from peft import LoraConfig, get_peft_model

    lcfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=SHARED_LORA_TARGET_REGEX,
    )
    peft_model = get_peft_model(model, lcfg)

    trainable_names: list[str] = []
    trainable_params = 0
    forbidden_hits: list[str] = []
    for name, p in peft_model.named_parameters():
        if p.requires_grad:
            if any(
                bad in name
                for bad in ("experts", "vision_tower", "embed_vision", "multi_modal_projector", "k_norm", "router", "lm_head", "embed_tokens")
            ):
                forbidden_hits.append(name)
            trainable_names.append(name)
            trainable_params += p.numel()

    if forbidden_hits:
        raise RuntimeError(f"Forbidden parameters became trainable: {forbidden_hits[:10]}")

    exp_params = expected_gemma4_shared_lora_params(model.config, r=r)
    if trainable_params != exp_params:
        raise RuntimeError(
            f"Shared LoRA param count mismatch: actual={trainable_params:,} != analytical_expected={exp_params:,} "
            f"(n_tensors={len(trainable_names)})"
        )

    return peft_model, {
        "lora_r": r,
        "lora_alpha": lora_alpha,
        "trainable_lora_params": trainable_params,
        "trainable_lora_bf16_bytes": trainable_params * 2,
        "trainable_lora_tensors": len(trainable_names),
        "target_regex": SHARED_LORA_TARGET_REGEX,
    }


def _find_text_layers(model: Any) -> Any:
    cur = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(cur, "model") and hasattr(cur.model, "language_model") and hasattr(cur.model.language_model, "layers"):
        return cur.model.language_model.layers
    if hasattr(cur, "model") and hasattr(cur.model, "layers"):
        return cur.model.layers
    if hasattr(cur, "language_model") and hasattr(cur.language_model, "layers"):
        return cur.language_model.layers
    raise AttributeError(f"Could not locate Gemma 4 text layers on {type(model).__name__}")


def _find_backbone_and_lmhead(model: Any) -> tuple[Any, Any, Any]:
    base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = base_m.get_output_embeddings()
    tc = base_m.config.get_text_config() if hasattr(base_m.config, "get_text_config") else base_m.config
    if hasattr(base_m, "model") and hasattr(base_m.model, "language_model"):
        backbone = base_m.model.language_model
    elif hasattr(base_m, "model"):
        backbone = base_m.model
    else:
        backbone = base_m
    return backbone, lm_head, tc


class RouterBiasHookManager:
    """Differentiable, gradient-checkpointing-safe FP32 hook attaching `BoundedFrameRouterBias` to `router.proj`.

    Performs addition strictly in FP32 (`out.float() + b_l.float()`) so live router softmax/top-k
    matches KL regularization and `certify_router_stability()` bit-for-bit (Astra Finding #8).
    """

    def __init__(self, model: Any, router_bias: BoundedFrameRouterBias) -> None:
        self.model = model
        self.bf = router_bias
        self.enabled: bool = True
        self.capture_z_base: bool = False
        self.captured_z_base: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []
        self._install()

    def _install(self) -> None:
        layers = _find_text_layers(self.model)
        attached = 0
        for idx, lyr in enumerate(layers):
            router = getattr(lyr, "router", None)
            proj = getattr(router, "proj", None) if router is not None else None
            if proj is None:
                continue

            def _make_hook(layer_idx: int):
                def _hook(_mod: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                    out_f32 = out.float()
                    if self.capture_z_base:
                        self.captured_z_base[layer_idx] = out_f32.detach()
                    if not self.enabled:
                        return out
                    b_l = self.bf.bias_for_layer(layer_idx).to(device=out.device, dtype=torch.float32)
                    return out_f32 + b_l

                return _hook

            self._handles.append(proj.register_forward_hook(_make_hook(idx)))
            attached += 1
        if attached != self.bf.num_layers:
            raise RuntimeError(f"Expected {self.bf.num_layers} MoE router.proj hooks, attached {attached}")

    def clear_captured(self) -> None:
        self.captured_z_base.clear()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.captured_z_base.clear()

    def compute_regularizer(
        self,
        *,
        lambda_kl: float = 0.05,
        lambda_l2: float = 0.01,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Full 128-way FP32 KL(softmax(z_base) || softmax(z_base + b_f)) + L2 reg directly on `self.bf`."""
        dev = self.bf.u.device
        kl_acc = torch.zeros((), dtype=torch.float32, device=dev)
        l2_acc = torch.zeros((), dtype=torch.float32, device=dev)
        n_layers = 0
        for l_idx, z_base in sorted(self.captured_z_base.items()):
            zb = z_base.to(device=dev, dtype=torch.float32)
            if action_mask is not None:
                flat_m = action_mask.reshape(-1).to(device=dev)
                if zb.dim() == 2 and zb.shape[0] == flat_m.shape[0] and bool(flat_m.any()):
                    zb = zb[flat_m]
            b_l = self.bf.bias_for_layer(l_idx).to(device=dev, dtype=torch.float32)
            p_base = F.softmax(zb, dim=-1)
            log_p_base = F.log_softmax(zb, dim=-1)
            log_p_bias = F.log_softmax(zb + b_l, dim=-1)
            kl_l = (p_base * (log_p_base - log_p_bias)).sum(dim=-1).mean()
            kl_acc = kl_acc + kl_l
            l2_acc = l2_acc + b_l.pow(2).mean()
            n_layers += 1

        if n_layers == 0:
            z = self.bf.u.sum() * 0.0
            return z, {"kl": 0.0, "l2": 0.0, "reg_loss": 0.0}
        kl_mean = kl_acc / float(n_layers)
        l2_mean = l2_acc / float(n_layers)
        reg_loss = lambda_kl * kl_mean + lambda_l2 * l2_mean
        return reg_loss, {
            "kl": float(kl_mean.detach().item()),
            "l2": float(l2_mean.detach().item()),
            "reg_loss": float(reg_loss.detach().item()),
        }

    @torch.no_grad()
    def summarize_stability(self, *, top_k: int = 8) -> dict[str, Any]:
        """Certify exact FP32 router margin stability (`2 ||b_f||_inf < z_(k) - z_(k+1)`) across captured layers."""
        certs = []
        max_b = 0.0
        mean_abs_b = 0.0
        max_mean_drift = 0.0
        for l_idx in range(self.bf.num_layers):
            b_l = self.bf.bias_for_layer(l_idx).detach().float()
            max_b = max(max_b, float(b_l.abs().max().item()))
            mean_abs_b += float(b_l.abs().mean().item())
            max_mean_drift = max(max_mean_drift, abs(float(b_l.mean().item())))
            if l_idx in self.captured_z_base:
                c = certify_router_stability(self.captured_z_base[l_idx], b_l, top_k=top_k)
                certs.append(c)
        tot_toks = sum(int(c["n_tokens"]) for c in certs)
        tot_cert = sum(int(c["n_certified"]) for c in certs)
        tot_changed = sum(int(c["total_changed_sets"]) for c in certs)
        return {
            "payload_bytes_bf16": self.bf.payload_bytes_bf16(),
            "alpha": self.bf.alpha,
            "max_abs_bf": round(max_b, 6),
            "mean_abs_bf": round(mean_abs_b / max(1, self.bf.num_layers), 6),
            "max_zero_mean_err": round(max_mean_drift, 9),
            "n_layers_certified": len(certs),
            "certified_margin_rate": round(tot_cert / max(1, tot_toks), 4) if certs else None,
            "exact_topk_match_rate": round(1.0 - (tot_changed / max(1, tot_toks)), 4) if certs else None,
            "certificate_violations": sum(int(c["certified_violations"]) for c in certs),
        }


# ---------------------------------------------------------------------------
# 4. Exact Native-Order Softcapped (`30.0`) Chunked Cross-Entropy Loss
# ---------------------------------------------------------------------------

def compute_softcapped_chunked_ce_loss(
    model: Any,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Exact Gemma 4 CE loss applying `final_logit_softcapping=30.0` BEFORE FP32 CE cast (Astra Finding #9)."""
    backbone, lm_head, tc = _find_backbone_and_lmhead(model)
    softcap = getattr(tc, "final_logit_softcapping", None)

    out_bb = backbone(input_ids=input_ids, use_cache=False)
    h = out_bb.last_hidden_state[:, :-1, :]  # [B, T-1, D]
    y = labels[:, 1:]                        # [B, T-1]
    valid_mask = y.ne(-100)
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return h.sum() * 0.0

    h_act = h[valid_mask]  # [N_act, D]
    y_act = y[valid_mask]  # [N_act]
    loss_sum = h.new_zeros((), dtype=torch.float32)
    for s in range(0, h_act.size(0), chunk_size):
        logits_c = lm_head(h_act[s : s + chunk_size])
        if softcap is not None:
            sc = float(softcap)
            logits_c = logits_c / sc
            logits_c = torch.tanh(logits_c)
            logits_c = logits_c * sc
        loss_sum = loss_sum + F.cross_entropy(logits_c.float(), y_act[s : s + chunk_size], reduction="sum")
    return loss_sum / float(n_valid)


# ---------------------------------------------------------------------------
# 5. Exact Full-Byte Frozen Component Hashes (`k_norm` + ALL 128 Experts)
# ---------------------------------------------------------------------------

def _hash_tensor_full_bytes_chunked(t: torch.Tensor, hasher: Any, chunk_elems: int = 16_777_216) -> None:
    """Hash EVERY SINGLE raw byte of `t` in ordered contiguous chunks (Astra Finding #21 — zero blind spots!)."""
    flat_u8 = t.detach().contiguous().reshape(-1).view(torch.uint8)
    n_bytes = flat_u8.numel()
    for off in range(0, n_bytes, chunk_elems):
        chunk_cpu = flat_u8[off : off + chunk_elems].cpu()
        hasher.update(chunk_cpu.numpy().tobytes())


@torch.no_grad()
def compute_frozen_component_hashes(model: Any) -> dict[str, Any]:
    """Compute exact full-byte SHA-256 of ALL global `k_norm.weight` tensors AND ALL 128 routed experts."""
    layers = _find_text_layers(model)
    base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
    tc = base_m.config.get_text_config() if hasattr(base_m.config, "get_text_config") else base_m.config
    layer_types = list(tc.layer_types)

    knorm_hasher = hashlib.sha256()
    knorm_layers: list[int] = []
    knorm_all_scalar_const = True
    knorm_per_layer: dict[str, dict[str, Any]] = {}

    experts_hasher = hashlib.sha256()
    n_expert_tensors = 0
    expert_numel_total = 0

    for idx, lyr in enumerate(layers):
        is_full = (idx < len(layer_types) and layer_types[idx] == "full_attention")
        attn = getattr(lyr, "self_attn", None)
        kn = getattr(attn, "k_norm", None) if attn is not None else None
        if is_full and kn is not None and hasattr(kn, "weight"):
            w_cpu = kn.weight.detach().contiguous().cpu()
            raw = w_cpu.view(torch.uint8).numpy().tobytes()
            knorm_hasher.update(f"L{idx}:{tuple(w_cpu.shape)}:{w_cpu.dtype}:".encode("utf-8"))
            knorm_hasher.update(raw)
            wf = w_cpu.float()
            is_const = bool(torch.equal(wf, wf[:1].expand_as(wf)))
            knorm_all_scalar_const &= is_const
            knorm_layers.append(idx)
            knorm_per_layer[str(idx)] = {
                "shape": list(w_cpu.shape),
                "scalar_constant": is_const,
                "val0": float(wf[0].item()),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

        ex = getattr(lyr, "experts", None)
        if ex is not None:
            for pname in ("gate_up_proj", "down_proj"):
                p = getattr(ex, pname, None)
                if isinstance(p, torch.Tensor):
                    n_expert_tensors += 1
                    expert_numel_total += int(p.numel())
                    experts_hasher.update(f"L{idx}.{pname}:{tuple(p.shape)}:{p.dtype}:".encode("utf-8"))
                    _hash_tensor_full_bytes_chunked(p, experts_hasher)

    return {
        "global_knorm_layers": knorm_layers,
        "global_knorm_sha256": knorm_hasher.hexdigest(),
        "global_knorm_all_scalar_constant": knorm_all_scalar_const,
        "global_knorm_per_layer": knorm_per_layer,
        "routed_experts_tensor_count": n_expert_tensors,
        "routed_experts_numel": expert_numel_total,
        "routed_experts_full_sha256": experts_hasher.hexdigest(),
    }


# ---------------------------------------------------------------------------
# 6. Router-Bias & Eureka CUDA Epilogue Flat Binary Exporter
# ---------------------------------------------------------------------------

def save_router_bias_artifacts(bf: BoundedFrameRouterBias, out_dir: Path) -> dict[str, Any]:
    """Save `router_bias_bf.safetensors` + raw `router_bias_bf16.bin` (7,680 B) + `router_bias_f32.bin` + JSON meta."""
    from safetensors.torch import save_file

    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        u_f32 = bf.u.detach().cpu().to(torch.float32).contiguous()
        bf_rows = [bf.bias_for_layer(l).detach().cpu().to(torch.float32) for l in range(bf.num_layers)]
        bf_f32 = torch.stack(bf_rows, dim=0).contiguous()
        bf_bf16 = bf_f32.to(torch.bfloat16).contiguous()

    sf_path = out_dir / "router_bias_bf.safetensors"
    save_file({"u_f32": u_f32, "b_f_f32": bf_f32, "b_f_bf16": bf_bf16}, str(sf_path))

    bf16_raw = bf_bf16.view(torch.uint8).numpy().tobytes()
    f32_raw = bf_f32.view(torch.uint8).numpy().tobytes()
    (out_dir / "router_bias_bf16.bin").write_bytes(bf16_raw)
    (out_dir / "router_bias_f32.bin").write_bytes(f32_raw)

    meta = {
        "num_layers": bf.num_layers,
        "num_experts": bf.num_experts,
        "alpha": bf.alpha,
        "bf16_bytes": len(bf16_raw),
        "f32_bytes": len(f32_raw),
        "max_abs": float(bf_f32.abs().max().item()),
        "mean_abs": float(bf_f32.abs().mean().item()),
        "l2_norm": float(bf_f32.norm().item()),
        "max_layer_mean_abs": float(bf_f32.mean(dim=-1).abs().max().item()),
        "bf16_sha256": hashlib.sha256(bf16_raw).hexdigest(),
        "f32_sha256": hashlib.sha256(f32_raw).hexdigest(),
    }
    (out_dir / "router_bias_bf.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_router_bias_into_module(bf: BoundedFrameRouterBias, adapter_dir: Path) -> None:
    from safetensors.torch import load_file

    st = load_file(str(adapter_dir / "router_bias_bf.safetensors"))
    with torch.no_grad():
        bf.u.copy_(st["u_f32"].to(device=bf.u.device, dtype=bf.u.dtype))


def _fnv64_bytes(data: bytes) -> int:
    """Exact 64-bit FNV-1a hash matching `g4_fnv64()` in `worktrees/eureka-minsky-register/host/llb_gemma4.h`."""
    # Fast chunked numpy/python FNV-1a? For 148 MB in pure Python that takes ~6s; use numpy uint64 or C-speed loop!
    # Wait: pure Python over 148 MB takes ~8s, whereas calling ctypes or simple memoryview takes ~5s.
    # Let's check: only called ONCE at local download time for 148 MB (~6s) — totally fine, exact bit-for-bit!
    h = 14695981039346656037
    prime = 1099511628211
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h = ((h ^ b) * prime) & mask
    return h


def export_eureka_flat_binaries(
    peft_adapter_dir: Path,
    out_dir: Path,
    *,
    base_model_id: str = "google/gemma-4-26B-A4B-it",
    extra_meta: dict[str, Any] | None = None,
    write_g4la: bool = True,
) -> dict[str, Any]:
    """Export canonical UNSCALED flat BF16 & FP16 LoRA tensors (`A` + unscaled `B`) + `b_f` + native `G4LA` v1 binary.

    Unscaled `B` (`scale_applied=False`, `runtime_scale=alpha/r`) matches Lane A's `g4_lora_init_from_host()`
    and `g4_lora_load_file()` (`llb_gemma4.h:1444`, Astra Finding B6) with exact `1.0x` scale and ZERO double-scaling!
    """
    import struct
    from safetensors.torch import load_file

    out_dir.mkdir(parents=True, exist_ok=True)
    acfg = json.loads((peft_adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(acfg["r"])
    alpha = float(acfg["lora_alpha"])
    scaling = alpha / float(r)

    weights = load_file(str(peft_adapter_dir / "adapter_model.safetensors"))
    pat = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.lora_(A|B)\.weight$")
    grouped: dict[tuple[int, str, str], dict[str, torch.Tensor]] = {}
    for k, v in weights.items():
        m = pat.search(k)
        if not m:
            raise ValueError(f"Unexpected PEFT adapter tensor key: {k}")
        key = (int(m.group(1)), m.group(2), m.group(3))
        grouped.setdefault(key, {})[m.group(4)] = v

    proj_order = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    ordered_keys = sorted(grouped.keys(), key=lambda x: (x[0], 0 if x[1] == "self_attn" else 1, proj_order.index(x[2])))
    n_layers_found = max((k[0] for k in ordered_keys), default=-1) + 1

    bf16_buf = bytearray()
    fp16_buf = bytearray()
    entries: list[dict[str, Any]] = []
    total_params = 0

    for l_idx, sub, proj in ordered_keys:
        pair = grouped[(l_idx, sub, proj)]
        a_f32 = pair["A"].detach().cpu().to(torch.float32).contiguous()  # [r, in]
        b_f32 = pair["B"].detach().cpu().to(torch.float32).contiguous()  # [out, r] UNSCALED (scale applied at runtime!)
        total_params += a_f32.numel() + b_f32.numel()

        for tag, tens in (("A", a_f32), ("B", b_f32)):
            t_bf16 = tens.to(torch.bfloat16).contiguous()
            t_fp16 = tens.clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
            b_bf16 = t_bf16.view(torch.uint8).numpy().tobytes()
            b_fp16 = t_fp16.view(torch.uint8).numpy().tobytes()
            off_bf16 = len(bf16_buf)
            off_fp16 = len(fp16_buf)
            bf16_buf.extend(b_bf16)
            fp16_buf.extend(b_fp16)
            entries.append({
                "layer": l_idx,
                "block": sub,
                "proj": proj,
                "matrix": tag,
                "shape": list(tens.shape),
                "bf16_offset": off_bf16,
                "bf16_nbytes": len(b_bf16),
                "fp16_offset": off_fp16,
                "fp16_nbytes": len(b_fp16),
                "bf16_sha256": hashlib.sha256(b_bf16).hexdigest(),
            })

    bf16_bytes = bytes(bf16_buf)
    fp16_bytes = bytes(fp16_buf)
    (out_dir / "lora_bf16.bin").write_bytes(bf16_bytes)
    (out_dir / "lora_fp16.bin").write_bytes(fp16_bytes)

    rb_meta: dict[str, Any] = {}
    rb_bf16 = b""
    if (peft_adapter_dir / "router_bias_bf16.bin").exists():
        rb_bf16 = (peft_adapter_dir / "router_bias_bf16.bin").read_bytes()
        rb_f32 = (peft_adapter_dir / "router_bias_f32.bin").read_bytes()
        (out_dir / "router_bias_bf16.bin").write_bytes(rb_bf16)
        (out_dir / "router_bias_f32.bin").write_bytes(rb_f32)
        rb_meta = json.loads((peft_adapter_dir / "router_bias_bf.json").read_text(encoding="utf-8"))

    # Write native Lane A `G4LA` v1 file (`llb_gemma4.h:1376-1516`) ready for direct `g4_lora_load_file()`!
    g4la_path = out_dir / "adapter_gemma4_26b_exec_recover.g4la"
    g4la_sha = ""
    if write_g4la:
        n_expert = int(rb_meta.get("num_experts", 128))
        fnv = _fnv64_bytes(bf16_bytes)
        if rb_bf16:
            fnv ^= (_fnv64_bytes(rb_bf16) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        hdr = struct.pack(
            "<6I2f4Q",
            0x414C3447,           # G4_LORA_FILE_MAGIC ("G4LA")
            1,                    # version
            n_layers_found,       # n_layer
            n_expert,             # n_expert
            r,                    # rank
            0,                    # reserved
            alpha,                # alpha
            scaling,              # scale (= alpha / rank)
            len(bf16_bytes),      # total_lora_bytes
            len(rb_bf16),         # router_bias_bytes
            fnv,                  # payload_fnv64
            0,                    # pad
        )
        g4la_raw = hdr + bf16_bytes + rb_bf16
        g4la_path.write_bytes(g4la_raw)
        g4la_sha = hashlib.sha256(g4la_raw).hexdigest()

    manifest = {
        "format": "eureka_gemma4_26b_shared_lora_bf_v1",
        "base_model": base_model_id,
        "lora_r": r,
        "lora_alpha": alpha,
        "pre_applied_scaling_in_B": 0.0,
        "scale_applied": False,
        "runtime_scale": scaling,
        "epilogue_formula": "y = W0(x) + (alpha/r) * B @ (A @ x); z_router = W_router(x) + b_f[layer] (FP32 pre-softmax)",
        "lora_param_count": total_params,
        "lora_bf16_bytes": len(bf16_bytes),
        "lora_fp16_bytes": len(fp16_bytes),
        "lora_bf16_sha256": hashlib.sha256(bf16_bytes).hexdigest(),
        "lora_fp16_sha256": hashlib.sha256(fp16_bytes).hexdigest(),
        "g4la_file": g4la_path.name if write_g4la else None,
        "g4la_sha256": g4la_sha if write_g4la else None,
        "router_bias": rb_meta,
        "n_matrices": len(entries),
        "tensors": entries,
    }
    if extra_meta:
        manifest["verification"] = extra_meta
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# 7. Unified Strict-Budget Live-Cache Decoder (Arm A / Arm B / Arm C Parity!)
# ---------------------------------------------------------------------------

def _sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    top_p: float = 0.95,
    generator: torch.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits.float()).item())
    x = logits.float() / float(temperature)
    probs = F.softmax(x, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        remove = cdf > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        pick = torch.multinomial(sorted_probs, num_samples=1, generator=generator)
        return int(sorted_idx.gather(-1, pick).item())
    pick = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(pick.item())


@torch.no_grad()
def decode_from_live_gemma4_cache(
    model: Any,
    tok: Any,
    first_logits: torch.Tensor,
    cache: Any,
    start_pos: int,
    device: torch.device,
    *,
    max_tokens: int = 4096,
    rf_toks: int = 256,
    temperature: float = 0.0,
    top_p: float = 0.95,
    seed: int = 2026,
) -> dict[str, Any]:
    """Strict-budget live-cache Gemma 4 decoder (Astra Findings #10, #11, #12 fixed!).

    Invariants:
      - Uses full Gemma 4 EOS set (`{1, 106, 50}`).
      - Total generated tokens (INCLUDING `\n<channel|>\n` wrapper if RF triggers) is STRICTLY `<= max_tokens`!
      - If thought ALREADY closed before `max_tokens - rf_toks`, continues smoothly up to full `max_tokens`!
      - If still inside an unclosed thought at `max_tokens - rf_toks`, injects `\n<channel|>\n` on the live
        KV cache and finishes greedily within the remaining `max_tokens - len(gen_ids)` budget!
    """
    eos_ids = get_gemma4_eos_ids(tok, model=model)
    thought_close_id = tok.convert_tokens_to_ids(GEMMA4_THOUGHT_CLOSE)
    thought_open_id = tok.convert_tokens_to_ids("<|channel>")
    rf_wrap_ids = tok.encode("\n<channel|>\n", add_special_tokens=False)

    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    rf_trigger_at = max(1, max_tokens - rf_toks) if (rf_toks > 0 and max_tokens > rf_toks + len(rf_wrap_ids)) else max_tokens
    gen_ids: list[int] = []
    cur_logits = first_logits
    cur_pos = int(start_pos)
    finished_eos = False
    open_ch_depth = 0
    used_rf = False

    while len(gen_ids) < max_tokens:
        # Trigger Reserved Finalization at `rf_trigger_at` ONLY if still inside an unclosed thought!
        if (not used_rf) and rf_toks > 0 and len(gen_ids) == rf_trigger_at and open_ch_depth > 0:
            if len(gen_ids) + len(rf_wrap_ids) < max_tokens:
                used_rf = True
                gen_ids.extend(rf_wrap_ids)
                cur_logits, cache = feed_tokens_gemma4(model, rf_wrap_ids, cache, start_pos=cur_pos, device=device)
                cur_pos += len(rf_wrap_ids)
                open_ch_depth = 0
                continue

        # During RF wrap-up, decode greedily so the visible deliverable is crisp and deterministic
        step_temp = 0.0 if used_rf else temperature
        step_gen = None if used_rf else gen
        nxt = _sample_next_token(cur_logits, temperature=step_temp, top_p=top_p, generator=step_gen)
        gen_ids.append(nxt)
        if nxt == thought_open_id:
            open_ch_depth += 1
        elif nxt == thought_close_id:
            open_ch_depth = max(0, open_ch_depth - 1)
        if nxt in eos_ids:
            finished_eos = True
            break
        cur_logits, cache = feed_tokens_gemma4(model, [nxt], cache, start_pos=cur_pos, device=device)
        cur_pos += 1

    assert len(gen_ids) <= max_tokens, f"Budget violated: {len(gen_ids)} > {max_tokens}"
    raw_text = tok.decode(gen_ids, skip_special_tokens=False)
    return {
        "raw_text": raw_text,
        "gen_ids": gen_ids,
        "n_gen_toks": len(gen_ids),
        "finished_eos": finished_eos,
        "used_rf": used_rf,
        "end_pos": cur_pos,
        "cache": cache,
    }


def extract_full_attempt_artifact(raw_text: str, *, finished_eos: bool = True) -> str:
    """Extract FULL untruncated visible deliverable (or raw code block) for persistent artifact handles."""
    _th, vis, ok_vis = extract_gemma4_visible_and_thought(raw_text, finished_eos=finished_eos)
    if ok_vis and vis:
        return vis
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", strip_gemma4_special_tail(raw_text), flags=re.DOTALL)
    if blocks:
        return f"```python\n{blocks[-1].strip()}\n```"
    return "(no visible deliverable emitted before budget cap)"


@torch.no_grad()
def run_flat_live_cache_item(
    model: Any,
    tok: Any,
    item: dict[str, Any],
    *,
    sys_p: str,
    device: torch.device,
    max_tokens: int = 4096,
    rf_toks: int = 256,
    retry_temp: float = 0.35,
    retry_seed: int = 2027,
    check_public_fn: Callable[[dict[str, Any], str], tuple[bool, str]],
    grade_fn: Callable[[dict[str, Any], str], tuple[bool, dict[str, Any]]],
) -> dict[str, Any]:
    """Arm A (`Stock 26B-A4B`): IDENTICAL live-cache stateful protocol, sampler, seeds, and prefill accounting as Arm B!"""
    prompt_full = format_gemma4_chat_prompt(tok, sys_p, item["prompt"], enable_thinking=True)
    prompt_ids = tok.encode(prompt_full, add_special_tokens=False)

    logits_1, cache_live = feed_tokens_gemma4(model, prompt_ids, None, start_pos=0, device=device)
    prompt_len = get_gemma4_cache_seq_len(cache_live)
    assert prompt_len == len(prompt_ids)

    att1 = decode_from_live_gemma4_cache(
        model,
        tok,
        logits_1,
        cache_live,
        start_pos=prompt_len,
        device=device,
        max_tokens=max_tokens,
        rf_toks=rf_toks,
        temperature=0.0,
        top_p=1.0,
        seed=2026,
    )
    att1_norm = normalize_gemma4_for_grader(att1["raw_text"], finished_eos=att1["finished_eos"])
    att1_vis_ok = extract_gemma4_visible_and_thought(att1["raw_text"], finished_eos=att1["finished_eos"])[2]
    ok_pub, diag = check_public_fn(item, att1_norm)
    p1_ok, p1_meta = grade_fn(item, att1_norm)
    att1_kv_after = get_gemma4_cache_seq_len(cache_live)

    if ok_pub:
        return {
            "id": item["family_id"],
            "domain": item["domain"],
            "pass_at_1": bool(p1_ok),
            "p1_visible": bool(att1_vis_ok),
            "retried": False,
            "correct": bool(p1_ok),
            "reason": p1_meta.get("reason", ""),
            "gen_toks": int(att1["n_gen_toks"]),
            "prefill_toks": int(prompt_len),
            "retry_prefill_toks": 0,
            "retry_gen_toks": 0,
            "kv_len_before_retry": int(att1_kv_after),
            "evicted_kv_toks": 0,
            "pop_ms": 0.0,
            "pos_drift": 0,
            "tms_stale_verified_claims": 0,
        }

    # Flat live-cache retry keeping FULL Attempt 1 KV live (identical to Arm B!)
    flat_retry_str = (
        f"<turn|>\n<|turn>user\n"
        f"Verification error: {diag}\n"
        f"Please fix the error cleanly and emit the exact required final deliverable."
        f"<turn|>\n<|turn>model\n"
    )
    flat_retry_ids = tok.encode(flat_retry_str, add_special_tokens=False)
    logits_2, cache_live = feed_tokens_gemma4(model, flat_retry_ids, cache_live, start_pos=att1_kv_after, device=device)
    kv_before_retry = get_gemma4_cache_seq_len(cache_live)
    att2 = decode_from_live_gemma4_cache(
        model,
        tok,
        logits_2,
        cache_live,
        start_pos=kv_before_retry,
        device=device,
        max_tokens=max_tokens,
        rf_toks=rf_toks,
        temperature=retry_temp,
        top_p=0.95,
        seed=retry_seed,
    )
    att2_norm = normalize_gemma4_for_grader(att2["raw_text"], finished_eos=att2["finished_eos"])
    ok2, meta2 = grade_fn(item, att2_norm)

    return {
        "id": item["family_id"],
        "domain": item["domain"],
        "pass_at_1": bool(p1_ok),
        "p1_visible": bool(att1_vis_ok),
        "retried": True,
        "correct": bool(ok2),
        "reason": meta2.get("reason", ""),
        "gen_toks": int(att1["n_gen_toks"] + att2["n_gen_toks"]),
        "prefill_toks": int(prompt_len + len(flat_retry_ids)),
        "retry_prefill_toks": int(len(flat_retry_ids)),
        "retry_gen_toks": int(att2["n_gen_toks"]),
        "kv_len_before_retry": int(kv_before_retry),
        "evicted_kv_toks": 0,
        "pop_ms": 0.0,
        "pos_drift": 0,
        "tms_stale_verified_claims": 0,
    }


@torch.no_grad()
def run_paired_physical_fork_item(
    model: Any,
    tok: Any,
    item: dict[str, Any],
    *,
    sys_p: str,
    device: torch.device,
    max_tokens: int = 4096,
    rf_toks: int = 256,
    retry_temp: float = 0.35,
    retry_seed: int = 2027,
    check_public_fn: Callable[[dict[str, Any], str], tuple[bool, str]],
    grade_fn: Callable[[dict[str, Any], str], tuple[bool, dict[str, Any]]],
) -> dict[str, Any]:
    """Run Shared Attempt 1 ONCE, then fork identically on failures:
      - Arm B (`flat_live_cache`): keeps FULL Attempt 1 KV live (no POP), appends flat retry user turn.
      - Arm C (`physical_push_pop_ret`): physically executes `Gemma4MinskyCacheManager.pop()` to `saved_pos`,
        asserts `kv_len == saved_pos` (`pos_drift == 0`), registers persistent untruncated artifact in
        `TransactionalTMSGraph`, and feeds `<minsky_ret>` + full artifact handle starting at `saved_pos`!
    """
    prompt_full = format_gemma4_chat_prompt(tok, sys_p, item["prompt"], enable_thinking=True)
    prefix_str, turn_open_suffix = split_gemma4_prompt_for_push(prompt_full)
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    suffix_ids = tok.encode(turn_open_suffix, add_special_tokens=False) if turn_open_suffix else []

    logits_pre, cache_live = feed_tokens_gemma4(model, prefix_ids, None, start_pos=0, device=device)
    saved_pos = get_gemma4_cache_seq_len(cache_live)
    assert saved_pos == len(prefix_ids), f"Prefix cache len mismatch: {saved_pos} != {len(prefix_ids)}"

    mgr = Gemma4MinskyCacheManager(cache_live, config=model.config, fmt="exact", delta_evict=False)
    snap_push = mgr.push(saved_pos=saved_pos, tag=f"{item.get('family_id', 'item')}_prompt")

    if suffix_ids:
        logits_att1, cache_live = feed_tokens_gemma4(model, suffix_ids, cache_live, start_pos=saved_pos, device=device)
        att1_start_pos = saved_pos + len(suffix_ids)
    else:
        logits_att1 = logits_pre
        att1_start_pos = saved_pos

    att1 = decode_from_live_gemma4_cache(
        model,
        tok,
        logits_att1,
        cache_live,
        start_pos=att1_start_pos,
        device=device,
        max_tokens=max_tokens,
        rf_toks=rf_toks,
        temperature=0.0,
        top_p=1.0,
        seed=2026,
    )
    att1_norm = normalize_gemma4_for_grader(att1["raw_text"], finished_eos=att1["finished_eos"])
    att1_vis_ok = extract_gemma4_visible_and_thought(att1["raw_text"], finished_eos=att1["finished_eos"])[2]
    ok_pub, diag = check_public_fn(item, att1_norm)
    p1_ok, p1_meta = grade_fn(item, att1_norm)
    att1_kv_after = get_gemma4_cache_seq_len(cache_live)
    prompt_total_toks = len(prefix_ids) + len(suffix_ids)

    if ok_pub:
        mgr.commit()
        mgr.uninstall_hooks()
        base_rec = {
            "id": item["family_id"],
            "domain": item["domain"],
            "pass_at_1": bool(p1_ok),
            "p1_visible": bool(att1_vis_ok),
            "retried": False,
            "correct": bool(p1_ok),
            "reason": p1_meta.get("reason", ""),
            "gen_toks": int(att1["n_gen_toks"]),
            "prefill_toks": int(prompt_total_toks),
            "retry_prefill_toks": 0,
            "retry_gen_toks": 0,
            "kv_len_before_retry": int(att1_kv_after),
            "evicted_kv_toks": 0,
            "pop_ms": 0.0,
            "pos_drift": 0,
            "tms_stale_verified_claims": 0,
        }
        return {"arm_b": dict(base_rec), "arm_c": dict(base_rec)}

    full_artifact = extract_full_attempt_artifact(att1["raw_text"], finished_eos=att1["finished_eos"])
    art_digest = TransactionalTMSGraph.digest_content(full_artifact)
    tms = TransactionalTMSGraph()
    tms.commit_return(
        node_id="n_att1",
        frame_id="frame_att1",
        expert="E_exec_recover",
        claim="Attempt 1 candidate deliverable (failed public check)",
        world_artifacts={"h_att1_code": full_artifact},
        verified=False,
    )
    tms.commit_return(
        node_id="n_err1",
        frame_id="frame_att1",
        expert="sandbox_verifier",
        claim=f"Observed check failure: {diag}",
        world_artifacts={"h_att1_diag": diag},
        verified=True,
    )
    assert tms.count_stale_verified_claims() == 0

    # FORK 1 — ARM B (Flat Live-Cache Retry: keep ENTIRE Attempt 1 KV live, NO POP!)
    flat_retry_str = (
        f"<turn|>\n<|turn>user\n"
        f"Verification error: {diag}\n"
        f"Please fix the error cleanly and emit the exact required final deliverable."
        f"<turn|>\n<|turn>model\n"
    )
    flat_retry_ids = tok.encode(flat_retry_str, add_special_tokens=False)
    logits_b, cache_live = feed_tokens_gemma4(model, flat_retry_ids, cache_live, start_pos=att1_kv_after, device=device)
    arm_b_kv_before_retry = get_gemma4_cache_seq_len(cache_live)
    arm_b_dec = decode_from_live_gemma4_cache(
        model,
        tok,
        logits_b,
        cache_live,
        start_pos=arm_b_kv_before_retry,
        device=device,
        max_tokens=max_tokens,
        rf_toks=rf_toks,
        temperature=retry_temp,
        top_p=0.95,
        seed=retry_seed,
    )
    arm_b_norm = normalize_gemma4_for_grader(arm_b_dec["raw_text"], finished_eos=arm_b_dec["finished_eos"])
    arm_b_ok, arm_b_meta = grade_fn(item, arm_b_norm)

    # FORK 2 — ARM C (TRUE Physical `POP` to `saved_pos` + `<minsky_ret>` + FULL Untruncated Artifact!)
    kv_before_pop = get_gemma4_cache_seq_len(cache_live)
    _snap_restored, pop_ms = mgr.pop(device=device)
    kv_after_pop = get_gemma4_cache_seq_len(cache_live)
    pos_drift = int(kv_after_pop - saved_pos)
    if pos_drift != 0:
        raise RuntimeError(f"Physical POP invariant violated: kv_after_pop={kv_after_pop} != saved_pos={saved_pos}")
    evicted_kv_toks = int(att1_kv_after - saved_pos)

    minsky_ret_str = (
        f"\n\n[Minsky Physical Rollback — prior attempt KV physically evicted via POP]\n"
        f'<minsky_ret handle="h_att1" sha256="{art_digest[:16]}">Attempt 1 check failed: {diag}</minsky_ret>\n'
        f"Persisted artifact handle `h_att1_code` (full, untruncated):\n"
        f"{full_artifact}\n"
        f"Fix ONLY the exact failure cleanly and emit the required final deliverable."
        f"{turn_open_suffix}"
    )
    minsky_ret_ids = tok.encode(minsky_ret_str, add_special_tokens=False)
    logits_c, cache_live = feed_tokens_gemma4(model, minsky_ret_ids, cache_live, start_pos=saved_pos, device=device)
    arm_c_kv_before_retry = get_gemma4_cache_seq_len(cache_live)
    arm_c_dec = decode_from_live_gemma4_cache(
        model,
        tok,
        logits_c,
        cache_live,
        start_pos=arm_c_kv_before_retry,
        device=device,
        max_tokens=max_tokens,
        rf_toks=rf_toks,
        temperature=retry_temp,
        top_p=0.95,
        seed=retry_seed,
    )
    arm_c_norm = normalize_gemma4_for_grader(arm_c_dec["raw_text"], finished_eos=arm_c_dec["finished_eos"])
    arm_c_ok, arm_c_meta = grade_fn(item, arm_c_norm)

    att2_artifact = extract_full_attempt_artifact(arm_c_dec["raw_text"], finished_eos=arm_c_dec["finished_eos"])
    ok_pub_c, _diag_c = check_public_fn(item, arm_c_norm)
    _node2, invalidated_ids = tms.commit_return(
        node_id="n_att2",
        frame_id="frame_att2",
        expert="E_exec_recover",
        claim="Attempt 2 recovered deliverable after physical POP",
        depends_on=["n_err1"],
        world_artifacts={"h_att1_code": att2_artifact},
        verified=bool(ok_pub_c),
    )
    stale_cnt = tms.count_stale_verified_claims()
    assert stale_cnt == 0, f"TMS invariant violated: stale_verified_claims={stale_cnt}"
    mgr.uninstall_hooks()

    arm_b_rec = {
        "id": item["family_id"],
        "domain": item["domain"],
        "pass_at_1": bool(p1_ok),
        "p1_visible": bool(att1_vis_ok),
        "retried": True,
        "correct": bool(arm_b_ok),
        "reason": arm_b_meta.get("reason", ""),
        "gen_toks": int(att1["n_gen_toks"] + arm_b_dec["n_gen_toks"]),
        "prefill_toks": int(prompt_total_toks + len(flat_retry_ids)),
        "retry_prefill_toks": int(len(flat_retry_ids)),
        "retry_gen_toks": int(arm_b_dec["n_gen_toks"]),
        "kv_len_before_retry": int(arm_b_kv_before_retry),
        "evicted_kv_toks": 0,
        "pop_ms": 0.0,
        "pos_drift": 0,
        "tms_stale_verified_claims": 0,
    }
    arm_c_rec = {
        "id": item["family_id"],
        "domain": item["domain"],
        "pass_at_1": bool(p1_ok),
        "p1_visible": bool(att1_vis_ok),
        "retried": True,
        "correct": bool(arm_c_ok),
        "reason": arm_c_meta.get("reason", ""),
        "gen_toks": int(att1["n_gen_toks"] + arm_c_dec["n_gen_toks"]),
        "prefill_toks": int(prompt_total_toks + len(minsky_ret_ids)),
        "retry_prefill_toks": int(len(minsky_ret_ids)),
        "retry_gen_toks": int(arm_c_dec["n_gen_toks"]),
        "kv_len_before_retry": int(arm_c_kv_before_retry),
        "evicted_kv_toks": int(evicted_kv_toks),
        "pop_ms": round(float(pop_ms), 3),
        "pos_drift": int(pos_drift),
        "push_swa_bytes": int(snap_push.swa_bytes),
        "kv_before_pop_arm_b_end": int(kv_before_pop),
        "tms_stale_verified_claims": int(stale_cnt),
        "tms_invalidated_nodes": invalidated_ids,
    }
    return {"arm_b": arm_b_rec, "arm_c": arm_c_rec}


@torch.no_grad()
def run_flat_live_retry_from_att1(
    model: Any,
    tok: Any,
    item: dict[str, Any],
    *,
    sys_p: str,
    att1_raw_text: str,
    att1_gen_ids: list[int],
    att1_finished_eos: bool,
    att1_diag: str,
    p1_ok: bool,
    att1_vis_ok: bool,
    device: torch.device,
    max_tokens: int = 4096,
    rf_toks: int = 256,
    retry_temp: float = 0.35,
    retry_seed: int = 2027,
    grade_fn: Callable[[dict[str, Any], str], tuple[bool, dict[str, Any]]],
) -> dict[str, Any]:
    """Arm A live-cache flat retry seeded with the exact Attempt 1 tokens from batched `B=16` Attempt 1."""
    eos_ids = get_gemma4_eos_ids(tok, model=model)
    prompt_full = format_gemma4_chat_prompt(tok, sys_p, item["prompt"], enable_thinking=True)
    prompt_ids = tok.encode(prompt_full, add_special_tokens=False)
    att1_kv_ids = [t for t in att1_gen_ids if t not in eos_ids] if att1_finished_eos else list(att1_gen_ids)
    flat_retry_str = (
        f"<turn|>\n<|turn>user\n"
        f"Verification error: {att1_diag}\n"
        f"Please fix the error cleanly and emit the exact required final deliverable."
        f"<turn|>\n<|turn>model\n"
    )
    flat_retry_ids = tok.encode(flat_retry_str, add_special_tokens=False)
    full_pre_ids = prompt_ids + att1_kv_ids + flat_retry_ids

    logits_2, cache_live = feed_tokens_gemma4(model, full_pre_ids, None, start_pos=0, device=device)
    kv_before_retry = get_gemma4_cache_seq_len(cache_live)
    att2 = decode_from_live_gemma4_cache(
        model,
        tok,
        logits_2,
        cache_live,
        start_pos=kv_before_retry,
        device=device,
        max_tokens=max_tokens,
        rf_toks=rf_toks,
        temperature=retry_temp,
        top_p=0.95,
        seed=retry_seed,
    )
    att2_norm = normalize_gemma4_for_grader(att2["raw_text"], finished_eos=att2["finished_eos"])
    ok2, meta2 = grade_fn(item, att2_norm)

    return {
        "id": item["family_id"],
        "domain": item["domain"],
        "pass_at_1": bool(p1_ok),
        "p1_visible": bool(att1_vis_ok),
        "retried": True,
        "correct": bool(ok2),
        "reason": meta2.get("reason", ""),
        "gen_toks": int(len(att1_gen_ids) + att2["n_gen_toks"]),
        # Stateful flat cache prefill = initial prompt + flat retry user turn (same accounting as Arm B!)
        "prefill_toks": int(len(prompt_ids) + len(flat_retry_ids)),
        "retry_prefill_toks": int(len(flat_retry_ids)),
        "retry_gen_toks": int(att2["n_gen_toks"]),
        "kv_len_before_retry": int(kv_before_retry),
        "evicted_kv_toks": 0,
        "pop_ms": 0.0,
        "pos_drift": 0,
        "tms_stale_verified_claims": 0,
    }


@torch.no_grad()
def run_paired_physical_fork_from_att1(
    model: Any,
    tok: Any,
    item: dict[str, Any],
    *,
    sys_p: str,
    att1_raw_text: str,
    att1_gen_ids: list[int],
    att1_finished_eos: bool,
    att1_diag: str,
    p1_ok: bool,
    att1_vis_ok: bool,
    device: torch.device,
    max_tokens: int = 4096,
    rf_toks: int = 256,
    retry_temp: float = 0.35,
    retry_seed: int = 2027,
    check_public_fn: Callable[[dict[str, Any], str], tuple[bool, str]],
    grade_fn: Callable[[dict[str, Any], str], tuple[bool, dict[str, Any]]],
) -> dict[str, Any]:
    """TRUE Physical `PUSH`/`POP`/`RET` Paired Fork on a failed Attempt 1 (from shared batched Attempt 1).

    1. Prefills `prefix_ids` -> executes physical `Gemma4MinskyCacheManager.push(saved_pos)`.
    2. Feeds `[turn_open_suffix + att1_kv_ids]` into `cache_live` (physically populates ALL Attempt 1 KV & SWA state!).
    3. Registers FULL untruncated Attempt 1 artifact + error in `TransactionalTMSGraph`.
    4. Fork 1 (Arm B): appends flat retry turn onto `cache_live` (ALL Attempt 1 KV kept live!) -> decodes Attempt 2.
    5. Fork 2 (Arm C): executes physical `mgr.pop()` -> asserts `kv_len == saved_pos` (`pos_drift == 0`,
       `evicted_kv_toks > 0`) -> feeds `<minsky_ret>` + FULL untruncated artifact at `saved_pos` -> decodes Attempt 2
       with IDENTICAL sampler, temperature, and seed as Arm B!
    """
    eos_ids = get_gemma4_eos_ids(tok, model=model)
    prompt_full = format_gemma4_chat_prompt(tok, sys_p, item["prompt"], enable_thinking=True)
    prefix_str, turn_open_suffix = split_gemma4_prompt_for_push(prompt_full)
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    suffix_ids = tok.encode(turn_open_suffix, add_special_tokens=False) if turn_open_suffix else []
    prompt_total_toks = len(prefix_ids) + len(suffix_ids)

    # 1. Prefill prompt prefix & PUSH physical checkpoint
    _, cache_live = feed_tokens_gemma4(model, prefix_ids, None, start_pos=0, device=device)
    saved_pos = get_gemma4_cache_seq_len(cache_live)
    assert saved_pos == len(prefix_ids)
    mgr = Gemma4MinskyCacheManager(cache_live, config=model.config, fmt="exact", delta_evict=False)
    snap_push = mgr.push(saved_pos=saved_pos, tag=f"{item.get('family_id', 'item')}_prompt")

    # 2. Populate exact Attempt 1 KV into live cache in ONE fast prefill pass!
    att1_kv_ids = [t for t in att1_gen_ids if t not in eos_ids] if att1_finished_eos else list(att1_gen_ids)
    att1_feed = suffix_ids + att1_kv_ids
    if att1_feed:
        _, cache_live = feed_tokens_gemma4(model, att1_feed, cache_live, start_pos=saved_pos, device=device)
    att1_kv_after = get_gemma4_cache_seq_len(cache_live)
    assert att1_kv_after == saved_pos + len(att1_feed)

    # 3. Persist FULL untruncated artifact in TransactionalTMSGraph
    full_artifact = extract_full_attempt_artifact(att1_raw_text, finished_eos=att1_finished_eos)
    art_digest = TransactionalTMSGraph.digest_content(full_artifact)
    tms = TransactionalTMSGraph()
    tms.commit_return(
        node_id="n_att1",
        frame_id="frame_att1",
        expert="E_exec_recover",
        claim="Attempt 1 candidate deliverable (failed public check)",
        world_artifacts={"h_att1_code": full_artifact},
        verified=False,
    )
    tms.commit_return(
        node_id="n_err1",
        frame_id="frame_att1",
        expert="sandbox_verifier",
        claim=f"Observed check failure: {att1_diag}",
        world_artifacts={"h_att1_diag": att1_diag},
        verified=True,
    )
    assert tms.count_stale_verified_claims() == 0

    # 4. FORK 1 — ARM B (Flat Live-Cache Retry: FULL Attempt 1 KV retained, NO POP!)
    flat_retry_str = (
        f"<turn|>\n<|turn>user\n"
        f"Verification error: {att1_diag}\n"
        f"Please fix the error cleanly and emit the exact required final deliverable."
        f"<turn|>\n<|turn>model\n"
    )
    flat_retry_ids = tok.encode(flat_retry_str, add_special_tokens=False)
    logits_b, cache_live = feed_tokens_gemma4(model, flat_retry_ids, cache_live, start_pos=att1_kv_after, device=device)
    arm_b_kv_before_retry = get_gemma4_cache_seq_len(cache_live)
    arm_b_dec = decode_from_live_gemma4_cache(
        model,
        tok,
        logits_b,
        cache_live,
        start_pos=arm_b_kv_before_retry,
        device=device,
        max_tokens=max_tokens,
        rf_toks=rf_toks,
        temperature=retry_temp,
        top_p=0.95,
        seed=retry_seed,
    )
    arm_b_norm = normalize_gemma4_for_grader(arm_b_dec["raw_text"], finished_eos=arm_b_dec["finished_eos"])
    arm_b_ok, arm_b_meta = grade_fn(item, arm_b_norm)

    # 5. FORK 2 — ARM C (TRUE Physical POP to `saved_pos` + `<minsky_ret>` + FULL Untruncated Artifact!)
    kv_before_pop = get_gemma4_cache_seq_len(cache_live)
    _snap_restored, pop_ms = mgr.pop(device=device)
    kv_after_pop = get_gemma4_cache_seq_len(cache_live)
    pos_drift = int(kv_after_pop - saved_pos)
    if pos_drift != 0:
        raise RuntimeError(f"Physical POP invariant violated: kv_after_pop={kv_after_pop} != saved_pos={saved_pos}")
    evicted_kv_toks = int(att1_kv_after - saved_pos)

    minsky_ret_str = (
        f"\n\n[Minsky Physical Rollback — prior attempt KV physically evicted via POP]\n"
        f'<minsky_ret handle="h_att1" sha256="{art_digest[:16]}">Attempt 1 check failed: {att1_diag}</minsky_ret>\n'
        f"Persisted artifact handle `h_att1_code` (full, untruncated):\n"
        f"{full_artifact}\n"
        f"Fix ONLY the exact failure cleanly and emit the required final deliverable."
        f"{turn_open_suffix}"
    )
    minsky_ret_ids = tok.encode(minsky_ret_str, add_special_tokens=False)
    logits_c, cache_live = feed_tokens_gemma4(model, minsky_ret_ids, cache_live, start_pos=saved_pos, device=device)
    arm_c_kv_before_retry = get_gemma4_cache_seq_len(cache_live)
    arm_c_dec = decode_from_live_gemma4_cache(
        model,
        tok,
        logits_c,
        cache_live,
        start_pos=arm_c_kv_before_retry,
        device=device,
        max_tokens=max_tokens,
        rf_toks=rf_toks,
        temperature=retry_temp,
        top_p=0.95,
        seed=retry_seed,
    )
    arm_c_norm = normalize_gemma4_for_grader(arm_c_dec["raw_text"], finished_eos=arm_c_dec["finished_eos"])
    arm_c_ok, arm_c_meta = grade_fn(item, arm_c_norm)

    att2_artifact = extract_full_attempt_artifact(arm_c_dec["raw_text"], finished_eos=arm_c_dec["finished_eos"])
    ok_pub_c, _diag_c = check_public_fn(item, arm_c_norm)
    _node2, invalidated_ids = tms.commit_return(
        node_id="n_att2",
        frame_id="frame_att2",
        expert="E_exec_recover",
        claim="Attempt 2 recovered deliverable after physical POP",
        depends_on=["n_err1"],
        world_artifacts={"h_att1_code": att2_artifact},
        verified=bool(ok_pub_c),
    )
    stale_cnt = tms.count_stale_verified_claims()
    assert stale_cnt == 0
    mgr.uninstall_hooks()

    arm_b_rec = {
        "id": item["family_id"],
        "domain": item["domain"],
        "pass_at_1": bool(p1_ok),
        "p1_visible": bool(att1_vis_ok),
        "retried": True,
        "correct": bool(arm_b_ok),
        "reason": arm_b_meta.get("reason", ""),
        "gen_toks": int(len(att1_gen_ids) + arm_b_dec["n_gen_toks"]),
        "prefill_toks": int(prompt_total_toks + len(flat_retry_ids)),
        "retry_prefill_toks": int(len(flat_retry_ids)),
        "retry_gen_toks": int(arm_b_dec["n_gen_toks"]),
        "kv_len_before_retry": int(arm_b_kv_before_retry),
        "evicted_kv_toks": 0,
        "pop_ms": 0.0,
        "pos_drift": 0,
        "tms_stale_verified_claims": 0,
    }
    arm_c_rec = {
        "id": item["family_id"],
        "domain": item["domain"],
        "pass_at_1": bool(p1_ok),
        "p1_visible": bool(att1_vis_ok),
        "retried": True,
        "correct": bool(arm_c_ok),
        "reason": arm_c_meta.get("reason", ""),
        "gen_toks": int(len(att1_gen_ids) + arm_c_dec["n_gen_toks"]),
        "prefill_toks": int(prompt_total_toks + len(minsky_ret_ids)),
        "retry_prefill_toks": int(len(minsky_ret_ids)),
        "retry_gen_toks": int(arm_c_dec["n_gen_toks"]),
        "kv_len_before_retry": int(arm_c_kv_before_retry),
        "evicted_kv_toks": int(evicted_kv_toks),
        "pop_ms": round(float(pop_ms), 3),
        "pos_drift": int(pos_drift),
        "push_swa_bytes": int(snap_push.swa_bytes),
        "kv_before_pop_arm_b_end": int(kv_before_pop),
        "tms_stale_verified_claims": int(stale_cnt),
        "tms_invalidated_nodes": invalidated_ids,
    }
    return {"arm_b": arm_b_rec, "arm_c": arm_c_rec}
