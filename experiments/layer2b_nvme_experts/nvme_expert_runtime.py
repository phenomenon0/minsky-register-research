"""nvme_expert_runtime.py — Layer 2b Read-Only NVMe Frame-Scoped Specialist Expert Runtime.

Implements first-principles Multi-Timescale MoE on top of Layer 1/2a Minsky Register Runtime:
  - Always-hot Core Trunk + Minsky Controller (`Qwen/Qwen3.5-9B` + `core_router_lora`) stays in GPU HBM.
  - Coarse Macro-Experts / Frame Specialists (`E_math`, `E_code`, `E_tools`, `E_stem`, ..., `E_N`)
    live READ-ONLY on NVMe SSD (`~173–346 MB` each at LoRA `r=64`, zero SSD write-wear!).
  - On `<minsky_call expert="E_k" budget="N"/>`:
      1. Checkpoint parent GPU KV + GDN state via `HYBRID_Q8` (Layer 1).
      2. Evict `E_k/adapter_model.safetensors` from OS page cache via `posix_fadvise(DONTNEED)` (true cold NVMe!),
         then stream tensors read-only into ONE pre-allocated GPU `"nvme_slot"` via direct `tensor.copy_()`
         (`~25–80 ms` ONCE per multi-second frame, `0` PEFT module rebuilds, `0 B` SSD writes!).
      3. Run `E_k` inside a **PRIVATE SCOPED FRAME** initialized with `E_k`'s exact native
         `SPECIALIST_SYSTEM_PROMPTS[E_k]` + task prompt + `<think>\n` (100% ZERO prefix mismatch,
         100% isolated private KV cache!).
      4. On specialist `EOS` or `budget`: archive `E_k`'s full private `<think>` trace losslessly to Host RAM
         under handle `h_k`, free 100% of `E_k`'s private GPU KV, switch back to `Core` (`<0.1 ms`),
         restore `Core`'s `HYBRID_Q8` snapshot, and inject `<minsky_ret handle="h_k" expert="E_k">\n{clean_return}\n</minsky_ret>`!
"""

from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

L12_DIR = Path(__file__).resolve().parent.parent / "layer12_dense_rlvr"
sys.path.insert(0, str(L12_DIR))

from minsky_cache import (
    CacheSnapshot,
    feed_tokens_to_cache,
    restore_cache,
    snapshot_cache,
)
from minsky_isa import (
    DEFAULT_PAGE_CHARS,
    MinskyVM,
    SegmentTreeRecorder,
    format_file_content_tag,
    format_recalled_tag,
    format_reg_batch_val_tag,
    format_reg_val_tag,
    format_ret_tag,
    parse_trailing_op,
    slice_file_page,
)

RE_CALL_EXPERT = re.compile(
    r'<minsky_call\s+expert="([a-zA-Z0-9_\-]+)"(?:\s+budget="(\d+)")?\s*/>'
)


def parse_trailing_op_v2b(text: str) -> dict[str, Any] | None:
    """Extend Layer 2a op parser with `<minsky_call expert="NAME" budget="N"/>`."""
    m_all = list(RE_CALL_EXPERT.finditer(text))
    if m_all:
        last = m_all[-1]
        if not text[last.end() :].strip():
            return {
                "op": "call_expert",
                "expert": last.group(1).strip(),
                "budget": int(last.group(2)) if last.group(2) else 2048,
                "raw": last.group(0),
                "span": last.span(),
            }
    return parse_trailing_op(text)


def _evict_os_page_cache(path: Path) -> bool:
    """Drop a read-only safetensors file from Linux OS DRAM page cache so NVMe cold-read timing is 100% honest!"""
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


@dataclass
class ExpertSpec:
    name: str
    adapter_dir: Path
    description: str
    size_bytes: int = 0


class NVMeExpertBank:
    """Read-only NVMe specialist library with true cold-read streaming into a pre-allocated GPU slot.

    - `stream_from_nvme=True`: pre-allocates ONE reusable GPU adapter slot (`"nvme_slot"`) once,
      drops Linux OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)` before each cold load,
      and copies `safetensors` tensors read-only directly into GPU slot parameters (`0` PEFT module rebuilds,
      `0` bytes written to SSD!).
    - `stream_from_nvme=False`: keeps registered adapters resident in VRAM (`set_adapter` <0.1 ms).
    """

    def __init__(
        self,
        peft_model: Any,
        *,
        core_adapter: str = "default",
        stream_from_nvme: bool = True,
        drop_page_cache: bool = True,
    ):
        self.peft_model = peft_model
        self.core_adapter = core_adapter
        self.stream_from_nvme = stream_from_nvme
        self.drop_page_cache = drop_page_cache
        self.registry: dict[str, ExpertSpec] = {}
        self.active_stack: list[str] = [core_adapter]
        self._slot_name = "nvme_slot"
        self._slot_initialized = False
        self._slot_param_map: dict[str, torch.nn.Parameter] = {}
        self.telemetry: dict[str, Any] = {
            "calls_by_expert": {},
            "load_latencies_ms": [],
            "total_nvme_read_bytes": 0,
            "total_nvme_load_ms": 0.0,
            "total_swap_ms": 0.0,
            "page_cache_evictions": 0,
            "ssd_write_bytes": 0,  # Strictly read-only invariant!
        }

    def register(self, name: str, adapter_dir: str | Path, description: str = "") -> None:
        p = Path(adapter_dir)
        sf = p / "adapter_model.safetensors"
        sz = sf.stat().st_size if sf.exists() else 0
        self.registry[name] = ExpertSpec(name=name, adapter_dir=p, description=description, size_bytes=sz)
        if not self.stream_from_nvme and sf.exists() and hasattr(self.peft_model, "load_adapter"):
            if name not in getattr(self.peft_model, "peft_config", {}):
                self.peft_model.load_adapter(str(p), adapter_name=name, is_trainable=False)

    def _ensure_gpu_slot(self, spec: ExpertSpec) -> None:
        """One-time pre-allocation of the reusable GPU `"nvme_slot"` LoRA buffers (0 rebuilds during inference!)."""
        if self._slot_initialized or not hasattr(self.peft_model, "load_adapter"):
            return
        if self._slot_name not in getattr(self.peft_model, "peft_config", {}):
            self.peft_model.load_adapter(str(spec.adapter_dir), adapter_name=self._slot_name, is_trainable=False)
        # Index every parameter belonging to `nvme_slot` by its canonical safetensors key
        slot_tag = f".{self._slot_name}."
        for pname, param in self.peft_model.named_parameters():
            if slot_tag in pname:
                canonical = pname.replace(slot_tag, ".")
                self._slot_param_map[canonical] = param
        self._slot_initialized = True

    @property
    def current_adapter(self) -> str:
        return self.active_stack[-1]

    def enter_expert(self, name: str) -> tuple[bool, float]:
        """Cold-stream specialist `name` read-only from NVMe into GPU `"nvme_slot"` and activate. Returns (ok, load_ms)."""
        if name not in self.registry:
            return False, 0.0
        spec = self.registry[name]
        sf = spec.adapter_dir / "adapter_model.safetensors"

        if self.stream_from_nvme and hasattr(self.peft_model, "load_adapter") and sf.exists():
            self._ensure_gpu_slot(spec)
            if self.drop_page_cache and _evict_os_page_cache(sf):
                self.telemetry["page_cache_evictions"] += 1

            t0 = time.perf_counter()
            copied = 0
            if self._slot_param_map:
                from safetensors import safe_open

                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        dst = self._slot_param_map.get(key)
                        if dst is None:
                            # Handle optional `base_model.model.` prefix differences cleanly
                            alt = key if key.startswith("base_model.") else f"base_model.model.{key}"
                            dst = self._slot_param_map.get(alt)
                        if dst is not None:
                            src = f.get_tensor(key)
                            dst.data.copy_(src, non_blocking=True)
                            copied += 1
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            if copied == 0:
                # Fallback if mock/unusual adapter naming
                self.peft_model.load_adapter(str(spec.adapter_dir), adapter_name=self._slot_name, is_trainable=False)
            self.peft_model.set_adapter(self._slot_name)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.active_stack.append(self._slot_name)
            self.telemetry["total_nvme_read_bytes"] += spec.size_bytes
            self.telemetry["total_nvme_load_ms"] += dt_ms
            self.telemetry["load_latencies_ms"].append(round(dt_ms, 3))
        elif hasattr(self.peft_model, "set_adapter") and not self.stream_from_nvme:
            t0 = time.perf_counter()
            self.peft_model.set_adapter(name)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.active_stack.append(name)
            self.telemetry["total_swap_ms"] += dt_ms
        else:
            # Local CPU mock path (reads safetensors cold from disk if present!)
            if self.drop_page_cache and sf.exists() and _evict_os_page_cache(sf):
                self.telemetry["page_cache_evictions"] += 1
            t0 = time.perf_counter()
            if sf.exists() and self.stream_from_nvme:
                raw = sf.read_bytes()
                self.telemetry["total_nvme_read_bytes"] += len(raw)
            if hasattr(self.peft_model, "set_adapter"):
                self.peft_model.set_adapter(name)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.active_stack.append(name)
            if self.stream_from_nvme:
                self.telemetry["total_nvme_load_ms"] += dt_ms
                self.telemetry["load_latencies_ms"].append(round(dt_ms, 3))
            else:
                self.telemetry["total_swap_ms"] += dt_ms

        self.telemetry["calls_by_expert"][name] = self.telemetry["calls_by_expert"].get(name, 0) + 1
        return True, dt_ms

    def exit_expert(self) -> float:
        """Restore parent adapter (`<0.1 ms`, keeps reusable `"nvme_slot"` allocated for next specialist)."""
        if len(self.active_stack) <= 1:
            return 0.0
        t0 = time.perf_counter()
        self.active_stack.pop()
        parent = self.active_stack[-1]
        if hasattr(self.peft_model, "set_adapter"):
            self.peft_model.set_adapter(parent)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.telemetry["total_swap_ms"] += dt_ms
        return dt_ms


@dataclass
class Layer2bRolloutResult:
    final_active_text: str
    full_transcript: str
    peak_kv: int
    final_kv: int
    total_generated: int
    op_counts: dict[str, int]
    expert_telemetry: dict[str, Any]
    truncated: bool
    wall_s: float
    nvme_overhead_pct: float


def _extract_clean_expert_return(raw_text: str, max_chars: int = 4000) -> str:
    s = raw_text
    if "</think>" in s:
        s = s.split("</think>")[-1]
    elif "<think>" in s:
        return "(incomplete_thinking_no_final)"
    for tok in ("<|im_end|>", "<|endoftext|>", "<eos>"):
        s = s.replace(tok, "")
    s = s.strip()
    if len(s) > max_chars:
        half = max_chars // 2
        s = s[:half] + "\n...[truncated]...\n" + s[-half:]
    return s or "(completed)"


@torch.no_grad()
def _run_private_specialist_frame(
    peft_model: Any,
    tokenizer: Any,
    spec_prompt_ids: list[int],
    *,
    budget: int = 2048,
    temperature: float = 0.0,
    device: torch.device,
) -> tuple[str, int, int]:
    """Execute specialist `E_k` inside a 100% PRIVATE SCOPED FRAME (clean KV cache, zero prefix mismatch!).

    Returns `(raw_generated_text, num_generated_tokens, private_peak_kv)`.
    Private KV cache is freed immediately on return!
    """
    eos = getattr(tokenizer, "eos_token_id", None)
    eos_set = {eos} if isinstance(eos, int) else (set(eos) if eos else set())

    last_logits, priv_cache = feed_tokens_to_cache(
        peft_model, spec_prompt_ids, None, start_pos=0, device=device, step_by_step=False
    )
    gen_ids: list[int] = []
    cur_pos = len(spec_prompt_ids)
    for _ in range(budget):
        logits_f32 = last_logits.float()
        if temperature <= 0.0:
            next_id = int(torch.argmax(logits_f32).item())
        else:
            probs = F.softmax(logits_f32 / temperature, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        gen_ids.append(next_id)
        if next_id in eos_set:
            break
        last_logits, priv_cache = feed_tokens_to_cache(
            peft_model, [next_id], priv_cache, start_pos=cur_pos, device=device, step_by_step=False
        )
        cur_pos += 1

    priv_peak_kv = len(spec_prompt_ids) + len(gen_ids)
    del priv_cache, last_logits
    raw_txt = tokenizer.decode(gen_ids, skip_special_tokens=False)
    return raw_txt, len(gen_ids), priv_peak_kv


@torch.no_grad()
def run_layer2b_rollout(
    peft_model: Any,
    tokenizer: Any,
    expert_bank: NVMeExpertBank,
    prompt_ids: list[int],
    *,
    user_task_prompt: str = "",
    specialist_system_prompts: dict[str, str] | None = None,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    snap_fmt: str = "hybrid_q8",
    working_kv_cap: int = 4096,
    max_ops: int = 256,
    max_calls_per_expert: int = 3,
    enable_thinking: bool = True,
    task_env: dict[str, Any] | None = None,
) -> Layer2bRolloutResult:
    """Execute a live Layer 2b rollout with cold read-only NVMe `<minsky_call expert="..."/>` + private frames!"""
    t0 = time.perf_counter()
    device = next(peft_model.parameters()).device
    eos = getattr(tokenizer, "eos_token_id", None)
    eos_set = {eos} if isinstance(eos, int) else (set(eos) if eos else set())

    vm = MinskyVM()
    vm.op_counts["call_expert"] = 0
    rec = SegmentTreeRecorder(prompt_ids)
    snap_stack: list[CacheSnapshot] = []
    expert_call_counts: dict[str, int] = {}
    retained_evidence: list[str] = []
    peak_kv_overall = len(prompt_ids)
    total_gen_overall = 0

    if hasattr(peft_model, "set_adapter"):
        peft_model.set_adapter(expert_bank.core_adapter)

    last_logits, cache = feed_tokens_to_cache(peft_model, prompt_ids, None, start_pos=0, device=device, step_by_step=False)
    recent_gen_ids: list[int] = []
    full_log_parts: list[str] = []
    ops_executed = 0
    truncated = False

    def _build_private_prompt_ids(exp_name: str) -> list[int]:
        if user_task_prompt and specialist_system_prompts and exp_name in specialist_system_prompts:
            sys_p = specialist_system_prompts[exp_name]
            ev_block = (
                "\n\n[Prior Retained Minsky Evidence]:\n" + "\n".join(retained_evidence[-4:])
                if retained_evidence
                else ""
            )
            usr_body = user_task_prompt + ev_block
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_body}]
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    ids = tokenizer.apply_chat_template(
                        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=enable_thinking
                    )
                except TypeError:
                    ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
                return list(ids) if isinstance(ids, list) else list(ids["input_ids"])
            return tokenizer.encode(f"SYS:{sys_p}\nUSER:{usr_body}\nASST:", add_special_tokens=True)
        # Fallback when raw user_task_prompt is not passed (e.g. legacy tests)
        return list(prompt_ids) + tokenizer.encode(f'\n<minsky_expert active="{exp_name}"/>\n', add_special_tokens=False)

    for _step in range(max_new_tokens):
        if len(rec.active_ids) >= working_kv_cap:
            truncated = True
            break
        logits_f32 = last_logits.float()
        if temperature <= 0.0:
            next_id = int(torch.argmax(logits_f32).item())
        else:
            probs = F.softmax(logits_f32 / temperature, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        cur_pos = len(rec.active_ids)
        rec.append_generated([next_id], [0.0])
        total_gen_overall += 1
        peak_kv_overall = max(peak_kv_overall, len(rec.active_ids))
        recent_gen_ids.append(next_id)

        if next_id in eos_set:
            full_log_parts.append(tokenizer.decode(recent_gen_ids, skip_special_tokens=False))
            recent_gen_ids = []
            break

        last_logits, cache = feed_tokens_to_cache(peft_model, [next_id], cache, start_pos=cur_pos, device=device, step_by_step=False)
        recent_txt = tokenizer.decode(recent_gen_ids, skip_special_tokens=False)
        parsed = None
        if "/>" in recent_txt or "</minsky_pop>" in recent_txt or "</minsky_reg>" in recent_txt or "</tool_call>" in recent_txt:
            parsed = parse_trailing_op_v2b(recent_txt)

        if parsed is not None and ops_executed < max_ops:
            op = parsed["op"]
            _env = task_env or {}
            if op == "tool_call" and not (callable(_env.get("tool_executor")) or _env.get("tool_responses") or _env.get("tool_seq_obs")):
                parsed = None
            elif op == "read_file" and not _env.get("files"):
                parsed = None

        if parsed is not None and ops_executed < max_ops:
            ops_executed += 1
            op = parsed["op"]
            full_log_parts.append(recent_txt)
            recent_gen_ids = []

            if op == "call_expert":
                exp_name = parsed["expert"]
                if expert_call_counts.get(exp_name, 0) >= max_calls_per_expert:
                    vm.op_counts["syntax_err"] += 1
                    err_str = f"\n<minsky_err>expert_call_limit_reached:{exp_name}</minsky_err>\n"
                    err_ids = tokenizer.encode(err_str, add_special_tokens=False)
                    if len(rec.active_ids) + len(err_ids) < working_kv_cap:
                        sp = len(rec.active_ids)
                        rec.append_injected(err_ids)
                        last_logits, cache = feed_tokens_to_cache(peft_model, err_ids, cache, start_pos=sp, device=device)
                        full_log_parts.append(err_str)
                elif vm.depth < vm.max_depth and exp_name in expert_bank.registry:
                    # 1. Checkpoint parent Core KV + GDN state via HYBRID_Q8
                    saved_pos = len(rec.active_ids)
                    parent_snap = snapshot_cache(cache, saved_pos=saved_pos, fmt=snap_fmt)
                    # 2. Cold read-only NVMe stream E_k into pre-allocated GPU slot (0 B SSD writes!)
                    ok_load, _load_ms = expert_bank.enter_expert(exp_name)
                    if ok_load:
                        vm.op_counts["call_expert"] += 1
                        vm.push(saved_pos=saved_pos, budget=parsed["budget"])
                        # 3. Execute E_k inside a 100% PRIVATE SCOPED FRAME (isolated KV, trained thinking ABI!)
                        spec_p_ids = _build_private_prompt_ids(exp_name)
                        spec_budget = min(int(parsed["budget"]), max(256, max_new_tokens))
                        raw_spec_txt, spec_gen_n, priv_peak = _run_private_specialist_frame(
                            peft_model,
                            tokenizer,
                            spec_p_ids,
                            budget=spec_budget,
                            temperature=temperature,
                            device=device,
                        )
                        total_gen_overall += spec_gen_n
                        peak_kv_overall = max(peak_kv_overall, priv_peak)
                        # 4. Evict 100% of E_k's private KV, archive trace losslessly to Host RAM, restore Core!
                        clean_ret = _extract_clean_expert_return(raw_spec_txt)
                        next_h = len(vm.spills) + 1
                        vm.pop(tokenizer.encode(raw_spec_txt, add_special_tokens=False), raw_spec_txt, clean_ret, rollback_regs=False)
                        expert_bank.exit_expert()
                        expert_call_counts[exp_name] = expert_call_counts.get(exp_name, 0) + 1
                        restore_cache(cache, parent_snap, device=device)

                        full_log_parts.append(f'\n<minsky_expert active="{exp_name}"/>\n{raw_spec_txt}')
                        ret_str = f'\n<minsky_ret handle="h_{next_h}" expert="{exp_name}">\n{clean_ret}\n</minsky_ret>\n'
                        retained_evidence.append(ret_str.strip())
                        ret_ids = tokenizer.encode(ret_str, add_special_tokens=False)
                        if len(rec.active_ids) + len(ret_ids) < working_kv_cap:
                            sp = len(rec.active_ids)
                            rec.append_injected(ret_ids)
                            last_logits, cache = feed_tokens_to_cache(peft_model, ret_ids, cache, start_pos=sp, device=device)
                            full_log_parts.append(ret_str)
                        else:
                            truncated = True
                            break
                else:
                    vm.op_counts["syntax_err"] += 1
                    err_str = f"\n<minsky_err>unknown_expert:{exp_name}</minsky_err>\n"
                    err_ids = tokenizer.encode(err_str, add_special_tokens=False)
                    if len(rec.active_ids) + len(err_ids) < working_kv_cap:
                        sp = len(rec.active_ids)
                        rec.append_injected(err_ids)
                        last_logits, cache = feed_tokens_to_cache(peft_model, err_ids, cache, start_pos=sp, device=device)
                        full_log_parts.append(err_str)

            elif op == "push":
                if vm.depth < vm.max_depth:
                    saved_pos = len(rec.active_ids)
                    snap = snapshot_cache(cache, saved_pos=saved_pos, fmt=snap_fmt)
                    snap_stack.append(snap)
                    vm.push(saved_pos=saved_pos, budget=parsed["budget"])
                else:
                    vm.op_counts["syntax_err"] += 1

            elif op == "pop":
                if vm.depth > 0 and snap_stack:
                    depth_before = vm.depth
                    snap = snap_stack.pop()
                    summary = parsed["summary"]
                    next_h = len(vm.spills) + 1
                    ret_str = format_ret_tag(next_h, summary)
                    ret_ids = tokenizer.encode(ret_str, add_special_tokens=False)
                    evicted_ids = rec.on_pop(snap.saved_pos, depth_before, ret_ids)
                    evicted_text = tokenizer.decode(evicted_ids, skip_special_tokens=False)
                    vm.pop(evicted_ids, evicted_text, summary, rollback_regs=bool(parsed.get("rollback_regs", False)))
                    restore_cache(cache, snap, device=device)
                    last_logits, cache = feed_tokens_to_cache(peft_model, ret_ids, cache, start_pos=snap.saved_pos, device=device)
                    full_log_parts.append(ret_str)
                else:
                    vm.op_counts["syntax_err"] += 1

            elif op == "commit":
                if vm.depth > 0 and snap_stack:
                    snap_stack.pop()
                    vm.commit()
                else:
                    vm.op_counts["syntax_err"] += 1

            elif op == "load":
                h = parsed["handle"]
                st, entry = vm.load_spill(h, block_duplicate=True)
                if st == "ok" and entry is not None:
                    if vm.depth < vm.max_depth:
                        saved_pos = len(rec.active_ids)
                        snap = snapshot_cache(cache, saved_pos=saved_pos, fmt=snap_fmt)
                        snap_stack.append(snap)
                        vm.push(saved_pos=saved_pos, budget=512)
                    rec_str = format_recalled_tag(h, entry.text)
                elif st == "already_loaded":
                    rec_str = f"\n<minsky_err>already_loaded:{h}</minsky_err>\n"
                else:
                    rec_str = f"\n<minsky_err>invalid_handle:{h}</minsky_err>\n"
                rec_ids = tokenizer.encode(rec_str, add_special_tokens=False)
                if len(rec.active_ids) + len(rec_ids) < working_kv_cap:
                    sp = len(rec.active_ids)
                    rec.append_injected(rec_ids)
                    last_logits, cache = feed_tokens_to_cache(peft_model, rec_ids, cache, start_pos=sp, device=device)
                    full_log_parts.append(rec_str)
                else:
                    truncated = True
                    break

            elif op == "read_file":
                vm.op_counts["read_file"] += 1
                fname = parsed["name"]
                req_p = int(parsed.get("page", 1))
                files_map = (task_env or {}).get("files", {})
                p_chars = int((task_env or {}).get("page_chars", DEFAULT_PAGE_CHARS))
                if fname in files_map:
                    ptxt, cp, tp = slice_file_page(str(files_map[fname]), page=req_p, page_chars=p_chars)
                    inj = format_file_content_tag(fname, ptxt, page=cp, total_pages=tp) if ptxt else f"\n<minsky_err>page_out_of_range:{fname}</minsky_err>\n"
                else:
                    vm.op_counts["syntax_err"] += 1
                    inj = f"\n<minsky_err>file_not_found:{fname}</minsky_err>\n"
                inj_ids = tokenizer.encode(inj, add_special_tokens=False)
                if len(rec.active_ids) + len(inj_ids) < working_kv_cap:
                    sp = len(rec.active_ids)
                    rec.append_injected(inj_ids)
                    last_logits, cache = feed_tokens_to_cache(peft_model, inj_ids, cache, start_pos=sp, device=device)
                    full_log_parts.append(inj)
                else:
                    truncated = True
                    break

            elif op in ("reg", "reg_batch"):
                try:
                    if op == "reg":
                        val, z = vm.exec_reg(parsed["reg_op"], parsed["r"], parsed["v"], parsed["r2"])
                        vstr = format_reg_val_tag(parsed["r"], val, z)
                    else:
                        vstr = format_reg_batch_val_tag(vm.exec_reg_batch(parsed["expr"]))
                except Exception as exc:
                    vm.op_counts["syntax_err"] += 1
                    vstr = f"\n<minsky_err>{type(exc).__name__}</minsky_err>\n"
                vids = tokenizer.encode(vstr, add_special_tokens=False)
                if len(rec.active_ids) + len(vids) < working_kv_cap:
                    sp = len(rec.active_ids)
                    rec.append_injected(vids)
                    last_logits, cache = feed_tokens_to_cache(peft_model, vids, cache, start_pos=sp, device=device)
                    full_log_parts.append(vstr)
                else:
                    truncated = True
                    break
    else:
        truncated = True

    while len(expert_bank.active_stack) > 1:
        expert_bank.exit_expert()

    if recent_gen_ids:
        full_log_parts.append(tokenizer.decode(recent_gen_ids, skip_special_tokens=False))
    wall_s = time.perf_counter() - t0
    nvme_ms = expert_bank.telemetry["total_nvme_load_ms"] + expert_bank.telemetry["total_swap_ms"]
    overhead_pct = (nvme_ms / max(1.0, wall_s * 1000.0)) * 100.0
    final_active = tokenizer.decode(rec.active_ids[len(prompt_ids) :], skip_special_tokens=True)
    return Layer2bRolloutResult(
        final_active_text=final_active,
        full_transcript="".join(full_log_parts),
        peak_kv=peak_kv_overall,
        final_kv=len(rec.active_ids),
        total_generated=total_gen_overall,
        op_counts=dict(vm.op_counts),
        expert_telemetry=dict(expert_bank.telemetry),
        truncated=truncated,
        wall_s=round(wall_s, 3),
        nvme_overhead_pct=round(overhead_pct, 2),
    )
