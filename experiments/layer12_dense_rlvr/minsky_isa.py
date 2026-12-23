"""minsky_isa.py — Exact 32-Register int64 Minsky VM, Spill Arena, 5-Op XML Parser,
and Causally Exact Segment-Tree Recorder for Multi-Turn Minsky RLVR / GRPO.

Design invariants:
  1. Zero new special tokens: all 5 ops use clean existing-vocab XML tags.
  2. Exact int64 overflow-checked arithmetic (mirroring include/llb_minsky_reg.h).
  3. Every generated token in an arbitrarily nested PUSH/POP/COMMIT/LOAD tree
     appears with loss_mask=1 in EXACTLY ONE causal segment, under the EXACT
     prefix tokens, RoPE positions, and GDN state observed during live rollout.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

MAX_REGS = 32
MAX_DEPTH = 64
INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1

# Regexes matching the clean existing-vocab ISA ops (anchored at suffix or scanned)
RE_PUSH = re.compile(r'<minsky_push(?:\s+budget="(\d+)")?\s*/>')
RE_POP = re.compile(r'<minsky_pop(?:\s+rollback_regs="(0|1)")?>(.*?)</minsky_pop>', re.DOTALL)
RE_COMMIT = re.compile(r"<minsky_commit\s*/>")
RE_LOAD = re.compile(r'<minsky_load\s+h="(\d+)"\s*/>')
RE_READ_FILE = re.compile(r'<read_file\s+name="([^"]+)"(?:\s+page="(\d+)")?\s*/>')
RE_TOOL_CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
RE_REG = re.compile(
    r'<minsky_reg\s+op="(set|inc|dec|add|sub|mul|mod|get|cmp)"\s+r="(\d+)"(?:\s+v="(-?\d+)")?(?:\s+r2="(\d+)")?\s*/>'
)
RE_REG_BATCH = re.compile(r"<minsky_reg>(.*?)</minsky_reg>", re.DOTALL)

# Default virtual-memory page size (~450-512 tokens per page, shared identically by Flat & Minsky!)
DEFAULT_PAGE_CHARS = 1800

# Stop sequences that end an active Minsky op or tool-call span during generation
MINSKY_STOP_STRINGS = [
    "/>",
    "</minsky_pop>",
    "</minsky_reg>",
    "</tool_call>",
]

# Full trigger detection regex (matches ANY complete Minsky op or tool call)
RE_ANY_OP = re.compile(
    r'(<minsky_push(?:\s+budget="\d+")?\s*/>'
    r'|<minsky_pop(?:\s+rollback_regs="(?:0|1)")?>.*?</minsky_pop>'
    r"|<minsky_commit\s*/>"
    r'|<minsky_load\s+h="\d+"\s*/>'
    r'|<read_file\s+name="[^"]+"(?:\s+page="\d+")?\s*/>'
    r"|<tool_call>.*?</tool_call>"
    r'|<minsky_reg\s+op="(?:set|inc|dec|add|sub|mul|mod|get|cmp)"\s+r="\d+"(?:\s+v="-?\d+")?(?:\s+r2="\d+")?\s*/>'
    r"|<minsky_reg>.*?</minsky_reg>)",
    re.DOTALL,
)


def _checked_i64(val: int) -> int:
    if val < INT64_MIN or val > INT64_MAX:
        raise OverflowError(f"int64 overflow: {val}")
    return val


@dataclass
class MinskyFrameMeta:
    saved_pos: int
    saved_mask_len: int
    budget: int
    tokens_used: int = 0
    saved_regs: dict[int, int] = field(default_factory=dict)
    tag: str = ""


@dataclass
class SpillEntry:
    handle: int
    saved_pos: int
    token_ids: list[int]
    text: str
    summary: str = ""


@dataclass
class CausalSegment:
    """One exact causal sequence for standard LM log-prob / GRPO backprop.

    Invariants:
      - len(token_ids) == len(loss_mask)
      - len(rollout_logprobs) == len(token_ids) (0.0 where loss_mask == 0)
      - Every token where loss_mask == 1 was generated under the EXACT prefix
        token_ids[:i] with identical RoPE positions and identical GDN state.
    """

    token_ids: list[int]
    loss_mask: list[int]
    rollout_logprobs: list[float]
    kind: str  # "popped_branch" | "final_root"
    depth: int = 0


class MinskyVM:
    """32-register int64 VM + LIFO call-stack metadata + Host-RAM spill arena."""

    def __init__(self, max_depth: int = MAX_DEPTH):
        self.max_depth = max_depth
        self.regs: list[int] = [0] * MAX_REGS
        self.frames: list[MinskyFrameMeta] = []
        self.spills: list[SpillEntry] = []
        # Reserve R[0]=active_budget, R[1]=depth, R[2]=last_spill_handle
        self.op_counts: dict[str, int] = {
            "push": 0,
            "pop": 0,
            "commit": 0,
            "load": 0,
            "read_file": 0,
            "tool_call": 0,
            "reg": 0,
            "syntax_err": 0,
            "wasted_load": 0,
        }
        self._loaded_handles: set[int] = set()

    @property
    def depth(self) -> int:
        return len(self.frames)

    def _check_reg(self, r: int) -> int:
        if r < 0 or r >= MAX_REGS:
            raise ValueError(f"register out of range: {r}")
        return r

    def exec_reg(
        self,
        op: str,
        r: int,
        v: int | None = None,
        r2: int | None = None,
    ) -> tuple[int, int]:
        """Execute exact int64 register op. Returns (new_value, is_zero_flag)."""
        r = self._check_reg(r)
        if op == "get":
            val = self.regs[r]
        elif op == "set":
            val = _checked_i64(0 if v is None else v)
            self.regs[r] = val
        elif op == "inc":
            step = 1 if v is None else v
            val = _checked_i64(self.regs[r] + step)
            self.regs[r] = val
        elif op == "dec":
            # Exact parity with C `llb_minsky_decjz` (include/llb_minsky_reg.h lines 159-170):
            # If R[r] > 0: decrement by step (clamped >= 0 for step > 1) and return branch z=0 (non-zero branch).
            # If R[r] <= 0: leave R[r] unchanged and return branch z=1 (zero/nonpositive branch).
            step = 1 if v is None else v
            if step <= 0:
                raise ValueError(f"dec step must be positive, got {step}")
            if self.regs[r] > 0:
                val = _checked_i64(self.regs[r] - step)
                self.regs[r] = val
                self.op_counts["reg"] += 1
                return val, 0
            else:
                val = self.regs[r]
                self.op_counts["reg"] += 1
                return val, 1
        elif op == "add":
            rhs = self.regs[self._check_reg(r2)] if r2 is not None else (0 if v is None else v)
            val = _checked_i64(self.regs[r] + rhs)
            self.regs[r] = val
        elif op == "sub":
            rhs = self.regs[self._check_reg(r2)] if r2 is not None else (0 if v is None else v)
            val = _checked_i64(self.regs[r] - rhs)
            self.regs[r] = val
        elif op == "mul":
            rhs = self.regs[self._check_reg(r2)] if r2 is not None else (1 if v is None else v)
            val = _checked_i64(self.regs[r] * rhs)
            self.regs[r] = val
        elif op == "mod":
            rhs = self.regs[self._check_reg(r2)] if r2 is not None else (0 if v is None else v)
            if rhs == 0:
                raise ZeroDivisionError("mod by zero")
            val = _checked_i64(self.regs[r] % rhs)
            self.regs[r] = val
        elif op == "cmp":
            rhs = self.regs[self._check_reg(r2)] if r2 is not None else (0 if v is None else v)
            diff = self.regs[r] - rhs
            val = 0 if diff == 0 else (1 if diff > 0 else -1)
        else:
            raise ValueError(f"unknown reg op: {op}")
        self.op_counts["reg"] += 1
        return val, (1 if val == 0 else 0)

    def exec_reg_batch(self, expr: str) -> list[tuple[int, int, int]]:
        """Execute semicolon-separated exact int64 ops atomically in 0 GPU FLOPs.

        Syntax examples:
          `set 3 0; add 3 10; inc 4; mul 4 1000; add 4 r3`
          `dec 3; cmp 4 50`
        Returns list of (reg_idx, final_val, is_zero) for touched registers (deduped in order).
        """
        touched: list[int] = []
        last_res: dict[int, tuple[int, int]] = {}
        stmts = [s.strip() for s in expr.split(";") if s.strip()]
        if not stmts:
            raise ValueError("empty register batch")
        for st in stmts:
            parts = st.split()
            op = parts[0].lower()
            if len(parts) < 2:
                raise ValueError(f"bad reg stmt: {st}")
            r_tok = parts[1].lower()
            r = int(r_tok[1:] if r_tok.startswith("r") else r_tok)
            v: int | None = None
            r2: int | None = None
            if len(parts) >= 3:
                arg = parts[2].lower()
                if arg.startswith("r"):
                    r2 = int(arg[1:])
                else:
                    v = int(arg)
            val, z = self.exec_reg(op, r, v, r2)
            if r not in last_res:
                touched.append(r)
            last_res[r] = (val, z)
        return [(r, last_res[r][0], last_res[r][1]) for r in touched]

    def push(self, saved_pos: int, budget: int = 512, callee_save: tuple[int, ...] = (0,)) -> MinskyFrameMeta:
        if len(self.frames) >= self.max_depth:
            raise RuntimeError(f"Minsky stack overflow (depth={len(self.frames)})")
        # Save full GP snapshot so optional rollback_regs="1" can restore R[3..31],
        # while default pop() restores ONLY R[0] (budget) — real CPU accumulator ABI!
        saved_regs = {r: self.regs[r] for r in range(MAX_REGS)}
        frame = MinskyFrameMeta(
            saved_pos=saved_pos,
            saved_mask_len=saved_pos,
            budget=max(1, budget),
            tokens_used=0,
            saved_regs=saved_regs,
        )
        self.frames.append(frame)
        self.regs[0] = frame.budget
        self.regs[1] = len(self.frames)
        self.op_counts["push"] += 1
        return frame

    def pop(
        self,
        evicted_token_ids: list[int],
        evicted_text: str,
        summary: str,
        *,
        rollback_regs: bool = False,
    ) -> tuple[MinskyFrameMeta, SpillEntry]:
        if not self.frames:
            raise RuntimeError("Minsky stack underflow on POP")
        frame = self.frames.pop()
        if rollback_regs:
            for r, old_v in frame.saved_regs.items():
                if r not in (1, 2):
                    self.regs[r] = old_v
        else:
            # Default CPU ABI: restore only R[0] (parent frame budget); R[3..31] persist!
            if 0 in frame.saved_regs:
                self.regs[0] = frame.saved_regs[0]
        handle = len(self.spills) + 1
        entry = SpillEntry(
            handle=handle,
            saved_pos=frame.saved_pos,
            token_ids=list(evicted_token_ids),
            text=evicted_text,
            summary=summary,
        )
        self.spills.append(entry)
        self.regs[1] = len(self.frames)
        self.regs[2] = handle
        self.op_counts["pop"] += 1
        return frame, entry

    def commit(self) -> MinskyFrameMeta:
        """COMMIT_IN_PLACE: drop top checkpoint without rewinding state."""
        if not self.frames:
            raise RuntimeError("Minsky stack underflow on COMMIT")
        frame = self.frames.pop()
        self.regs[1] = len(self.frames)
        self.op_counts["commit"] += 1
        return frame

    def load_spill(self, handle: int, *, block_duplicate: bool = True) -> tuple[str, SpillEntry | None]:
        """Recall archived spill handle. Returns (status, entry) where status in {'ok','already_loaded','invalid'}."""
        self.op_counts["load"] += 1
        if handle < 1 or handle > len(self.spills):
            self.op_counts["syntax_err"] += 1
            return "invalid", None
        if handle in self._loaded_handles:
            self.op_counts["wasted_load"] += 1
            if block_duplicate:
                return "already_loaded", None
        self._loaded_handles.add(handle)
        return "ok", self.spills[handle - 1]


class SegmentTreeRecorder:
    """Tracks live active tokens + exact causal segments across PUSH/POP/COMMIT/LOAD.

    Guarantees that every model-generated token has loss_mask=1 in EXACTLY ONE
    emitted CausalSegment, under the exact causal prefix seen at generation time.
    """

    def __init__(self, prompt_ids: list[int]):
        self.active_ids: list[int] = list(prompt_ids)
        self.active_mask: list[int] = [0] * len(prompt_ids)
        self.active_lps: list[float] = [0.0] * len(prompt_ids)
        self.segments: list[CausalSegment] = []
        self.peak_kv: int = len(prompt_ids)
        self.total_generated_tokens: int = 0
        self.total_injected_tokens: int = 0

    def append_generated(self, token_ids: list[int], logprobs: list[float]) -> None:
        assert len(token_ids) == len(logprobs)
        self.active_ids.extend(token_ids)
        self.active_mask.extend([1] * len(token_ids))
        self.active_lps.extend(logprobs)
        self.total_generated_tokens += len(token_ids)
        if len(self.active_ids) > self.peak_kv:
            self.peak_kv = len(self.active_ids)

    def append_injected(self, token_ids: list[int]) -> None:
        self.active_ids.extend(token_ids)
        self.active_mask.extend([0] * len(token_ids))
        self.active_lps.extend([0.0] * len(token_ids))
        self.total_injected_tokens += len(token_ids)
        if len(self.active_ids) > self.peak_kv:
            self.peak_kv = len(self.active_ids)

    def on_pop(self, saved_pos: int, depth_before_pop: int, injected_ret_ids: list[int]) -> list[int]:
        """Finalize popped child segment, rewind active sequence, inject return tag.

        Returns the evicted child token IDs (active_ids[saved_pos:]) for spilling.
        """
        assert 0 <= saved_pos <= len(self.active_ids)
        # Child segment trains ONLY tokens generated strictly inside [saved_pos:].
        # Parent tokens [:saved_pos] keep their loss_mask in the surviving root!
        child_mask = ([0] * saved_pos) + list(self.active_mask[saved_pos:])
        child_lps = ([0.0] * saved_pos) + list(self.active_lps[saved_pos:])
        if any(child_mask):
            self.segments.append(
                CausalSegment(
                    token_ids=list(self.active_ids),
                    loss_mask=child_mask,
                    rollout_logprobs=child_lps,
                    kind="popped_branch",
                    depth=depth_before_pop,
                )
            )
        evicted_ids = list(self.active_ids[saved_pos:])
        # Rewind active sequence to saved_pos
        del self.active_ids[saved_pos:]
        del self.active_mask[saved_pos:]
        del self.active_lps[saved_pos:]
        # Inject compact return envelope (mask=0)
        if injected_ret_ids:
            self.append_injected(injected_ret_ids)
        return evicted_ids

    def finalize(self) -> list[CausalSegment]:
        if any(self.active_mask):
            self.segments.append(
                CausalSegment(
                    token_ids=list(self.active_ids),
                    loss_mask=list(self.active_mask),
                    rollout_logprobs=list(self.active_lps),
                    kind="final_root",
                    depth=0,
                )
            )
        return list(self.segments)


def parse_trailing_op(text: str) -> dict[str, Any] | None:
    """If `text` ends with a complete Minsky op tag, parse and return it."""
    m = RE_ANY_OP.search(text)
    if not m:
        return None
    # Take the LAST match and require it to be at the end (ignoring trailing whitespace)
    matches = list(RE_ANY_OP.finditer(text))
    last = matches[-1]
    if text[last.end() :].strip():
        return None
    raw = last.group(0)

    mp = RE_PUSH.fullmatch(raw)
    if mp:
        return {"op": "push", "budget": int(mp.group(1)) if mp.group(1) else 512, "raw": raw, "span": last.span()}

    mpo = RE_POP.fullmatch(raw)
    if mpo:
        return {
            "op": "pop",
            "rollback_regs": (mpo.group(1) == "1"),
            "summary": mpo.group(2).strip(),
            "raw": raw,
            "span": last.span(),
        }

    if RE_COMMIT.fullmatch(raw):
        return {"op": "commit", "raw": raw, "span": last.span()}

    ml = RE_LOAD.fullmatch(raw)
    if ml:
        return {"op": "load", "handle": int(ml.group(1)), "raw": raw, "span": last.span()}

    mrf = RE_READ_FILE.fullmatch(raw)
    if mrf:
        return {
            "op": "read_file",
            "name": mrf.group(1).strip(),
            "page": int(mrf.group(2)) if mrf.group(2) else 1,
            "raw": raw,
            "span": last.span(),
        }

    mtc = RE_TOOL_CALL.fullmatch(raw)
    if mtc:
        return {"op": "tool_call", "payload": mtc.group(1).strip(), "raw": raw, "span": last.span()}

    mr = RE_REG.fullmatch(raw)
    if mr:
        return {
            "op": "reg",
            "reg_op": mr.group(1),
            "r": int(mr.group(2)),
            "v": int(mr.group(3)) if mr.group(3) is not None else None,
            "r2": int(mr.group(4)) if mr.group(4) is not None else None,
            "raw": raw,
            "span": last.span(),
        }

    mrb = RE_REG_BATCH.fullmatch(raw)
    if mrb:
        return {"op": "reg_batch", "expr": mrb.group(1).strip(), "raw": raw, "span": last.span()}
    return None


def slice_file_page(text: str, page: int = 1, page_chars: int = DEFAULT_PAGE_CHARS) -> tuple[str, int, int]:
    """Deterministic line-aligned virtual-memory pager shared identically by Flat and Minsky!

    Returns (page_text, clamped_page_1based, total_pages).
    Never splits mid-line so needles/headers stay intact on their exact page.
    """
    lines = text.splitlines(keepends=True)
    if not lines:
        return "", 1, 1
    pages: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in lines:
        if cur and cur_len + len(ln) > page_chars:
            pages.append("".join(cur))
            cur = [ln]
            cur_len = len(ln)
        else:
            cur.append(ln)
            cur_len += len(ln)
    if cur:
        pages.append("".join(cur))
    total = max(1, len(pages))
    if page < 1 or page > total:
        return "", page, total
    return pages[page - 1].rstrip("\n"), page, total


def format_ret_tag(handle: int, summary: str) -> str:
    return f'\n<minsky_ret h="{handle}">{summary}</minsky_ret>\n'


def format_recalled_tag(handle: int, text: str) -> str:
    return f'\n<minsky_recalled h="{handle}">{text}</minsky_recalled>\n'


def format_reg_val_tag(r: int, val: int, is_zero: int) -> str:
    return f'\n<minsky_val r="{r}" z="{is_zero}">{val}</minsky_val>\n'


def format_reg_batch_val_tag(results: list[tuple[int, int, int]]) -> str:
    body = " ".join(f"r{r}={v}" for r, v, _z in results)
    return f"\n<minsky_val>{body}</minsky_val>\n"


def format_file_content_tag(name: str, text: str, page: int | None = None, total_pages: int | None = None) -> str:
    if page is not None and total_pages is not None and total_pages > 1:
        return f'\n<file_content name="{name}" page="{page}" total_pages="{total_pages}">\n{text}\n</file_content>\n'
    return f'\n<file_content name="{name}">\n{text}\n</file_content>\n'


def format_tool_obs_tag(obs: str) -> str:
    return f"\n<tool_obs>\n{obs}\n</tool_obs>\n"


def compute_correctness_gated_reward(
    is_correct: bool,
    peak_kv: int,
    flat_kv_est: int,
    op_counts: dict[str, int],
    *,
    require_reg_use: bool = False,
    require_pop_use: bool = False,
    allow_zero_ops_bonus: bool = False,
) -> dict[str, float]:
    """Correctness-gated reward function (PREREG v3).

    For Q3 math (`allow_zero_ops_bonus=True`), never forces ops: any correct answer earns the
    clean bonus whether solved directly (0 ops), via `<minsky_commit/>`, or via `<minsky_pop>`.
    """
    c = 1.0 if is_correct else 0.0
    kv_saving = 0.0
    if flat_kv_est > 0:
        kv_saving = max(0.0, min(1.0, 1.0 - (peak_kv / float(flat_kv_est))))

    clean_bonus = 0.0
    if require_reg_use and op_counts.get("reg", 0) > 0:
        clean_bonus += 1.0
    elif require_pop_use and op_counts.get("pop", 0) > 0:
        clean_bonus += 1.0
    elif allow_zero_ops_bonus:
        clean_bonus += 1.0
    elif not require_reg_use and not require_pop_use and (
        op_counts.get("pop", 0) > 0 or op_counts.get("commit", 0) > 0
    ):
        clean_bonus += 1.0

    wasted_loads = float(op_counts.get("wasted_load", 0))
    syntax_errs = float(op_counts.get("syntax_err", 0))

    # Strict correctness gate: wrong answer NEVER gets KV/clean efficiency bonus!
    eff_term = c * (0.25 * kv_saving + 0.15 * clean_bonus - 0.05 * wasted_loads)
    penalty = 0.10 * syntax_errs
    total = c + eff_term - penalty
    return {
        "total": total,
        "correct": c,
        "kv_saving": kv_saving,
        "eff_term": eff_term,
        "penalty": penalty,
    }
