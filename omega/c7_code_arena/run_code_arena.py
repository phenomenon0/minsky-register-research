"""C7-CODE (Path 1 Domain-Native Diverse Verifier Arena) 3-arm + ablation runner.

Runs stock Gemma-4 26B on the unified Minsky-Omega v2 engine (`session_v2_unified`)
across 24 real, diverse C11 & Python engineering tasks (6 domains x 4 tasks) with:
  - Fixed serial `arm0_flat` Gemma-4 turn-boundary formatting (no double `<turn|>` EOS bug!)
  - Matched-budget dual campaigns: Campaign T (equal physical decode rows, 4,096/task)
    and Campaign W (equal end-to-end wall-clock, 30.0 s/task)
  - Real C11 `LlbWorldStm` + `LlbOmegaTx` multi-file atomic 2PC commits on `arm2_omega`
    verified directly by `session_v2_unified --transactional` on `PROMOTE_LANE`
  - Real C11 `232 B` `OECP-2` code-test witnesses ingested into C11 `LlbEvidenceStore`
  - Strictly offline Phase-2 disjoint hidden grading (`gcc -O3` + `clang-21` ASan/UBSan for C11,
    isolated `python3 -I -B` for Python)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
C6_DIR = THIS_DIR.parent / "c6_arena"
for _p in (str(THIS_DIR), str(C6_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run import LiveSessionClient, _require_strict_int  # exact C JSONL wire client
import c7_tx_bridge as c7tx
from patch_engine import (
    PatchResult,
    parse_and_apply_patch,
    select_task_patch_format,
    workspace_digest,
)
from schema import CodeTask
from tasks_all import (
    PUBLIC_PROJECTION_PATH,
    build_public_tasks,
    manifest_sha256,
)
from verifier import VerifyResult, verify_candidate


DEFAULT_SEED = 20261227
DEFAULT_BANK_SEED = 0x51600727
CTX_CAP = 12288
CAMPAIGN_T_ROWS = 4096
CAMPAIGN_W_SEC = 30.0
CAPTURE_RLOG_STEP = 4
TX_SCRATCH_ROOT = Path(os.environ.get("LLB_C7_TX_ROOT", "/var/tmp/minsky-omega-build/c7-code-arena/tx"))


@dataclass(frozen=True)
class CodeArmConfig:
    name: str
    B: int
    D: int
    temperature: float
    serial_generate: bool
    use_ratchet: bool
    use_agency: bool
    use_repulsive: bool
    use_cex_feedback: bool
    use_c11_witness: bool
    use_durable_tx: bool
    alpha: float = 0.35
    compact_grammar: bool = False
    chunk_steps: int = 0
    loop_retire: bool = False
    adaptive_width: bool = False
    use_ledger: bool = False
    use_pareto_alt: bool = False
    chunk_reserve_sec: float = 0.0


ARM_CONFIGS: Dict[str, CodeArmConfig] = {
    # Primary matched-horizon trio (B*D <= 1024 default SWA cap=2048)
    "arm0_flat":       CodeArmConfig("arm0_flat",       1, 256, 0.7, True,  True,  False, False, True,  False, False, 0.0),
    "arm1_bon":        CodeArmConfig("arm1_bon",        4, 256, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega":      CodeArmConfig("arm2_omega",      4, 256, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    # 2x edit horizon trio (B=4, D=512 with --swa-cap 4096; B*D=2048 <= 3072 slack)
    "arm0_flat_d512":  CodeArmConfig("arm0_flat_d512",  1, 512, 0.7, True,  True,  False, False, True,  False, False, 0.0),
    "arm1_bon_d512":   CodeArmConfig("arm1_bon_d512",   4, 512, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega_d512": CodeArmConfig("arm2_omega_d512", 4, 512, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    # 4x edit horizon trio (B=4, D=1024 with --swa-cap 8192; B*D=4096 <= 7168 slack)
    "arm0_flat_d1024": CodeArmConfig("arm0_flat_d1024", 1, 1024, 0.7, True,  True,  False, False, True,  False, False, 0.0),
    "arm1_bon_d1024":  CodeArmConfig("arm1_bon_d1024",  4, 1024, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega_d1024":CodeArmConfig("arm2_omega_d1024",4, 1024, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    # Amendment A1 matched trio (B=4, D=1792 with --swa-cap 8192; B*D=7168 == C-W slack)
    "arm0_flat_d1792": CodeArmConfig("arm0_flat_d1792", 1, 1792, 0.7, True,  True,  False, False, True,  False, False, 0.0),
    "arm1_bon_d1792":  CodeArmConfig("arm1_bon_d1792",  4, 1792, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega_d1792":CodeArmConfig("arm2_omega_d1792",4, 1792, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    # Unbounded-horizon trios (Engine V2.1 --unbounded-swa 4 --ctx 24576)
    "arm0_flat_d2048": CodeArmConfig("arm0_flat_d2048", 1, 2048, 0.7, True,  True,  False, False, True,  False, False, 0.0),
    "arm1_bon_d2048":  CodeArmConfig("arm1_bon_d2048",  4, 2048, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega_d2048":CodeArmConfig("arm2_omega_d2048",4, 2048, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    "arm0_flat_d3072": CodeArmConfig("arm0_flat_d3072", 1, 3072, 0.7, True,  True,  False, False, True,  False, False, 0.0),
    "arm1_bon_d3072":  CodeArmConfig("arm1_bon_d3072",  4, 3072, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega_d3072":CodeArmConfig("arm2_omega_d3072",4, 3072, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    "arm0_flat_d4096": CodeArmConfig("arm0_flat_d4096", 1, 4096, 0.7, True,  True,  False, False, True,  False, False, 0.0),
    "arm1_bon_d4096":  CodeArmConfig("arm1_bon_d4096",  4, 4096, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega_d4096":CodeArmConfig("arm2_omega_d4096",4, 4096, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    # Legacy B=2 D=512 trio (fits default --swa-cap 2048)
    "arm1_bon_b2":     CodeArmConfig("arm1_bon_b2",     2, 512, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega_b2":   CodeArmConfig("arm2_omega_b2",   2, 512, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    # Ablations on primary B=4, D=256 geometry and A2 D=3,072 geometry
    "a2_r":            CodeArmConfig("a2_r",            4, 256, 0.7, False, True,  False, False, True,  True,  True,  0.0),
    "a2_h":            CodeArmConfig("a2_h",            4, 256, 0.7, False, True,  True,  False, True,  True,  True,  0.35),
    "a2_t":            CodeArmConfig("a2_t",            4, 256, 0.7, False, True,  True,  True,  True,  True,  False, 0.35),
    "a2_r_d3072":      CodeArmConfig("a2_r_d3072",      4, 3072, 0.7, False, True, False, False, True,  True,  True,  0.0),
    "a2_h_d3072":      CodeArmConfig("a2_h_d3072",      4, 3072, 0.7, False, True, True,  False, True,  True,  True,  0.35),
    # Amendment A3 / Minsky-Omega V2.2 primary trio (Astra Pass 2 §2.1 locked blueprint):
    #   - Uniform compact grammar (starter-selected FULL_FILE <=220L / SEARCH_REPLACE + no comments)
    #   - Uniform 512-step resumable CONTINUE_BATCH + loop_retire + verified full-pass early exit
    #   - Unbiased alpha=0.0, repulsion off; Omega adds 4->2->2 adaptive width, Negative Memory Ledger,
    #     1 Pareto-incomparable alternate, 232B witnesses, and deadline-aware durable 2PC commits!
    "arm0_flat_v22":   CodeArmConfig("arm0_flat_v22",   1, 3072, 0.7, False, True,  False, False, True,  False, False, 0.0,
                                     compact_grammar=True, chunk_steps=512, loop_retire=True, chunk_reserve_sec=6.5),
    "arm1_bon_v22":    CodeArmConfig("arm1_bon_v22",    4, 3072, 0.7, False, False, False, False, False, False, False, 0.0,
                                     compact_grammar=True, chunk_steps=512, loop_retire=True, chunk_reserve_sec=12.5),
    "arm2_omega_v22":  CodeArmConfig("arm2_omega_v22",  4, 3072, 0.7, False, True,  False, False, True,  True,  True,  0.0,
                                     compact_grammar=True, chunk_steps=512, loop_retire=True, adaptive_width=True,
                                     use_ledger=True, use_pareto_alt=True, chunk_reserve_sec=12.5),
    # V2.2 registered diagnostic ablations (width-fixed B=4 & no-ledger/alt)
    "a2_w4_v22":       CodeArmConfig("a2_w4_v22",       4, 3072, 0.7, False, True,  False, False, True,  True,  True,  0.0,
                                     compact_grammar=True, chunk_steps=512, loop_retire=True, adaptive_width=False,
                                     use_ledger=True, use_pareto_alt=True, chunk_reserve_sec=12.5),
    "a2_nl_v22":       CodeArmConfig("a2_nl_v22",       4, 3072, 0.7, False, True,  False, False, True,  True,  True,  0.0,
                                     compact_grammar=True, chunk_steps=512, loop_retire=True, adaptive_width=True,
                                     use_ledger=False, use_pareto_alt=False, chunk_reserve_sec=12.5),
}


def _mask_ordinals(mask: int, total: int) -> Tuple[List[int], List[int]]:
    passed_ids = [i + 1 for i in range(total) if (mask >> i) & 1]
    failed_ids = [i + 1 for i in range(total) if not ((mask >> i) & 1)]
    return passed_ids, failed_ids


def _format_grammar_rules(patch_format: Optional[str]) -> str:
    if patch_format == "full_file":
        return (
            "Output ONLY ONE FULL_FILE block followed by END on the final line (NO prose, NO markdown fences).\n"
            "No explanatory comments inside code.\n"
            "Format:\n"
            "FULL_FILE <filename>\n"
            "<complete updated file>\n"
            "<<<<<<< END_FILE\n"
            "END"
        )
    if patch_format == "search_replace":
        return (
            "Output ONLY surgical SEARCH/REPLACE patch block(s) followed by END on the final line (NO prose, NO markdown fences).\n"
            "Keep SEARCH blocks minimal and exact. No explanatory comments inside code.\n"
            "Format:\n"
            "FILE <filename>\n"
            "<<<<<<< SEARCH\n"
            "<exact lines from file>\n"
            "=======\n"
            "<replacement lines>\n"
            ">>>>>>> REPLACE\n"
            "END"
        )
    return (
        "Output ONLY patch block(s) followed by END on the final line (NO prose, NO markdown fences).\n"
        "Use surgical SEARCH/REPLACE (keep SEARCH blocks concise) OR FULL_FILE:\n"
        "FILE <filename>\n"
        "<<<<<<< SEARCH\n"
        "<exact lines from file>\n"
        "=======\n"
        "<replacement lines>\n"
        ">>>>>>> REPLACE\n"
        "OR:\n"
        "FULL_FILE <filename>\n"
        "<complete updated file>\n"
        "<<<<<<< END_FILE\n"
        "END"
    )


class OmegaNegativeLedger:
    """Deterministic multi-lane negative memory ledger (Astra Pass 2 §2.3, capped ~256 tokens)."""

    def __init__(self) -> None:
        self._entries: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._order: List[Tuple[str, str]] = []
        self.total_recorded = 0
        self.duplicate_hits = 0

    def _upsert(self, key: Tuple[str, str], label: str, diag: str) -> None:
        self.total_recorded += 1
        norm_diag = " ".join(diag.split())[:140]
        if key in self._entries:
            self.duplicate_hits += 1
            self._entries[key]["count"] += 1
            self._order.remove(key)
            self._order.append(key)
        else:
            self._entries[key] = {"label": label, "diag": norm_diag, "count": 1}
            self._order.append(key)

    def record_rejected(self, base_cid: str, raw_text: str, error_msg: str) -> None:
        tdig = hashlib.sha256(raw_text.encode("utf-8", errors="replace")).hexdigest()[:16]
        self._upsert(("rej", f"{base_cid[:12]}:{tdig}"), "patch-reject", error_msg)

    def record_applied_failure(self, ws_cid: str, vr: VerifyResult) -> None:
        mask_key = "unk" if vr.passed_mask is None else f"{vr.passed_mask:x}"
        if vr.compile_error:
            lbl = "compile-err"
        elif vr.sanitizer_error:
            lbl = "asan-ubsan"
        elif vr.timeout:
            lbl = "timeout"
        elif vr.passed_mask is not None:
            _, fids = _mask_ordinals(vr.passed_mask, vr.total)
            lbl = f"PASS {vr.passed}/{vr.total} fail#{','.join(str(x) for x in fids)}"
        else:
            lbl = f"PASS {vr.passed}/{vr.total}"
        self._upsert(("app", f"{ws_cid[:12]}:{mask_key}"), lbl, vr.diagnostic)

    def render(self, cur_ver: VerifyResult, *, max_entries: int = 4, max_chars: int = 960) -> str:
        lines: List[str] = []
        if cur_ver.passed_mask is not None:
            pids, fids = _mask_ordinals(cur_ver.passed_mask, cur_ver.total)
            lines.append(
                f"Incumbent test coverage: passed #{','.join(str(x) for x in pids) or 'none'}; "
                f"failing #{','.join(str(x) for x in fids) or 'none'}."
            )
        if self._order:
            lines.append("Do NOT repeat these failed approaches:")
            for key in reversed(self._order[-max_entries:]):
                ent = self._entries[key]
                lines.append(f"- (x{ent['count']}) [{ent['label']}] {ent['diag']}")
        txt = "\n".join(lines)
        return txt[:max_chars] if len(txt) > max_chars else txt


def _select_pareto_alternate(
    inc_ver: VerifyResult,
    cur_alt: Optional[Dict[str, Any]],
    cand_files: Mapping[str, str],
    cand_ver: VerifyResult,
    cand_ws_cid: str,
) -> Optional[Dict[str, Any]]:
    """Retain at most one strictly Pareto-incomparable alternate workspace (Astra Pass 2 §2.3)."""
    if (
        inc_ver.passed_mask is None
        or cand_ver.passed_mask is None
        or not cand_ver.summary_found
        or cand_ver.compile_error
        or cand_ver.sanitizer_error
        or cand_ver.timeout
    ):
        return cur_alt
    inc_m = inc_ver.passed_mask
    cand_m = cand_ver.passed_mask
    extra = cand_m & ~inc_m
    missing = inc_m & ~cand_m
    if extra == 0 or missing == 0:
        return cur_alt
    cand_rank = (bin(extra).count("1"), cand_ver.passed, cand_ws_cid)
    if cur_alt is not None:
        old_m = cur_alt["ver"].passed_mask
        if old_m is not None and (old_m & ~inc_m) != 0 and (inc_m & ~old_m) != 0:
            if cur_alt["ws_cid"] == cand_ws_cid:
                return cur_alt
            old_rank = (bin(old_m & ~inc_m).count("1"), cur_alt["ver"].passed, cur_alt["ws_cid"])
            if old_rank >= cand_rank:
                return cur_alt
    return {"files": dict(cand_files), "ver": cand_ver, "ws_cid": cand_ws_cid, "visited": False}


def format_initial_prompt(
    task: CodeTask,
    cur_files: Mapping[str, str],
    cur_ver: VerifyResult,
    feedback: Sequence[str],
    *,
    patch_format: Optional[str] = None,
    ledger_text: str = "",
) -> str:
    file_blocks = []
    for fname, content in sorted(cur_files.items()):
        file_blocks.append(f"=== FILE {fname} ===\n{content.rstrip()}\n=== END FILE ===")
    files_txt = "\n\n".join(file_blocks)
    fb_txt = ledger_text if ledger_text else ("\n".join(feedback[-4:]) if feedback else "None yet.")
    editable_list = ", ".join(sorted(cur_files.keys()))
    body = (
        f"Fix the bug(s) in this {task.language.upper()} project ({task.title}).\n"
        f"Specification:\n{task.prompt_spec.strip()}\n\n"
        f"Editable files: {editable_list}\n"
        f"{files_txt}\n\n"
        f"Current public test status: PASS {cur_ver.passed}/{cur_ver.total}\n"
        f"Current failure: {cur_ver.diagnostic}\n"
        f"Recent feedback:\n{fb_txt}\n\n"
        f"{_format_grammar_rules(patch_format)}"
    )
    return f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def format_feedback_turn(
    task: CodeTask,
    cur_ver: VerifyResult,
    msg: str,
    *,
    prev_ended_with_eog: bool,
    changed_summary: str = "",
    patch_format: Optional[str] = None,
    ledger_text: str = "",
) -> str:
    extra = f"\nUpdated workspace status: {changed_summary}" if changed_summary else ""
    led = f"\n{ledger_text}" if ledger_text else ""
    if patch_format == "full_file":
        tail = "Output ONLY ONE FULL_FILE block (<complete updated file> then <<<<<<< END_FILE then END). No comments, no prose, no markdown fences."
    elif patch_format == "search_replace":
        tail = "Output ONLY concise FILE/<<<<<<< SEARCH/=======/>>>>>>> REPLACE patch block(s) followed by END. No comments, no prose, no markdown fences."
    else:
        tail = "Output ONLY concise FILE/SEARCH/REPLACE or FULL_FILE patch block(s) followed by END on the final line. No prose, no markdown fences."
    body = (
        f"Update: {msg}{extra}{led}\n"
        f"Current public test status: PASS {cur_ver.passed}/{cur_ver.total}\n"
        f"Failure diagnostic: {cur_ver.diagnostic}\n"
        f"{tail}"
    )
    prefix = "\n" if prev_ended_with_eog else "<turn|>\n"
    return f"{prefix}<|turn>user\n{body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


class MockCodeSessionClient:
    """Zero-GPU deterministic mock speaking the EXACT C gemma4_minsky_session.c wire schema."""

    is_mock = True

    def __init__(self, arm_name: str, tasks_by_id: Mapping[str, CodeTask], *, transactional: bool = False) -> None:
        self._arm_name = arm_name
        self._tasks_by_id = tasks_by_id
        self._transactional = transactional
        self._cur_task: Optional[CodeTask] = None
        self._pos = 0
        self._alpha = 0.0
        self._lane_policies = [-1] * 8
        self._round = 0
        self._max_dec = 0
        self._phys = self._use = self._pad = self._eos = self._prom = self._rej = 0
        self._pref = self._rollbacks = 0
        self._batch_open = False
        self._saved_pos = 0
        self._rlog_captured = False
        self._last_rlog_batch_id = ""
        self._last_rlog_step: Optional[int] = None
        self._active_batch: Optional[Dict[str, Any]] = None

    def reset(self, max_decode_tokens: int = 0) -> Dict[str, Any]:
        self._pos = 0
        self._round = 0
        self._max_dec = max_decode_tokens
        self._phys = self._use = self._pad = self._eos = self._prom = self._rej = self._pref = self._rollbacks = 0
        self._batch_open = False
        self._rlog_captured = False
        self._last_rlog_batch_id = ""
        self._last_rlog_step = None
        self._active_batch = None
        return {"ok": True, "cmd": "RESET", "pos": 0, "depth": 0}

    def count_tokens(self, text: str, reset: bool = False) -> Dict[str, Any]:
        toks = max(12, len(text) // 4)
        base = 0 if reset else self._pos
        return {
            "ok": True, "cmd": "COUNT_TOKENS", "tokens": toks, "pos": base,
            "ctx_cap": CTX_CAP, "remaining": max(0, CTX_CAP - base - toks), "fits": (base + toks <= CTX_CAP),
        }

    def prefill(self, text: str, reset: bool = False) -> Dict[str, Any]:
        toks = max(12, len(text) // 4)
        if reset:
            self._pos = 0
        self._pos += toks
        self._pref += toks
        for t in self._tasks_by_id.values():
            if t.title in text:
                self._cur_task = t
                break
        return {"ok": True, "cmd": "PREFILL", "added_tokens": toks, "tokens": toks, "pos": self._pos, "next_token": 7}

    def set_agency_bank(
        self, mode: str, B: int = 4, alpha: float = 0.35, seed: int = DEFAULT_BANK_SEED,
        fail_lane: int = 1, base_lane: int = 0, policy_id: int = 1,
        eta: float = 4.0, max_abs: float = 2.0, lane_policies: Optional[List[int]] = None,
        batch_id: Optional[str] = None, capture_rlog_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        if mode == "clear":
            self._alpha = 0.0
            self._lane_policies = [-1] * 8
        elif mode == "repulsive":
            if (not self._rlog_captured or not batch_id or batch_id != self._last_rlog_batch_id
                    or capture_rlog_step is None or capture_rlog_step != self._last_rlog_step):
                raise RuntimeError("SET_AGENCY_BANK repulsive batch/step mismatch")
            if lane_policies is not None:
                self._lane_policies = list(lane_policies) + [-1] * (8 - len(lane_policies))
        else:
            self._alpha = alpha
            self._lane_policies = [-1] + list(range(1, B)) + [-1] * (8 - B)
        return {"ok": True, "cmd": "SET_AGENCY_BANK", "mode": mode, "B": B, "alpha": self._alpha,
                "lane_policies": self._lane_policies[:8], "graph_resets": 0}

    def _synth_patch(self, lane: int, seed: int, max_d: int) -> Tuple[str, str, Optional[str], int, List[int]]:
        task = self._cur_task
        if task is None:
            txt = "BOGUS\nEND"
        else:
            fmt = select_task_patch_format(task.starter_files) if "_v22" in self._arm_name else None
            # Emit reference fix on round>=2 & specific lane (arm2 hits earlier via diversity)
            hit = (self._alpha > 0.0 and self._round == 2 and lane == 1) or (self._round == 2 and "_v22" in self._arm_name and lane == 0) or (self._round == 3 and lane == 0)
            if hit:
                parts = []
                if fmt == "search_replace":
                    for fname, content in sorted(task.reference_files.items()):
                        orig = task.starter_files[fname].rstrip()
                        parts.append(f"FILE {fname}\n<<<<<<< SEARCH\n{orig}\n=======\n{content.rstrip()}\n>>>>>>> REPLACE")
                else:
                    for fname, content in sorted(task.reference_files.items()):
                        parts.append(f"FULL_FILE {fname}\n{content.rstrip()}\n<<<<<<< END_FILE")
                txt = "\n".join(parts) + "\nEND"
            else:
                fname = sorted(task.starter_files.keys())[0]
                src = task.starter_files[fname]
                first_line = src.splitlines()[0]
                comment = f"// mock attempt r{self._round} l{lane}" if task.language == "c11" else f"# mock attempt r{self._round} l{lane}"
                if fmt == "full_file":
                    txt = f"FULL_FILE {fname}\n{comment}\n{src.rstrip()}\n<<<<<<< END_FILE\nEND"
                else:
                    txt = f"FILE {fname}\n<<<<<<< SEARCH\n{first_line}\n=======\n{comment}\n{first_line}\n>>>>>>> REPLACE\nEND"
        al = min(max_d, max(8, len(txt) // 6))
        ids = [100 + ((lane * 31 + k) % 500) for k in range(al)]
        return txt, "stop_seq", "\nEND", al, ids

    def generate_serial(self, max_tokens: int, temperature: float, seed: int) -> Dict[str, Any]:
        self._round += 1
        rem = (self._max_dec - self._phys) if self._max_dec > 0 else max_tokens
        cap = max(0, min(max_tokens, rem))
        if cap == 0:
            return {"ok": True, "cmd": "GENERATE", "answer_text": "", "tokens_generated": 0,
                    "finish": "budget_exhausted", "stop_seq": None, "ids": [], "pos": self._pos, "next_token": 7}
        txt, fin, sseq, al, ids = self._synth_patch(0, seed, cap)
        self._pos += al
        self._phys += al
        self._use += al
        self._eos += 1
        return {
            "ok": True, "cmd": "GENERATE", "answer_text": txt, "text": txt,
            "tokens_generated": al, "tokens": al, "finish": fin, "stop_seq": sseq,
            "ids": ids, "pos": self._pos, "next_token": 7,
        }

    def _emit_mock_chunk(self, cmd_name: str, chunk_steps: Optional[int]) -> Dict[str, Any]:
        ab = self._active_batch
        assert ab is not None
        B, D = ab["B"], ab["D"]
        prev_step = ab["step"]
        total_need = ab["total_steps"]
        target = total_need if (chunk_steps is None or chunk_steps <= 0) else min(total_need, prev_step + chunk_steps)
        if self._max_dec > 0:
            max_add = max(0, (self._max_dec - self._phys) // B)
            target = min(target, prev_step + max_add)
        d_steps = max(0, target - prev_step)
        ab["step"] = target
        d_phys = B * d_steps
        d_use = d_pad = 0
        lanes = []
        any_active = False
        for l, (txt, fin, sseq, al, ids) in enumerate(ab["raw"]):
            prev_al = min(al, prev_step)
            new_al = min(al, target)
            d_use += (new_al - prev_al)
            d_pad += max(0, d_steps - (new_al - prev_al))
            completed = (new_al >= al) or (target >= D) or (self._max_dec > 0 and self._phys + d_phys + B > self._max_dec)
            if not completed:
                any_active = True
            lfin = (fin if new_al >= al else ("length" if target >= D else "budget_exhausted")) if completed else "active"
            lanes.append({
                "lane": l, "accepted_length": new_al, "completed": completed,
                "finish": lfin, "finish_reason": lfin,
                "stop_seq": sseq if (completed and new_al >= al) else None,
                "text": txt if new_al >= al else txt[:new_al],
                "ids": ids[:new_al], "next_token": 7,
            })
        ab["phys"] += d_phys
        ab["use"] += d_use
        ab["pad"] += d_pad
        self._phys += d_phys
        self._use += d_use
        self._pad += d_pad
        self._eos += sum(1 for lr in lanes if lr["completed"]) if not any_active else 0
        return {
            "ok": True, "cmd": cmd_name, "batch_id": ab["batch_id"], "B": B, "D": D,
            "steps_executed": target, "delta_steps": d_steps, "cursor": target,
            "yielded": any_active, "budget_exhausted": (d_steps == 0 and target < total_need),
            "loop_retired_mask": 0, "lanes": lanes,
            "physical_decode_rows": ab["phys"], "useful_tokens": ab["use"], "padding_rows": ab["pad"],
            "delta_physical_decode_rows": d_phys, "delta_useful_tokens": d_use, "delta_padding_rows": d_pad,
            "eos_stop_rows": B, "added_kv_bytes": 0, "graph_resets": 0,
        }

    def generate_batch(
        self, batch_id: str, B: int, D: int, temps: List[float], seed: int,
        capture_rlog_step: Optional[int] = None,
        chunk_steps: Optional[int] = None,
        loop_retire: bool = False,
    ) -> Dict[str, Any]:
        self._round += 1
        self._batch_open = True
        self._saved_pos = self._pos
        lanes_raw = [self._synth_patch(l, seed, D) for l in range(B)]
        steps_need = max(x[3] for x in lanes_raw)
        self._active_batch = {
            "batch_id": batch_id, "B": B, "D": D, "raw": lanes_raw,
            "total_steps": steps_need, "step": 0, "phys": 0, "use": 0, "pad": 0,
        }
        resp = self._emit_mock_chunk("GENERATE_BATCH", chunk_steps)
        self._rlog_captured = (capture_rlog_step is not None and int(resp["steps_executed"]) > capture_rlog_step)
        if self._rlog_captured:
            self._last_rlog_batch_id = batch_id
            self._last_rlog_step = int(capture_rlog_step) if capture_rlog_step is not None else None
        return resp

    def continue_batch(
        self, batch_id: str, expected_step: int, chunk_steps: int, *, B: int, D: int,
        prev_phys: Optional[int] = None, prev_use: Optional[int] = None, prev_pad: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not self._active_batch or self._active_batch["batch_id"] != batch_id or self._active_batch["step"] != expected_step:
            raise RuntimeError(f"Mock CONTINUE_BATCH state/cursor mismatch: {batch_id} @ {expected_step}")
        return self._emit_mock_chunk("CONTINUE_BATCH", chunk_steps)

    def promote_lane(
        self, batch_id: str, lane: int, accepted_prefix: int,
        tx_id: Optional[str] = None, tx_dir: Optional[str] = None, tx_epoch: Optional[int] = None,
        expected_next_token: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._batch_open = False
        self._active_batch = None
        self._pos = self._saved_pos + accepted_prefix
        self._prom += accepted_prefix
        ntok = 7 if expected_next_token is None else expected_next_token
        return {"ok": True, "cmd": "PROMOTE_LANE", "batch_id": batch_id, "lane": lane,
                "accepted_prefix": accepted_prefix, "pos": self._pos, "next_token": ntok,
                "tx_verified": bool(tx_id), "copied_bytes": accepted_prefix * 64}

    def abort_batch(self, batch_id: str) -> Dict[str, Any]:
        self._batch_open = False
        self._active_batch = None
        self._pos = self._saved_pos
        self._rollbacks += 1
        return {"ok": True, "cmd": "ABORT_BATCH", "batch_id": batch_id, "pos": self._pos, "next_token": 7, "copied_bytes": 0}

    def stats(self) -> Dict[str, Any]:
        return {
            "ok": True, "cmd": "STATS", "pos": self._pos, "ctx_cap": CTX_CAP,
            "fold_global_kv": True, "transactional_mode": self._transactional,
            "physical_decode_rows": self._phys, "useful_tokens": self._use, "padding_rows": self._pad,
            "eos_stop_rows": self._eos, "promoted_rows": self._prom, "rejected_rows": self._rej,
            "meter_prefill": self._pref, "meter_decode": self._phys, "meter_rollbacks": self._rollbacks,
        }

    def close(self) -> None:
        pass


def _eval_lane_patch(
    task: CodeTask,
    base_files: Mapping[str, str],
    lane: int,
    text: str,
    finish: str,
    acc_len: int,
    tok_ids: List[int],
    next_token: int,
    *,
    allowed_format: Optional[str] = None,
) -> Dict[str, Any]:
    pr: PatchResult = parse_and_apply_patch(text, base_files, finish=finish, allowed_format=allowed_format)
    if not pr.ok:
        return {
            "lane": lane, "text": text, "finish": finish, "acc_len": acc_len,
            "ids": tok_ids, "next_token": next_token,
            "patch_ok": False, "error": pr.error, "workspace_cid": pr.workspace_cid,
        }
    vres = verify_candidate(task, pr.files, mode="public")
    return {
        "lane": lane, "text": text, "finish": finish, "acc_len": acc_len,
        "ids": tok_ids, "next_token": next_token,
        "patch_ok": True, "files": pr.files, "changed_files": pr.changed_files,
        "workspace_cid": pr.workspace_cid, "verify": vres,
    }


def run_task_arm(
    client: Any,
    task: CodeTask,
    task_index: int,
    arm: CodeArmConfig,
    campaign: str,
    base_seed: int,
    pool: ThreadPoolExecutor,
    *,
    run_id: str,
    budget_rows_override: Optional[int] = None,
    budget_sec_override: Optional[float] = None,
    chunk_reserves: Optional[Mapping[int, float]] = None,
) -> Dict[str, Any]:
    budget_rows = budget_rows_override if budget_rows_override is not None else (CAMPAIGN_T_ROWS if campaign == "T" else 10**9)
    budget_sec = budget_sec_override if budget_sec_override is not None else (CAMPAIGN_W_SEC if campaign == "W" else 1e9)
    task_patch_fmt: Optional[str] = select_task_patch_format(task.starter_files) if arm.compact_grammar else None

    t_start_ns = time.monotonic_ns()
    t_start = t_start_ns * 1e-9
    deadline_mono_ns = (t_start_ns + int(round(budget_sec * 1e9))) if campaign == "W" else 0
    client.reset(max_decode_tokens=(budget_rows if campaign == "T" else 0))
    init_stats = client.stats()
    ctx_cap_live = int(init_stats.get("ctx_cap", CTX_CAP))
    if arm.use_agency:
        client.set_agency_bank("hadamard", B=arm.B, alpha=arm.alpha, seed=DEFAULT_BANK_SEED)
    else:
        client.set_agency_bank("clear", B=arm.B, alpha=0.0, seed=DEFAULT_BANK_SEED)

    incumbent_files = dict(task.starter_files)
    starter_ver = verify_candidate(task, incumbent_files, mode="public")
    inc_ver = starter_ver
    start_passed = inc_ver.passed
    best_files, best_ver = dict(incumbent_files), inc_ver

    tx_coord: Optional[c7tx.C7OmegaTxCoordinator] = None
    tx_dir: Optional[Path] = None
    cur_tx_dir: Optional[Path] = None
    tx_seg = 0
    last_tx_commit_hex: Optional[str] = None
    world_epoch = 1
    world_cid = c7tx.cid_from_domain("c7_code.world", f"{task.task_id}|e1")
    if arm.use_durable_tx:
        tx_dir = TX_SCRATCH_ROOT / run_id / f"{arm.name}_{campaign}_{task.task_id}_{base_seed}"
        tx_dir.mkdir(parents=True, exist_ok=False)

    task_store: Optional[c7tx.C7EvidenceStore] = (
        c7tx.C7EvidenceStore(task.task_id, world_cid, world_epoch) if arm.use_c11_witness else None
    )
    evidence_ledger: List[Dict[str, Any]] = []
    neg_ledger: Optional[OmegaNegativeLedger] = OmegaNegativeLedger() if arm.use_ledger else None
    pareto_alt: Optional[Dict[str, Any]] = None
    visiting_alt = False
    stagnant_rounds = 0
    pareto_alt_revisits = 0
    loop_retirements = 0
    early_exit_public_passes = 0
    chunk_calls = 0

    def _chunk_reserve(width: int) -> float:
        if chunk_reserves and width in chunk_reserves:
            return float(chunk_reserves[width])
        if arm.chunk_reserve_sec > 0.0:
            if width <= 1:
                return min(arm.chunk_reserve_sec, 6.5)
            if width == 2:
                return min(arm.chunk_reserve_sec, 9.0)
            return arm.chunk_reserve_sec
        return 0.0

    def _rotate_store(reason: str, new_wcid: bytes, new_epoch: int) -> None:
        nonlocal task_store
        if task_store is None:
            return
        evidence_ledger.append({
            "epoch": task_store.world_epoch,
            "world_cid": task_store.world_cid.hex(),
            "store_cid": task_store.store_cid_hex(),
            "n_atoms": task_store.n_atoms,
            "n_claims": task_store.n_claims,
            "reason": reason,
        })
        task_store = c7tx.C7EvidenceStore(task.task_id, new_wcid, new_epoch)

    def _rebind_tx_coord(reason: str, root_pos: int, root_next_tok: int, files_snapshot: Mapping[str, str]) -> None:
        """Bind LlbOmegaTx coordinator exactly to the live GPU root_pos & next_token (Astra P0-03/P1-03)."""
        nonlocal tx_coord, cur_tx_dir, tx_seg, last_tx_commit_hex, world_epoch, world_cid
        if not arm.use_durable_tx or tx_dir is None:
            return
        if tx_coord is not None:
            last_tx_commit_hex = tx_coord.commit_cid.hex()
            tx_coord.close()
            tx_coord = None
            tx_seg += 1
        cur_tx_dir = tx_dir if tx_seg == 0 else (tx_dir / f"seg_{tx_seg}")
        new_work = cur_tx_dir / "work"
        new_work.mkdir(parents=True, exist_ok=True)
        for fname, content in sorted(files_snapshot.items()):
            p = new_work / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        if last_tx_commit_hex is not None:
            (new_work / "prev_segment_commit.txt").write_text(last_tx_commit_hex + "\n", encoding="utf-8")
        tx_coord = c7tx.C7OmegaTxCoordinator(
            new_work, cur_tx_dir / "meta", initial_pos=int(root_pos), initial_next_token=int(root_next_tok)
        )
        if arm.D > tx_coord.branch_token_cap:
            raise RuntimeError(
                f"Bridge branch_token_cap ({tx_coord.branch_token_cap}) < arm.D ({arm.D}); "
                "ensure V2.1/V2.2 headers are active (Astra P0-02/P1-03)"
            )
        world_epoch = tx_coord.world_epoch
        world_cid = tx_coord.world_cid
        _rotate_store(reason, world_cid, world_epoch)

    def _ingest_exec_err(lane: int) -> None:
        if task_store is None:
            return
        try:
            task_store.ingest_exec_error(lane)
        except c7tx.C7EvidenceCapacityError:
            _rotate_store("capacity_shard", world_cid, world_epoch)
            task_store.ingest_exec_error(lane)

    def _ingest_code_witness(ws_cid: str, req_id: int, lane: int, vr: VerifyResult) -> bytes:
        assert task_store is not None
        try:
            return task_store.build_and_ingest_code_witness(
                ws_cid, request_id=req_id, witness_id=lane,
                passed=vr.passed, total=vr.total, public_ok=vr.ok,
                is_c11=(task.language == "c11"), sanitizer_error=vr.sanitizer_error,
                timeout=vr.timeout, compile_error=vr.compile_error,
                wall_sec=vr.wall_sec, returncode=vr.returncode,
            )
        except c7tx.C7EvidenceCapacityError:
            _rotate_store("capacity_shard", world_cid, world_epoch)
            return task_store.build_and_ingest_code_witness(
                ws_cid, request_id=req_id, witness_id=lane,
                passed=vr.passed, total=vr.total, public_ok=vr.ok,
                is_c11=(task.language == "c11"), sanitizer_error=vr.sanitizer_error,
                timeout=vr.timeout, compile_error=vr.compile_error,
                wall_sec=vr.wall_sec, returncode=vr.returncode,
            )

    feedback: List[str] = []
    tx_commit_files: List[str] = []
    tx_commit_records: List[Dict[str, Any]] = []
    seen_trajs, seen_ws_cids, seen_failed_sigs = set(), set(), set()
    incumbent_history: List[Dict[str, Any]] = [{
        "round": 0, "passed": inc_ver.passed, "total": inc_ver.total,
        "workspace_cid": workspace_digest(incumbent_files),
        "files": dict(incumbent_files),
    }]
    attempts: List[Dict[str, Any]] = []

    phys_rows = useful_toks = pad_rows = prefill_toks = rounds = 0
    verified_improvements = tx_commits = witnesses_232b = 0
    patch_errors = compile_errors = sanitizer_errors = timeout_errors = 0
    repeated_failures = total_failures = repulsive_triggers = 0
    truncations = serial_empty_resets = 0
    discarded_post_deadline_rounds = discarded_post_deadline_rows = 0
    verify_wall_sec = tx_wall_sec = 0.0
    first_public_pass_rows: Optional[int] = None
    first_public_pass_sec: Optional[float] = None
    cur_pos = 0
    cur_next_tok = 0
    pending_feedback_turn: Optional[str] = None
    need_full_prefill = True

    try:
        while True:
            now_ns = time.monotonic_ns()
            if campaign == "W" and now_ns >= deadline_mono_ns:
                break
            rem_rows = budget_rows - phys_rows

            # Astra Pass 2 §1.2 adaptive width schedule: 4 -> 2 -> 2 -> ... (B=1 only on T remainder 1024..2047)
            if arm.adaptive_width:
                if rounds == 0:
                    cur_B = arm.B
                elif campaign == "T" and 1024 <= rem_rows < 2048:
                    cur_B = 1
                else:
                    cur_B = 2
            else:
                cur_B = arm.B

            if campaign == "T" and rem_rows < cur_B:
                break
            cur_D = min(arm.D, rem_rows // cur_B) if campaign == "T" else arm.D
            if campaign == "T" and arm.D >= 1024 and cur_D < min(arm.D, 1024):
                break
            if cur_D < 1:
                break

            # Campaign W round-start reserve guard (only for V2.2 chunked arms)
            if campaign == "W" and arm.chunk_steps > 0:
                rem_sec = (deadline_mono_ns - now_ns) * 1e-9
                if rem_sec <= _chunk_reserve(cur_B):
                    break

            rounds += 1
            # Astra Pass 2 §2.3 + Pre-A3 P1-2: strict task-level 1-revisit cap (`pareto_alt_revisits < 1`)
            if arm.use_ratchet and arm.use_pareto_alt:
                if visiting_alt:
                    visiting_alt = False
                    need_full_prefill = True
                elif stagnant_rounds >= 2 and pareto_alt_revisits < 1 and pareto_alt is not None:
                    pareto_alt["visited"] = True
                    visiting_alt = True
                    pareto_alt_revisits += 1
                    need_full_prefill = True

            if arm.use_ratchet:
                if visiting_alt and pareto_alt is not None:
                    base_files = dict(pareto_alt["files"])
                    base_ver = pareto_alt["ver"]
                else:
                    base_files = incumbent_files
                    base_ver = inc_ver
            else:
                base_files = dict(task.starter_files)
                base_ver = starter_ver
            base_ws_cid = workspace_digest(base_files)
            ledger_txt = neg_ledger.render(base_ver) if neg_ledger is not None else ""

            root_changed = False
            if need_full_prefill:
                fb_send = feedback if arm.use_cex_feedback else []
                ptxt = format_initial_prompt(
                    task, base_files, base_ver, fb_send,
                    patch_format=task_patch_fmt, ledger_text=ledger_txt,
                )
                pr_r = client.prefill(ptxt, reset=True)
                prefill_toks += int(pr_r["tokens"])
                cur_pos = int(pr_r["pos"])
                cur_next_tok = int(pr_r.get("next_token", 0))
                need_full_prefill = False
                pending_feedback_turn = None
                root_changed = True
            elif pending_feedback_turn is not None:
                ct = client.count_tokens(pending_feedback_turn, reset=False)
                if cur_pos + int(ct["tokens"]) + cur_B * cur_D <= ctx_cap_live:
                    pr_r = client.prefill(pending_feedback_turn, reset=False)
                    prefill_toks += int(pr_r["tokens"])
                    cur_pos = int(pr_r["pos"])
                    cur_next_tok = int(pr_r.get("next_token", 0))
                else:
                    fb_send = feedback if arm.use_cex_feedback else []
                    pr_r = client.prefill(
                        format_initial_prompt(
                            task, base_files, base_ver, fb_send,
                            patch_format=task_patch_fmt, ledger_text=ledger_txt,
                        ),
                        reset=True,
                    )
                    prefill_toks += int(pr_r["tokens"])
                    cur_pos = int(pr_r["pos"])
                    cur_next_tok = int(pr_r.get("next_token", 0))
                pending_feedback_turn = None
                root_changed = True
            elif cur_pos + cur_B * cur_D > ctx_cap_live:
                fb_send = feedback if arm.use_cex_feedback else []
                pr_r = client.prefill(
                    format_initial_prompt(
                        task, base_files, base_ver, fb_send,
                        patch_format=task_patch_fmt, ledger_text=ledger_txt,
                    ),
                    reset=True,
                )
                prefill_toks += int(pr_r["tokens"])
                cur_pos = int(pr_r["pos"])
                cur_next_tok = int(pr_r.get("next_token", 0))
                root_changed = True

            # Astra P1 geometry guard: enforce post-prefill ctx_cap headroom before generation!
            if cur_pos + cur_B * cur_D > ctx_cap_live:
                max_fit = (ctx_cap_live - cur_pos) // cur_B
                if max_fit < 1:
                    raise RuntimeError(
                        f"Post-prefill geometry overflow on {task.task_id}: cur_pos={cur_pos}, B={cur_B}, D={cur_D}, ctx_cap={ctx_cap_live}"
                    )
                cur_D = min(cur_D, max_fit)

            # Astra P0-03 & P1-03: strictly bind LlbOmegaTx coordinator to live GPU root_pos & check branch/history caps!
            if arm.use_durable_tx:
                need_rebind = (
                    tx_coord is None
                    or root_changed
                    or tx_coord.kv_len != cur_pos
                    or (tx_coord.kv_len + cur_D > tx_coord.history_token_cap)
                )
                if need_rebind:
                    _rebind_tx_coord("root_bind", cur_pos, cur_next_tok, base_files)
                assert tx_coord is not None
                if cur_D > tx_coord.branch_token_cap:
                    raise RuntimeError(f"cur_D ({cur_D}) > tx_coord.branch_token_cap ({tx_coord.branch_token_cap})")

            if campaign == "W":
                rem_after_prefill = (deadline_mono_ns - time.monotonic_ns()) * 1e-9
                if rem_after_prefill <= (0.0 if arm.chunk_steps <= 0 else _chunk_reserve(cur_B)):
                    break

            r_seed = (base_seed + task_index * 1009 + rounds * 37) & 0x7FFFFFFF
            bid = f"c7_{task_index}_{arm.name[:6]}_r{rounds}"
            cap_step: Optional[int] = min(CAPTURE_RLOG_STEP, cur_D - 1) if (arm.use_repulsive and cur_D > 1) else None

            round_phys = 0
            evals: List[Dict[str, Any]] = []
            if arm.serial_generate:
                gres = client.generate_serial(cur_D, arm.temperature, r_seed)
                gen_toks = _require_strict_int(gres.get("tokens_generated"), "GENERATE.tokens_generated")
                g_fin = str(gres["finish"])
                if gen_toks == 0:
                    if g_fin == "budget_exhausted" or serial_empty_resets >= 3:
                        break
                    serial_empty_resets += 1
                    need_full_prefill = True
                    continue
                round_phys = gen_toks
                phys_rows += gen_toks
                useful_toks += gen_toks
                cur_pos = _require_strict_int(gres.get("pos"), "GENERATE.pos")
                g_nxt = _require_strict_int(gres.get("next_token"), "GENERATE.next_token")
                cur_next_tok = g_nxt
                if campaign == "W" and time.monotonic_ns() > deadline_mono_ns:
                    discarded_post_deadline_rounds += 1
                    discarded_post_deadline_rows += round_phys
                    break
                t_ver0 = time.monotonic()
                evals = [_eval_lane_patch(
                    task, base_files, 0, str(gres.get("answer_text", "")), g_fin, gen_toks,
                    list(gres["ids"]), g_nxt, allowed_format=task_patch_fmt,
                )]
                verify_wall_sec += time.monotonic() - t_ver0
            elif arm.chunk_steps > 0:
                # V2.2 resumable 512-step chunked batch loop (Astra Pass 2 §2.2 + Pre-A3 P1-4/P1-5)
                batch = client.generate_batch(
                    bid, cur_B, cur_D, [arm.temperature] * cur_B, r_seed, cap_step,
                    chunk_steps=arm.chunk_steps, loop_retire=arm.loop_retire,
                )
                chunk_calls += 1
                d_phys = int(batch["delta_physical_decode_rows"])
                d_use = int(batch["delta_useful_tokens"])
                d_pad = int(batch["delta_padding_rows"])
                if int(batch["physical_decode_rows"]) == 0:
                    client.abort_batch(bid)
                    if batch.get("budget_exhausted") is True or serial_empty_resets >= 3:
                        break
                    serial_empty_resets += 1
                    need_full_prefill = True
                    continue
                round_phys += d_phys
                phys_rows += d_phys
                useful_toks += d_use
                pad_rows += d_pad

                verified_lanes: Dict[int, Dict[str, Any]] = {}
                early_public_pass_hit = False
                while True:
                    if campaign == "W" and time.monotonic_ns() > deadline_mono_ns:
                        break
                    newly_done = [
                        (int(lr["lane"]), str(lr.get("text", "")), str(lr["finish"]),
                         int(lr["accepted_length"]), list(lr["ids"]), int(lr["next_token"]))
                        for lr in batch["lanes"]
                        if lr["completed"] and int(lr["lane"]) not in verified_lanes
                    ]
                    if newly_done:
                        t_vchunk = time.monotonic()
                        futs = [
                            pool.submit(_eval_lane_patch, task, base_files, *li, allowed_format=task_patch_fmt)
                            for li in newly_done
                        ]
                        for ev in sorted((f.result() for f in futs), key=lambda x: int(x["lane"])):
                            verified_lanes[int(ev["lane"])] = ev
                        verify_wall_sec += time.monotonic() - t_vchunk
                        if any(ev["patch_ok"] and ev["verify"].ok for ev in verified_lanes.values()):
                            if batch.get("yielded") is True:
                                early_exit_public_passes += 1
                            early_public_pass_hit = True
                            break
                    if batch.get("yielded") is not True:
                        break
                    if campaign == "W" and (deadline_mono_ns - time.monotonic_ns()) * 1e-9 <= _chunk_reserve(cur_B):
                        break
                    batch = client.continue_batch(
                        bid,
                        expected_step=int(batch["cursor"]),
                        chunk_steps=arm.chunk_steps,
                        B=cur_B,
                        D=cur_D,
                        prev_phys=int(batch["physical_decode_rows"]),
                        prev_use=int(batch["useful_tokens"]),
                        prev_pad=int(batch["padding_rows"]),
                    )
                    chunk_calls += 1
                    d_phys = int(batch["delta_physical_decode_rows"])
                    d_use = int(batch["delta_useful_tokens"])
                    d_pad = int(batch["delta_padding_rows"])
                    round_phys += d_phys
                    phys_rows += d_phys
                    useful_toks += d_use
                    pad_rows += d_pad

                if campaign == "W" and time.monotonic_ns() > deadline_mono_ns:
                    discarded_post_deadline_rounds += 1
                    discarded_post_deadline_rows += round_phys
                    ab = client.abort_batch(bid)
                    cur_pos = int(ab["pos"])
                    cur_next_tok = int(ab.get("next_token", cur_next_tok))
                    break
                evals = [verified_lanes[k] for k in sorted(verified_lanes.keys())]
                _ = early_public_pass_hit
            else:
                batch = client.generate_batch(
                    bid, cur_B, cur_D, [arm.temperature] * cur_B, r_seed, cap_step,
                    loop_retire=arm.loop_retire,
                )
                round_phys = int(batch["physical_decode_rows"])
                if round_phys == 0:
                    client.abort_batch(bid)
                    break
                phys_rows += round_phys
                useful_toks += int(batch["useful_tokens"])
                pad_rows += int(batch["padding_rows"])
                lane_inputs = [
                    (int(lr["lane"]), str(lr.get("text", "")), str(lr["finish"]),
                     int(lr["accepted_length"]), list(lr["ids"]), int(lr["next_token"]))
                    for lr in batch["lanes"]
                ]
                if campaign == "W" and time.monotonic_ns() > deadline_mono_ns:
                    discarded_post_deadline_rounds += 1
                    discarded_post_deadline_rows += round_phys
                    ab = client.abort_batch(bid)
                    cur_pos = int(ab["pos"])
                    cur_next_tok = int(ab.get("next_token", cur_next_tok))
                    break
                t_ver0 = time.monotonic()
                futs = [
                    pool.submit(_eval_lane_patch, task, base_files, *li, allowed_format=task_patch_fmt)
                    for li in lane_inputs
                ]
                evals = sorted((f.result() for f in futs), key=lambda x: int(x["lane"]))
                verify_wall_sec += time.monotonic() - t_ver0

            best_round: Optional[Tuple[int, int, str, int, int, List[int], int, Dict[str, str], VerifyResult, Optional[bytes], int, str]] = None
            round_diag_msgs: List[str] = []
            first_repulsive_lane: Optional[int] = None
            base_lane_active = (cap_step is not None and any(ev["lane"] == 0 and ev["acc_len"] > cap_step for ev in evals))

            for ev in evals:
                lane = ev["lane"]
                req_id = rounds * 64 + lane + 1
                seen_trajs.add(ev["text"])
                if ev["finish"] == "length":
                    truncations += 1
                if ev["finish"] in ("loop_marker", "loop_repeat32"):
                    loop_retirements += 1

                if not ev["patch_ok"]:
                    patch_errors += 1
                    _ingest_exec_err(lane)
                    if neg_ledger is not None:
                        neg_ledger.record_rejected(base_ws_cid, ev["text"], ev["error"])
                    round_diag_msgs.append(f"Patch syntax error: {ev['error']}")
                    attempts.append({
                        "round": rounds, "req_id": req_id, "lane": lane, "cur_B": cur_B, "cur_D": cur_D,
                        "base_workspace_cid": base_ws_cid, "finish": ev["finish"],
                        "acc_len": ev["acc_len"], "ids": ev["ids"], "patch_ok": False,
                        "error": ev["error"], "phys_rows": phys_rows, "text": ev["text"],
                    })
                    continue

                vr: VerifyResult = ev["verify"]
                ws_cid: str = ev["workspace_cid"]
                seen_ws_cids.add(ws_cid)

                w232: Optional[bytes] = None
                if task_store is not None:
                    w232 = _ingest_code_witness(ws_cid, req_id, lane, vr)
                    witnesses_232b += 1

                if vr.compile_error:
                    compile_errors += 1
                if vr.sanitizer_error:
                    sanitizer_errors += 1
                if vr.timeout:
                    timeout_errors += 1

                if not vr.ok:
                    total_failures += 1
                    if vr.fail_signature in seen_failed_sigs:
                        repeated_failures += 1
                    else:
                        seen_failed_sigs.add(vr.fail_signature)
                    if neg_ledger is not None:
                        neg_ledger.record_applied_failure(ws_cid, vr)
                    round_diag_msgs.append(f"PASS {vr.passed}/{vr.total}: {vr.diagnostic}")
                    if (first_repulsive_lane is None and lane >= 1 and cap_step is not None
                            and ev["acc_len"] > cap_step and not vr.compile_error
                            and not vr.timeout and not vr.sanitizer_error
                            and vr.summary_found and vr.total > 0 and vr.passed < vr.total):
                        first_repulsive_lane = lane

                # Pre-A3 P1-3: exclude invalid execution results (compile/sanitizer/timeout/bad summary) from ratcheting!
                eligible_for_ratchet = (
                    not vr.compile_error and not vr.sanitizer_error and not vr.timeout and vr.summary_found
                )
                if eligible_for_ratchet:
                    cand_score = (1 if vr.ok else 0, vr.passed, -lane)
                    cand_tuple = (
                        cand_score[0], cand_score[1], ws_cid, lane, ev["acc_len"], ev["ids"],
                        ev["next_token"], ev["files"], vr, w232, req_id, ev["finish"],
                    )
                    if best_round is None or (cand_tuple[0], cand_tuple[1], -cand_tuple[3]) > (best_round[0], best_round[1], -best_round[3]):
                        best_round = cand_tuple

                attempts.append({
                    "round": rounds, "req_id": req_id, "lane": lane, "cur_B": cur_B, "cur_D": cur_D,
                    "base_workspace_cid": base_ws_cid, "finish": ev["finish"],
                    "acc_len": ev["acc_len"], "ids": ev["ids"], "patch_ok": True, "public_ok": vr.ok,
                    "passed": vr.passed, "total": vr.total, "passed_mask": vr.passed_mask,
                    "compile_error": vr.compile_error, "sanitizer_error": vr.sanitizer_error,
                    "timeout": vr.timeout, "workspace_cid": ws_cid, "phys_rows": phys_rows, "text": ev["text"],
                })

            t_tx0 = time.monotonic()
            solved_now = False
            tx_commit_hex: Optional[str] = None

            # Astra P0-06 + Pass 2 §2.5: never publish durable TX or credit improvements past W deadline!
            if campaign == "W" and time.monotonic_ns() > deadline_mono_ns:
                discarded_post_deadline_rounds += 1
                discarded_post_deadline_rows += round_phys
                if not arm.serial_generate:
                    ab = client.abort_batch(bid)
                    cur_pos = int(ab["pos"])
                    cur_next_tok = int(ab.get("next_token", cur_next_tok))
                tx_wall_sec += time.monotonic() - t_tx0
                break

            if best_round is not None:
                b_ok_i, b_passed, b_cid, w_lane, w_len, w_ids, w_nxt, b_files, b_vr, b_w232, b_req_id, b_fin = best_round
                if not arm.use_ratchet:
                    ab = client.abort_batch(bid)
                    cur_pos = int(ab["pos"])
                    cur_next_tok = int(ab.get("next_token", cur_next_tok))
                    commit_elapsed = (time.monotonic_ns() - t_start_ns) * 1e-9
                    if (b_vr.ok and not best_ver.ok) or (b_passed > best_ver.passed):
                        if campaign != "W" or time.monotonic_ns() <= deadline_mono_ns:
                            best_files, best_ver = dict(b_files), b_vr
                            verified_improvements += 1
                            incumbent_history.append({
                                "round": rounds, "passed": b_passed, "total": b_vr.total,
                                "public_ok": b_vr.ok, "workspace_cid": b_cid, "files": dict(b_files),
                            })
                            if b_vr.ok and first_public_pass_rows is None:
                                first_public_pass_rows = phys_rows
                                first_public_pass_sec = max(1e-6, round(commit_elapsed, 6))
                                solved_now = True
                elif (b_vr.ok and not inc_ver.ok) or (b_passed > inc_ver.passed):
                    tx_ws_s: Optional[str] = None
                    ep_commit: Optional[int] = None
                    tx_pub_ns = tx_fsync_ns = 0
                    tx_late = False
                    if tx_coord is not None and b_w232 is not None and len(w_ids) > 0:
                        try:
                            ep_new, wcid_new, ccid_new, _, tx_pub_ns, tx_fsync_ns, tx_late = tx_coord.commit_files_with_deadline(
                                problem_cid=task_store.problem_cid if task_store else c7tx.cid_from_domain("oecp2.c7_problem.v1", task.task_id),
                                worker=1, lane=w_lane, tok_ids=w_ids,
                                terminal_next_token=w_nxt, rng_counter=r_seed,
                                files=b_files,
                                manifest_json=json.dumps({"task": task.task_id, "round": rounds, "root_pos": cur_pos, "passed": b_passed, "total": b_vr.total}),
                                wire232=b_w232, expected_request_id=b_req_id,
                                deadline_mono_ns=deadline_mono_ns,
                            )
                        except c7tx.C7TxDeadlineExpired:
                            # Pre-link deadline rollback succeeded cleanly — zero late commit file exists!
                            discarded_post_deadline_rounds += 1
                            discarded_post_deadline_rows += round_phys
                            if not arm.serial_generate:
                                ab = client.abort_batch(bid)
                                cur_pos = int(ab["pos"])
                                cur_next_tok = int(ab.get("next_token", cur_next_tok))
                            tx_wall_sec += time.monotonic() - t_tx0
                            break
                        tx_commits += 1
                        tx_commit_hex = ccid_new.hex()
                        world_epoch, world_cid = ep_new, wcid_new
                        ep_commit = ep_new
                        if cur_tx_dir is not None:
                            tx_ws_s = str(cur_tx_dir)
                            cfile = cur_tx_dir / "meta" / "commits" / f"{ep_new:020d}.commit"
                            if cfile.is_file():
                                tx_commit_files.append(str(cfile))
                    else:
                        world_epoch += 1
                        world_cid = c7tx.cid_from_domain("c7_code.world", f"{task.task_id}|e{world_epoch}|{b_cid}")

                    prom_ack_ns = 0
                    if not arm.serial_generate:
                        pr_ack = client.promote_lane(
                            bid, w_lane, w_len,
                            tx_id=tx_commit_hex, tx_dir=tx_ws_s, tx_epoch=ep_commit,
                            expected_next_token=w_nxt,
                        )
                        prom_ack_ns = time.monotonic_ns()
                        cur_pos = int(pr_ack["pos"])
                        cur_next_tok = int(pr_ack.get("next_token", w_nxt))

                    if tx_commit_hex is not None:
                        tx_commit_records.append({
                            "epoch": ep_commit,
                            "commit_cid": tx_commit_hex,
                            "workspace_cid": b_cid,
                            "publish_mono_ns": tx_pub_ns,
                            "dir_fsync_mono_ns": tx_fsync_ns,
                            "promote_ack_mono_ns": prom_ack_ns,
                            "committed_after_deadline": tx_late,
                        })

                    commit_done_ns = prom_ack_ns if prom_ack_ns > 0 else (tx_fsync_ns if tx_fsync_ns > 0 else time.monotonic_ns())
                    post_commit_elapsed = (commit_done_ns - t_start_ns) * 1e-9
                    _rotate_store("epoch_advance", world_cid, world_epoch)
                    if campaign == "W" and (tx_late or commit_done_ns > deadline_mono_ns):
                        discarded_post_deadline_rounds += 1
                        discarded_post_deadline_rows += round_phys
                        tx_wall_sec += time.monotonic() - t_tx0
                        break
                    incumbent_files, inc_ver = dict(b_files), b_vr
                    stagnant_rounds = 0
                    visiting_alt = False
                    if pareto_alt is not None and inc_ver.passed_mask is not None:
                        am = pareto_alt["ver"].passed_mask
                        if am is None or (am & ~inc_ver.passed_mask) == 0 or (inc_ver.passed_mask & ~am) == 0:
                            pareto_alt = None
                    if (b_vr.ok and not best_ver.ok) or (b_passed > best_ver.passed):
                        best_files, best_ver = dict(b_files), b_vr
                    verified_improvements += 1
                    msg = f"Round {rounds}: ACCEPTED patch -> PASS {b_passed}/{b_vr.total}."
                    feedback.append(msg)
                    incumbent_history.append({
                        "round": rounds, "passed": b_passed, "total": b_vr.total,
                        "public_ok": b_vr.ok, "workspace_cid": b_cid,
                        "tx_commit_cid": tx_commit_hex, "files": dict(b_files),
                    })
                    if b_vr.ok:
                        if first_public_pass_rows is None:
                            first_public_pass_rows = phys_rows
                            first_public_pass_sec = max(1e-6, round(post_commit_elapsed, 6))
                        solved_now = True
                    else:
                        need_full_prefill = True
                else:
                    stagnant_rounds += 1
                    if not arm.serial_generate:
                        ab = client.abort_batch(bid)
                        cur_pos = int(ab["pos"])
                        cur_next_tok = int(ab.get("next_token", cur_next_tok))
                    if arm.use_repulsive and base_lane_active and first_repulsive_lane is not None:
                        pols = [-1] + list(range(1, cur_B))
                        client.set_agency_bank(
                            "repulsive", B=cur_B, fail_lane=first_repulsive_lane, base_lane=0,
                            policy_id=first_repulsive_lane, eta=4.0, max_abs=2.0,
                            lane_policies=pols, batch_id=bid, capture_rlog_step=cap_step,
                        )
                        repulsive_triggers += 1
                    msg = f"Round {rounds}: no improvement (best {b_passed}/{b_vr.total} vs cur {inc_ver.passed}/{inc_ver.total}). {round_diag_msgs[0] if round_diag_msgs else ''}"
                    feedback.append(msg)
                    if arm.use_ratchet and arm.use_cex_feedback:
                        pending_feedback_turn = format_feedback_turn(
                            task, inc_ver, msg, prev_ended_with_eog=False,
                            patch_format=task_patch_fmt,
                            ledger_text=(neg_ledger.render(inc_ver) if neg_ledger is not None else ""),
                        )
            else:
                stagnant_rounds += 1
                if not arm.serial_generate:
                    ab = client.abort_batch(bid)
                    cur_pos = int(ab["pos"])
                    cur_next_tok = int(ab.get("next_token", cur_next_tok))
                if arm.use_repulsive and base_lane_active and first_repulsive_lane is not None:
                    pols = [-1] + list(range(1, cur_B))
                    client.set_agency_bank(
                        "repulsive", B=cur_B, fail_lane=first_repulsive_lane, base_lane=0,
                        policy_id=first_repulsive_lane, eta=4.0, max_abs=2.0,
                        lane_policies=pols, batch_id=bid, capture_rlog_step=cap_step,
                    )
                    repulsive_triggers += 1
                msg = f"Round {rounds}: all patches rejected. {round_diag_msgs[0] if round_diag_msgs else ''}"
                feedback.append(msg)
                if arm.use_ratchet and arm.use_cex_feedback:
                    pending_feedback_turn = format_feedback_turn(
                        task, inc_ver, msg, prev_ended_with_eog=False,
                        patch_format=task_patch_fmt,
                        ledger_text=(neg_ledger.render(inc_ver) if neg_ledger is not None else ""),
                    )
            tx_wall_sec += time.monotonic() - t_tx0
            # Pre-A3 P1-2: rank Pareto-incomparable alternates AFTER new global incumbent is established!
            if arm.use_pareto_alt and pareto_alt_revisits < 1 and not solved_now:
                for ev in evals:
                    if ev["patch_ok"] and not ev["verify"].ok:
                        pareto_alt = _select_pareto_alternate(
                            inc_ver, pareto_alt, ev["files"], ev["verify"], ev["workspace_cid"],
                        )
            if solved_now:
                break
    finally:
        if tx_coord is not None:
            tx_coord.close()

    if task_store is not None:
        evidence_ledger.append({
            "epoch": task_store.world_epoch,
            "world_cid": task_store.world_cid.hex(),
            "store_cid": task_store.store_cid_hex(),
            "n_atoms": task_store.n_atoms,
            "n_claims": task_store.n_claims,
            "reason": "task_final",
        })

    wall_sec = round(max((time.monotonic_ns() - t_start_ns) * 1e-9, first_public_pass_sec or 0.0), 6)
    st_snap = client.stats()
    srv_phys = _require_strict_int(st_snap.get("physical_decode_rows"), "STATS.physical_decode_rows")
    srv_mdec = _require_strict_int(st_snap.get("meter_decode"), "STATS.meter_decode")
    srv_use = _require_strict_int(st_snap.get("useful_tokens"), "STATS.useful_tokens")
    srv_pad = _require_strict_int(st_snap.get("padding_rows"), "STATS.padding_rows")
    if srv_phys != phys_rows or srv_mdec != phys_rows or srv_use != useful_toks or srv_pad != pad_rows:
        raise RuntimeError(
            f"STATS meter reconciliation failed on {task.task_id}: "
            f"local=({phys_rows},{useful_toks},{pad_rows}) vs server=({srv_phys},{srv_mdec},{srv_use},{srv_pad})"
        )

    final_files = incumbent_files if arm.use_ratchet else best_files
    final_ver = inc_ver if arm.use_ratchet else best_ver
    progress_frac = (final_ver.passed - start_passed) / float(max(1, task.public_test_count - start_passed))
    return {
        "task_id": task.task_id,
        "domain": task.domain,
        "language": task.language,
        "is_canary": task.is_canary,
        "arm": arm.name,
        "campaign": campaign,
        "patch_format": task_patch_fmt or "both",
        "start_public_passed": start_passed,
        "final_public_passed": final_ver.passed,
        "public_total": task.public_test_count,
        "hidden_total": task.hidden_test_count,
        "public_ok": final_ver.ok,
        "hidden_ok": None,
        "hidden_passed": None,
        "hidden_gcc_o3_ok": None,
        "hidden_clang_asan_ok": None,
        "hidden_diagnostic": None,
        "solved": False,
        "progress_frac": round(max(0.0, progress_frac), 6),
        "final_workspace_cid": workspace_digest(final_files),
        "final_files": final_files,
        "physical_decode_rows": phys_rows,
        "useful_tokens": useful_toks,
        "padding_rows": pad_rows,
        "prefill_tokens": prefill_toks,
        "wall_sec": wall_sec,
        "task_deadline_mono_ns": deadline_mono_ns,
        "effective_chunk_reserves": {str(w): _chunk_reserve(w) for w in (1, 2, 4)} if arm.chunk_steps > 0 else {},
        "rounds": rounds,
        "chunk_calls": chunk_calls,
        "first_public_pass_rows": first_public_pass_rows,
        "first_public_pass_sec": first_public_pass_sec,
        "distinct_trajectories": len(seen_trajs),
        "distinct_workspaces": len(seen_ws_cids),
        "verified_improvements": verified_improvements,
        "repeated_failure_rate": round(repeated_failures / max(1, total_failures), 6),
        "witnesses_232b_accepted": witnesses_232b,
        "tx_commits": tx_commits,
        "tx_commit_files": tx_commit_files,
        "tx_commit_records": tx_commit_records,
        "patch_errors": patch_errors,
        "compile_errors": compile_errors,
        "sanitizer_errors": sanitizer_errors,
        "timeout_errors": timeout_errors,
        "truncations": truncations,
        "loop_retirements": loop_retirements,
        "early_exit_public_passes": early_exit_public_passes,
        "pareto_alt_revisits": pareto_alt_revisits,
        "ledger_duplicate_hits": (neg_ledger.duplicate_hits if neg_ledger is not None else 0),
        "repulsive_triggers": repulsive_triggers,
        "discarded_post_deadline_rounds": discarded_post_deadline_rounds,
        "discarded_post_deadline_rows": discarded_post_deadline_rows,
        "verify_wall_sec": round(verify_wall_sec, 6),
        "tx_wall_sec": round(tx_wall_sec, 6),
        "session_stats_reconcile": {
            "physical_decode_rows": srv_phys,
            "useful_tokens": srv_use,
            "padding_rows": srv_pad,
            "meter_decode": srv_mdec,
            "meter_prefill": st_snap.get("meter_prefill"),
            "meter_rollbacks": st_snap.get("meter_rollbacks"),
        },
        "task_c11_evidence_ledger": evidence_ledger,
        "incumbent_history_summary": [
            {k: v for k, v in h.items() if k != "files"} for h in incumbent_history
        ],
        "attempts": attempts,
    }


def apply_offline_hidden_grading(task_rows: List[Dict[str, Any]], tasks: Sequence[CodeTask]) -> None:
    """Phase 2 (strictly AFTER all GPU search completes): disjoint hidden verification."""
    by_id = {t.task_id: t for t in tasks}
    for row in task_rows:
        t = by_id[row["task_id"]]
        hv = verify_candidate(t, row["final_files"], mode="hidden")
        row["hidden_ok"] = hv.ok
        row["hidden_passed"] = hv.passed
        row["hidden_gcc_o3_ok"] = hv.gcc_o3_ok
        row["hidden_clang_asan_ok"] = hv.clang_asan_ok
        row["hidden_diagnostic"] = hv.diagnostic
        row["solved"] = bool(row["public_ok"] is True and hv.ok is True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C7-CODE Domain-Native Verifier Arena Runner")
    ap.add_argument("--arm", choices=sorted(ARM_CONFIGS.keys()), required=True)
    ap.add_argument("--campaign", choices=("T", "W"), default="T")
    ap.add_argument("--session-cmd", default=None)
    ap.add_argument("--mock-session", action="store_true")
    ap.add_argument("--canary", action="store_true", help="Run the 6-task diverse calibration canary (1 per domain)")
    ap.add_argument("--domains", default=None, help="Comma-separated domain filter")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--budget-rows", type=int, default=None)
    ap.add_argument("--budget-sec", type=float, default=None)
    ap.add_argument("--chunk-reserve-b1", type=float, default=None)
    ap.add_argument("--chunk-reserve-b2", type=float, default=None)
    ap.add_argument("--chunk-reserve-b4", type=float, default=None)
    ap.add_argument("--public-projection", default=None, help="Path to isolated public_tasks_projection.json")
    ap.add_argument("--prereg-sha256", default=None)
    ap.add_argument("--expected-session-sha256", default=None)
    ap.add_argument("--expected-bridge-sha256", default=None)
    ap.add_argument("--skip-hidden-grade", action="store_true")
    ap.add_argument("--grade-only", default=None, help="Offline Phase-2 hidden grading on an existing receipt JSON")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    so_sha = c7tx.c7_shared_lib_sha256()

    if args.grade_only:
        from tasks_all import build_all_tasks, hidden_suite_sha256
        all_tasks = build_all_tasks()
        msha = manifest_sha256(all_tasks)
        hsha = hidden_suite_sha256(all_tasks)
        obj = json.loads(Path(args.grade_only).read_text(encoding="utf-8"))
        if obj.get("manifest_sha256") != msha:
            raise RuntimeError(f"manifest_sha256 mismatch: {obj.get('manifest_sha256')} != {msha}")
        apply_offline_hidden_grading(obj["tasks"], all_tasks)
        obj["hidden_suite_sha256"] = hsha
        obj["solves"] = sum(1 for r in obj["tasks"] if r["solved"])
        obj["public_passes"] = sum(1 for r in obj["tasks"] if r["public_ok"])
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        return 0

    # Astra Pass 2 §2.4 (P0-07): Live search loads ONLY the isolated public JSON projection (zero private imports!)
    proj_path = Path(args.public_projection) if args.public_projection else PUBLIC_PROJECTION_PATH
    public_all = build_public_tasks(canary_only=False, projection_path=proj_path)
    proj_sha = hashlib.sha256(proj_path.read_bytes()).hexdigest()
    msha = manifest_sha256(public_all)
    tasks = list(build_public_tasks(canary_only=True, projection_path=proj_path)) if args.canary else list(public_all)
    if args.domains:
        wanted = {d.strip() for d in args.domains.split(",") if d.strip()}
        tasks = [t for t in tasks if t.domain in wanted]
    arm_cfg = ARM_CONFIGS[args.arm]
    if not args.mock_session and not args.session_cmd:
        raise ValueError("Must specify either --session-cmd or --mock-session")
    # Astra Pre-A3 P0-4: live V2.2 search MUST run in a separate process from offline hidden grading!
    if not args.mock_session and "_v22" in args.arm and not args.skip_hidden_grade:
        raise RuntimeError(
            f"Live V2.2 arm {args.arm!r} requires --skip-hidden-grade (grade separately offline via --grade-only)"
        )
    if not args.mock_session:
        leaked_mods = [m for m in ("tasks_c11", "tasks_py", "tasks_numbit", "tasks_multifile") if m in sys.modules]
        if leaked_mods:
            raise RuntimeError(f"Private task modules imported during live search: {leaked_mods}")

    session_bin_sha256: Optional[str] = None
    if args.session_cmd:
        import shlex
        parts = shlex.split(args.session_cmd)
        if parts and Path(parts[0]).is_file():
            session_bin_sha256 = hashlib.sha256(Path(parts[0]).read_bytes()).hexdigest()
    if args.expected_bridge_sha256 and so_sha != args.expected_bridge_sha256:
        raise RuntimeError(f"Bridge SHA-256 mismatch: got {so_sha} != expected {args.expected_bridge_sha256}")
    if args.expected_session_sha256 and session_bin_sha256 != args.expected_session_sha256:
        raise RuntimeError(f"Session binary SHA-256 mismatch: got {session_bin_sha256} != expected {args.expected_session_sha256}")

    reserves: Dict[int, float] = {}
    if args.chunk_reserve_b1 is not None:
        reserves[1] = args.chunk_reserve_b1
    if args.chunk_reserve_b2 is not None:
        reserves[2] = args.chunk_reserve_b2
    if args.chunk_reserve_b4 is not None:
        reserves[4] = args.chunk_reserve_b4

    run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}_{secrets.token_hex(4)}"
    t_warm0 = time.monotonic()
    exp_tx = arm_cfg.use_durable_tx if (not arm_cfg.serial_generate and arm_cfg.use_ratchet) else None
    if args.mock_session:
        from tasks_all import build_all_tasks
        client: Any = MockCodeSessionClient(
            arm_cfg.name, {t.task_id: t for t in build_all_tasks()}, transactional=bool(arm_cfg.use_durable_tx),
        )
    else:
        client = LiveSessionClient(args.session_cmd or "", expect_transactional=exp_tx)
    cold_start_sec = round(time.monotonic() - t_warm0, 6)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = [
                run_task_arm(
                    client, t, idx, arm_cfg, args.campaign, args.seed, pool,
                    run_id=run_id, budget_rows_override=args.budget_rows, budget_sec_override=args.budget_sec,
                    chunk_reserves=(reserves or None),
                )
                for idx, t in enumerate(tasks)
            ]
    finally:
        client.close()

    hsha: Optional[str] = None
    if not args.skip_hidden_grade:
        from tasks_all import build_all_tasks, hidden_suite_sha256
        full_tasks = build_all_tasks()
        hsha = hidden_suite_sha256(full_tasks)
        apply_offline_hidden_grading(rows, full_tasks)

    out_obj = {
        "schema": "c7_code_arena_run.v1",
        "run_id": run_id,
        "mock_dry_run_only": bool(args.mock_session),
        "CANARY_CALIBRATION_6TASK": bool(args.canary),
        "prereg_sha256": args.prereg_sha256,
        "manifest_sha256": msha,
        "public_projection_sha256": proj_sha,
        "hidden_suite_sha256": hsha,
        "c7_tx_so_sha256": so_sha,
        "session_cmd": args.session_cmd,
        "session_bin_sha256": session_bin_sha256,
        "arm_config": {
            "name": arm_cfg.name, "B": arm_cfg.B, "D": arm_cfg.D,
            "temperature": arm_cfg.temperature, "serial_generate": arm_cfg.serial_generate,
            "use_ratchet": arm_cfg.use_ratchet, "use_agency": arm_cfg.use_agency,
            "use_repulsive": arm_cfg.use_repulsive, "use_c11_witness": arm_cfg.use_c11_witness,
            "use_durable_tx": arm_cfg.use_durable_tx, "alpha": arm_cfg.alpha,
            "compact_grammar": arm_cfg.compact_grammar, "chunk_steps": arm_cfg.chunk_steps,
            "loop_retire": arm_cfg.loop_retire, "adaptive_width": arm_cfg.adaptive_width,
            "use_ledger": arm_cfg.use_ledger, "use_pareto_alt": arm_cfg.use_pareto_alt,
        },
        "budget_rows": (args.budget_rows if args.budget_rows is not None else (CAMPAIGN_T_ROWS if args.campaign == "T" else None)),
        "budget_sec": (args.budget_sec if args.budget_sec is not None else (CAMPAIGN_W_SEC if args.campaign == "W" else None)),
        "cold_start_sec": cold_start_sec,
        "arm": args.arm,
        "campaign": args.campaign,
        "seed": args.seed,
        "n_tasks": len(rows),
        "public_passes": sum(1 for r in rows if r["public_ok"]),
        "solves": sum(1 for r in rows if r["solved"]),
        "mean_progress_frac": round(sum(r["progress_frac"] for r in rows) / max(1, len(rows)), 6),
        "tasks": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
