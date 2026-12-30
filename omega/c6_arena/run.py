"""C6-ARENA 3-arm + 6-ablation comparator-network optimization runner (Astra R2 hardened).

Implements frozen 2026-12-26-c6-power-arena.md & Astra Round 2 §§4–5:
  - One persistent warmed `--ctx 12288 --fold` session across tasks (`RESET` per task).
  - Exact C `gemma4_minsky_session.c` JSONL wire parity: `RESET`, `COUNT_TOKENS`,
    `PREFILL`, serial `GENERATE` (Arm 0), `SET_AGENCY_BANK` (hadamard/clear/repulsive),
    `GENERATE_BATCH` (exact `physical_decode_rows`, `finish=="stop_seq"`, `capture_rlog_step`),
    `PROMOTE_LANE`, `ABORT_BATCH`, `STATS`, `QUIT`.
  - 8-worker parallel Knuth 0-1 verification, C11 `232 B` network witnesses with
    `expected_request_id` binding, persistent task-scoped counterexample memory,
    real durable `LlbOmegaTx`/`WorldSTM` 2PC commit (`use_durable_tx=True`, isolated
    by `a2_t`), and strict post-search hidden C11 `gcc -O3` + `clang-21` ASan/UBSan grading.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
W3_DIR = THIS_DIR.parent / "w3_proof_witnesses"
for _p in (str(THIS_DIR), str(W3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c11_evidence_bridge as c11br
from export_c11 import (
    PINNED_HIDDEN_SUITE_SHA256,
    emit_canonical_c11,
    grade_candidate_hidden_c11,
    hidden_suite_sha256,
)
from network_oracle import OracleResult, parse_and_apply_proposal, verify_network
from tasks import (
    CANONICAL_MANIFEST_SHA256,
    PINNED_C11_SO_SHA256,
    PREREG_SHA256,
    ArenaTask,
    Comparator,
    build_dev_smoke_tasks,
    build_frozen_tasks,
    build_mini_canary_tasks,
    decode_network_hex,
    encode_network_hex,
    manifest_sha256,
)

DEFAULT_SEED = 20261016
DEFAULT_BANK_SEED = 0x51600128
CTX_CAP = 12288
CAMPAIGN_T_ROWS = 4096
CAMPAIGN_W_SEC = 24.0
CAPTURE_RLOG_STEP = 4
VALID_FINISHES = frozenset({
    "stop", "stop_seq", "length", "budget_exhausted", "cancelled", "ctx_limit",
    "active", "loop_marker", "loop_repeat32",
})
TX_SCRATCH_ROOT = Path("/tmp/minsky-omega-build/c6-arena/tx")


def _require_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise RuntimeError(f"Wire field '{name}' must be a strict int (got {val!r})")
    return val


@dataclass(frozen=True)
class ArmConfig:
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


ARM_CONFIGS: Dict[str, ArmConfig] = {
    # Amendment A2 (2026-12-27T01:02:00Z): uniform D=256 horizon (B*D=1024 <= SWA slack, 0 B added KV)
    "arm0_flat":  ArmConfig("arm0_flat",  1, 256, 0.7, True,  True,  False, False, True,  False, False, 0.0),
    "arm1_bon":   ArmConfig("arm1_bon",   4, 256, 0.7, False, False, False, False, False, False, False, 0.0),
    "arm2_omega": ArmConfig("arm2_omega", 4, 256, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    "a2_r":       ArmConfig("a2_r",       4, 256, 0.7, False, True,  False, False, True,  True,  True,  0.0),
    "a2_h":       ArmConfig("a2_h",       4, 256, 0.7, False, True,  True,  False, True,  True,  True,  0.35),
    "a2_g":       ArmConfig("a2_g",       4, 256, 0.0, False, True,  True,  True,  True,  True,  True,  0.35),
    "a2_e":       ArmConfig("a2_e",       4, 256, 0.7, False, True,  True,  True,  False, True,  True,  0.35),
    "a2_t":       ArmConfig("a2_t",       4, 256, 0.7, False, True,  True,  True,  True,  True,  False, 0.35),
    "a2_b8":      ArmConfig("a2_b8",      8, 128, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
    "a2_b4":      ArmConfig("a2_b4",      4, 256, 0.7, False, True,  True,  True,  True,  True,  True,  0.35),
}


def format_gemma4_initial_prompt(task: ArenaTask, cur_net: Tuple[Comparator, ...], feedback: Sequence[str]) -> str:
    ranks_s = ",".join(str(r) for r in task.ranks)
    fb_block = "\n".join(feedback[-4:]) if feedback else "None yet."
    max_hex = format(task.width - 1, "x")
    body = (
        f"Optimize a {task.width}-wire comparator network for '{task.family}' "
        f"(ascending output ranks: {ranks_s}).\n"
        f"Current verified network ({len(cur_net)} comps, 0-indexed 0..{len(cur_net) - 1}, target <= {task.target_cost}):\n"
        f"{encode_network_hex(cur_net)}\n"
        f"Recent feedback:\n{fb_block}\n"
        "Output ONLY <=8 edit commands then END on the final line (NO prose, NO markdown fences).\n"
        f"Syntax: each comparator is two lowercase hex wires ij (0 <= i < j <= {max_hex}); "
        "a b are 0-based comparator slice indices [a, b).\n"
        "Commands: DELETE a b | REPLACE a b <hex> | INSERT pos <hex> | FULL <hex>\n"
        "Example reply:\n"
        "DELETE 0 2\n"
        "REPLACE 4 6 0213\n"
        "END"
    )
    return f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def format_gemma4_feedback_turn(cur_net: Tuple[Comparator, ...], target_cost: int, msg: str) -> str:
    body = (
        f"Update: {msg}\n"
        f"Current verified network ({len(cur_net)} comps, 0-indexed 0..{len(cur_net) - 1}, target <= {target_cost}):\n"
        f"{encode_network_hex(cur_net)}\n"
        "Output ONLY <=8 edit commands (DELETE a b | REPLACE a b <hex> | INSERT pos <hex> | FULL <hex>) "
        "followed by END on the final line. No prose, no markdown fences."
    )
    return f"<turn|>\n<|turn>user\n{body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


class LiveSessionClient:
    """Strict Astra §5 JSONL client matching tests/gemma4_minsky_session.c."""

    def __init__(self, cmd: str, *, expect_transactional: Optional[bool] = None) -> None:
        self.expected_transactional_mode: Optional[bool] = (
            None if expect_transactional is None else bool(expect_transactional)
        )
        self._proc = subprocess.Popen(
            cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        # Warm / verify liveness and exact ctx/fold/transactional/meter contract before any scored timer starts
        try:
            self.stats()
        except Exception:
            self.close()
            raise

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        cmd = str(payload["cmd"])
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Session closed during {cmd}: {err[:300]}")
        resp = json.loads(line)
        if resp.get("ok") is not True or str(resp.get("cmd", "")).upper() != cmd.upper():
            raise RuntimeError(f"Session {cmd} failed: {resp}")
        return resp

    def reset(self, max_decode_tokens: int = 0) -> Dict[str, Any]:
        req: Dict[str, Any] = {"cmd": "RESET"}
        if max_decode_tokens > 0:
            req["max_decode_tokens"] = int(max_decode_tokens)
        return self._rpc(req)

    def count_tokens(self, text: str, reset: bool = False) -> Dict[str, Any]:
        r = self._rpc({
            "cmd": "COUNT_TOKENS", "text": text,
            "reset": bool(reset), "parse_special": True, "add_bos": False,
        })
        if _require_strict_int(r.get("tokens"), "COUNT_TOKENS.tokens") < 0:
            raise RuntimeError(f"COUNT_TOKENS negative tokens: {r}")
        return r

    def prefill(self, text: str, reset: bool = False) -> Dict[str, Any]:
        r = self._rpc({
            "cmd": "PREFILL", "text": text,
            "reset": bool(reset), "parse_special": True, "add_bos": False,
        })
        if (_require_strict_int(r.get("tokens"), "PREFILL.tokens") < 0
                or _require_strict_int(r.get("pos"), "PREFILL.pos") < 0):
            raise RuntimeError(f"PREFILL invalid tokens/pos: {r}")
        return r

    def generate_serial(self, max_tokens: int, temperature: float, seed: int) -> Dict[str, Any]:
        r = self._rpc({
            "cmd": "GENERATE", "max_tokens": int(max_tokens), "think": False,
            "temperature": float(temperature), "seed": int(seed),
            "stop_seqs": ["\nEND"], "return_ids": True,
        })
        fin = str(r.get("finish", ""))
        if fin not in VALID_FINISHES:
            raise RuntimeError(f"GENERATE invalid finish={fin!r}: {r}")
        gen_toks = _require_strict_int(r.get("tokens_generated"), "GENERATE.tokens_generated")
        if gen_toks < 0 or gen_toks > max_tokens:
            raise RuntimeError(f"GENERATE tokens_generated={gen_toks} out of [0,{max_tokens}]: {r}")
        if "tokens" in r and _require_strict_int(r.get("tokens"), "GENERATE.tokens") != gen_toks:
            raise RuntimeError(f"GENERATE tokens != tokens_generated: {r}")
        if _require_strict_int(r.get("pos"), "GENERATE.pos") < 0:
            raise RuntimeError(f"GENERATE negative pos: {r}")
        _require_strict_int(r.get("next_token"), "GENERATE.next_token")
        ids_v = r.get("ids")
        if not isinstance(ids_v, list) or len(ids_v) != gen_toks:
            raise RuntimeError(f"GENERATE missing/mismatched ids array: {r}")
        for tok in ids_v:
            _require_strict_int(tok, "GENERATE.ids[]")
        return r

    def set_agency_bank(
        self, mode: str, B: int = 8, alpha: float = 0.35, seed: int = DEFAULT_BANK_SEED,
        fail_lane: int = 1, base_lane: int = 0, policy_id: int = 1,
        eta: float = 4.0, max_abs: float = 2.0, lane_policies: Optional[List[int]] = None,
        batch_id: Optional[str] = None, capture_rlog_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {"cmd": "SET_AGENCY_BANK", "mode": mode, "B": int(B), "alpha": float(alpha), "seed": int(seed)}
        if mode == "repulsive":
            req.update({"fail_lane": int(fail_lane), "base_lane": int(base_lane),
                        "policy_id": int(policy_id), "eta": float(eta), "max_abs": float(max_abs)})
            if batch_id is not None:
                req["batch_id"] = batch_id
            if capture_rlog_step is not None:
                req["capture_rlog_step"] = int(capture_rlog_step)
        if lane_policies is not None:
            req["lane_policies"] = lane_policies
        return self._rpc(req)

    def _validate_batch_response(
        self, r: Dict[str, Any], cmd_label: str, batch_id: str, B: int, D: int,
        *,
        prev_steps: Optional[int] = None,
        require_chunked_fields: bool = False,
        requested_chunk_steps: Optional[int] = None,
        prev_phys: Optional[int] = None,
        prev_use: Optional[int] = None,
        prev_pad: Optional[int] = None,
    ) -> Dict[str, Any]:
        if r.get("batch_id") != batch_id:
            raise RuntimeError(f"{cmd_label} batch_id mismatch: {r.get('batch_id')} != {batch_id}")
        steps = _require_strict_int(r.get("steps_executed"), "steps_executed")
        if steps < 0 or steps > D:
            raise RuntimeError(f"{cmd_label} steps_executed={steps} exceeds requested D={D}: {r}")
        if prev_steps is not None and steps < prev_steps:
            raise RuntimeError(f"{cmd_label} cursor regressed: {steps} < {prev_steps}: {r}")
        phys = _require_strict_int(r.get("physical_decode_rows"), "physical_decode_rows")
        use = _require_strict_int(r.get("useful_tokens"), "useful_tokens")
        pad = _require_strict_int(r.get("padding_rows"), "padding_rows")
        if phys < 0 or use < 0 or pad < 0 or phys != use + pad or phys != B * steps:
            raise RuntimeError(f"{cmd_label} inconsistent accounting: {r}")

        if require_chunked_fields:
            for req_k in (
                "yielded", "cursor", "delta_steps",
                "delta_physical_decode_rows", "delta_useful_tokens", "delta_padding_rows",
            ):
                if req_k not in r:
                    raise RuntimeError(f"{cmd_label} missing required V2.2 resumable field {req_k!r}: {r}")

        if "yielded" in r and not isinstance(r.get("yielded"), bool):
            raise RuntimeError(f"{cmd_label} yielded must be bool: {r}")
        if r.get("yielded") is True and steps >= D:
            raise RuntimeError(f"{cmd_label} yielded response already reached D={D}: {r}")
        if "delta_steps" in r:
            d_steps = _require_strict_int(r.get("delta_steps"), "delta_steps")
            d_phys = _require_strict_int(r.get("delta_physical_decode_rows"), "delta_physical_decode_rows")
            d_use = _require_strict_int(r.get("delta_useful_tokens"), "delta_useful_tokens")
            d_pad = _require_strict_int(r.get("delta_padding_rows"), "delta_padding_rows")
            if d_steps < 0 or d_phys < 0 or d_use < 0 or d_pad < 0:
                raise RuntimeError(f"{cmd_label} negative delta accounting: {r}")
            if r.get("yielded") is True and d_steps == 0:
                raise RuntimeError(f"{cmd_label} yielded response made zero forward progress (delta_steps=0): {r}")
            if d_phys != d_use + d_pad or d_phys != B * d_steps:
                raise RuntimeError(f"{cmd_label} inconsistent delta accounting: {r}")
            if requested_chunk_steps is not None and d_steps > requested_chunk_steps:
                raise RuntimeError(f"{cmd_label} delta_steps={d_steps} exceeds requested chunk_steps={requested_chunk_steps}: {r}")
            if prev_steps is not None and prev_steps + d_steps != steps:
                raise RuntimeError(f"{cmd_label} prev_steps+delta_steps != steps_executed: {r}")
            if prev_phys is not None and prev_phys + d_phys != phys:
                raise RuntimeError(f"{cmd_label} prev_phys+delta_phys != phys: {r}")
            if prev_use is not None and prev_use + d_use != use:
                raise RuntimeError(f"{cmd_label} prev_use+delta_use != use: {r}")
            if prev_pad is not None and prev_pad + d_pad != pad:
                raise RuntimeError(f"{cmd_label} prev_pad+delta_pad != pad: {r}")
        if "cursor" in r and _require_strict_int(r.get("cursor"), "cursor") != steps:
            raise RuntimeError(f"{cmd_label} cursor != steps_executed: {r}")
        if "loop_retired_mask" in r and _require_strict_int(r.get("loop_retired_mask"), "loop_retired_mask") < 0:
            raise RuntimeError(f"{cmd_label} invalid loop_retired_mask: {r}")

        lanes = r.get("lanes")
        if not isinstance(lanes, list) or len(lanes) != B:
            raise RuntimeError(f"{cmd_label} lane count mismatch: {r}")
        seen_lanes = set()
        sum_acc = 0
        any_active = False
        for lrec in lanes:
            if not isinstance(lrec, dict):
                raise RuntimeError(f"{cmd_label} invalid lane record: {lrec}")
            lidx = _require_strict_int(lrec.get("lane"), "lane")
            if lidx < 0 or lidx >= B or lidx in seen_lanes:
                raise RuntimeError(f"{cmd_label} duplicate/invalid lane index {lidx}: {r}")
            seen_lanes.add(lidx)
            fin = str(lrec.get("finish", ""))
            if fin not in VALID_FINISHES:
                raise RuntimeError(f"{cmd_label} invalid lane finish: {lrec}")
            if fin == "active":
                any_active = True
            if require_chunked_fields and "completed" not in lrec:
                raise RuntimeError(f"{cmd_label} lane missing required V2.2 'completed' field: {lrec}")
            if "completed" in lrec:
                if not isinstance(lrec.get("completed"), bool):
                    raise RuntimeError(f"{cmd_label} lane completed must be bool: {lrec}")
                if lrec["completed"] == (fin == "active"):
                    raise RuntimeError(f"{cmd_label} lane completed/finish mismatch: {lrec}")
            alen = _require_strict_int(lrec.get("accepted_length"), "accepted_length")
            if alen < 0 or alen > steps:
                raise RuntimeError(f"{cmd_label} accepted_length={alen} out of [0,{steps}]: {lrec}")
            sum_acc += alen
            ids_v = lrec.get("ids")
            if not isinstance(ids_v, list) or len(ids_v) != alen:
                raise RuntimeError(f"{cmd_label} missing/mismatched ids array: {lrec}")
            for tok in ids_v:
                _require_strict_int(tok, "ids[]")
            _require_strict_int(lrec.get("next_token"), "next_token")
        if sum_acc != use:
            raise RuntimeError(f"{cmd_label} sum(accepted_length)={sum_acc} != useful_tokens={use}: {r}")
        if r.get("yielded") is True and not any_active:
            raise RuntimeError(f"{cmd_label} yielded=True with no active lanes: {r}")
        if r.get("yielded") is False and any_active:
            raise RuntimeError(f"{cmd_label} yielded=False while active lanes remain: {r}")
        r["lanes"] = sorted(lanes, key=lambda x: int(x["lane"]))
        return r

    def generate_batch(
        self, batch_id: str, B: int, D: int, temps: List[float], seed: int,
        capture_rlog_step: Optional[int] = None,
        chunk_steps: Optional[int] = None,
        loop_retire: bool = False,
    ) -> Dict[str, Any]:
        if not batch_id or len(batch_id) >= 64:
            raise ValueError(f"batch_id must be 1..63 chars, got {batch_id!r}")
        req: Dict[str, Any] = {
            "cmd": "GENERATE_BATCH", "batch_id": batch_id, "B": int(B), "D": int(D),
            "temperature": temps, "seed": int(seed), "stop_seqs": ["\nEND"], "return_ids": True,
        }
        if capture_rlog_step is not None:
            req["capture_rlog_step"] = int(capture_rlog_step)
        if chunk_steps is not None:
            req["chunk_steps"] = int(chunk_steps)
        if loop_retire:
            req["loop_retire"] = True
        r = self._rpc(req)
        return self._validate_batch_response(
            r, "GENERATE_BATCH", batch_id, B, D,
            require_chunked_fields=(chunk_steps is not None),
            requested_chunk_steps=chunk_steps,
            prev_steps=(0 if chunk_steps is not None else None),
            prev_phys=(0 if chunk_steps is not None else None),
            prev_use=(0 if chunk_steps is not None else None),
            prev_pad=(0 if chunk_steps is not None else None),
        )

    def continue_batch(
        self, batch_id: str, expected_step: int, chunk_steps: int, *, B: int, D: int,
        prev_phys: Optional[int] = None, prev_use: Optional[int] = None, prev_pad: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not batch_id or len(batch_id) >= 64:
            raise ValueError(f"batch_id must be 1..63 chars, got {batch_id!r}")
        req: Dict[str, Any] = {
            "cmd": "CONTINUE_BATCH", "batch_id": batch_id,
            "expected_step": int(expected_step), "chunk_steps": int(chunk_steps),
        }
        r = self._rpc(req)
        return self._validate_batch_response(
            r, "CONTINUE_BATCH", batch_id, B, D,
            prev_steps=expected_step,
            require_chunked_fields=True,
            requested_chunk_steps=chunk_steps,
            prev_phys=prev_phys, prev_use=prev_use, prev_pad=prev_pad,
        )

    def promote_lane(
        self, batch_id: str, lane: int, accepted_prefix: int,
        tx_id: Optional[str] = None, tx_dir: Optional[str] = None, tx_epoch: Optional[int] = None,
        expected_next_token: Optional[int] = None,
    ) -> Dict[str, Any]:
        req: Dict[str, Any] = {
            "cmd": "PROMOTE_LANE", "batch_id": batch_id,
            "lane": int(lane), "accepted_prefix": int(accepted_prefix),
        }
        if tx_id is not None:
            req["tx_id"] = tx_id
        if tx_dir is not None:
            req["tx_dir"] = tx_dir
        if tx_epoch is not None:
            req["tx_epoch"] = int(tx_epoch)
        r = self._rpc(req)
        if (r.get("batch_id") != batch_id
                or _require_strict_int(r.get("lane"), "lane") != lane
                or _require_strict_int(r.get("accepted_prefix"), "accepted_prefix") != accepted_prefix
                or _require_strict_int(r.get("pos"), "pos") < 0):
            raise RuntimeError(f"PROMOTE_LANE ack mismatch (exp prefix={accepted_prefix}): {r}")
        if tx_id is not None and r.get("tx_verified") is not True:
            raise RuntimeError(f"Transactional PROMOTE_LANE missing tx_verified=True: {r}")
        if expected_next_token is not None:
            ack_nxt = _require_strict_int(r.get("next_token"), "next_token")
            if ack_nxt != expected_next_token:
                raise RuntimeError(f"PROMOTE_LANE next_token={ack_nxt} != expected {expected_next_token}: {r}")
        return r

    def abort_batch(self, batch_id: str) -> Dict[str, Any]:
        r = self._rpc({"cmd": "ABORT_BATCH", "batch_id": batch_id})
        if r.get("batch_id") != batch_id:
            raise RuntimeError(f"ABORT_BATCH ack mismatch: {r}")
        return r

    def stats(self) -> Dict[str, Any]:
        st = self._rpc({"cmd": "STATS"})
        if _require_strict_int(st.get("ctx_cap"), "STATS.ctx_cap") < CTX_CAP:
            raise RuntimeError(f"Session ctx_cap={st.get('ctx_cap')} < required {CTX_CAP}")
        if st.get("fold_global_kv") is not True:
            raise RuntimeError(f"Session STATS must explicitly report fold_global_kv=True: {st}")
        tmode = st.get("transactional_mode")
        if not isinstance(tmode, bool):
            raise RuntimeError(f"Session STATS must explicitly report bool transactional_mode: {st}")
        if self.expected_transactional_mode is not None and tmode is not self.expected_transactional_mode:
            raise RuntimeError(
                f"Session transactional_mode={tmode} != expected {self.expected_transactional_mode}"
            )
        s_phys = _require_strict_int(st.get("physical_decode_rows"), "STATS.physical_decode_rows")
        s_mdec = _require_strict_int(st.get("meter_decode"), "STATS.meter_decode")
        s_use = _require_strict_int(st.get("useful_tokens"), "STATS.useful_tokens")
        s_pad = _require_strict_int(st.get("padding_rows"), "STATS.padding_rows")
        if s_phys < 0 or s_mdec < 0 or s_use < 0 or s_pad < 0 or s_phys != s_use + s_pad:
            raise RuntimeError(f"Session STATS negative/inconsistent decode meters: {st}")
        return st

    def close(self) -> None:
        try:
            self._rpc({"cmd": "QUIT"})
        except Exception:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        finally:
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass


class MockSessionClient:
    """Deterministic zero-GPU CI mock speaking the EXACT C gemma4_minsky_session.c schema."""

    is_mock = True

    def __init__(self, arm_name: str, *, transactional: bool = False) -> None:
        self._arm_name = arm_name
        self._transactional = transactional
        self._cur_net: Tuple[Comparator, ...] = ()
        self._pos = 0
        self._alpha = 0.0
        self._lane_policies = [-1] * 8
        self._round = 0
        self._max_dec = 0
        self._phys = self._use = self._pad = self._eos = self._prom = self._rej = 0
        self._pref = self._rollbacks = 0
        self._batch_open = False
        self._batch_id = ""
        self._saved_pos = 0
        self._rlog_captured = False
        self._last_rlog_batch_id = ""
        self._last_rlog_step: Optional[int] = None

    def reset(self, max_decode_tokens: int = 0) -> Dict[str, Any]:
        self._pos = 0
        self._round = 0
        self._max_dec = max_decode_tokens
        self._phys = self._use = self._pad = self._eos = self._prom = self._rej = self._pref = self._rollbacks = 0
        self._batch_open = False
        self._rlog_captured = False
        self._last_rlog_batch_id = ""
        self._last_rlog_step = None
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
        for ln in text.splitlines():
            s = ln.strip()
            if len(s) >= 2 and len(s) % 2 == 0 and all(c in "0123456789abcdef" for c in s):
                self._cur_net = decode_network_hex(s)
        return {"ok": True, "cmd": "PREFILL", "added_tokens": toks, "tokens": toks, "pos": self._pos, "next_token": 7}

    def _synth_proposal(self, lane: int, seed: int, max_d: int) -> Tuple[str, str, Optional[str], int, List[int]]:
        n_c = len(self._cur_net)
        h = hashlib.sha256(f"{self._arm_name}|{self._round}|{lane}|{seed}|{self._alpha:.2f}|{self._lane_policies[lane]}".encode()).digest()
        v = int.from_bytes(h[:4], "little")
        if v % 11 == 0:
            txt, fin, sseq = "BOGUS_OP 1 2\nEND", "stop_seq", "\nEND"
        elif n_c > 2:
            span = 1 + ((v >> 4) % (3 if self._alpha > 0.0 else 2))
            idx = (v + lane * (3 if self._alpha > 0.0 else 1)) % max(1, n_c - span)
            txt, fin, sseq = f"DELETE {idx} {idx + span}\nEND", "stop_seq", "\nEND"
        else:
            txt, fin, sseq = "DELETE 0 0\nEND", "stop_seq", "\nEND"
        al = min(max_d, max(6, len(txt) // 2))
        ids = [100 + ((v + k) % 500) for k in range(al)]
        return txt, fin, sseq, al, ids

    def generate_serial(self, max_tokens: int, temperature: float, seed: int) -> Dict[str, Any]:
        self._round += 1
        rem = (self._max_dec - self._phys) if self._max_dec > 0 else max_tokens
        cap = max(0, min(max_tokens, rem))
        if cap == 0:
            return {"ok": True, "cmd": "GENERATE", "answer_text": "", "tokens_generated": 0,
                    "finish": "budget_exhausted", "stop_seq": None, "ids": [], "pos": self._pos, "next_token": 7}
        txt, fin, sseq, al, ids = self._synth_proposal(0, seed, cap)
        self._pos += al
        self._phys += al; self._use += al; self._eos += 1
        return {
            "ok": True, "cmd": "GENERATE", "answer_text": txt, "text": txt,
            "tokens_generated": al, "tokens": al, "finish": fin, "stop_seq": sseq,
            "ids": ids, "pos": self._pos, "next_token": 7,
        }

    def set_agency_bank(
        self, mode: str, B: int = 8, alpha: float = 0.35, seed: int = DEFAULT_BANK_SEED,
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
                raise RuntimeError(
                    f"SET_AGENCY_BANK repulsive batch/step mismatch: "
                    f"got ({batch_id!r}, {capture_rlog_step}) vs ({self._last_rlog_batch_id!r}, {self._last_rlog_step})"
                )
            if lane_policies is not None:
                self._lane_policies = list(lane_policies) + [-1] * (8 - len(lane_policies))
        else:
            self._alpha = alpha
            self._lane_policies = [-1] + list(range(1, B)) + [-1] * (8 - B)
        return {"ok": True, "cmd": "SET_AGENCY_BANK", "mode": mode, "B": B, "alpha": self._alpha,
                "lane_policies": self._lane_policies[:8], "graph_resets": 0}

    def generate_batch(
        self, batch_id: str, B: int, D: int, temps: List[float], seed: int,
        capture_rlog_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._round += 1
        self._batch_open = True
        self._batch_id = batch_id
        self._saved_pos = self._pos
        lanes_raw = [self._synth_proposal(l, seed, D) for l in range(B)]
        steps_exec = max(x[3] for x in lanes_raw)
        if self._max_dec > 0:
            max_steps = max(0, (self._max_dec - self._phys) // B)
            steps_exec = min(steps_exec, max_steps)
        phys = B * steps_exec
        lanes = []
        use = pad = eos = 0
        for l, (txt, fin, sseq, al, ids) in enumerate(lanes_raw):
            al_c = min(al, steps_exec)
            use += al_c; pad += (steps_exec - al_c); eos += 1
            lanes.append({
                "lane": l, "accepted_length": al_c, "finish": fin if al_c == al else "budget_exhausted",
                "stop_seq": sseq if al_c == al else None, "text": txt if al_c == al else txt[:al_c],
                "ids": ids[:al_c], "next_token": 7, "margin_ema": 2.5, "router_gap_ema": 0.4, "monitor_flags": 0,
            })
        self._rlog_captured = (capture_rlog_step is not None and steps_exec > capture_rlog_step)
        if self._rlog_captured:
            self._last_rlog_batch_id = batch_id
            self._last_rlog_step = int(capture_rlog_step) if capture_rlog_step is not None else None
        self._phys += phys; self._use += use; self._pad += pad; self._eos += eos
        return {
            "ok": True, "cmd": "GENERATE_BATCH", "batch_id": batch_id, "B": B, "D": D,
            "steps_executed": steps_exec, "budget_exhausted": (steps_exec == 0),
            "lanes": lanes, "physical_decode_rows": phys, "useful_tokens": use,
            "padding_rows": pad, "eos_stop_rows": eos, "added_kv_bytes": 0, "host_anchor_bytes": 202752,
        }

    def promote_lane(
        self, batch_id: str, lane: int, accepted_prefix: int,
        tx_id: Optional[str] = None, tx_dir: Optional[str] = None, tx_epoch: Optional[int] = None,
        expected_next_token: Optional[int] = None,
    ) -> Dict[str, Any]:
        self._batch_open = False
        self._pos = self._saved_pos + accepted_prefix
        self._prom += accepted_prefix
        ntok = 7 if expected_next_token is None else expected_next_token
        return {"ok": True, "cmd": "PROMOTE_LANE", "batch_id": batch_id, "lane": lane,
                "accepted_prefix": accepted_prefix, "pos": self._pos, "next_token": ntok,
                "tx_verified": bool(tx_id), "copied_bytes": accepted_prefix * 64}

    def abort_batch(self, batch_id: str) -> Dict[str, Any]:
        self._batch_open = False
        self._pos = self._saved_pos
        self._rollbacks += 1
        return {"ok": True, "cmd": "ABORT_BATCH", "batch_id": batch_id, "pos": self._pos, "next_token": 7, "copied_bytes": 0}

    def stats(self) -> Dict[str, Any]:
        return {
            "ok": True, "cmd": "STATS", "pos": self._pos, "ctx_cap": CTX_CAP,
            "fold_global_kv": True, "transactional_mode": self._transactional,
            "physical_decode_rows": self._phys, "useful_tokens": self._use, "padding_rows": self._pad,
            "eos_stop_rows": self._eos, "promoted_rows": self._prom, "rejected_rows": self._rej,
            "meter_prefill": self._pref, "meter_decode": self._phys, "meter_copied_bytes": 0,
            "meter_rollbacks": self._rollbacks,
        }

    def close(self) -> None:
        pass


def _eval_lane_proposal(
    task: ArenaTask, base_net: Tuple[Comparator, ...], lane: int, text: str, finish: str,
    acc_len: int, tok_ids: List[int], next_token: int,
) -> Dict[str, Any]:
    # NEVER fabricate END on EOG ("stop") or truncation ("length" / "budget_exhausted")!
    if finish != "stop_seq" and not text.rstrip().endswith("END"):
        return {"lane": lane, "text": text, "finish": finish, "acc_len": acc_len, "ids": tok_ids,
                "next_token": next_token, "parse_ok": False, "error": f"unterminated proposal (finish={finish})"}
    pr = parse_and_apply_proposal(text, base_net, task.width)
    if not pr.ok:
        return {"lane": lane, "text": text, "finish": finish, "acc_len": acc_len, "ids": tok_ids,
                "next_token": next_token, "parse_ok": False, "error": pr.error}
    ores = verify_network(task, pr.network)
    return {"lane": lane, "text": text, "finish": finish, "acc_len": acc_len, "ids": tok_ids,
            "next_token": next_token, "parse_ok": True, "network": pr.network, "oracle": ores}


def run_task_arm(
    client: Any, task: ArenaTask, arm: ArmConfig, campaign: str, base_seed: int,
    pool: ThreadPoolExecutor, *, run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Search phase ONLY (strictly zero hidden grading during search!)."""
    budget_rows = CAMPAIGN_T_ROWS if campaign == "T" else 10**9
    budget_sec = CAMPAIGN_W_SEC if campaign == "W" else 1e9
    eff_run_id = run_id or f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}_{secrets.token_hex(4)}"

    # Include task reset/setup inside task wall clock per §3.2!
    t_start = time.monotonic()
    client.reset(max_decode_tokens=(CAMPAIGN_T_ROWS if campaign == "T" else 0))
    if arm.use_agency:
        client.set_agency_bank("hadamard", B=arm.B, alpha=arm.alpha, seed=DEFAULT_BANK_SEED)
    else:
        client.set_agency_bank("clear", B=arm.B, alpha=0.0, seed=DEFAULT_BANK_SEED)

    incumbent = task.start_network
    inc_res = verify_network(task, incumbent)
    assert inc_res.ok
    best_ever, best_ever_res = incumbent, inc_res

    # Real durable LlbOmegaCoordinator namespaced by unique run_id (NEVER wipes an existing run!)
    tx_coord: Optional[c11br.C11OmegaTxCoordinator] = None
    tx_dir: Optional[Path] = None
    cur_tx_dir: Optional[Path] = None
    tx_seg = 0
    last_tx_next_tok = 0
    if arm.use_durable_tx:
        tx_dir = TX_SCRATCH_ROOT / eff_run_id / f"{arm.name}_{campaign}_{task.task_id}_{base_seed}"
        tx_dir.mkdir(parents=True, exist_ok=False)
        cur_tx_dir = tx_dir
        tx_coord = c11br.C11OmegaTxCoordinator(cur_tx_dir / "work", cur_tx_dir / "meta", initial_pos=0, initial_next_token=0)
        world_epoch = tx_coord.world_epoch
        world_cid = tx_coord.world_cid
    else:
        world_epoch = 1
        world_cid = c11br.c11_cid_from_domain("c6_arena.world", f"{task.task_id}|e1".encode())

    # Persistent task-scoped C11 LlbEvidenceStore across rounds within each (world_epoch, world_cid)!
    task_store: Optional[c11br.C11AuthoritativeEvidenceStore] = (
        c11br.C11AuthoritativeEvidenceStore(
            problem_id=task.canonical_row(), world_cid=world_cid, world_epoch=world_epoch
        )
        if arm.use_c11_witness else None
    )
    task_evidence_ledger: List[Dict[str, Any]] = []

    def _rotate_task_store(reason: str, new_wcid: bytes, new_epoch: int) -> None:
        nonlocal task_store
        if task_store is None:
            return
        task_evidence_ledger.append({
            "epoch": task_store.world_epoch,
            "world_cid": task_store.world_cid.hex(),
            "store_cid": task_store.store_cid_hex(),
            "n_atoms": task_store.n_atoms,
            "n_claims": task_store.n_claims,
            "reason": reason,
        })
        task_store = c11br.C11AuthoritativeEvidenceStore(
            problem_id=task.canonical_row(), world_cid=new_wcid, world_epoch=new_epoch
        )

    def _ingest_raw_task_store(lane_wid: int, kind: c11br.C11EvidenceKind) -> None:
        if task_store is None:
            return
        try:
            task_store.ingest_raw(claim_id=0, witness_id=lane_wid, kind=kind)
        except c11br.EvidenceCapacityError:
            _rotate_task_store("capacity_shard", world_cid, world_epoch)
            task_store.ingest_raw(claim_id=0, witness_id=lane_wid, kind=kind)

    def _ingest_net_witness_task_store(
        sp: c11br.C11NetworkGoalSpec, ckind: c11br.C11CheckerKind, lane_wid: int,
        req_id: int, input_mask: int = 0, expected_mask: int = 0, observed_mask: int = 0,
    ) -> bytes:
        assert task_store is not None
        try:
            return task_store.build_and_ingest_network_witness(
                sp, ckind, witness_id=lane_wid,
                input_mask=input_mask, expected_mask=expected_mask, observed_mask=observed_mask,
                request_id=req_id,
            )
        except c11br.EvidenceCapacityError:
            _rotate_task_store("capacity_shard", world_cid, world_epoch)
            return task_store.build_and_ingest_network_witness(
                sp, ckind, witness_id=lane_wid,
                input_mask=input_mask, expected_mask=expected_mask, observed_mask=observed_mask,
                request_id=req_id,
            )

    # Persistent task-scoped checked counterexample & witness history + retained durable commit files
    task_cex_history: List[Dict[str, Any]] = []
    tx_commit_files: List[str] = []
    feedback: List[str] = []
    seen_trajs, seen_cids, seen_verified_cids, seen_failed_cids = set(), set(), set(), set()
    incumbent_history: List[Dict[str, Any]] = [{
        "round": 0, "cost": len(incumbent), "depth": inc_res.depth,
        "cid": inc_res.cid_hex, "hex": encode_network_hex(incumbent),
    }]
    attempts: List[Dict[str, Any]] = []

    phys_rows = useful_toks = pad_rows = prefill_toks = rounds = 0
    verified_improvements = neutral_depth_improvements = tx_commits = 0
    cex_recorded = cex_reused = repeated_failures = total_failures = 0
    witnesses_232b = exec_errors = repulsive_triggers = 0
    verify_wall_sec = tx_wall_sec = 0.0
    first_solve_rows: Optional[int] = None
    first_solve_sec: Optional[float] = None
    cur_pos = 0
    pending_feedback_turn: Optional[str] = None
    need_full_prefill = True

    try:
        while True:
            if campaign == "W" and (time.monotonic() - t_start) >= budget_sec:
                break
            rem_rows = budget_rows - phys_rows
            if campaign == "T" and rem_rows < arm.B:
                break
            cur_D = min(arm.D, rem_rows // arm.B) if campaign == "T" else arm.D
            if cur_D < 1:
                break

            rounds += 1
            base_net = incumbent if arm.use_ratchet else task.start_network

            # If durable LlbOmegaTx KV ledger approaches LLB_OMEGA_TX_MAX_TOKENS (512),
            # chain a fresh segment workspace BEFORE creating round_store so wire232 binds
            # to the exact new (world_epoch, world_cid) and genesis hashes the prior commit!
            if tx_coord is not None and tx_dir is not None and cur_tx_dir is not None:
                if tx_coord.kv_len + cur_D > tx_coord.max_tokens:
                    prev_commit_hex = tx_coord.commit_cid.hex()
                    prev_work = cur_tx_dir / "work"
                    tx_coord.close()
                    tx_seg += 1
                    cur_tx_dir = tx_dir / f"seg_{tx_seg}"
                    new_work = cur_tx_dir / "work"
                    new_work.mkdir(parents=True, exist_ok=True)
                    for fname in ("incumbent.hex", "incumbent.c", "manifest.json"):
                        src_f = prev_work / fname
                        if src_f.is_file():
                            shutil.copy2(src_f, new_work / fname)
                    (new_work / "prev_segment_commit.txt").write_text(prev_commit_hex + "\n", encoding="utf-8")
                    tx_coord = c11br.C11OmegaTxCoordinator(
                        new_work, cur_tx_dir / "meta", initial_pos=0, initial_next_token=last_tx_next_tok
                    )
                    world_epoch = tx_coord.world_epoch
                    world_cid = tx_coord.world_cid
                    _rotate_task_store("segment_rotate", world_cid, world_epoch)

            # Context planning via real COUNT_TOKENS + PREFILL(reset=True/False)
            if need_full_prefill:
                fb_to_send = feedback if arm.use_cex_feedback else []
                cex_reused += sum(1 for ln in fb_to_send[-4:] if "Refuted " in ln)
                ptxt = format_gemma4_initial_prompt(task, base_net, fb_to_send)
                pr_r = client.prefill(ptxt, reset=True)
                prefill_toks += int(pr_r["tokens"])
                cur_pos = int(pr_r["pos"])
                need_full_prefill = False
                pending_feedback_turn = None
            elif pending_feedback_turn is not None:
                ct = client.count_tokens(pending_feedback_turn, reset=False)
                if cur_pos + int(ct["tokens"]) + arm.B * cur_D <= CTX_CAP:
                    if "Refuted " in pending_feedback_turn:
                        cex_reused += 1
                    pr_r = client.prefill(pending_feedback_turn, reset=False)
                    prefill_toks += int(pr_r["tokens"])
                    cur_pos = int(pr_r["pos"])
                else:
                    fb_to_send = feedback if arm.use_cex_feedback else []
                    cex_reused += sum(1 for ln in fb_to_send[-4:] if "Refuted " in ln)
                    pr_r = client.prefill(format_gemma4_initial_prompt(task, base_net, fb_to_send), reset=True)
                    prefill_toks += int(pr_r["tokens"])
                    cur_pos = int(pr_r["pos"])
                pending_feedback_turn = None
            elif cur_pos + arm.B * cur_D > CTX_CAP:
                fb_to_send = feedback if arm.use_cex_feedback else []
                pr_r = client.prefill(format_gemma4_initial_prompt(task, base_net, fb_to_send), reset=True)
                prefill_toks += int(pr_r["tokens"])
                cur_pos = int(pr_r["pos"])

            r_seed = (base_seed + task.index * 1009 + rounds * 37) & 0x7FFFFFFF
            bid = f"t{task.index}_{arm.name[:6]}_r{rounds}"
            cap_step: Optional[int] = min(CAPTURE_RLOG_STEP, cur_D - 1) if (arm.use_repulsive and cur_D > 1) else None

            if arm.serial_generate:
                gres = client.generate_serial(cur_D, arm.temperature, r_seed)
                gen_toks = _require_strict_int(gres.get("tokens_generated"), "GENERATE.tokens_generated")
                if gen_toks < 0 or gen_toks > cur_D:
                    raise RuntimeError(f"GENERATE tokens_generated={gen_toks} out of [0,{cur_D}]")
                if gen_toks == 0:
                    break
                phys_rows += gen_toks; useful_toks += gen_toks
                cur_pos = _require_strict_int(gres.get("pos"), "GENERATE.pos")
                g_nxt = _require_strict_int(gres.get("next_token"), "GENERATE.next_token")
                lane_inputs = [(0, str(gres.get("answer_text", "")), str(gres["finish"]),
                                gen_toks, list(gres["ids"]), g_nxt)]
            else:
                batch = client.generate_batch(bid, arm.B, cur_D, [arm.temperature] * arm.B, r_seed, cap_step)
                step_phys = int(batch["physical_decode_rows"])
                if step_phys == 0:
                    client.abort_batch(bid)
                    break
                phys_rows += step_phys
                useful_toks += int(batch["useful_tokens"])
                pad_rows += int(batch["padding_rows"])
                lane_inputs = [
                    (int(lr["lane"]), str(lr.get("text", "")), str(lr["finish"]),
                     int(lr["accepted_length"]), list(lr["ids"]), int(lr["next_token"]))
                    for lr in batch["lanes"]
                ]

            # 8-worker parallel Knuth 0-1 verification (canonical lane order for A1 lowest-lane rule!)
            t_ver0 = time.monotonic()
            futs = [pool.submit(_eval_lane_proposal, task, base_net, *li) for li in lane_inputs]
            evals = sorted((f.result() for f in futs), key=lambda x: int(x["lane"]))

            best_round: Optional[Tuple[int, int, str, int, int, List[int], int, Tuple[Comparator, ...], OracleResult, Optional[bytes], int]] = None
            round_cex_msgs: List[str] = []
            first_repulsive_lane: Optional[int] = None
            base_lane_active = (cap_step is not None and any(ev["lane"] == 0 and ev["acc_len"] > cap_step for ev in evals))

            for ev in evals:
                lane = ev["lane"]
                req_id = rounds * 64 + lane + 1
                seen_trajs.add(ev["text"])
                if not ev["parse_ok"]:
                    exec_errors += 1
                    _ingest_raw_task_store(lane, c11br.C11EvidenceKind.EXEC_ERROR)
                    attempts.append({"round": rounds, "req_id": req_id, "lane": lane, "finish": ev["finish"],
                                     "parse_ok": False, "error": ev["error"], "pos": cur_pos, "phys_rows": phys_rows})
                    continue

                ores: OracleResult = ev["oracle"]
                net: Tuple[Comparator, ...] = ev["network"]
                seen_cids.add(ores.cid_hex)
                if ores.ok:
                    seen_verified_cids.add(ores.cid_hex)
                    w232: Optional[bytes] = None
                    if task_store is not None:
                        sp = c11br.C11NetworkGoalSpec.from_comps(
                            task_store.problem_cid, task.width, task.rank_mask, task.target_cost, task.family_id, net
                        )
                        w232 = _ingest_net_witness_task_store(
                            sp, c11br.C11CheckerKind.NETWORK_CORRECT, lane, req_id
                        )
                        witnesses_232b += 1
                    key = (ores.n_comps, ores.depth, ores.cid_hex, lane, ev["acc_len"], ev["ids"], ev["next_token"], net, ores, w232, req_id)
                    if best_round is None or key[:3] < best_round[:3]:
                        best_round = key
                    attempts.append({"round": rounds, "req_id": req_id, "lane": lane, "finish": ev["finish"],
                                     "parse_ok": True, "verified": True, "cost": ores.n_comps, "depth": ores.depth,
                                     "cid": ores.cid_hex, "n_ids": len(ev["ids"]), "phys_rows": phys_rows})
                else:
                    total_failures += 1
                    if ores.cid_hex in seen_failed_cids:
                        repeated_failures += 1
                    else:
                        seen_failed_cids.add(ores.cid_hex)
                    cex_recorded += 1
                    if task_store is not None:
                        sp = c11br.C11NetworkGoalSpec.from_comps(
                            task_store.problem_cid, task.width, task.rank_mask, task.target_cost, task.family_id, net
                        )
                        _ingest_net_witness_task_store(
                            sp, c11br.C11CheckerKind.NETWORK_COUNTEREXAMPLE, lane, req_id,
                            input_mask=ores.failing_input_mask, expected_mask=ores.expected_mask,
                            observed_mask=ores.observed_mask,
                        )
                        witnesses_232b += 1
                    cex_msg = (
                        f"Refuted {ores.n_comps}-comp candidate on bin={ores.failing_input_mask:0{task.width}b} "
                        f"(exp={ores.expected_mask:x} obs={ores.observed_mask:x})"
                    )
                    round_cex_msgs.append(cex_msg)
                    task_cex_history.append({
                        "round": rounds, "req_id": req_id, "lane": lane, "cid": ores.cid_hex,
                        "input_mask": ores.failing_input_mask, "exp": ores.expected_mask, "obs": ores.observed_mask,
                    })
                    if first_repulsive_lane is None and lane >= 1 and cap_step is not None and ev["acc_len"] > cap_step:
                        first_repulsive_lane = lane
                    attempts.append({"round": rounds, "req_id": req_id, "lane": lane, "finish": ev["finish"],
                                     "parse_ok": True, "verified": False, "cost": ores.n_comps, "cid": ores.cid_hex,
                                     "fail_mask": ores.failing_input_mask, "phys_rows": phys_rows})
            verify_wall_sec += time.monotonic() - t_ver0

            # Publication / Abort / Repulsive Censor (ONE authoritative completion timestamp!)
            t_tx0 = time.monotonic()
            tx_commit_hex: Optional[str] = None
            if best_round is not None:
                c_cost, c_depth, c_cid, w_lane, w_len, w_ids, w_next_tok, c_net, c_ores, c_w232, c_req_id = best_round
                if not arm.use_ratchet:
                    # Arm 1 (Best-of-N): always abort batch, ONE timestamp for both accept & first_solve!
                    ab = client.abort_batch(bid)
                    cur_pos = int(ab["pos"])
                    commit_elapsed = time.monotonic() - t_start
                    if c_cost < best_ever_res.n_comps and (campaign != "W" or commit_elapsed <= budget_sec):
                        best_ever, best_ever_res = c_net, c_ores
                        verified_improvements += 1
                        incumbent_history.append({
                            "round": rounds, "cost": c_cost, "depth": c_depth,
                            "cid": c_cid, "hex": encode_network_hex(c_net),
                        })
                        if first_solve_rows is None and c_cost <= task.target_cost:
                            first_solve_rows = phys_rows
                            first_solve_sec = max(1e-6, round(commit_elapsed, 6))
                elif c_cost < len(incumbent):
                    # Arm 0 / Arm 2 / Ablations: commit authoritative LlbOmegaTx FIRST, THEN promote_lane!
                    tx_ws_s: Optional[str] = None
                    ep_commit: Optional[int] = None
                    if tx_coord is not None and c_w232 is not None and len(w_ids) > 0:
                        sp_win = c11br.C11NetworkGoalSpec.from_comps(
                            task_store.problem_cid if task_store else c11br.c11_cid_from_domain("oecp2.problem.v1", task.canonical_row().encode()),
                            task.width, task.rank_mask, task.target_cost, task.family_id, c_net,
                        )
                        ep_new, wcid_new, ccid_new, _ = tx_coord.commit_network(
                            sp_win, worker=1, lane=w_lane, tok_ids=w_ids,
                            terminal_next_token=w_next_tok, rng_counter=r_seed,
                            net_hex=encode_network_hex(c_net), c11_src=emit_canonical_c11(task.width, c_net),
                            manifest_json=json.dumps({"task": task.task_id, "round": rounds, "cost": c_cost}),
                            wire232=c_w232, premise_mask=0, expected_request_id=c_req_id,
                        )
                        tx_commits += 1
                        tx_commit_hex = ccid_new.hex()
                        world_epoch, world_cid = ep_new, wcid_new
                        last_tx_next_tok = w_next_tok
                        ep_commit = ep_new
                        if cur_tx_dir is not None:
                            tx_ws_s = str(cur_tx_dir)
                            cfile = cur_tx_dir / "meta" / "commits" / f"{ep_new:020d}.commit"
                            if cfile.is_file():
                                tx_commit_files.append(str(cfile))
                    else:
                        world_epoch += 1
                        world_cid = c11br.c11_cid_from_domain("c6_arena.world", f"{task.task_id}|e{world_epoch}|{c_cid}".encode())

                    if not arm.serial_generate:
                        pr_ack = client.promote_lane(
                            bid, w_lane, w_len,
                            tx_id=tx_commit_hex, tx_dir=tx_ws_s, tx_epoch=ep_commit,
                            expected_next_token=w_next_tok,
                        )
                        cur_pos = int(pr_ack["pos"])

                    # ONE authoritative post-commit timestamp for BOTH acceptance AND first_solve!
                    post_commit_elapsed = time.monotonic() - t_start
                    _rotate_task_store("epoch_advance", world_cid, world_epoch)
                    if campaign == "W" and post_commit_elapsed > budget_sec:
                        tx_wall_sec += time.monotonic() - t_tx0
                        break

                    incumbent, inc_res = c_net, c_ores
                    if c_cost < best_ever_res.n_comps:
                        best_ever, best_ever_res = c_net, c_ores
                    verified_improvements += 1
                    msg = f"Round {rounds}: ACCEPTED {c_cost} comps (depth {c_depth})."
                    feedback.append(msg)
                    pending_feedback_turn = format_gemma4_feedback_turn(incumbent, task.target_cost, msg)
                    incumbent_history.append({
                        "round": rounds, "cost": c_cost, "depth": c_depth,
                        "cid": c_cid, "hex": encode_network_hex(c_net), "tx_commit_cid": tx_commit_hex,
                    })
                    if first_solve_rows is None and c_cost <= task.target_cost:
                        first_solve_rows = phys_rows
                        first_solve_sec = max(1e-6, round(post_commit_elapsed, 6))
                else:
                    if c_cost == len(incumbent) and c_depth < inc_res.depth:
                        neutral_depth_improvements += 1
                    if not arm.serial_generate:
                        ab = client.abort_batch(bid)
                        cur_pos = int(ab["pos"])
                    msg = f"Round {rounds}: no strictly smaller verified network (best={c_cost}, cur={len(incumbent)})."
                    pending_feedback_turn = format_gemma4_feedback_turn(incumbent, task.target_cost, msg)
            else:
                if not arm.serial_generate:
                    ab = client.abort_batch(bid)
                    cur_pos = int(ab["pos"])
                if arm.use_repulsive and base_lane_active and first_repulsive_lane is not None:
                    pols = [-1] + list(range(1, arm.B))
                    client.set_agency_bank(
                        "repulsive", B=arm.B, fail_lane=first_repulsive_lane, base_lane=0,
                        policy_id=first_repulsive_lane, eta=4.0, max_abs=2.0,
                        lane_policies=pols, batch_id=bid, capture_rlog_step=cap_step,
                    )
                    repulsive_triggers += 1
                if round_cex_msgs:
                    msg = f"Round {rounds}: {round_cex_msgs[0]}"
                    feedback.append(msg)
                    if arm.use_ratchet and arm.use_cex_feedback:
                        pending_feedback_turn = format_gemma4_feedback_turn(incumbent, task.target_cost, msg)
            tx_wall_sec += time.monotonic() - t_tx0
    finally:
        # Retain durable tx_dir & meta/commits/* receipts for post-hoc audit/recovery!
        if tx_coord is not None:
            tx_coord.close()

    if task_store is not None:
        task_evidence_ledger.append({
            "epoch": task_store.world_epoch,
            "world_cid": task_store.world_cid.hex(),
            "store_cid": task_store.store_cid_hex(),
            "n_atoms": task_store.n_atoms,
            "n_claims": task_store.n_claims,
            "reason": "task_final",
        })

    wall_sec = round(max(time.monotonic() - t_start, first_solve_sec or 0.0), 6)
    st_snap = client.stats()
    srv_phys = _require_strict_int(st_snap.get("physical_decode_rows"), "STATS.physical_decode_rows")
    srv_mdec = _require_strict_int(st_snap.get("meter_decode"), "STATS.meter_decode")
    srv_use = _require_strict_int(st_snap.get("useful_tokens"), "STATS.useful_tokens")
    srv_pad = _require_strict_int(st_snap.get("padding_rows"), "STATS.padding_rows")
    if (srv_phys < 0 or srv_mdec < 0 or srv_use < 0 or srv_pad < 0
            or srv_phys != phys_rows or srv_mdec != phys_rows
            or srv_use != useful_toks or srv_pad != pad_rows):
        raise RuntimeError(
            f"STATS meter reconciliation failed on {task.task_id}: "
            f"local=({phys_rows},{useful_toks},{pad_rows}) vs server=({srv_phys},{srv_mdec},{srv_use},{srv_pad})"
        )
    final_net = incumbent if arm.use_ratchet else best_ever
    final_res = verify_network(task, final_net)
    gain = (task.start_cost - final_res.n_comps) / float(task.start_cost)
    return {
        "task_id": task.task_id, "width": task.width, "family": task.family,
        "arm": arm.name, "campaign": campaign,
        "start_cost": task.start_cost, "target_cost": task.target_cost,
        "final_cost": final_res.n_comps, "final_depth": final_res.depth,
        "final_hex": encode_network_hex(final_net), "final_cid": final_res.cid_hex,
        "public_ok": final_res.ok, "hidden_ok": None, "hidden_history_all_ok": None,
        "public_hidden_disagreement": False,
        "solved": False, "gain": round(gain, 6),
        "physical_decode_rows": phys_rows, "useful_tokens": useful_toks,
        "padding_rows": pad_rows, "prefill_tokens": prefill_toks,
        "wall_sec": wall_sec, "rounds": rounds,
        "first_solve_rows": first_solve_rows, "first_solve_sec": first_solve_sec,
        "distinct_trajectories": len(seen_trajs), "distinct_networks": len(seen_cids),
        "distinct_verified": len(seen_verified_cids),
        "verified_improvements": verified_improvements,
        "verified_improvements_per_1024_rows": round(verified_improvements * 1024.0 / max(1, phys_rows), 6),
        "neutral_depth_improvements": neutral_depth_improvements,
        "repeated_failure_rate": round(repeated_failures / max(1, total_failures), 6),
        "counterexamples_recorded": cex_recorded, "counterexamples_reused": cex_reused,
        "task_cex_history_len": len(task_cex_history),
        "task_cex_history": task_cex_history,
        "task_c11_evidence_ledger": task_evidence_ledger,
        "task_c11_final_store_cid": task_store.store_cid_hex() if task_store is not None else None,
        "witnesses_232b_accepted": witnesses_232b, "tx_commits": tx_commits,
        "run_id": eff_run_id,
        "tx_meta_dir": str(cur_tx_dir / "meta") if cur_tx_dir is not None else None,
        "tx_commit_files": tx_commit_files,
        "exec_errors": exec_errors, "repulsive_triggers": repulsive_triggers,
        "verify_wall_sec": round(verify_wall_sec, 6), "tx_wall_sec": round(tx_wall_sec, 6),
        "verify_wall_frac": round(verify_wall_sec / max(1e-9, wall_sec), 6),
        "tx_wall_frac": round(tx_wall_sec / max(1e-9, wall_sec), 6),
        "session_stats_reconcile": {
            "physical_decode_rows": srv_phys,
            "useful_tokens": srv_use,
            "padding_rows": srv_pad,
            "meter_decode": srv_mdec,
            "meter_prefill": st_snap.get("meter_prefill"),
            "meter_rollbacks": st_snap.get("meter_rollbacks"),
        },
        "incumbent_history": incumbent_history,
        "attempts": attempts,
    }


def apply_post_search_hidden_grading(task_rows: List[Dict[str, Any]], tasks: Sequence[ArenaTask]) -> None:
    """Phase 2 (strictly AFTER all search finishes): grade every retained incumbent in C11."""
    by_id = {t.task_id: t for t in tasks}
    for row in task_rows:
        t = by_id[row["task_id"]]
        hist_ok = True
        for hrec in row["incumbent_history"]:
            hg = grade_candidate_hidden_c11(t, decode_network_hex(hrec["hex"]))
            hrec["hidden_ok"] = hg.ok
            if not hg.ok:
                hist_ok = False
        final_hg = grade_candidate_hidden_c11(t, decode_network_hex(row["final_hex"]))
        row["hidden_ok"] = final_hg.ok
        row["hidden_history_all_ok"] = hist_ok and final_hg.ok
        row["public_hidden_disagreement"] = (bool(row["public_ok"]) != bool(final_hg.ok)) or (not hist_ok)
        row["solved"] = bool(
            row["public_ok"] is True and final_hg.ok is True and hist_ok
            and int(row["final_cost"]) <= t.target_cost
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C6-ARENA Comparator-Network Runner")
    ap.add_argument("--arm", choices=sorted(ARM_CONFIGS.keys()), required=True)
    ap.add_argument("--campaign", choices=("T", "W"), default="T")
    ap.add_argument("--session-cmd", default=None)
    ap.add_argument("--mock-session", action="store_true")
    ap.add_argument("--mini-canary", action="store_true")
    ap.add_argument("--dev-smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--limit-tasks", type=int, default=20)
    ap.add_argument("--skip-hidden-grade", action="store_true",
                    help="Skip post-search hidden C11 grading ONLY for fast dev smoke (marks solved=False)")
    ap.add_argument("--grade-only", default=None,
                    help="Phase-2 post-search hidden grading on an existing sealed search receipt JSON")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    msha = manifest_sha256()
    if msha != CANONICAL_MANIFEST_SHA256:
        raise RuntimeError(f"Manifest SHA-256 mismatch: {msha} != {CANONICAL_MANIFEST_SHA256}")
    # Authenticate pinned frozen hidden suite AND C11 evidence .so BEFORE search starts!
    hsha = hidden_suite_sha256()
    if hsha != PINNED_HIDDEN_SUITE_SHA256:
        raise RuntimeError(f"Hidden suite SHA-256 mismatch: {hsha} != {PINNED_HIDDEN_SUITE_SHA256}")
    c11br.load_c11_evidence_lib(expected_sha256=PINNED_C11_SO_SHA256)
    so_sha = PINNED_C11_SO_SHA256

    if args.grade_only:
        obj = json.loads(Path(args.grade_only).read_text(encoding="utf-8"))
        # NEVER manufacture or overwrite search provenance during deferred grading!
        if obj.get("c11_evidence_so_sha256") != PINNED_C11_SO_SHA256:
            raise RuntimeError(
                f"--grade-only input missing or mismatched c11_evidence_so_sha256: "
                f"{obj.get('c11_evidence_so_sha256')!r} != {PINNED_C11_SO_SHA256!r}"
            )
        if obj.get("manifest_sha256") != CANONICAL_MANIFEST_SHA256:
            raise RuntimeError(f"--grade-only input manifest_sha256 mismatch: {obj.get('manifest_sha256')!r}")
        if obj.get("prereg_sha256") != PREREG_SHA256:
            raise RuntimeError(f"--grade-only input prereg_sha256 mismatch: {obj.get('prereg_sha256')!r}")
        apply_post_search_hidden_grading(obj["tasks"], build_frozen_tasks())
        obj["hidden_suite_sha256"] = hsha
        obj["solves"] = sum(1 for r in obj["tasks"] if r["solved"])
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.mini_canary:
        tasks = build_mini_canary_tasks()
    elif args.dev_smoke:
        tasks = build_dev_smoke_tasks()
    else:
        tasks = build_frozen_tasks()[: args.limit_tasks]
    arm_cfg = ARM_CONFIGS[args.arm]
    if not args.mock_session and not args.session_cmd:
        raise ValueError("Must specify either --session-cmd or --mock-session")

    run_id = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}_{secrets.token_hex(4)}"
    # Phase 1: Warm ONE persistent session & complete ALL search tasks
    t_warm0 = time.monotonic()
    exp_tx = arm_cfg.use_durable_tx if (not arm_cfg.serial_generate and arm_cfg.use_ratchet) else None
    client: Any = (
        MockSessionClient(arm_cfg.name, transactional=bool(arm_cfg.use_durable_tx))
        if args.mock_session
        else LiveSessionClient(args.session_cmd or "", expect_transactional=exp_tx)
    )
    cold_start_sec = round(time.monotonic() - t_warm0, 6)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = [run_task_arm(client, t, arm_cfg, args.campaign, args.seed, pool, run_id=run_id) for t in tasks]
    finally:
        client.close()

    # Phase 2: Post-search hidden C11 gcc -O3 + clang-21 ASan/UBSan grading (strictly isolated!)
    if not args.skip_hidden_grade and not args.dev_smoke:
        apply_post_search_hidden_grading(rows, tasks)

    out_obj = {
        "schema": "c6_arena_run.v3",
        "run_id": run_id,
        "mock_dry_run_only": bool(args.mock_session),
        "MINI_CANARY_NOT_FINAL_GATE": bool(args.mini_canary),
        "DEV_SMOKE_ONLY": bool(args.dev_smoke),
        "prereg_sha256": PREREG_SHA256,
        "manifest_sha256": msha,
        "hidden_suite_sha256": hsha,
        "c11_evidence_so_sha256": so_sha,
        "cold_start_sec": cold_start_sec,
        "arm": args.arm, "campaign": args.campaign, "seed": args.seed,
        "n_tasks": len(rows),
        "solves": sum(1 for r in rows if r["solved"]),
        "mean_gain": round(sum(r["gain"] for r in rows) / max(1, len(rows)), 6),
        "tasks": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
