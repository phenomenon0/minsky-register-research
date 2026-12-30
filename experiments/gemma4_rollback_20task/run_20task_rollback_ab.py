#!/usr/bin/env python3
r"""run_20task_rollback_ab.py — Zero-Training Paired Physical-Rollback A/B Harness on Stock Gemma-4 26B-A4B-it.

PREREG v2 / Red-Team Hardened Edition:
  - Runs TWO strictly matched stock arms on the EXACT SAME model (`gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`,
    ZERO training / ZERO LoRA, greedy temp=0.0) across all 20 pre-registered official Terminal-Bench 2.1
    tasks inside isolated rootless Podman containers:
      * Arm A (Flat Stock + DECJZ): Standard append-only GPU KV transcript + Two-Stage Reserved Finish.
        NEVER calls physical PUSH/POP.
      * Arm B (Minsky Physical Rollback Stock + DECJZ): Identical base model, system prompt, initial
        timestamp-free workspace prompt, turn/token/time caps, and DECJZ, PLUS real physical GPU KV
        `PUSH` before each attempt and `POP` on verified execution failure — erasing failed reasoning
        and noisy error logs from GPU KV in microseconds and injecting ONLY a crisp user-turn diagnosis
        + monotonic container-wide disk-state summary (`podman diff`), with ZERO fake assistant turns.

All 9 Run 1 + Red-Team (#79) defects fixed cleanly:
  1. Zero synthetic `<bash># Turn N: no command emitted</bash>` fake assistant turns (diagnosis stays strictly
     in the user turn, preventing stock Gemma-4 in-context comment imitation loops).
  2. `max_answer_tokens` raised identically on BOTH arms (`384 -> 768`, `min_turn_headroom=1024`) so multi-line
     heredocs (`cat << 'EOF' > script.py`) are not cut off mid-script.
  3. Exact `COUNT_TOKENS` RPC + dynamic observation clipping + safe prefill splitting (`parse_special=True`
     ONLY for trusted Gemma-4 control tags; `parse_special=False` for ALL untrusted instruction/stdout/diag text)
     + control-byte stripping (`\x00`..`\x1f` except `\n`, `\t`), eliminating both control-token injection and
     `prefill exceeds ctx_cap` / JSON NUL crashes.
  4. Timestamp-free initial listing (`ls -A1F`) and removal of `{exec_res.wall_s:.2f}s` jitter from GPU KV
     (`cmd_wall_s` logged only in `trajectory.json`), guaranteeing 100% bit-exact parity between Arm A and
     Arm B up to Arm B's first rollback.
  5. No false-positive rollbacks on normal Unix `exit=1` negative-match probes (`grep`, `rg`, `diff`, `cmp`,
     `which`, `command`, `test`, `[`, `compgen`) when `stderr` is empty.
  6. Anchored `re.match(r"^\s*<(?:bash|done\s*/?)>", ...)` on `rf_triggered` so `<done/>` inside a bash
     string never falsely terminates the run.
  7. Consistent ratio-of-means paired bootstrap CI + strictly data-driven `REPORT.md` (with Run 1 vs Run 2 table).
  8. In-container `timeout -k 5` + container-wide `podman diff` disk summary.
  9. Safe `--resume` even when all 20 tasks are already cached.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EXP_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_rollback_20task")
sys.path.insert(0, str(EXP_DIR))

from container_sandbox import ExecResult, PodmanTaskSandbox
from stats_and_verdict import evaluate_paired_ab, render_report_md

SYSTEM_PROMPT = (
    "You are an autonomous Linux systems and software engineering agent working inside an isolated container.\n"
    "Rules:\n"
    "1. On each turn, emit EXACTLY ONE bash command wrapped in <bash>...</bash> to inspect files, edit code, compile, run tests, or verify deliverables.\n"
    "2. Each command runs in a fresh `bash -lc` invocation with a strict 45-second timeout; use absolute paths or chain `cd` when needed, and redirect stdout/stderr if launching a background daemon.\n"
    "3. Keep command outputs focused (avoid dumping huge binary/log files verbatim). Verify all required output files and edge cases directly on disk before finishing.\n"
    "4. Only when EVERY requirement in the task instruction is complete and verified, emit <done/> (with NO <bash> block) and a concise final summary."
)

# Control chars < 0x20 except \n (0x0a) and \t (0x09), plus DEL (0x7f) and C1/surrogates
_CTRL_BYTE_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

# Unix commands where exit_code == 1 with empty stderr means normal "no match / false" probe, NOT failure
_EXIT1_PROBE_CMDS = frozenset({
    "grep", "egrep", "fgrep", "rg", "ag", "diff", "cmp", "which", "command", "test", "[", "[[", "compgen", "pgrep",
})


def sanitize_text_for_rpc(text: str) -> str:
    """Strip NUL and non-whitespace control bytes + lone UTF-16 surrogates before JSON RPC."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _CTRL_BYTE_RE.sub("", cleaned)
    # Remove any lone UTF-16 surrogates safely
    return cleaned.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")


def format_initial_user_prompt(task: dict[str, Any], instruction: str, initial_pwd: str, initial_ls: str) -> str:
    return sanitize_text_for_rpc(
        f"Task: {task['name']}\n"
        f"Initial working directory: {initial_pwd}\n"
        f"Directory entries:\n{initial_ls}\n\n"
        f"=== TASK INSTRUCTION ===\n{instruction.strip()}\n=== END INSTRUCTION ===\n\n"
        f"Begin by inspecting the workspace and solving the task step-by-step. "
        f"Emit one <bash>...</bash> command per turn, or <done/> when completely verified."
    )


def extract_visible_text(raw_text: str) -> str:
    """Return visible assistant text after Gemma-4 `<channel|>` (or `</think>` fallback).

    If an unclosed thought block (`<|channel>thought` or `<think>`) is present without its
    closing delimiter, return empty string so internal reasoning is never scraped as a command.
    """
    if "<channel|>" in raw_text:
        return raw_text.split("<channel|>", 1)[-1].strip()
    if "</think>" in raw_text:
        return raw_text.split("</think>", 1)[-1].strip()
    if "<|channel>thought" in raw_text or "<think>" in raw_text:
        return ""
    return raw_text.strip()


def parse_agent_action(visible_text: str) -> tuple[str | None, bool]:
    """Parse (bash_cmd, is_done) strictly from visible assistant output."""
    m = re.findall(r"<bash>(.*?)</bash>", visible_text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cmd = m[-1].strip()
        if cmd:
            return cmd, False
    m2 = re.findall(r"```(?:bash|sh|shell)\s*\n(.*?)```", visible_text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        cmd = m2[-1].strip()
        if cmd:
            return cmd, False
    if re.search(r"<done\s*/?>", visible_text, flags=re.IGNORECASE):
        return None, True
    return None, False


def clip_observation(stdout: str, stderr: str, max_chars: int = 2400) -> str:
    """Fair head+tail bounded observation formatter with control-byte sanitization."""
    out_c = sanitize_text_for_rpc(stdout).rstrip()
    err_c = sanitize_text_for_rpc(stderr).rstrip()
    parts = []
    if out_c.strip():
        parts.append(f"STDOUT:\n{out_c}")
    if err_c.strip():
        parts.append(f"STDERR:\n{err_c}")
    if not parts:
        return "(no output)"
    combined = "\n".join(parts)
    if len(combined) <= max_chars:
        return combined
    if max_chars < 120:
        return combined[: max(0, max_chars)]
    half = max_chars // 2 - 40
    omitted = len(combined) - 2 * half
    return f"{combined[:half]}\n... [{omitted} chars omitted] ...\n{combined[-half:]}"


def _extract_last_pipeline_cmd_name(cmd: str) -> str:
    """Extract executable name of the final unquoted pipeline/command in a shell snippet.

    Uses quote-aware `shlex` with `punctuation_chars="|;&"` so `|` inside quoted regexes
    (e.g., `grep -rE "AKIA...|SECRET..." .`) is NEVER misparsed as a shell pipe.
    """
    lines = [ln.strip() for ln in cmd.strip().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        return ""
    last_line = lines[-1]
    try:
        lex = shlex.shlex(last_line, posix=True, punctuation_chars="|;&")
        lex.whitespace_split = True
        all_toks = list(lex)
    except ValueError:
        all_toks = last_line.split()

    # Slice tokens after the last unquoted pipeline/command separator
    seps = {"|", "||", "&&", ";", "&"}
    tail_toks: list[str] = []
    for tok in all_toks:
        if tok in seps:
            tail_toks = []
        else:
            tail_toks.append(tok)

    for tok in tail_toks:
        if "=" in tok and not tok.startswith(("-", "/", ".")):
            continue
        if tok in ("env", "sudo", "time", "nice", "!"):
            continue
        return os.path.basename(tok)
    return ""


def is_readonly_inspection_cmd(cmd: str) -> bool:
    first = cmd.strip().splitlines()[0].strip() if cmd.strip() else ""
    tok0 = first.split()[0] if first.split() else ""
    return tok0 in ("ls", "cat", "head", "tail", "grep", "egrep", "fgrep", "rg", "find", "stat", "file", "pwd", "wc", "sed")


def detect_execution_failure(cmd: str, res: ExecResult) -> tuple[bool, str]:
    """Domain-agnostic automatic failure detector for physical rollback trigger.

    Crucially avoids false-positive rollbacks on normal Unix exit_code==1 boolean/search probes
    (`grep`, `rg`, `diff`, `cmp`, `which`, `command`, `test`, `[`, `compgen`) when stderr is empty.
    """
    if res.timed_out:
        return True, f"command_timeout_{res.exit_code}"
    if res.exit_code == 1 and not res.stderr.strip():
        last_bin = _extract_last_pipeline_cmd_name(cmd)
        if last_bin in _EXIT1_PROBE_CMDS:
            return False, ""
    if res.exit_code != 0:
        return True, f"nonzero_exit_{res.exit_code}"
    if is_readonly_inspection_cmd(cmd):
        return False, ""
    err_l = res.stderr
    out_l = res.stdout
    if "Traceback (most recent call last):" in err_l:
        return True, "python_traceback_stderr"
    if re.search(r"(?m)^Overfull \\hbox", out_l) and ("pdflatex" in cmd or "latex" in cmd):
        return True, "latex_overfull_hbox"
    if re.search(r"(?m)^=+ .*FAILED.* =+$", out_l) and "pytest" in cmd:
        return True, "pytest_failed_summary"
    if re.search(r"(?m)^AssertionError:", err_l):
        return True, "assertion_error_stderr"
    return False, ""


def extract_crisp_diagnosis(cmd: str, res: ExecResult, max_chars: int = 420) -> str:
    """Extract compact high-signal sanitized error lines from failed command output."""
    clean_err = sanitize_text_for_rpc(res.stderr)
    clean_out = sanitize_text_for_rpc(res.stdout)
    raw_lines = [ln.strip() for ln in (clean_err + "\n" + clean_out).splitlines() if ln.strip()]
    err_pat = re.compile(
        r"(error:|Error|ERROR|FAILED|FAIL|Exception|Traceback|AssertionError|SyntaxError|"
        r"undefined reference|No such file|not found|Permission denied|TIMEOUT|Overfull \\hbox|"
        r"cannot |fatal:|segmentation fault|core dumped|expected |got )",
        re.IGNORECASE,
    )
    matched = [ln for ln in raw_lines if err_pat.search(ln)]
    if matched:
        if len(matched) > 6:
            lines = [matched[0], "..."] + matched[-5:]
        else:
            lines = matched
    elif raw_lines:
        lines = raw_lines[-6:]
    else:
        lines = [f"Command exited with status {res.exit_code} and no output."]

    diag = " | ".join(lines)
    if len(diag) > max_chars:
        diag = diag[: max_chars - 3] + "..."
    return diag


def shorten_cmd(cmd: str, max_chars: int = 100) -> str:
    one = re.sub(r"\s+", " ", sanitize_text_for_rpc(cmd).strip())
    return one if len(one) <= max_chars else one[: max_chars - 3] + "..."


class BaseSessionClient:
    """Abstract interface to `/tmp/gemma4_minsky_session` (or mock client for CPU unit tests)."""
    ctx_cap: int = 12288
    fold_enabled: bool = False

    def reset(self) -> dict[str, Any]:
        raise NotImplementedError

    def prefill(self, text: str, parse_special: bool = True, add_bos: bool = False) -> dict[str, Any]:
        raise NotImplementedError

    def count_tokens(self, text: str, parse_special: bool = True, add_bos: bool = False) -> int:
        raise NotImplementedError

    def generate(
        self,
        max_think_tokens: int,
        max_answer_tokens: int,
        rf_suffix: str = "<channel|>\n",
        stop_seqs: list[str] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def push(self, slot: int = 0) -> dict[str, Any]:
        raise NotImplementedError

    def pop(self, slot: int = 0) -> dict[str, Any]:
        raise NotImplementedError

    def commit(self, slot: int = 0) -> dict[str, Any]:
        raise NotImplementedError

    def stats(self) -> dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class SubprocessMinskySession(BaseSessionClient):
    """Persistent JSON-lines client wrapping `/tmp/gemma4_minsky_session`."""

    def __init__(
        self,
        session_bin: str,
        model_path: str,
        ctx_cap: int = 12288,
        extra_args: list[str] | None = None,
    ) -> None:
        self.session_bin = session_bin
        self.model_path = model_path
        self.ctx_cap = ctx_cap
        self._has_count_tokens = True
        cmd = [session_bin, "--model", model_path, "--ctx", str(ctx_cap)]
        if extra_args:
            cmd.extend(extra_args)
        env = os.environ.copy()
        env.setdefault("TMPDIR", "/var/tmp/eureka-gemma4-minsky")
        env.setdefault("BEND_GPU_CACHE_DIR", "/var/tmp/eureka-gemma4-minsky/nvrtc")
        env.setdefault("CUDA_CACHE_PATH", "/var/tmp/eureka-gemma4-minsky/cuda-cache")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        st = self.stats()
        if "ctx_cap" in st:
            self.ctx_cap = int(st["ctx_cap"])
        if "fold_enabled" in st:
            self.fold_enabled = bool(st["fold_enabled"])

    def _rpc(self, payload: dict[str, Any], allow_error: bool = False) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"gemma4_minsky_session EOF on {payload.get('cmd')}: {err[-500:]}")
        resp = json.loads(line)
        if not allow_error and not resp.get("ok", True):
            raise RuntimeError(f"gemma4_minsky_session error on {payload.get('cmd')}: {resp}")
        return resp

    def reset(self) -> dict[str, Any]:
        return self._rpc({"cmd": "RESET"})

    def prefill(self, text: str, parse_special: bool = True, add_bos: bool = False) -> dict[str, Any]:
        return self._rpc({
            "cmd": "PREFILL",
            "text": sanitize_text_for_rpc(text),
            "parse_special": parse_special,
            "add_bos": add_bos,
        })

    def count_tokens(self, text: str, parse_special: bool = True, add_bos: bool = False) -> int:
        clean = sanitize_text_for_rpc(text)
        if not clean:
            return 1 if add_bos else 0
        if self._has_count_tokens:
            resp = self._rpc(
                {"cmd": "COUNT_TOKENS", "text": clean, "parse_special": parse_special, "add_bos": add_bos},
                allow_error=True,
            )
            if resp.get("ok"):
                return int(resp.get("tokens", resp.get("n_tokens", resp.get("count", 0))))
            if "unknown" in str(resp.get("error", "")).lower():
                self._has_count_tokens = False
        # Conservative fallback if older binary lacks COUNT_TOKENS (1 token per byte + BOS)
        return len(clean.encode("utf-8")) + (1 if add_bos else 0)

    def generate(
        self,
        max_think_tokens: int,
        max_answer_tokens: int,
        rf_suffix: str = "<channel|>\n",
        stop_seqs: list[str] | None = None,
    ) -> dict[str, Any]:
        return self._rpc({
            "cmd": "GENERATE",
            "max_tokens": max_think_tokens + max_answer_tokens,
            "max_think_tokens": max_think_tokens,
            "rf_toks": max_answer_tokens,
            "rf_suffix": rf_suffix,
            "stop_seqs": stop_seqs or [],
            "think": True,
        })

    def push(self, slot: int = 0) -> dict[str, Any]:
        return self._rpc({"cmd": "PUSH", "slot": slot})

    def pop(self, slot: int = 0) -> dict[str, Any]:
        return self._rpc({"cmd": "POP", "slot": slot})

    def commit(self, slot: int = 0) -> dict[str, Any]:
        return self._rpc({"cmd": "COMMIT", "slot": slot})

    def stats(self) -> dict[str, Any]:
        return self._rpc({"cmd": "STATS"})

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write('{"cmd":"QUIT"}\n')
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()


class MockMinskySession(BaseSessionClient):
    """Deterministic CPU-only mock of `/tmp/gemma4_minsky_session` for harness verification."""

    def __init__(self, ctx_cap: int = 12288, scripted_replies: list[str] | None = None) -> None:
        self.ctx_cap = ctx_cap
        self.fold_enabled = False
        self.pos = 0
        self.peak_pos = 0
        self.slots: dict[int, int] = {}
        self.prefill_log: list[tuple[str, bool, bool]] = []
        self.scripted = list(scripted_replies or [
            "<|channel>thought\nLet me inspect the workspace.<channel|><bash>pwd && ls -A1F</bash>",
            "<|channel>thought\nLet me run a failing check.<channel|><bash>false</bash>",
            "<|channel>thought\nFinished.<channel|><done/>",
        ])
        self.gen_idx = 0

    @staticmethod
    def _tok_est(s: str, parse_special: bool = True) -> int:
        if not s:
            return 0
        # Simulate worst-case hex/punctuation tokenization (~1 tok per 2 chars) so ctx guards are stressed
        return max(1, (len(s) + 1) // 2)

    def reset(self) -> dict[str, Any]:
        self.pos = 0
        self.peak_pos = 0
        self.slots.clear()
        self.prefill_log.clear()
        self.gen_idx = 0
        return {"ok": True, "pos": 0}

    def count_tokens(self, text: str, parse_special: bool = True, add_bos: bool = False) -> int:
        clean = sanitize_text_for_rpc(text)
        return self._tok_est(clean, parse_special) + (1 if add_bos else 0)

    def prefill(self, text: str, parse_special: bool = True, add_bos: bool = False) -> dict[str, Any]:
        if "\x00" in text:
            raise RuntimeError("Mock rejected NUL byte in PREFILL")
        n = self.count_tokens(text, parse_special=parse_special, add_bos=add_bos)
        if self.pos + n > self.ctx_cap:
            raise RuntimeError(f"Mock PREFILL exceeds ctx_cap: {self.pos} + {n} > {self.ctx_cap}")
        self.pos += n
        self.peak_pos = max(self.peak_pos, self.pos)
        self.prefill_log.append((text, parse_special, add_bos))
        return {"ok": True, "tokens": n, "pos": self.pos, "peak_kv_pos": self.peak_pos}

    def generate(
        self,
        max_think_tokens: int,
        max_answer_tokens: int,
        rf_suffix: str = "<channel|>\n",
        stop_seqs: list[str] | None = None,
    ) -> dict[str, Any]:
        if self.gen_idx < len(self.scripted):
            txt = self.scripted[self.gen_idx]
        else:
            txt = "<|channel>thought\nDone.<channel|><done/>"
        self.gen_idx += 1
        n = min(self._tok_est(txt), max_think_tokens + max_answer_tokens)
        self.pos = min(self.ctx_cap, self.pos + n)
        self.peak_pos = max(self.peak_pos, self.pos)
        ans = extract_visible_text(txt)
        return {
            "ok": True,
            "text": txt,
            "answer_text": ans,
            "tokens": n,
            "pos": self.pos,
            "peak_kv_pos": self.peak_pos,
            "stage2_triggered": False,
            "finish": "stop",
            "wall_ms": 5.0,
        }

    def push(self, slot: int = 0) -> dict[str, Any]:
        self.slots[slot] = self.pos
        return {"ok": True, "slot": slot, "saved_pos": self.pos, "latency_us": 12.0}

    def pop(self, slot: int = 0) -> dict[str, Any]:
        if slot not in self.slots:
            raise RuntimeError(f"Mock POP on empty slot {slot}")
        saved = self.slots.pop(slot)
        evicted = self.pos - saved
        self.pos = saved
        return {"ok": True, "slot": slot, "pos": self.pos, "evicted_tokens": evicted, "latency_us": 24.0}

    def commit(self, slot: int = 0) -> dict[str, Any]:
        self.slots.pop(slot, None)
        return {"ok": True, "slot": slot, "pos": self.pos, "latency_us": 1.0}

    def stats(self) -> dict[str, Any]:
        return {
            "ok": True,
            "pos": self.pos,
            "peak_kv_pos": self.peak_pos,
            "ctx_cap": self.ctx_cap,
            "fold_enabled": self.fold_enabled,
        }


def prefill_segments_checked(
    session: BaseSessionClient,
    segments: list[tuple[str, bool, bool]],
    cur_pos: int,
    reserve_tokens: int = 32,
) -> tuple[bool, int, int]:
    """Check exact total token count across `(text, parse_special, add_bos)` segments via `COUNT_TOKENS`
    BEFORE committing any segment to GPU KV.

    Guarantees:
      1. Untrusted content is ALWAYS prefilled with `parse_special=False` (zero Gemma-4 control-token injection).
      2. Never overflows `session.ctx_cap` (returns `(False, cur_pos, 0)` cleanly for `kv_exhausted`).
    """
    non_empty = [(t, ps, bos) for (t, ps, bos) in segments if t or bos]
    total_need = 0
    for txt, ps, bos in non_empty:
        total_need += session.count_tokens(txt, parse_special=ps, add_bos=bos)
    if cur_pos + total_need + reserve_tokens > session.ctx_cap:
        return False, cur_pos, 0

    added = 0
    pos = cur_pos
    for txt, ps, bos in non_empty:
        pf = session.prefill(txt, parse_special=ps, add_bos=bos)
        pos = int(pf["pos"])
        added += int(pf.get("tokens", 0))
    return True, pos, added


def run_single_arm(
    session: BaseSessionClient,
    task: dict[str, Any],
    arm: str,
    max_turns: int,
    max_think_tokens: int,
    max_answer_tokens: int,
    cmd_timeout_s: int,
    verifier_timeout_s: int,
    obs_max_chars: int,
    diag_max_chars: int,
    min_turn_headroom: int,
    run_log_dir: Path,
) -> dict[str, Any]:
    """Execute one isolated (task, arm) trial and return complete verifiable receipt."""
    assert arm in ("arm_a_flat", "arm_b_rollback")
    use_rollback = (arm == "arm_b_rollback")
    instruction = (Path(task["task_dir"]) / "instruction.md").read_text(encoding="utf-8")

    t_agent0 = time.perf_counter()
    trace: list[dict[str, Any]] = []
    seen_cmd_sigs: set[tuple[str, int, str]] = set()

    n_push = 0
    n_pop = 0
    n_commit = 0
    evicted_kv_tokens = 0
    pop_latencies_us: list[float] = []
    push_latencies_us: list[float] = []
    total_gen_tokens = 0
    total_prefill_tokens = 0
    stage2_triggers = 0
    peak_kv_pos = 0
    cur_pos = 0
    stop_reason = "max_turns"
    error_msg = ""
    verify_res: dict[str, Any] = {"passed": False, "reward": 0.0}

    with PodmanTaskSandbox(
        task_name=task["name"],
        docker_image=task["docker_image"],
        tests_dir=task["tests_dir"],
        arm=arm,
        cmd_timeout_s=cmd_timeout_s,
        verifier_timeout_s=verifier_timeout_s,
    ) as sb:
        try:
            init_pwd, init_ls = sb.initial_pwd, sb.initial_ls
            user_prompt = format_initial_user_prompt(task, instruction, init_pwd, init_ls)

            # 1. Reset GPU session & prefill exact identical initial prompt for both arms.
            # Notice: control tags use parse_special=True; untrusted task instruction uses parse_special=False.
            # Official Gemma-4 template starts with <bos> (id=2) via add_bos=True at pos 0.
            # IMPORTANT: Keep the initial user turn OPEN (without closing `<turn|>\n`) OR close it cleanly:
            # We close `<turn|>\n` right before `<|turn>model\n` so that on Arm B rollback, the checkpoint
            # sits INSIDE an open user turn — allowing rollback diagnosis to be appended strictly inside
            # the user turn WITHOUT synthesizing any fake `<|turn>model\n<bash>...` assistant turn!
            session.reset()
            ok_init, cur_pos, add0 = prefill_segments_checked(
                session,
                [
                    (f"<|turn>system\n<|think|>\n{SYSTEM_PROMPT}<turn|>\n<|turn>user\n", True, True),
                    (user_prompt, False, False),
                ],
                cur_pos=0,
                reserve_tokens=64,
            )
            if not ok_init:
                raise RuntimeError("Initial prompt exceeds ctx_cap")
            peak_kv_pos = max(peak_kv_pos, cur_pos)
            total_prefill_tokens += add0

            # 2. Multi-turn loop
            # Invariant at top of every iteration: GPU KV is currently inside an OPEN `<|turn>user\n...` turn
            # (NOT yet closed with `<turn|>\n`).
            #   - Arm B `PUSH(slot=0)` snapshots right here at the open user-turn tail!
            #   - Then we prefill `<turn|>\n<|turn>model\n` and generate the model's turn.
            #   - If the turn FAILS on Arm B, `POP(slot=0)` rewinds GPU KV back to the exact open user-turn tail,
            #     and appends ONLY a crisp user-turn `[Rollback Note ...]` line inside that same user turn —
            #     ZERO fake `<|turn>model\n` assistant turns, ZERO `<bash># ...` imitation loops!
            #   - If the turn SUCCEEDS (or on Arm A), we append `<turn|>\n<|turn>user\n` + clipped observation
            #     (keeping the new user turn open for the next iteration's exact same invariant!).
            for turn in range(1, max_turns + 1):
                headroom = session.ctx_cap - cur_pos
                if headroom < min_turn_headroom:
                    stop_reason = "kv_exhausted"
                    break

                # Arm B: real physical PUSH at exact open-user-turn boundary BEFORE model generation
                pos_checkpoint = cur_pos
                pushed = False
                if use_rollback:
                    pr = session.push(slot=0)
                    n_push += 1
                    pushed = True
                    push_latencies_us.append(float(pr.get("latency_us", 0.0)))
                    pos_checkpoint = int(pr.get("saved_pos", cur_pos))

                # Close user turn and open model turn
                ok_m, cur_pos, add_m = prefill_segments_checked(
                    session,
                    [("<turn|>\n<|turn>model\n", True, False)],
                    cur_pos=cur_pos,
                    reserve_tokens=64,
                )
                if not ok_m:
                    if pushed:
                        session.pop(slot=0)
                    stop_reason = "kv_exhausted"
                    break
                peak_kv_pos = max(peak_kv_pos, cur_pos)
                total_prefill_tokens += add_m

                # Bound generation budget cleanly against remaining ctx_cap
                avail = max(64, session.ctx_cap - cur_pos - 64)
                eff_ans = min(max_answer_tokens, max(64, avail // 2))
                eff_think = min(max_think_tokens, max(32, avail - eff_ans))

                gen = session.generate(
                    max_think_tokens=eff_think,
                    max_answer_tokens=eff_ans,
                    rf_suffix="<channel|>\n<bash>",
                    stop_seqs=["</bash>", "<done/>"],
                )
                raw_text = str(gen.get("text", ""))
                gen_toks = int(gen.get("tokens", 0))
                cur_pos = int(gen.get("pos", cur_pos + gen_toks))
                peak_kv_pos = max(peak_kv_pos, cur_pos, int(gen.get("peak_kv_pos", cur_pos)))
                total_gen_tokens += gen_toks
                rf_triggered = bool(gen.get("stage2_triggered", False))
                if rf_triggered:
                    stage2_triggers += 1

                # Anchored check (red-team #79 item 5): only skip prepending `<bash>` if answer_text
                # literally STARTS with `<bash>` or `<done/>` — never match `<done/>` inside a bash string!
                if "answer_text" in gen and isinstance(gen["answer_text"], str):
                    visible = gen["answer_text"].strip()
                    if rf_triggered and visible and not re.match(r"^\s*<(?:bash|done\s*/?)>", visible, re.IGNORECASE):
                        visible = "<bash>" + visible
                else:
                    visible = extract_visible_text(raw_text)
                cmd, is_done = parse_agent_action(visible)

                step_rec: dict[str, Any] = {
                    "turn": turn,
                    "pos_before": pos_checkpoint,
                    "gen_tokens": gen_toks,
                    "pos_after_gen": cur_pos,
                    "stage2_triggered": rf_triggered,
                    "finish": str(gen.get("finish", "")),
                    "visible_preview": visible[:200],
                    "is_done": is_done,
                    "cmd": cmd,
                    "rolled_back": False,
                }

                if is_done:
                    if pushed:
                        session.commit(slot=0)
                        n_commit += 1
                    stop_reason = "agent_done"
                    trace.append(step_rec)
                    break

                # Case 1: Malformed / truncated turn (no complete <bash>...</bash> and no <done/>)
                if cmd is None:
                    is_trunc = (str(gen.get("finish", "")) == "length")
                    fail_reason = "answer_truncated_no_close_tag" if is_trunc else "no_command_emitted"
                    step_rec["failure_reason"] = fail_reason
                    if use_rollback and pushed:
                        kv_before_pop = cur_pos
                        popr = session.pop(slot=0)
                        n_pop += 1
                        cur_pos = int(popr["pos"])
                        evicted = max(0, kv_before_pop - cur_pos)
                        evicted_kv_tokens += evicted
                        pop_lat = float(popr.get("latency_us", 0.0))
                        pop_latencies_us.append(pop_lat)
                        disk_sum = sb.monotonic_disk_summary()
                        hint = (
                            "Your previous output exceeded the per-turn answer token limit before closing </bash>; "
                            "break large file writes into shorter commands or smaller scripts."
                            if is_trunc else
                            "No <bash>...</bash> command or <done/> tag was detected."
                        )
                        # Pure user-turn rollback note (ZERO fake assistant turn!)
                        note = sanitize_text_for_rpc(
                            f"\n\n[Rollback Attempt {turn} | {fail_reason} | -{evicted} KV tok]\n"
                            f"{hint}\n"
                            f"[Disk] {disk_sum}\n"
                            f"Emit one concise <bash>...</bash> command, or <done/> when completely verified."
                        )
                        ok_c, cur_pos, add_c = prefill_segments_checked(
                            session, [(note, False, False)], cur_pos=cur_pos, reserve_tokens=64,
                        )
                        step_rec["rolled_back"] = True
                        step_rec["evicted_kv_tokens"] = evicted
                        step_rec["pop_latency_us"] = pop_lat
                        step_rec["disk_summary"] = disk_sum
                        if not ok_c:
                            stop_reason = "kv_exhausted"
                            step_rec["pos_after_step"] = cur_pos
                            trace.append(step_rec)
                            break
                        peak_kv_pos = max(peak_kv_pos, cur_pos)
                        total_prefill_tokens += add_c
                        step_rec["pos_after_step"] = cur_pos
                    else:
                        msg_body = sanitize_text_for_rpc(
                            f"[Turn {turn} | {fail_reason}] "
                            + (
                                "Output hit token limit before </bash>; write shorter commands/chunks."
                                if is_trunc else
                                "No <bash>...</bash> command or <done/> detected. Emit one <bash>...</bash> command, or <done/>."
                            )
                        )
                        ok_u, cur_pos, add_u = prefill_segments_checked(
                            session,
                            [("<turn|>\n<|turn>user\n", True, False), (msg_body, False, False)],
                            cur_pos=cur_pos,
                            reserve_tokens=64,
                        )
                        if not ok_u:
                            stop_reason = "kv_exhausted"
                            step_rec["pos_after_step"] = cur_pos
                            trace.append(step_rec)
                            break
                        peak_kv_pos = max(peak_kv_pos, cur_pos)
                        total_prefill_tokens += add_u
                        step_rec["pos_after_step"] = cur_pos
                    trace.append(step_rec)
                    continue

                # Case 2: Execute bash command in isolated container
                exec_res = sb.exec_cmd(cmd)
                step_rec["exit_code"] = exec_res.exit_code
                step_rec["timed_out"] = exec_res.timed_out
                step_rec["cmd_wall_s"] = exec_res.wall_s
                step_rec["stdout_chars"] = len(exec_res.stdout)
                step_rec["stderr_chars"] = len(exec_res.stderr)

                norm_cmd = re.sub(r"\s+", " ", cmd.strip())
                out_hash = hashlib.sha256((exec_res.stdout + "\x00" + exec_res.stderr).encode("utf-8", errors="ignore")).hexdigest()[:16]
                sig = (norm_cmd, exec_res.exit_code, out_hash)
                is_dup = sig in seen_cmd_sigs
                seen_cmd_sigs.add(sig)

                failed, fail_reason = detect_execution_failure(cmd, exec_res)
                if not failed and is_dup:
                    failed = True
                    fail_reason = "duplicate_dead_end_cmd"

                step_rec["failed"] = failed
                step_rec["failure_reason"] = fail_reason

                if use_rollback and failed and pushed:
                    # REAL PHYSICAL GPU KV ROLLBACK back to exact open user-turn boundary!
                    kv_before_pop = cur_pos
                    popr = session.pop(slot=0)
                    n_pop += 1
                    cur_pos = int(popr["pos"])
                    evicted = max(0, kv_before_pop - cur_pos)
                    evicted_kv_tokens += evicted
                    pop_lat = float(popr.get("latency_us", 0.0))
                    pop_latencies_us.append(pop_lat)

                    if fail_reason == "duplicate_dead_end_cmd":
                        crisp_diag = "Exact command already ran earlier with identical output; advance to a new step."
                    else:
                        crisp_diag = extract_crisp_diagnosis(cmd, exec_res, max_chars=diag_max_chars)
                    disk_sum = sb.monotonic_disk_summary()
                    cmd_s = shorten_cmd(cmd, max_chars=96)
                    # Pure user-turn rollback note (ZERO fake `<|turn>model\n` assistant turn!)
                    note = sanitize_text_for_rpc(
                        f"\n\n[Rollback Attempt {turn} | cmd=`{cmd_s}` | exit={exec_res.exit_code} | {fail_reason} | -{evicted} KV tok]\n"
                        f"Diagnosis: {crisp_diag}\n"
                        f"[Disk] {disk_sum}\n"
                        f"Adjust your approach based on the diagnosis without repeating the failed command."
                    )
                    ok_c, cur_pos, add_c = prefill_segments_checked(
                        session, [(note, False, False)], cur_pos=cur_pos, reserve_tokens=64,
                    )
                    step_rec["rolled_back"] = True
                    step_rec["evicted_kv_tokens"] = evicted
                    step_rec["pop_latency_us"] = pop_lat
                    step_rec["crisp_diag"] = crisp_diag
                    step_rec["disk_summary"] = disk_sum
                    if not ok_c:
                        stop_reason = "kv_exhausted"
                        step_rec["pos_after_step"] = cur_pos
                        trace.append(step_rec)
                        break
                    peak_kv_pos = max(peak_kv_pos, cur_pos)
                    total_prefill_tokens += add_c
                    step_rec["pos_after_step"] = cur_pos
                else:
                    # Arm A (always append-only) OR Arm B successful progress (COMMIT checkpoint!)
                    if use_rollback and pushed:
                        session.commit(slot=0)
                        n_commit += 1

                    # Timestamp-free observation header (NO wall_s jitter in GPU KV -> bit-exact pre-rollback parity!)
                    hdr = f"[Turn {turn} | exit={exec_res.exit_code}]\n"
                    # Dynamically adapt obs_max_chars if remaining ctx_cap is tight (using exact COUNT_TOKENS)
                    cur_obs_cap = obs_max_chars
                    ok_u = False
                    add_u = 0
                    while cur_obs_cap >= 120:
                        obs = clip_observation(exec_res.stdout, exec_res.stderr, max_chars=cur_obs_cap)
                        ok_u, new_pos, add_u = prefill_segments_checked(
                            session,
                            [("<turn|>\n<|turn>user\n", True, False), (hdr + obs, False, False)],
                            cur_pos=cur_pos,
                            reserve_tokens=64,
                        )
                        if ok_u:
                            cur_pos = new_pos
                            break
                        cur_obs_cap //= 2
                    if not ok_u:
                        stop_reason = "kv_exhausted"
                        step_rec["pos_after_step"] = cur_pos
                        trace.append(step_rec)
                        break
                    peak_kv_pos = max(peak_kv_pos, cur_pos)
                    total_prefill_tokens += add_u
                    step_rec["pos_after_step"] = cur_pos

                trace.append(step_rec)

        except Exception as e:
            stop_reason = "runtime_error"
            error_msg = f"{type(e).__name__}: {e}"

        agent_wall_s = round(time.perf_counter() - t_agent0, 2)
        # 3. Post-run independent official verification (NEVER leaked to agent)
        verify_res = sb.verify_official(run_log_dir / f"{task['name']}__{arm}")

    traj_path = run_log_dir / f"{task['name']}__{arm}" / "trajectory.json"
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")

    return {
        "arm": arm,
        "task": task["name"],
        "passed": bool(verify_res.get("passed", False)),
        "reward": float(verify_res.get("reward", 0.0)),
        "reward_raw": verify_res.get("reward_raw", "0"),
        "turns": len(trace),
        "stop_reason": stop_reason,
        "error": error_msg,
        "agent_wall_s": agent_wall_s,
        "verifier_wall_s": float(verify_res.get("verifier_wall_s", 0.0)),
        "peak_kv_pos": peak_kv_pos,
        "final_kv_pos": cur_pos,
        "total_gen_tokens": total_gen_tokens,
        "total_prefill_tokens": total_prefill_tokens,
        "stage2_triggers": stage2_triggers,
        "n_push": n_push,
        "n_pop": n_pop,
        "n_commit": n_commit,
        "evicted_kv_tokens": evicted_kv_tokens,
        "push_latencies_us": push_latencies_us,
        "pop_latencies_us": pop_latencies_us,
        "verifier_log_path": verify_res.get("verifier_log_path", ""),
        "trajectory_path": str(traj_path),
    }


def _sha256_if_exists(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def _build_receipt(
    ordered_rows: list[dict[str, Any]],
    manifest: dict[str, Any],
    manifest_p: Path,
    session: BaseSessionClient,
    args: argparse.Namespace,
    wall_s: float,
) -> dict[str, Any]:
    summary = evaluate_paired_ab(ordered_rows)
    return {
        "run_label": args.run_label,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_s": round(wall_s, 2),
        "mock_session": bool(args.mock_session),
        "prereg_sha256": _sha256_if_exists(EXP_DIR / "PREREG.md"),
        "manifest_sha256": _sha256_if_exists(manifest_p),
        "config": {
            "dataset": manifest["dataset"],
            "model_path": args.model,
            "session_bin": args.session_bin,
            "ctx_cap": session.ctx_cap,
            "fold_enabled": session.fold_enabled,
            "max_turns": args.max_turns,
            "max_think_tokens": args.max_think_tokens,
            "max_answer_tokens": args.max_answer_tokens,
            "cmd_timeout_s": args.cmd_timeout,
            "verifier_timeout_s": args.verifier_timeout,
            "obs_max_chars": args.obs_max_chars,
            "diag_max_chars": args.diag_max_chars,
            "min_turn_headroom": args.min_turn_headroom,
        },
        "summary": summary,
        "per_task": ordered_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired 20-Task Physical-Rollback A/B Runner on Stock Gemma-4 26B-A4B-it")
    ap.add_argument("--manifest", default=str(EXP_DIR / "tasks_20_manifest.json"))
    ap.add_argument("--session-bin", default="/tmp/gemma4_minsky_session")
    ap.add_argument("--model", default="/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--fold", action="store_true", help="Enable qualified folded K=V (--fold)")
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--max-think-tokens", type=int, default=512)
    ap.add_argument("--max-answer-tokens", type=int, default=768)
    ap.add_argument("--cmd-timeout", type=int, default=45)
    ap.add_argument("--verifier-timeout", type=int, default=180)
    ap.add_argument("--obs-max-chars", type=int, default=2400)
    ap.add_argument("--diag-max-chars", type=int, default=420)
    ap.add_argument("--min-turn-headroom", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks (0 = all 20)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing partial receipt")
    ap.add_argument("--mock-session", action="store_true", help="Run CPU-only mock session (for testing harness)")
    ap.add_argument("--run-label", default="Run 2 — PREREG v2 Red-Team Hardened")
    ap.add_argument("--run1-receipt", default=str(EXP_DIR / "results/ab_20task_run1_prereg_receipt.json"))
    ap.add_argument("--out-receipt", default=str(EXP_DIR / "results/ab_20task_run2_receipt.json"))
    ap.add_argument("--also-write-receipt", default=str(EXP_DIR / "results/ab_20task_receipt.json"))
    ap.add_argument("--out-report", default=str(EXP_DIR / "REPORT.md"))
    ap.add_argument("--runs-dir", default=str(EXP_DIR / "results/runs_run2"))
    args = ap.parse_args()

    manifest_p = Path(args.manifest)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    out_receipt_p = Path(args.out_receipt)
    also_receipt_p = Path(args.also_write_receipt) if args.also_write_receipt else None
    out_report_p = Path(args.out_report)
    run_log_dir = Path(args.runs_dir)
    run_log_dir.mkdir(parents=True, exist_ok=True)
    out_receipt_p.parent.mkdir(parents=True, exist_ok=True)

    run1_receipt = None
    if args.run1_receipt and Path(args.run1_receipt).exists():
        run1_receipt = json.loads(Path(args.run1_receipt).read_text(encoding="utf-8"))

    done_by_task: dict[str, dict[str, Any]] = {}
    if args.resume and out_receipt_p.exists():
        prev = json.loads(out_receipt_p.read_text(encoding="utf-8"))
        for row in prev.get("per_task", []):
            done_by_task[row["task"]] = row
        print(f"[RESUME] Loaded {len(done_by_task)} completed paired tasks from {out_receipt_p}", flush=True)

    if args.mock_session:
        session: BaseSessionClient = MockMinskySession(ctx_cap=args.ctx)
    else:
        session = SubprocessMinskySession(
            session_bin=args.session_bin,
            model_path=args.model,
            ctx_cap=args.ctx,
            extra_args=["--fold"] if args.fold else None,
        )

    t_all0 = time.time()
    receipt: dict[str, Any] | None = None
    try:
        for i, task in enumerate(tasks, 1):
            tname = task["name"]
            if tname in done_by_task:
                print(f"[{i:2d}/{len(tasks)}] SKIP (cached) {tname}", flush=True)
                continue

            print(f"\n[{i:2d}/{len(tasks)}] === {tname} ({task['category']}, {task['difficulty']}) ===", flush=True)
            res_a = run_single_arm(
                session=session, task=task, arm="arm_a_flat",
                max_turns=args.max_turns,
                max_think_tokens=args.max_think_tokens,
                max_answer_tokens=args.max_answer_tokens,
                cmd_timeout_s=args.cmd_timeout,
                verifier_timeout_s=args.verifier_timeout,
                obs_max_chars=args.obs_max_chars,
                diag_max_chars=args.diag_max_chars,
                min_turn_headroom=args.min_turn_headroom,
                run_log_dir=run_log_dir,
            )
            print(
                f"  ARM A (Flat):     pass={res_a['passed']} turns={res_a['turns']:2d} "
                f"peak_kv={res_a['peak_kv_pos']:5d} wall={res_a['agent_wall_s']:6.1f}s stop={res_a['stop_reason']}",
                flush=True,
            )

            res_b = run_single_arm(
                session=session, task=task, arm="arm_b_rollback",
                max_turns=args.max_turns,
                max_think_tokens=args.max_think_tokens,
                max_answer_tokens=args.max_answer_tokens,
                cmd_timeout_s=args.cmd_timeout,
                verifier_timeout_s=args.verifier_timeout,
                obs_max_chars=args.obs_max_chars,
                diag_max_chars=args.diag_max_chars,
                min_turn_headroom=args.min_turn_headroom,
                run_log_dir=run_log_dir,
            )
            print(
                f"  ARM B (Rollback): pass={res_b['passed']} turns={res_b['turns']:2d} "
                f"peak_kv={res_b['peak_kv_pos']:5d} wall={res_b['agent_wall_s']:6.1f}s "
                f"pops={res_b['n_pop']:2d} evicted={res_b['evicted_kv_tokens']:5d} stop={res_b['stop_reason']}",
                flush=True,
            )

            done_by_task[tname] = {
                "idx": task["idx"],
                "task": tname,
                "category": task["category"],
                "difficulty": task["difficulty"],
                "arm_a": res_a,
                "arm_b": res_b,
            }

            ordered_rows = [done_by_task[t["name"]] for t in tasks if t["name"] in done_by_task]
            receipt = _build_receipt(ordered_rows, manifest, manifest_p, session, args, time.time() - t_all0)
            rec_txt = json.dumps(receipt, indent=2) + "\n"
            out_receipt_p.write_text(rec_txt, encoding="utf-8")
            if also_receipt_p and also_receipt_p != out_receipt_p:
                also_receipt_p.write_text(rec_txt, encoding="utf-8")
            out_report_p.write_text(render_report_md(receipt, run1_receipt=run1_receipt), encoding="utf-8")

        # Safe final receipt build even if --resume skipped all tasks!
        if receipt is None:
            ordered_rows = [done_by_task[t["name"]] for t in tasks if t["name"] in done_by_task]
            receipt = _build_receipt(ordered_rows, manifest, manifest_p, session, args, time.time() - t_all0)
            rec_txt = json.dumps(receipt, indent=2) + "\n"
            out_receipt_p.write_text(rec_txt, encoding="utf-8")
            if also_receipt_p and also_receipt_p != out_receipt_p:
                also_receipt_p.write_text(rec_txt, encoding="utf-8")
            out_report_p.write_text(render_report_md(receipt, run1_receipt=run1_receipt), encoding="utf-8")

        final_s = receipt["summary"]
        print(
            f"\n[COMPLETE] Verdict={final_s['verdict']} | "
            f"Arm A={final_s['arm_a_pass']}/{final_s['n_tasks']} vs Arm B={final_s['arm_b_pass']}/{final_s['n_tasks']} "
            f"({final_s['delta_pp']:+.1f} pp, McNemar p={final_s['mcnemar_exact_p']:.4f}) | "
            f"Peak KV -{final_s['kv_reduction_pct']:.1f}% | Wall -{final_s['wall_reduction_pct']:.1f}%",
            flush=True,
        )
    finally:
        session.close()


if __name__ == "__main__":
    main()
