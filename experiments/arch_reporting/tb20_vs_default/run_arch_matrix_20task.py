#!/usr/bin/env python3
r"""run_arch_matrix_20task.py — 2-Backbone x Architectural-Mode 20-Task Official Terminal-Bench 2.1 Evaluator.

Compares TRUE Vanilla Default vs Minsky Runtime primitives across TWO distinct backbone geometries
on the EXACT SAME 20 official `harborframework/terminal-bench-2.1` rootless Podman containers
(`tasks_20_manifest.json` sha256 `301b551a...`, ZERO training, `$0` cloud spend, local RTX 3090):

  Backbone I — Gemma-4 26B-A4B-it (`Q4_K_XL`, Pure-Attention SWA + Global Sparse MoE):
    - `gemma4_arm0_vanilla`      : True Vanilla Default (`fold=0`, `rf_toks=0`, no rollback)
    - `gemma4_armA_decjz`        : Reference from verified Run 2 (`fold=1`, `DECJZ`, no rollback)
    - `gemma4_armB_blind_rb`     : Reference from verified Run 2 (`fold=1`, `DECJZ`, blind auto-rollback)
    - `gemma4_armC_selective_rb` : Minsky Selective High-Bloat Rollback + `DECJZ` + `fold=1`

  Backbone II — Qwen3.5-9B (`Q4_K_M`, Hybrid Transformer-SSM Gated DeltaNet):
    - `qwen35_arm0_vanilla`      : True Vanilla Default (`rf_toks=0`, no rollback)
    - `qwen35_armA_decjz`        : Minsky `DECJZ` (`</think>\n<bash>` wrap-up, no rollback)
    - `qwen35_armC_selective_rb` : Minsky Selective High-Bloat Rollback (`HYBRID_Q8` slab) + `DECJZ`

Reuses the red-team-verified `PodmanTaskSandbox`, `sanitize_text_for_rpc`, `detect_execution_failure`,
`prefill_segments_checked`, and consistent ratio-of-means paired bootstrap statistics without
touching any Run 1 or Run 2 files in `experiments/gemma4_rollback_20task/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ARCH_DIR = Path("/home/omen/minsky-register-research/experiments/arch_reporting/tb20_vs_default")
V2_DIR = Path("/home/omen/minsky-register-research/experiments/gemma4_rollback_20task")
sys.path.insert(0, str(V2_DIR))

from container_sandbox import ExecResult, PodmanTaskSandbox
from run_20task_rollback_ab import (
    BaseSessionClient,
    MockMinskySession,
    SYSTEM_PROMPT,
    clip_observation,
    detect_execution_failure,
    extract_crisp_diagnosis,
    extract_visible_text,
    format_initial_user_prompt,
    parse_agent_action,
    prefill_segments_checked,
    sanitize_text_for_rpc,
    shorten_cmd,
)
from stats_and_verdict import (
    exact_mcnemar_pvalue,
    paired_bootstrap_ci,
    paired_bootstrap_ratio_reduction_ci,
)


@dataclass(frozen=True)
class BackboneTemplate:
    name: str
    add_bos_initial: bool
    sys_open: str
    sys_close_user_open: str
    user_close_asst_open: str
    asst_close_user_open: str
    rf_suffix: str
    thought_close_tag: str


GEMMA4_TEMPLATE = BackboneTemplate(
    name="gemma4",
    add_bos_initial=True,
    sys_open="<|turn>system\n<|think|>\n",
    sys_close_user_open="<turn|>\n<|turn>user\n",
    user_close_asst_open="<turn|>\n<|turn>model\n",
    asst_close_user_open="<turn|>\n<|turn>user\n",
    rf_suffix="<channel|>\n<bash>",
    thought_close_tag="<channel|>",
)

QWEN35_TEMPLATE = BackboneTemplate(
    name="qwen35",
    add_bos_initial=False,
    sys_open="<|im_start|>system\n",
    sys_close_user_open="<|im_end|>\n<|im_start|>user\n",
    user_close_asst_open="<|im_end|>\n<|im_start|>assistant\n<think>\n",
    asst_close_user_open="<|im_end|>\n<|im_start|>user\n",
    rf_suffix="</think>\n<bash>",
    thought_close_tag="</think>",
)


class UnifiedMinskySession(BaseSessionClient):
    """Persistent JSON-lines client supporting both `/tmp/gemma4_minsky_session` & `/tmp/qwen35_minsky_session`."""

    def __init__(
        self,
        session_bin: str,
        model_path: str,
        ctx_cap: int = 12288,
        extra_args: list[str] | None = None,
        tmp_dir: str = "/var/tmp/eureka-gemma4-minsky",
    ) -> None:
        self.session_bin = session_bin
        self.model_path = model_path
        self.ctx_cap = ctx_cap
        self._has_count_tokens = True
        cmd = [session_bin, "--model", model_path, "--ctx", str(ctx_cap)]
        if extra_args:
            cmd.extend(extra_args)
        env = os.environ.copy()
        env.setdefault("TMPDIR", tmp_dir)
        env.setdefault("BEND_GPU_CACHE_DIR", f"{tmp_dir}/nvrtc")
        env.setdefault("CUDA_CACHE_PATH", f"{tmp_dir}/cuda-cache")
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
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
            raise RuntimeError(f"session EOF ({self.session_bin}) on {payload.get('cmd')}: {err[-500:]}")
        resp = json.loads(line)
        if not allow_error and not resp.get("ok", True):
            raise RuntimeError(f"session error ({self.session_bin}) on {payload.get('cmd')}: {resp}")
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
        return len(clean.encode("utf-8")) + (1 if add_bos else 0)

    def generate_mode(
        self,
        use_decjz: bool,
        max_total_tokens: int,
        max_think_tokens: int,
        max_answer_tokens: int,
        rf_suffix: str,
        stop_seqs: list[str] | None = None,
    ) -> dict[str, Any]:
        if use_decjz:
            return self._rpc({
                "cmd": "GENERATE",
                "max_tokens": max_think_tokens + max_answer_tokens,
                "max_think_tokens": max_think_tokens,
                "rf_toks": max_answer_tokens,
                "rf_suffix": rf_suffix,
                "stop_seqs": stop_seqs or [],
                "think": True,
            })
        # TRUE Vanilla Default: rf_toks=0 (NO DECJZ Stage-2 wrap-up), matched total ceiling
        return self._rpc({
            "cmd": "GENERATE",
            "max_tokens": max_total_tokens,
            "rf_toks": 0,
            "stop_seqs": stop_seqs or [],
            "think": True,
        })

    def generate(
        self,
        max_think_tokens: int,
        max_answer_tokens: int,
        rf_suffix: str = "<channel|>\n",
        stop_seqs: list[str] | None = None,
    ) -> dict[str, Any]:
        return self.generate_mode(
            use_decjz=True,
            max_total_tokens=max_think_tokens + max_answer_tokens,
            max_think_tokens=max_think_tokens,
            max_answer_tokens=max_answer_tokens,
            rf_suffix=rf_suffix,
            stop_seqs=stop_seqs,
        )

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


class MockArchSession(MockMinskySession):
    """Extended mock supporting `generate_mode(use_decjz=...)` for CPU-only regression tests."""

    def __init__(self, ctx_cap: int = 12288, scripted_replies: list[str] | None = None) -> None:
        super().__init__(ctx_cap=ctx_cap, scripted_replies=scripted_replies)
        self.generate_calls: list[dict[str, Any]] = []

    def generate_mode(
        self,
        use_decjz: bool,
        max_total_tokens: int,
        max_think_tokens: int,
        max_answer_tokens: int,
        rf_suffix: str,
        stop_seqs: list[str] | None = None,
    ) -> dict[str, Any]:
        self.generate_calls.append({
            "use_decjz": use_decjz,
            "max_total_tokens": max_total_tokens,
            "max_think_tokens": max_think_tokens,
            "max_answer_tokens": max_answer_tokens,
            "rf_suffix": rf_suffix,
            "stop_seqs": list(stop_seqs or []),
        })
        if self.gen_idx < len(self.scripted):
            txt = self.scripted[self.gen_idx]
        else:
            txt = "<|channel>thought\nDone.<channel|><done/>"
        self.gen_idx += 1

        # Simulate unclosed thought behavior honestly:
        #   - Under Vanilla (`use_decjz=False`), an unclosed thought has empty `answer_text` and `rf_triggered=False`
        #   - Under DECJZ (`use_decjz=True`), if scripted reply has `[SIM_RF]` marker, simulate rf_triggered=True
        rf_trig = False
        if "[SIM_RF]" in txt:
            if use_decjz:
                rf_trig = True
                ans = txt.split("[SIM_RF]", 1)[1]
                txt = txt.replace("[SIM_RF]", rf_suffix)
            else:
                ans = ""
                txt = txt.split("[SIM_RF]", 1)[0]
        else:
            ans = extract_visible_text(txt)

        cap = (max_think_tokens + max_answer_tokens) if use_decjz else max_total_tokens
        n = min(self._tok_est(txt), cap)
        self.pos = min(self.ctx_cap, self.pos + n)
        self.peak_pos = max(self.peak_pos, self.pos)
        return {
            "ok": True,
            "text": txt,
            "answer_text": ans,
            "tokens": n,
            "pos": self.pos,
            "peak_kv_pos": self.peak_pos,
            "stage2_triggered": rf_trig,
            "rf_triggered": rf_trig,
            "finish": "stop",
            "wall_ms": 5.0,
        }


def should_selective_rollback(
    cmd: str | None,
    exec_res: ExecResult | None,
    failed: bool,
    fail_reason: str,
    gen_tokens: int,
    obs_tokens: int,
    kv_bloat_threshold: int = 700,
    char_bloat_threshold: int = 1500,
) -> tuple[bool, str]:
    """Frozen Selective High-Bloat Rollback rule (`PREREG_ARCH_MATRIX.md` §2).

    Returns `(do_pop, gate_reason)`:
      1. NEVER roll back truncated drafts / malformed turns (`cmd is None`).
      2. NEVER roll back `exit_code == 127` (missing binary) or whitelisted `exit_code == 1` probes.
      3. Roll back ONLY genuine dead-end execution failures (`failed == True`) whose KV footprint
         exceeds `kv_bloat_threshold` (`gen_tokens + obs_tokens >= 700`) OR raw output bloat
         exceeds `char_bloat_threshold` (`len(stdout) + len(stderr) >= 1500`).
    """
    if cmd is None or exec_res is None:
        return False, "skip_truncated_or_no_cmd"
    if not failed:
        return False, "not_failed"
    if exec_res.exit_code == 127 and not exec_res.timed_out:
        return False, "skip_exit127_missing_bin"
    turn_kv_bloat = int(gen_tokens) + int(obs_tokens)
    raw_chars = len(exec_res.stdout) + len(exec_res.stderr)
    if turn_kv_bloat >= kv_bloat_threshold:
        return True, f"high_bloat_kv_{turn_kv_bloat}"
    if raw_chars >= char_bloat_threshold:
        return True, f"high_bloat_chars_{raw_chars}"
    return False, f"skip_low_bloat_kv{turn_kv_bloat}_chars{raw_chars}"


def run_task_arm(
    session: UnifiedMinskySession | MockArchSession,
    template: BackboneTemplate,
    task: dict[str, Any],
    arm_id: str,
    mode: str,
    max_turns: int,
    max_total_tokens: int,
    max_think_tokens: int,
    max_answer_tokens: int,
    cmd_timeout_s: int,
    verifier_timeout_s: int,
    obs_max_chars: int,
    diag_max_chars: int,
    min_turn_headroom: int,
    kv_bloat_threshold: int,
    char_bloat_threshold: int,
    run_log_dir: Path,
) -> dict[str, Any]:
    """Run one isolated `(task, arm_id)` trial with `mode in ('vanilla', 'decjz', 'selective_rb')`."""
    assert mode in ("vanilla", "decjz", "selective_rb"), mode
    use_decjz = mode in ("decjz", "selective_rb")
    use_selective_rb = (mode == "selective_rb")

    instruction = (Path(task["task_dir"]) / "instruction.md").read_text(encoding="utf-8")

    t_agent0 = time.perf_counter()
    trace: list[dict[str, Any]] = []
    seen_cmd_sigs: set[tuple[str, int, str]] = set()

    n_push = 0
    n_pop = 0
    n_commit = 0
    n_skipped_low_bloat = 0
    n_skipped_trunc = 0
    n_skipped_exit127 = 0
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
        arm=arm_id,
        cmd_timeout_s=cmd_timeout_s,
        verifier_timeout_s=verifier_timeout_s,
    ) as sb:
        try:
            init_pwd, init_ls = sb.initial_pwd, sb.initial_ls
            user_prompt = format_initial_user_prompt(task, instruction, init_pwd, init_ls)

            session.reset()
            ok_init, cur_pos, add0 = prefill_segments_checked(
                session,
                [
                    (f"{template.sys_open}{SYSTEM_PROMPT}{template.sys_close_user_open}", True, template.add_bos_initial),
                    (user_prompt, False, False),
                ],
                cur_pos=0,
                reserve_tokens=64,
            )
            if not ok_init:
                raise RuntimeError("Initial prompt exceeds ctx_cap")
            peak_kv_pos = max(peak_kv_pos, cur_pos)
            total_prefill_tokens += add0

            for turn in range(1, max_turns + 1):
                headroom = session.ctx_cap - cur_pos
                if headroom < min_turn_headroom:
                    stop_reason = "kv_exhausted"
                    break

                pos_checkpoint = cur_pos
                pushed = False
                if use_selective_rb:
                    pr = session.push(slot=0)
                    n_push += 1
                    pushed = True
                    push_latencies_us.append(float(pr.get("latency_us", 0.0)))
                    pos_checkpoint = int(pr.get("saved_pos", cur_pos))

                ok_m, cur_pos, add_m = prefill_segments_checked(
                    session,
                    [(template.user_close_asst_open, True, False)],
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

                avail = max(64, session.ctx_cap - cur_pos - 64)
                eff_total = min(max_total_tokens, avail)
                eff_ans = min(max_answer_tokens, max(64, eff_total - min(max_think_tokens, eff_total // 2)))
                eff_think = min(max_think_tokens, max(32, eff_total - eff_ans))

                gen = session.generate_mode(
                    use_decjz=use_decjz,
                    max_total_tokens=eff_total,
                    max_think_tokens=eff_think,
                    max_answer_tokens=eff_ans,
                    rf_suffix=template.rf_suffix,
                    stop_seqs=["</bash>", "<done/>"],
                )
                raw_text = str(gen.get("text", ""))
                gen_toks = int(gen.get("tokens", 0))
                cur_pos = int(gen.get("pos", cur_pos + gen_toks))
                peak_kv_pos = max(peak_kv_pos, cur_pos, int(gen.get("peak_kv_pos", cur_pos)))
                total_gen_tokens += gen_toks
                rf_triggered = bool(gen.get("stage2_triggered", gen.get("rf_triggered", False)))
                if rf_triggered:
                    stage2_triggers += 1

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

                # Case 1: Truncated draft / no command emitted.
                # Under Selective High-Bloat Rollback (`PREREG_ARCH_MATRIX.md` §2 Rule 1),
                # NEVER roll back partial drafts — commit cleanly so the model retains its draft!
                if cmd is None:
                    is_trunc = (str(gen.get("finish", "")) == "length")
                    fail_reason = "answer_truncated_no_close_tag" if is_trunc else "no_command_emitted"
                    step_rec["failure_reason"] = fail_reason
                    if pushed:
                        session.commit(slot=0)
                        n_commit += 1
                        n_skipped_trunc += 1
                        step_rec["rollback_gate"] = "skip_truncated_or_no_cmd"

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
                        [(template.asst_close_user_open, True, False), (msg_body, False, False)],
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

                do_pop = False
                gate_reason = "flat_mode"
                if use_selective_rb and pushed:
                    obs_preview = clip_observation(exec_res.stdout, exec_res.stderr, max_chars=obs_max_chars)
                    obs_toks = session.count_tokens(obs_preview, parse_special=False, add_bos=False)
                    do_pop, gate_reason = should_selective_rollback(
                        cmd=cmd,
                        exec_res=exec_res,
                        failed=failed,
                        fail_reason=fail_reason,
                        gen_tokens=gen_toks,
                        obs_tokens=obs_toks,
                        kv_bloat_threshold=kv_bloat_threshold,
                        char_bloat_threshold=char_bloat_threshold,
                    )
                    step_rec["rollback_gate"] = gate_reason
                    step_rec["obs_tokens_est"] = obs_toks
                    if failed and not do_pop:
                        if gate_reason == "skip_exit127_missing_bin":
                            n_skipped_exit127 += 1
                        else:
                            n_skipped_low_bloat += 1

                if do_pop and pushed:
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
                    if use_selective_rb and pushed:
                        session.commit(slot=0)
                        n_commit += 1

                    hdr = f"[Turn {turn} | exit={exec_res.exit_code}]\n"
                    cur_obs_cap = obs_max_chars
                    ok_u = False
                    add_u = 0
                    while cur_obs_cap >= 120:
                        obs = clip_observation(exec_res.stdout, exec_res.stderr, max_chars=cur_obs_cap)
                        ok_u, new_pos, add_u = prefill_segments_checked(
                            session,
                            [(template.asst_close_user_open, True, False), (hdr + obs, False, False)],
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
        verify_res = sb.verify_official(run_log_dir / arm_id / task["name"])

    traj_path = run_log_dir / arm_id / task["name"] / "trajectory.json"
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    traj_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")

    return {
        "arm_id": arm_id,
        "backbone": template.name,
        "mode": mode,
        "task": task["name"],
        "category": task["category"],
        "difficulty": task["difficulty"],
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
        "n_skipped_low_bloat": n_skipped_low_bloat,
        "n_skipped_trunc": n_skipped_trunc,
        "n_skipped_exit127": n_skipped_exit127,
        "evicted_kv_tokens": evicted_kv_tokens,
        "push_latencies_us": push_latencies_us,
        "pop_latencies_us": pop_latencies_us,
        "verifier_log_path": verify_res.get("verifier_log_path", ""),
        "trajectory_path": str(traj_path),
    }


def summarize_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    n_pass = sum(1 for r in rows if r["passed"])
    mean_kv = sum(float(r["peak_kv_pos"]) for r in rows) / n if n else 0.0
    mean_wall = sum(float(r["agent_wall_s"]) for r in rows) / n if n else 0.0
    kv_exh = sum(1 for r in rows if r.get("stop_reason") == "kv_exhausted")
    rt_err = sum(1 for r in rows if r.get("stop_reason") == "runtime_error")
    s2 = sum(int(r.get("stage2_triggers", 0)) for r in rows)
    n_push = sum(int(r.get("n_push", 0)) for r in rows)
    n_pop = sum(int(r.get("n_pop", 0)) for r in rows)
    evicted = sum(int(r.get("evicted_kv_tokens", 0)) for r in rows)
    pop_lats: list[float] = []
    for r in rows:
        pop_lats.extend(r.get("pop_latencies_us", []))
    pop_lats.sort()
    med_pop = pop_lats[len(pop_lats) // 2] if pop_lats else 0.0
    p95_pop = pop_lats[min(len(pop_lats) - 1, int(0.95 * len(pop_lats)))] if pop_lats else 0.0
    return {
        "n_tasks": n,
        "pass": n_pass,
        "acc_pct": round((n_pass / n) * 100.0, 2) if n else 0.0,
        "passed_tasks": [r["task"] for r in rows if r["passed"]],
        "mean_peak_kv": round(mean_kv, 1),
        "mean_agent_wall_s": round(mean_wall, 2),
        "kv_exhausted": kv_exh,
        "runtime_errors": rt_err,
        "stage2_triggers": s2,
        "total_pushes": n_push,
        "total_pops": n_pop,
        "total_evicted_kv_tokens": evicted,
        "median_pop_us": round(med_pop, 2),
        "p95_pop_us": round(p95_pop, 2),
    }


def compare_two_arms(base_rows: list[dict[str, Any]], treat_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    by_b = {r["task"]: r for r in base_rows}
    by_t = {r["task"]: r for r in treat_rows}
    tasks = [r["task"] for r in base_rows if r["task"] in by_t]
    n = len(tasks)
    a_pass = sum(1 for t in tasks if by_b[t]["passed"])
    b_pass = sum(1 for t in tasks if by_t[t]["passed"])
    b_only = [t for t in tasks if (not by_b[t]["passed"]) and by_t[t]["passed"]]
    a_only = [t for t in tasks if by_b[t]["passed"] and (not by_t[t]["passed"])]
    both_pass = [t for t in tasks if by_b[t]["passed"] and by_t[t]["passed"]]

    diffs = [(1.0 if by_t[t]["passed"] else 0.0) - (1.0 if by_b[t]["passed"] else 0.0) for t in tasks]
    acc_ci90 = paired_bootstrap_ci(diffs, alpha=0.10)
    mcnemar_p = exact_mcnemar_pvalue(len(b_only), len(a_only))

    kv_a = [float(by_b[t]["peak_kv_pos"]) for t in tasks]
    kv_b = [float(by_t[t]["peak_kv_pos"]) for t in tasks]
    kv_ci90 = paired_bootstrap_ratio_reduction_ci(kv_a, kv_b, alpha=0.10)

    w_a = [float(by_b[t]["agent_wall_s"]) for t in tasks]
    w_b = [float(by_t[t]["agent_wall_s"]) for t in tasks]
    wall_ci90 = paired_bootstrap_ratio_reduction_ci(w_a, w_b, alpha=0.10)

    net = b_pass - a_pass
    delta_pp = ((b_pass - a_pass) / n * 100.0) if n else 0.0
    gate_acc = (net >= 2) and (delta_pp >= 10.0 - 1e-9)
    gate_eff = (b_pass >= a_pass) and (kv_ci90["reduction_pct"] >= 25.0 or wall_ci90["reduction_pct"] >= 25.0)
    if gate_acc and gate_eff:
        verdict = "PASS_BOTH_ACCURACY_AND_EFFICIENCY"
    elif gate_acc:
        verdict = "PASS_ACCURACY_RESCUE"
    elif gate_eff:
        verdict = "PASS_EFFICIENCY_AT_PARITY"
    else:
        verdict = "FAIL_KILL_GATE"

    return {
        "comparison": label,
        "n_tasks": n,
        "base_pass": a_pass,
        "treat_pass": b_pass,
        "net_rescues": net,
        "delta_pp": round(delta_pp, 2),
        "b_only_wins": b_only,
        "a_only_losses": a_only,
        "both_pass": both_pass,
        "mcnemar_exact_p": round(mcnemar_p, 6),
        "acc_ci90": acc_ci90,
        "kv_reduction_pct": kv_ci90["reduction_pct"],
        "kv_ci90": kv_ci90,
        "wall_reduction_pct": wall_ci90["reduction_pct"],
        "wall_ci90": wall_ci90,
        "verdict": verdict,
    }


def _fmt_red(pct: float) -> str:
    return f"-{pct:.1f}%" if pct >= 0 else f"+{abs(pct):.1f}%"


def render_arch_matrix_report(master: dict[str, Any]) -> str:
    arms = master["arms"]
    comps = master["comparisons"]
    order = [
        ("gemma4_arm0_vanilla", "Gemma-4 26B-A4B (`Q4_K_XL`)", "Arm 0 — True Vanilla Default (`fold=0`, no DECJZ)"),
        ("gemma4_armA_decjz", "Gemma-4 26B-A4B (`Q4_K_XL`)", "Arm A — Minsky `DECJZ` + Fold (Run 2 ref)"),
        ("gemma4_armB_blind_rb", "Gemma-4 26B-A4B (`Q4_K_XL`)", "Arm B — Blind Auto-Rollback + `DECJZ` + Fold (Run 2 ref)"),
        ("gemma4_armC_selective_rb", "Gemma-4 26B-A4B (`Q4_K_XL`)", "Arm C — Selective High-Bloat Rollback + `DECJZ` + Fold"),
        ("qwen35_arm0_vanilla", "Qwen3.5-9B (`Q4_K_M`)", "Arm 0 — True Vanilla Default (no DECJZ)"),
        ("qwen35_armA_decjz", "Qwen3.5-9B (`Q4_K_M`)", "Arm A — Minsky `DECJZ`"),
        ("qwen35_armC_selective_rb", "Qwen3.5-9B (`Q4_K_M`)", "Arm C — Selective High-Bloat Rollback (`Q8_0` 14.25 MiB) + `DECJZ`"),
    ]
    lines = [
        "# 2-Backbone × Architectural-Mode 20-Task Matrix — Official Terminal-Bench 2.1",
        "",
        f"- **Timestamp (UTC):** `{master['timestamp_utc']}`",
        f"- **Frozen Manifest:** `tasks_20_manifest.json` (`sha256: {master['manifest_sha256']}`, `20` official `harborframework/terminal-bench-2.1` rootless Podman tasks)",
        f"- **Frozen Pre-Reg:** `PREREG_ARCH_MATRIX.md` (`sha256: {master['prereg_sha256']}`)",
        "- **Training / Cloud Spend:** **ZERO training / ZERO LoRA**, local RTX 3090 (`ctx_cap=12288`, `temp=0.0`), **`$0.00`** cloud spend.",
        "",
        "## 1. Master 2-Backbone × Mode Scoreboard",
        "",
        "| Backbone | Architectural Mode | Official Pass | Mean Peak KV | Mean Wall (s) | KV-Exh | Errs | DECJZ S2 | Physical POPs (Evicted KV, Med µs) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aid, bb, label in order:
        if aid not in arms:
            continue
        s = arms[aid]["summary"]
        pop_col = f"{s['total_pops']} ({s['total_evicted_kv_tokens']} tok, {s['median_pop_us']:.1f} µs)" if s["total_pops"] else "0"
        lines.append(
            f"| {bb} | {label} | **`{s['pass']}/{s['n_tasks']}` ({s['acc_pct']:.1f}%)** | "
            f"`{s['mean_peak_kv']:.1f}` | `{s['mean_agent_wall_s']:.2f}` | `{s['kv_exhausted']}` | "
            f"`{s['runtime_errors']}` | `{s['stage2_triggers']}` | {pop_col} |"
        )

    lines.extend([
        "",
        "## 2. Paired Comparisons (Verdict Gates v2 — Exact McNemar + Ratio-of-Means 90% Bootstrap CI)",
        "",
        "| Paired Comparison (Treat vs Base) | Pass (Base -> Treat) | Net Delta (90% CI) | McNemar `p` | Peak KV Delta (90% CI) | Wall Delta (90% CI) | B-only Wins / A-only Losses | Verdict |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ])
    for c in comps:
        bw = ", ".join(c["b_only_wins"]) if c["b_only_wins"] else "none"
        al = ", ".join(c["a_only_losses"]) if c["a_only_losses"] else "none"
        lines.append(
            f"| `{c['comparison']}` | `{c['base_pass']} -> {c['treat_pass']}` | "
            f"**`{c['net_rescues']:+d}` ({c['delta_pp']:+.1f} pp)** `[{c['acc_ci90']['lo']*100:+.1f}, {c['acc_ci90']['hi']*100:+.1f}]` | "
            f"`{c['mcnemar_exact_p']:.4f}` | "
            f"`{_fmt_red(c['kv_reduction_pct'])}` `[{c['kv_ci90']['lo']:+.1f}%, {c['kv_ci90']['hi']:+.1f}%]` | "
            f"`{_fmt_red(c['wall_reduction_pct'])}` `[{c['wall_ci90']['lo']:+.1f}%, {c['wall_ci90']['hi']:+.1f}%]` | "
            f"+`{bw}` / -`{al}` | **`{c['verdict']}`** |"
        )

    # Per-task pass matrix across all present arms
    present = [aid for aid, _, _ in order if aid in arms]
    short_hdr = {
        "gemma4_arm0_vanilla": "G4-Van",
        "gemma4_armA_decjz": "G4-DECJZ",
        "gemma4_armB_blind_rb": "G4-Blind",
        "gemma4_armC_selective_rb": "G4-SelRB",
        "qwen35_arm0_vanilla": "Q9-Van",
        "qwen35_armA_decjz": "Q9-DECJZ",
        "qwen35_armC_selective_rb": "Q9-SelRB",
    }
    lines.extend([
        "",
        "## 3. Per-Task Pass Matrix (20 Official Terminal-Bench 2.1 Tasks)",
        "",
        "| # | Task | Category | " + " | ".join(short_hdr[a] for a in present) + " |",
        "|---:|---|---|" + "|".join(["---:"] * len(present)) + "|",
    ])
    task_list = master["task_order"]
    for idx, tinfo in enumerate(task_list, 1):
        tname = tinfo["name"]
        cells = []
        for aid in present:
            by_t = {r["task"]: r for r in arms[aid]["per_task"]}
            r = by_t.get(tname)
            if not r:
                cells.append("—")
            else:
                cells.append("**PASS**" if r["passed"] else "fail")
        lines.append(f"| {idx} | `{tname}` | {tinfo['category']} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## SUMMARY",
        "",
    ])
    for c in comps:
        lines.append(
            f"- **`{c['comparison']}`:** `{c['base_pass']}/{c['n_tasks']} -> {c['treat_pass']}/{c['n_tasks']}` "
            f"(`{c['delta_pp']:+.1f} pp`, McNemar `p={c['mcnemar_exact_p']:.4f}`), "
            f"Peak KV `{_fmt_red(c['kv_reduction_pct'])}`, Wall `{_fmt_red(c['wall_reduction_pct'])}` -> **`{c['verdict']}`**."
        )
    lines.append(f"- **Receipts:** `results/arch_matrix_20task_receipt.json`, per-arm `results/<arm_id>_receipt.json`, `PREREG_ARCH_MATRIX.md`.")
    return "\n".join(lines) + "\n"


def _sha256_if_exists(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def load_run2_reference_arms(run2_path: Path) -> dict[str, dict[str, Any]]:
    if not run2_path.exists():
        return {}
    rec = json.loads(run2_path.read_text(encoding="utf-8"))
    rows_a = []
    rows_b = []
    for item in rec.get("per_task", []):
        ra = dict(item["arm_a"])
        ra.setdefault("category", item["category"])
        ra.setdefault("difficulty", item["difficulty"])
        ra["arm_id"] = "gemma4_armA_decjz"
        ra["backbone"] = "gemma4"
        ra["mode"] = "decjz"
        rows_a.append(ra)

        rb = dict(item["arm_b"])
        rb.setdefault("category", item["category"])
        rb.setdefault("difficulty", item["difficulty"])
        rb["arm_id"] = "gemma4_armB_blind_rb"
        rb["backbone"] = "gemma4"
        rb["mode"] = "blind_rb"
        rows_b.append(rb)
    return {
        "gemma4_armA_decjz": {
            "source": str(run2_path),
            "source_sha256": _sha256_if_exists(run2_path),
            "summary": summarize_arm(rows_a),
            "per_task": rows_a,
        },
        "gemma4_armB_blind_rb": {
            "source": str(run2_path),
            "source_sha256": _sha256_if_exists(run2_path),
            "summary": summarize_arm(rows_b),
            "per_task": rows_b,
        },
    }


def rebuild_master_receipt(
    manifest: dict[str, Any],
    manifest_p: Path,
    results_dir: Path,
    run2_ref_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    arms: dict[str, dict[str, Any]] = {}
    arms.update(load_run2_reference_arms(run2_ref_path))
    for arm_id in [
        "gemma4_arm0_vanilla",
        "gemma4_armC_selective_rb",
        "qwen35_arm0_vanilla",
        "qwen35_armA_decjz",
        "qwen35_armC_selective_rb",
    ]:
        rp = results_dir / f"{arm_id}_receipt.json"
        if rp.exists():
            data = json.loads(rp.read_text(encoding="utf-8"))
            arms[arm_id] = data

    comps: list[dict[str, Any]] = []
    pair_specs = [
        ("gemma4_arm0_vanilla", "gemma4_armA_decjz", "Gemma-4: DECJZ+Fold vs Vanilla Default"),
        ("gemma4_arm0_vanilla", "gemma4_armC_selective_rb", "Gemma-4: Selective Rollback+DECJZ+Fold vs Vanilla Default"),
        ("gemma4_armA_decjz", "gemma4_armC_selective_rb", "Gemma-4: Selective Rollback vs Flat DECJZ"),
        ("gemma4_armB_blind_rb", "gemma4_armC_selective_rb", "Gemma-4: Selective Rollback vs Blind Rollback"),
        ("qwen35_arm0_vanilla", "qwen35_armA_decjz", "Qwen3.5-9B: Minsky DECJZ vs Vanilla Default"),
        ("qwen35_arm0_vanilla", "qwen35_armC_selective_rb", "Qwen3.5-9B: Selective Rollback+DECJZ vs Vanilla Default"),
        ("qwen35_armA_decjz", "qwen35_armC_selective_rb", "Qwen3.5-9B: Selective Rollback vs Flat DECJZ"),
    ]
    for b_id, t_id, label in pair_specs:
        if b_id in arms and t_id in arms:
            if len(arms[b_id]["per_task"]) == len(arms[t_id]["per_task"]) and len(arms[b_id]["per_task"]) > 0:
                comps.append(compare_two_arms(arms[b_id]["per_task"], arms[t_id]["per_task"], label))

    master = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "prereg_sha256": _sha256_if_exists(ARCH_DIR / "PREREG_ARCH_MATRIX.md"),
        "manifest_sha256": _sha256_if_exists(manifest_p),
        "task_order": [{"idx": t["idx"], "name": t["name"], "category": t["category"]} for t in manifest["tasks"]],
        "arms": arms,
        "comparisons": comps,
    }
    master_p = results_dir / "arch_matrix_20task_receipt.json"
    master_p.write_text(json.dumps(master, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(render_arch_matrix_report(master), encoding="utf-8")
    return master


def main() -> None:
    ap = argparse.ArgumentParser(description="2-Backbone x Architectural-Mode 20-Task Terminal-Bench 2.1 Runner")
    ap.add_argument("--manifest", default=str(V2_DIR / "tasks_20_manifest.json"))
    ap.add_argument("--run2-ref", default=str(V2_DIR / "results/ab_20task_run2_receipt.json"))
    ap.add_argument("--arm-id", required=True, choices=[
        "gemma4_arm0_vanilla",
        "gemma4_armC_selective_rb",
        "qwen35_arm0_vanilla",
        "qwen35_armA_decjz",
        "qwen35_armC_selective_rb",
        "rebuild_only",
    ])
    ap.add_argument("--session-bin", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--ctx", type=int, default=12288)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--max-total-tokens", type=int, default=1280)
    ap.add_argument("--max-think-tokens", type=int, default=512)
    ap.add_argument("--max-answer-tokens", type=int, default=768)
    ap.add_argument("--cmd-timeout", type=int, default=45)
    ap.add_argument("--verifier-timeout", type=int, default=180)
    ap.add_argument("--obs-max-chars", type=int, default=2400)
    ap.add_argument("--diag-max-chars", type=int, default=420)
    ap.add_argument("--min-turn-headroom", type=int, default=1024)
    ap.add_argument("--kv-bloat-threshold", type=int, default=700)
    ap.add_argument("--char-bloat-threshold", type=int, default=1500)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mock-session", action="store_true")
    ap.add_argument("--results-dir", default=str(ARCH_DIR / "results"))
    ap.add_argument("--out-report", default=str(ARCH_DIR / "REPORT.md"))
    args = ap.parse_args()

    manifest_p = Path(args.manifest)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    run2_ref_p = Path(args.run2_ref)
    out_report_p = Path(args.out_report)

    if args.arm_id == "rebuild_only":
        master = rebuild_master_receipt(manifest, manifest_p, results_dir, run2_ref_p, out_report_p)
        print(f"[REBUILT] {len(master['arms'])} arms, {len(master['comparisons'])} comparisons -> {out_report_p}", flush=True)
        return

    arm_specs = {
        "gemma4_arm0_vanilla": (
            GEMMA4_TEMPLATE, "vanilla", "/tmp/gemma4_minsky_session",
            "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", [], "/var/tmp/eureka-gemma4-minsky",
        ),
        "gemma4_armC_selective_rb": (
            GEMMA4_TEMPLATE, "selective_rb", "/tmp/gemma4_minsky_session",
            "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", ["--fold"], "/var/tmp/eureka-gemma4-minsky",
        ),
        "qwen35_arm0_vanilla": (
            QWEN35_TEMPLATE, "vanilla", "/tmp/qwen35_minsky_session",
            "/home/omen/.local/share/models/Qwen3.5-9B-Q4_K_M.gguf", [], "/var/tmp/eureka-qwen-minsky",
        ),
        "qwen35_armA_decjz": (
            QWEN35_TEMPLATE, "decjz", "/tmp/qwen35_minsky_session",
            "/home/omen/.local/share/models/Qwen3.5-9B-Q4_K_M.gguf", [], "/var/tmp/eureka-qwen-minsky",
        ),
        "qwen35_armC_selective_rb": (
            QWEN35_TEMPLATE, "selective_rb", "/tmp/qwen35_minsky_session",
            "/home/omen/.local/share/models/Qwen3.5-9B-Q4_K_M.gguf", [], "/var/tmp/eureka-qwen-minsky",
        ),
    }
    template, mode, def_bin, def_model, extra_args, tmp_dir = arm_specs[args.arm_id]
    session_bin = args.session_bin or def_bin
    model_path = args.model or def_model

    tasks = manifest["tasks"]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    arm_receipt_p = results_dir / f"{args.arm_id}_receipt.json"
    run_log_dir = results_dir / "runs"
    run_log_dir.mkdir(parents=True, exist_ok=True)

    done_by_task: dict[str, dict[str, Any]] = {}
    if args.resume and arm_receipt_p.exists():
        prev = json.loads(arm_receipt_p.read_text(encoding="utf-8"))
        for row in prev.get("per_task", []):
            done_by_task[row["task"]] = row
        print(f"[RESUME] Loaded {len(done_by_task)} tasks for {args.arm_id}", flush=True)

    if args.mock_session:
        session: UnifiedMinskySession | MockArchSession = MockArchSession(ctx_cap=args.ctx)
    else:
        session = UnifiedMinskySession(
            session_bin=session_bin,
            model_path=model_path,
            ctx_cap=args.ctx,
            extra_args=extra_args,
            tmp_dir=tmp_dir,
        )

    t0 = time.time()
    try:
        for i, task in enumerate(tasks, 1):
            tname = task["name"]
            if tname in done_by_task:
                print(f"[{args.arm_id}] [{i:2d}/{len(tasks)}] SKIP (cached) {tname}", flush=True)
                continue
            print(f"[{args.arm_id}] [{i:2d}/{len(tasks)}] {tname} ({task['category']}, {task['difficulty']})...", flush=True)
            res = run_task_arm(
                session=session,
                template=template,
                task=task,
                arm_id=args.arm_id,
                mode=mode,
                max_turns=args.max_turns,
                max_total_tokens=args.max_total_tokens,
                max_think_tokens=args.max_think_tokens,
                max_answer_tokens=args.max_answer_tokens,
                cmd_timeout_s=args.cmd_timeout,
                verifier_timeout_s=args.verifier_timeout,
                obs_max_chars=args.obs_max_chars,
                diag_max_chars=args.diag_max_chars,
                min_turn_headroom=args.min_turn_headroom,
                kv_bloat_threshold=args.kv_bloat_threshold,
                char_bloat_threshold=args.char_bloat_threshold,
                run_log_dir=run_log_dir,
            )
            print(
                f"  -> pass={res['passed']} turns={res['turns']:2d} peak_kv={res['peak_kv_pos']:5d} "
                f"wall={res['agent_wall_s']:5.1f}s s2={res['stage2_triggers']:2d} "
                f"pops={res['n_pop']:2d} evict={res['evicted_kv_tokens']:5d} stop={res['stop_reason']}",
                flush=True,
            )
            done_by_task[tname] = res

            ordered = [done_by_task[t["name"]] for t in tasks if t["name"] in done_by_task]
            arm_rec = {
                "arm_id": args.arm_id,
                "backbone": template.name,
                "mode": mode,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "total_wall_s": round(time.time() - t0, 2),
                "prereg_sha256": _sha256_if_exists(ARCH_DIR / "PREREG_ARCH_MATRIX.md"),
                "manifest_sha256": _sha256_if_exists(manifest_p),
                "config": {
                    "model_path": model_path,
                    "session_bin": session_bin,
                    "session_bin_sha256": _sha256_if_exists(Path(session_bin)) if not args.mock_session else "",
                    "extra_args": extra_args,
                    "ctx_cap": session.ctx_cap,
                    "fold_enabled": session.fold_enabled,
                    "max_turns": args.max_turns,
                    "max_total_tokens": args.max_total_tokens,
                    "max_think_tokens": args.max_think_tokens,
                    "max_answer_tokens": args.max_answer_tokens,
                    "kv_bloat_threshold": args.kv_bloat_threshold,
                    "char_bloat_threshold": args.char_bloat_threshold,
                    "min_turn_headroom": args.min_turn_headroom,
                },
                "summary": summarize_arm(ordered),
                "per_task": ordered,
            }
            arm_receipt_p.write_text(json.dumps(arm_rec, indent=2) + "\n", encoding="utf-8")
            rebuild_master_receipt(manifest, manifest_p, results_dir, run2_ref_p, out_report_p)

        # Ensure final write even if all tasks were cached
        ordered = [done_by_task[t["name"]] for t in tasks if t["name"] in done_by_task]
        s = summarize_arm(ordered)
        print(
            f"\n[{args.arm_id} COMPLETE] pass={s['pass']}/{s['n_tasks']} ({s['acc_pct']:.1f}%) | "
            f"mean_kv={s['mean_peak_kv']:.1f} | mean_wall={s['mean_agent_wall_s']:.2f}s | "
            f"kv_exh={s['kv_exhausted']} | errs={s['runtime_errors']} | pops={s['total_pops']} (evict={s['total_evicted_kv_tokens']})",
            flush=True,
        )
    finally:
        session.close()


if __name__ == "__main__":
    main()
