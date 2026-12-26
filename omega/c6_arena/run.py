"""C6-ARENA 3-arm + 6-ablation comparator-network optimization runner.

Supports BOTH:
  - Live Astra §11.2 JSONL session (`--session-cmd "..."`)
  - Deterministic zero-GPU CI mock (`--mock-session`, strictly tagged MOCK_DRY_RUN_ONLY)

Enforces physical decode-row charging (B*D per burst, zero abort refund),
strict comparator-count ratchet, C11 LlbEvidenceStore + 232 B checked network
witnesses, and post-hoc disjoint hidden C11 grading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from export_c11 import grade_candidate_hidden_c11, hidden_suite_sha256
from network_oracle import (
    OracleResult,
    parse_and_apply_proposal,
    verify_network,
)
from tasks import (
    CANONICAL_MANIFEST_SHA256,
    PREREG_SHA256,
    ArenaTask,
    Comparator,
    build_dev_smoke_tasks,
    build_frozen_tasks,
    build_mini_canary_tasks,
    encode_network_hex,
    manifest_sha256,
)

DEFAULT_SEED = 20261016
DEFAULT_BANK_SEED = 0x51600128
CTX_CAP = 12288
CAMPAIGN_T_ROWS = 4096
CAMPAIGN_W_SEC = 24.0


@dataclass(frozen=True)
class ArmConfig:
    name: str
    B: int
    D: int
    temperature: float
    use_ratchet: bool
    use_agency: bool
    use_repulsive: bool
    use_cex_feedback: bool
    use_c11_witness: bool
    alpha: float = 0.35


ARM_CONFIGS: Dict[str, ArmConfig] = {
    "arm0_flat":  ArmConfig("arm0_flat",  1, 128, 0.7, True,  False, False, True,  False, 0.0),
    "arm1_bon":   ArmConfig("arm1_bon",   8, 128, 0.7, False, False, False, False, False, 0.0),
    "arm2_omega": ArmConfig("arm2_omega", 8, 128, 0.7, True,  True,  True,  True,  True,  0.35),
    "a2_r":       ArmConfig("a2_r",       8, 128, 0.7, True,  False, False, True,  True,  0.0),
    "a2_h":       ArmConfig("a2_h",       8, 128, 0.7, True,  True,  False, True,  True,  0.35),
    "a2_g":       ArmConfig("a2_g",       8, 128, 0.0, True,  True,  True,  True,  True,  0.35),
    "a2_e":       ArmConfig("a2_e",       8, 128, 0.7, True,  True,  True,  False, True,  0.35),
    "a2_t":       ArmConfig("a2_t",       8, 128, 0.7, True,  True,  True,  True,  False, 0.35),
    "a2_b4":      ArmConfig("a2_b4",      4, 256, 0.7, True,  True,  True,  True,  True,  0.35),
}


def build_prompt(
    task: ArenaTask,
    cur_net: Tuple[Comparator, ...],
    feedback: Sequence[str],
) -> str:
    """Anti-gaming uniform prompt: NEVER contains Batcher constructions."""
    ranks_s = ",".join(str(r) for r in task.ranks)
    fb_block = "\n".join(feedback[-4:]) if feedback else "None yet."
    return (
        f"Optimize a {task.width}-wire comparator network for '{task.family}' "
        f"(ascending output ranks: {ranks_s}).\n"
        f"Current verified network ({len(cur_net)} comps, target <= {task.target_cost}):\n"
        f"{encode_network_hex(cur_net)}\n"
        f"Recent feedback:\n{fb_block}\n"
        "Respond ONLY with <=8 edit commands (DELETE a b | REPLACE a b <hex> | "
        "INSERT pos <hex> | FULL <hex>) ending with END.\n"
    )


class LiveSessionClient:
    """Astra §11.2 JSONL session protocol client."""

    def __init__(self, cmd: str) -> None:
        self._proc = subprocess.Popen(
            cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Live session closed unexpectedly: {err[:300]}")
        resp = json.loads(line)
        if resp.get("error"):
            raise RuntimeError(f"Session error: {resp['error']}")
        return resp

    def prefill(self, text: str) -> int:
        r = self._rpc({"cmd": "PREFILL", "text": text})
        return int(r.get("n_tokens", max(1, len(text) // 4)))

    def set_agency_bank(self, B: int, alpha: float, seed: int = DEFAULT_BANK_SEED) -> None:
        self._rpc({"cmd": "SET_AGENCY_BANK", "B": B, "alpha": alpha, "seed": seed})

    def generate_batch(
        self, batch_id: str, B: int, D: int, temps: List[float], seed: int
    ) -> Dict[str, Any]:
        return self._rpc({
            "cmd": "GENERATE_BATCH", "batch_id": batch_id, "B": B, "D": D,
            "temperature": temps, "seed": seed, "stop_seqs": ["\nEND"], "return_ids": True,
        })

    def promote_lane(self, batch_id: str, lane: int, accepted_prefix: int) -> None:
        self._rpc({
            "cmd": "PROMOTE_LANE", "batch_id": batch_id,
            "lane": lane, "accepted_prefix": accepted_prefix,
        })

    def abort_batch(self, batch_id: str) -> None:
        self._rpc({"cmd": "ABORT_BATCH", "batch_id": batch_id})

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
    """Deterministic zero-GPU CI session (ALWAYS tagged MOCK_DRY_RUN_ONLY)."""

    is_mock = True

    def __init__(self, arm: ArmConfig, task: ArenaTask) -> None:
        self._arm = arm
        self._task = task
        self._cur_net = task.start_network
        self._alpha = 0.0
        self._round = 0

    def prefill(self, text: str) -> int:
        # Track current network presented in prompt (Arm 1 resets to start each round!)
        for ln in text.splitlines():
            s = ln.strip()
            if len(s) >= 2 and len(s) % 2 == 0 and all(c in "0123456789abcdef" for c in s):
                self._cur_net = tuple((int(s[k], 16), int(s[k + 1], 16)) for k in range(0, len(s), 2))
                break
        return max(16, len(text) // 4)

    def set_agency_bank(self, B: int, alpha: float, seed: int = DEFAULT_BANK_SEED) -> None:
        self._alpha = alpha

    def generate_batch(
        self, batch_id: str, B: int, D: int, temps: List[float], seed: int
    ) -> Dict[str, Any]:
        self._round += 1
        cur = self._cur_net
        lanes: List[Dict[str, Any]] = []
        n_c = len(cur)
        for lane in range(B):
            h = hashlib.sha256(
                f"{self._task.task_id}|{self._arm.name}|{self._round}|{lane}|{seed}|{self._alpha:.2f}".encode()
            ).digest()
            v = int.from_bytes(h[:4], "little")
            # Produce realistic mixture of valid single/double deletions, malformed edits, and broken cuts
            if v % 11 == 0:
                txt = "BOGUS_OP 1 2\nEND"
            elif n_c > 2:
                # Agency + repulsive explores distinct deletion spans; stock B=1/BoN repeats more
                span = 1 + ((v >> 4) % (3 if self._alpha > 0.0 else 2))
                idx = (v + lane * (3 if self._alpha > 0.0 else 1)) % max(1, n_c - span)
                txt = f"DELETE {idx} {idx + span}\nEND"
            else:
                txt = "DELETE 0 0\nEND"
            used = min(D, max(8, len(txt) // 2 + 4))
            lanes.append({"lane": lane, "text": txt, "accepted_length": used, "finish_reason": "stop"})
        return {"batch_id": batch_id, "lanes": lanes, "physical_rows": B * D}

    def promote_lane(self, batch_id: str, lane: int, accepted_prefix: int) -> None:
        pass

    def abort_batch(self, batch_id: str) -> None:
        pass

    def close(self) -> None:
        pass


def run_task_arm(
    task: ArenaTask,
    arm: ArmConfig,
    campaign: str,
    session_cmd: Optional[str],
    mock_session: bool,
    base_seed: int,
    run_hidden: bool,
) -> Dict[str, Any]:
    if not mock_session and not session_cmd:
        raise ValueError("Must specify either --session-cmd or --mock-session")
    t_start = time.monotonic()
    budget_rows = CAMPAIGN_T_ROWS if campaign == "T" else 10**9
    budget_sec = CAMPAIGN_W_SEC if campaign == "W" else 1e9

    client: Any = (
        MockSessionClient(arm, task) if mock_session else LiveSessionClient(session_cmd or "")
    )
    incumbent = task.start_network
    inc_res = verify_network(task, incumbent)
    assert inc_res.ok, f"starting network invalid on {task.task_id}"
    best_ever = incumbent
    best_ever_res = inc_res

    world_epoch = 1
    world_cid = c11br.c11_cid_from_domain("c6_arena.world", f"{task.task_id}|e1".encode())
    feedback: List[str] = []
    seen_trajs, seen_cids, seen_verified_cids, seen_failed_cids = set(), set(), set(), set()
    incumbent_history: List[Dict[str, Any]] = [
        {"round": 0, "cost": len(incumbent), "depth": inc_res.depth, "cid": inc_res.cid_hex}
    ]
    phys_rows = useful_toks = pad_rows = prefill_toks = ctx_used = rounds = 0
    verified_improvements = neutral_depth_improvements = 0
    cex_recorded = cex_reused = repeated_failures = total_failures = 0
    witnesses_232b = exec_errors = repulsive_triggers = 0
    verify_wall_sec = tx_wall_sec = 0.0
    first_solve_rows: Optional[int] = None
    first_solve_sec: Optional[float] = None
    events: List[Dict[str, Any]] = []

    try:
        if arm.use_agency:
            client.set_agency_bank(arm.B, arm.alpha, DEFAULT_BANK_SEED)

        while True:
            elapsed = time.monotonic() - t_start
            if campaign == "W" and elapsed >= budget_sec:
                break
            burst_rows = arm.B * arm.D
            if campaign == "T" and phys_rows + burst_rows > budget_rows:
                break

            rounds += 1
            base_net = incumbent if arm.use_ratchet else task.start_network
            active_fb = feedback if arm.use_cex_feedback else []
            if active_fb:
                cex_reused += sum(1 for ln in active_fb[-4:] if "Refuted " in ln)
            prompt = build_prompt(task, base_net, active_fb)
            if ctx_used + len(prompt) // 3 + burst_rows > CTX_CAP or not arm.use_ratchet or rounds == 1:
                pt = client.prefill(prompt)
                prefill_toks += pt
                ctx_used = pt

            bid = f"{task.task_id}_{arm.name}_r{rounds}"
            temps = [arm.temperature] * arm.B
            r_seed = (base_seed + task.index * 1009 + rounds * 37) & 0x7FFFFFFF
            batch = client.generate_batch(bid, arm.B, arm.D, temps, r_seed)
            # Charge full physical B*D rows unconditionally (never refund aborts/padding!)
            phys_rows += burst_rows
            lanes = batch.get("lanes", [])

            t_ver0 = time.monotonic()
            # Per-round C11 evidence partition (prevents 64-witness exhaustion across rounds)
            ev_store = (
                c11br.C11AuthoritativeEvidenceStore(
                    problem_id=task.canonical_row(), world_cid=world_cid, world_epoch=world_epoch
                )
                if arm.use_c11_witness else None
            )

            best_round: Optional[Tuple[int, int, str, int, int, Tuple[Comparator, ...], OracleResult]] = None
            round_cex: List[str] = []

            for lrec in lanes:
                lane = int(lrec["lane"])
                txt = str(lrec.get("text", ""))
                fin = str(lrec.get("finish_reason", ""))
                acc_len = int(lrec.get("accepted_length", arm.D))
                useful_toks += min(arm.D, max(0, acc_len))
                pad_rows += max(0, arm.D - acc_len)
                seen_trajs.add(txt)

                # If live session stripped matched "\nEND" stop_seq, restore terminator ONLY on stop!
                parse_txt = txt
                if fin == "stop" and not parse_txt.rstrip().endswith("END"):
                    parse_txt = parse_txt.rstrip() + "\nEND"
                pr = parse_and_apply_proposal(parse_txt, base_net, task.width)
                if not pr.ok:
                    exec_errors += 1
                    if ev_store is not None:
                        ev_store.ingest_raw(
                            claim_id=0, witness_id=lane,
                            kind=c11br.C11EvidenceKind.EXEC_ERROR,
                        )
                    continue

                ores = verify_network(task, pr.network)
                seen_cids.add(ores.cid_hex)
                if ores.ok:
                    seen_verified_cids.add(ores.cid_hex)
                    if ev_store is not None:
                        sp = c11br.C11NetworkGoalSpec.from_comps(
                            ev_store.problem_cid, task.width, task.rank_mask,
                            task.target_cost, task.family_id, pr.network,
                        )
                        ev_store.build_and_ingest_network_witness(
                            sp, c11br.C11CheckerKind.NETWORK_CORRECT,
                            witness_id=lane, request_id=rounds * 16 + lane,
                        )
                        witnesses_232b += 1
                    key = (ores.n_comps, ores.depth, ores.cid_hex, lane, acc_len, pr.network, ores)
                    if best_round is None or key[:3] < best_round[:3]:
                        best_round = key
                else:
                    total_failures += 1
                    if ores.cid_hex in seen_failed_cids:
                        repeated_failures += 1
                    else:
                        seen_failed_cids.add(ores.cid_hex)
                    cex_recorded += 1
                    if ev_store is not None:
                        sp = c11br.C11NetworkGoalSpec.from_comps(
                            ev_store.problem_cid, task.width, task.rank_mask,
                            task.target_cost, task.family_id, pr.network,
                        )
                        ev_store.build_and_ingest_network_witness(
                            sp, c11br.C11CheckerKind.NETWORK_COUNTEREXAMPLE,
                            witness_id=lane, input_mask=ores.failing_input_mask,
                            expected_mask=ores.expected_mask, observed_mask=ores.observed_mask,
                            request_id=rounds * 16 + lane,
                        )
                        witnesses_232b += 1
                    round_cex.append(
                        f"Refuted {ores.n_comps}-comp candidate on bin={ores.failing_input_mask:0{task.width}b} "
                        f"(exp={ores.expected_mask:x} obs={ores.observed_mask:x})"
                    )
            verify_wall_sec += time.monotonic() - t_ver0

            # Deadline check before publication (discard unfinished wall batch; keep charge!)
            now_elapsed = time.monotonic() - t_start
            if campaign == "W" and now_elapsed > budget_sec:
                client.abort_batch(bid)
                break

            t_tx0 = time.monotonic()
            promoted = False
            if best_round is not None:
                cand_cost, cand_depth, cand_cid, win_lane, win_len, cand_net, cand_ores = best_round
                if cand_cost < best_ever_res.n_comps:
                    best_ever = cand_net
                    best_ever_res = cand_ores
                if arm.use_ratchet and cand_cost < len(incumbent):
                    client.promote_lane(bid, win_lane, win_len)
                    incumbent = cand_net
                    inc_res = cand_ores
                    world_epoch += 1
                    world_cid = c11br.c11_cid_from_domain(
                        "c6_arena.world", f"{task.task_id}|e{world_epoch}|{cand_cid}".encode()
                    )
                    ctx_used += win_len
                    verified_improvements += 1
                    promoted = True
                    incumbent_history.append({
                        "round": rounds, "cost": cand_cost, "depth": cand_depth, "cid": cand_cid,
                    })
                    feedback.append(f"Round {rounds}: ACCEPTED {cand_cost} comps (depth {cand_depth}).")
                else:
                    if arm.use_ratchet and cand_cost == len(incumbent) and cand_depth < inc_res.depth:
                        neutral_depth_improvements += 1
                    client.abort_batch(bid)
            else:
                client.abort_batch(bid)
                if arm.use_repulsive:
                    repulsive_triggers += 1
                if round_cex:
                    feedback.append(f"Round {rounds}: " + round_cex[0])
            tx_wall_sec += time.monotonic() - t_tx0

            cur_best_cost = len(incumbent) if arm.use_ratchet else best_ever_res.n_comps
            if first_solve_rows is None and cur_best_cost <= task.target_cost:
                first_solve_rows = phys_rows
                first_solve_sec = now_elapsed
            events.append({"round": rounds, "promoted": promoted, "best_cost": cur_best_cost, "rows": phys_rows})
    finally:
        client.close()

    wall_sec = time.monotonic() - t_start
    final_net = incumbent if arm.use_ratchet else best_ever
    final_res = verify_network(task, final_net)
    hidden_ok: Optional[bool] = None
    hidden_disagreement = False
    if run_hidden:
        hg = grade_candidate_hidden_c11(task, final_net)
        hidden_ok = hg.ok
        hidden_disagreement = (bool(final_res.ok) != bool(hg.ok))

    solved = bool(final_res.ok and (hidden_ok is not False) and final_res.n_comps <= task.target_cost)
    gain = (task.start_cost - final_res.n_comps) / float(task.start_cost)
    return {
        "task_id": task.task_id, "width": task.width, "family": task.family,
        "arm": arm.name, "campaign": campaign,
        "start_cost": task.start_cost, "target_cost": task.target_cost,
        "final_cost": final_res.n_comps, "final_depth": final_res.depth,
        "final_hex": encode_network_hex(final_net), "final_cid": final_res.cid_hex,
        "public_ok": final_res.ok, "hidden_ok": hidden_ok,
        "public_hidden_disagreement": hidden_disagreement,
        "solved": solved, "gain": round(gain, 6),
        "physical_decode_rows": phys_rows, "useful_tokens": useful_toks,
        "padding_rows": pad_rows, "prefill_tokens": prefill_toks,
        "wall_sec": round(wall_sec, 6), "rounds": rounds,
        "first_solve_rows": first_solve_rows, "first_solve_sec": first_solve_sec,
        "distinct_trajectories": len(seen_trajs), "distinct_networks": len(seen_cids),
        "distinct_verified": len(seen_verified_cids),
        "verified_improvements": verified_improvements,
        "verified_improvements_per_1024_rows": round(verified_improvements * 1024.0 / max(1, phys_rows), 6),
        "neutral_depth_improvements": neutral_depth_improvements,
        "repeated_failure_rate": round(repeated_failures / max(1, total_failures), 6),
        "counterexamples_recorded": cex_recorded,
        "counterexamples_reused": cex_reused,
        "witnesses_232b_accepted": witnesses_232b,
        "exec_errors": exec_errors, "repulsive_triggers": repulsive_triggers,
        "verify_wall_sec": round(verify_wall_sec, 6),
        "tx_wall_sec": round(tx_wall_sec, 6),
        "verify_wall_frac": round(verify_wall_sec / max(1e-9, wall_sec), 6),
        "tx_wall_frac": round(tx_wall_sec / max(1e-9, wall_sec), 6),
        "incumbent_history": incumbent_history, "events_count": len(events),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C6-ARENA Comparator-Network Runner")
    ap.add_argument("--arm", choices=sorted(ARM_CONFIGS.keys()), required=True)
    ap.add_argument("--campaign", choices=("T", "W"), default="T")
    ap.add_argument("--session-cmd", default=None)
    ap.add_argument("--mock-session", action="store_true")
    ap.add_argument("--mini-canary", action="store_true",
                    help="3-task diagnostic canary (sort_n8, median_n9, extrema_n10; MINI_CANARY_NOT_FINAL_GATE)")
    ap.add_argument("--dev-smoke", action="store_true",
                    help="Disjoint n in {6,7} dev-width smoke (DEV_SMOKE_ONLY)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--limit-tasks", type=int, default=20)
    ap.add_argument("--run-hidden-grade", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    msha = manifest_sha256()
    if msha != CANONICAL_MANIFEST_SHA256:
        raise RuntimeError(f"Manifest SHA-256 mismatch: {msha} != {CANONICAL_MANIFEST_SHA256}")
    if args.mini_canary:
        tasks = build_mini_canary_tasks()
    elif args.dev_smoke:
        tasks = build_dev_smoke_tasks()
    else:
        tasks = build_frozen_tasks()[: args.limit_tasks]
    arm_cfg = ARM_CONFIGS[args.arm]

    rows = [
        run_task_arm(t, arm_cfg, args.campaign, args.session_cmd, args.mock_session, args.seed, args.run_hidden_grade)
        for t in tasks
    ]
    out_obj = {
        "schema": "c6_arena_run.v1",
        "mock_dry_run_only": bool(args.mock_session),
        "MINI_CANARY_NOT_FINAL_GATE": bool(args.mini_canary),
        "DEV_SMOKE_ONLY": bool(args.dev_smoke),
        "prereg_sha256": PREREG_SHA256,
        "manifest_sha256": msha,
        "hidden_suite_sha256": hidden_suite_sha256() if args.run_hidden_grade else None,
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
