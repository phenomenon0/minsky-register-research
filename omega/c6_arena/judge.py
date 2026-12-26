"""C6-ARENA Verdict Gates v2 statistical judge (Astra Round 2 §4.5 hardened).

Implements frozen 2026-12-26-c6-power-arena.md §4:
  - Strict structural, provenance, cohort (20 unique manifest IDs), arm-identity,
    hidden-grade completeness, mock/dev rejection, budget, and outcome recomputation
    checks BEFORE issuing any architectural verdict.
  - 4,000-resample paired bootstrap CI90 (seed 20261016, SplitMix64) at BOTH
    task-level (20 tasks) and width-group cluster sensitivity (5 widths) for BOTH
    Delta_S and Delta_G.
  - Exact 1-sided AND 2-sided McNemar p-values on discordant pairs (w, l).
  - Survivor-bias-free right-censored restricted means AND cohort physical
    tokens-per-solve (Campaign T) / wall-per-solve (Campaign W) ratio CI90.
  - Explicit V-G4 quality-preservation CI90 + point-regression kill rule.
  - Final PASS_POWER requires BOTH Campaign T and Campaign W (`evaluate_dual_campaign`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from export_c11 import PINNED_HIDDEN_SUITE_SHA256
from tasks import (
    CANONICAL_MANIFEST_SHA256,
    MINI_CANARY_TASK_IDS,
    PINNED_C11_SO_SHA256,
    PREREG_SHA256,
    batcher_reference_network,
    build_frozen_tasks,
)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

BOOTSTRAP_N = 4000
BOOTSTRAP_SEED = 20261016
CENSOR_T_ROWS = 4096.0
CENSOR_W_SEC = 24.0


def _sm64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


def exact_mcnemar(wins: int, losses: int) -> Tuple[float, float]:
    n = wins + losses
    if n == 0:
        return 1.0, 1.0
    denom = float(1 << n)
    one_sided = sum(math.comb(n, k) for k in range(wins, n + 1)) / denom
    hi = max(wins, losses)
    two_sided = min(1.0, 2.0 * sum(math.comb(n, k) for k in range(hi, n + 1)) / denom)
    return one_sided, two_sided


def paired_bootstrap_ci90(
    diffs: Sequence[float],
    n_resamples: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
    groups: Optional[Sequence[int]] = None,
) -> Tuple[float, float, float]:
    k = len(diffs)
    if k == 0:
        return 0.0, 0.0, 0.0
    point = sum(diffs) / k
    st = seed & 0xFFFFFFFFFFFFFFFF
    reps: List[float] = []
    if groups is None:
        for _ in range(n_resamples):
            acc = 0.0
            for _j in range(k):
                st, r = _sm64(st)
                acc += diffs[r % k]
            reps.append(acc / k)
    else:
        uniq = sorted(set(groups))
        by_g = [[diffs[i] for i in range(k) if groups[i] == g] for g in uniq]
        ng = len(by_g)
        for _ in range(n_resamples):
            acc = 0.0
            cnt = 0
            for _j in range(ng):
                st, r = _sm64(st)
                vals = by_g[r % ng]
                acc += sum(vals)
                cnt += len(vals)
            reps.append(acc / max(1, cnt))
    reps.sort()
    return point, reps[int(0.05 * n_resamples)], reps[min(n_resamples - 1, int(0.95 * n_resamples))]


def paired_ratio_ci90(
    num: Sequence[float],
    den: Sequence[float],
    n_resamples: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    s_den = sum(den)
    if s_den <= 0.0:
        return None, None, None
    point = sum(num) / s_den
    k = len(num)
    st = seed & 0xFFFFFFFFFFFFFFFF
    reps: List[float] = []
    for _ in range(n_resamples):
        sn = 0.0
        sd = 0.0
        for _j in range(k):
            st, r = _sm64(st)
            idx = r % k
            sn += num[idx]
            sd += den[idx]
        reps.append(sn / sd if sd > 0.0 else float("inf"))
    reps.sort()
    return point, reps[int(0.05 * n_resamples)], reps[min(n_resamples - 1, int(0.95 * n_resamples))]


def cohort_cost_per_solve_ratio_ci90(
    cost2: Sequence[float], solve2: Sequence[int],
    costb: Sequence[float], solveb: Sequence[int],
    n_resamples: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Paired bootstrap CI90 for (sum(cost2)/sum(solve2)) / (sum(costb)/sum(solveb))."""
    s2, sb = sum(solve2), sum(solveb)
    if s2 <= 0 or sb <= 0 or sum(costb) <= 0.0:
        return None, None, None
    pt = (sum(cost2) / s2) / (sum(costb) / sb)
    k = len(cost2)
    st = seed & 0xFFFFFFFFFFFFFFFF
    reps: List[float] = []
    for _ in range(n_resamples):
        c2 = cb = 0.0
        n2 = nb = 0
        for _j in range(k):
            st, r = _sm64(st)
            idx = r % k
            c2 += cost2[idx]; n2 += solve2[idx]
            cb += costb[idx]; nb += solveb[idx]
        if n2 <= 0:
            reps.append(float("inf"))
        elif nb <= 0 or cb <= 0.0:
            reps.append(0.0)
        else:
            reps.append((c2 / n2) / (cb / nb))
    reps.sort()
    return pt, reps[int(0.05 * n_resamples)], reps[min(n_resamples - 1, int(0.95 * n_resamples))]


def _validate_arm_receipt(
    obj: Dict[str, Any], expected_arm: str, expected_campaign: str,
    is_canary: bool, allow_mock: bool,
) -> List[str]:
    errs: List[str] = []
    label = obj.get("arm", "unknown")
    if label != expected_arm:
        errs.append(f"{label}: expected arm '{expected_arm}'")
    if obj.get("campaign") != expected_campaign:
        errs.append(f"{label}: campaign mismatch ({obj.get('campaign')} != {expected_campaign})")
    if obj.get("manifest_sha256") != CANONICAL_MANIFEST_SHA256:
        errs.append(f"{label}: manifest_sha256 mismatch")
    if obj.get("prereg_sha256") != PREREG_SHA256:
        errs.append(f"{label}: missing or mismatched prereg_sha256")
    if obj.get("hidden_suite_sha256") != PINNED_HIDDEN_SUITE_SHA256:
        errs.append(f"{label}: missing or mismatched hidden_suite_sha256")
    if obj.get("c11_evidence_so_sha256") != PINNED_C11_SO_SHA256:
        errs.append(f"{label}: missing or mismatched c11_evidence_so_sha256")
    if obj.get("DEV_SMOKE_ONLY"):
        errs.append(f"{label}: DEV_SMOKE_ONLY cannot enter scoring")
    if obj.get("mock_dry_run_only") and not allow_mock:
        errs.append(f"{label}: mock_dry_run_only cannot earn live architectural verdict")

    rows = obj.get("tasks", [])
    tids = [r.get("task_id") for r in rows]
    if len(tids) != len(set(tids)):
        errs.append(f"{label}: duplicate task_ids detected")
    expected_tasks = {t.task_id: t for t in build_frozen_tasks()}
    expected_ids = set(MINI_CANARY_TASK_IDS) if is_canary else set(expected_tasks.keys())
    if set(tids) != expected_ids:
        errs.append(f"{label}: task cohort mismatch (got {len(tids)}, expected {len(expected_ids)})")

    for r in rows:
        tid = r.get("task_id")
        t = expected_tasks.get(tid)
        if t is None:
            errs.append(f"{label}: unknown task_id {tid}")
            continue
        if r.get("hidden_ok") is not True and r.get("hidden_ok") is not False:
            errs.append(f"{label}:{tid}: missing hidden_ok result (None forbidden)")
        if r.get("hidden_history_all_ok") is not True:
            errs.append(f"{label}:{tid}: hidden_history_all_ok must be True")
        if r.get("public_hidden_disagreement"):
            errs.append(f"{label}:{tid}: public_vs_hidden disagreement")

        phys_raw = r.get("physical_decode_rows")
        if not _is_strict_int(phys_raw) or phys_raw <= 0:
            errs.append(f"{label}:{tid}: physical_decode_rows must be a strict int > 0")
            continue
        phys = int(phys_raw)
        if expected_campaign == "T" and phys > int(CENSOR_T_ROWS):
            errs.append(f"{label}:{tid}: physical_decode_rows overrun")

        wall_raw = r.get("wall_sec")
        if not _is_finite_num(wall_raw) or float(wall_raw) <= 0.0:
            errs.append(f"{label}:{tid}: wall_sec must be finite > 0.0")
            continue
        wall_val = float(wall_raw)

        ssr = r.get("session_stats_reconcile")
        if not isinstance(ssr, dict):
            errs.append(f"{label}:{tid}: missing session_stats_reconcile")
        else:
            sp_r, sm_r = ssr.get("physical_decode_rows"), ssr.get("meter_decode")
            if not _is_strict_int(sp_r) or not _is_strict_int(sm_r) or sp_r != phys or sm_r != phys or sm_r < 0:
                errs.append(f"{label}:{tid}: session_stats_reconcile mismatch ({ssr} vs {phys})")
            su_r, spad_r = ssr.get("useful_tokens"), ssr.get("padding_rows")
            if su_r is not None or spad_r is not None:
                if not _is_strict_int(su_r) or not _is_strict_int(spad_r) or su_r < 0 or spad_r < 0 or (su_r + spad_r) != phys:
                    errs.append(f"{label}:{tid}: invalid session_stats_reconcile useful/padding ({ssr})")

        # Independent outcome & improvement-history recomputation (Astra R2/R2C §4.7)
        fc_raw = r.get("final_cost")
        if not _is_strict_int(fc_raw) or fc_raw < 0:
            errs.append(f"{label}:{tid}: final_cost must be strict int >= 0")
            continue
        fc = int(fc_raw)
        recomp_solved = bool(r.get("public_ok") is True and r.get("hidden_ok") is True and r.get("hidden_history_all_ok") is True and fc <= t.target_cost)
        if bool(r.get("solved")) != recomp_solved:
            errs.append(f"{label}:{tid}: solved mismatch vs recomputed ({r.get('solved')} != {recomp_solved})")
        gain_raw = r.get("gain")
        recomp_gain = (t.start_cost - fc) / float(t.start_cost)
        if not _is_finite_num(gain_raw) or abs(float(gain_raw) - recomp_gain) > 1e-4:
            errs.append(f"{label}:{tid}: gain missing, non-finite, or mismatched vs recomputed")

        vi_raw = r.get("verified_improvements")
        if not _is_strict_int(vi_raw) or vi_raw < 0:
            errs.append(f"{label}:{tid}: missing or invalid strict int verified_improvements")
            vi_cnt = -1
        else:
            vi_cnt = int(vi_raw)
            if fc < t.start_cost and vi_cnt < 1:
                errs.append(f"{label}:{tid}: improved final_cost={fc} < start_cost={t.start_cost} requires verified_improvements >= 1")
        hist = r.get("incumbent_history")
        if not isinstance(hist, list) or len(hist) < 1:
            errs.append(f"{label}:{tid}: missing non-empty incumbent_history")
        elif vi_cnt >= 0 and len(hist) - 1 != vi_cnt:
            errs.append(f"{label}:{tid}: verified_improvements={vi_cnt} != len(incumbent_history)-1 ({len(hist)-1})")

        fsr = r.get("first_solve_rows")
        fss = r.get("first_solve_sec")
        if fsr is not None:
            if not _is_strict_int(fsr) or fsr <= 0 or fsr > phys or (expected_campaign == "T" and fsr > int(CENSOR_T_ROWS)):
                errs.append(f"{label}:{tid}: invalid first_solve_rows={fsr} (phys={phys})")
        if fss is not None:
            if not _is_finite_num(fss) or float(fss) <= 0.0 or float(fss) > wall_val:
                errs.append(f"{label}:{tid}: invalid/non-finite first_solve_sec={fss} (wall={wall_val})")
            elif expected_campaign == "W" and float(fss) > CENSOR_W_SEC:
                errs.append(f"{label}:{tid}: first_solve_sec exceeded 24.000s deadline")
        if recomp_solved:
            if fsr is None:
                errs.append(f"{label}:{tid}: missing first_solve_rows for solved task")
            if fss is None:
                errs.append(f"{label}:{tid}: missing first_solve_sec for solved task")

        if label == "arm2_omega":
            w232 = r.get("witnesses_232b_accepted")
            if not _is_strict_int(w232) or w232 <= 0:
                errs.append(f"{label}:{tid}: arm2_omega missing checked 232B witnesses")
            txc = r.get("tx_commits")
            txf = r.get("tx_commit_files")
            req_imps = max(vi_cnt, 1 if fc < t.start_cost else 0)
            if not _is_strict_int(txc) or txc < 0 or txc < req_imps:
                errs.append(f"{label}:{tid}: missing/insufficient durable LlbOmegaTx tx_commits ({txc} < {req_imps})")
            elif not isinstance(txf, list) or len(txf) < txc:
                errs.append(f"{label}:{tid}: missing durable tx_commit_files evidence")
            elif not all(isinstance(p, str) and bool(p.strip()) for p in txf):
                errs.append(f"{label}:{tid}: tx_commit_files contains null or non-string path")
    return errs


def _arm_summary(run_obj: Dict[str, Any], batcher_costs: Dict[str, int]) -> Dict[str, Any]:
    rows = run_obj["tasks"]
    camp = run_obj["campaign"]
    censor = CENSOR_T_ROWS if camp == "T" else CENSOR_W_SEC
    solves = sum(1 for r in rows if r["solved"])
    tot_rows = sum(int(r["physical_decode_rows"]) for r in rows)
    tot_wall = sum(float(r["wall_sec"]) for r in rows)
    cens_vals = [
        float(r["first_solve_rows"] if camp == "T" else r["first_solve_sec"])
        if (r["solved"] and (r["first_solve_rows"] if camp == "T" else r["first_solve_sec"]) is not None)
        else censor
        for r in rows
    ]
    beats_batcher = sum(
        1 for r in rows if r["public_ok"] and r.get("hidden_ok") is True and int(r["final_cost"]) < batcher_costs[r["task_id"]]
    )
    return {
        "arm": run_obj["arm"], "campaign": camp, "n_tasks": len(rows),
        "solves": solves, "solve_rate": solves / max(1, len(rows)),
        "mean_gain": sum(float(r["gain"]) for r in rows) / max(1, len(rows)),
        "mean_final_cost": sum(int(r["final_cost"]) for r in rows) / max(1, len(rows)),
        "beats_batcher": beats_batcher,
        "public_hidden_disagreements": sum(1 for r in rows if r.get("public_hidden_disagreement")),
        "censored_restricted_mean": sum(cens_vals) / max(1, len(cens_vals)),
        "tokens_per_solve": (tot_rows / solves) if solves > 0 else None,
        "wall_sec_per_solve": (tot_wall / solves) if solves > 0 else None,
    }


def compare_pair(a2: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    r2 = {r["task_id"]: r for r in a2["tasks"]}
    rb = {r["task_id"]: r for r in base["tasks"]}
    tids = sorted(r2.keys())
    camp = a2["campaign"]
    censor = CENSOR_T_ROWS if camp == "T" else CENSOR_W_SEC

    s2_vec = [int(bool(r2[t]["solved"])) for t in tids]
    sb_vec = [int(bool(rb[t]["solved"])) for t in tids]
    s_diffs = [float(s2_vec[i] - sb_vec[i]) for i in range(len(tids))]
    g_diffs = [float(r2[t]["gain"]) - float(rb[t]["gain"]) for t in tids]
    widths = [int(r2[t]["width"]) for t in tids]
    wins = sum(1 for i in range(len(tids)) if s2_vec[i] == 1 and sb_vec[i] == 0)
    losses = sum(1 for i in range(len(tids)) if sb_vec[i] == 1 and s2_vec[i] == 0)
    p1, p2 = exact_mcnemar(wins, losses)

    ds_pt, ds_lo, ds_hi = paired_bootstrap_ci90(s_diffs)
    _, ws_lo, ws_hi = paired_bootstrap_ci90(s_diffs, groups=widths)
    dg_pt, dg_lo, dg_hi = paired_bootstrap_ci90(g_diffs)
    _, wg_lo, wg_hi = paired_bootstrap_ci90(g_diffs, groups=widths)

    def _cvec(rmap: Dict[str, Dict[str, Any]]) -> List[float]:
        return [
            float(rmap[t]["first_solve_rows"] if camp == "T" else rmap[t]["first_solve_sec"])
            if (rmap[t]["solved"] and (rmap[t]["first_solve_rows"] if camp == "T" else rmap[t]["first_solve_sec"]) is not None)
            else censor
            for t in tids
        ]

    # Campaign T: cohort physical tokens per solve ratio; Campaign W: cohort wall per solve + censored time ratio
    cost2 = [float(r2[t]["physical_decode_rows"] if camp == "T" else r2[t]["wall_sec"]) for t in tids]
    costb = [float(rb[t]["physical_decode_rows"] if camp == "T" else rb[t]["wall_sec"]) for t in tids]
    coh_pt, coh_lo, coh_hi = cohort_cost_per_solve_ratio_ci90(cost2, s2_vec, costb, sb_vec)
    cen_pt, cen_lo, cen_hi = paired_ratio_ci90(_cvec(r2), _cvec(rb))

    # V-G4 paired relative task-score preservation (gain); undefined if baseline denominator == 0
    g2_vec = [max(0.0, float(r2[t]["gain"])) for t in tids]
    gb_vec = [max(0.0, float(rb[t]["gain"])) for t in tids]
    vg4_pt, vg4_lo, vg4_hi = paired_ratio_ci90(g2_vec, gb_vec)
    vg4_defined = vg4_pt is not None

    eff_pt, eff_hi = (coh_pt, coh_hi) if camp == "T" else (cen_pt, cen_hi)
    strong_solve = (wins - losses >= 2) and (ds_lo > 0.0) and (p1 < 0.0125)
    strong_gain = (dg_lo >= 0.05)
    strong_eff = (eff_hi is not None and eff_hi <= 0.90)
    quality_preserved = (ds_lo >= -0.01) and (dg_lo >= -0.01) and (not vg4_defined or (vg4_lo is not None and vg4_lo >= 0.99))
    vg4_point_kill = vg4_defined and (vg4_pt < 0.99) and not (strong_solve or strong_gain)
    kill_loss = (
        (ds_hi < 0.0 and p2 < 0.05)
        or (dg_hi <= -0.05)
        or vg4_point_kill
        or (eff_pt is not None and eff_pt > 1.15 and not (strong_solve or strong_gain))
    )
    return {
        "vs_arm": base["arm"], "campaign": camp,
        "wins": wins, "losses": losses,
        "mcnemar_one_sided": p1, "mcnemar_two_sided": p2,
        "delta_solve": {"point": ds_pt, "ci90": [ds_lo, ds_hi], "width_cluster_ci90": [ws_lo, ws_hi]},
        "delta_gain": {"point": dg_pt, "ci90": [dg_lo, dg_hi], "width_cluster_ci90": [wg_lo, wg_hi]},
        "vg4_rel_score": {"defined": vg4_defined, "point": vg4_pt, "ci90": [vg4_lo, vg4_hi]},
        "cohort_cost_per_solve_ratio": {"point": coh_pt, "ci90": [coh_lo, coh_hi]},
        "censored_effort_ratio": {"point": cen_pt, "ci90": [cen_lo, cen_hi]},
        "strong_solve": strong_solve, "strong_gain": strong_gain,
        "strong_eff": strong_eff, "quality_preserved": quality_preserved,
        "kill_loss": kill_loss,
    }


def evaluate_campaign(
    arm0: Dict[str, Any], arm1: Dict[str, Any], arm2: Dict[str, Any],
    *, expected_campaign: Optional[str] = None, allow_mock_diagnostic: bool = False,
) -> Dict[str, Any]:
    tasks = build_frozen_tasks()
    batcher_costs = {t.task_id: len(batcher_reference_network(t)) for t in tasks}
    is_canary = any(bool(o.get("MINI_CANARY_NOT_FINAL_GATE")) for o in (arm0, arm1, arm2))
    camp = expected_campaign if expected_campaign is not None else str(arm2.get("campaign", ""))
    if camp not in ("T", "W"):
        return {"verdict": "INVALID", "invalid_reasons": [f"invalid campaign '{camp}'"]}

    invalid_reasons: List[str] = []
    for obj, exp_arm in ((arm0, "arm0_flat"), (arm1, "arm1_bon"), (arm2, "arm2_omega")):
        invalid_reasons.extend(
            _validate_arm_receipt(obj, exp_arm, camp, is_canary, allow_mock=(is_canary or allow_mock_diagnostic))
        )
    if invalid_reasons:
        return {"verdict": "INVALID", "invalid_reasons": invalid_reasons}

    s0 = _arm_summary(arm0, batcher_costs)
    s1 = _arm_summary(arm1, batcher_costs)
    s2 = _arm_summary(arm2, batcher_costs)
    c20 = compare_pair(arm2, arm0)
    c21 = compare_pair(arm2, arm1)
    c10 = compare_pair(arm1, arm0)

    is_mock = any(bool(o.get("mock_dry_run_only")) for o in (arm0, arm1, arm2))
    eff_pass = bool(c20["quality_preserved"] and c21["quality_preserved"] and c20["strong_eff"] and c21["strong_eff"])
    power_pass = bool(c20["strong_solve"] and c20["strong_gain"] and c21["strong_solve"] and c21["strong_gain"])
    if is_canary:
        verdict = "MINI_CANARY_DIAGNOSTIC"
    elif c20["kill_loss"] or c21["kill_loss"]:
        verdict = "KILL_POLICY"
    elif power_pass:
        verdict = "SINGLE_CAMPAIGN_POWER_PASS"
    elif eff_pass:
        verdict = "PASS_SEARCH_EFFICIENCY"
    elif (c10["strong_solve"] or c10["strong_gain"] or c10["strong_eff"]) and not (c21["strong_solve"] or c21["strong_gain"]):
        verdict = "PASS_SILICON_ONLY"
    else:
        verdict = "UNRESOLVED"

    return {
        "verdict": verdict,
        "MINI_CANARY_NOT_FINAL_GATE": is_canary,
        "mock_dry_run_only": is_mock,
        "campaign": camp,
        "power_pass": power_pass,
        "efficiency_pass": eff_pass,
        "batcher_reference_solves": f"{len(tasks)}/{len(tasks)}",
        "summaries": {"arm0": s0, "arm1": s1, "arm2": s2},
        "comparisons": {"arm2_vs_arm0": c20, "arm2_vs_arm1": c21, "arm1_vs_arm0": c10},
    }


def evaluate_dual_campaign(
    t_arm0: Dict[str, Any], t_arm1: Dict[str, Any], t_arm2: Dict[str, Any],
    w_arm0: Dict[str, Any], w_arm1: Dict[str, Any], w_arm2: Dict[str, Any],
) -> Dict[str, Any]:
    """Authoritative Verdict Gates v2 classifier requiring distinct Campaign T AND Campaign W."""
    rt = evaluate_campaign(t_arm0, t_arm1, t_arm2, expected_campaign="T", allow_mock_diagnostic=False)
    rw = evaluate_campaign(w_arm0, w_arm1, w_arm2, expected_campaign="W", allow_mock_diagnostic=False)
    if rt["verdict"] == "INVALID" or rw["verdict"] == "INVALID":
        return {"verdict": "INVALID", "campaign_T": rt, "campaign_W": rw}
    if rt["verdict"] == "MINI_CANARY_DIAGNOSTIC" or rw["verdict"] == "MINI_CANARY_DIAGNOSTIC":
        return {"verdict": "MINI_CANARY_DIAGNOSTIC", "campaign_T": rt, "campaign_W": rw}
    if rt["verdict"] == "KILL_POLICY" or rw["verdict"] == "KILL_POLICY":
        verdict = "KILL_POLICY"
    elif rt["power_pass"] and rw["power_pass"]:
        verdict = "PASS_POWER"
    elif rt["efficiency_pass"] and rw["efficiency_pass"]:
        # Astra R2B §4.2: BOTH Campaign T AND Campaign W must independently pass strong_eff <= 0.90!
        verdict = "PASS_SEARCH_EFFICIENCY"
    elif rt["verdict"] == "PASS_SILICON_ONLY" or rw["verdict"] == "PASS_SILICON_ONLY":
        verdict = "PASS_SILICON_ONLY"
    else:
        verdict = "UNRESOLVED"
    return {"verdict": verdict, "campaign_T": rt, "campaign_W": rw}


def render_summary_md(res: Dict[str, Any]) -> str:
    if res["verdict"] == "INVALID":
        return f"# C6-ARENA Verdict: INVALID\n\nReasons: {res.get('invalid_reasons')}\n\n## SUMMARY\nINVALID.\n"
    if "campaign_T" in res:
        return (
            f"# C6-ARENA Dual-Campaign Verdict: `{res['verdict']}`\n\n"
            f"- Campaign T: `{res['campaign_T']['verdict']}`\n"
            f"- Campaign W: `{res['campaign_W']['verdict']}`\n\n"
            f"## SUMMARY\nDual-campaign verdict `{res['verdict']}`.\n"
        )
    s = res["summaries"]
    c20, c21 = res["comparisons"]["arm2_vs_arm0"], res["comparisons"]["arm2_vs_arm1"]
    return (
        f"# C6-ARENA Campaign {res['campaign']} Verdict: `{res['verdict']}`\n\n"
        f"- Mock: `{res['mock_dry_run_only']}` | Mini-canary: `{res['MINI_CANARY_NOT_FINAL_GATE']}`\n"
        f"- Non-model Batcher/Tournament reference: `{res['batcher_reference_solves']}`\n"
        f"- Arm 0: `{s['arm0']['solves']}/{s['arm0']['n_tasks']}`, gain `{s['arm0']['mean_gain']:.4f}`\n"
        f"- Arm 1: `{s['arm1']['solves']}/{s['arm1']['n_tasks']}`, gain `{s['arm1']['mean_gain']:.4f}`\n"
        f"- Arm 2: `{s['arm2']['solves']}/{s['arm2']['n_tasks']}`, gain `{s['arm2']['mean_gain']:.4f}`\n"
        f"- Arm 2 vs Arm 0: `{c20['wins']}/{c20['losses']}`, p1=`{c20['mcnemar_one_sided']:.4f}`, dG=`{c20['delta_gain']['point']:+.4f}`\n"
        f"- Arm 2 vs Arm 1: `{c21['wins']}/{c21['losses']}`, p1=`{c21['mcnemar_one_sided']:.4f}`, dG=`{c21['delta_gain']['point']:+.4f}`\n\n"
        f"## SUMMARY\nVerdict `{res['verdict']}` on Campaign {res['campaign']}.\n"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C6-ARENA Verdict Gates v2 Judge")
    ap.add_argument("--arm0", required=True)
    ap.add_argument("--arm1", required=True)
    ap.add_argument("--arm2", required=True)
    ap.add_argument("--w-arm0", default=None)
    ap.add_argument("--w-arm1", default=None)
    ap.add_argument("--w-arm2", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args(argv)

    a0 = json.loads(Path(args.arm0).read_text(encoding="utf-8"))
    a1 = json.loads(Path(args.arm1).read_text(encoding="utf-8"))
    a2 = json.loads(Path(args.arm2).read_text(encoding="utf-8"))
    if args.w_arm0 and args.w_arm1 and args.w_arm2:
        res = evaluate_dual_campaign(
            a0, a1, a2,
            json.loads(Path(args.w_arm0).read_text(encoding="utf-8")),
            json.loads(Path(args.w_arm1).read_text(encoding="utf-8")),
            json.loads(Path(args.w_arm2).read_text(encoding="utf-8")),
        )
    else:
        res = evaluate_campaign(a0, a1, a2)
    txt = json.dumps(res, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
    else:
        print(txt)
    if args.md_out:
        Path(args.md_out).write_text(render_summary_md(res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
