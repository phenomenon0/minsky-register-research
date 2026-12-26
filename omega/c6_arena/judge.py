"""C6-ARENA Verdict Gates v2 statistical judge (paired CI90, McNemar, survivor-free).

Implements Astra Round 1 §18:
  - 4,000-resample paired bootstrap CI90 (seed 20261016, SplitMix64) at BOTH
    task-level (20 tasks) and width-group cluster sensitivity (5 widths).
  - Exact 1-sided AND 2-sided McNemar p-values on discordant pairs (w, l).
  - Survivor-bias-free censored restricted means (4,096 rows for T, 24.0 s for W)
    plus aggregate physical tokens/wall-s per verified solve (inf if 0 solves).
  - Deterministic Batcher non-model reference reported independently.
  - Classifier: PASS_POWER / PASS_SEARCH_EFFICIENCY / PASS_SILICON_ONLY /
                UNRESOLVED / KILL_POLICY / INVALID.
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

from tasks import (
    CANONICAL_MANIFEST_SHA256,
    batcher_reference_network,
    build_frozen_tasks,
)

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
    """Return (one_sided_p, two_sided_p) for exact binomial McNemar test."""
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
    """Return (point_mean, ci90_lo, ci90_hi) using 5th/95th percentile indices."""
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
    lo = reps[int(0.05 * n_resamples)]
    hi = reps[min(n_resamples - 1, int(0.95 * n_resamples))]
    return point, lo, hi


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
    beats_batcher = sum(1 for r in rows if r["public_ok"] and int(r["final_cost"]) < batcher_costs[r["task_id"]])
    disagreements = sum(1 for r in rows if r.get("public_hidden_disagreement"))
    return {
        "arm": run_obj["arm"], "campaign": camp, "n_tasks": len(rows),
        "solves": solves, "solve_rate": solves / max(1, len(rows)),
        "mean_gain": sum(float(r["gain"]) for r in rows) / max(1, len(rows)),
        "mean_final_cost": sum(int(r["final_cost"]) for r in rows) / max(1, len(rows)),
        "beats_batcher": beats_batcher,
        "public_hidden_disagreements": disagreements,
        "censored_restricted_mean": sum(cens_vals) / max(1, len(cens_vals)),
        "censored_vec": cens_vals,
        "tokens_per_solve": (tot_rows / solves) if solves > 0 else None,
        "wall_sec_per_solve": (tot_wall / solves) if solves > 0 else None,
    }


def compare_pair(a2: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    r2 = {r["task_id"]: r for r in a2["tasks"]}
    rb = {r["task_id"]: r for r in base["tasks"]}
    tids = sorted(r2.keys())
    if tids != sorted(rb.keys()):
        raise ValueError("Task pairing mismatch between arms")
    camp = a2["campaign"]
    censor = CENSOR_T_ROWS if camp == "T" else CENSOR_W_SEC

    s_diffs = [float(int(r2[t]["solved"]) - int(rb[t]["solved"])) for t in tids]
    g_diffs = [float(r2[t]["gain"]) - float(rb[t]["gain"]) for t in tids]
    widths = [int(r2[t]["width"]) for t in tids]
    wins = sum(1 for t in tids if r2[t]["solved"] and not rb[t]["solved"])
    losses = sum(1 for t in tids if rb[t]["solved"] and not r2[t]["solved"])
    p1, p2 = exact_mcnemar(wins, losses)

    ds_pt, ds_lo, ds_hi = paired_bootstrap_ci90(s_diffs)
    dg_pt, dg_lo, dg_hi = paired_bootstrap_ci90(g_diffs)
    _, wg_lo, wg_hi = paired_bootstrap_ci90(g_diffs, groups=widths)

    def _cvec(rmap: Dict[str, Dict[str, Any]]) -> List[float]:
        out = []
        for t in tids:
            r = rmap[t]
            v = r["first_solve_rows"] if camp == "T" else r["first_solve_sec"]
            out.append(float(v) if (r["solved"] and v is not None) else censor)
        return out

    eff_pt, eff_lo, eff_hi = paired_ratio_ci90(_cvec(r2), _cvec(rb))
    # V-G4 paired relative task-score preservation on nonnegative comparator gain
    g2_vec = [max(0.0, float(r2[t]["gain"])) for t in tids]
    gb_vec = [max(0.0, float(rb[t]["gain"])) for t in tids]
    vg4_pt, vg4_lo, vg4_hi = paired_ratio_ci90(g2_vec, gb_vec)
    strong_solve = (wins - losses >= 2) and (ds_lo > 0.0) and (p1 < 0.0125)
    strong_gain = (dg_lo >= 0.05)
    strong_eff = (eff_hi is not None and eff_hi <= 0.90)
    quality_preserved = (ds_lo >= -0.01) and (dg_lo >= -0.01) and (vg4_lo is None or vg4_lo >= 0.99)
    kill_loss = (ds_hi < 0.0 and p2 < 0.05) or (dg_hi <= -0.05) or (
        eff_pt is not None and eff_pt > 1.15 and not (strong_solve or strong_gain)
    )
    return {
        "vs_arm": base["arm"], "campaign": camp,
        "wins": wins, "losses": losses,
        "mcnemar_one_sided": p1, "mcnemar_two_sided": p2,
        "delta_solve": {"point": ds_pt, "ci90": [ds_lo, ds_hi]},
        "delta_gain": {"point": dg_pt, "ci90": [dg_lo, dg_hi], "width_cluster_ci90": [wg_lo, wg_hi]},
        "vg4_rel_score": {"point": vg4_pt, "ci90": [vg4_lo, vg4_hi]},
        "censored_effort_ratio": {"point": eff_pt, "ci90": [eff_lo, eff_hi]},
        "strong_solve": strong_solve, "strong_gain": strong_gain,
        "strong_eff": strong_eff, "quality_preserved": quality_preserved,
        "kill_loss": kill_loss,
    }


def evaluate_campaign(
    arm0: Dict[str, Any], arm1: Dict[str, Any], arm2: Dict[str, Any]
) -> Dict[str, Any]:
    tasks = build_frozen_tasks()
    batcher_costs = {t.task_id: len(batcher_reference_network(t)) for t in tasks}
    invalid_reasons: List[str] = []

    for obj in (arm0, arm1, arm2):
        if obj.get("manifest_sha256") != CANONICAL_MANIFEST_SHA256:
            invalid_reasons.append(f"{obj.get('arm')}: manifest_sha256 mismatch")
        if any(r.get("public_hidden_disagreement") for r in obj.get("tasks", [])):
            invalid_reasons.append(f"{obj.get('arm')}: public_vs_hidden disagreement")
        if obj["campaign"] == "T" and any(int(r["physical_decode_rows"]) > int(CENSOR_T_ROWS) for r in obj["tasks"]):
            invalid_reasons.append(f"{obj.get('arm')}: physical decode budget overrun")

    if invalid_reasons:
        return {"verdict": "INVALID", "invalid_reasons": invalid_reasons}

    s0 = _arm_summary(arm0, batcher_costs)
    s1 = _arm_summary(arm1, batcher_costs)
    s2 = _arm_summary(arm2, batcher_costs)
    c20 = compare_pair(arm2, arm0)
    c21 = compare_pair(arm2, arm1)
    c10 = compare_pair(arm1, arm0)

    is_canary = any(bool(o.get("MINI_CANARY_NOT_FINAL_GATE")) for o in (arm0, arm1, arm2))
    if is_canary:
        verdict = "MINI_CANARY_DIAGNOSTIC"
    elif c20["kill_loss"] or c21["kill_loss"]:
        verdict = "KILL_POLICY"
    elif (c20["strong_solve"] and c20["strong_gain"] and c21["strong_solve"] and c21["strong_gain"]):
        verdict = "PASS_POWER"
    elif (c20["quality_preserved"] and c21["quality_preserved"] and c20["strong_eff"] and c21["strong_eff"]):
        verdict = "PASS_SEARCH_EFFICIENCY"
    elif (c10["strong_solve"] or c10["strong_gain"] or c10["strong_eff"]) and not (c21["strong_solve"] or c21["strong_gain"]):
        verdict = "PASS_SILICON_ONLY"
    else:
        verdict = "UNRESOLVED"

    return {
        "verdict": verdict,
        "MINI_CANARY_NOT_FINAL_GATE": is_canary,
        "mock_dry_run_only": any(bool(o.get("mock_dry_run_only")) for o in (arm0, arm1, arm2)),
        "campaign": arm2["campaign"],
        "batcher_reference_solves": f"{len(tasks)}/{len(tasks)}",
        "summaries": {"arm0": s0, "arm1": s1, "arm2": s2},
        "comparisons": {"arm2_vs_arm0": c20, "arm2_vs_arm1": c21, "arm1_vs_arm0": c10},
    }


def render_summary_md(res: Dict[str, Any]) -> str:
    if res["verdict"] == "INVALID":
        return f"# C6-ARENA Verdict: INVALID\n\nReasons: {res.get('invalid_reasons')}\n\n## SUMMARY\nINVALID.\n"
    s = res["summaries"]
    c20, c21 = res["comparisons"]["arm2_vs_arm0"], res["comparisons"]["arm2_vs_arm1"]
    return (
        f"# C6-ARENA Campaign {res['campaign']} Verdict: `{res['verdict']}`\n\n"
        f"- Mock dry run: `{res['mock_dry_run_only']}` | Mini-canary: `{res['MINI_CANARY_NOT_FINAL_GATE']}`\n"
        f"- Non-model Batcher/Tournament reference: `{res['batcher_reference_solves']}`\n"
        f"- Arm 0 (`{s['arm0']['arm']}`): `{s['arm0']['solves']}/{s['arm0']['n_tasks']}` solves, mean gain `{s['arm0']['mean_gain']:.4f}`\n"
        f"- Arm 1 (`{s['arm1']['arm']}`): `{s['arm1']['solves']}/{s['arm1']['n_tasks']}` solves, mean gain `{s['arm1']['mean_gain']:.4f}`\n"
        f"- Arm 2 (`{s['arm2']['arm']}`): `{s['arm2']['solves']}/{s['arm2']['n_tasks']}` solves, mean gain `{s['arm2']['mean_gain']:.4f}`\n"
        f"- Arm 2 vs Arm 0: wins/losses `{c20['wins']}/{c20['losses']}`, McNemar 1s `{c20['mcnemar_one_sided']:.4f}`, dG `{c20['delta_gain']['point']:+.4f}`\n"
        f"- Arm 2 vs Arm 1: wins/losses `{c21['wins']}/{c21['losses']}`, McNemar 1s `{c21['mcnemar_one_sided']:.4f}`, dG `{c21['delta_gain']['point']:+.4f}`\n\n"
        f"## SUMMARY\nVerdict `{res['verdict']}` on Campaign {res['campaign']} (Arm 2 `{s['arm2']['solves']}/{s['arm2']['n_tasks']}` vs Arm 0 `{s['arm0']['solves']}/{s['arm0']['n_tasks']}` and Arm 1 `{s['arm1']['solves']}/{s['arm1']['n_tasks']}`).\n"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C6-ARENA Verdict Gates v2 Judge")
    ap.add_argument("--arm0", required=True)
    ap.add_argument("--arm1", required=True)
    ap.add_argument("--arm2", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args(argv)

    a0 = json.loads(Path(args.arm0).read_text(encoding="utf-8"))
    a1 = json.loads(Path(args.arm1).read_text(encoding="utf-8"))
    a2 = json.loads(Path(args.arm2).read_text(encoding="utf-8"))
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
