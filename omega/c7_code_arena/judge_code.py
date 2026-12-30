"""C7-CODE Verdict Gates v2 Statistical Judge (Dual-Campaign, 6-Domain Diverse Arena).

Implements Verdict Gates v2 (`~/agent-lib/entries/verdict-gates-v2.md`) and Astra Round 2
hardened anti-cheating / meter-reconciliation checks for C7-CODE (`c7_code_arena_run.v1`):
  - Strict structural, provenance, cohort (24 unique tasks across 6 domains, or 6-task
    1-per-domain calibration canary), arm-identity, offline hidden-grade completeness
    (for C11: BOTH `gcc -O3` AND `clang-21` ASan/UBSan booleans required), workspace CID
    re-verification, mock/dev/self-grade rejection, and server STATS meter reconciliation.
  - Hidden-grounded normalized test-pass gain `G_i = min(public_progress_i, hidden_eff_frac_i)`
    anchoring untouched starter repos at `0.0`, full public+hidden solves at `1.0`, and
    blocking public-test overfitting (`hidden_passed == 0 -> G_i == 0.0`).
  - 4,000-resample paired bootstrap CI90 (`seed = 20261016`, SplitMix64) at BOTH task level
    (`N = 24`) and domain-cluster level (`6` engineering domains) for `Delta_S` and `Delta_G`.
  - Exact 1-sided and 2-sided McNemar p-values on discordant solve pairs `(wins, losses)`
    plus explicit flip ledger (`verdict-gates-v2.md` §2).
  - Survivor-bias-free right-censored restricted mean effort (`first_public_pass_{rows,sec}`
    credited ONLY when `solved == True`, otherwise censored at budget) and cohort
    cost-per-solve ratio CI90.
  - Dual-campaign authoritative classifier (`evaluate_dual_campaign`) requiring distinct
    Campaign T (matched physical decode rows) AND Campaign W (matched wall-clock seconds):
    `PASS_POWER`, `PASS_EFFICIENCY`, `PASS_SILICON_ONLY`, `UNRESOLVED`, `KILL_POLICY`,
    `CANARY_DIAGNOSTIC`, or `INVALID`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

if __package__:
    from .patch_engine import workspace_digest
    from .schema import DOMAINS, CodeTask
else:
    from patch_engine import workspace_digest  # type: ignore
    from schema import DOMAINS, CodeTask  # type: ignore


BOOTSTRAP_N = 4000
BOOTSTRAP_SEED = 20261016
DEFAULT_CENSOR_T_ROWS = 4096.0
DEFAULT_CENSOR_W_SEC = 30.0
DEFAULT_ARM_TRIO: Tuple[str, str, str] = ("arm0_flat", "arm1_bon", "arm2_omega")
DURABLE_TX_ARMS = frozenset({
    "arm2_omega", "arm2_omega_b2", "arm2_omega_d512", "arm2_omega_d1024",
    "arm2_omega_d1792", "arm2_omega_d2048", "arm2_omega_d3072", "arm2_omega_d4096",
    "arm2_omega_v22", "a2_w4_v22", "a2_nl_v22",
    "a2_r", "a2_h", "a2_r_d3072", "a2_h_d3072",
})
WITNESS_232B_ARMS = frozenset({
    "arm2_omega", "arm2_omega_b2", "arm2_omega_d512", "arm2_omega_d1024",
    "arm2_omega_d1792", "arm2_omega_d2048", "arm2_omega_d3072", "arm2_omega_d4096",
    "arm2_omega_v22", "a2_w4_v22", "a2_nl_v22",
    "a2_r", "a2_h", "a2_t", "a2_r_d3072", "a2_h_d3072",
})
REGISTERED_ARM_GEOMETRY: Dict[str, Dict[str, Any]] = {
    "arm0_flat":       {"B": 1, "serial_generate": True},
    "arm0_flat_d512":  {"B": 1, "serial_generate": True},
    "arm0_flat_d1024": {"B": 1, "serial_generate": True},
    "arm0_flat_d1792": {"B": 1, "serial_generate": True},
    "arm0_flat_d2048": {"B": 1, "serial_generate": True},
    "arm0_flat_d3072": {"B": 1, "serial_generate": True},
    "arm0_flat_d4096": {"B": 1, "serial_generate": True},
    "arm1_bon":        {"B": 4, "serial_generate": False},
    "arm1_bon_b2":     {"B": 2, "serial_generate": False},
    "arm1_bon_d512":   {"B": 4, "serial_generate": False},
    "arm1_bon_d1024":  {"B": 4, "serial_generate": False},
    "arm1_bon_d1792":  {"B": 4, "serial_generate": False},
    "arm1_bon_d2048":  {"B": 4, "serial_generate": False},
    "arm1_bon_d3072":  {"B": 4, "serial_generate": False},
    "arm1_bon_d4096":  {"B": 4, "serial_generate": False},
    "arm2_omega":      {"B": 4, "serial_generate": False},
    "arm2_omega_b2":   {"B": 2, "serial_generate": False},
    "arm2_omega_d512": {"B": 4, "serial_generate": False},
    "arm2_omega_d1024":{"B": 4, "serial_generate": False},
    "arm2_omega_d1792":{"B": 4, "serial_generate": False},
    "arm2_omega_d2048":{"B": 4, "serial_generate": False},
    "arm2_omega_d3072":{"B": 4, "serial_generate": False},
    "arm2_omega_d4096":{"B": 4, "serial_generate": False},
    "a2_r":            {"B": 4, "serial_generate": False},
    "a2_h":            {"B": 4, "serial_generate": False},
    "a2_t":            {"B": 4, "serial_generate": False},
    "a2_r_d3072":      {"B": 4, "serial_generate": False},
    "a2_h_d3072":      {"B": 4, "serial_generate": False},
    "arm0_flat_v22":   {"B": 1, "serial_generate": False, "D": 3072, "chunk_steps": 512, "compact_grammar": True, "loop_retire": True},
    "arm1_bon_v22":    {"B": 4, "serial_generate": False, "D": 3072, "chunk_steps": 512, "compact_grammar": True, "loop_retire": True},
    "arm2_omega_v22":  {"B": 4, "serial_generate": False, "D": 3072, "chunk_steps": 512, "compact_grammar": True, "loop_retire": True, "adaptive_width": True, "use_ledger": True, "use_pareto_alt": True},
    "a2_w4_v22":       {"B": 4, "serial_generate": False, "D": 3072, "chunk_steps": 512, "compact_grammar": True, "loop_retire": True, "adaptive_width": False, "use_ledger": True, "use_pareto_alt": True},
    "a2_nl_v22":       {"B": 4, "serial_generate": False, "D": 3072, "chunk_steps": 512, "compact_grammar": True, "loop_retire": True, "adaptive_width": True, "use_ledger": False, "use_pareto_alt": False},
}


def _is_serial_arm(run_obj: Mapping[str, Any]) -> bool:
    """Derive serial B=1 control status from arm_config geometry (Astra P0-04 + Pre-A3 P0-1)."""
    cfg = run_obj.get("arm_config")
    if isinstance(cfg, Mapping):
        if _is_strict_int(cfg.get("B")):
            return int(cfg["B"]) == 1
        if isinstance(cfg.get("serial_generate"), bool):
            return bool(cfg["serial_generate"])
    arm = str(run_obj.get("arm", ""))
    return arm == "arm0_flat" or arm.startswith("arm0_flat_")


def _oecp2_domain_cid_bytes(domain: str, payload: bytes) -> bytes:
    """Exact bit-for-bit match to C11 llb_cid_from_domain() in host/llb_oecp2.h."""
    dom_b = domain.encode("utf-8")
    h = hashlib.sha256()
    h.update(b"LLB-OECP2-CID-v1")
    h.update(len(dom_b).to_bytes(4, "little"))
    h.update(dom_b)
    h.update(len(payload).to_bytes(8, "little"))
    h.update(payload)
    return h.digest()


def _oecp2_domain_cid(domain: str, payload: str) -> bytes:
    return _oecp2_domain_cid_bytes(domain, payload.encode("utf-8"))


def _extract_commit_witness_workspace_cid(commit_path: Path, raw_c: bytes) -> Tuple[Optional[bytes], Optional[str]]:
    """Verify full immutable CAS chain: OMCM0002 -> redo_fs_obj_cid -> witness_232b.bin -> workspace_cid[168:200]."""
    redo_cid = raw_c[624:656]
    if redo_cid == b"\x00" * 32:
        return None, "zero redo_fs_obj_cid"
    meta_dir = commit_path.parent.parent
    redo_path = meta_dir / "objects" / redo_cid.hex()
    if not redo_path.is_file():
        return None, f"missing CAS redo manifest {redo_path}"
    redo_raw = redo_path.read_bytes()
    if len(redo_raw) != 143376:
        return None, f"unexpected redo manifest size {len(redo_raw)} != 143376"
    if _oecp2_domain_cid_bytes("omega.obj.v1", redo_raw) != redo_cid:
        return None, "redo manifest CAS CID mismatch"
    rmagic = int.from_bytes(redo_raw[0:8], "little")
    n_ent = int.from_bytes(redo_raw[8:12], "little")
    if rmagic != 0x4F4D524430303031 or n_ent == 0 or n_ent > 256:
        return None, f"corrupt redo manifest header (magic={hex(rmagic)}, n_entries={n_ent})"
    for i in range(n_ent):
        base = 16 + i * 560
        ent = redo_raw[base : base + 560]
        rel = ent[0:256].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
        if rel != "witness_232b.bin":
            continue
        wsz = int.from_bytes(ent[264:272], "little")
        bcid = ent[272:304]
        if wsz != 232:
            return None, f"witness_232b.bin size {wsz} != 232"
        w_path = meta_dir / "objects" / bcid.hex()
        if not w_path.is_file():
            return None, f"missing CAS witness object {w_path}"
        w_raw = w_path.read_bytes()
        if len(w_raw) != 232 or _oecp2_domain_cid_bytes("omega.obj.v1", w_raw) != bcid:
            return None, "witness_232b.bin CAS CID or length mismatch"
        return w_raw[168:200], None
    return None, "witness_232b.bin entry absent from redo manifest"


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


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
    groups: Optional[Sequence[Any]] = None,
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
        uniq = sorted(set(groups), key=str)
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
    cost2: Sequence[float],
    solve2: Sequence[int],
    costb: Sequence[float],
    solveb: Sequence[int],
    n_resamples: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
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
            c2 += cost2[idx]
            n2 += solve2[idx]
            cb += costb[idx]
            nb += solveb[idx]
        if n2 <= 0:
            reps.append(float("inf"))
        elif nb <= 0 or cb <= 0.0:
            reps.append(0.0)
        else:
            reps.append((c2 / n2) / (cb / nb))
    reps.sort()
    return pt, reps[int(0.05 * n_resamples)], reps[min(n_resamples - 1, int(0.95 * n_resamples))]


def _compute_manifest_digests(tasks: Sequence[CodeTask]) -> Tuple[str, str]:
    m_payload = json.dumps(
        [{"task_id": t.task_id, "domain": t.domain, "digest": t.canonical_digest()} for t in tasks],
        separators=(",", ":"),
    ).encode("utf-8")
    h_payload = json.dumps(
        [{"task_id": t.task_id, "hidden_digest": t.hidden_digest()} for t in tasks],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(m_payload).hexdigest(), hashlib.sha256(h_payload).hexdigest()


def _load_default_tasks_and_so() -> Tuple[Tuple[CodeTask, ...], Optional[str]]:
    if __package__:
        from . import tasks_all  # type: ignore
    else:
        import tasks_all  # type: ignore

    tasks = tasks_all.build_all_tasks()
    so_sha: Optional[str] = None
    try:
        if __package__:
            from . import c7_tx_bridge as c7tx  # type: ignore
        else:
            import c7_tx_bridge as c7tx  # type: ignore
        so_sha = c7tx.c7_shared_lib_sha256()
    except Exception:
        so_sha = None
    return tasks, so_sha


def _load_default_projection_sha256() -> Optional[str]:
    try:
        if __package__:
            from . import tasks_all  # type: ignore
        else:
            import tasks_all  # type: ignore
        if tasks_all.PUBLIC_PROJECTION_PATH.is_file():
            return hashlib.sha256(tasks_all.PUBLIC_PROJECTION_PATH.read_bytes()).hexdigest()
    except Exception:
        return None
    return None


def _is_canary_receipt(obj: Mapping[str, Any]) -> bool:
    return bool(
        obj.get("CANARY_CALIBRATION_6TASK")
        or obj.get("CANARY_CALIBRATION_NOT_FINAL_GATE")
        or obj.get("MINI_CANARY_NOT_FINAL_GATE")
    )


def _task_hidden_grounded_gain(row: Mapping[str, Any]) -> float:
    """Compute anti-overfit normalized test-pass gain in [0.0, 1.0].

    - Anchored at 0.0 on untouched starter workspaces (`public_progress == 0.0`).
    - Reaches 1.0 iff `public_ok and hidden_ok` (`solved == True`).
    - Capped by disjoint offline hidden test pass rate so public-test overfitting
      with `hidden_passed == 0` yields `0.0`.
    """
    start_pp = int(row["start_public_passed"])
    final_pp = int(row["final_public_passed"])
    pub_tot = int(row["public_total"])
    hid_pp = int(row["hidden_passed"])
    hid_tot = int(row["hidden_total"])
    pub_prog = max(0.0, (final_pp - start_pp) / float(max(1, pub_tot - start_pp)))
    if bool(row["public_ok"]) and bool(row["hidden_ok"]):
        return 1.0
    eff_hid_pp = hid_pp if bool(row["hidden_ok"]) else min(hid_pp, max(0, hid_tot - 1))
    hid_frac = max(0.0, eff_hid_pp / float(max(1, hid_tot)))
    return min(pub_prog, hid_frac)


def _extract_first_solve_effort(row: Mapping[str, Any]) -> Tuple[Optional[Any], Optional[Any]]:
    fsr = row.get("first_public_pass_rows") if "first_public_pass_rows" in row else row.get("first_solve_rows")
    fss = row.get("first_public_pass_sec") if "first_public_pass_sec" in row else row.get("first_solve_sec")
    return fsr, fss


def _validate_arm_receipt(
    obj: Dict[str, Any],
    expected_arm: str,
    expected_campaign: str,
    all_tasks: Sequence[CodeTask],
    *,
    is_canary: bool,
    allow_mock: bool,
    expected_so_sha256: Optional[str] = None,
    expected_prereg_sha256: Optional[str] = None,
    expected_session_sha256: Optional[str] = None,
    expected_projection_sha256: Optional[str] = None,
    expected_seed: Optional[int] = None,
    verify_tx_files: bool = False,
    budget_t_rows: float = DEFAULT_CENSOR_T_ROWS,
    budget_w_sec: float = DEFAULT_CENSOR_W_SEC,
) -> List[str]:
    errs: List[str] = []
    label = str(obj.get("arm", "unknown"))
    is_v22_arm = ("_v22" in expected_arm)
    if obj.get("schema") != "c7_code_arena_run.v1":
        errs.append(f"{label}: invalid or missing schema '{obj.get('schema')}'")
    if label != expected_arm:
        errs.append(f"{label}: expected arm '{expected_arm}'")
    if obj.get("campaign") != expected_campaign:
        errs.append(f"{label}: campaign mismatch ({obj.get('campaign')} != {expected_campaign})")
    if not isinstance(obj.get("run_id"), str) or not obj["run_id"].strip():
        errs.append(f"{label}: missing non-empty run_id")
    if obj.get("DEV_SMOKE_ONLY"):
        errs.append(f"{label}: DEV_SMOKE_ONLY cannot enter scoring")
    if obj.get("self_graded"):
        errs.append(f"{label}: self_graded receipts are strictly forbidden")
    if obj.get("mock_dry_run_only") and not allow_mock:
        errs.append(f"{label}: mock_dry_run_only cannot earn live architectural verdict")

    exp_msha, exp_hsha = _compute_manifest_digests(all_tasks)
    if obj.get("manifest_sha256") != exp_msha:
        errs.append(f"{label}: manifest_sha256 mismatch ({obj.get('manifest_sha256')} != {exp_msha})")
    if obj.get("hidden_suite_sha256") != exp_hsha:
        errs.append(f"{label}: missing or mismatched hidden_suite_sha256")
    proj_val = obj.get("public_projection_sha256")
    if expected_projection_sha256 is not None:
        if proj_val != expected_projection_sha256:
            errs.append(f"{label}: public_projection_sha256 mismatch ({proj_val} != {expected_projection_sha256})")
    elif is_v22_arm and not obj.get("mock_dry_run_only"):
        if not _is_hex64(proj_val):
            errs.append(f"{label}: live V2.2 receipt missing required 64-hex public_projection_sha256")
    if expected_arm in REGISTERED_ARM_GEOMETRY:
        cfg = obj.get("arm_config")
        if not isinstance(cfg, Mapping):
            errs.append(f"{label}: missing required arm_config for registered arm '{expected_arm}'")
        else:
            for gk, gexp in REGISTERED_ARM_GEOMETRY[expected_arm].items():
                gv = cfg.get(gk)
                if type(gv) is not type(gexp) or gv != gexp:
                    errs.append(f"{label}: arm_config[{gk!r}] mismatch ({gv!r} != {gexp!r})")
    so_val = obj.get("c7_tx_so_sha256")
    if not _is_hex64(so_val):
        errs.append(f"{label}: missing or invalid 64-hex c7_tx_so_sha256")
    elif expected_so_sha256 is not None and so_val != expected_so_sha256:
        errs.append(f"{label}: c7_tx_so_sha256 mismatch ({so_val} != {expected_so_sha256})")
    if expected_prereg_sha256 is not None and obj.get("prereg_sha256") != expected_prereg_sha256:
        errs.append(f"{label}: missing or mismatched prereg_sha256")
    if expected_session_sha256 is not None and obj.get("session_bin_sha256") != expected_session_sha256:
        errs.append(f"{label}: missing or mismatched session_bin_sha256 ({obj.get('session_bin_sha256')} != {expected_session_sha256})")
    if not _is_strict_int(obj.get("seed")):
        errs.append(f"{label}: missing or non-int seed")
    elif expected_seed is not None and int(obj["seed"]) != expected_seed:
        errs.append(f"{label}: seed mismatch ({obj.get('seed')} != {expected_seed})")
    if expected_campaign == "T":
        if obj.get("budget_rows") is None:
            if not obj.get("mock_dry_run_only") and not allow_mock:
                errs.append(f"{label}: missing required budget_rows on live Campaign T receipt (Astra P0-07)")
        elif not _is_strict_int(obj.get("budget_rows")) or int(obj["budget_rows"]) != int(budget_t_rows):
            errs.append(f"{label}: budget_rows mismatch ({obj.get('budget_rows')} != {int(budget_t_rows)})")
    if expected_campaign == "W":
        if obj.get("budget_sec") is None:
            if not obj.get("mock_dry_run_only") and not allow_mock:
                errs.append(f"{label}: missing required budget_sec on live Campaign W receipt (Astra P0-07)")
        elif not _is_finite_num(obj.get("budget_sec")) or abs(float(obj["budget_sec"]) - float(budget_w_sec)) > 1e-3:
            errs.append(f"{label}: budget_sec mismatch ({obj.get('budget_sec')} != {budget_w_sec})")

    rows = obj.get("tasks")
    if not isinstance(rows, list):
        errs.append(f"{label}: tasks must be a list")
        return errs

    if not _is_strict_int(obj.get("n_tasks")) or int(obj["n_tasks"]) != len(rows):
        errs.append(f"{label}: n_tasks mismatch ({obj.get('n_tasks')} != {len(rows)})")

    tids = [r.get("task_id") for r in rows if isinstance(r, dict)]
    if len(tids) != len(rows) or len(tids) != len(set(tids)):
        errs.append(f"{label}: malformed or duplicate task_ids detected")

    tasks_map = {t.task_id: t for t in all_tasks}
    expected_ids = (
        {t.task_id for t in all_tasks if t.is_canary}
        if is_canary
        else set(tasks_map.keys())
    )
    if set(tids) != expected_ids:
        errs.append(f"{label}: task cohort mismatch (got {len(tids)} tasks, expected {len(expected_ids)})")

    recomp_solves_total = 0
    recomp_pub_total = 0

    for r in rows:
        if not isinstance(r, dict):
            errs.append(f"{label}: non-dict task row")
            continue
        tid = r.get("task_id")
        t = tasks_map.get(str(tid))
        if t is None:
            errs.append(f"{label}: unknown task_id {tid!r}")
            continue

        if r.get("domain") != t.domain or r.get("language") != t.language:
            errs.append(f"{label}:{tid}: domain/language metadata mismatch")
        if not isinstance(r.get("is_canary"), bool) or bool(r["is_canary"]) != t.is_canary:
            errs.append(f"{label}:{tid}: is_canary metadata mismatch")
        if r.get("arm") != expected_arm or r.get("campaign") != expected_campaign:
            errs.append(f"{label}:{tid}: row arm/campaign mismatch")

        pub_tot = r.get("public_total")
        hid_tot = r.get("hidden_total")
        start_pp = r.get("start_public_passed")
        final_pp = r.get("final_public_passed")
        if not _is_strict_int(pub_tot) or pub_tot != t.public_test_count:
            errs.append(f"{label}:{tid}: public_total mismatch ({pub_tot} != {t.public_test_count})")
            continue
        if not _is_strict_int(hid_tot) or hid_tot != t.hidden_test_count:
            errs.append(f"{label}:{tid}: hidden_total mismatch ({hid_tot} != {t.hidden_test_count})")
            continue
        if not _is_strict_int(start_pp) or not (0 <= start_pp < t.public_test_count):
            errs.append(f"{label}:{tid}: invalid start_public_passed={start_pp}")
            continue
        if not _is_strict_int(final_pp) or not (0 <= final_pp <= t.public_test_count):
            errs.append(f"{label}:{tid}: invalid final_public_passed={final_pp}")
            continue

        pub_ok = r.get("public_ok")
        if not isinstance(pub_ok, bool):
            errs.append(f"{label}:{tid}: public_ok must be strict bool")
            continue
        if pub_ok and final_pp != t.public_test_count:
            errs.append(f"{label}:{tid}: public_ok=True with final_public_passed={final_pp}/{t.public_test_count}")

        hid_ok = r.get("hidden_ok")
        hid_pp = r.get("hidden_passed")
        if not isinstance(hid_ok, bool):
            errs.append(f"{label}:{tid}: missing offline hidden_ok bool (None forbidden)")
            continue
        if not _is_strict_int(hid_pp) or not (0 <= hid_pp <= t.hidden_test_count):
            errs.append(f"{label}:{tid}: missing or invalid strict int hidden_passed={hid_pp}")
            continue
        if hid_ok and hid_pp != t.hidden_test_count:
            errs.append(f"{label}:{tid}: hidden_ok=True with hidden_passed={hid_pp}/{t.hidden_test_count}")

        if t.language == "c11":
            gcc_ok = r.get("hidden_gcc_o3_ok")
            asan_ok = r.get("hidden_clang_asan_ok")
            if not isinstance(gcc_ok, bool) or not isinstance(asan_ok, bool):
                errs.append(f"{label}:{tid}: C11 task requires boolean hidden_gcc_o3_ok and hidden_clang_asan_ok")
            elif hid_ok != (gcc_ok and asan_ok):
                errs.append(f"{label}:{tid}: C11 hidden_ok={hid_ok} inconsistent with gcc={gcc_ok}, asan={asan_ok}")

        # Workspace file-set & SHA-256 anti-tamper check
        ffiles = r.get("final_files")
        fwcid = r.get("final_workspace_cid")
        if not isinstance(ffiles, dict) or set(ffiles.keys()) != set(t.starter_files.keys()):
            errs.append(f"{label}:{tid}: final_files missing or modified unauthorized/test file paths")
        elif not all(isinstance(k, str) and isinstance(v, str) for k, v in ffiles.items()):
            errs.append(f"{label}:{tid}: final_files contains non-string entries")
        else:
            recomp_wcid = workspace_digest(ffiles)
            if fwcid != recomp_wcid:
                errs.append(f"{label}:{tid}: final_workspace_cid mismatch ({fwcid} != {recomp_wcid})")

        # Outcome & progress recomputation
        recomp_solved = bool(pub_ok is True and hid_ok is True)
        if not isinstance(r.get("solved"), bool) or bool(r["solved"]) != recomp_solved:
            errs.append(f"{label}:{tid}: solved mismatch vs recomputed ({r.get('solved')} != {recomp_solved})")
        if recomp_solved:
            recomp_solves_total += 1
        if pub_ok:
            recomp_pub_total += 1

        recomp_prog = max(0.0, (final_pp - start_pp) / float(max(1, t.public_test_count - start_pp)))
        prog_raw = r.get("progress_frac")
        if not _is_finite_num(prog_raw) or abs(float(prog_raw) - recomp_prog) > 1e-4:
            errs.append(f"{label}:{tid}: progress_frac missing, non-finite, or mismatched ({prog_raw} vs {recomp_prog:.6f})")

        # Physical decode & meter reconciliation
        phys_raw = r.get("physical_decode_rows")
        use_raw = r.get("useful_tokens")
        pad_raw = r.get("padding_rows")
        pref_raw = r.get("prefill_tokens")
        if not _is_strict_int(phys_raw) or phys_raw <= 0:
            errs.append(f"{label}:{tid}: physical_decode_rows must be strict int > 0")
            continue
        if not _is_strict_int(use_raw) or not _is_strict_int(pad_raw) or use_raw < 0 or pad_raw < 0:
            errs.append(f"{label}:{tid}: useful_tokens and padding_rows must be strict ints >= 0")
            continue
        phys = int(phys_raw)
        if int(use_raw) + int(pad_raw) != phys:
            errs.append(f"{label}:{tid}: useful_tokens ({use_raw}) + padding_rows ({pad_raw}) != physical_decode_rows ({phys})")
        if not _is_strict_int(pref_raw) or int(pref_raw) <= 0:
            errs.append(f"{label}:{tid}: prefill_tokens must be strict int > 0")
        if expected_campaign == "T" and phys > int(budget_t_rows):
            errs.append(f"{label}:{tid}: Campaign T physical_decode_rows overrun ({phys} > {int(budget_t_rows)})")

        ssr = r.get("session_stats_reconcile")
        if ssr is None:
            if not obj.get("mock_dry_run_only") and not allow_mock:
                errs.append(f"{label}:{tid}: missing required session_stats_reconcile on live receipt (Astra P0-07)")
        else:
            if not isinstance(ssr, dict):
                errs.append(f"{label}:{tid}: malformed session_stats_reconcile")
            else:
                sp_r, sm_r = ssr.get("physical_decode_rows"), ssr.get("meter_decode")
                su_r, spd_r = ssr.get("useful_tokens"), ssr.get("padding_rows")
                if not _is_strict_int(sp_r) or not _is_strict_int(sm_r) or sp_r != phys or sm_r != phys:
                    errs.append(f"{label}:{tid}: session_stats_reconcile mismatch ({ssr} vs {phys})")
                if su_r is None or not _is_strict_int(su_r) or su_r != int(use_raw):
                    errs.append(f"{label}:{tid}: session_stats_reconcile useful_tokens missing or mismatch ({su_r} vs {use_raw})")
                if spd_r is None or not _is_strict_int(spd_r) or spd_r != int(pad_raw):
                    errs.append(f"{label}:{tid}: session_stats_reconcile padding_rows missing or mismatch ({spd_r} vs {pad_raw})")

        wall_raw = r.get("wall_sec")
        if not _is_finite_num(wall_raw) or float(wall_raw) <= 0.0:
            errs.append(f"{label}:{tid}: wall_sec must be finite > 0.0")
            continue
        wall_val = float(wall_raw)

        fsr, fss = _extract_first_solve_effort(r)
        if fsr is not None:
            if not _is_strict_int(fsr) or fsr <= 0 or fsr > phys or (expected_campaign == "T" and fsr > int(budget_t_rows)):
                errs.append(f"{label}:{tid}: invalid first_public_pass_rows={fsr} (phys={phys})")
        if fss is not None:
            if not _is_finite_num(fss) or float(fss) <= 0.0 or float(fss) > wall_val + 1e-5:
                errs.append(f"{label}:{tid}: invalid/non-finite first_public_pass_sec={fss} (wall={wall_val})")
            elif expected_campaign == "W" and float(fss) > budget_w_sec:
                errs.append(f"{label}:{tid}: first_public_pass_sec={fss} exceeded Campaign W {budget_w_sec:.3f}s deadline")
        if recomp_solved:
            if fsr is None:
                errs.append(f"{label}:{tid}: missing first_public_pass_rows on solved task")
            if fss is None:
                errs.append(f"{label}:{tid}: missing first_public_pass_sec on solved task")

        # Ratchet & verified improvement history check
        vi_raw = r.get("verified_improvements")
        if not _is_strict_int(vi_raw) or vi_raw < 0:
            errs.append(f"{label}:{tid}: invalid strict int verified_improvements={vi_raw}")
            vi_cnt = -1
        else:
            vi_cnt = int(vi_raw)
            if (final_pp > start_pp or pub_ok) and vi_cnt < 1:
                errs.append(f"{label}:{tid}: improved public tests ({start_pp}->{final_pp}) requires verified_improvements >= 1")
        hist = r.get("incumbent_history_summary") if (is_v22_arm or "incumbent_history_summary" in r) else r.get("incumbent_history")
        if not isinstance(hist, list) or len(hist) < 1:
            errs.append(f"{label}:{tid}: missing non-empty incumbent_history_summary")
        elif vi_cnt >= 0 and len(hist) - 1 != vi_cnt:
            errs.append(f"{label}:{tid}: verified_improvements={vi_cnt} != len(incumbent_history_summary)-1 ({len(hist)-1})")

        # OECP-2 232B witnesses & durable LlbOmegaTx commit integrity
        attempts = r.get("attempts", [])
        n_patch_ok = sum(1 for a in attempts if isinstance(a, dict) and a.get("patch_ok") is True) if isinstance(attempts, list) else 0
        if expected_arm in WITNESS_232B_ARMS:
            w232 = r.get("witnesses_232b_accepted")
            req_w232 = max(max(0, vi_cnt), n_patch_ok, 1 if pub_ok else 0)
            if not _is_strict_int(w232) or w232 < req_w232:
                errs.append(f"{label}:{tid}: insufficient checked 232B witnesses ({w232} < {req_w232})")
        if expected_arm in DURABLE_TX_ARMS:
            txc = r.get("tx_commits")
            txf = r.get("tx_commit_files")
            tx_recs = r.get("tx_commit_records")
            dl_ns = r.get("task_deadline_mono_ns")
            req_tx = max(max(0, vi_cnt), 1 if (final_pp > start_pp or pub_ok) else 0)
            if not _is_strict_int(txc) or txc < req_tx:
                errs.append(f"{label}:{tid}: missing/insufficient durable LlbOmegaTx tx_commits ({txc} < {req_tx})")
            elif not isinstance(txf, list) or len(txf) != txc:
                errs.append(f"{label}:{tid}: durable tx_commit_files count mismatch ({len(txf) if isinstance(txf, list) else None} != {txc})")
            elif not all(isinstance(p, str) and bool(p.strip()) for p in txf):
                errs.append(f"{label}:{tid}: tx_commit_files contains null or empty path")
            else:
                # Strict V2.2 tx_commit_records + monotonic deadline ordering (Astra Pre-A3 P0-2)
                require_recs = is_v22_arm or (tx_recs is not None)
                if expected_campaign == "W" and is_v22_arm:
                    if not _is_strict_int(dl_ns) or dl_ns <= 0:
                        errs.append(f"{label}:{tid}: Campaign W V2.2 receipt missing positive task_deadline_mono_ns ({dl_ns})")
                if require_recs:
                    if not isinstance(tx_recs, list) or len(tx_recs) != txc:
                        errs.append(f"{label}:{tid}: tx_commit_records count mismatch ({len(tx_recs) if isinstance(tx_recs, list) else None} != {txc})")
                        tx_recs = None
                if not isinstance(hist, list) or len(hist) != txc + 1:
                    errs.append(f"{label}:{tid}: durable tx_commits ({txc}) != len(incumbent_history_summary)-1 ({len(hist) - 1 if isinstance(hist, list) else None})")
                elif not isinstance(hist[0], dict) or hist[0].get("round") != 0 or hist[0].get("tx_commit_cid") is not None:
                    errs.append(f"{label}:{tid}: invalid round-0 starter entry in incumbent_history_summary")
                exp_prob_cid = _oecp2_domain_cid("oecp2.c7_problem.v1", str(tid))
                seen_commit_cids: set[bytes] = set()
                for idx_tx, cp in enumerate(txf):
                    hent = hist[1 + idx_tx] if (isinstance(hist, list) and 1 + idx_tx < len(hist) and isinstance(hist[1 + idx_tx], dict)) else None
                    if hent is None or not _is_hex64(hent.get("tx_commit_cid")) or not _is_hex64(hent.get("workspace_cid")):
                        errs.append(f"{label}:{tid}: incumbent_history_summary[{1 + idx_tx}] missing valid 64-hex tx_commit_cid/workspace_cid")
                    trec = tx_recs[idx_tx] if isinstance(tx_recs, list) else None
                    if require_recs and isinstance(tx_recs, list):
                        if not isinstance(trec, dict):
                            errs.append(f"{label}:{tid}: null or non-dict tx_commit_records[{idx_tx}]")
                            trec = None
                    if isinstance(trec, dict):
                        pub_ns = trec.get("publish_mono_ns")
                        fs_ns = trec.get("dir_fsync_mono_ns")
                        prom_ns = trec.get("promote_ack_mono_ns")
                        late_f = trec.get("committed_after_deadline")
                        rcid_hex = trec.get("commit_cid")
                        rep_ep = trec.get("epoch")
                        tws = trec.get("workspace_cid")
                        if not _is_hex64(rcid_hex) or not _is_strict_int(rep_ep) or rep_ep < 2:
                            errs.append(f"{label}:{tid}: invalid tx_commit_records[{idx_tx}] commit_cid/epoch ({rcid_hex}, {rep_ep})")
                        if not _is_hex64(tws):
                            errs.append(f"{label}:{tid}: tx_commit_records[{idx_tx}] missing/invalid 64-hex workspace_cid ({tws})")
                        if hent is not None and (rcid_hex != hent.get("tx_commit_cid") or tws != hent.get("workspace_cid")):
                            errs.append(f"{label}:{tid}: tx_commit_records[{idx_tx}] mismatch vs incumbent_history_summary[{1 + idx_tx}]")
                        if not _is_strict_int(pub_ns) or pub_ns <= 0 or not _is_strict_int(fs_ns) or fs_ns < pub_ns:
                            errs.append(f"{label}:{tid}: invalid monotonic publish/fsync timestamps ({pub_ns}, {fs_ns})")
                        if is_v22_arm and (not _is_strict_int(prom_ns) or prom_ns < fs_ns):
                            errs.append(f"{label}:{tid}: invalid monotonic promote_ack_mono_ns ({prom_ns} < {fs_ns})")
                        if not isinstance(late_f, bool):
                            errs.append(f"{label}:{tid}: committed_after_deadline must be strict bool")
                        elif expected_campaign == "W":
                            if late_f is True:
                                errs.append(f"{label}:{tid}: Campaign W durable commit completed after deadline (committed_after_deadline=True)")
                            if _is_strict_int(dl_ns) and dl_ns > 0:
                                if _is_strict_int(pub_ns) and pub_ns > dl_ns:
                                    errs.append(f"{label}:{tid}: Campaign W publish_mono_ns ({pub_ns}) > task_deadline_mono_ns ({dl_ns})")
                                if _is_strict_int(fs_ns) and fs_ns > dl_ns:
                                    errs.append(f"{label}:{tid}: Campaign W dir_fsync_mono_ns ({fs_ns}) > task_deadline_mono_ns ({dl_ns})")
                                if _is_strict_int(prom_ns) and prom_ns > dl_ns:
                                    errs.append(f"{label}:{tid}: Campaign W promote_ack_mono_ns ({prom_ns}) > task_deadline_mono_ns ({dl_ns})")
                    if verify_tx_files:
                        p_obj = Path(cp)
                        if not p_obj.is_file() or p_obj.stat().st_size != 1360:
                            errs.append(f"{label}:{tid}: durable commit file missing or non-1360B ({cp})")
                            continue
                        raw_c = p_obj.read_bytes()
                        magic_v = int.from_bytes(raw_c[0:8], "little")
                        next_ep = int.from_bytes(raw_c[168:176], "little")
                        prob_cid = raw_c[656:688]
                        rec_cid = raw_c[1328:1360]
                        exp_cid = hashlib.sha256(b"omega.commit.v2" + raw_c[:1328]).digest()
                        if magic_v != 0x4F4D434D30303032 or next_ep < 2 or rec_cid != exp_cid or rec_cid in seen_commit_cids:
                            errs.append(f"{label}:{tid}: invalid, genesis, tampered, or reused commit artifact ({cp})")
                        if prob_cid != exp_prob_cid:
                            errs.append(f"{label}:{tid}: cross-task commit artifact substitution detected ({cp})")
                        ws_bytes, cas_err = _extract_commit_witness_workspace_cid(p_obj, raw_c)
                        if cas_err is not None or ws_bytes is None:
                            errs.append(f"{label}:{tid}: CAS witness workspace verification failed ({cas_err}) for {cp}")
                        else:
                            ws_hex = ws_bytes.hex()
                            if isinstance(trec, dict) and trec.get("workspace_cid") != ws_hex:
                                errs.append(f"{label}:{tid}: tx_commit_records[{idx_tx}] workspace_cid != CAS witness ({trec.get('workspace_cid')} != {ws_hex})")
                            if hent is not None and (rec_cid.hex() != hent.get("tx_commit_cid") or ws_hex != hent.get("workspace_cid")):
                                errs.append(f"{label}:{tid}: CAS witness/commit mismatch vs incumbent_history_summary[{1 + idx_tx}] ({cp})")
                            if idx_tx == len(txf) - 1 and ws_hex != fwcid:
                                errs.append(f"{label}:{tid}: final CAS witness workspace_cid ({ws_hex}) != final_workspace_cid ({fwcid})")
                        if isinstance(trec, dict):
                            if trec.get("commit_cid") != rec_cid.hex():
                                errs.append(f"{label}:{tid}: tx_commit_records[{idx_tx}] commit_cid != on-disk record_cid ({cp})")
                            if trec.get("epoch") != next_ep:
                                errs.append(f"{label}:{tid}: tx_commit_records[{idx_tx}] epoch != on-disk next_epoch ({cp})")
                        seen_commit_cids.add(rec_cid)
                if txc >= 1:
                    if require_recs and isinstance(tx_recs, list) and len(tx_recs) == txc and isinstance(tx_recs[-1], dict):
                        if tx_recs[-1].get("workspace_cid") != fwcid:
                            errs.append(f"{label}:{tid}: final tx_commit_records workspace_cid ({tx_recs[-1].get('workspace_cid')}) != final_workspace_cid ({fwcid})")
                    if isinstance(hist, list) and len(hist) >= 2 and isinstance(hist[-1], dict):
                        if hist[-1].get("workspace_cid") != fwcid:
                            errs.append(f"{label}:{tid}: final incumbent_history workspace_cid ({hist[-1].get('workspace_cid')}) != final_workspace_cid ({fwcid})")

    if not _is_strict_int(obj.get("solves")) or int(obj["solves"]) != recomp_solves_total:
        errs.append(f"{label}: top-level solves mismatch ({obj.get('solves')} != {recomp_solves_total})")
    if not _is_strict_int(obj.get("public_passes")) or int(obj["public_passes"]) != recomp_pub_total:
        errs.append(f"{label}: top-level public_passes mismatch ({obj.get('public_passes')} != {recomp_pub_total})")
    return errs


def _arm_summary(
    run_obj: Dict[str, Any],
    *,
    censor_t_rows: float = DEFAULT_CENSOR_T_ROWS,
    censor_w_sec: float = DEFAULT_CENSOR_W_SEC,
) -> Dict[str, Any]:
    rows = run_obj["tasks"]
    camp = run_obj["campaign"]
    censor = censor_t_rows if camp == "T" else censor_w_sec
    n = max(1, len(rows))
    solves = sum(1 for r in rows if r["solved"])
    pub_passes = sum(1 for r in rows if r["public_ok"])
    disagreements = sum(1 for r in rows if r["public_ok"] and not r["hidden_ok"])
    tot_rows = sum(int(r["physical_decode_rows"]) for r in rows)
    tot_wall = sum(float(r["wall_sec"]) for r in rows)

    cens_vals: List[float] = []
    gains: List[float] = []
    hid_rates: List[float] = []
    for r in rows:
        fsr, fss = _extract_first_solve_effort(r)
        eff = fsr if camp == "T" else fss
        cens_vals.append(float(eff) if (r["solved"] and eff is not None) else censor)
        gains.append(_task_hidden_grounded_gain(r))
        hid_rates.append(int(r["hidden_passed"]) / float(max(1, int(r["hidden_total"]))))

    per_domain: Dict[str, Dict[str, Any]] = {}
    for d in DOMAINS:
        drows = [r for r in rows if r["domain"] == d]
        if not drows:
            continue
        dn = len(drows)
        dsolves = sum(1 for r in drows if r["solved"])
        dpub = sum(1 for r in drows if r["public_ok"])
        dgains = [_task_hidden_grounded_gain(r) for r in drows]
        per_domain[d] = {
            "n_tasks": dn,
            "public_passes": dpub,
            "solves": dsolves,
            "solve_rate": round(dsolves / dn, 6),
            "public_hidden_disagreements": sum(1 for r in drows if r["public_ok"] and not r["hidden_ok"]),
            "mean_gain": round(sum(dgains) / dn, 6),
            "mean_public_progress": round(sum(float(r["progress_frac"]) for r in drows) / dn, 6),
            "mean_hidden_pass_rate": round(
                sum(int(r["hidden_passed"]) / float(max(1, int(r["hidden_total"]))) for r in drows) / dn, 6
            ),
            "physical_decode_rows": sum(int(r["physical_decode_rows"]) for r in drows),
            "wall_sec": round(sum(float(r["wall_sec"]) for r in drows), 6),
        }

    return {
        "arm": run_obj["arm"],
        "campaign": camp,
        "n_tasks": len(rows),
        "public_passes": pub_passes,
        "solves": solves,
        "solve_rate": round(solves / n, 6),
        "public_hidden_disagreements": disagreements,
        "mean_gain": round(sum(gains) / n, 6),
        "mean_public_progress": round(sum(float(r["progress_frac"]) for r in rows) / n, 6),
        "mean_hidden_pass_rate": round(sum(hid_rates) / n, 6),
        "total_physical_decode_rows": tot_rows,
        "total_wall_sec": round(tot_wall, 6),
        "censored_restricted_mean": round(sum(cens_vals) / n, 6),
        "tokens_per_solve": round(tot_rows / solves, 3) if solves > 0 else None,
        "wall_sec_per_solve": round(tot_wall / solves, 4) if solves > 0 else None,
        "per_domain": per_domain,
    }


def compare_pair(
    a2: Dict[str, Any],
    base: Dict[str, Any],
    *,
    censor_t_rows: float = DEFAULT_CENSOR_T_ROWS,
    censor_w_sec: float = DEFAULT_CENSOR_W_SEC,
) -> Dict[str, Any]:
    r2 = {r["task_id"]: r for r in a2["tasks"]}
    rb = {r["task_id"]: r for r in base["tasks"]}
    tids = sorted(r2.keys())
    camp = a2["campaign"]
    censor = censor_t_rows if camp == "T" else censor_w_sec

    s2_vec = [int(bool(r2[t]["solved"])) for t in tids]
    sb_vec = [int(bool(rb[t]["solved"])) for t in tids]
    g2_vec = [_task_hidden_grounded_gain(r2[t]) for t in tids]
    gb_vec = [_task_hidden_grounded_gain(rb[t]) for t in tids]

    s_diffs = [float(s2_vec[i] - sb_vec[i]) for i in range(len(tids))]
    g_diffs = [g2_vec[i] - gb_vec[i] for i in range(len(tids))]
    domains = [str(r2[t]["domain"]) for t in tids]

    win_tasks = [tids[i] for i in range(len(tids)) if s2_vec[i] == 1 and sb_vec[i] == 0]
    loss_tasks = [tids[i] for i in range(len(tids)) if sb_vec[i] == 1 and s2_vec[i] == 0]
    wins = len(win_tasks)
    losses = len(loss_tasks)
    p1, p2 = exact_mcnemar(wins, losses)

    ds_pt, ds_lo, ds_hi = paired_bootstrap_ci90(s_diffs)
    _, dom_s_lo, dom_s_hi = paired_bootstrap_ci90(s_diffs, groups=domains)
    dg_pt, dg_lo, dg_hi = paired_bootstrap_ci90(g_diffs)
    _, dom_g_lo, dom_g_hi = paired_bootstrap_ci90(g_diffs, groups=domains)

    def _cvec(rmap: Mapping[str, Mapping[str, Any]]) -> List[float]:
        out: List[float] = []
        for t in tids:
            fsr, fss = _extract_first_solve_effort(rmap[t])
            eff = fsr if camp == "T" else fss
            out.append(float(eff) if (rmap[t]["solved"] and eff is not None) else censor)
        return out

    cost2 = [float(r2[t]["physical_decode_rows"] if camp == "T" else r2[t]["wall_sec"]) for t in tids]
    costb = [float(rb[t]["physical_decode_rows"] if camp == "T" else rb[t]["wall_sec"]) for t in tids]
    coh_pt, coh_lo, coh_hi = cohort_cost_per_solve_ratio_ci90(cost2, s2_vec, costb, sb_vec)
    cen_pt, cen_lo, cen_hi = paired_ratio_ci90(_cvec(r2), _cvec(rb))

    vg4_pt, vg4_lo, vg4_hi = paired_ratio_ci90(g2_vec, gb_vec)
    vg4_defined = vg4_pt is not None

    eff_pt, eff_lo, eff_hi = (coh_pt, coh_lo, coh_hi) if camp == "T" else (cen_pt, cen_lo, cen_hi)
    # Verdict Gates v2 reconciled thresholds (Astra P0-04 & P0-05):
    # - strong_solve requires >= +3 net solves (+12.5%), paired CI90_lo > 0, and exact 1-sided McNemar p <= 0.05
    # - strong_eff matches preregistration <= 0.75 (>= 25% cost/time reduction CI90 upper bound)
    # - quality_preserved matches preregistration non-inferiority >= -0.05 on solve & gain
    # - single-task near-tie flips (|wins - losses| <= 1) are documented in flip_ledger, never auto-killed
    # - cost/latency regression kill uses CI90 lower bound > 1.15 (wall-clock W vs any control,
    #   physical tokens T vs matched-batch control or when losing solves vs serial B=1).
    strong_solve = (wins - losses >= 3) and (ds_lo > 0.0) and (p1 <= 0.05)
    strong_gain = (dg_lo >= 0.05)
    strong_eff = (eff_hi is not None and eff_hi <= 0.75)
    quality_preserved = (
        (ds_lo >= -0.05)
        and (dg_lo >= -0.05)
        and (not vg4_defined or (vg4_lo is not None and vg4_lo >= 0.95))
    )
    vg4_point_kill = (
        vg4_defined
        and (vg4_pt is not None and vg4_pt < 0.95)
        and (losses >= wins + 2)
        and not (strong_solve or strong_gain)
    )
    same_batch_control = not _is_serial_arm(base)
    exceeds_cost_ci = (eff_lo is not None and eff_lo > 1.15) or (
        camp == "W" and coh_lo is not None and coh_lo > 1.15
    )
    cost_blowup_kill = (
        exceeds_cost_ci
        and wins <= losses
        and not (strong_solve or strong_gain)
        and (camp == "W" or same_batch_control or losses > wins)
    )
    kill_loss = (
        (losses - wins >= 3 and ds_hi < 0.0 and p2 <= 0.05)
        or (dg_hi <= -0.05)
        or vg4_point_kill
        or cost_blowup_kill
    )
    return {
        "vs_arm": base["arm"],
        "campaign": camp,
        "wins": wins,
        "losses": losses,
        "net_wins": wins - losses,
        "flip_ledger": {"win_tasks": win_tasks, "loss_tasks": loss_tasks},
        "mcnemar_one_sided": p1,
        "mcnemar_two_sided": p2,
        "bonferroni_strict_p0125": bool(p1 < 0.0125),
        "delta_solve": {
            "point": ds_pt,
            "ci90": [ds_lo, ds_hi],
            "domain_cluster_ci90": [dom_s_lo, dom_s_hi],
        },
        "delta_gain": {
            "point": dg_pt,
            "ci90": [dg_lo, dg_hi],
            "domain_cluster_ci90": [dom_g_lo, dom_g_hi],
        },
        "vg4_rel_score": {"defined": vg4_defined, "point": vg4_pt, "ci90": [vg4_lo, vg4_hi]},
        "cohort_cost_per_solve_ratio": {"point": coh_pt, "ci90": [coh_lo, coh_hi]},
        "censored_effort_ratio": {"point": cen_pt, "ci90": [cen_lo, cen_hi]},
        "strong_solve": strong_solve,
        "strong_gain": strong_gain,
        "strong_eff": strong_eff,
        "quality_preserved": quality_preserved,
        "kill_loss": kill_loss,
    }


def _subset_run_obj(run_obj: Mapping[str, Any], *, keep_canary: bool) -> Dict[str, Any]:
    sub_tasks = [r for r in run_obj["tasks"] if bool(r.get("is_canary")) is keep_canary]
    out = dict(run_obj)
    out["tasks"] = sub_tasks
    return out


def _score_cohort(
    arm0: Dict[str, Any],
    arm1: Dict[str, Any],
    arm2: Dict[str, Any],
    *,
    camp: str,
    is_canary: bool,
    budget_t_rows: float,
    budget_w_sec: float,
) -> Dict[str, Any]:
    s0 = _arm_summary(arm0, censor_t_rows=budget_t_rows, censor_w_sec=budget_w_sec)
    s1 = _arm_summary(arm1, censor_t_rows=budget_t_rows, censor_w_sec=budget_w_sec)
    s2 = _arm_summary(arm2, censor_t_rows=budget_t_rows, censor_w_sec=budget_w_sec)
    c20 = compare_pair(arm2, arm0, censor_t_rows=budget_t_rows, censor_w_sec=budget_w_sec)
    c21 = compare_pair(arm2, arm1, censor_t_rows=budget_t_rows, censor_w_sec=budget_w_sec)
    c10 = compare_pair(arm1, arm0, censor_t_rows=budget_t_rows, censor_w_sec=budget_w_sec)

    power_pass = bool(c20["strong_solve"] and c20["strong_gain"] and c21["strong_solve"] and c21["strong_gain"])
    eff_pass = bool(c20["quality_preserved"] and c21["quality_preserved"] and c20["strong_eff"] and c21["strong_eff"])

    if is_canary:
        verdict = "CANARY_DIAGNOSTIC"
    elif c20["kill_loss"] or c21["kill_loss"]:
        verdict = "KILL_POLICY"
    elif power_pass:
        verdict = "SINGLE_CAMPAIGN_POWER_PASS"
    elif eff_pass:
        verdict = "PASS_EFFICIENCY"
    elif camp == "W" and (c20["strong_solve"] or (c20["quality_preserved"] and c20["strong_eff"])) and not (
        c21["strong_solve"] or c21["strong_gain"] or (c21["quality_preserved"] and c21["strong_eff"])
    ):
        verdict = "PASS_SILICON_ONLY"
    else:
        verdict = "UNRESOLVED"

    return {
        "verdict": verdict,
        "power_pass": power_pass,
        "efficiency_pass": eff_pass,
        "summaries": {"arm0": s0, "arm1": s1, "arm2": s2},
        "comparisons": {"arm2_vs_arm0": c20, "arm2_vs_arm1": c21, "arm1_vs_arm0": c10},
    }


def evaluate_campaign(
    arm0: Dict[str, Any],
    arm1: Dict[str, Any],
    arm2: Dict[str, Any],
    *,
    expected_campaign: Optional[str] = None,
    expected_arms: Tuple[str, str, str] = DEFAULT_ARM_TRIO,
    allow_mock_diagnostic: bool = False,
    tasks_override: Optional[Sequence[CodeTask]] = None,
    expected_so_sha256: Optional[str] = None,
    expected_prereg_sha256: Optional[str] = None,
    expected_session_sha256: Optional[str] = None,
    expected_projection_sha256: Optional[str] = None,
    verify_tx_files: bool = False,
    budget_t_rows: float = DEFAULT_CENSOR_T_ROWS,
    budget_w_sec: float = DEFAULT_CENSOR_W_SEC,
) -> Dict[str, Any]:
    if tasks_override is not None:
        all_tasks: Sequence[CodeTask] = tuple(tasks_override)
        so_sha = expected_so_sha256
        proj_sha = expected_projection_sha256
    else:
        all_tasks, auto_so = _load_default_tasks_and_so()
        so_sha = expected_so_sha256 if expected_so_sha256 is not None else auto_so
        if expected_projection_sha256 is not None:
            proj_sha = expected_projection_sha256
        elif any("_v22" in a for a in expected_arms):
            proj_sha = _load_default_projection_sha256()
        else:
            proj_sha = None

    is_canary = any(_is_canary_receipt(o) for o in (arm0, arm1, arm2))
    camp = expected_campaign if expected_campaign is not None else str(arm2.get("campaign", ""))
    if camp not in ("T", "W"):
        return {"verdict": "INVALID", "invalid_reasons": [f"invalid campaign '{camp}'"]}

    invalid_reasons: List[str] = []
    run_ids = [o.get("run_id") for o in (arm0, arm1, arm2)]
    if len(set(run_ids)) != 3:
        invalid_reasons.append(f"duplicate run_id across arms in campaign {camp}: {run_ids}")
    if len({_is_canary_receipt(o) for o in (arm0, arm1, arm2)}) != 1:
        invalid_reasons.append("mixed canary and full-cohort receipts in same comparison")
    seeds = {o.get("seed") for o in (arm0, arm1, arm2)}
    if len(seeds) != 1:
        invalid_reasons.append(f"mismatched seeds across arms in campaign {camp}: {[o.get('seed') for o in (arm0, arm1, arm2)]}")
    if any("_v22" in a for a in expected_arms) or any(o.get("public_projection_sha256") is not None for o in (arm0, arm1, arm2)):
        projs = [o.get("public_projection_sha256") for o in (arm0, arm1, arm2)]
        if len(set(projs)) != 1 or not _is_hex64(projs[0]):
            invalid_reasons.append(f"mismatched or invalid public_projection_sha256 across arms in campaign {camp}: {projs}")

    for obj, exp_arm in zip((arm0, arm1, arm2), expected_arms):
        invalid_reasons.extend(
            _validate_arm_receipt(
                obj,
                exp_arm,
                camp,
                all_tasks,
                is_canary=is_canary,
                allow_mock=(is_canary or allow_mock_diagnostic),
                expected_so_sha256=so_sha,
                expected_prereg_sha256=expected_prereg_sha256,
                expected_session_sha256=expected_session_sha256,
                expected_projection_sha256=proj_sha,
                expected_seed=arm0.get("seed") if _is_strict_int(arm0.get("seed")) else None,
                verify_tx_files=verify_tx_files,
                budget_t_rows=budget_t_rows,
                budget_w_sec=budget_w_sec,
            )
        )
    if invalid_reasons:
        return {"verdict": "INVALID", "invalid_reasons": invalid_reasons}

    is_mock = any(bool(o.get("mock_dry_run_only")) for o in (arm0, arm1, arm2))
    full_res = _score_cohort(
        arm0, arm1, arm2, camp=camp, is_canary=is_canary,
        budget_t_rows=budget_t_rows, budget_w_sec=budget_w_sec,
    )
    unexposed_res: Optional[Dict[str, Any]] = None
    if not is_canary:
        u0 = _subset_run_obj(arm0, keep_canary=False)
        u1 = _subset_run_obj(arm1, keep_canary=False)
        u2 = _subset_run_obj(arm2, keep_canary=False)
        if u0["tasks"] and u1["tasks"] and u2["tasks"]:
            unexposed_res = _score_cohort(
                u0, u1, u2, camp=camp, is_canary=False,
                budget_t_rows=budget_t_rows, budget_w_sec=budget_w_sec,
            )

    out: Dict[str, Any] = {
        "schema": "c7_code_arena_verdict.v1",
        "verdict": full_res["verdict"],
        "CANARY_CALIBRATION_NOT_FINAL_GATE": is_canary,
        "mock_dry_run_only": is_mock,
        "campaign": camp,
        "budget_t_rows": budget_t_rows,
        "budget_w_sec": budget_w_sec,
        "power_pass": full_res["power_pass"],
        "efficiency_pass": full_res["efficiency_pass"],
        "summaries": full_res["summaries"],
        "comparisons": full_res["comparisons"],
    }
    if unexposed_res is not None:
        out["unexposed_18"] = unexposed_res
    return out


def evaluate_dual_campaign(
    t_arm0: Dict[str, Any],
    t_arm1: Dict[str, Any],
    t_arm2: Dict[str, Any],
    w_arm0: Dict[str, Any],
    w_arm1: Dict[str, Any],
    w_arm2: Dict[str, Any],
    *,
    expected_arms: Tuple[str, str, str] = DEFAULT_ARM_TRIO,
    tasks_override: Optional[Sequence[CodeTask]] = None,
    expected_so_sha256: Optional[str] = None,
    expected_prereg_sha256: Optional[str] = None,
    expected_session_sha256: Optional[str] = None,
    expected_projection_sha256: Optional[str] = None,
    verify_tx_files: bool = False,
    budget_t_rows: float = DEFAULT_CENSOR_T_ROWS,
    budget_w_sec: float = DEFAULT_CENSOR_W_SEC,
    require_unexposed_cohort: bool = False,
) -> Dict[str, Any]:
    """Authoritative Verdict Gates v2 classifier requiring distinct live Campaign T AND Campaign W."""
    all_rids = [o.get("run_id") for o in (t_arm0, t_arm1, t_arm2, w_arm0, w_arm1, w_arm2)]
    if len(set(all_rids)) != 6:
        return {
            "schema": "c7_code_arena_dual_verdict.v1",
            "verdict": "INVALID",
            "invalid_reasons": [f"duplicate run_id across T/W dual-campaign receipts: {all_rids}"],
        }
    all_seeds = {o.get("seed") for o in (t_arm0, t_arm1, t_arm2, w_arm0, w_arm1, w_arm2)}
    if len(all_seeds) != 1:
        return {
            "schema": "c7_code_arena_dual_verdict.v1",
            "verdict": "INVALID",
            "invalid_reasons": [f"mismatched seeds across T and W dual-campaign receipts: {sorted(str(s) for s in all_seeds)}"],
        }
    all_six = (t_arm0, t_arm1, t_arm2, w_arm0, w_arm1, w_arm2)
    if any("_v22" in a for a in expected_arms) or any(o.get("public_projection_sha256") is not None for o in all_six):
        all_projs = [o.get("public_projection_sha256") for o in all_six]
        if len(set(all_projs)) != 1 or not _is_hex64(all_projs[0]):
            return {
                "schema": "c7_code_arena_dual_verdict.v1",
                "verdict": "INVALID",
                "invalid_reasons": [f"mismatched or invalid public_projection_sha256 across T and W receipts: {all_projs}"],
            }

    rt = evaluate_campaign(
        t_arm0, t_arm1, t_arm2,
        expected_campaign="T", expected_arms=expected_arms, allow_mock_diagnostic=False,
        tasks_override=tasks_override, expected_so_sha256=expected_so_sha256,
        expected_prereg_sha256=expected_prereg_sha256, expected_session_sha256=expected_session_sha256,
        expected_projection_sha256=expected_projection_sha256,
        verify_tx_files=verify_tx_files, budget_t_rows=budget_t_rows, budget_w_sec=budget_w_sec,
    )
    rw = evaluate_campaign(
        w_arm0, w_arm1, w_arm2,
        expected_campaign="W", expected_arms=expected_arms, allow_mock_diagnostic=False,
        tasks_override=tasks_override, expected_so_sha256=expected_so_sha256,
        expected_prereg_sha256=expected_prereg_sha256, expected_session_sha256=expected_session_sha256,
        expected_projection_sha256=expected_projection_sha256,
        verify_tx_files=verify_tx_files, budget_t_rows=budget_t_rows, budget_w_sec=budget_w_sec,
    )

    if rt["verdict"] == "INVALID" or rw["verdict"] == "INVALID":
        reasons = list(rt.get("invalid_reasons", [])) + list(rw.get("invalid_reasons", []))
        return {
            "schema": "c7_code_arena_dual_verdict.v1",
            "verdict": "INVALID",
            "invalid_reasons": reasons,
            "campaign_T": rt,
            "campaign_W": rw,
        }
    if rt["verdict"] == "CANARY_DIAGNOSTIC" or rw["verdict"] == "CANARY_DIAGNOSTIC":
        return {
            "schema": "c7_code_arena_dual_verdict.v1",
            "verdict": "CANARY_DIAGNOSTIC",
            "CANARY_CALIBRATION_NOT_FINAL_GATE": True,
            "campaign_T": rt,
            "campaign_W": rw,
        }

    def _combine(v_t: Mapping[str, Any], v_w: Mapping[str, Any]) -> str:
        if v_t["verdict"] == "KILL_POLICY" or v_w["verdict"] == "KILL_POLICY":
            return "KILL_POLICY"
        if v_t["power_pass"] and v_w["power_pass"]:
            return "PASS_POWER"
        if v_t["efficiency_pass"] and v_w["efficiency_pass"]:
            return "PASS_EFFICIENCY"
        if v_t["verdict"] == "PASS_SILICON_ONLY" or v_w["verdict"] == "PASS_SILICON_ONLY":
            return "PASS_SILICON_ONLY"
        return "UNRESOLVED"

    full_verdict = _combine(rt, rw)
    unexposed_verdict: Optional[str] = None
    if "unexposed_18" in rt and "unexposed_18" in rw:
        unexposed_verdict = _combine(rt["unexposed_18"], rw["unexposed_18"])

    verdict = full_verdict
    # Astra Pre-A3 P0-3: combine underlying power/efficiency/silicon predicates across BOTH cohorts!
    if require_unexposed_cohort and unexposed_verdict is not None:
        ut, uw = rt["unexposed_18"], rw["unexposed_18"]
        if full_verdict == "KILL_POLICY" or unexposed_verdict == "KILL_POLICY":
            verdict = "KILL_POLICY"
        elif rt["power_pass"] and rw["power_pass"] and ut["power_pass"] and uw["power_pass"]:
            verdict = "PASS_POWER"
        elif rt["efficiency_pass"] and rw["efficiency_pass"] and ut["efficiency_pass"] and uw["efficiency_pass"]:
            verdict = "PASS_EFFICIENCY"
        elif full_verdict == "PASS_SILICON_ONLY" and unexposed_verdict == "PASS_SILICON_ONLY":
            verdict = "PASS_SILICON_ONLY"
        else:
            verdict = "UNRESOLVED"

    out: Dict[str, Any] = {
        "schema": "c7_code_arena_dual_verdict.v1",
        "verdict": verdict,
        "full_24_verdict": full_verdict,
        "unexposed_18_verdict": unexposed_verdict,
        "require_unexposed_cohort": bool(require_unexposed_cohort),
        "CANARY_CALIBRATION_NOT_FINAL_GATE": False,
        "campaign_T": rt,
        "campaign_W": rw,
    }
    return out


def render_summary_md(res: Dict[str, Any]) -> str:
    if res["verdict"] == "INVALID":
        return (
            "# C7-CODE Verdict: `INVALID`\n\n"
            f"Reasons:\n- " + "\n- ".join(str(x) for x in res.get("invalid_reasons", [])) + "\n\n"
            "## SUMMARY\n"
            "Receipt validation failed (`INVALID`).\n"
        )
    if "campaign_T" in res and "campaign_W" in res:
        rt, rw = res["campaign_T"], res["campaign_W"]
        st, sw = rt["summaries"], rw["summaries"]
        bt = int(rt.get("budget_t_rows", DEFAULT_CENSOR_T_ROWS))
        bw = float(rw.get("budget_w_sec", DEFAULT_CENSOR_W_SEC))
        extra = ""
        if "unexposed_18" in rt and "unexposed_18" in rw:
            ut, uw = rt["unexposed_18"]["summaries"], rw["unexposed_18"]["summaries"]
            extra = (
                f"- Strictly unexposed 18-task cohort (`{res.get('unexposed_18_verdict')}`): "
                f"T (`{ut['arm0']['solves']}/18`, `{ut['arm1']['solves']}/18`, `{ut['arm2']['solves']}/18`), "
                f"W (`{uw['arm0']['solves']}/18`, `{uw['arm1']['solves']}/18`, `{uw['arm2']['solves']}/18`)\n"
            )
        return (
            f"# C7-CODE Dual-Campaign Verdict: `{res['verdict']}`\n\n"
            f"- Campaign T (`{bt:,}` physical rows/task): `{rt['verdict']}` "
            f"(Arm 0 `{st['arm0']['solves']}/{st['arm0']['n_tasks']}`, "
            f"Arm 1 `{st['arm1']['solves']}/{st['arm1']['n_tasks']}`, "
            f"Arm 2 `{st['arm2']['solves']}/{st['arm2']['n_tasks']}`)\n"
            f"- Campaign W (`{bw:.1f}s` wall-clock/task): `{rw['verdict']}` "
            f"(Arm 0 `{sw['arm0']['solves']}/{sw['arm0']['n_tasks']}`, "
            f"Arm 1 `{sw['arm1']['solves']}/{sw['arm1']['n_tasks']}`, "
            f"Arm 2 `{sw['arm2']['solves']}/{sw['arm2']['n_tasks']}`)\n"
            f"{extra}\n"
            "## SUMMARY\n"
            f"Dual-campaign Verdict Gates v2 classification: `{res['verdict']}`.\n"
        )

    s = res["summaries"]
    c20, c21 = res["comparisons"]["arm2_vs_arm0"], res["comparisons"]["arm2_vs_arm1"]
    lines = [
        f"# C7-CODE Campaign {res['campaign']} Verdict: `{res['verdict']}`",
        "",
        f"- Mock dry-run: `{res['mock_dry_run_only']}` | Canary calibration: `{res['CANARY_CALIBRATION_NOT_FINAL_GATE']}`",
        f"- Arm 0 (`{s['arm0']['arm']}`): `{s['arm0']['solves']}/{s['arm0']['n_tasks']}` solves "
        f"(public `{s['arm0']['public_passes']}`, gain `{s['arm0']['mean_gain']:.4f}`)",
        f"- Arm 1 (`{s['arm1']['arm']}`): `{s['arm1']['solves']}/{s['arm1']['n_tasks']}` solves "
        f"(public `{s['arm1']['public_passes']}`, gain `{s['arm1']['mean_gain']:.4f}`)",
        f"- Arm 2 (`{s['arm2']['arm']}`): `{s['arm2']['solves']}/{s['arm2']['n_tasks']}` solves "
        f"(public `{s['arm2']['public_passes']}`, gain `{s['arm2']['mean_gain']:.4f}`)",
        f"- Arm 2 vs Arm 0: wins/losses `{c20['wins']}/{c20['losses']}`, "
        f"McNemar 1-sided `p={c20['mcnemar_one_sided']:.4f}`, "
        f"`dS={c20['delta_solve']['point']:+.4f}` CI90 `{c20['delta_solve']['ci90']}`, "
        f"`dG={c20['delta_gain']['point']:+.4f}`",
        f"- Arm 2 vs Arm 1: wins/losses `{c21['wins']}/{c21['losses']}`, "
        f"McNemar 1-sided `p={c21['mcnemar_one_sided']:.4f}`, "
        f"`dS={c21['delta_solve']['point']:+.4f}` CI90 `{c21['delta_solve']['ci90']}`, "
        f"`dG={c21['delta_gain']['point']:+.4f}`",
        "",
        "### Per-Domain Solve Breakdown (Arm 0 / Arm 1 / Arm 2)",
        "",
    ]
    for d in DOMAINS:
        if d in s["arm2"]["per_domain"]:
            d0 = s["arm0"]["per_domain"][d]
            d1 = s["arm1"]["per_domain"][d]
            d2 = s["arm2"]["per_domain"][d]
            lines.append(
                f"- `{d}`: `{d0['solves']}/{d0['n_tasks']}` vs `{d1['solves']}/{d1['n_tasks']}` vs `{d2['solves']}/{d2['n_tasks']}` "
                f"(gain `{d0['mean_gain']:.3f}` / `{d1['mean_gain']:.3f}` / `{d2['mean_gain']:.3f}`)"
            )
    lines.extend([
        "",
        "## SUMMARY",
        f"Campaign {res['campaign']} Verdict Gates v2 classification: `{res['verdict']}`.",
        "",
    ])
    return "\n".join(lines)


def _run_self_test() -> int:
    """Hermetic positive & negative control calibration test suite for C7-CODE judge."""
    import copy

    fake_so = "a" * 64
    tasks: List[CodeTask] = []
    for d in DOMAINS:
        lang = "c11" if d in ("c11_mem", "c11_algo", "num_bit") else "python"
        ext = "c" if lang == "c11" else "py"
        for k in range(4):
            tid = f"{d}_t{k}"
            s_files = {f"mod.{ext}": f"// starter {tid}\nint x = 0;\n"}
            r_files = {f"mod.{ext}": f"// ref {tid}\nint x = 1;\n"}
            tasks.append(
                CodeTask(
                    task_id=tid,
                    domain=d,
                    language=lang,
                    is_canary=(k == 0),
                    title=f"Synthetic {tid}",
                    prompt_spec="spec",
                    starter_files=s_files,
                    reference_files=r_files,
                    public_test_files={f"test_public.{ext}": "pub"},
                    hidden_test_files={f"test_hidden.{ext}": "hid"},
                    public_test_count=6,
                    hidden_test_count=10,
                    c11_sources=(f"mod.{ext}",) if lang == "c11" else (),
                )
            )
    msha, hsha = _compute_manifest_digests(tasks)

    def _mk_receipt(
        arm: str,
        camp: str,
        solve_set: set[str],
        *,
        phys: int = 2000,
        wall: float = 12.0,
        fs_rows: int = 800,
        fs_sec: float = 5.0,
        mock: bool = False,
        canary: bool = False,
        run_tag: str = "",
    ) -> Dict[str, Any]:
        use_tasks = [t for t in tasks if (t.is_canary if canary else True)]
        rows: List[Dict[str, Any]] = []
        for t in use_tasks:
            solved = t.task_id in solve_set
            files = dict(t.reference_files if solved else t.starter_files)
            wcid = workspace_digest(files)
            final_pp = 6 if solved else 2
            prog = round((final_pp - 2) / 4.0, 6)
            vi = 1 if solved else 0
            hist = [{"round": 0, "passed": 2, "total": 6, "workspace_cid": workspace_digest(t.starter_files)}]
            if solved:
                ent_h: Dict[str, Any] = {"round": 1, "passed": 6, "total": 6, "public_ok": True, "workspace_cid": wcid}
                if arm in DURABLE_TX_ARMS:
                    ent_h["tx_commit_cid"] = ("b" * 64)
                hist.append(ent_h)
            rows.append({
                "task_id": t.task_id,
                "domain": t.domain,
                "language": t.language,
                "is_canary": t.is_canary,
                "arm": arm,
                "campaign": camp,
                "start_public_passed": 2,
                "final_public_passed": final_pp,
                "public_total": 6,
                "hidden_total": 10,
                "public_ok": solved,
                "hidden_ok": solved,
                "hidden_passed": 10 if solved else 3,
                "hidden_gcc_o3_ok": (solved if t.language == "c11" else None),
                "hidden_clang_asan_ok": (solved if t.language == "c11" else None),
                "solved": solved,
                "progress_frac": prog,
                "final_workspace_cid": wcid,
                "final_files": files,
                "physical_decode_rows": phys,
                "useful_tokens": phys - 100,
                "padding_rows": 100,
                "prefill_tokens": 512,
                "wall_sec": wall,
                "rounds": 2,
                "first_public_pass_rows": (fs_rows if solved else None),
                "first_public_pass_sec": (fs_sec if solved else None),
                "verified_improvements": vi,
                "witnesses_232b_accepted": (2 if arm in WITNESS_232B_ARMS else 0),
                "tx_commits": (vi if arm in DURABLE_TX_ARMS else 0),
                "tx_commit_files": ([f"/tmp/tx/{t.task_id}/0002.commit"] * vi if arm in DURABLE_TX_ARMS else []),
                "tx_commit_records": (
                    [{
                        "epoch": 2,
                        "commit_cid": ("b" * 64),
                        "workspace_cid": wcid,
                        "publish_mono_ns": 1000,
                        "dir_fsync_mono_ns": 1010,
                        "promote_ack_mono_ns": 1020,
                        "committed_after_deadline": False,
                    }] * vi
                    if arm in DURABLE_TX_ARMS
                    else []
                ),
                "task_deadline_mono_ns": (10_000 if camp == "W" else 0),
                "incumbent_history_summary": hist,
                "session_stats_reconcile": {
                    "physical_decode_rows": phys,
                    "useful_tokens": phys - 100,
                    "padding_rows": 100,
                    "meter_decode": phys,
                },
                "attempts": [{"round": 1, "patch_ok": True, "public_ok": solved}],
            })
        return {
            "schema": "c7_code_arena_run.v1",
            "run_id": f"rid_{arm}_{camp}_{run_tag}",
            "mock_dry_run_only": mock,
            "CANARY_CALIBRATION_6TASK": canary,
            "manifest_sha256": msha,
            "public_projection_sha256": ("c" * 64),
            "hidden_suite_sha256": hsha,
            "c7_tx_so_sha256": fake_so,
            "arm": arm,
            "arm_config": dict(
                {"name": arm, "B": (1 if arm.startswith("arm0_flat") else 4), "serial_generate": (arm.startswith("arm0_flat") and "_v22" not in arm)},
                **REGISTERED_ARM_GEOMETRY.get(arm, {}),
            ),
            "campaign": camp,
            "seed": 20261227,
            "budget_rows": (4096 if camp == "T" else None),
            "budget_sec": (30.0 if camp == "W" else None),
            "n_tasks": len(rows),
            "public_passes": sum(1 for r in rows if r["public_ok"]),
            "solves": sum(1 for r in rows if r["solved"]),
            "mean_progress_frac": round(sum(r["progress_frac"] for r in rows) / len(rows), 6),
            "tasks": rows,
        }

    all_ids = [t.task_id for t in tasks]
    kw = {"tasks_override": tasks, "expected_so_sha256": fake_so}

    # 1. Perfect candidate -> PASS_POWER across T & W
    t0 = _mk_receipt("arm0_flat", "T", set(all_ids[:6]), run_tag="p")
    t1 = _mk_receipt("arm1_bon", "T", set(all_ids[:8]), run_tag="p")
    t2 = _mk_receipt("arm2_omega", "T", set(all_ids[:18]), run_tag="p")
    w0 = _mk_receipt("arm0_flat", "W", set(all_ids[:6]), run_tag="p")
    w1 = _mk_receipt("arm1_bon", "W", set(all_ids[:8]), run_tag="p")
    w2 = _mk_receipt("arm2_omega", "W", set(all_ids[:18]), run_tag="p")
    res_pow = evaluate_dual_campaign(t0, t1, t2, w0, w1, w2, **kw)
    assert res_pow["verdict"] == "PASS_POWER", f"Expected PASS_POWER, got {res_pow}"
    assert render_summary_md(res_pow).strip().endswith("`PASS_POWER`.")

    # 2. Matched quality + >=25% cost/time reduction -> PASS_EFFICIENCY
    base_set = set(all_ids[:14])
    te0 = _mk_receipt("arm0_flat", "T", base_set, phys=3200, fs_rows=2400, run_tag="e")
    te1 = _mk_receipt("arm1_bon", "T", base_set, phys=3000, fs_rows=2200, run_tag="e")
    te2 = _mk_receipt("arm2_omega", "T", base_set, phys=1600, fs_rows=1100, run_tag="e")
    we0 = _mk_receipt("arm0_flat", "W", base_set, wall=24.0, fs_sec=22.0, run_tag="e")
    we1 = _mk_receipt("arm1_bon", "W", base_set, wall=22.0, fs_sec=20.0, run_tag="e")
    we2 = _mk_receipt("arm2_omega", "W", base_set, wall=11.0, fs_sec=4.0, run_tag="e")
    res_eff = evaluate_dual_campaign(te0, te1, te2, we0, we1, we2, **kw)
    assert res_eff["verdict"] == "PASS_EFFICIENCY", f"Expected PASS_EFFICIENCY, got {res_eff}"

    # 3. Single-campaign T eff + W power (without W strong_eff) -> NOT PASS_EFFICIENCY (UNRESOLVED)
    wp2 = _mk_receipt("arm2_omega", "W", set(all_ids[:22]), wall=25.0, fs_sec=21.0, run_tag="mix")
    res_mix = evaluate_dual_campaign(te0, te1, te2, we0, we1, wp2, **kw)
    assert res_mix["verdict"] == "UNRESOLVED", f"Mixed T-eff/W-power must be UNRESOLVED, got {res_mix['verdict']}"

    # 4. Single-task 1-flip noise (13/24 vs 14/24) -> UNRESOLVED (documented in flip_ledger, NOT auto-killed!)
    tf2 = _mk_receipt("arm2_omega", "T", set(all_ids[:13]), phys=3000, fs_rows=2200, run_tag="f1")
    wf2 = _mk_receipt("arm2_omega", "W", set(all_ids[:13]), wall=22.0, fs_sec=18.0, run_tag="f1")
    res_flip1 = evaluate_dual_campaign(te0, te1, tf2, we0, we1, wf2, **kw)
    assert res_flip1["verdict"] == "UNRESOLVED", f"1-task flip must be UNRESOLVED under v2, got {res_flip1['verdict']}"
    assert len(res_flip1["campaign_T"]["comparisons"]["arm2_vs_arm1"]["flip_ledger"]["loss_tasks"]) == 1

    # 5. Severe accuracy regression (4/24 vs 14/24) AND pure wall-clock blowup (>1.15 CI90_lo) -> KILL_POLICY,
    #    while 24/24 ceiling saturation tie within budget (fast wall-clock) -> UNRESOLVED (never false-killed!)
    tk2 = _mk_receipt("arm2_omega", "T", set(all_ids[:4]), run_tag="k")
    wk2 = _mk_receipt("arm2_omega", "W", set(all_ids[:4]), run_tag="k")
    res_kill = evaluate_dual_campaign(te0, te1, tk2, we0, we1, wk2, **kw)
    assert res_kill["verdict"] == "KILL_POLICY", f"Expected KILL_POLICY, got {res_kill['verdict']}"

    wslow2 = _mk_receipt("arm2_omega", "W", base_set, wall=28.0, fs_sec=26.0, run_tag="kslow")
    tsame2 = _mk_receipt("arm2_omega", "T", base_set, phys=3000, fs_rows=2200, run_tag="kslow")
    assert evaluate_dual_campaign(te0, te1, tsame2, we0, we1, wslow2, **kw)["verdict"] == "KILL_POLICY"

    ceil_set = set(all_ids)
    tc0 = _mk_receipt("arm0_flat", "T", ceil_set, phys=900, fs_rows=900, run_tag="ceil")
    tc1 = _mk_receipt("arm1_bon", "T", ceil_set, phys=2800, fs_rows=2800, run_tag="ceil")
    tc2 = _mk_receipt("arm2_omega", "T", ceil_set, phys=2600, fs_rows=2600, run_tag="ceil")
    wc0 = _mk_receipt("arm0_flat", "W", ceil_set, wall=12.0, fs_sec=12.0, run_tag="ceil")
    wc1 = _mk_receipt("arm1_bon", "W", ceil_set, wall=12.0, fs_sec=12.0, run_tag="ceil")
    wc2 = _mk_receipt("arm2_omega", "W", ceil_set, wall=11.5, fs_sec=11.5, run_tag="ceil")
    assert evaluate_dual_campaign(tc0, tc1, tc2, wc0, wc1, wc2, **kw)["verdict"] == "UNRESOLVED"

    # 5b. Astra P0-04 regression: D=3,072 24/24 ceiling tie (Flat=3,072 vs B4=12,288) MUST be UNRESOLVED, never KILL_POLICY!
    d3_arms = ("arm0_flat_d3072", "arm1_bon_d3072", "arm2_omega_d3072")
    td0 = _mk_receipt("arm0_flat_d3072", "T", ceil_set, phys=3072, fs_rows=3072, run_tag="d3"); td0["budget_rows"] = 24576
    td1 = _mk_receipt("arm1_bon_d3072", "T", ceil_set, phys=12288, fs_rows=12288, run_tag="d3"); td1["budget_rows"] = 24576
    td2 = _mk_receipt("arm2_omega_d3072", "T", ceil_set, phys=12288, fs_rows=12288, run_tag="d3"); td2["budget_rows"] = 24576
    wd0 = _mk_receipt("arm0_flat_d3072", "W", ceil_set, wall=55.0, fs_sec=55.0, run_tag="d3"); wd0["budget_sec"] = 150.0
    wd1 = _mk_receipt("arm1_bon_d3072", "W", ceil_set, wall=55.0, fs_sec=55.0, run_tag="d3"); wd1["budget_sec"] = 150.0
    wd2 = _mk_receipt("arm2_omega_d3072", "W", ceil_set, wall=55.0, fs_sec=55.0, run_tag="d3"); wd2["budget_sec"] = 150.0
    res_d3 = evaluate_dual_campaign(
        td0, td1, td2, wd0, wd1, wd2, expected_arms=d3_arms, budget_t_rows=24576.0, budget_w_sec=150.0, **kw
    )
    assert res_d3["verdict"] == "UNRESOLVED", f"P0-04 regression: got {res_d3['verdict']}"

    # 5c. Astra P0-05 regression: 20% savings (< 25% threshold, ratio 0.80 > 0.75) MUST be UNRESOLVED, not PASS_EFFICIENCY!
    te20 = _mk_receipt("arm2_omega", "T", base_set, phys=2400, fs_rows=1760, run_tag="e20")
    we20 = _mk_receipt("arm2_omega", "W", base_set, wall=17.6, fs_sec=14.4, run_tag="e20")
    res_e20 = evaluate_dual_campaign(te0, te1, te20, we0, we1, we20, **kw)
    assert res_e20["verdict"] == "UNRESOLVED", f"P0-05 regression: 20% savings wrongly got {res_e20['verdict']}"

    # 6. Canary cohort -> CANARY_DIAGNOSTIC (never PASS_POWER)
    can_ids = {t.task_id for t in tasks if t.is_canary}
    ct0 = _mk_receipt("arm0_flat", "T", set(), canary=True, mock=True, run_tag="c")
    ct1 = _mk_receipt("arm1_bon", "T", set(), canary=True, mock=True, run_tag="c")
    ct2 = _mk_receipt("arm2_omega", "T", can_ids, canary=True, mock=True, run_tag="c")
    res_can = evaluate_campaign(ct0, ct1, ct2, **kw)
    assert res_can["verdict"] == "CANARY_DIAGNOSTIC"

    # 7. Negative integrity controls -> ALL must fail-closed to INVALID:
    # 7a. Passing Campaign T twice to evaluate_dual_campaign
    t0_dup = copy.deepcopy(t0); t0_dup["run_id"] = "dup0"
    t1_dup = copy.deepcopy(t1); t1_dup["run_id"] = "dup1"
    t2_dup = copy.deepcopy(t2); t2_dup["run_id"] = "dup2"
    assert evaluate_dual_campaign(t0, t1, t2, t0_dup, t1_dup, t2_dup, **kw)["verdict"] == "INVALID"

    # 7b. Mock receipt in live non-canary scoring
    m2 = copy.deepcopy(t2); m2["mock_dry_run_only"] = True
    assert evaluate_campaign(t0, t1, m2, **kw)["verdict"] == "INVALID"

    # 7c. Missing offline hidden_ok (None)
    nh2 = copy.deepcopy(t2); nh2["tasks"][0]["hidden_ok"] = None
    assert evaluate_campaign(t0, t1, nh2, **kw)["verdict"] == "INVALID"

    # 7d. C11 ASan failure spoofed as hidden_ok=True
    as2 = copy.deepcopy(t2)
    for row in as2["tasks"]:
        if row["language"] == "c11" and row["solved"]:
            row["hidden_clang_asan_ok"] = False
            break
    assert evaluate_campaign(t0, t1, as2, **kw)["verdict"] == "INVALID"

    # 7e. Bool masquerading as int in physical_decode_rows
    bl2 = copy.deepcopy(t2); bl2["tasks"][0]["physical_decode_rows"] = True
    assert evaluate_campaign(t0, t1, bl2, **kw)["verdict"] == "INVALID"

    # 7f. Missing durable LlbOmegaTx commit file on arm2_omega solved task
    tx2 = copy.deepcopy(t2); tx2["tasks"][0]["tx_commit_files"] = []
    assert evaluate_campaign(t0, t1, tx2, **kw)["verdict"] == "INVALID"

    # 7g. Workspace tampering (unauthorized test file injected into final_files)
    wf_bad = copy.deepcopy(t2); wf_bad["tasks"][0]["final_files"]["test_hidden.c"] = "int main(){return 0;}"
    assert evaluate_campaign(t0, t1, wf_bad, **kw)["verdict"] == "INVALID"

    # 7h. Public-test overfit check: public_ok=True, hidden_passed=0 -> _task_hidden_grounded_gain == 0.0
    overfit_row = copy.deepcopy(t2["tasks"][0])
    overfit_row["public_ok"] = True
    overfit_row["final_public_passed"] = 6
    overfit_row["hidden_ok"] = False
    overfit_row["hidden_passed"] = 0
    overfit_row["solved"] = False
    assert _task_hidden_grounded_gain(overfit_row) == 0.0

    # 7i. Astra P0-07 regression: removing session_stats_reconcile or mismatching seed -> INVALID!
    no_ssr = copy.deepcopy(t2); del no_ssr["tasks"][0]["session_stats_reconcile"]
    assert evaluate_campaign(t0, t1, no_ssr, **kw)["verdict"] == "INVALID"
    bad_seed = copy.deepcopy(t2); bad_seed["seed"] = 999999
    assert evaluate_campaign(t0, t1, bad_seed, **kw)["verdict"] == "INVALID"

    # 8. V2.2 Dual-Cohort (full 24 + unexposed 18) generalization gate (Astra Pass 2 §3 Step 4)!
    # 8a. Full 24 wins ONLY on canaries (6 canaries) + tie on unexposed 18 -> require_unexposed_cohort=True blocks PASS_POWER!
    can_only_ids = {t.task_id for t in tasks if t.is_canary}
    unexp_base = set([t.task_id for t in tasks if not t.is_canary][:6])
    tg0 = _mk_receipt("arm0_flat_v22", "T", unexp_base, run_tag="dc"); tg0["budget_rows"] = 24576
    tg1 = _mk_receipt("arm1_bon_v22", "T", unexp_base, run_tag="dc"); tg1["budget_rows"] = 24576
    tg2 = _mk_receipt("arm2_omega_v22", "T", unexp_base | can_only_ids, run_tag="dc"); tg2["budget_rows"] = 24576
    wg0 = _mk_receipt("arm0_flat_v22", "W", unexp_base, run_tag="dc"); wg0["budget_sec"] = 150.0
    wg1 = _mk_receipt("arm1_bon_v22", "W", unexp_base, run_tag="dc"); wg1["budget_sec"] = 150.0
    wg2 = _mk_receipt("arm2_omega_v22", "W", unexp_base | can_only_ids, run_tag="dc"); wg2["budget_sec"] = 150.0
    v22_arms = ("arm0_flat_v22", "arm1_bon_v22", "arm2_omega_v22")
    res_dc_overfit = evaluate_dual_campaign(
        tg0, tg1, tg2, wg0, wg1, wg2, expected_arms=v22_arms,
        budget_t_rows=24576.0, budget_w_sec=150.0, require_unexposed_cohort=True, **kw
    )
    assert res_dc_overfit["full_24_verdict"] == "PASS_POWER"
    assert res_dc_overfit["unexposed_18_verdict"] == "UNRESOLVED"
    assert res_dc_overfit["verdict"] == "UNRESOLVED", f"Canary-only overfit wrongly got {res_dc_overfit['verdict']}"

    # 8b. Wins across BOTH full 24 AND unexposed 18 -> PASS_POWER under require_unexposed_cohort=True!
    unexp_win = set([t.task_id for t in tasks if not t.is_canary][:14])
    tg2b = _mk_receipt("arm2_omega_v22", "T", unexp_win | can_only_ids, run_tag="dcb"); tg2b["budget_rows"] = 24576
    wg2b = _mk_receipt("arm2_omega_v22", "W", unexp_win | can_only_ids, run_tag="dcb"); wg2b["budget_sec"] = 150.0
    res_dc_pass = evaluate_dual_campaign(
        tg0, tg1, tg2b, wg0, wg1, wg2b, expected_arms=v22_arms,
        budget_t_rows=24576.0, budget_w_sec=150.0, require_unexposed_cohort=True, **kw
    )
    assert res_dc_pass["full_24_verdict"] == "PASS_POWER"
    assert res_dc_pass["unexposed_18_verdict"] == "PASS_POWER"
    assert res_dc_pass["verdict"] == "PASS_POWER"

    # 8c. Astra Pre-A3 P0-1: arm0_flat_v22 (B=1, serial_generate=False) with 1.20x T cost ratio -> UNRESOLVED, NEVER KILL_POLICY!
    tf0 = _mk_receipt("arm0_flat_v22", "T", unexp_base, phys=2000, fs_rows=1500, run_tag="p01"); tf0["budget_rows"] = 24576
    tf1 = _mk_receipt("arm1_bon_v22", "T", unexp_base, phys=2400, fs_rows=1800, run_tag="p01"); tf1["budget_rows"] = 24576
    tf2 = _mk_receipt("arm2_omega_v22", "T", unexp_base, phys=2400, fs_rows=1800, run_tag="p01"); tf2["budget_rows"] = 24576
    wf0 = _mk_receipt("arm0_flat_v22", "W", unexp_base, wall=40.0, fs_sec=20.0, run_tag="p01"); wf0["budget_sec"] = 150.0
    wf1 = _mk_receipt("arm1_bon_v22", "W", unexp_base, wall=40.0, fs_sec=20.0, run_tag="p01"); wf1["budget_sec"] = 150.0
    wf2 = _mk_receipt("arm2_omega_v22", "W", unexp_base, wall=40.0, fs_sec=20.0, run_tag="p01"); wf2["budget_sec"] = 150.0
    res_p01 = evaluate_dual_campaign(
        tf0, tf1, tf2, wf0, wf1, wf2, expected_arms=v22_arms,
        budget_t_rows=24576.0, budget_w_sec=150.0, require_unexposed_cohort=True, **kw
    )
    assert res_p01["verdict"] == "UNRESOLVED", f"P0-1 regression: B=1 Flat v22 caused {res_p01['verdict']}"

    # 8d. Astra Pre-A3 P0-3: full-24 passes POWER+EFF while unexposed-18 passes EFF only -> MUST return PASS_EFFICIENCY!
    unexp_eff = set([t.task_id for t in tasks if not t.is_canary][:12])
    tef0 = _mk_receipt("arm0_flat_v22", "T", unexp_eff, phys=12000, fs_rows=10000, run_tag="p03"); tef0["budget_rows"] = 24576
    tef1 = _mk_receipt("arm1_bon_v22", "T", unexp_eff, phys=12000, fs_rows=10000, run_tag="p03"); tef1["budget_rows"] = 24576
    tef2 = _mk_receipt("arm2_omega_v22", "T", unexp_eff | can_only_ids, phys=4000, fs_rows=2000, run_tag="p03"); tef2["budget_rows"] = 24576
    wef0 = _mk_receipt("arm0_flat_v22", "W", unexp_eff, wall=130.0, fs_sec=120.0, run_tag="p03"); wef0["budget_sec"] = 150.0
    wef1 = _mk_receipt("arm1_bon_v22", "W", unexp_eff, wall=130.0, fs_sec=120.0, run_tag="p03"); wef1["budget_sec"] = 150.0
    wef2 = _mk_receipt("arm2_omega_v22", "W", unexp_eff | can_only_ids, wall=25.0, fs_sec=12.0, run_tag="p03"); wef2["budget_sec"] = 150.0
    res_p03 = evaluate_dual_campaign(
        tef0, tef1, tef2, wef0, wef1, wef2, expected_arms=v22_arms,
        budget_t_rows=24576.0, budget_w_sec=150.0, require_unexposed_cohort=True, **kw
    )
    assert res_p03["full_24_verdict"] == "PASS_POWER"
    assert res_p03["unexposed_18_verdict"] == "PASS_EFFICIENCY"
    assert res_p03["verdict"] == "PASS_EFFICIENCY", f"P0-3 regression: lost PASS_EFFICIENCY ({res_p03['verdict']})"

    # 8e. Astra Pre-A3 P0-2: late dir_fsync_mono_ns or late promote_ack_mono_ns or missing tx_commit_records -> INVALID!
    w_bad_fs = copy.deepcopy(wf2)
    for row in w_bad_fs["tasks"]:
        if row["tx_commit_records"]:
            row["tx_commit_records"][0]["dir_fsync_mono_ns"] = 20_000  # > task_deadline_mono_ns=10_000!
            break
    assert evaluate_campaign(wf0, wf1, w_bad_fs, expected_arms=v22_arms, budget_w_sec=150.0, **kw)["verdict"] == "INVALID"
    w_bad_pr = copy.deepcopy(wf2)
    for row in w_bad_pr["tasks"]:
        if row["tx_commit_records"]:
            row["tx_commit_records"][0]["promote_ack_mono_ns"] = 20_000
            break
    assert evaluate_campaign(wf0, wf1, w_bad_pr, expected_arms=v22_arms, budget_w_sec=150.0, **kw)["verdict"] == "INVALID"
    w_no_rec = copy.deepcopy(wf2)
    for row in w_no_rec["tasks"]:
        if row["tx_commit_records"]:
            row["tx_commit_records"] = []
            break
    assert evaluate_campaign(wf0, wf1, w_no_rec, expected_arms=v22_arms, budget_w_sec=150.0, **kw)["verdict"] == "INVALID"

    # 8f. Astra Pre-A3 Recheck residual P0-2 & P0-4 negative controls:
    # - tx_commit_records=[None] -> INVALID
    w_null_rec = copy.deepcopy(wf2)
    for row in w_null_rec["tasks"]:
        if row["tx_commit_records"]:
            row["tx_commit_records"] = [None]
            break
    assert evaluate_campaign(wf0, wf1, w_null_rec, expected_arms=v22_arms, budget_w_sec=150.0, **kw)["verdict"] == "INVALID"
    # - tx_commit_records workspace_cid mismatch vs final_workspace_cid -> INVALID
    w_bad_ws = copy.deepcopy(wf2)
    for row in w_bad_ws["tasks"]:
        if row["tx_commit_records"]:
            row["tx_commit_records"][0]["workspace_cid"] = "f" * 64
            break
    assert evaluate_campaign(wf0, wf1, w_bad_ws, expected_arms=v22_arms, budget_w_sec=150.0, **kw)["verdict"] == "INVALID"
    # - Mixed public_projection_sha256 across T and W without explicit pin -> INVALID
    wg2_mixp = copy.deepcopy(wg2b); wg2_mixp["public_projection_sha256"] = "d" * 64
    assert evaluate_dual_campaign(
        tg0, tg1, tg2b, wg0, wg1, wg2_mixp, expected_arms=v22_arms,
        budget_t_rows=24576.0, budget_w_sec=150.0, require_unexposed_cohort=True, **kw
    )["verdict"] == "INVALID"
    # - Spoofing Flat arm_config.B from 1 to 4 -> INVALID (cannot flip UNRESOLVED into KILL_POLICY!)
    tf0_spoof = copy.deepcopy(tf0); tf0_spoof["arm_config"]["B"] = 4
    assert evaluate_campaign(tf0_spoof, tf1, tf2, expected_arms=v22_arms, budget_t_rows=24576.0, **kw)["verdict"] == "INVALID"
    # - Live V2.2 canary missing public_projection_sha256 -> INVALID
    vc0 = _mk_receipt("arm0_flat_v22", "T", set(), canary=True, mock=False, run_tag="vc"); vc0["budget_rows"] = 24576
    vc1 = _mk_receipt("arm1_bon_v22", "T", set(), canary=True, mock=False, run_tag="vc"); vc1["budget_rows"] = 24576
    vc2 = _mk_receipt("arm2_omega_v22", "T", can_only_ids, canary=True, mock=False, run_tag="vc"); vc2["budget_rows"] = 24576
    vc2["public_projection_sha256"] = None
    assert evaluate_campaign(vc0, vc1, vc2, expected_arms=v22_arms, budget_t_rows=24576.0, **kw)["verdict"] == "INVALID"
    # - Putting valid (tx_commit_cid, workspace_cid) on round-0 starter while corrupting round-1 entry -> INVALID!
    w_r0_spoof = copy.deepcopy(wf2)
    for row in w_r0_spoof["tasks"]:
        if row["tx_commit_records"]:
            row["incumbent_history_summary"][0]["tx_commit_cid"] = row["tx_commit_records"][0]["commit_cid"]
            row["incumbent_history_summary"][0]["workspace_cid"] = row["tx_commit_records"][0]["workspace_cid"]
            row["incumbent_history_summary"][1]["tx_commit_cid"] = "a" * 64
            break
    assert evaluate_campaign(wf0, wf1, w_r0_spoof, expected_arms=v22_arms, budget_w_sec=150.0, **kw)["verdict"] == "INVALID"
    # - V2.2 omitting incumbent_history_summary (falling back to legacy incumbent_history) -> INVALID!
    w_legacy_h = copy.deepcopy(wf2)
    w_legacy_h["tasks"][0]["incumbent_history"] = w_legacy_h["tasks"][0].pop("incumbent_history_summary")
    assert evaluate_campaign(wf0, wf1, w_legacy_h, expected_arms=v22_arms, budget_w_sec=150.0, **kw)["verdict"] == "INVALID"

    print("judge_code.py --self-test: ALL 31 POSITIVE & NEGATIVE CONTROLS PASSED!")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="C7-CODE Verdict Gates v2 Statistical Judge")
    ap.add_argument("--self-test", action="store_true", help="Run hermetic positive & negative control suite")
    ap.add_argument("--arm0", "--t-arm0", dest="arm0", default=None)
    ap.add_argument("--arm1", "--t-arm1", dest="arm1", default=None)
    ap.add_argument("--arm2", "--t-arm2", dest="arm2", default=None)
    ap.add_argument("--w-arm0", default=None)
    ap.add_argument("--w-arm1", default=None)
    ap.add_argument("--w-arm2", default=None)
    ap.add_argument("--expected-arms", default=",".join(DEFAULT_ARM_TRIO))
    ap.add_argument("--prereg-sha256", default=None)
    ap.add_argument("--expected-session-sha256", default=None)
    ap.add_argument("--expected-projection-sha256", default=None)
    ap.add_argument("--verify-tx-files", action="store_true")
    ap.add_argument("--require-unexposed-cohort", action="store_true")
    ap.add_argument("--budget-t-rows", type=float, default=DEFAULT_CENSOR_T_ROWS)
    ap.add_argument("--budget-w-sec", type=float, default=DEFAULT_CENSOR_W_SEC)
    ap.add_argument("--allow-mock-diagnostic", action="store_true")
    ap.add_argument("--out", "--out-json", dest="out", default=None)
    ap.add_argument("--md-out", "--out-md", dest="md_out", default=None)
    args = ap.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    if not (args.arm0 and args.arm1 and args.arm2):
        ap.error("--arm0, --arm1, and --arm2 are required unless --self-test is set")

    arm_parts = tuple(x.strip() for x in args.expected_arms.split(",") if x.strip())
    if len(arm_parts) != 3:
        ap.error("--expected-arms must contain exactly 3 comma-separated arm names")
    exp_arms: Tuple[str, str, str] = (arm_parts[0], arm_parts[1], arm_parts[2])

    a0 = json.loads(Path(args.arm0).read_text(encoding="utf-8"))
    a1 = json.loads(Path(args.arm1).read_text(encoding="utf-8"))
    a2 = json.loads(Path(args.arm2).read_text(encoding="utf-8"))

    if args.w_arm0 or args.w_arm1 or args.w_arm2:
        if not (args.w_arm0 and args.w_arm1 and args.w_arm2):
            ap.error("--w-arm0, --w-arm1, and --w-arm2 must all be provided for dual-campaign evaluation")
        res = evaluate_dual_campaign(
            a0,
            a1,
            a2,
            json.loads(Path(args.w_arm0).read_text(encoding="utf-8")),
            json.loads(Path(args.w_arm1).read_text(encoding="utf-8")),
            json.loads(Path(args.w_arm2).read_text(encoding="utf-8")),
            expected_arms=exp_arms,
            expected_prereg_sha256=args.prereg_sha256,
            expected_session_sha256=args.expected_session_sha256,
            expected_projection_sha256=args.expected_projection_sha256,
            verify_tx_files=args.verify_tx_files,
            budget_t_rows=args.budget_t_rows,
            budget_w_sec=args.budget_w_sec,
            require_unexposed_cohort=args.require_unexposed_cohort,
        )
    else:
        res = evaluate_campaign(
            a0,
            a1,
            a2,
            expected_arms=exp_arms,
            allow_mock_diagnostic=args.allow_mock_diagnostic,
            expected_prereg_sha256=args.prereg_sha256,
            expected_session_sha256=args.expected_session_sha256,
            expected_projection_sha256=args.expected_projection_sha256,
            verify_tx_files=args.verify_tx_files,
            budget_t_rows=args.budget_t_rows,
            budget_w_sec=args.budget_w_sec,
        )

    txt = json.dumps(res, indent=2) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt, encoding="utf-8")
    else:
        print(txt, end="")

    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(render_summary_md(res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
