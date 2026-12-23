#!/usr/bin/env python3
"""stats_and_verdict.py — Paired bootstrap CI (consistent ratio-of-means estimand), exact McNemar test,
Verdict Gates v2, and strictly data-driven REPORT.md generator (with optional Run 1 vs Run 2 comparison)."""

from __future__ import annotations

import math
import random
from typing import Any


def exact_mcnemar_pvalue(b_only: int, a_only: int) -> float:
    """Exact two-sided McNemar binomial test p-value on discordant pairs."""
    n = b_only + a_only
    if n == 0:
        return 1.0
    k = min(b_only, a_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    diffs: list[float],
    alpha: float = 0.10,
    n_boot: int = 10000,
    seed: int = 20261219,
) -> dict[str, float]:
    """Deterministic paired bootstrap confidence interval on per-task differences (B - A)."""
    n = len(diffs)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "alpha": alpha, "n_boot": n_boot}
    rng = random.Random(seed)
    obs = sum(diffs) / n
    samples = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    lo_idx = int((alpha / 2.0) * n_boot)
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return {
        "mean": round(obs, 6),
        "lo": round(samples[lo_idx], 6),
        "hi": round(samples[hi_idx], 6),
        "alpha": alpha,
        "n_boot": n_boot,
    }


def paired_bootstrap_ratio_reduction_ci(
    a_vals: list[float],
    b_vals: list[float],
    alpha: float = 0.10,
    n_boot: int = 10000,
    seed: int = 20261219,
) -> dict[str, float]:
    """Deterministic paired bootstrap CI for the EXACT ratio-of-means reduction estimand:
    `(1 - sum(B_boot) / sum(A_boot)) * 100.0`, matching the headline point estimate.
    """
    n = len(a_vals)
    assert n == len(b_vals)
    sum_a = sum(a_vals)
    sum_b = sum(b_vals)
    if n == 0 or sum_a <= 0.0:
        return {"reduction_pct": 0.0, "lo": 0.0, "hi": 0.0, "alpha": alpha, "n_boot": n_boot}
    obs = (1.0 - (sum_b / sum_a)) * 100.0
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        sa = 0.0
        sb = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            sa += a_vals[idx]
            sb += b_vals[idx]
        samples.append((1.0 - (sb / sa)) * 100.0 if sa > 0.0 else 0.0)
    samples.sort()
    lo_idx = int((alpha / 2.0) * n_boot)
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return {
        "reduction_pct": round(obs, 2),
        "lo": round(samples[lo_idx], 2),
        "hi": round(samples[hi_idx], 2),
        "alpha": alpha,
        "n_boot": n_boot,
    }


def evaluate_paired_ab(per_task: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact paired win/loss/tie ledger, consistent bootstrap CIs, KV/wall savings, and Verdict Gates v2."""
    n = len(per_task)
    a_pass = sum(1 for r in per_task if r["arm_a"]["passed"])
    b_pass = sum(1 for r in per_task if r["arm_b"]["passed"])
    both_pass = [r["task"] for r in per_task if r["arm_a"]["passed"] and r["arm_b"]["passed"]]
    both_fail = [r["task"] for r in per_task if not r["arm_a"]["passed"] and not r["arm_b"]["passed"]]
    b_only = [r["task"] for r in per_task if (not r["arm_a"]["passed"]) and r["arm_b"]["passed"]]
    a_only = [r["task"] for r in per_task if r["arm_a"]["passed"] and (not r["arm_b"]["passed"])]

    acc_a = a_pass / n if n else 0.0
    acc_b = b_pass / n if n else 0.0
    acc_diffs = [(1.0 if r["arm_b"]["passed"] else 0.0) - (1.0 if r["arm_a"]["passed"] else 0.0) for r in per_task]
    acc_ci90 = paired_bootstrap_ci(acc_diffs, alpha=0.10)
    acc_ci95 = paired_bootstrap_ci(acc_diffs, alpha=0.05)
    mcnemar_p = exact_mcnemar_pvalue(len(b_only), len(a_only))

    # Peak KV pos & wall time: point estimate AND 90% CI use the exact same ratio-of-means estimand!
    a_kv = [float(r["arm_a"]["peak_kv_pos"]) for r in per_task]
    b_kv = [float(r["arm_b"]["peak_kv_pos"]) for r in per_task]
    mean_kv_a = sum(a_kv) / n if n else 0.0
    mean_kv_b = sum(b_kv) / n if n else 0.0
    kv_ci90 = paired_bootstrap_ratio_reduction_ci(a_kv, b_kv, alpha=0.10)
    kv_reduction_pct = kv_ci90["reduction_pct"]

    a_wall = [float(r["arm_a"]["agent_wall_s"]) for r in per_task]
    b_wall = [float(r["arm_b"]["agent_wall_s"]) for r in per_task]
    mean_wall_a = sum(a_wall) / n if n else 0.0
    mean_wall_b = sum(b_wall) / n if n else 0.0
    wall_ci90 = paired_bootstrap_ratio_reduction_ci(a_wall, b_wall, alpha=0.10)
    wall_reduction_pct = wall_ci90["reduction_pct"]

    total_pushes = sum(int(r["arm_b"].get("n_push", 0)) for r in per_task)
    total_pops = sum(int(r["arm_b"].get("n_pop", 0)) for r in per_task)
    total_evicted_toks = sum(int(r["arm_b"].get("evicted_kv_tokens", 0)) for r in per_task)
    pop_latencies_us: list[float] = []
    for r in per_task:
        pop_latencies_us.extend(r["arm_b"].get("pop_latencies_us", []))
    pop_latencies_us.sort()
    median_pop_us = pop_latencies_us[len(pop_latencies_us) // 2] if pop_latencies_us else 0.0
    p95_pop_us = pop_latencies_us[min(len(pop_latencies_us) - 1, int(0.95 * len(pop_latencies_us)))] if pop_latencies_us else 0.0
    a_kv_exhausted = sum(1 for r in per_task if r["arm_a"].get("stop_reason") == "kv_exhausted")
    b_kv_exhausted = sum(1 for r in per_task if r["arm_b"].get("stop_reason") == "kv_exhausted")
    a_runtime_errs = sum(1 for r in per_task if r["arm_a"].get("stop_reason") == "runtime_error")
    b_runtime_errs = sum(1 for r in per_task if r["arm_b"].get("stop_reason") == "runtime_error")

    # Pre-registered Verdict Gates v2 kill-gate:
    net_rescues = b_pass - a_pass
    delta_pp = (acc_b - acc_a) * 100.0
    gate_accuracy_rescue = (net_rescues >= 2) and (delta_pp >= 10.0 - 1e-9)
    gate_efficiency_parity = (b_pass >= a_pass) and (kv_reduction_pct >= 25.0 or wall_reduction_pct >= 25.0)

    if gate_accuracy_rescue and gate_efficiency_parity:
        verdict = "PASS_BOTH_ACCURACY_AND_EFFICIENCY"
    elif gate_accuracy_rescue:
        verdict = "PASS_ACCURACY_RESCUE"
    elif gate_efficiency_parity:
        verdict = "PASS_EFFICIENCY_AT_PARITY"
    else:
        verdict = "FAIL_KILL_GATE"

    return {
        "n_tasks": n,
        "arm_a_pass": a_pass,
        "arm_b_pass": b_pass,
        "arm_a_acc_pct": round(acc_a * 100.0, 2),
        "arm_b_acc_pct": round(acc_b * 100.0, 2),
        "net_rescues": net_rescues,
        "delta_pp": round(delta_pp, 2),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "b_only_wins": b_only,
        "a_only_losses": a_only,
        "mcnemar_exact_p": round(mcnemar_p, 6),
        "paired_bootstrap_acc_ci90": acc_ci90,
        "paired_bootstrap_acc_ci95": acc_ci95,
        "mean_peak_kv_a": round(mean_kv_a, 1),
        "mean_peak_kv_b": round(mean_kv_b, 1),
        "kv_reduction_pct": round(kv_reduction_pct, 2),
        "paired_bootstrap_kv_pct_ci90": kv_ci90,
        "mean_agent_wall_s_a": round(mean_wall_a, 2),
        "mean_agent_wall_s_b": round(mean_wall_b, 2),
        "wall_reduction_pct": round(wall_reduction_pct, 2),
        "paired_bootstrap_wall_pct_ci90": wall_ci90,
        "arm_a_kv_exhausted_tasks": a_kv_exhausted,
        "arm_b_kv_exhausted_tasks": b_kv_exhausted,
        "arm_a_runtime_error_tasks": a_runtime_errs,
        "arm_b_runtime_error_tasks": b_runtime_errs,
        "arm_b_total_pushes": total_pushes,
        "arm_b_total_pops": total_pops,
        "arm_b_total_evicted_kv_tokens": total_evicted_toks,
        "arm_b_median_pop_us": round(median_pop_us, 2),
        "arm_b_p95_pop_us": round(p95_pop_us, 2),
        "gate_accuracy_rescue": gate_accuracy_rescue,
        "gate_efficiency_parity": gate_efficiency_parity,
        "verdict": verdict,
    }


def _fmt_signed_pct(val: float) -> str:
    # For reduction_pct: positive means B is smaller (e.g. +33.1 -> "-33.1%"), negative means B is larger ("+4.2%")
    if val >= 0:
        return f"-{val:.1f}%"
    return f"+{abs(val):.1f}%"


def render_report_md(
    receipt: dict[str, Any],
    run1_receipt: dict[str, Any] | None = None,
    notes_md: str = "",
) -> str:
    """Strictly data-driven Markdown report generator (ZERO hardcoded Run 1 numbers)."""
    s = receipt["summary"]
    cfg = receipt["config"]
    rows = receipt["per_task"]
    run_label = receipt.get("run_label", "Current Run")

    lines = [
        f"# Zero-Training 20-Task Physical-Rollback A/B Proof — Stock Gemma-4 26B-A4B-it ({run_label})",
        "",
        f"- **Timestamp (UTC):** `{receipt['timestamp_utc']}`",
        f"- **Model:** `{cfg['model_path']}` (Stock Q4_K_XL, **ZERO training / ZERO LoRA**, greedy `temp=0.0`)",
        f"- **Session Engine:** `{cfg['session_bin']}` (`ctx_cap={cfg['ctx_cap']}`, `fold_enabled={cfg.get('fold_enabled', False)}`)",
        f"- **Turn / Token Caps:** `max_turns={cfg.get('max_turns')}`, `max_think_tokens={cfg.get('max_think_tokens')}`, `max_answer_tokens={cfg.get('max_answer_tokens')}`, `min_turn_headroom={cfg.get('min_turn_headroom')}`",
        f"- **Benchmark:** Official `{cfg['dataset']}` (`{s['n_tasks']}` pre-registered tasks, rootless `podman`, independent `/tests/test.sh` post-run grading)",
        f"- **Pre-Registration SHA-256:** `PREREG.md`=`{receipt.get('prereg_sha256', '')}`, `tasks_20_manifest.json`=`{receipt.get('manifest_sha256', '')}`",
        f"- **Verdict Gates v2 Decision:** **`{s['verdict']}`**",
        "",
        "## Headline Paired Comparison (Arm A vs Arm B)",
        "",
        "| Metric | Arm A (Flat Stock + DECJZ) | Arm B (Minsky Physical Rollback + DECJZ) | Paired Delta (B vs A) |",
        "|---|---:|---:|---:|",
        f"| **Official Pass Rate** | `{s['arm_a_pass']}/{s['n_tasks']}` (`{s['arm_a_acc_pct']:.1f}%`) | `{s['arm_b_pass']}/{s['n_tasks']}` (`{s['arm_b_acc_pct']:.1f}%`) | **`{s['net_rescues']:+d}/{s['n_tasks']}` (`{s['delta_pp']:+.1f} pp`)** |",
        f"| **Paired Discordant Pairs** | A-only: `{len(s['a_only_losses'])}` | B-only rescues: `{len(s['b_only_wins'])}` | Exact McNemar `p={s['mcnemar_exact_p']:.4f}` |",
        f"| **Paired 90% Bootstrap CI (Acc)** | — | — | `[{s['paired_bootstrap_acc_ci90']['lo']*100:+.1f} pp, {s['paired_bootstrap_acc_ci90']['hi']*100:+.1f} pp]` |",
        f"| **Mean Peak Active KV Pos** | `{s['mean_peak_kv_a']:.1f}` tok | `{s['mean_peak_kv_b']:.1f}` tok | **`{_fmt_signed_pct(s['kv_reduction_pct'])}`** (reduction `90% CI [{s['paired_bootstrap_kv_pct_ci90']['lo']:+.1f}%, {s['paired_bootstrap_kv_pct_ci90']['hi']:+.1f}%]`) |",
        f"| **Mean Agent Wall Time** | `{s['mean_agent_wall_s_a']:.2f}s` | `{s['mean_agent_wall_s_b']:.2f}s` | **`{_fmt_signed_pct(s['wall_reduction_pct'])}`** (reduction `90% CI [{s['paired_bootstrap_wall_pct_ci90']['lo']:+.1f}%, {s['paired_bootstrap_wall_pct_ci90']['hi']:+.1f}%]`) |",
        f"| **KV-Exhausted Tasks** | `{s['arm_a_kv_exhausted_tasks']}/{s['n_tasks']}` | `{s['arm_b_kv_exhausted_tasks']}/{s['n_tasks']}` | `{s['arm_b_kv_exhausted_tasks'] - s['arm_a_kv_exhausted_tasks']:+d}` |",
        f"| **Runtime Error Tasks** | `{s['arm_a_runtime_error_tasks']}/{s['n_tasks']}` | `{s['arm_b_runtime_error_tasks']}/{s['n_tasks']}` | `{s['arm_b_runtime_error_tasks'] - s['arm_a_runtime_error_tasks']:+d}` |",
        f"| **Physical Rollbacks (`PUSH`/`POP`)** | `0 / 0` | `{s['arm_b_total_pushes']} / {s['arm_b_total_pops']}` (`{s['arm_b_total_evicted_kv_tokens']}` KV tok erased) | Median POP `{s['arm_b_median_pop_us']:.1f} µs` (p95 `{s['arm_b_p95_pop_us']:.1f} µs`) |",
    ]

    if run1_receipt is not None and "summary" in run1_receipt:
        s1 = run1_receipt["summary"]
        r1_rows = run1_receipt.get("per_task", [])
        r1_err_a = s1.get("arm_a_runtime_error_tasks", sum(1 for r in r1_rows if r.get("arm_a", {}).get("stop_reason") == "runtime_error"))
        r1_err_b = s1.get("arm_b_runtime_error_tasks", sum(1 for r in r1_rows if r.get("arm_b", {}).get("stop_reason") == "runtime_error"))
        lines.extend([
            "",
            "## Historical Side-by-Side: Run 1 (PREREG v1) vs Run 2 (PREREG v2 Red-Team Hardened)",
            "",
            "| Metric | Run 1 Historical (`ab_20task_run1_prereg_receipt.json`) | Run 2 Clean (`ab_20task_run2_receipt.json`) |",
            "|---|---:|---:|",
            f"| **Verdict Gates v2** | `{s1['verdict']}` | **`{s['verdict']}`** |",
            f"| **Arm A Pass (Flat + DECJZ)** | `{s1['arm_a_pass']}/{s1['n_tasks']}` (`{s1['arm_a_acc_pct']:.1f}%`) | `{s['arm_a_pass']}/{s['n_tasks']}` (`{s['arm_a_acc_pct']:.1f}%`) |",
            f"| **Arm B Pass (Rollback + DECJZ)** | `{s1['arm_b_pass']}/{s1['n_tasks']}` (`{s1['arm_b_acc_pct']:.1f}%`) | `{s['arm_b_pass']}/{s['n_tasks']}` (`{s['arm_b_acc_pct']:.1f}%`) |",
            f"| **Paired Delta (B - A)** | `{s1['net_rescues']:+d}` (`{s1['delta_pp']:+.1f} pp`, McNemar `p={s1['mcnemar_exact_p']:.4f}`) | `{s['net_rescues']:+d}` (`{s['delta_pp']:+.1f} pp`, McNemar `p={s['mcnemar_exact_p']:.4f}`) |",
            f"| **Mean Peak Active KV (A -> B)** | `{s1['mean_peak_kv_a']:.1f}` -> `{s1['mean_peak_kv_b']:.1f}` (`{_fmt_signed_pct(s1['kv_reduction_pct'])}`) | `{s['mean_peak_kv_a']:.1f}` -> `{s['mean_peak_kv_b']:.1f}` (`{_fmt_signed_pct(s['kv_reduction_pct'])}`) |",
            f"| **Mean Agent Wall (A -> B)** | `{s1['mean_agent_wall_s_a']:.2f}s` -> `{s1['mean_agent_wall_s_b']:.2f}s` (`{_fmt_signed_pct(s1['wall_reduction_pct'])}`) | `{s['mean_agent_wall_s_a']:.2f}s` -> `{s['mean_agent_wall_s_b']:.2f}s` (`{_fmt_signed_pct(s['wall_reduction_pct'])}`) |",
            f"| **KV-Exhausted Tasks (A / B)** | `{s1['arm_a_kv_exhausted_tasks']}` / `{s1['arm_b_kv_exhausted_tasks']}` | `{s['arm_a_kv_exhausted_tasks']}` / `{s['arm_b_kv_exhausted_tasks']}` |",
            f"| **Runtime Errors (A / B)** | `{r1_err_a}` / `{r1_err_b}` | `{s['arm_a_runtime_error_tasks']}` / `{s['arm_b_runtime_error_tasks']}` |",
            f"| **Physical POPs / Erased KV Tok** | `{s1['arm_b_total_pops']}` / `{s1['arm_b_total_evicted_kv_tokens']}` | `{s['arm_b_total_pops']}` / `{s['arm_b_total_evicted_kv_tokens']}` |",
        ])

    lines.extend([
        "",
        "## Discordant Pair Ledger",
        "",
        f"- **Arm B Rescues (B PASS / A FAIL, `{len(s['b_only_wins'])}`):** `{', '.join(s['b_only_wins']) if s['b_only_wins'] else 'none'}`",
        f"- **Arm A Only (A PASS / B FAIL, `{len(s['a_only_losses'])}`):** `{', '.join(s['a_only_losses']) if s['a_only_losses'] else 'none'}`",
        f"- **Both Pass (`{len(s['both_pass'])}`):** `{', '.join(s['both_pass']) if s['both_pass'] else 'none'}`",
        f"- **Both Fail (`{len(s['both_fail'])}`):** `{', '.join(s['both_fail']) if s['both_fail'] else 'none'}`",
        "",
        "## Per-Task Paired Receipt Table",
        "",
        "| # | Task | Category | Arm A Pass | Arm B Pass | Peak KV A | Peak KV B | KV Delta | Wall A (s) | Wall B (s) | B POPs | Evicted KV | Stop A / B |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for i, r in enumerate(rows, 1):
        a = r["arm_a"]
        b = r["arm_b"]
        pa = "PASS" if a["passed"] else "FAIL"
        pb = "PASS" if b["passed"] else "FAIL"
        kv_d = ((b["peak_kv_pos"] - a["peak_kv_pos"]) / a["peak_kv_pos"] * 100.0) if a["peak_kv_pos"] else 0.0
        lines.append(
            f"| {i} | `{r['task']}` | {r['category']} | {pa} | {pb} | "
            f"{a['peak_kv_pos']} | {b['peak_kv_pos']} | {kv_d:+.1f}% | "
            f"{a['agent_wall_s']:.1f} | {b['agent_wall_s']:.1f} | "
            f"{b.get('n_pop', 0)} | {b.get('evicted_kv_tokens', 0)} | "
            f"`{a.get('stop_reason', '')}` / `{b.get('stop_reason', '')}` |"
        )

    if notes_md.strip():
        lines.extend(["", notes_md.strip()])

    lines.extend([
        "",
        "## SUMMARY",
        "",
        f"- **Verdict ({run_label}):** `{s['verdict']}` (`gate_accuracy_rescue={s['gate_accuracy_rescue']}`, `gate_efficiency_parity={s['gate_efficiency_parity']}`).",
        f"- **Accuracy:** Arm A `{s['arm_a_pass']}/{s['n_tasks']}` (`{s['arm_a_acc_pct']:.1f}%`) vs Arm B `{s['arm_b_pass']}/{s['n_tasks']}` (`{s['arm_b_acc_pct']:.1f}%`), net `{s['net_rescues']:+d}` (`{s['delta_pp']:+.1f} pp`), McNemar `p={s['mcnemar_exact_p']:.4f}`, 90% CI `[{s['paired_bootstrap_acc_ci90']['lo']*100:+.1f} pp, {s['paired_bootstrap_acc_ci90']['hi']*100:+.1f} pp]`.",
        f"- **Efficiency:** Mean Peak KV `{s['mean_peak_kv_a']:.1f}` -> `{s['mean_peak_kv_b']:.1f}` (`{_fmt_signed_pct(s['kv_reduction_pct'])}`, 90% CI `[{s['paired_bootstrap_kv_pct_ci90']['lo']:+.1f}%, {s['paired_bootstrap_kv_pct_ci90']['hi']:+.1f}%]`), Mean Agent Wall `{s['mean_agent_wall_s_a']:.2f}s` -> `{s['mean_agent_wall_s_b']:.2f}s` (`{_fmt_signed_pct(s['wall_reduction_pct'])}`, 90% CI `[{s['paired_bootstrap_wall_pct_ci90']['lo']:+.1f}%, {s['paired_bootstrap_wall_pct_ci90']['hi']:+.1f}%]`), KV-exhausted `{s['arm_a_kv_exhausted_tasks']} -> {s['arm_b_kv_exhausted_tasks']}`, Runtime errors `{s['arm_a_runtime_error_tasks']} / {s['arm_b_runtime_error_tasks']}`, `{s['arm_b_total_pops']}` physical GPU POPs (median `{s['arm_b_median_pop_us']:.1f} µs`, `{s['arm_b_total_evicted_kv_tokens']}` KV tokens physically erased).",
        f"- **Receipts:** `results/ab_20task_receipt.json`, `results/ab_20task_run1_prereg_receipt.json`, `results/ab_20task_run2_receipt.json`, `results/base_verify_receipt.json`, `tasks_20_manifest.json`, `PREREG.md`.",
    ])
    return "\n".join(lines) + "\n"
