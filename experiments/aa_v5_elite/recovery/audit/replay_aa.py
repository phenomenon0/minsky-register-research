"""Replay saved decisions and confidence labels. No generation, execution or judging."""

import collections
import json
import random
import re

from audit_inputs import Inputs, parser

WEIGHTS = {"cli_repo": 10, "sci_terminal": 15, "sci_offline_py": 10}
N, SEED = 2000, 2026  # Historical _paired_bootstrap_weighted in modal_e_exec_recover_train_and_gate.py


def by_id(records):
    out = {r["id"]: r for r in records}
    if len(out) != len(records):
        raise ValueError("Duplicate IDs")
    return out


def score(groups, arm):
    return sum(
        weight * sum(pair[arm] for pair in groups[domain]) / len(groups[domain])
        for domain, weight in WEIGHTS.items()
    ) / sum(WEIGHTS.values())


def paired(baseline, candidate, families):
    a, b = by_id(baseline["records"]), by_id(candidate["records"])
    if a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Family mismatch")
    groups = {d: [] for d in WEIGHTS}
    ledger = {d: {"rescues": [], "losses": []} for d in WEIGHTS}
    for i in sorted(a):
        d = families[i]
        for arm in (a, b):
            if arm[i]["domain"] != d or not isinstance(arm[i]["correct"], bool):
                raise ValueError(f"Unexpected record for {i}")
        x, y = int(a[i]["correct"]), int(b[i]["correct"])
        groups[d].append((x, y))
        if x != y:
            ledger[d]["rescues" if y else "losses"].append(i)
    if any(len(g) != 16 for g in groups.values()):
        raise ValueError("Expected the original 16 families per domain")
    scores = [score(groups, j) for j in range(2)]
    for j, row in enumerate((baseline, candidate)):
        if row["weighted_primary"] != round(scores[j], 4):
            raise ValueError("Weighted score drift")

    rng = random.Random(SEED)
    deltas = []
    for _ in range(N):
        sample = {d: [rng.choice(v) for _ in v] for d, v in groups.items()}
        deltas.append((score(sample, 1) - score(sample, 0)) * 100)
    deltas.sort()
    for d, pairs in groups.items():
        change = sum(y - x for x, y in pairs) / len(pairs)
        ledger[d].update({
            "n": len(pairs),
            "baseline_correct": sum(x for x, y in pairs),
            "candidate_correct": sum(y for x, y in pairs),
            "contribution_pp": round(100 * change * WEIGHTS[d] / sum(WEIGHTS.values()), 4),
        })
    return {
        "arms": [baseline["arm"], candidate["arm"]],
        "n_paired": len(a),
        "scores_pct": [round(z * 100, 4) for z in scores],
        "delta_pp": round((scores[1] - scores[0]) * 100, 4),
        "ci90_pp": [round(deltas[int(q * N)], 4) for q in (0.05, 0.95)],
        "rescues": sum(len(row["rescues"]) for row in ledger.values()),
        "losses": sum(len(row["losses"]) for row in ledger.values()),
        "by_domain": ledger,
    }


def calibrate(raw, tau):
    rows = by_id(raw["records"])
    if len(rows) != 300 or raw["tau"] != 0:
        raise ValueError("Expected raw Omniscience300 predictions")
    counts = collections.Counter(
        v["status"] if v["conf"] >= tau else "ABSTAIN" for v in rows.values()
    )
    c, w, a = (counts[s] for s in ("CORRECT", "WRONG", "ABSTAIN"))
    if c + w + a != 300:
        raise ValueError("Unrecognized labels")
    non_hall = a / (300 - c) if c < 300 else 1
    points = round(10 * c / 300 + 5 * non_hall, 4)
    if tau == 0 and points != raw["index_pts"]:
        raise ValueError("Raw points differ from source")
    return {
        "counts": dict(counts), "tau": tau, "non_hallucination": round(non_hall, 4),
        "index_pts": points,
    }


def terminal_type(row):
    match = re.search(r"Scientific Terminal Workflow \((\w+), variant #(\d+)\)", row["prompt"])
    kind, idx = match.groups()
    state = re.search(r"STATE=(RUNNING|COMPLETED)", row["prompt"]).group(1)
    return kind, int(idx) % 2, "POLL" if state == "RUNNING" else "SUBMIT"


def terminal_groups(source, panel):
    train = collections.Counter(terminal_type(r) for r in source if r["bucket"] == "sci_terminal")
    test = collections.Counter()
    for row in panel:
        if row["domain"] == "sci_terminal":
            key = terminal_type(row)
            if key[2] != row["expected_action"]:
                raise ValueError("Terminal state disagrees with expected action")
            test[key] += 1
    return [
        {"kind": k[0], "variant_mod_2": k[1], "label": k[2],
         "train_source_n": train[k], "panel_n": test[k]}
        for k in sorted(train.keys() | test.keys())
    ]


def replay(args):
    src = Inputs(args)
    panel = src.aa("blind_panel")
    families = {r["family_id"]: r["domain"] for r in panel}
    if len(families) != 48 or len(panel) != 48:
        raise ValueError("Blind48 IDs invalid")
    part_a = src.receipt("modal_aa_part_a_v1_raw")
    base, candidate = [part_a[k]["blind48_live_repl"] for k in ("stock_9b", "minsky_9b")]
    show = src.receipt("modal_official_aa_showdown_receipt")
    final = src.receipt("modal_showdown_minsky_9b_final")["results"]
    tau = src.receipt("modal_step1_diagnostic_receipt")["omniscience_best_tau"]["tau"]
    factual = {
        "stock_9b": final["omni300_stock9b_raw"],
        "qwen35_27b": show["qwen35_27b_peer"]["omni300_qwen35_27b_raw"],
    }
    omni = {k: {f"tau_{t}": calibrate(r, t) for t in (0, tau)} for k, r in factual.items()}
    stock = by_id(factual["stock_9b"]["records"])
    prev = by_id(final["omni300_minsky9b_cal"]["records"])
    if stock.keys() != prev.keys() or stock.keys() != by_id(factual["qwen35_27b"]["records"]).keys():
        raise ValueError("Omniscience ID mismatch")
    omni["previous_calibrated_run_pts"] = final["omni300_minsky9b_cal"]["index_pts"]
    omni["stock_replay_vs_previous_minsky_decisions_mismatched"] = sum(
        (r["status"] if r["conf"] >= tau else "ABSTAIN") != prev[i]["status"]
        for i, r in stock.items()
    )

    twoturn = {}
    for version in ("v1", "v2"):
        rep = src.receipt(f"modal_step3_{version}_train_and_gate_receipt")
        arms = rep["arms"]
        stock_rf = arms["arm1_stock_rf_retry"]
        twoturn[version] = {
            "flat": paired(stock_rf, arms["arm2_exec_flat"], families),
            "compact_reprompt": paired(stock_rf, arms["arm3_exec_minsky"], families),
            "retention": rep["retention"],
        }
    peer = show["qwen35_27b_peer"]["blind48_qwen35_27b"]
    twoturn["v1_fixed_vs_qwen35_27b_flat_comparator"] = {
        k: paired(peer, v, families) for k, v in show["minsky_9b_v1_fixed"].items()
    }
    peers = src.receipt("modal_official_hle_gdp_vs_27b_receipt")["arms"]
    peer_live = {k: peers[k]["blind48_live_repl"] for k in ("qwen35_27b", "qwen38_27b")}
    peer_live["qwen4_35b_fp8"] = src.receipt("modal_official_qwen4_35b_receipt")["blind48_live_repl"]
    term = terminal_groups(src.aa("e_exec_recover_v3_pure_baseten"), panel)
    return {
        "source_sha256": src.hashes,
        "method": {
            "bootstrap_n": N, "seed": SEED, "weights": WEIGHTS,
            "paired_bootstrap": "Resample sorted IDs within each domain with replacement, preserving arm pairing. Use original 5th and 95th percentile order statistics. Repeated panels and shared templates limit inference.",
            "omniscience": "Replay saved labels and confidence. Count confidence below the frozen dev threshold as abstention. Score 10*C/N + 5*A/(N-C) for the historical exact-match classifier.",
            "terminal": "Group generated examples by type, variant parity and action before the training length filter.",
            "live_peers": "Aggregate-only copies. No paired intervals are available for these comparisons.",
        },
        "historical_live_repl_v1_minus_stock": paired(base, candidate, families),
        "historical_live_repl_peers": peer_live,
        "historical_two_turn": twoturn,
        "omniscience300": omni,
        "terminal_template_groups": term,
    }


if __name__ == "__main__":
    print(json.dumps(replay(parser(__doc__).parse_args()), indent=2))
