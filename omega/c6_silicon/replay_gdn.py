#!/usr/bin/env python3
"""Offline native SplitMix64 bootstrap & Gate C replay for gdn-paired-blocks-v1."""
import json, math, sys

MASK64, SEED, RESAMPLES, IDX_LO, IDX_HI = 0xFFFFFFFFFFFFFFFF, 20261016, 4000, 200, 3800
EXP_BOOT = {"rng": "splitmix64", "seed": SEED, "resamples": RESAMPLES,
            "order_stat_indices": [IDX_LO, IDX_HI], "index_base": 0}


def sm64(st: int) -> tuple[int, int]:
    st = (st + 0x9E3779B97F4A7C15) & MASK64
    z = ((st ^ (st >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64, st


def boot_single(d: list[float], r: list[float]) -> tuple[float, float, float]:
    n, st, b = len(d), SEED, []
    for _ in range(RESAMPLES):
        bd = br = 0.0
        for _ in range(n):
            v, st = sm64(st); i = v % n; bd += d[i]; br += r[i]
        b.append(bd / br)
    b.sort()
    return sum(d) / sum(r), b[IDX_LO], b[IDX_HI]


def boot_pooled(dm: list[list[float]], rm: list[list[float]]) -> tuple[float, float, float]:
    n, st, b = len(dm[0]), SEED, []
    for _ in range(RESAMPLES):
        rs = 0.0
        for r in range(3):
            bd = br = 0.0
            for _ in range(n):
                v, st = sm64(st); i = v % n; bd += dm[r][i]; br += rm[r][i]
            rs += bd / br
        b.append(rs / 3.0)
    b.sort()
    return sum(sum(dm[r]) / sum(rm[r]) for r in range(3)) / 3.0, b[IDX_LO], b[IDX_HI]


def classify_gate_c(pa, pahi, pb, pbhi, ra, ahi, rb, bhi, ga_ok=True) -> str:
    if not ga_ok or max(pa, pb) > 1.05 or max(max(ra[i], rb[i]) for i in range(3)) > 1.10:
        return "KILL"
    if pahi <= 0.95 and pbhi <= 0.95 and max(ahi) <= 1.05 and max(bhi) <= 1.05:
        return "PASS_SPEED"
    return "KEEP_MEMORY" if max(pahi, pbhi) <= 1.01 else "UNRESOLVED"


def replay_dict(doc: dict, tol: float = 1e-12, allow_synthetic: bool = False) -> dict:
    b = doc["benchmark"] if isinstance(doc.get("benchmark"), dict) else doc
    exp_id = b.get("experiment_id")
    if exp_id != "W3-GDN-DEFERRED-GPU" and not (allow_synthetic and exp_id == "W3-GDN-DEFERRED-CPU-SYNTHETIC"):
        raise ValueError(f"invalid or non-GPU experiment_id: {exp_id}")
    if b.get("gpu_gate_a_pass") is not True:
        raise ValueError("missing or failing gpu_gate_a_pass (must be explicit True)")
    if (b.get("raw_timing_schema") != "gdn-paired-blocks-v1" or b.get("timing_unit") != "us" or
            b.get("timing_source") != "cudaEventElapsedTime" or b.get("M") != 7 or
            b.get("r_order") != [1, 4, 7] or b.get("blocks_per_regime") != 15 or
            b.get("arm_order") != ["deferred", "ring", "backup_replay"] or
            b.get("execution_order") != "(block + turn) % 3" or b.get("bootstrap") != EXP_BOOT):
        raise ValueError("invalid or incomplete gdn-paired-blocks-v1 metadata")
    arms = {}
    for k in ("deferred", "ring", "backup_replay"):
        m = b["raw_us"][k]
        if not isinstance(m, list) or len(m) != 3 or any(not isinstance(r, list) or len(r) != 15 for r in m):
            raise ValueError(f"bad raw_us shape for {k}")
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0.0 for r in m for x in r):
            raise ValueError(f"non-positive or non-finite value in {k}")
        arms[k] = [[float(x) for x in r] for r in m]
    rr = [boot_single(arms["deferred"][i], arms["ring"][i]) for i in range(3)]
    rb = [boot_single(arms["deferred"][i], arms["backup_replay"][i]) for i in range(3)]
    pa, palo, pahi = boot_pooled(arms["deferred"], arms["ring"])
    pb, pblo, pbhi = boot_pooled(arms["deferred"], arms["backup_replay"])
    verdict = classify_gate_c(pa, pahi, pb, pbhi, [x[0] for x in rr], [x[2] for x in rr],
                              [x[0] for x in rb], [x[2] for x in rb], True)
    mm = []
    def chk(lbl, c, rep):
        if not isinstance(rep, (int, float)) or not math.isfinite(rep):
            raise ValueError(f"missing/non-finite native field: {lbl}")
        rv = float(rep)
        if abs(c - rv) / max(abs(rv), 1e-300) > tol:
            mm.append(f"{lbl}: calc={c:.15g} rep={rv:.15g}")
    for key, vals in (("pooled_vs_ring", (pa, palo, pahi)), ("pooled_vs_bak", (pb, pblo, pbhi))):
        if not isinstance(b.get(key), dict) or len(b[key].get("ci90", [])) != 2:
            raise ValueError(f"missing required native {key}")
        chk(f"{key}.ratio", vals[0], b[key].get("ratio"))
        chk(f"{key}.lo", vals[1], b[key]["ci90"][0]); chk(f"{key}.hi", vals[2], b[key]["ci90"][1])
    regs = b.get("regimes")
    if not isinstance(regs, list) or len(regs) != 3 or [r.get("r") for r in regs] != [1, 4, 7]:
        raise ValueError("missing or mismatched regimes [1, 4, 7]")
    for i, reg in enumerate(regs):
        for tag, r in (("ring", rr[i]), ("bak", rb[i])):
            ci = reg.get(f"ci90_vs_{tag}")
            if not isinstance(ci, list) or len(ci) != 2:
                raise ValueError(f"missing ci90_vs_{tag} at r={reg['r']}")
            chk(f"r{reg['r']}.{tag}.ratio", r[0], reg.get(f"ratio_vs_{tag}"))
            chk(f"r{reg['r']}.{tag}.lo", r[1], ci[0]); chk(f"r{reg['r']}.{tag}.hi", r[2], ci[1])
    if not isinstance(b.get("gate_c_verdict"), str):
        raise ValueError("missing required native gate_c_verdict")
    if b["gate_c_verdict"] != verdict:
        mm.append(f"verdict: calc={verdict} rep={b['gate_c_verdict']}")
    return {"verdict": verdict, "pooled_vs_ring": [pa, palo, pahi], "pooled_vs_bak": [pb, pblo, pbhi],
            "regimes_ring": rr, "regimes_bak": rb, "mismatches": mm, "ok": len(mm) == 0}


def self_test() -> int:
    assert classify_gate_c(0.5, 0.55, 0.6, 0.65, [0.5]*3, [0.55]*3, [0.6]*3, [0.65]*3) == "PASS_SPEED"
    assert classify_gate_c(0.97, 0.99, 0.98, 1.00, [0.97]*3, [1.02]*3, [0.98]*3, [1.02]*3) == "KEEP_MEMORY"
    assert classify_gate_c(0.99, 1.03, 0.99, 1.03, [0.99]*3, [1.04]*3, [0.99]*3, [1.04]*3) == "UNRESOLVED"
    assert classify_gate_c(1.06, 1.09, 0.80, 0.85, [1.06]*3, [1.09]*3, [0.80]*3, [0.85]*3) == "KILL"
    assert classify_gate_c(0.90, 0.92, 0.90, 0.92, [1.11, 0.8, 0.8], [1.12, 0.82, 0.82], [0.8]*3, [0.82]*3) == "KILL"
    stripped = {"experiment_id": "W3-GDN-DEFERRED-GPU", "raw_timing_schema": "gdn-paired-blocks-v1",
                "raw_us": {"deferred": [[100.0]*15]*3, "ring": [[200.0]*15]*3, "backup_replay": [[180.0]*15]*3}}
    for bad in (stripped, dict(stripped, gpu_gate_a_pass=False)):
        try:
            replay_dict(bad); raise AssertionError("stripped receipt must fail")
        except ValueError:
            pass
    print("replay_gdn.py self-test PASS (all 4 Gate C bands + stripped/Gate-A fail-closed)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test": sys.exit(self_test())
    allow_syn = "--allow-synthetic" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--allow-synthetic"]
    if len(args) != 1: sys.exit("usage: replay_gdn.py [--self-test | [--allow-synthetic] RECEIPT.json]")
    res = replay_dict(json.load(open(args[0])), allow_synthetic=allow_syn)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["ok"] else 1)
