#!/usr/bin/env python3
"""Ceiling 6.0 W1-A 2,304-position v2core quality adapter, corpus freezer & calibration harness."""
import argparse, hashlib, json, math, os, struct, subprocess, sys
import numpy as np

V2CORE_DIR = "/home/omen/lab/fabric/runs/wave-best/RULES-BETTER/tools"
sys.path.insert(0, V2CORE_DIR)
import v2core

MAIN_FMT, REP_FMT = "<11iI12d", "<8i3d"
EXTS = {".c", ".h", ".cu", ".cuh", ".cpp", ".hpp", ".py", ".rs", ".md", ".txt"}
BAD_DIRS = {".git", "third_party", "vendor", "build", "receipts", "tdb", "TDB", "generated"}
BAD_PREFIXES = ("stb_", "mel_tables", "eval_aime")
FROZEN_TAPES_SHA256 = "34078f5cbf66b20a8ce95308405b6f27d3b74f2272dc1fa3812dba607dfc93e8"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _write_json_atomic(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def build_manifest(repo: str, model: str, bin_path: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    files = []
    for dp, dn, fn in os.walk(repo):
        dn[:] = sorted(d for d in dn if d not in BAD_DIRS)
        for f in sorted(fn):
            if f.startswith(BAD_PREFIXES) or f.endswith("_spv.h") or os.path.splitext(f)[1] not in EXTS:
                continue
            p = os.path.join(dp, f)
            sz = os.path.getsize(p)
            if sz >= 2048:
                files.append((os.path.relpath(p, repo), p, sz))
    files.sort(key=lambda x: x[0])
    used = {rel: [] for rel, _, _ in files}

    def alloc_slice(need_bytes: int, idx_hint: int):
        n = len(files)
        for step in range(n):
            rel, full, sz = files[(idx_hint + step) % n]
            cur = used[rel][-1][1] if used[rel] else 0
            if cur + need_bytes <= sz:
                used[rel].append((cur, cur + need_bytes))
                return rel, full, cur, need_bytes
        raise RuntimeError(f"insufficient disjoint corpus for {need_bytes} B")

    rows, entries = [], []
    for d in range(7):
        rel, full, off, ln = alloc_slice(2048, d * 13)
        rows.append(f"DIST\t{d}\t0\t0\t0\t{full}\t{off}\t{ln}\n")
        entries.append({"kind": "DIST", "id": d, "relpath": rel, "offset": off, "length": ln, "sha256": sha256_file(full)})
    for b in range(288):
        rpos = 512 if b < 256 else 11264
        need_b = 4096 if rpos == 512 else 65536
        # Balance early (0) vs deep (120) 50/50 across BOTH strata AND every focal lane 0..7!
        sstart = 0 if (((b >> 3) ^ (b & 1)) & 1) == 0 else 120
        flane = b % 8
        rel, full, off, ln = alloc_slice(need_b, b * 7 + (0 if rpos == 512 else 17))
        rows.append(f"BLK\t{b}\t{rpos}\t{sstart}\t{flane}\t{full}\t{off}\t{ln}\n")
        entries.append({"kind": "BLK", "block_id": b, "root_pos": rpos, "score_start": sstart, "focal_lane": flane,
                        "relpath": rel, "offset": off, "length": ln, "sha256": sha256_file(full)})
    tsv, tapes = os.path.join(out_dir, "corpus_slices.tsv"), os.path.join(out_dir, "tapes.bin")
    with open(tsv, "w", encoding="utf-8") as f:
        f.writelines(rows)
    subprocess.run([bin_path, "--model", model, "--tokenize-corpus", tsv, tapes], check=True)
    man = {"schema": "c6-w1a-corpus-v1", "repo": repo, "model": model, "blocks": 288, "positions": 2304,
           "root_512_blocks": 256, "root_11264_blocks": 32, "early_blocks": 144, "late_blocks": 144,
           "tapes_path": tapes, "tapes_sha256": sha256_file(tapes), "slices_tsv_sha256": sha256_file(tsv),
           "entries": entries}
    man_path = os.path.join(out_dir, "corpus_manifest.json")
    _write_json_atomic(man_path, man)
    man["manifest_sha256"] = sha256_file(man_path)
    return man


def load_tape_meta(tapes_path: str) -> tuple[int, list[tuple[int, int, int, int, int, int]]]:
    with open(tapes_path, "rb") as f:
        data = f.read()
    if len(data) < 16 + 7 * 128 * 4:
        raise RuntimeError(f"truncated tapes.bin header: {len(data)} bytes")
    magic, n_blks, n_vocab, d_val = struct.unpack_from("<4I", data, 0)
    if magic != 0x54415031 or n_blks != 288 or d_val != 128 or n_vocab != 262144:
        raise RuntimeError(f"invalid tapes.bin header: {magic:#x} blks={n_blks} V={n_vocab} D={d_val}")
    off = 16 + 7 * 128 * 4
    exp = []
    for _ in range(n_blks):
        if off + 20 > len(data):
            raise RuntimeError("truncated tapes.bin block header")
        bid, rpos, sstart, flane, ntok = struct.unpack_from("<5i", data, off); off += 20
        if ntok < rpos + sstart + 9 or off + ntok * 4 > len(data):
            raise RuntimeError(f"corrupt tapes.bin block {bid} ntok={ntok}")
        toks = struct.unpack_from(f"<{ntok}i", data, off); off += ntok * 4
        for p in range(8):
            exp.append((bid, p, rpos, sstart + p, flane, toks[rpos + sstart + p + 1]))
    if len(exp) != 2304 or off != len(data):
        raise RuntimeError("corrupt tapes.bin payload")
    return n_vocab, exp


def validate_and_judge(rec: dict, kl_f_frep: np.ndarray | None) -> dict:
    dtypes = {"blk": np.int64, "agree_C": np.uint8, "agree_F": np.uint8, "marg_C": np.float64,
              "marg_F": np.float64, "marg_Fa": np.float64, "kl_C": np.float64, "kl_F": np.float64,
              "dnll_C": np.float64, "dnll_F": np.float64}
    for k, dt in dtypes.items():
        if k not in rec:
            return {"verdict": "INVALID", "reason": f"missing_key:{k}"}
        arr = rec[k]
        if not isinstance(arr, np.ndarray) or arr.dtype != dt or arr.shape != (2304,) or not np.isfinite(arr).all():
            return {"verdict": "INVALID", "reason": f"bad_array:{k}"}
    if not np.array_equal(rec["blk"], np.repeat(np.arange(288, dtype=np.int64), 8)):
        return {"verdict": "INVALID", "reason": "non_contiguous_blk"}
    if not (np.isin(rec["agree_C"], [0, 1]).all() and np.isin(rec["agree_F"], [0, 1]).all()):
        return {"verdict": "INVALID", "reason": "non_binary_agree"}
    if not ((rec["kl_F"] >= 0.0).all() and (rec["kl_C"] >= 0.0).all()):
        return {"verdict": "INVALID", "reason": "negative_kl"}
    for mk in ("marg_C", "marg_F", "marg_Fa"):
        if not ((rec[mk] >= 0.0).all() and (rec[mk] <= 1.0).all()):
            return {"verdict": "INVALID", "reason": f"out_of_range_margin:{mk}"}
    if (kl_f_frep is None or not isinstance(kl_f_frep, np.ndarray) or kl_f_frep.shape != (2304,) or
            not np.isfinite(kl_f_frep).all() or not (kl_f_frep >= 0.0).all()):
        return {"verdict": "INVALID", "reason": "missing_negative_or_nonfinite_repeat_kl"}
    floor_kl = float(np.mean(rec["kl_F"]))
    if not math.isfinite(floor_kl) or floor_kl <= 0.0:
        return {"verdict": "NO-FLOOR", "reason": "nonpositive_kl_F"}
    rep_kl = float(np.mean(kl_f_frep))
    if not math.isfinite(rep_kl) or rep_kl < 0.0:
        return {"verdict": "INVALID", "reason": "invalid_repeat_mean_kl"}
    if rep_kl > 0.1 * floor_kl:
        return {"verdict": "INVALID", "reason": "excessive_repeat_noise",
                "repeat_mean_kl": rep_kl, "repeat_ratio": rep_kl / floor_kl}
    res = v2core.judge(rec, B=4000, seed=20261016, m_override=None, delta_pt=None)
    if "partial" in res["verdict"] or res["checks"].get("KL") == "N/A" or res["checks"].get("NLL") == "N/A":
        return {"verdict": "INVALID", "reason": "partial_result_rejected", "raw": res}
    res["repeat_mean_kl"], res["repeat_ratio"] = rep_kl, rep_kl / floor_kl
    return res


def _invalid_receipt(out_json: str, reason: str, error: str, *,
                     verdict: str = "INVALID",
                     tapes_sha: str | None = None, expected_tapes_sha: str | None = None,
                     main_sha: str | None = None, rep_sha: str | None = None) -> dict:
    out = {
        "schema": "c6-w1a-v2core-v1",
        "tapes_sha256": tapes_sha,
        "expected_tapes_sha256": expected_tapes_sha,
        "frozen_tapes_sha256": FROZEN_TAPES_SHA256,
        "certification_eligible": False,
        "main_bin_sha256": main_sha,
        "rep_bin_sha256": rep_sha,
        "calibration_gate_pass": False,
        "scrambled_fails_all4": False,
        "verdict": verdict,
        "reason": reason,
        "error": error,
        "result": {"verdict": verdict, "reason": reason},
        "calibrations": {},
    }
    _write_json_atomic(out_json, out)
    return out


def judge_files(main_bin: str, rep_bin: str, tapes_bin: str, out_json: str,
                expected_tapes_sha256: str | None = FROZEN_TAPES_SHA256,
                allow_diagnostic: bool = False,
                explicit_override: bool = False) -> dict:
    tapes_sha = main_sha = rep_sha = None
    non_frozen_override = explicit_override or allow_diagnostic or (expected_tapes_sha256 != FROZEN_TAPES_SHA256)
    fail_verdict = "DIAGNOSTIC_NON_FROZEN" if non_frozen_override else "INVALID"
    try:
        tapes_sha = sha256_file(tapes_bin)
        if non_frozen_override and not allow_diagnostic:
            return _invalid_receipt(
                out_json, "non_frozen_tapes_override_rejected",
                f"certification unconditionally requires frozen tapes.bin {FROZEN_TAPES_SHA256}; "
                f"got expected_tapes_sha256={expected_tapes_sha256!r} explicit_override={explicit_override}",
                verdict=fail_verdict,
                tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
            )
        if not non_frozen_override and tapes_sha != FROZEN_TAPES_SHA256:
            return _invalid_receipt(
                out_json, "tapes_sha256_mismatch",
                f"tapes.bin sha256 {tapes_sha} != frozen {FROZEN_TAPES_SHA256}",
                verdict=fail_verdict,
                tapes_sha=tapes_sha, expected_tapes_sha=FROZEN_TAPES_SHA256,
            )
        if non_frozen_override and expected_tapes_sha256 and tapes_sha != expected_tapes_sha256:
            return _invalid_receipt(
                out_json, "tapes_sha256_mismatch",
                f"tapes.bin sha256 {tapes_sha} != requested diagnostic {expected_tapes_sha256}",
                verdict=fail_verdict,
                tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
            )
        n_vocab, exp_meta = load_tape_meta(tapes_bin)
        main_sha = sha256_file(main_bin)
        rep_sha = sha256_file(rep_bin)
        with open(main_bin, "rb") as f:
            raw_m = f.read()
        with open(rep_bin, "rb") as f:
            raw_r = f.read()
        sz_m, sz_r = struct.calcsize(MAIN_FMT), struct.calcsize(REP_FMT)
        if len(raw_m) != 2304 * sz_m or len(raw_r) != 2304 * sz_r:
            return _invalid_receipt(
                out_json, "bad_record_count",
                f"bad record count: main={len(raw_m)/sz_m:.3f} rep={len(raw_r)/sz_r:.3f}",
                verdict=fail_verdict,
                tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
                main_sha=main_sha, rep_sha=rep_sha,
            )
        rows = [struct.unpack_from(MAIN_FMT, raw_m, i * sz_m) for i in range(2304)]
        rrows = [struct.unpack_from(REP_FMT, raw_r, i * sz_r) for i in range(2304)]
        for i, (r, rr, em) in enumerate(zip(rows, rrows, exp_meta)):
            if r[:6] != em or rr[:6] != em or r[11] != 1:
                return _invalid_receipt(
                    out_json, "metadata_or_flag_mismatch",
                    f"metadata/repeat mismatch at pos {i}: main={r[:6]} rep={rr[:6]} exp={em} flg={r[11]}",
                    verdict=fail_verdict,
                    tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
                    main_sha=main_sha, rep_sha=rep_sha,
                )
            if any(tok < 0 or tok >= n_vocab for tok in (r[6], r[7], r[8], r[9], r[10], rr[6])):
                return _invalid_receipt(
                    out_json, "vocab_out_of_bounds", f"vocab out-of-bounds at pos {i}",
                    verdict=fail_verdict,
                    tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
                    main_sha=main_sha, rep_sha=rep_sha,
                )
            if any(not math.isfinite(val) for val in r[12:24]) or any(not math.isfinite(val) for val in rr[8:11]):
                return _invalid_receipt(
                    out_json, "nonfinite_numeric_field", f"non-finite numeric value at pos {i}",
                    verdict=fail_verdict,
                    tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
                    main_sha=main_sha, rep_sha=rep_sha,
                )
            if any(abs(sp - 1.0) > 1e-9 for sp in (r[21], r[22], r[23], rr[10])):
                return _invalid_receipt(
                    out_json, "unnormalized_probability", f"unnormalized probability (>1e-9) at pos {i}",
                    verdict=fail_verdict,
                    tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
                    main_sha=main_sha, rep_sha=rep_sha,
                )
            if rr[8] < 0.0 or rr[9] < 0.0 or r[15] < 0.0 or r[16] < 0.0 or r[19] < 0.0:
                return _invalid_receipt(
                    out_json, "negative_divergence_or_logit_diff",
                    f"negative KL or max_abs_diff at pos {i}: kl_rep={rr[8]} max_diff={rr[9]}",
                    verdict=fail_verdict,
                    tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
                    main_sha=main_sha, rep_sha=rep_sha,
                )
        blk = np.array([r[0] for r in rows], dtype=np.int64)
        tR, tF, tC, tCn, tS = (np.array([r[k] for r in rows], dtype=np.int32) for k in (6, 7, 8, 9, 10))
        mR, mF, klF, klC, dnF, dnC, klS, dnS = (
            np.array([r[k] for r in rows], dtype=np.float64) for k in (12, 13, 15, 16, 17, 18, 19, 20)
        )
        kl_rep = np.array([r[8] for r in rrows], dtype=np.float64)
        rep_max_diff = float(np.max(np.array([r[9] for r in rrows], dtype=np.float64)))
        base = {"blk": blk, "agree_F": (tF == tR).astype(np.uint8),
                "marg_C": mR, "marg_F": mR, "marg_Fa": mF, "kl_F": klF, "dnll_F": dnF}
        cal = {
            "perfect_C_eq_R": validate_and_judge(
                dict(base, agree_C=np.ones(2304, np.uint8), kl_C=np.zeros(2304), dnll_C=np.zeros(2304)), kl_rep),
            "floor_C_eq_F": validate_and_judge(
                dict(base, agree_C=base["agree_F"], kl_C=klF, dnll_C=dnF), kl_rep),
            "scrambled_vocab": validate_and_judge(
                dict(base, agree_C=(tS == tR).astype(np.uint8), kl_C=klS, dnll_C=dnS), kl_rep),
        }
        scram_all4 = all(cal["scrambled_vocab"].get("checks", {}).get(k) == "FAIL" for k in ("T1", "KL", "NLL", "FLIP"))
        cal_ok = (cal["perfect_C_eq_R"]["verdict"] == "PASS-EQUIV" and
                  cal["floor_C_eq_F"]["verdict"] == "PASS-EQUIV" and
                  cal["scrambled_vocab"]["verdict"] == "FAIL" and scram_all4)
        if not cal_ok:
            out = {
                "schema": "c6-w1a-v2core-v1",
                "tapes_sha256": tapes_sha,
                "expected_tapes_sha256": expected_tapes_sha256,
                "frozen_tapes_sha256": FROZEN_TAPES_SHA256,
                "certification_eligible": False,
                "main_bin_sha256": main_sha,
                "rep_bin_sha256": rep_sha,
                "native_vs_full_top1_matches": int((tCn == tC).sum()),
                "repeat_max_abs_logit": rep_max_diff,
                "calibration_gate_pass": False,
                "scrambled_fails_all4": scram_all4,
                "verdict": fail_verdict,
                "reason": "calibration_gate_failed",
                "result": {"verdict": fail_verdict, "reason": "withheld_due_to_calibration_failure"},
                "calibrations": {k: v["verdict"] for k, v in cal.items()},
                "calibration_details": cal,
            }
            _write_json_atomic(out_json, out)
            return out

        cand_res = validate_and_judge(dict(base, agree_C=(tC == tR).astype(np.uint8), kl_C=klC, dnll_C=dnC), kl_rep)
        cert_eligible = (not non_frozen_override) and (tapes_sha == FROZEN_TAPES_SHA256)
        top_verdict = cand_res["verdict"] if cert_eligible else "DIAGNOSTIC_NON_FROZEN"
        out = {
            "schema": "c6-w1a-v2core-v1",
            "tapes_sha256": tapes_sha,
            "expected_tapes_sha256": expected_tapes_sha256,
            "frozen_tapes_sha256": FROZEN_TAPES_SHA256,
            "certification_eligible": cert_eligible,
            "main_bin_sha256": main_sha,
            "rep_bin_sha256": rep_sha,
            "native_vs_full_top1_matches": int((tCn == tC).sum()),
            "repeat_max_abs_logit": rep_max_diff,
            "calibration_gate_pass": True,
            "scrambled_fails_all4": scram_all4,
            "verdict": top_verdict,
            "result": cand_res if cert_eligible else {"verdict": "DIAGNOSTIC_NON_FROZEN", "diagnostic_raw": cand_res},
            "calibrations": {k: v["verdict"] for k, v in cal.items()},
            "calibration_details": cal,
        }
        _write_json_atomic(out_json, out)
        return out
    except Exception as exc:
        return _invalid_receipt(
            out_json, "input_exception", f"{type(exc).__name__}: {exc}",
            verdict=fail_verdict,
            tapes_sha=tapes_sha, expected_tapes_sha=expected_tapes_sha256,
            main_sha=main_sha, rep_sha=rep_sha,
        )


def self_test() -> int:
    rng = np.random.default_rng(20261016)
    blk = np.repeat(np.arange(288, dtype=np.int64), 8)
    mR = rng.uniform(0.05, 0.9, 2304)
    mF = np.clip(mR + rng.normal(0.0, 0.03, 2304), 0.0, 1.0)
    aF, klF, dnF = (rng.uniform(0, 1, 2304) > 0.06).astype(np.uint8), rng.uniform(0.01, 0.05, 2304), rng.normal(0.0, 0.02, 2304)
    base = {"blk": blk, "agree_F": aF, "marg_C": mR, "marg_F": mR, "marg_Fa": mF, "kl_F": klF, "dnll_F": dnF}
    kl_ok = np.full(2304, 1e-4)
    assert validate_and_judge(dict(base, agree_C=np.ones(2304, np.uint8), kl_C=np.zeros(2304), dnll_C=np.zeros(2304)), kl_ok)["verdict"] == "PASS-EQUIV"
    assert validate_and_judge(dict(base, agree_C=aF, kl_C=klF, dnll_C=dnF), kl_ok)["verdict"] == "PASS-EQUIV"
    sc = validate_and_judge(dict(base, agree_C=np.zeros(2304, np.uint8), kl_C=np.full(2304, 5.0), dnll_C=np.full(2304, 5.0)), kl_ok)
    assert sc["verdict"] == "FAIL" and all(sc["checks"][k] == "FAIL" for k in ("T1", "KL", "NLL", "FLIP"))
    assert validate_and_judge(dict(base, agree_F=np.ones(2304, np.uint8), agree_C=np.ones(2304, np.uint8), kl_F=np.zeros(2304), kl_C=np.zeros(2304), dnll_C=np.zeros(2304)), kl_ok)["verdict"] == "NO-FLOOR"
    assert validate_and_judge(dict(base, agree_C=aF, kl_C=klF, dnll_C=dnF), np.full(2304, 0.5))["verdict"] == "INVALID"
    assert validate_and_judge(dict(base, agree_C=aF, kl_C=klF, dnll_C=dnF), np.full(2304, -1.0))["verdict"] == "INVALID"
    assert validate_and_judge(dict(base, agree_C=aF, kl_C=np.full(2304, -0.01), dnll_C=dnF), kl_ok)["verdict"] == "INVALID"
    assert validate_and_judge(dict(base, agree_C=aF, kl_C=klF, dnll_C=dnF), None)["verdict"] == "INVALID"
    short = {k: v[:128] for k, v in dict(base, agree_C=aF, kl_C=klF, dnll_C=dnF).items()}
    assert validate_and_judge(short, kl_ok[:128])["verdict"] == "INVALID"
    bad_miss = dict(base, agree_C=aF, kl_C=klF); bad_miss.pop("dnll_F")
    assert validate_and_judge(bad_miss, kl_ok)["verdict"] == "INVALID"
    print("judge_quality.py self-test PASS (all 10 controls incl. negative KL, short-N, missing-repeat & all-4 scramble FAIL)")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-test")
    bm = sub.add_parser("build-manifest")
    bm.add_argument("--repo", required=True); bm.add_argument("--model", required=True)
    bm.add_argument("--bin", required=True); bm.add_argument("--out-dir", required=True)
    jg = sub.add_parser("judge")
    jg.add_argument("--main-bin", required=True); jg.add_argument("--rep-bin", required=True)
    jg.add_argument("--tapes", required=True); jg.add_argument("--out-json", required=True)
    jg.add_argument("--expected-tapes-sha256", default=None)
    jg.add_argument("--allow-diagnostic", action="store_true")
    a = ap.parse_args()
    if a.cmd == "self-test":
        sys.exit(self_test())
    elif a.cmd == "build-manifest":
        m = build_manifest(a.repo, a.model, a.bin, a.out_dir)
        print(json.dumps({k: m[k] for k in ("blocks", "positions", "tapes_sha256", "manifest_sha256")}, indent=2))
    else:
        explicit_ov = (a.expected_tapes_sha256 is not None)
        exp_sha = FROZEN_TAPES_SHA256 if a.expected_tapes_sha256 is None else a.expected_tapes_sha256
        r = judge_files(a.main_bin, a.rep_bin, a.tapes, a.out_json,
                        expected_tapes_sha256=exp_sha,
                        allow_diagnostic=a.allow_diagnostic,
                        explicit_override=explicit_ov)
        print(json.dumps({
            "verdict": r["verdict"],
            "certification_eligible": r.get("certification_eligible", False),
            "calibration_gate_pass": r["calibration_gate_pass"],
            "reason": r.get("reason"),
            "calibrations": r["calibrations"],
        }, indent=2))
        cert_ok = (r.get("certification_eligible") is True and r["calibration_gate_pass"] and
                   r["verdict"] == "PASS-EQUIV")
        sys.exit(0 if cert_ok else 1)
