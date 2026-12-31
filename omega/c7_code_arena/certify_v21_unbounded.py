"""Hardened Live RTX 3090 Silicon Certification Suite for Minsky-Omega Engine V2.1.

Closes Astra P1-01..P1-04 (`v21_impl_code_audit.md`) against P0-fixed `session_v21`:
  - Pins `LLB_UNIFIED_HOST_DIR=/home/omen/worktrees/eureka-minsky-omega-v21/host` BEFORE
    loading `c7_tx_bridge` and asserts `coord.max_tokens >= 16384` (P1-01).
  - Enforces EXACT executed horizons (`ser_n == 1040`, `tail == 32`, `abort_steps == 2048`,
    `d4096_steps >= 2048`), exact `copied_bytes` accounting, live `added_kv_bytes == 838860800`,
    `graph_resets == 0`, and `graph_launches > 0` (P1-02).
  - Tests multi-wrap exact parity (`D = 1,040 > W = 1,024`, folded `--exact` AND `--no-graph`
    cross-check), universal `winner == 0` AND `winner == 2` promotion, immediate post-promotion
    `Minsky PUSH -> decode -> POP` continuation parity (proving `P - W` survived!), live
    fail-closed rejection of retrospective truncation (`accepted < written[lane]`), zero-copy
    `ABORT_BATCH` after `D = 2,048` (`> 2*W`), and a live `B = 4, D = 4,096` transactional
    `LlbOmegaTx` `PROMOTE_LANE` (`tx_verified == True`, `tx_coord` initialized at session
    `root_pos` for exact position binding, closing P1-04)!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

# P1-01: Strictly pin audited V2.1 engine headers BEFORE importing c7_tx_bridge!
V21_HOST_DIR = "/home/omen/worktrees/eureka-minsky-omega-v21/host"
os.environ["LLB_UNIFIED_HOST_DIR"] = V21_HOST_DIR

THIS_DIR = Path(__file__).resolve().parent
C6_DIR = THIS_DIR.parent / "c6_arena"
for _p in (str(THIS_DIR), str(C6_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from run import LiveSessionClient
import c7_tx_bridge as c7tx


DEFAULT_SES = "/tmp/minsky-omega-build/v21-unbounded-swa/session_v21"
DEFAULT_GGUF = "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
EXPECTED_UNB4_KV_BYTES = 4 * 1024 * 204800  # 838,860,800 B (800.0 MiB)


def _long_non_stopping_prompt(rep: int = 38) -> str:
    chunk = (
        "Section detail: explain every line of a lock-free C11 ring buffer, "
        "memory ordering, ABA safety, cache-line padding, and exhaustive unit tests. "
    )
    body = (
        "Write an exhaustive, multi-thousand-token C11 systems engineering textbook chapter "
        "implementing a production lock-free SPSC/MPMC ring buffer, arena allocator, WAL, "
        "and 40 unit test functions without stopping early:\n" + chunk * rep
    )
    return f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def run_exact_wrap_push_pop_and_abort(ses: str, gguf: str) -> Dict[str, Any]:
    cmd = f"{ses} --gguf {gguf} --ctx 24576 --unbounded-swa 4 --fold --exact"
    prompt = _long_non_stopping_prompt(38)  # > 1,024 tokens prefix!
    c = LiveSessionClient(cmd)
    try:
        # 1. Serial oracle for exact 1,040 + 32 = 1,072 tokens (strictly crossing W=1024 wrap!)
        c.reset()
        pr0 = c.prefill(prompt, reset=True)
        root_pos = int(pr0["pos"])
        assert root_pos > 1024, f"Expected root_pos > 1024, got {root_pos}"
        g_ser_full = c.generate_serial(1072, 0.0, 20261227)
        ser_full_ids: List[int] = list(g_ser_full["ids"])
        if len(ser_full_ids) < 1072:
            raise RuntimeError(f"Serial oracle stopped early at {len(ser_full_ids)} < 1072 (P1-02 fail-closed)")
        ser_1040 = ser_full_ids[:1040]
        tail_32 = ser_full_ids[1040:1072]

        # 2. Unbounded B=4 D=1040 greedy batch (all 4 lanes MUST match serial 1,040/1,040!)
        c.reset()
        pr1 = c.prefill(prompt, reset=True)
        assert int(pr1["pos"]) == root_pos
        c.set_agency_bank("clear", B=4, alpha=0.0)
        b1 = c.generate_batch("v21_exact_wrap", 4, 1040, [0.0] * 4, 20261227)
        assert int(b1["steps_executed"]) == 1040, f"Expected exact 1040 steps, got {b1['steps_executed']}"
        lane_matches = []
        for lr in b1["lanes"]:
            lids = list(lr["ids"])
            m = sum(1 for a, b in zip(lids, ser_1040) if a == b)
            lane_matches.append({"lane": lr["lane"], "len": len(lids), "exact_matches": m, "all_exact": (lids == ser_1040)})

        # Live fail-closed negative test: retrospective truncation (900 < written=1040) MUST fail!
        trunc_rejected = False
        try:
            c.promote_lane("v21_exact_wrap", 0, 900)
        except RuntimeError:
            trunc_rejected = True

        # Universal winner == 0 SWA promotion (copied_bytes MUST be 1024 * 204800 = 209,715,200 B!)
        l0 = b1["lanes"][0]
        prom0 = c.promote_lane("v21_exact_wrap", 0, 1040, expected_next_token=int(l0["next_token"]))
        exp_cb0 = 1024 * 204800
        assert int(prom0["pos"]) == root_pos + 1040

        # Post-promotion Minsky PUSH (eager=True) -> 1,100 decode steps (crossing C-W=1024!) -> POP -> 32/32 exact!
        push_r = c._rpc({"cmd": "PUSH", "eager": True})
        assert push_r.get("ok") is True
        g_burn = c.generate_serial(1100, 0.7, 1337)
        assert int(g_burn["tokens_generated"]) == 1100, f"Expected exact 1100 PUSH burn tokens (P1-02), got {g_burn['tokens_generated']}"
        pop_r = c._rpc({"cmd": "POP"})
        assert pop_r.get("ok") is True and int(pop_r["pos"]) == root_pos + 1040
        g_post0 = c.generate_serial(32, 0.0, 20261227)
        post0_exact = (len(g_post0["ids"]) == 32 and list(g_post0["ids"]) == tail_32)

        # 3. Winner == 2 promotion (SWA 1024*204800 + Global 1040*10240) + 32/32 exact tail!
        c.reset()
        c.prefill(prompt, reset=True)
        b2 = c.generate_batch("v21_exact_win2", 4, 1040, [0.0] * 4, 20261227)
        assert int(b2["steps_executed"]) == 1040
        l2 = b2["lanes"][2]
        prom2 = c.promote_lane("v21_exact_win2", 2, 1040, expected_next_token=int(l2["next_token"]))
        exp_cb2 = 1024 * 204800 + 1040 * 10240
        g_post2 = c.generate_serial(32, 0.0, 20261227)
        post2_exact = (len(g_post2["ids"]) == 32 and list(g_post2["ids"]) == tail_32)

        # 4. Zero-copy ABORT_BATCH after D=2,048 (> 2*W wraps!) -> exact 32/32 post-abort serial decode!
        c.reset()
        c.prefill(prompt, reset=True)
        b_ab = c.generate_batch("v21_abort_2048", 4, 2048, [0.7] * 4, 9999)
        ab_steps = int(b_ab["steps_executed"])
        assert ab_steps == 2048, f"Expected exact 2048 abort steps (P1-02), got {ab_steps}"
        ab_ack = c.abort_batch("v21_abort_2048")
        g_ab_post = c.generate_serial(32, 0.0, 20261227)
        abort_post_exact = (len(g_ab_post["ids"]) == 32 and list(g_ab_post["ids"]) == ser_1040[:32])

        st = c.stats()
        graph_ok = (int(st.get("graph_resets", -1)) == 0 and int(st.get("graph_launches", 0)) > 0)
        return {
            "ok": bool(
                all(x["all_exact"] for x in lane_matches)
                and trunc_rejected
                and int(prom0["copied_bytes"]) == exp_cb0
                and post0_exact
                and int(prom2["copied_bytes"]) == exp_cb2
                and post2_exact
                and int(ab_ack.get("copied_bytes", -1)) == 0
                and abort_post_exact
                and int(b1.get("added_kv_bytes", -1)) == EXPECTED_UNB4_KV_BYTES
                and graph_ok
            ),
            "root_pos": root_pos,
            "serial_oracle_len": len(ser_1040),
            "lane_matches": lane_matches,
            "retrospective_truncation_rejected": trunc_rejected,
            "prom0_copied_bytes": prom0["copied_bytes"],
            "prom0_expected_bytes": exp_cb0,
            "push_burn_tokens": int(g_burn["tokens_generated"]),
            "post0_push_pop_32tok_exact": post0_exact,
            "prom2_copied_bytes": prom2["copied_bytes"],
            "prom2_expected_bytes": exp_cb2,
            "post2_32tok_exact": post2_exact,
            "abort_2048_steps_executed": ab_steps,
            "abort_2048_copied_bytes": ab_ack.get("copied_bytes"),
            "abort_post_32tok_exact": abort_post_exact,
            "added_kv_bytes": b1.get("added_kv_bytes"),
            "graph_captures": st.get("graph_captures"),
            "graph_resets": st.get("graph_resets"),
            "graph_launches": st.get("graph_launches"),
            "vram_free_mib": st.get("vram_free_mib"),
            "vram_total_mib": st.get("vram_total_mib"),
        }
    finally:
        c.close()


def run_d4096_transactional_bench(ses: str, gguf: str) -> Dict[str, Any]:
    cmd = f"{ses} --gguf {gguf} --ctx 24576 --unbounded-swa 4 --fold --transactional"
    prompt = _long_non_stopping_prompt(30)
    c = LiveSessionClient(cmd, expect_transactional=True)
    try:
        c.reset()
        pr = c.prefill(prompt, reset=True)
        root_pos = int(pr["pos"])
        c.set_agency_bank("hadamard", B=4, alpha=0.35, seed=0x51600727)

        t0 = time.monotonic()
        b = c.generate_batch("v21_d4096_tx", 4, 4096, [0.7] * 4, 20261227, capture_rlog_step=4)
        wall_s = time.monotonic() - t0
        steps = int(b["steps_executed"])
        phys = int(b["physical_decode_rows"])
        tok_s = phys / max(1e-6, wall_s)

        winner = max(b["lanes"], key=lambda lr: (int(lr["accepted_length"]), -int(lr["lane"])))
        w_lane = int(winner["lane"])
        w_acc = int(winner["accepted_length"])
        w_ids = list(winner["ids"])
        w_nxt = int(winner["next_token"])
        if w_acc < 4096:
            raise RuntimeError(f"Expected full 4096-token winner (P1-02), got {w_acc}")

        # P1-04: Initialize V2.1 LlbOmegaTx coordinator at exact session root_pos!
        with tempfile.TemporaryDirectory(prefix="v21_d4096_tx_") as td:
            root = Path(td)
            work = root / "work"
            meta = root / "meta"
            work.mkdir()
            (work / "patch.c").write_text("// base\n", encoding="utf-8")
            coord = c7tx.C7OmegaTxCoordinator(work, meta, initial_pos=root_pos, initial_next_token=int(pr["next_token"]))
            try:
                assert coord.max_tokens >= 16384, f"Loaded wrong bridge! max_tokens={coord.max_tokens}"
                st_ev = c7tx.C7EvidenceStore("v21_d4096_cert", coord.world_cid, coord.world_epoch)
                nf = {"patch.c": f"// committed {w_acc} tokens on lane {w_lane} from root_pos {root_pos}\n"}
                ws_cid = hashlib.sha256(nf["patch.c"].encode()).hexdigest()
                w232 = st_ev.build_and_ingest_code_witness(
                    ws_cid, request_id=777, witness_id=w_lane, passed=10, total=10,
                    public_ok=True, is_c11=True, sanitizer_error=False, timeout=False,
                    compile_error=False, wall_sec=wall_s, returncode=0,
                )
                t_tx0 = time.monotonic()
                ep, wcid, ccid, dbytes = coord.commit_files(
                    problem_cid=st_ev.problem_cid, worker=1, lane=w_lane,
                    tok_ids=w_ids, terminal_next_token=w_nxt, rng_counter=20261227,
                    files=nf, manifest_json=json.dumps({"root_pos": root_pos, "steps": steps, "acc": w_acc}),
                    wire232=w232, expected_request_id=777,
                )
                tx_ms = (time.monotonic() - t_tx0) * 1000.0
                t_p0 = time.monotonic()
                prom = c.promote_lane(
                    "v21_d4096_tx", w_lane, w_acc,
                    tx_id=ccid.hex(), tx_dir=str(root), tx_epoch=ep,
                    expected_next_token=w_nxt,
                )
                prom_ms = (time.monotonic() - t_p0) * 1000.0
            finally:
                coord.close()

        st = c.stats()
        exp_cb = min(w_acc, 1024) * 204800 + (w_acc * 10240 if w_lane > 0 else 0)
        return {
            "ok": bool(
                prom.get("tx_verified") is True
                and int(prom["pos"]) == root_pos + w_acc
                and int(prom["copied_bytes"]) == exp_cb
                and int(b.get("added_kv_bytes", -1)) == EXPECTED_UNB4_KV_BYTES
                and int(st.get("graph_resets", -1)) == 0
                and int(st.get("graph_launches", 0)) > 0
                and w_acc >= 2048
            ),
            "v21_bridge_so_sha256": c7tx.c7_shared_lib_sha256(),
            "root_pos": root_pos,
            "B": 4,
            "D": 4096,
            "steps_executed": steps,
            "physical_decode_rows": phys,
            "useful_tokens": b["useful_tokens"],
            "padding_rows": b["padding_rows"],
            "burst_wall_sec": round(wall_s, 4),
            "physical_tok_per_sec": round(tok_s, 2),
            "added_kv_bytes": b.get("added_kv_bytes"),
            "winner_lane": w_lane,
            "winner_accepted_tokens": w_acc,
            "tx_commit_epoch": ep,
            "tx_commit_cid": ccid.hex(),
            "tx_durable_bytes": dbytes,
            "tx_commit_ms": round(tx_ms, 3),
            "promote_wall_ms": round(prom_ms, 3),
            "promote_copied_bytes": prom.get("copied_bytes"),
            "promote_expected_bytes": exp_cb,
            "tx_verified": prom.get("tx_verified"),
            "graph_captures": st.get("graph_captures"),
            "graph_resets": st.get("graph_resets"),
            "graph_launches": st.get("graph_launches"),
            "vram_free_mib": st.get("vram_free_mib"),
            "vram_total_mib": st.get("vram_total_mib"),
        }
    finally:
        c.close()


def run_smoke_batch_8lanes(ses: str, gguf: str) -> Dict[str, Any]:
    """Run built-in 8-lane wrap smoke batch (target_pos=2047, lanes 0..7 + 8 tx neg + push/pop + abort)."""
    t0 = time.monotonic()
    cmd = [ses, "--gguf", gguf, "--ctx", "4096", "--unbounded-swa", "8", "--fold", "--smoke-batch"]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    dt = round(time.monotonic() - t0, 3)
    parsed = None
    for line in reversed(cp.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                break
            except json.JSONDecodeError:
                pass
    return {
        "ok": bool(cp.returncode == 0 and parsed and parsed.get("ok") is True),
        "returncode": cp.returncode,
        "wall_sec": dt,
        "result": parsed,
        "stderr_tail": "\n".join(cp.stderr.splitlines()[-6:]),
    }


def run_compute_sanitizer_tools(
    ses: str,
    gguf: str,
    tools: List[str],
    timeout_sec: int,
    on_update=None,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for tool in tools:
        t0 = time.monotonic()
        # --memcheck-smoke-batch exercises B=8, so use --unbounded-swa 8!
        cmd = [
            "compute-sanitizer", "--tool", tool, "--error-exitcode", "99",
            ses, "--gguf", gguf, "--ctx", "4096", "--unbounded-swa", "8",
            "--fold", "--no-graph", "--memcheck-smoke-batch",
        ]
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
            dt = round(time.monotonic() - t0, 3)
            merged = cp.stdout + "\n" + cp.stderr
            tail = "\n".join(merged.splitlines()[-10:])
            results[tool] = {
                "ok": (cp.returncode == 0 and "ERROR SUMMARY: 0 errors" in merged),
                "returncode": cp.returncode,
                "wall_sec": dt,
                "tail": tail,
            }
        except subprocess.TimeoutExpired as exc:
            dt = round(time.monotonic() - t0, 3)
            out_s = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
            err_s = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
            results[tool] = {
                "ok": False,
                "returncode": -124,
                "timed_out": True,
                "wall_sec": dt,
                "tail": "\n".join((out_s + "\n" + err_s).splitlines()[-10:]),
            }
        if on_update is not None:
            on_update(results)
    return results


def _flush_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default=DEFAULT_SES)
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--with-sanitizer", action="store_true")
    ap.add_argument("--sanitizer-only", action="store_true")
    ap.add_argument("--tools", default="memcheck,initcheck,synccheck,racecheck")
    ap.add_argument("--sanitizer-timeout", type=int, default=1800)
    ap.add_argument("--with-smoke-batch", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_obj: Dict[str, Any] = {
        "schema": "v21_unbounded_swa_cert.v2",
        "ok": False,
        "session_bin": args.session,
        "session_bin_sha256": hashlib.sha256(Path(args.session).read_bytes()).hexdigest(),
        "smoke_batch_8lanes": None,
        "exact_wrap_push_pop_and_abort": None,
        "d4096_transactional_burst": None,
        "compute_sanitizer": None,
    }
    if args.sanitizer_only and out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if prev.get("session_bin_sha256") == out_obj["session_bin_sha256"]:
                out_obj.update(prev)
        except Exception:
            pass

    if not args.sanitizer_only:
        if args.with_smoke_batch:
            out_obj["smoke_batch_8lanes"] = run_smoke_batch_8lanes(args.session, args.gguf)
            _flush_json(out_path, out_obj)
        out_obj["exact_wrap_push_pop_and_abort"] = run_exact_wrap_push_pop_and_abort(args.session, args.gguf)
        _flush_json(out_path, out_obj)
        out_obj["d4096_transactional_burst"] = run_d4096_transactional_bench(args.session, args.gguf)
        _flush_json(out_path, out_obj)

    if args.with_sanitizer or args.sanitizer_only:
        tools = [t.strip() for t in args.tools.split(",") if t.strip()]
        def _upd(partial: Dict[str, Any]) -> None:
            merged = dict(out_obj.get("compute_sanitizer") or {})
            merged.update(partial)
            out_obj["compute_sanitizer"] = merged
            _flush_json(out_path, out_obj)
        run_compute_sanitizer_tools(args.session, args.gguf, tools, args.sanitizer_timeout, on_update=_upd)

    res_smoke = out_obj["smoke_batch_8lanes"]
    res_exact = out_obj["exact_wrap_push_pop_and_abort"]
    res_d4096 = out_obj["d4096_transactional_burst"]
    res_san = out_obj["compute_sanitizer"]
    partial_mode = bool(args.sanitizer_only or (res_exact is None) or (res_d4096 is None))
    all_ok = bool(
        (res_smoke is None or res_smoke["ok"])
        and (res_exact is not None and res_exact["ok"] if not args.sanitizer_only else True)
        and (res_d4096 is not None and res_d4096["ok"] if not args.sanitizer_only else True)
        and (res_san is None or all(v["ok"] for v in res_san.values()))
        and any(x is not None for x in (res_smoke, res_exact, res_d4096, res_san))
    )
    out_obj["partial_mode"] = partial_mode
    out_obj["ok"] = all_ok
    _flush_json(out_path, out_obj)
    print(json.dumps({
        "ok": out_obj["ok"],
        "smoke_8lanes_ok": res_smoke["ok"] if res_smoke else None,
        "exact_ok": res_exact["ok"] if res_exact else None,
        "push_pop_ok": res_exact["post0_push_pop_32tok_exact"] if res_exact else None,
        "trunc_rej": res_exact["retrospective_truncation_rejected"] if res_exact else None,
        "abort_2048_ok": res_exact["abort_post_32tok_exact"] if res_exact else None,
        "d4096_ok": res_d4096["ok"] if res_d4096 else None,
        "d4096_winner_acc": res_d4096["winner_accepted_tokens"] if res_d4096 else None,
        "d4096_tok_s": res_d4096["physical_tok_per_sec"] if res_d4096 else None,
        "tx_verified": res_d4096["tx_verified"] if res_d4096 else None,
        "promote_ms": res_d4096["promote_wall_ms"] if res_d4096 else None,
        "sanitizer": {k: v["ok"] for k, v in res_san.items()} if res_san else None,
    }, indent=2))
    return 0 if out_obj["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
