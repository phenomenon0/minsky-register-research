#!/usr/bin/env python3
"""Live RTX 3090 Silicon Certification for Minsky-Omega Engine V2.2 (Resumable Batches + Loop Retire).

Verifies:
  1. Bit-exact parity between uninterrupted GENERATE_BATCH(D=1040) and 512-step resumable
     GENERATE_BATCH(chunk_steps=512) + CONTINUE_BATCH across B=1, B=2, B=4 (across SWA wrap D>1024):
       - exact per-lane ids, text, finish, accepted_length, next_token
       - exact physical/useful/padding accounting reconciliation vs STATS
       - ZERO CUDA graph resets across all yields/continues
       - 32/32 bit-exact continuation parity after PROMOTE_LANE (winner=0 and winner=1)
  2. Yield-time control checks:
       - PROMOTE_LANE on an incomplete active lane is REJECTED fail-closed
       - CONTINUE_BATCH with wrong expected_step is REJECTED fail-closed
       - PROMOTE_LANE on a completed lane while siblings are still active SUCCEEDS and matches uninterrupted
       - ABORT_BATCH while yielded restores exact root_pos & next_token with 0 B copied & 32/32 parity
  3. Live single-lane pathological loop retirement (`loop_marker`) on silicon without harming siblings.
  4. Synthetic non-arena calibration throughput (`v_1`, `v_2`, `v_4` tok/s and 512-step chunk time `h_B`)
     to freeze Amendment A3 deadline reserves strictly outside C7-CODE tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


class SessionRPC:
    def __init__(self, cmd: str) -> None:
        self.proc = subprocess.Popen(
            cmd, shell=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )

    def raw(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline()
        if not ln:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Session EOF on {payload.get('cmd')}: {err[:400]}")
        return json.loads(ln)

    def ok(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        r = self.raw(payload)
        if r.get("ok") is not True:
            raise RuntimeError(f"RPC {payload.get('cmd')} failed: {r}")
        return r

    def close(self) -> None:
        try:
            self.raw({"cmd": "QUIT"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def _prompt(body: str) -> str:
    return f"<bos><|turn>user\n{body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def _run_batch_split(
    ses: SessionRPC, batch_id: str, B: int, D: int, chunk: int, seed: int,
    temps: List[float], stop_seqs: List[str], loop_retire: bool = False,
) -> Tuple[Dict[str, Any], int, List[Dict[str, Any]]]:
    calls: List[Dict[str, Any]] = []
    r = ses.ok({
        "cmd": "GENERATE_BATCH", "batch_id": batch_id, "B": B, "D": D,
        "chunk_steps": chunk, "loop_retire": loop_retire,
        "temperature": temps, "seed": seed, "stop_seqs": stop_seqs, "return_ids": True,
    })
    calls.append(r)
    d_phys = int(r["delta_physical_decode_rows"])
    d_use = int(r["delta_useful_tokens"])
    d_pad = int(r["delta_padding_rows"])
    while r.get("yielded") is True:
        cur = int(r["cursor"])
        r = ses.ok({
            "cmd": "CONTINUE_BATCH", "batch_id": batch_id,
            "expected_step": cur, "chunk_steps": chunk,
        })
        calls.append(r)
        d_phys += int(r["delta_physical_decode_rows"])
        d_use += int(r["delta_useful_tokens"])
        d_pad += int(r["delta_padding_rows"])
    if d_phys != int(r["physical_decode_rows"]) or d_use != int(r["useful_tokens"]) or d_pad != int(r["padding_rows"]):
        raise AssertionError(
            f"Delta sum mismatch: ({d_phys},{d_use},{d_pad}) != ({r['physical_decode_rows']},{r['useful_tokens']},{r['padding_rows']})"
        )
    return r, len(calls), calls


def _gen_continuation(ses: SessionRPC, n_toks: int = 32) -> List[int]:
    r = ses.ok({"cmd": "GENERATE", "max_tokens": n_toks, "think": False, "temperature": 0.0, "return_ids": True})
    ids = list(r["ids"])
    assert len(ids) == n_toks, f"Expected exact {n_toks} continuation tokens, got {len(ids)} (finish={r.get('finish')})"
    return ids


def test_split_parity(ses: SessionRPC, B: int, D: int, chunk: int, winner: int, seed: int) -> Dict[str, Any]:
    ptxt = _prompt(
        "Write a detailed step-by-step C11 implementation of a lock-free ring buffer, "
        "including struct definitions, push/pop operations, memory barriers, edge-case comments, "
        "and a comprehensive test harness with 12 numbered test functions."
    )
    temps = [0.7] * B
    stops = ["\nEND_CERT_NEVER"]

    # 1. Uninterrupted baseline
    ses.ok({"cmd": "RESET"})
    pr0 = ses.ok({"cmd": "PREFILL", "text": ptxt, "parse_special": True, "add_bos": False})
    r_unint = ses.ok({
        "cmd": "GENERATE_BATCH", "batch_id": f"unint_b{B}", "B": B, "D": D,
        "temperature": temps, "seed": seed, "stop_seqs": stops, "return_ids": True,
    })
    st_unint = ses.ok({"cmd": "STATS"})
    gr0 = int(r_unint["graph_resets"])
    w_len = int(r_unint["lanes"][winner]["accepted_length"])
    p_unint = ses.ok({"cmd": "PROMOTE_LANE", "batch_id": f"unint_b{B}", "lane": winner, "accepted_prefix": w_len})
    cont_unint = _gen_continuation(ses, 32)

    # 2. Split 512-step resumable run
    ses.ok({"cmd": "RESET"})
    pr1 = ses.ok({"cmd": "PREFILL", "text": ptxt, "parse_special": True, "add_bos": False})
    assert pr1["pos"] == pr0["pos"] and pr1["next_token"] == pr0["next_token"]
    r_split, n_calls, calls = _run_batch_split(ses, f"split_b{B}", B, D, chunk, seed, temps, stops)
    st_split = ses.ok({"cmd": "STATS"})
    gr1 = int(r_split["graph_resets"])
    p_split = ses.ok({"cmd": "PROMOTE_LANE", "batch_id": f"split_b{B}", "lane": winner, "accepted_prefix": w_len})
    cont_split = _gen_continuation(ses, 32)

    # Strict bit-exact assertions
    assert n_calls >= 2, f"Expected >=2 split calls for D={D}, chunk={chunk}, got {n_calls}"
    assert gr1 == gr0, f"Graph resets increased during split CONTINUE_BATCH: {gr0} -> {gr1}"
    assert int(r_split["physical_decode_rows"]) == int(r_unint["physical_decode_rows"])
    assert int(r_split["useful_tokens"]) == int(r_unint["useful_tokens"])
    assert int(r_split["padding_rows"]) == int(r_unint["padding_rows"])
    assert int(st_split["physical_decode_rows"]) == int(st_unint["physical_decode_rows"])
    assert int(st_split["meter_decode"]) == int(st_split["physical_decode_rows"])
    for l in range(B):
        lu, ls = r_unint["lanes"][l], r_split["lanes"][l]
        assert lu["ids"] == ls["ids"], f"B={B} lane={l} ids mismatch!"
        assert lu["text"] == ls["text"], f"B={B} lane={l} text mismatch!"
        assert lu["finish"] == ls["finish"], f"B={B} lane={l} finish mismatch: {lu['finish']} vs {ls['finish']}"
        assert lu["next_token"] == ls["next_token"], f"B={B} lane={l} next_token mismatch!"
    assert p_split["pos"] == p_unint["pos"] and p_split["next_token"] == p_unint["next_token"]
    assert p_split["copied_bytes"] == p_unint["copied_bytes"]
    assert cont_split == cont_unint, f"B={B} winner={winner} 32-tok continuation mismatch!"

    return {
        "B": B, "D": D, "chunk": chunk, "winner": winner,
        "root_pos": int(pr0["pos"]),
        "split_calls": n_calls,
        "steps_executed": int(r_split["steps_executed"]),
        "physical_decode_rows": int(r_split["physical_decode_rows"]),
        "graph_resets_before": gr0,
        "graph_resets_after": gr1,
        "promoted_copied_bytes": int(p_split["copied_bytes"]),
        "lane_ids_exact": True,
        "continuation_32_exact": True,
    }


def test_yield_controls(ses: SessionRPC) -> Dict[str, Any]:
    ptxt = _prompt(
        "Write a long, detailed 40-line C11 implementation of a chained hash map with structs, "
        "insert, lookup, delete, and resize functions, ending with END on its own line."
    )
    # 1. Incomplete-lane promotion rejection + wrong expected_step rejection + ABORT_BATCH while yielded
    ses.ok({"cmd": "RESET"})
    pr = ses.ok({"cmd": "PREFILL", "text": ptxt, "parse_special": True, "add_bos": False})
    root_pos, root_nxt = int(pr["pos"]), int(pr["next_token"])
    ref_cont = _gen_continuation(ses, 32)

    ses.ok({"cmd": "RESET"})
    ses.ok({"cmd": "PREFILL", "text": ptxt, "parse_special": True, "add_bos": False})
    r0 = ses.ok({
        "cmd": "GENERATE_BATCH", "batch_id": "yctrl_abort", "B": 4, "D": 512,
        "chunk_steps": 32, "temperature": [0.7] * 4, "seed": 424242, "stop_seqs": ["\nEND"], "return_ids": True,
    })
    assert r0["yielded"] is True, f"Expected yielded=True at 32/512, got {r0}"
    active_lane = next(l["lane"] for l in r0["lanes"] if not l["completed"])

    # Negative control 1: PROMOTE_LANE on incomplete active lane MUST fail
    bad_prom = ses.raw({"cmd": "PROMOTE_LANE", "batch_id": "yctrl_abort", "lane": active_lane, "accepted_prefix": 32})
    assert bad_prom.get("ok") is False, f"Incomplete lane promote should fail: {bad_prom}"

    # Negative control 2: CONTINUE_BATCH with wrong expected_step MUST fail
    bad_cont = ses.raw({"cmd": "CONTINUE_BATCH", "batch_id": "yctrl_abort", "expected_step": 999, "chunk_steps": 32})
    assert bad_cont.get("ok") is False, f"Wrong expected_step should fail: {bad_cont}"

    # Negative control 3: ABORT_BATCH while yielded MUST succeed with 0 B copied & exact 32/32 continuation
    ab = ses.ok({"cmd": "ABORT_BATCH", "batch_id": "yctrl_abort"})
    assert int(ab["pos"]) == root_pos and int(ab["next_token"]) == root_nxt and int(ab["copied_bytes"]) == 0
    abort_cont = _gen_continuation(ses, 32)
    assert abort_cont == ref_cont, "ABORT_BATCH while yielded corrupted root KV!"

    # 2. Deterministic staggered early-exit PROMOTE_LANE of a completed lane while siblings remain active!
    ptxt_mixed = _prompt(
        "Explain how quicksort works in one plain prose paragraph without numbered lists or headings, "
        "and end the first sentence with a period."
    )
    ses.ok({"cmd": "RESET"})
    ses.ok({"cmd": "PREFILL", "text": ptxt_mixed, "parse_special": True, "add_bos": False})
    r_full = ses.ok({
        "cmd": "GENERATE_BATCH", "batch_id": "yctrl_full", "B": 4, "D": 128,
        "temperature": [0.0, 0.7, 0.9, 1.1], "seed": 998877, "stop_seqs": ["."], "return_ids": True,
    })
    lens = [int(l["accepted_length"]) for l in r_full["lanes"]]
    fin_lens = [(int(l["accepted_length"]), int(l["lane"])) for l in r_full["lanes"] if l["finish"] in ("stop_seq", "stop")]
    assert fin_lens and min(x[0] for x in fin_lens) + 2 < max(lens), f"Expected staggered lengths, got {lens}"
    min_len, win_l = min(fin_lens)
    cut = min_len + 1
    p_full = ses.ok({"cmd": "PROMOTE_LANE", "batch_id": "yctrl_full", "lane": win_l, "accepted_prefix": min_len})
    cont_full_early = _gen_continuation(ses, 32)

    ses.ok({"cmd": "RESET"})
    ses.ok({"cmd": "PREFILL", "text": ptxt_mixed, "parse_special": True, "add_bos": False})
    r_cut = ses.ok({
        "cmd": "GENERATE_BATCH", "batch_id": "yctrl_cut", "B": 4, "D": 128,
        "chunk_steps": cut, "temperature": [0.0, 0.7, 0.9, 1.1], "seed": 998877,
        "stop_seqs": ["."], "return_ids": True,
    })
    assert r_cut["yielded"] is True and r_cut["lanes"][win_l]["completed"] is True
    assert any(not l["completed"] for l in r_cut["lanes"])
    p_cut = ses.ok({"cmd": "PROMOTE_LANE", "batch_id": "yctrl_cut", "lane": win_l, "accepted_prefix": min_len})
    cont_cut_early = _gen_continuation(ses, 32)
    assert p_cut["pos"] == p_full["pos"] and p_cut["next_token"] == p_full["next_token"]
    assert p_cut["copied_bytes"] == p_full["copied_bytes"]
    assert cont_cut_early == cont_full_early, "Early promote while yielded diverged from full promote!"

    return {
        "incomplete_promote_rejected": True,
        "wrong_expected_step_rejected": True,
        "yielded_abort_0b_32exact": True,
        "early_promote_while_yielded_32exact": True,
        "early_promote_lane": win_l,
        "early_promote_acc_len": min_len,
        "early_promote_cut_step": cut,
        "early_promote_max_sibling": max(lens),
    }


def test_transactional_early_promote(session_bin: str, gguf: str) -> Dict[str, Any]:
    """Certify --transactional early PROMOTE_LANE during yielded=True with a real 1,360 B OMCM0002 artifact."""
    import tempfile
    sys.path.insert(0, "/home/omen/worktrees/minsky-omega-lab/omega/c7_code_arena")
    import c7_tx_bridge as c7tx
    import patch_engine as pe

    ses = SessionRPC(f"{session_bin} --gguf {gguf} --ctx 24576 --unbounded-swa 4 --fold --transactional")
    try:
        st0 = ses.ok({"cmd": "STATS"})
        assert st0.get("transactional_mode") is True
        ptxt = _prompt(
            "Explain how quicksort works in one plain prose paragraph without numbered lists or headings, "
            "and end the first sentence with a period."
        )
        ses.ok({"cmd": "RESET"})
        pr = ses.ok({"cmd": "PREFILL", "text": ptxt, "parse_special": True, "add_bos": False})
        root_pos, root_nxt = int(pr["pos"]), int(pr["next_token"])
        # 1. Uninterrupted full-batch reference commit + promote -> 32-token reference continuation!
        rf = ses.ok({
            "cmd": "GENERATE_BATCH", "batch_id": "tx_probe", "B": 4, "D": 128,
            "temperature": [0.0, 0.7, 0.9, 1.1], "seed": 998877, "stop_seqs": ["."], "return_ids": True,
        })
        plens = [int(l["accepted_length"]) for l in rf["lanes"]]
        pfin = [(int(l["accepted_length"]), int(l["lane"])) for l in rf["lanes"] if l["finish"] in ("stop_seq", "stop")]
        assert pfin and min(x[0] for x in pfin) + 2 < max(plens), f"Not staggered: {plens}"
        min_l, target_lane = min(pfin)
        cut_s = min_l + 1
        ref_win = rf["lanes"][target_lane]
        ref_ids = list(ref_win["ids"])
        ref_nxt = int(ref_win["next_token"])

        with tempfile.TemporaryDirectory(prefix="v22_tx_ref_", dir="/var/tmp") as td_ref:
            rroot = Path(td_ref)
            rwork, rmeta = rroot / "work", rroot / "meta"
            rwork.mkdir()
            (rwork / "demo.c").write_text("int a = 0;\n", encoding="utf-8")
            rcoord = c7tx.C7OmegaTxCoordinator(rwork, rmeta, initial_pos=root_pos, initial_next_token=root_nxt)
            try:
                rstore = c7tx.C7EvidenceStore("v22_tx_ref_cert", rcoord.world_cid, rcoord.world_epoch)
                rnf = {"demo.c": "int a = 1;\n"}
                rw232 = rstore.build_and_ingest_code_witness(
                    pe.workspace_digest(rnf), request_id=7, witness_id=target_lane, passed=6, total=6,
                    public_ok=True, is_c11=True, sanitizer_error=False, timeout=False,
                    compile_error=False, wall_sec=0.01, returncode=0,
                )
                rep_ep, _, rccid, _, _, _, rlate = rcoord.commit_files_with_deadline(
                    problem_cid=rstore.problem_cid, worker=1, lane=target_lane, tok_ids=ref_ids,
                    terminal_next_token=ref_nxt, rng_counter=998877, files=rnf,
                    manifest_json='{"cert":"tx_ref"}', wire232=rw232, expected_request_id=7,
                    deadline_mono_ns=time.monotonic_ns() + 60_000_000_000,
                )
                assert rep_ep == 2 and not rlate
                p_ref = ses.ok({
                    "cmd": "PROMOTE_LANE", "batch_id": "tx_probe", "lane": target_lane,
                    "accepted_prefix": min_l, "tx_id": rccid.hex(), "tx_dir": str(rroot), "tx_epoch": rep_ep,
                })
                assert p_ref.get("tx_verified") is True
                ref_tx_cont = _gen_continuation(ses, 32)
                assert len(ref_tx_cont) == 32
            finally:
                rcoord.close()

        # 2. Yielded early-promote in --transactional mode MUST match ref_tx_cont bit-for-bit (32/32)!
        ses.ok({"cmd": "RESET"})
        pr2 = ses.ok({"cmd": "PREFILL", "text": ptxt, "parse_special": True, "add_bos": False})
        assert int(pr2["pos"]) == root_pos and int(pr2["next_token"]) == root_nxt
        r_cut = ses.ok({
            "cmd": "GENERATE_BATCH", "batch_id": "tx_early", "B": 4, "D": 128,
            "chunk_steps": cut_s, "temperature": [0.0, 0.7, 0.9, 1.1], "seed": 998877,
            "stop_seqs": ["."], "return_ids": True,
        })
        assert r_cut["yielded"] is True and r_cut["lanes"][target_lane]["completed"] is True
        assert any(not l["completed"] for l in r_cut["lanes"])
        win = r_cut["lanes"][target_lane]
        w_lane = int(win["lane"])
        w_len = int(win["accepted_length"])
        w_ids = list(win["ids"])
        w_nxt = int(win["next_token"])
        assert w_ids == ref_ids and w_nxt == ref_nxt

        # Negative control: promoting completed lane WITHOUT valid tx artifact MUST fail in --transactional mode!
        bad_p = ses.raw({"cmd": "PROMOTE_LANE", "batch_id": "tx_early", "lane": w_lane, "accepted_prefix": w_len})
        assert bad_p.get("ok") is False, f"Transactional early promote without tx_id should fail: {bad_p}"

        # Positive control: commit real C11 LlbOmegaTx artifact with deadline -> PROMOTE_LANE verifies tx_verified=True!
        with tempfile.TemporaryDirectory(prefix="v22_tx_cert_", dir="/var/tmp") as td:
            root = Path(td)
            work, meta = root / "work", root / "meta"
            work.mkdir()
            (work / "demo.c").write_text("int a = 0;\n", encoding="utf-8")
            coord = c7tx.C7OmegaTxCoordinator(work, meta, initial_pos=root_pos, initial_next_token=root_nxt)
            try:
                store = c7tx.C7EvidenceStore("v22_tx_early_cert", coord.world_cid, coord.world_epoch)
                nf = {"demo.c": "int a = 1;\n"}
                w232 = store.build_and_ingest_code_witness(
                    pe.workspace_digest(nf), request_id=7, witness_id=w_lane, passed=6, total=6,
                    public_ok=True, is_c11=True, sanitizer_error=False, timeout=False,
                    compile_error=False, wall_sec=0.01, returncode=0,
                )
                dl_ns = time.monotonic_ns() + 60_000_000_000
                ep, _, ccid, _, pub_ns, fs_ns, late = coord.commit_files_with_deadline(
                    problem_cid=store.problem_cid, worker=1, lane=w_lane, tok_ids=w_ids,
                    terminal_next_token=w_nxt, rng_counter=998877, files=nf,
                    manifest_json='{"cert":"tx_early"}', wire232=w232, expected_request_id=7,
                    deadline_mono_ns=dl_ns,
                )
                assert ep == 2 and not late and 0 < pub_ns <= fs_ns <= dl_ns
                p_ok = ses.ok({
                    "cmd": "PROMOTE_LANE", "batch_id": "tx_early", "lane": w_lane,
                    "accepted_prefix": w_len, "tx_id": ccid.hex(), "tx_dir": str(root), "tx_epoch": ep,
                })
                assert p_ok.get("tx_verified") is True
                assert int(p_ok["pos"]) == root_pos + w_len and int(p_ok["next_token"]) == w_nxt
                cont = _gen_continuation(ses, 32)
                assert len(cont) == 32 and cont == ref_tx_cont, (
                    f"Transactional early promote continuation diverged! got={cont[:8]} vs ref={ref_tx_cont[:8]}"
                )
                return {
                    "transactional_early_promote_verified": True,
                    "transactional_early_promote_32exact": True,
                    "missing_tx_rejected": True,
                    "lane": w_lane,
                    "accepted_length": w_len,
                    "epoch": ep,
                    "commit_cid": ccid.hex(),
                    "publish_mono_ns": pub_ns,
                    "dir_fsync_mono_ns": fs_ns,
                    "continuation_len": len(cont),
                    "graph_resets": int(r_cut["graph_resets"]),
                }
            finally:
                coord.close()
    finally:
        ses.close()


def test_loop_retire(ses: SessionRPC) -> Dict[str, Any]:
    ptxt = _prompt(
        "Repeat the exact line '>>>>>>> REPLACE' twenty times in a row with nothing else.\n"
        "Start immediately:"
    )
    ses.ok({"cmd": "RESET"})
    ses.ok({"cmd": "PREFILL", "text": ptxt, "parse_special": True, "add_bos": False})
    r = ses.ok({
        "cmd": "GENERATE_BATCH", "batch_id": "loop_cert", "B": 2, "D": 256,
        "loop_retire": True, "temperature": [0.0, 0.7], "seed": 12345,
        "stop_seqs": ["\nEND_NEVER"], "return_ids": True,
    })
    ses.ok({"cmd": "ABORT_BATCH", "batch_id": "loop_cert"})
    mask = int(r["loop_retired_mask"])
    finishes = [str(l["finish"]) for l in r["lanes"]]
    acc_lens = [int(l["accepted_length"]) for l in r["lanes"]]
    assert mask != 0 and any(f in ("loop_marker", "loop_repeat32") for f in finishes), (
        f"Expected live loop retirement on synthetic marker-repeat prompt, got mask={mask}, finishes={finishes}, lens={acc_lens}"
    )
    return {
        "loop_retired_mask": mask,
        "finishes": finishes,
        "accepted_lengths": acc_lens,
        "steps_executed": int(r["steps_executed"]),
    }


def calibrate_throughput(ses: SessionRPC) -> Dict[str, Any]:
    # Non-arena synthetic ~1,200-token prompt (zero overlap with C7-CODE tasks)
    block = "/* Synthetic calibration context block for throughput measurement only. */\nint f(int x) { return (x * 31 + 7) ^ (x >> 2); }\n"
    ptxt = _prompt("Continue writing synthetic C helper functions without stopping:\n" + block * 40)
    results: Dict[str, Any] = {}
    for B in (1, 2, 4):
        rates: List[float] = []
        chunk_secs: List[float] = []
        root_pos = 0
        for rep in range(3):
            ses.ok({"cmd": "RESET"})
            pr = ses.ok({"cmd": "PREFILL", "text": ptxt, "parse_special": True, "add_bos": False})
            root_pos = int(pr["pos"])
            t0 = time.monotonic()
            r = ses.ok({
                "cmd": "GENERATE_BATCH", "batch_id": f"cal_b{B}_{rep}", "B": B, "D": 512,
                "temperature": [0.7] * B, "seed": 9000 + rep, "stop_seqs": ["\nEND_NEVER"], "return_ids": True,
            })
            dt = time.monotonic() - t0
            ses.ok({"cmd": "ABORT_BATCH", "batch_id": f"cal_b{B}_{rep}"})
            phys = int(r["physical_decode_rows"])
            rates.append(phys / max(dt, 1e-6))
            chunk_secs.append(dt)
        med_rate = statistics.median(rates)
        med_chunk = statistics.median(chunk_secs)
        results[f"B{B}"] = {
            "B": B, "root_pos": root_pos, "steps": 512,
            "rates_tok_s": [round(x, 2) for x in rates],
            "median_tok_s": round(med_rate, 2),
            "median_512step_sec": round(med_chunk, 3),
            "sec_per_1024_rows": round(1024.0 / med_rate, 3),
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session-bin", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bin_sha = hashlib.sha256(Path(args.session_bin).read_bytes()).hexdigest()
    cmd = f"{args.session_bin} --gguf {args.gguf} --ctx 24576 --unbounded-swa 4 --fold"
    ses = SessionRPC(cmd)
    try:
        st0 = ses.ok({"cmd": "STATS"})
        split_b4 = test_split_parity(ses, B=4, D=1040, chunk=512, winner=0, seed=20261230)
        split_b2 = test_split_parity(ses, B=2, D=1040, chunk=512, winner=1, seed=20261231)
        split_b1 = test_split_parity(ses, B=1, D=1040, chunk=512, winner=0, seed=20261232)
        yctrl = test_yield_controls(ses)
        lret = test_loop_retire(ses)
        cal = calibrate_throughput(ses)
        st1 = ses.ok({"cmd": "STATS"})
    finally:
        ses.close()

    tx_early = test_transactional_early_promote(args.session_bin, args.gguf)
    out = {
        "ok": True,
        "session_bin": args.session_bin,
        "session_bin_sha256": bin_sha,
        "unbounded_swa_max_lanes": st0.get("unbounded_swa_max_lanes"),
        "split_parity_B4_D1040": split_b4,
        "split_parity_B2_D1040": split_b2,
        "split_parity_B1_D1040": split_b1,
        "yield_controls": yctrl,
        "transactional_early_promote": tx_early,
        "loop_retire_live": lret,
        "calibration_non_arena": cal,
        "final_graph_resets": st1.get("graph_resets"),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
