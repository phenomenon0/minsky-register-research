"""End-to-end deterministic CI, wire-parity & judge calibration suite for C6-ARENA."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
W3_DIR = THIS_DIR.parent / "w3_proof_witnesses"
for _p in (str(THIS_DIR), str(W3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import c11_evidence_bridge as c11br
import export_c11
import judge
import network_oracle as no
import run as arena_run
import tasks


class TestC6ArenaE2E(unittest.TestCase):
    def test_01_manifest_sha256_and_batcher_feasibility(self) -> None:
        self.assertEqual(tasks.manifest_sha256(), tasks.CANONICAL_MANIFEST_SHA256)
        tlist = tasks.build_frozen_tasks()
        self.assertEqual(len(tlist), 20)
        self.assertEqual(
            tlist[0].canonical_row(),
            "sort|8|0,1,2,3,4,5,6,7|01234567123456012345671234560123456712345601234567123456|23",
        )
        for t in tlist:
            bnet = tasks.batcher_reference_network(t)
            self.assertLessEqual(len(bnet), t.target_cost, t.task_id)
            self.assertTrue(no.verify_network(t, bnet).ok, t.task_id)

    def test_02_edit_grammar_parser_valid_and_trailing_rejected(self) -> None:
        t0 = tasks.build_frozen_tasks()[0]
        p_del = no.parse_and_apply_proposal("DELETE 0 2\nEND", t0.start_network, t0.width)
        self.assertTrue(p_del.ok)
        self.assertEqual(len(p_del.network), len(t0.start_network) - 2)

        p_full = no.parse_and_apply_proposal(
            f"FULL {tasks.encode_network_hex(tasks.batcher_reference_network(t0))}\nEND",
            t0.start_network, t0.width,
        )
        self.assertTrue(p_full.ok)
        self.assertTrue(no.verify_network(t0, p_full.network).ok)

        # Fail-closed malformed cases including Astra §4.1 trailing content after END!
        for bad in (
            "",
            "DELETE 0 1",
            "DELETE 0 1\nEND\nEXTRA_GARBAGE",
            "DELETE 5 2\nEND",
            "INSERT 0 32\nEND",
            "INSERT 0 09\nEND",
            "EXEC rm -rf /\nEND",
            "\n".join(["DELETE 0 0"] * 9) + "\nEND",
        ):
            self.assertFalse(no.parse_and_apply_proposal(bad, t0.start_network, t0.width).ok, bad)

    def test_03_c11_232b_witnesses_request_id_and_durable_omega_tx(self) -> None:
        t0 = tasks.build_frozen_tasks()[0]
        bnet = tasks.batcher_reference_network(t0)
        with tempfile.TemporaryDirectory(dir="/tmp/minsky-omega-build/c6-arena") as td:
            coord = c11br.C11OmegaTxCoordinator(Path(td) / "work", Path(td) / "meta", 0, 0)
            try:
                st = c11br.C11AuthoritativeEvidenceStore(
                    problem_id=t0.canonical_row(), world_cid=coord.world_cid, world_epoch=coord.world_epoch
                )
                sp_ok = c11br.C11NetworkGoalSpec.from_comps(
                    st.problem_cid, t0.width, t0.rank_mask, t0.target_cost, t0.family_id, bnet
                )
                w232 = st.build_and_ingest_network_witness(
                    sp_ok, c11br.C11CheckerKind.NETWORK_CORRECT, witness_id=0, request_id=42
                )
                self.assertEqual(len(w232), 232)
                self.assertEqual(w232[168:200], no.verify_network(t0, bnet).cid_bytes)

                # Wrong request_id MUST be rejected fail-closed!
                with self.assertRaises(ValueError):
                    st.verify_and_ingest_network_witness(
                        sp_ok, c11br.C11CheckerKind.NETWORK_CORRECT, w232, expected_request_id=43
                    )

                # 1-bit tamper MUST fail closed
                bad_w = bytearray(w232)
                bad_w[170] ^= 0x80
                with self.assertRaises(ValueError):
                    st.verify_and_ingest_network_witness(sp_ok, c11br.C11CheckerKind.NETWORK_CORRECT, bytes(bad_w))

                # Empty tok_ids MUST fail closed!
                with self.assertRaises(ValueError):
                    coord.commit_network(
                        sp_ok, worker=1, lane=0, tok_ids=[], terminal_next_token=99, rng_counter=7,
                        net_hex=tasks.encode_network_hex(bnet),
                        c11_src=export_c11.emit_canonical_c11(t0.width, bnet),
                        manifest_json=json.dumps({"task": t0.task_id}),
                        wire232=w232, premise_mask=0, expected_request_id=42,
                    )

                # Real durable LlbOmegaTx + WorldSTM commit with real next_token!
                ep2, _, ccid2, dbytes = coord.commit_network(
                    sp_ok, worker=1, lane=0, tok_ids=[11, 22, 33], terminal_next_token=99, rng_counter=7,
                    net_hex=tasks.encode_network_hex(bnet),
                    c11_src=export_c11.emit_canonical_c11(t0.width, bnet),
                    manifest_json=json.dumps({"task": t0.task_id}),
                    wire232=w232, premise_mask=0, expected_request_id=42,
                )
                self.assertEqual(ep2, 2)
                self.assertGreater(dbytes, 0)
                self.assertEqual(len(ccid2), 32)
                self.assertTrue((Path(td) / "meta" / "commits" / "00000000000000000002.commit").is_file())
            finally:
                coord.close()

    def test_04_hidden_c11_grader_disjoint_nonbinary(self) -> None:
        tlist = tasks.build_frozen_tasks()
        self.assertEqual(len(export_c11.hidden_suite_sha256()), 64)
        for idx in (0, 7, 15, 19):
            t = tlist[idx]
            vecs = export_c11.build_hidden_vectors(t)
            self.assertGreaterEqual(len(vecs), 4096)
            for v in vecs[:64]:
                self.assertFalse(all(x in (0, 1) for x in v))
            hg = export_c11.grade_candidate_hidden_c11(t, tasks.batcher_reference_network(t))
            self.assertTrue(hg.ok and hg.gcc_o3_ok and hg.clang_asan_ubsan_ok, hg.error)

    def test_05_mock_3arm_mini_canary_tx_vs_a2t_and_dev_smoke(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp/minsky-omega-build/c6-arena") as td:
            outs = {}
            for arm in ("arm0_flat", "arm1_bon", "arm2_omega", "a2_t", "a2_h"):
                p = str(Path(td) / f"{arm}.json")
                rc = arena_run.main([
                    "--arm", arm, "--campaign", "T", "--mock-session", "--mini-canary", "--out", p,
                ])
                self.assertEqual(rc, 0)
                obj = json.loads(Path(p).read_text(encoding="utf-8"))
                self.assertTrue(obj["mock_dry_run_only"])
                self.assertTrue(obj["MINI_CANARY_NOT_FINAL_GATE"])
                self.assertEqual(obj["prereg_sha256"], tasks.PREREG_SHA256)
                self.assertEqual([r["task_id"] for r in obj["tasks"]], list(tasks.MINI_CANARY_TASK_IDS))
                for r in obj["tasks"]:
                    self.assertLessEqual(r["physical_decode_rows"], 4096)
                    self.assertIsNotNone(r["hidden_ok"])
                    self.assertFalse(r["public_hidden_disagreement"])
                    self.assertGreater(len(r["attempts"]), 0)
                    hist = [h["cost"] for h in r["incumbent_history"]]
                    self.assertEqual(hist, sorted(hist, reverse=True))
                outs[arm] = obj
            # Verify arm2_omega retains durable commit files on disk while a2_t did 0 durable commits!
            self.assertEqual(sum(r["tx_commits"] for r in outs["a2_t"]["tasks"]), 0)
            self.assertEqual(sum(r["repulsive_triggers"] for r in outs["a2_h"]["tasks"]), 0)
            for r in outs["arm2_omega"]["tasks"]:
                self.assertIn("task_cex_history", r)
                for cf in r["tx_commit_files"]:
                    self.assertTrue(Path(cf).is_file(), f"Durable commit receipt deleted: {cf}")
            for r in outs["arm1_bon"]["tasks"]:
                if r["final_cost"] < r["start_cost"]:
                    self.assertGreater(len(r["incumbent_history"]), 1)

            md_p = Path(td) / "canary_summary.md"
            rc_j = judge.main([
                "--arm0", str(Path(td) / "arm0_flat.json"),
                "--arm1", str(Path(td) / "arm1_bon.json"),
                "--arm2", str(Path(td) / "arm2_omega.json"),
                "--out", str(Path(td) / "judge.json"), "--md-out", str(md_p),
            ])
            self.assertEqual(rc_j, 0)
            jres = json.loads((Path(td) / "judge.json").read_text(encoding="utf-8"))
            self.assertEqual(jres["verdict"], "MINI_CANARY_DIAGNOSTIC")
            self.assertIn("## SUMMARY", md_p.read_text(encoding="utf-8"))

            # Disjoint dev-smoke n in {6,7}
            dev_p = str(Path(td) / "dev_smoke.json")
            self.assertEqual(
                arena_run.main(["--arm", "arm2_omega", "--campaign", "T", "--mock-session", "--dev-smoke", "--out", dev_p]),
                0,
            )
            dobj = json.loads(Path(dev_p).read_text(encoding="utf-8"))
            self.assertTrue(dobj["DEV_SMOKE_ONLY"])
            self.assertEqual({r["width"] for r in dobj["tasks"]}, {6, 7})

    def test_06_judge_hardening_rejects_astra_r2_false_positives(self) -> None:
        p1_7, p2_7 = judge.exact_mcnemar(7, 0)
        self.assertAlmostEqual(p1_7, 0.0078125, places=9)
        self.assertAlmostEqual(p2_7, 0.015625, places=9)

        tlist = tasks.build_frozen_tasks()

        def _mk(name: str, camp: str, solved_cnt: int, rows_each: int, *,
                subset_n: int = 20, mock: bool = False, missing_hidden: bool = False,
                dup_id: bool = False, bad_hid: bool = False, hist_ok: bool = True,
                first_sec: float = 4.0, wall_s: float = 8.0, drop_prov: bool = False,
                drop_so_pin: bool = False, drop_tx_fields: bool = False,
                null_tx_file: bool = False, fs_rows_override: int | None = None):
            rows = []
            for i, t in enumerate(tlist[:subset_n]):
                sol = i < solved_cnt
                fc = t.target_cost if sol else t.start_cost
                gain = (t.start_cost - fc) / float(t.start_cost)
                hist = [{"round": 0, "cost": t.start_cost}]
                if sol:
                    hist.append({"round": 1, "cost": fc})
                row = {
                    "task_id": tlist[0].task_id if (dup_id and i == 1) else t.task_id,
                    "width": t.width, "family": t.family,
                    "solved": sol, "gain": round(gain, 6),
                    "final_cost": fc, "public_ok": True,
                    "hidden_ok": None if missing_hidden else (not bad_hid),
                    "hidden_history_all_ok": hist_ok,
                    "public_hidden_disagreement": bad_hid and (i == 0),
                    "physical_decode_rows": rows_each, "wall_sec": wall_s,
                    "first_solve_rows": (fs_rows_override if fs_rows_override is not None else (rows_each // 2)) if sol else None,
                    "first_solve_sec": first_sec if sol else None,
                    "verified_improvements": 1 if sol else 0,
                    "incumbent_history": hist,
                    "witnesses_232b_accepted": 8,
                    "tx_commits": 1 if sol else 0,
                    "tx_commit_files": ([None] if null_tx_file else ["/tmp/c.commit"]) if sol else [],
                    "session_stats_reconcile": {
                        "physical_decode_rows": rows_each, "meter_decode": rows_each,
                        "useful_tokens": rows_each, "padding_rows": 0,
                    },
                }
                if drop_tx_fields and sol:
                    for k in ("verified_improvements", "tx_commits", "tx_commit_files"):
                        del row[k]
                rows.append(row)
            obj = {
                "arm": name, "campaign": camp,
                "prereg_sha256": tasks.PREREG_SHA256,
                "manifest_sha256": tasks.CANONICAL_MANIFEST_SHA256,
                "hidden_suite_sha256": export_c11.PINNED_HIDDEN_SUITE_SHA256,
                "c11_evidence_so_sha256": tasks.PINNED_C11_SO_SHA256,
                "mock_dry_run_only": mock, "tasks": rows,
            }
            if drop_prov:
                del obj["hidden_suite_sha256"]
            if drop_so_pin:
                del obj["c11_evidence_so_sha256"]
            return obj

        # 1. Astra §4.5 exact reproducer: 7-task mock w/ missing hidden MUST be INVALID!
        v_repro = judge.evaluate_campaign(
            _mk("arm0_flat", "T", 0, 4096, subset_n=7, mock=True, missing_hidden=True),
            _mk("arm1_bon", "T", 0, 4096, subset_n=7, mock=True, missing_hidden=True),
            _mk("arm2_omega", "T", 7, 2048, subset_n=7, mock=True, missing_hidden=True),
        )
        self.assertEqual(v_repro["verdict"], "INVALID")

        # 2. Duplicate task_id, missing provenance/SO pin, zero rows, hidden_history_all_ok=False -> ALL INVALID!
        t0, t1, t2 = _mk("arm0_flat", "T", 6, 4096), _mk("arm1_bon", "T", 6, 4096), _mk("arm2_omega", "T", 16, 2048)
        w0, w1, w2 = _mk("arm0_flat", "W", 6, 4096), _mk("arm1_bon", "W", 6, 4096), _mk("arm2_omega", "W", 16, 2048)
        self.assertEqual(judge.evaluate_campaign(_mk("arm0_flat", "T", 4, 4096, dup_id=True), t1, t2)["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(_mk("arm0_flat", "T", 6, 4096, drop_prov=True), t1, t2)["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(_mk("arm0_flat", "T", 6, 4096, drop_so_pin=True), t1, t2)["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(_mk("arm0_flat", "T", 6, 0), t1, t2)["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(t0, t1, _mk("arm2_omega", "T", 16, 2048, hist_ok=False))["verdict"], "INVALID")

        # 2b. Astra R2C P0.7 exact reproducers: missing TX fields, null commit path, non-finite/overrun solve stats -> INVALID!
        self.assertEqual(judge.evaluate_campaign(t0, t1, _mk("arm2_omega", "T", 16, 2048, drop_tx_fields=True))["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(t0, t1, _mk("arm2_omega", "T", 16, 2048, null_tx_file=True))["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(w0, w1, _mk("arm2_omega", "W", 16, 2048, first_sec=float("nan")))["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(w0, w1, _mk("arm2_omega", "W", 16, 2048, first_sec=float("inf")))["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(w0, w1, _mk("arm2_omega", "W", 16, 2048, first_sec=9.0, wall_s=8.0))["verdict"], "INVALID")
        self.assertEqual(judge.evaluate_campaign(t0, t1, _mk("arm2_omega", "T", 16, 2048, fs_rows_override=3000))["verdict"], "INVALID")

        # 3. Astra R2B §4.2: Campaign T passed twice as T and W MUST be INVALID!
        self.assertEqual(judge.evaluate_dual_campaign(t0, t1, t2, t0, t1, t2)["verdict"], "INVALID")

        # 4. Astra R2B §4.2: T passes efficiency + W passes power with slow time (CI90_hi > 0.90)
        #    MUST NOT earn PASS_SEARCH_EFFICIENCY!
        te0, te1, te2 = _mk("arm0_flat", "T", 12, 4096), _mk("arm1_bon", "T", 12, 4096), _mk("arm2_omega", "T", 12, 1024)
        ws0 = _mk("arm0_flat", "W", 6, 4096, first_sec=2.0, wall_s=4.0)
        ws1 = _mk("arm1_bon", "W", 6, 4096, first_sec=2.0, wall_s=4.0)
        ws2 = _mk("arm2_omega", "W", 16, 2048, first_sec=20.0, wall_s=22.0)
        v_mix = judge.evaluate_dual_campaign(te0, te1, te2, ws0, ws1, ws2)
        self.assertNotEqual(v_mix["verdict"], "PASS_SEARCH_EFFICIENCY")
        self.assertNotEqual(v_mix["verdict"], "PASS_POWER")

        # 5. Single-campaign strong win -> SINGLE_CAMPAIGN_POWER_PASS; Dual T+W -> PASS_POWER!
        self.assertEqual(judge.evaluate_campaign(t0, t1, t2)["verdict"], "SINGLE_CAMPAIGN_POWER_PASS")
        self.assertEqual(judge.evaluate_dual_campaign(t0, t1, t2, w0, w1, w2)["verdict"], "PASS_POWER")

        # 6. V-G4 point regression kills policy!
        self.assertEqual(
            judge.evaluate_campaign(_mk("arm0_flat", "T", 14, 4096), _mk("arm1_bon", "T", 14, 4096), _mk("arm2_omega", "T", 4, 4096))["verdict"],
            "KILL_POLICY",
        )

    def test_07_exact_c_jsonl_wire_protocol_and_early_stop_billing(self) -> None:
        """Exercises LiveSessionClient against exact C gemma4_minsky_session.c Round 2D JSONL contract (#115/#123)."""
        t0 = tasks.build_frozen_tasks()[0]
        bhex = tasks.encode_network_hex(tasks.batcher_reference_network(t0))
        with tempfile.TemporaryDirectory(dir="/tmp/minsky-omega-build/c6-arena") as td:
            srv = Path(td) / "exact_c_session.py"
            log_p = Path(td) / "cmds.jsonl"
            srv.write_text(
                "import hashlib, json, os, struct, sys\n"
                f"log = open({str(log_p)!r}, 'w')\n"
                f"BHEX = {bhex!r}\n"
                "tmode = ('--transactional' in sys.argv)\n"
                "pos = 0; phys = 0; use = 0; pad = 0; pref = 0; rlog = False; rlog_bid = ''; rlog_step = -1\n"
                "bid = ''; b_round = 0; terms = {}; used_tx = set()\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line); cmd = req['cmd']\n"
                "    log.write(json.dumps(req) + '\\n'); log.flush()\n"
                "    if cmd == 'STATS':\n"
                "        resp = {'ok': True, 'cmd': 'STATS', 'pos': pos, 'ctx_cap': 12288,\n"
                "                'fold_global_kv': True, 'transactional_mode': tmode,\n"
                "                'physical_decode_rows': phys, 'useful_tokens': use, 'padding_rows': pad,\n"
                "                'meter_decode': phys, 'meter_prefill': pref, 'meter_rollbacks': 0}\n"
                "    elif cmd == 'RESET':\n"
                "        pos = 0; phys = use = pad = pref = 0; rlog = False; rlog_bid = ''; rlog_step = -1; b_round = 0; used_tx.clear()\n"
                "        resp = {'ok': True, 'cmd': 'RESET', 'pos': 0, 'depth': 0}\n"
                "    elif cmd == 'COUNT_TOKENS':\n"
                "        resp = {'ok': True, 'cmd': 'COUNT_TOKENS', 'tokens': 24, 'pos': pos, 'ctx_cap': 12288, 'fits': True}\n"
                "    elif cmd == 'PREFILL':\n"
                "        if req.get('reset'): pos = 0\n"
                "        pos += 24; pref += 24\n"
                "        resp = {'ok': True, 'cmd': 'PREFILL', 'added_tokens': 24, 'tokens': 24, 'pos': pos, 'next_token': 5}\n"
                "    elif cmd == 'SET_AGENCY_BANK':\n"
                "        if req.get('mode') == 'repulsive':\n"
                "            cstep = req.get('capture_rlog_step', req.get('rlog_step'))\n"
                "            if not rlog or req.get('batch_id') != rlog_bid or cstep != rlog_step:\n"
                "                resp = {'ok': False, 'cmd': 'SET_AGENCY_BANK', 'error': 'rlog batch/step mismatch'}\n"
                "            else:\n"
                "                resp = {'ok': True, 'cmd': 'SET_AGENCY_BANK', 'mode': 'repulsive', 'graph_resets': 0}\n"
                "        else:\n"
                "            resp = {'ok': True, 'cmd': 'SET_AGENCY_BANK', 'mode': req.get('mode','hadamard'), 'graph_resets': 0}\n"
                "    elif cmd == 'GENERATE':\n"
                "        gt = min(6, int(req['max_tokens']))\n"
                "        pos += gt; phys += gt; use += gt\n"
                "        fin = 'stop_seq' if gt == 6 else 'length'\n"
                "        txt = 'DELETE 0 1\\nEND' if gt == 6 else 'DELETE 0'\n"
                "        resp = {'ok': True, 'cmd': 'GENERATE', 'answer_text': txt, 'tokens_generated': gt,\n"
                "                'finish': fin, 'stop_seq': ('\\nEND' if gt == 6 else None),\n"
                "                'ids': list(range(1, 1 + gt)), 'pos': pos, 'next_token': 9}\n"
                "    elif cmd == 'GENERATE_BATCH':\n"
                "        b_round += 1; B = req['B']; bid = req['batch_id']; steps = min(6, req['D'])\n"
                "        l0_len = min(5, steps)\n"
                "        lanes = [{'lane': 0, 'accepted_length': l0_len, 'finish': 'stop', 'stop_seq': None,\n"
                "                  'text': 'DELETE 0 1', 'ids': list(range(1, 1 + l0_len)), 'next_token': 2}]\n"
                "        for l in range(1, B):\n"
                "            if b_round == 1 and l == 1 and steps == 6:\n"
                "                txt, fin, sseq, ntok = f'FULL {BHEX}\\nEND', 'stop_seq', '\\nEND', 77\n"
                "            else:\n"
                "                fin = 'stop_seq' if steps == 6 else 'length'\n"
                "                sseq = '\\nEND' if steps == 6 else None\n"
                "                txt = 'DELETE 0 15\\nEND' if steps == 6 else 'DELETE 0 15'\n"
                "                ntok = 3\n"
                "            lanes.append({'lane': l, 'accepted_length': steps, 'finish': fin, 'stop_seq': sseq,\n"
                "                          'text': txt, 'ids': list(range(10, 10 + steps)), 'next_token': ntok})\n"
                "        terms = {x['lane']: x for x in lanes}\n"
                "        # Reverse wire lane order on rounds >= 2 to prove A1 lowest-lane selection is order-independent!\n"
                "        wire_lanes = list(reversed(lanes)) if b_round >= 2 else lanes\n"
                "        b_phys = B * steps; b_use = l0_len + (B - 1) * steps; b_pad = b_phys - b_use\n"
                "        phys += b_phys; use += b_use; pad += b_pad\n"
                "        rlog = ('capture_rlog_step' in req and steps > req['capture_rlog_step'])\n"
                "        if rlog:\n"
                "            rlog_bid = bid; rlog_step = int(req['capture_rlog_step'])\n"
                "        resp = {'ok': True, 'cmd': 'GENERATE_BATCH', 'batch_id': bid, 'B': B, 'D': req['D'],\n"
                "                'steps_executed': steps, 'budget_exhausted': False, 'lanes': wire_lanes,\n"
                "                'physical_decode_rows': b_phys, 'useful_tokens': b_use, 'padding_rows': b_pad,\n"
                "                'eos_stop_rows': B, 'added_kv_bytes': 0, 'host_anchor_bytes': 202752}\n"
                "    elif cmd == 'PROMOTE_LANE':\n"
                "        # Exact #115 + #123 cryptographic 1360-B OMCM0002 + tape_cid commit-file verification!\n"
                "        tx_id = req.get('tx_id', ''); tx_dir = req.get('tx_dir', '')\n"
                "        cdir = os.path.join(tx_dir, 'meta', 'commits')\n"
                "        if not os.path.isdir(cdir): cdir = os.path.join(tx_dir, 'commits')\n"
                "        ep = int(req.get('tx_epoch', 0))\n"
                "        cfile = os.path.join(cdir, f'{ep:020d}.commit')\n"
                "        pfile = os.path.join(cdir, f'{ep-1:020d}.commit')\n"
                "        if not tx_id or tx_id in used_tx or not os.path.isfile(cfile) or not os.path.isfile(pfile):\n"
                "            resp = {'ok': False, 'cmd': 'PROMOTE_LANE', 'error': 'missing/replayed durable commit'}\n"
                "        else:\n"
                "            raw = open(cfile, 'rb').read()\n"
                "            magic, ver = struct.unpack_from('<QI', raw, 0)\n"
                "            prev_cid = raw[16:48]\n"
                "            rec_lane = struct.unpack_from('<I', raw, 156)[0]\n"
                "            next_ep = struct.unpack_from('<Q', raw, 168)[0]\n"
                "            acc_pref = struct.unpack_from('<I', raw, 268)[0]\n"
                "            prev_pos, next_pos = struct.unpack_from('<QQ', raw, 272)\n"
                "            win_ntok = struct.unpack_from('<i', raw, 288)[0]\n"
                "            rec_tape_cid = raw[304:336]\n"
                "            rec_cid = raw[-32:]\n"
                "            calc_cid = hashlib.sha256(b'omega.commit.v2' + raw[:-32]).digest()\n"
                "            lane_obj = terms[int(req['lane'])]\n"
                "            t_h = hashlib.sha256(b'omega.accepted_tape.v1' + struct.pack('<QI', prev_pos, acc_pref))\n"
                "            for tid_v in lane_obj['ids'][:acc_pref]:\n"
                "                t_h.update(struct.pack('<I', tid_v & 0xFFFFFFFF))\n"
                "            pred_raw = open(pfile, 'rb').read()\n"
                "            ok_c = (len(raw) == 1360 and magic == 0x4f4d434d30303032 and ver == 2 and next_ep >= 2\n"
                "                    and calc_cid == rec_cid and rec_cid.hex() == tx_id\n"
                "                    and prev_cid == pred_raw[-32:] and next_pos == prev_pos + acc_pref\n"
                "                    and rec_tape_cid == t_h.digest()\n"
                "                    and rec_lane == int(req['lane']) and acc_pref == int(req['accepted_prefix'])\n"
                "                    and win_ntok == int(lane_obj['next_token']))\n"
                "            if not ok_c:\n"
                "                resp = {'ok': False, 'cmd': 'PROMOTE_LANE', 'error': 'OMCM0002 verification mismatch'}\n"
                "            else:\n"
                "                used_tx.add(tx_id); pos += int(req['accepted_prefix'])\n"
                "                resp = {'ok': True, 'cmd': 'PROMOTE_LANE', 'batch_id': req['batch_id'], 'lane': req['lane'],\n"
                "                        'accepted_prefix': req['accepted_prefix'], 'pos': pos, 'next_token': win_ntok,\n"
                "                        'tx_verified': True, 'copied_bytes': 64}\n"
                "    elif cmd == 'ABORT_BATCH':\n"
                "        resp = {'ok': True, 'cmd': 'ABORT_BATCH', 'batch_id': bid, 'pos': pos, 'next_token': 5, 'copied_bytes': 0}\n"
                "    elif cmd == 'QUIT':\n"
                "        print(json.dumps({'ok': True, 'cmd': 'QUIT'}), flush=True); break\n"
                "    else:\n"
                "        resp = {'ok': False, 'cmd': cmd, 'error': 'unknown'}\n"
                "    print(json.dumps(resp), flush=True)\n"
                "log.close()\n",
                encoding="utf-8",
            )
            # 1. Verify Arm 0 uses REAL serial GENERATE (never GENERATE_BATCH!)
            out0 = str(Path(td) / "live_arm0.json")
            self.assertEqual(arena_run.main([
                "--arm", "arm0_flat", "--campaign", "T", "--session-cmd", f"python3 -u {srv}",
                "--limit-tasks", "1", "--skip-hidden-grade", "--out", out0,
            ]), 0)
            cmds0 = [json.loads(l)["cmd"] for l in log_p.read_text().splitlines()]
            self.assertIn("GENERATE", cmds0)
            self.assertNotIn("GENERATE_BATCH", cmds0)
            self.assertIn("RESET", cmds0)

            # 2. Verify Arm 2 commits 1360-B OMCM0002+tape_cid FIRST -> PROMOTE_LANE verifies,
            #    persists task-scoped C11 evidence ledger across rounds, AND selects fail_lane==1
            #    even when GENERATE_BATCH returns lanes in reversed order [7..0]!
            out2 = str(Path(td) / "live_arm2.json")
            self.assertEqual(arena_run.main([
                "--arm", "arm2_omega", "--campaign", "T", "--session-cmd", f"python3 -u {srv} --transactional",
                "--limit-tasks", "1", "--skip-hidden-grade", "--out", out2,
            ]), 0)
            obj2 = json.loads(Path(out2).read_text())
            self.assertEqual(obj2["c11_evidence_so_sha256"], tasks.PINNED_C11_SO_SHA256)
            trow = obj2["tasks"][0]
            self.assertLessEqual(trow["physical_decode_rows"], 4096)
            self.assertGreater(trow["rounds"], 40)
            self.assertEqual(trow["tx_commits"], 1)
            self.assertEqual(len(trow["tx_commit_files"]), 1)
            self.assertTrue(Path(trow["tx_commit_files"][0]).is_file())
            self.assertGreaterEqual(len(trow["task_c11_evidence_ledger"]), 2)
            self.assertGreater(sum(e["n_atoms"] for e in trow["task_c11_evidence_ledger"]), 8)
            self.assertGreater(trow["repulsive_triggers"], 0)
            l0_attempts = [a for a in trow["attempts"] if a["lane"] == 0]
            self.assertEqual(len(l0_attempts), trow["rounds"])
            self.assertTrue(all(not a["parse_ok"] for a in l0_attempts))
            reqs2 = [json.loads(l) for l in log_p.read_text().splitlines()]
            self.assertTrue(any(
                r["cmd"] == "PROMOTE_LANE" and r.get("tx_id") and r.get("tx_dir") and r.get("lane") == 1
                for r in reqs2
            ))
            rep_reqs = [r for r in reqs2 if r["cmd"] == "SET_AGENCY_BANK" and r.get("mode") == "repulsive"]
            self.assertGreater(len(rep_reqs), 0)
            # Reversed lanes [7..0] MUST still deterministically pick fail_lane == 1 (A1 lowest lane)!
            self.assertTrue(all(r["fail_lane"] == 1 and r.get("batch_id") and r.get("capture_rlog_step") is not None for r in rep_reqs))
            self.assertTrue(any(r["cmd"] == "GENERATE_BATCH" and "capture_rlog_step" in r for r in reqs2))

            # 2b. Re-running identical (arm2_omega, T, sort_n8, same seed) MUST NOT wipe Run 1's commit files!
            out2b = str(Path(td) / "live_arm2_rerun.json")
            self.assertEqual(arena_run.main([
                "--arm", "arm2_omega", "--campaign", "T", "--session-cmd", f"python3 -u {srv} --transactional",
                "--limit-tasks", "1", "--skip-hidden-grade", "--out", out2b,
            ]), 0)
            obj2b = json.loads(Path(out2b).read_text())
            self.assertNotEqual(obj2["run_id"], obj2b["run_id"])
            self.assertTrue(Path(trow["tx_commit_files"][0]).is_file(), "Rerun wiped Run 1 durable commit!")
            self.assertTrue(Path(obj2b["tasks"][0]["tx_commit_files"][0]).is_file())

            # 3. Verify ALL Astra R2B + R2C §5 negative wire injections FAIL CLOSED in LiveSessionClient!
            bad_srv = Path(td) / "bad_c_session.py"
            bad_srv.write_text(
                "import json, sys\n"
                "mode = sys.argv[1]; calls = 0\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line); cmd = req['cmd']\n"
                "    if cmd == 'STATS':\n"
                "        calls += 1\n"
                "        if mode == 'missing_flags':\n"
                "            resp = {'ok': True, 'cmd': 'STATS', 'pos': 0, 'ctx_cap': 12288}\n"
                "        elif mode == 'init_neg_use':\n"
                "            resp = {'ok': True, 'cmd': 'STATS', 'pos': 0, 'ctx_cap': 12288, 'fold_global_kv': True,\n"
                "                    'transactional_mode': False, 'physical_decode_rows': 0, 'meter_decode': 0,\n"
                "                    'useful_tokens': -1, 'padding_rows': 1}\n"
                "        elif mode == 'final_missing_flags' and calls > 1:\n"
                "            resp = {'ok': True, 'cmd': 'STATS', 'pos': 0, 'ctx_cap': 12288,\n"
                "                    'physical_decode_rows': 0, 'meter_decode': 0, 'useful_tokens': 0, 'padding_rows': 0}\n"
                "        elif mode == 'final_bad_fold' and calls > 1:\n"
                "            resp = {'ok': True, 'cmd': 'STATS', 'pos': 0, 'ctx_cap': 12288, 'fold_global_kv': False,\n"
                "                    'transactional_mode': 1, 'physical_decode_rows': 0, 'meter_decode': 0,\n"
                "                    'useful_tokens': 0, 'padding_rows': 0}\n"
                "        else:\n"
                "            bad_m = (mode == 'neg_meter' and calls > 1)\n"
                "            bad_u = (mode == 'neg_use' and calls > 1)\n"
                "            resp = {'ok': True, 'cmd': 'STATS', 'pos': 0, 'ctx_cap': 12288,\n"
                "                    'fold_global_kv': True, 'transactional_mode': False,\n"
                "                    'physical_decode_rows': -1 if bad_m else 0, 'meter_decode': -1 if bad_m else 0,\n"
                "                    'useful_tokens': -1 if bad_u else 0, 'padding_rows': 0}\n"
                "    elif cmd == 'PREFILL':\n"
                "        resp = {'ok': True, 'cmd': 'PREFILL', 'tokens': 16, 'pos': 16, 'next_token': 5}\n"
                "    elif cmd == 'GENERATE':\n"
                "        if mode == 'serial_bool_toks':\n"
                "            resp = {'ok': True, 'cmd': 'GENERATE', 'answer_text': 'DELETE 0 0\\nEND', 'tokens_generated': True,\n"
                "                    'finish': 'stop_seq', 'ids': [1], 'pos': 17, 'next_token': 5}\n"
                "        else:\n"
                "            resp = {'ok': True, 'cmd': 'GENERATE', 'answer_text': '', 'tokens_generated': 0,\n"
                "                    'finish': 'budget_exhausted', 'ids': [], 'pos': 16, 'next_token': 5}\n"
                "    elif cmd == 'GENERATE_BATCH':\n"
                "        B = req['B']\n"
                "        use_tot = 2 * B\n"
                "        if mode == 'dup_lane':\n"
                "            lanes = [{'lane': 0, 'accepted_length': 2, 'finish': 'stop_seq', 'text': 'DELETE 0 0\\nEND', 'ids': [1,2], 'next_token': 3} for _ in range(B)]\n"
                "        elif mode == 'bool_nxt':\n"
                "            lanes = [{'lane': l, 'accepted_length': 2, 'finish': 'stop_seq', 'text': 'DELETE 0 0\\nEND', 'ids': [1,2], 'next_token': True} for l in range(B)]\n"
                "        elif mode == 'acc_gt_steps':\n"
                "            lanes = [{'lane': l, 'accepted_length': 3, 'finish': 'stop_seq', 'text': 'DELETE 0 0\\nEND', 'ids': [1,2,3], 'next_token': 3} for l in range(B)]\n"
                "        elif mode == 'bad_use_sum':\n"
                "            lanes = [{'lane': l, 'accepted_length': 1, 'finish': 'stop_seq', 'text': 'DELETE 0 0\\nEND', 'ids': [1], 'next_token': 3} for l in range(B)]\n"
                "        else:\n"
                "            lanes = [{'lane': l, 'accepted_length': 2, 'finish': 'stop_seq', 'text': 'DELETE 0 0\\nEND', 'next_token': 3} for l in range(B)]\n"
                "        resp = {'ok': True, 'cmd': 'GENERATE_BATCH', 'batch_id': req['batch_id'], 'B': B, 'D': req['D'],\n"
                "                'steps_executed': 2, 'lanes': lanes, 'physical_decode_rows': 2*B, 'useful_tokens': use_tot, 'padding_rows': 0}\n"
                "    elif cmd == 'PROMOTE_LANE':\n"
                "        if mode == 'unverified_tx':\n"
                "            resp = {'ok': True, 'cmd': 'PROMOTE_LANE', 'batch_id': req['batch_id'], 'lane': req['lane'],\n"
                "                    'accepted_prefix': req['accepted_prefix'], 'pos': 6, 'next_token': 77, 'tx_verified': False}\n"
                "        elif mode == 'wrong_nxt':\n"
                "            resp = {'ok': True, 'cmd': 'PROMOTE_LANE', 'batch_id': req['batch_id'], 'lane': req['lane'],\n"
                "                    'accepted_prefix': req['accepted_prefix'], 'pos': 6, 'next_token': 99, 'tx_verified': True}\n"
                "        else:\n"
                "            resp = {'ok': True, 'cmd': 'PROMOTE_LANE', 'batch_id': req['batch_id'], 'lane': req['lane'], 'accepted_prefix': 0, 'pos': 0}\n"
                "    elif cmd == 'QUIT':\n"
                "        print(json.dumps({'ok': True, 'cmd': 'QUIT'}), flush=True); break\n"
                "    else:\n"
                "        resp = {'ok': True, 'cmd': cmd, 'pos': 0}\n"
                "    print(json.dumps(resp), flush=True)\n",
                encoding="utf-8",
            )
            for init_bad in ("missing_flags", "init_neg_use"):
                with self.assertRaises(RuntimeError):
                    arena_run.LiveSessionClient(f"python3 -u {bad_srv} {init_bad}")
            for bad_mode in ("dup_lane", "missing_ids", "bool_nxt", "acc_gt_steps", "bad_use_sum"):
                cli = arena_run.LiveSessionClient(f"python3 -u {bad_srv} {bad_mode}")
                try:
                    with self.assertRaises(RuntimeError):
                        cli.generate_batch("b1", 4, 8, [0.7] * 4, 1)
                finally:
                    cli.close()
            for bad_pmode in ("bad_promote", "unverified_tx", "wrong_nxt"):
                cli = arena_run.LiveSessionClient(f"python3 -u {bad_srv} {bad_pmode}")
                try:
                    with self.assertRaises(RuntimeError):
                        cli.promote_lane("b1", 0, 6, tx_id="abc", tx_dir="/tmp", tx_epoch=2, expected_next_token=77)
                finally:
                    cli.close()
            for bad_stat in ("neg_meter", "neg_use", "final_missing_flags", "final_bad_fold", "serial_bool_toks"):
                with self.assertRaises(RuntimeError):
                    arena_run.main([
                        "--arm", "arm0_flat", "--campaign", "T", "--session-cmd", f"python3 -u {bad_srv} {bad_stat}",
                        "--limit-tasks", "1", "--skip-hidden-grade", "--out", str(Path(td) / f"{bad_stat}.json"),
                    ])

            # 4. Astra R2D P0.5 reproducer: --grade-only MUST reject missing/mismatched c11_evidence_so_sha256!
            tampered = dict(obj2)
            del tampered["c11_evidence_so_sha256"]
            tampered_p = Path(td) / "missing_so_pin.json"
            tampered_p.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                arena_run.main([
                    "--arm", "arm2_omega", "--grade-only", str(tampered_p),
                    "--out", str(Path(td) / "graded_should_fail.json"),
                ])

    def test_08_astra_r2c_single_timestamp_deadline_consistency(self) -> None:
        """Astra R2C P0.6 exact reproducer: 23.999s solve followed by 24.001s bookkeeping NEVER yields first_solve=None."""
        t0 = tasks.build_frozen_tasks()[0]
        bhex = tasks.encode_network_hex(tasks.batcher_reference_network(t0))

        class _WinningMock(arena_run.MockSessionClient):
            def _synth_proposal(self, lane: int, seed: int, max_d: int):
                if lane == 1:
                    return f"FULL {bhex}\nEND", "stop_seq", "\nEND", 6, [10, 11, 12, 13, 14, 15]
                return "DELETE 0 15\nEND", "stop_seq", "\nEND", 6, [20, 21, 22, 23, 24, 25]

        for arm_name in ("arm1_bon", "arm2_omega"):
            # Monotonic sequence: t_start=0.0, loop check=0.1, ver0=0.2, ver1=0.3, tx0=0.4,
            # commit_elapsed=23.999 (<= 24.0!), tx_end=24.001 (> 24.0!), next loop check=24.002 -> break!
            ticks = iter([0.0, 0.1, 0.2, 0.3, 0.4, 23.999, 24.001, 24.002, 24.003, 24.004])
            with mock.patch.object(arena_run.time, "monotonic", side_effect=lambda: next(ticks, 24.005)):
                with arena_run.ThreadPoolExecutor(max_workers=2) as pool:
                    row = arena_run.run_task_arm(
                        _WinningMock(arm_name, transactional=(arm_name == "arm2_omega")),
                        t0, arena_run.ARM_CONFIGS[arm_name], "W", 20261016, pool,
                    )
            self.assertEqual(row["final_cost"], 19, arm_name)
            self.assertEqual(row["first_solve_rows"], 6 * arena_run.ARM_CONFIGS[arm_name].B, arm_name)
            self.assertEqual(row["first_solve_sec"], 23.999, arm_name)
            self.assertGreaterEqual(row["wall_sec"], row["first_solve_sec"], arm_name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
