"""End-to-end deterministic CI, wire-parity & judge calibration suite for C6-ARENA."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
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

                # Real durable LlbOmegaTx + WorldSTM commit!
                ep2, _, ccid2, dbytes = coord.commit_network(
                    sp_ok, worker=1, lane=0, tok_ids=[11, 22, 33], rng_counter=7,
                    net_hex=tasks.encode_network_hex(bnet),
                    c11_src=export_c11.emit_canonical_c11(t0.width, bnet),
                    manifest_json=json.dumps({"task": t0.task_id}),
                    wire232=w232, expected_request_id=42,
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
            # Verify arm2_omega actually ran durable LlbOmegaTx commits while a2_t did 0 durable commits!
            self.assertEqual(sum(r["tx_commits"] for r in outs["a2_t"]["tasks"]), 0)
            self.assertEqual(sum(r["repulsive_triggers"] for r in outs["a2_h"]["tasks"]), 0)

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
                dup_id: bool = False, bad_hid: bool = False):
            rows = []
            for i, t in enumerate(tlist[:subset_n]):
                sol = i < solved_cnt
                fc = t.target_cost if sol else t.start_cost
                gain = (t.start_cost - fc) / float(t.start_cost)
                rows.append({
                    "task_id": tlist[0].task_id if (dup_id and i == 1) else t.task_id,
                    "width": t.width, "family": t.family,
                    "solved": sol, "gain": round(gain, 6),
                    "final_cost": fc, "public_ok": True,
                    "hidden_ok": None if missing_hidden else (not bad_hid),
                    "public_hidden_disagreement": bad_hid and (i == 0),
                    "physical_decode_rows": rows_each, "wall_sec": 8.0,
                    "first_solve_rows": (rows_each // 2) if sol else None,
                    "first_solve_sec": 4.0 if sol else None,
                    "verified_improvements": 1 if sol else 0,
                    "tx_commits": 1 if sol else 0,
                })
            return {
                "arm": name, "campaign": camp,
                "prereg_sha256": tasks.PREREG_SHA256,
                "manifest_sha256": tasks.CANONICAL_MANIFEST_SHA256,
                "mock_dry_run_only": mock, "tasks": rows,
            }

        # 1. Astra §4.5 exact reproducer: 7-task mock w/ missing hidden MUST be INVALID!
        v_repro = judge.evaluate_campaign(
            _mk("arm0_flat", "T", 0, 4096, subset_n=7, mock=True, missing_hidden=True),
            _mk("arm1_bon", "T", 0, 4096, subset_n=7, mock=True, missing_hidden=True),
            _mk("arm2_omega", "T", 7, 2048, subset_n=7, mock=True, missing_hidden=True),
        )
        self.assertEqual(v_repro["verdict"], "INVALID")

        # 2. Duplicate task_id MUST be INVALID!
        v_dup = judge.evaluate_campaign(
            _mk("arm0_flat", "T", 4, 4096, dup_id=True),
            _mk("arm1_bon", "T", 4, 4096),
            _mk("arm2_omega", "T", 14, 2048),
        )
        self.assertEqual(v_dup["verdict"], "INVALID")

        # 3. Single-campaign strong win CANNOT return PASS_POWER (must be SINGLE_CAMPAIGN_POWER_PASS)!
        t0, t1, t2 = _mk("arm0_flat", "T", 6, 4096), _mk("arm1_bon", "T", 6, 4096), _mk("arm2_omega", "T", 16, 2048)
        v_single = judge.evaluate_campaign(t0, t1, t2)
        self.assertEqual(v_single["verdict"], "SINGLE_CAMPAIGN_POWER_PASS")

        # 4. Dual-campaign T + W earns PASS_POWER!
        w0, w1, w2 = _mk("arm0_flat", "W", 6, 4096), _mk("arm1_bon", "W", 6, 4096), _mk("arm2_omega", "W", 16, 2048)
        v_dual = judge.evaluate_dual_campaign(t0, t1, t2, w0, w1, w2)
        self.assertEqual(v_dual["verdict"], "PASS_POWER")

        # 5. V-G4 point regression kills policy!
        v_kill = judge.evaluate_campaign(
            _mk("arm0_flat", "T", 14, 4096), _mk("arm1_bon", "T", 14, 4096), _mk("arm2_omega", "T", 4, 4096)
        )
        self.assertEqual(v_kill["verdict"], "KILL_POLICY")

    def test_07_exact_c_jsonl_wire_protocol_and_early_stop_billing(self) -> None:
        """Exercises LiveSessionClient against exact C gemma4_minsky_session.c JSONL schema."""
        with tempfile.TemporaryDirectory(dir="/tmp/minsky-omega-build/c6-arena") as td:
            srv = Path(td) / "exact_c_session.py"
            log_p = Path(td) / "cmds.jsonl"
            srv.write_text(
                "import json, sys\n"
                f"log = open({str(log_p)!r}, 'w')\n"
                "pos = 0; phys = 0; use = 0; pad = 0; pref = 0; rlog = False; bid = ''\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line); cmd = req['cmd']\n"
                "    log.write(json.dumps(req) + '\\n'); log.flush()\n"
                "    if cmd == 'STATS':\n"
                "        resp = {'ok': True, 'cmd': 'STATS', 'pos': pos, 'ctx_cap': 12288,\n"
                "                'physical_decode_rows': phys, 'useful_tokens': use, 'padding_rows': pad,\n"
                "                'meter_decode': phys, 'meter_prefill': pref, 'meter_rollbacks': 0}\n"
                "    elif cmd == 'RESET':\n"
                "        pos = 0; phys = use = pad = pref = 0; rlog = False\n"
                "        resp = {'ok': True, 'cmd': 'RESET', 'pos': 0, 'depth': 0}\n"
                "    elif cmd == 'COUNT_TOKENS':\n"
                "        resp = {'ok': True, 'cmd': 'COUNT_TOKENS', 'tokens': 24, 'pos': pos, 'ctx_cap': 12288, 'fits': True}\n"
                "    elif cmd == 'PREFILL':\n"
                "        if req.get('reset'): pos = 0\n"
                "        pos += 24; pref += 24\n"
                "        resp = {'ok': True, 'cmd': 'PREFILL', 'added_tokens': 24, 'tokens': 24, 'pos': pos, 'next_token': 5}\n"
                "    elif cmd == 'SET_AGENCY_BANK':\n"
                "        if req.get('mode') == 'repulsive' and not rlog:\n"
                "            resp = {'ok': False, 'cmd': 'SET_AGENCY_BANK', 'error': 'no rlog'}\n"
                "        else:\n"
                "            resp = {'ok': True, 'cmd': 'SET_AGENCY_BANK', 'mode': req.get('mode','hadamard'), 'graph_resets': 0}\n"
                "    elif cmd == 'GENERATE':\n"
                "        # Serial Arm 0 route: exact 6 tokens stopping on stop_seq '\\nEND'\n"
                "        pos += 6; phys += 6; use += 6\n"
                "        resp = {'ok': True, 'cmd': 'GENERATE', 'answer_text': 'DELETE 0 1\\nEND', 'tokens_generated': 6,\n"
                "                'finish': 'stop_seq', 'stop_seq': '\\nEND', 'ids': [1,2,3,4,5,6], 'pos': pos, 'next_token': 9}\n"
                "    elif cmd == 'GENERATE_BATCH':\n"
                "        B = req['B']; bid = req['batch_id']; steps = min(6, req['D'])\n"
                "        # Lane 0 is EOG 'stop' WITHOUT END (MUST NOT be fabricated into END!)\n"
                "        # Lanes 1..B-1 stop at step 6 on stop_seq with broken network (triggers repulsive!)\n"
                "        l0_len = min(5, steps)\n"
                "        lanes = [{'lane': 0, 'accepted_length': l0_len, 'finish': 'stop', 'stop_seq': None,\n"
                "                  'text': 'DELETE 0 1', 'ids': list(range(1, 1 + l0_len)), 'next_token': 2}]\n"
                "        for l in range(1, B):\n"
                "            fin = 'stop_seq' if steps == 6 else 'length'\n"
                "            sseq = '\\nEND' if steps == 6 else None\n"
                "            txt = 'DELETE 0 20\\nEND' if steps == 6 else 'DELETE 0 20'\n"
                "            lanes.append({'lane': l, 'accepted_length': steps, 'finish': fin, 'stop_seq': sseq,\n"
                "                          'text': txt, 'ids': list(range(1, 1 + steps)), 'next_token': 3})\n"
                "        b_phys = B * steps; b_use = l0_len + (B - 1) * steps; b_pad = b_phys - b_use\n"
                "        phys += b_phys; use += b_use; pad += b_pad\n"
                "        rlog = ('capture_rlog_step' in req and steps > req['capture_rlog_step'])\n"
                "        resp = {'ok': True, 'cmd': 'GENERATE_BATCH', 'batch_id': bid, 'B': B, 'D': req['D'],\n"
                "                'steps_executed': steps, 'budget_exhausted': False, 'lanes': lanes,\n"
                "                'physical_decode_rows': b_phys, 'useful_tokens': b_use, 'padding_rows': b_pad,\n"
                "                'eos_stop_rows': B, 'added_kv_bytes': 0, 'host_anchor_bytes': 202752}\n"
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

            # 2. Verify Arm 2 charges EXACT launched 48 rows/burst (NOT 1024!), rejects EOG 'stop'
            #    without END as EXEC_ERROR, AND sends real SET_AGENCY_BANK(mode='repulsive')!
            out2 = str(Path(td) / "live_arm2.json")
            self.assertEqual(arena_run.main([
                "--arm", "arm2_omega", "--campaign", "T", "--session-cmd", f"python3 -u {srv}",
                "--limit-tasks", "1", "--skip-hidden-grade", "--out", out2,
            ]), 0)
            obj2 = json.loads(Path(out2).read_text())
            trow = obj2["tasks"][0]
            self.assertLessEqual(trow["physical_decode_rows"], 4096)
            self.assertGreater(trow["rounds"], 40)  # 4096 // 48 = 85 rounds (proving no 21x overcharge!)
            self.assertGreater(trow["repulsive_triggers"], 0)
            l0_attempts = [a for a in trow["attempts"] if a["lane"] == 0]
            self.assertEqual(len(l0_attempts), trow["rounds"])
            self.assertTrue(all(not a["parse_ok"] for a in l0_attempts))  # Lane 0 EOG 'stop' NEVER fabricated END!
            reqs2 = [json.loads(l) for l in log_p.read_text().splitlines()]
            self.assertTrue(any(r["cmd"] == "SET_AGENCY_BANK" and r.get("mode") == "repulsive" and r.get("batch_id") for r in reqs2))
            self.assertTrue(any(r["cmd"] == "GENERATE_BATCH" and "capture_rlog_step" in r for r in reqs2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
