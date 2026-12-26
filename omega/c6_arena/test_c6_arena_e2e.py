"""End-to-end deterministic CI & calibration suite for C6-ARENA."""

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

    def test_02_edit_grammar_parser_valid_and_fail_closed(self) -> None:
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

        # Fail-closed malformed cases -> EXEC_ERROR
        for bad in (
            "",
            "DELETE 0 1",                       # missing END
            "DELETE 5 2\nEND",                  # inverted bounds
            "INSERT 0 32\nEND",                 # i >= j wire order violation
            "INSERT 0 09\nEND",                 # wire 9 out of range for width 8
            "EXEC rm -rf /\nEND",               # unknown op
            "\n".join(["DELETE 0 0"] * 9) + "\nEND",  # > 8 commands
        ):
            self.assertFalse(no.parse_and_apply_proposal(bad, t0.start_network, t0.width).ok, bad)

    def test_03_c11_232b_network_witnesses_and_tamper(self) -> None:
        t0 = tasks.build_frozen_tasks()[0]
        bnet = tasks.batcher_reference_network(t0)
        world_cid = c11br.c11_cid_from_domain("c6_arena.world", b"test_e1")
        st = c11br.C11AuthoritativeEvidenceStore(
            problem_id=t0.canonical_row(), world_cid=world_cid, world_epoch=1
        )
        sp_ok = c11br.C11NetworkGoalSpec.from_comps(
            st.problem_cid, t0.width, t0.rank_mask, t0.target_cost, t0.family_id, bnet
        )
        w232 = st.build_and_ingest_network_witness(sp_ok, c11br.C11CheckerKind.NETWORK_CORRECT, witness_id=0)
        self.assertEqual(len(w232), 232)
        self.assertEqual(w232[168:200], no.verify_network(t0, bnet).cid_bytes)

        # 1-bit tamper MUST fail closed
        bad_w = bytearray(w232)
        bad_w[170] ^= 0x80
        with self.assertRaises(ValueError):
            st.verify_and_ingest_network_witness(sp_ok, c11br.C11CheckerKind.NETWORK_CORRECT, bytes(bad_w))

        # Broken network counterexample accepted; forged counterexample rejected
        broken = bnet[:-1]
        ob = no.verify_network(t0, broken)
        self.assertFalse(ob.ok)
        sp_bad = c11br.C11NetworkGoalSpec.from_comps(
            st.problem_cid, t0.width, t0.rank_mask, t0.target_cost, t0.family_id, broken
        )
        w_cex = st.build_and_ingest_network_witness(
            sp_bad, c11br.C11CheckerKind.NETWORK_COUNTEREXAMPLE, witness_id=1,
            input_mask=ob.failing_input_mask, expected_mask=ob.expected_mask, observed_mask=ob.observed_mask,
        )
        self.assertEqual(len(w_cex), 232)
        with self.assertRaises(ValueError):
            st.build_and_ingest_network_witness(
                sp_bad, c11br.C11CheckerKind.NETWORK_COUNTEREXAMPLE, witness_id=2,
                input_mask=ob.failing_input_mask, expected_mask=ob.expected_mask,
                observed_mask=(ob.observed_mask ^ 1),
            )

    def test_04_hidden_c11_grader_disjoint_nonbinary(self) -> None:
        tlist = tasks.build_frozen_tasks()
        self.assertEqual(len(export_c11.hidden_suite_sha256()), 64)
        # Verify disjointness from binary inputs and C11 gcc-O3 + clang-21 ASan/UBSan grading
        for idx in (0, 7, 15, 19):
            t = tlist[idx]
            vecs = export_c11.build_hidden_vectors(t)
            self.assertGreaterEqual(len(vecs), 4096)
            for v in vecs[:64]:
                self.assertFalse(all(x in (0, 1) for x in v))
            hg = export_c11.grade_candidate_hidden_c11(t, tasks.batcher_reference_network(t))
            self.assertTrue(hg.ok and hg.gcc_o3_ok and hg.clang_asan_ubsan_ok, hg.error)

    def test_05_mock_3arm_mini_canary_and_dev_smoke_e2e(self) -> None:
        with tempfile.TemporaryDirectory(dir="/tmp/minsky-omega-build/c6-arena") as td:
            # 1. --mini-canary 3-task diagnostic (sort_n8, median_n9, extrema_n10)
            outs = {}
            for arm in ("arm0_flat", "arm1_bon", "arm2_omega", "a2_b4"):
                p = str(Path(td) / f"{arm}.json")
                rc = arena_run.main([
                    "--arm", arm, "--campaign", "T", "--mock-session",
                    "--mini-canary", "--run-hidden-grade", "--out", p,
                ])
                self.assertEqual(rc, 0)
                obj = json.loads(Path(p).read_text(encoding="utf-8"))
                self.assertTrue(obj["mock_dry_run_only"])
                self.assertTrue(obj["MINI_CANARY_NOT_FINAL_GATE"])
                self.assertEqual(obj["prereg_sha256"], tasks.PREREG_SHA256)
                self.assertEqual(obj["manifest_sha256"], tasks.CANONICAL_MANIFEST_SHA256)
                self.assertEqual([r["task_id"] for r in obj["tasks"]], list(tasks.MINI_CANARY_TASK_IDS))
                for r in obj["tasks"]:
                    self.assertLessEqual(r["physical_decode_rows"], 4096)
                    self.assertFalse(r["public_hidden_disagreement"])
                    self.assertIn("verified_improvements_per_1024_rows", r)
                    self.assertIn("repeated_failure_rate", r)
                    self.assertIn("verify_wall_frac", r)
                    hist = [h["cost"] for h in r["incumbent_history"]]
                    self.assertEqual(hist, sorted(hist, reverse=True))
                outs[arm] = obj
            md_p = Path(td) / "canary_summary.md"
            rc_j = judge.main([
                "--arm0", str(Path(td) / "arm0_flat.json"),
                "--arm1", str(Path(td) / "arm1_bon.json"),
                "--arm2", str(Path(td) / "arm2_omega.json"),
                "--out", str(Path(td) / "judge.json"),
                "--md-out", str(md_p),
            ])
            self.assertEqual(rc_j, 0)
            jres = json.loads((Path(td) / "judge.json").read_text(encoding="utf-8"))
            self.assertTrue(jres["MINI_CANARY_NOT_FINAL_GATE"])
            self.assertEqual(jres["verdict"], "MINI_CANARY_DIAGNOSTIC")
            self.assertIn("## SUMMARY", md_p.read_text(encoding="utf-8"))

            # 2. Disjoint dev-smoke n in {6,7}
            dev_p = str(Path(td) / "dev_smoke.json")
            self.assertEqual(
                arena_run.main(["--arm", "arm2_omega", "--campaign", "T", "--mock-session", "--dev-smoke", "--out", dev_p]),
                0,
            )
            dobj = json.loads(Path(dev_p).read_text(encoding="utf-8"))
            self.assertTrue(dobj["DEV_SMOKE_ONLY"])
            self.assertEqual({r["width"] for r in dobj["tasks"]}, {6, 7})

    def test_07_live_jsonl_session_protocol_pipe(self) -> None:
        """Exercises real LiveSessionClient over stdin/stdout JSONL (Astra §11.2 commands)."""
        with tempfile.TemporaryDirectory(dir="/tmp/minsky-omega-build/c6-arena") as td:
            srv = Path(td) / "fake_g4_session.py"
            srv.write_text(
                "import json, sys\n"
                "seen = []\n"
                "for line in sys.stdin:\n"
                "    req = json.loads(line)\n"
                "    cmd = req['cmd']\n"
                "    seen.append(cmd)\n"
                "    if cmd == 'PREFILL':\n"
                "        resp = {'ok': True, 'n_tokens': 64}\n"
                "    elif cmd == 'SET_AGENCY_BANK':\n"
                "        resp = {'ok': True, 'B': req['B'], 'alpha': req['alpha']}\n"
                "    elif cmd == 'GENERATE_BATCH':\n"
                "        # Lane 0 tests stripped '\\nEND' with finish_reason='stop'; Lane 1 tests truncated 'length' -> EXEC_ERROR\n"
                "        lanes = [{'lane': 0, 'text': 'DELETE 0 1', 'accepted_length': 12, 'finish_reason': 'stop'},\n"
                "                 {'lane': 1, 'text': 'DELETE 0 1', 'accepted_length': 128, 'finish_reason': 'length'}]\n"
                "        lanes += [{'lane': i, 'text': 'DELETE 0 1\\nEND', 'accepted_length': 12, 'finish_reason': 'stop'} for i in range(2, req['B'])]\n"
                "        resp = {'ok': True, 'batch_id': req['batch_id'], 'lanes': lanes}\n"
                "    elif cmd in ('PROMOTE_LANE', 'ABORT_BATCH'):\n"
                "        resp = {'ok': True}\n"
                "    elif cmd == 'QUIT':\n"
                "        print(json.dumps({'ok': True}), flush=True); break\n"
                "    else:\n"
                "        resp = {'error': f'unknown {cmd}'}\n"
                "    print(json.dumps(resp), flush=True)\n",
                encoding="utf-8",
            )
            out_p = str(Path(td) / "live_pipe.json")
            rc = arena_run.main([
                "--arm", "arm2_omega", "--campaign", "T",
                "--session-cmd", f"python3 -u {srv}",
                "--limit-tasks", "1", "--out", out_p,
            ])
            self.assertEqual(rc, 0)
            obj = json.loads(Path(out_p).read_text(encoding="utf-8"))
            self.assertFalse(obj["mock_dry_run_only"])
            self.assertEqual(obj["tasks"][0]["physical_decode_rows"], 4096)
            self.assertEqual(obj["tasks"][0]["rounds"], 4)
            self.assertGreater(obj["tasks"][0]["witnesses_232b_accepted"], 0)

    def test_06_judge_calibration_and_mcnemar_exact(self) -> None:
        # Exact Astra §18.6 McNemar table check: 7 wins / 0 losses -> 0.0078125; 6/0 -> 0.015625
        p1_7, _ = judge.exact_mcnemar(7, 0)
        p1_6, _ = judge.exact_mcnemar(6, 0)
        self.assertAlmostEqual(p1_7, 0.0078125, places=9)
        self.assertAlmostEqual(p1_6, 0.015625, places=9)

        tlist = tasks.build_frozen_tasks()

        def _mk_arm(name: str, solved_cnt: int, gain: float, rows_to_solve: int, bad_hid: bool = False):
            rows = []
            for i, t in enumerate(tlist):
                sol = i < solved_cnt
                rows.append({
                    "task_id": t.task_id, "width": t.width, "family": t.family,
                    "solved": sol, "gain": gain if sol else 0.0,
                    "final_cost": t.target_cost if sol else t.start_cost,
                    "public_ok": True, "public_hidden_disagreement": bad_hid and (i == 0),
                    "physical_decode_rows": 4096, "wall_sec": 10.0,
                    "first_solve_rows": rows_to_solve if sol else None,
                    "first_solve_sec": 5.0 if sol else None,
                })
            return {
                "arm": name, "campaign": "T", "manifest_sha256": tasks.CANONICAL_MANIFEST_SHA256,
                "mock_dry_run_only": True, "tasks": rows,
            }

        # Synthetic PASS_POWER (Arm 2 wins 16/20 vs 8/20 controls)
        v_pow = judge.evaluate_campaign(_mk_arm("a0", 8, 0.15, 2048), _mk_arm("a1", 8, 0.15, 2048), _mk_arm("a2", 16, 0.30, 1024))
        self.assertEqual(v_pow["verdict"], "PASS_POWER")

        # Synthetic PASS_SEARCH_EFFICIENCY (tied solves, Arm 2 uses 2x fewer censored rows!)
        v_eff = judge.evaluate_campaign(_mk_arm("a0", 12, 0.25, 3072), _mk_arm("a1", 12, 0.25, 3072), _mk_arm("a2", 12, 0.25, 1024))
        self.assertEqual(v_eff["verdict"], "PASS_SEARCH_EFFICIENCY")

        # Synthetic KILL_POLICY (Arm 2 loses badly)
        v_kill = judge.evaluate_campaign(_mk_arm("a0", 14, 0.30, 1024), _mk_arm("a1", 14, 0.30, 1024), _mk_arm("a2", 4, 0.05, 3072))
        self.assertEqual(v_kill["verdict"], "KILL_POLICY")

        # Synthetic INVALID (public-vs-hidden disagreement)
        v_inv = judge.evaluate_campaign(_mk_arm("a0", 8, 0.15, 2048), _mk_arm("a1", 8, 0.15, 2048), _mk_arm("a2", 16, 0.30, 1024, bad_hid=True))
        self.assertEqual(v_inv["verdict"], "INVALID")


if __name__ == "__main__":
    unittest.main(verbosity=2)
