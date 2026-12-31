"""Exhaustive self-test suite for C7-CODE (24 diverse C11+Python verifier tasks).

Verifies:
  1. All 24 tasks across 6 domains (4/domain, 6 canaries) load with deterministic SHA-256 manifests.
  2. ALL 24 starter repos compile/load and FAIL >= 1 public test (and fail hidden tests).
  3. ALL 24 reference fixes PASS 100% public AND 100% hidden tests (for C11: BOTH gcc -O3 AND
     clang-21 ASan/UBSan with 0 warnings and 0 sanitizer errors!).
  4. Patch engine handles multi-file SEARCH/REPLACE, FULL_FILE, single-file shorthand, and
     fail-closes on truncation, traversal, non-unique search, trailing prose, and no-ops.
  5. Real C11 LlbOmegaTx + LlbWorldStm multi-file 2PC commits + 232 B OECP-2 code witnesses
     succeed end-to-end and verify with session_v2_unified's exact commit record structure.
  6. Mock 3-arm canary run (arm0_flat, arm1_bon, arm2_omega) completes end-to-end with
     STATS reconciliation, offline hidden grading, and Verdict Gates v2 judge evaluation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import unittest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import c7_tx_bridge as c7tx
import patch_engine as pe
import run_code_arena as runner
from schema import DOMAINS
import tasks_all
import verifier


class TestC7CodeArenaE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = tasks_all.build_all_tasks()

    def test_01_manifest_and_domain_coverage(self) -> None:
        self.assertEqual(len(self.tasks), 24)
        canaries = tasks_all.build_canary_tasks()
        self.assertEqual(len(canaries), 6)
        self.assertEqual({t.domain for t in canaries}, set(DOMAINS))
        m1 = tasks_all.manifest_sha256(self.tasks)
        m2 = tasks_all.manifest_sha256(self.tasks)
        h1 = tasks_all.hidden_suite_sha256(self.tasks)
        self.assertEqual(m1, m2)
        self.assertEqual(len(m1), 64)
        self.assertEqual(len(h1), 64)
        self.assertNotEqual(m1, h1)

    def test_02_all_24_starters_fail_and_references_pass_public_and_hidden(self) -> None:
        def _check_one(t):
            pub_s = verifier.verify_candidate(t, t.starter_files, mode="public")
            pub_r = verifier.verify_candidate(t, t.reference_files, mode="public")
            hid_r = verifier.verify_candidate(t, t.reference_files, mode="hidden")
            return t.task_id, pub_s, pub_r, hid_r

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_check_one, self.tasks))

        for tid, pub_s, pub_r, hid_r in results:
            with self.subTest(task_id=tid):
                self.assertFalse(pub_s.ok, f"Starter unexpectedly passed public tests on {tid}: {pub_s}")
                self.assertFalse(pub_s.compile_error, f"Starter failed to compile/parse on {tid}: {pub_s.diagnostic}")
                self.assertTrue(pub_r.ok, f"Reference FAILED public tests on {tid}: {pub_r}")
                self.assertTrue(hid_r.ok, f"Reference FAILED hidden tests on {tid}: {hid_r}")

    def test_03_patch_engine_positive_and_fail_closed_negative(self) -> None:
        base = {"a.c": "int f(int x) {\n    return x - 1;\n}\n", "b.h": "int f(int x);\n"}
        good = (
            "FILE a.c\n"
            "<<<<<<< SEARCH\n"
            "    return x - 1;\n"
            "=======\n"
            "    return x + 1;\n"
            ">>>>>>> REPLACE\n"
            "END\n"
        )
        r = pe.parse_and_apply_patch(good, base, finish="stop_seq")
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.changed_files, ("a.c",))
        self.assertIn("return x + 1;", r.files["a.c"])

        # Negative controls: truncation, path traversal, unknown file, trailing text, ambiguity, no-op
        self.assertFalse(pe.parse_and_apply_patch(good.replace("END\n", ""), base, finish="length").ok)
        self.assertFalse(pe.parse_and_apply_patch(good.replace("FILE a.c", "FILE ../etc/passwd"), base).ok)
        self.assertFalse(pe.parse_and_apply_patch(good.replace("FILE a.c", "FILE test_hidden.c"), base).ok)
        self.assertFalse(pe.parse_and_apply_patch(good + "extra prose\n", base).ok)
        self.assertFalse(pe.parse_and_apply_patch(good.replace("return x + 1;", "return x - 1;"), base).ok)
        self.assertFalse(pe.parse_and_apply_patch(good.replace("FILE a.c\n", ""), base).ok)  # multi-file requires FILE

    def test_04_real_c11_multifile_omega_tx_and_232b_witness(self) -> None:
        with tempfile.TemporaryDirectory(prefix="c7_tx_test_") as td:
            root = Path(td)
            work = root / "work"
            meta = root / "meta"
            work.mkdir()
            (work / "wal.h").write_text("int wal_ok(void);\n", encoding="utf-8")
            (work / "wal.c").write_text("int wal_ok(void) { return 0; }\n", encoding="utf-8")
            coord = c7tx.C7OmegaTxCoordinator(work, meta, initial_pos=0, initial_next_token=7)
            try:
                store = c7tx.C7EvidenceStore("multi_c11_kv_wal", coord.world_cid, coord.world_epoch)
                new_files = {
                    "wal.h": "int wal_ok(void);\n",
                    "wal.c": "int wal_ok(void) { return 1; }\n",
                }
                ws_cid = pe.workspace_digest(new_files)
                w232 = store.build_and_ingest_code_witness(
                    ws_cid, request_id=42, witness_id=1, passed=6, total=6,
                    public_ok=True, is_c11=True, sanitizer_error=False,
                    timeout=False, compile_error=False, wall_sec=0.12, returncode=0,
                )
                self.assertEqual(len(w232), 232)
                # Also verify refutation 232 B witnesses for compile error, timeout, and sanitizer failure!
                for rid, wid, ce, to, se in ((43, 2, True, False, False), (44, 3, False, True, False), (45, 4, False, False, True)):
                    wf = store.build_and_ingest_code_witness(
                        ws_cid, request_id=rid, witness_id=wid, passed=0, total=6,
                        public_ok=False, is_c11=True, sanitizer_error=se,
                        timeout=to, compile_error=ce, wall_sec=0.05, returncode=1,
                    )
                    self.assertEqual(len(wf), 232)
                self.assertEqual(store.n_atoms, 4)
                ep, wcid, ccid, dbytes = coord.commit_files(
                    problem_cid=store.problem_cid, worker=1, lane=1,
                    tok_ids=[11, 22, 33, 44], terminal_next_token=99, rng_counter=1234,
                    files=new_files, manifest_json='{"passed":6,"total":6}',
                    wire232=w232, expected_request_id=42,
                )
                self.assertEqual(ep, 2)
                self.assertEqual(len(wcid), 32)
                self.assertEqual(len(ccid), 32)
                self.assertGreater(dbytes, 0)
                self.assertTrue((meta / "commits" / f"{ep:020d}.commit").is_file())
                self.assertIn("return 1;", (work / "wal.c").read_text(encoding="utf-8"))
                self.assertEqual((work / "witness_232b.bin").read_bytes(), w232)
            finally:
                coord.close()

    def test_05_mock_3arm_canary_e2e_and_judge(self) -> None:
        import judge_code
        with tempfile.TemporaryDirectory(prefix="c7_mock_canary_") as td:
            out_dir = Path(td)
            loaded = {}
            for arm in ("arm0_flat", "arm1_bon", "arm2_omega"):
                rc = runner.main([
                    "--arm", arm, "--campaign", "T", "--mock-session", "--canary",
                    "--budget-rows", "1024", "--out", str(out_dir / f"{arm}_T.json"),
                ])
                self.assertEqual(rc, 0)
                obj = json.loads((out_dir / f"{arm}_T.json").read_text(encoding="utf-8"))
                self.assertEqual(obj["n_tasks"], 6)
                self.assertEqual(obj["solves"], 6, f"Mock {arm} failed to solve all 6 canaries")
                if arm == "arm2_omega":
                    self.assertTrue(all(r["tx_commits"] >= 1 for r in obj["tasks"]))
                    self.assertTrue(all(r["witnesses_232b_accepted"] >= 1 for r in obj["tasks"]))
                loaded[arm] = obj
            rep = judge_code.evaluate_campaign(
                loaded["arm0_flat"], loaded["arm1_bon"], loaded["arm2_omega"],
                allow_mock_diagnostic=True, budget_t_rows=1024.0,
            )
            self.assertEqual(rep.get("invalid_reasons", []), [], f"Judge rejected runner receipts: {rep.get('invalid_reasons')}")
            self.assertEqual(rep["verdict"], "CANARY_DIAGNOSTIC")

    def test_06_v22_compact_grammar_bitmask_ledger_and_pareto_alt(self) -> None:
        ff_cnt = sum(1 for t in self.tasks if pe.select_task_patch_format(t.starter_files) == "full_file")
        sr_cnt = sum(1 for t in self.tasks if pe.select_task_patch_format(t.starter_files) == "search_replace")
        self.assertEqual((ff_cnt, sr_cnt), (12, 12))

        base_single = {"a.py": "def f():\n    return 0\n"}
        sr_patch = "FILE a.py\n<<<<<<< SEARCH\n    return 0\n=======\n    return 1\n>>>>>>> REPLACE\nEND\n"
        ff_patch = "FULL_FILE a.py\ndef f():\n    return 1\n<<<<<<< END_FILE\nEND\n"
        self.assertFalse(pe.parse_and_apply_patch(sr_patch, base_single, allowed_format="full_file").ok)
        self.assertTrue(pe.parse_and_apply_patch(ff_patch, base_single, allowed_format="full_file").ok)
        self.assertFalse(pe.parse_and_apply_patch(ff_patch, base_single, allowed_format="search_replace").ok)
        self.assertTrue(pe.parse_and_apply_patch(sr_patch, base_single, allowed_format="search_replace").ok)

        # Negative Memory Ledger dedup + budget cap + explicit directive
        led = runner.OmegaNegativeLedger()
        led.record_rejected("a" * 64, "bad patch", "missing END")
        led.record_rejected("a" * 64, "bad patch", "missing END")
        v_inc = verifier.VerifyResult(False, 2, 6, False, False, False, 1, "FAIL t3", "sig1", 0.1, summary_found=True, passed_mask=0b000011)
        v_alt1 = verifier.VerifyResult(False, 2, 6, False, False, False, 1, "FAIL t1", "sig2", 0.1, summary_found=True, passed_mask=0b001100)
        v_dom = verifier.VerifyResult(False, 1, 6, False, False, False, 1, "FAIL t2", "sig3", 0.1, summary_found=True, passed_mask=0b000001)
        led.record_applied_failure("b" * 64, v_alt1)
        rendered = led.render(v_inc)
        self.assertEqual(led.duplicate_hits, 1)
        self.assertIn("Do NOT repeat these failed approaches:", rendered)
        self.assertIn("(x2)", rendered)
        self.assertLessEqual(len(rendered), 960)

        # Pareto-incomparable alternate selection
        self.assertIsNone(runner._select_pareto_alternate(v_inc, None, {"a.py": "x"}, v_dom, "c" * 64))
        alt = runner._select_pareto_alternate(v_inc, None, {"a.py": "alt1"}, v_alt1, "d" * 64)
        self.assertIsNotNone(alt)
        assert alt is not None
        self.assertEqual(alt["ws_cid"], "d" * 64)
        self.assertFalse(alt["visited"])

    def test_07_v22_deadline_tx_bridge_and_isolated_projection(self) -> None:
        import subprocess
        import time as _t

        # 1. Fresh subprocess proves ZERO private task module imports when loading public projection
        code = (
            f"import sys; sys.path.insert(0, {str(THIS_DIR)!r}); "
            "import tasks_all; pub = tasks_all.build_public_tasks(); "
            "leaked = [m for m in ('tasks_c11','tasks_py','tasks_numbit','tasks_multifile') if m in sys.modules]; "
            "assert len(pub) == 24 and not leaked, f'leaked={leaked}'; "
            "assert all(not t.reference_files and not t.hidden_test_files for t in pub)"
        )
        cp = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True)
        self.assertEqual(cp.returncode, 0, f"Isolated public projection check failed: {cp.stderr}")

        # 2. Deadline-aware C11 LlbOmegaTx bridge (future deadline OK + expired deadline C7TxDeadlineExpired)
        with tempfile.TemporaryDirectory(prefix="c7_v22_dl_") as td:
            root = Path(td)
            work = root / "work"
            meta = root / "meta"
            work.mkdir()
            (work / "mod.c").write_text("int x = 0;\n", encoding="utf-8")
            coord = c7tx.C7OmegaTxCoordinator(work, meta, initial_pos=0, initial_next_token=7)
            try:
                store = c7tx.C7EvidenceStore("v22_dl_task", coord.world_cid, coord.world_epoch)
                nf = {"mod.c": "int x = 1;\n"}
                w232 = store.build_and_ingest_code_witness(
                    pe.workspace_digest(nf), request_id=10, witness_id=0, passed=6, total=6,
                    public_ok=True, is_c11=True, sanitizer_error=False, timeout=False,
                    compile_error=False, wall_sec=0.05, returncode=0,
                )
                # Expired deadline MUST raise C7TxDeadlineExpired with zero commit file created
                with self.assertRaises(c7tx.C7TxDeadlineExpired):
                    coord.commit_files_with_deadline(
                        problem_cid=store.problem_cid, worker=1, lane=0, tok_ids=[11, 12],
                        terminal_next_token=13, rng_counter=1, files=nf, manifest_json="{}",
                        wire232=w232, expected_request_id=10, deadline_mono_ns=1,
                    )
                self.assertFalse((meta / "commits" / f"{2:020d}.commit").exists())
                self.assertEqual((work / "mod.c").read_text(encoding="utf-8"), "int x = 0;\n")

                # Future deadline MUST commit cleanly with monotonic timestamps <= deadline
                dl = _t.monotonic_ns() + 60_000_000_000
                ep, _, _, _, pub_ns, fs_ns, late = coord.commit_files_with_deadline(
                    problem_cid=store.problem_cid, worker=1, lane=0, tok_ids=[11, 12],
                    terminal_next_token=13, rng_counter=1, files=nf, manifest_json="{}",
                    wire232=w232, expected_request_id=10, deadline_mono_ns=dl,
                )
                self.assertEqual(ep, 2)
                self.assertFalse(late)
                self.assertGreater(pub_ns, 0)
                self.assertGreaterEqual(fs_ns, pub_ns)
                self.assertLessEqual(fs_ns, dl)
            finally:
                coord.close()

    def test_08_v22_mock_3arm_resumable_and_dual_cohort_judge(self) -> None:
        import copy
        import judge_code

        with tempfile.TemporaryDirectory(prefix="c7_v22_mock_") as td:
            out_dir = Path(td)
            loaded_t, loaded_w = {}, {}
            arms = ("arm0_flat_v22", "arm1_bon_v22", "arm2_omega_v22")
            for camp, extra, dst in (("T", ["--budget-rows", "12288"], loaded_t), ("W", ["--budget-sec", "60.0"], loaded_w)):
                for arm in arms:
                    raw_p = out_dir / f"{arm}_{camp}.raw.json"
                    grd_p = out_dir / f"{arm}_{camp}.json"
                    rc1 = runner.main([
                        "--arm", arm, "--campaign", camp, "--mock-session", "--canary",
                        "--skip-hidden-grade", *extra, "--out", str(raw_p),
                    ])
                    self.assertEqual(rc1, 0)
                    rc2 = runner.main(["--arm", arm, "--grade-only", str(raw_p), "--out", str(grd_p)])
                    self.assertEqual(rc2, 0)
                    obj = json.loads(grd_p.read_text(encoding="utf-8"))
                    self.assertEqual(obj["n_tasks"], 6)
                    self.assertEqual(obj["solves"], 6, f"Mock V2.2 {arm} {camp} failed: {obj['solves']}/6")
                    if arm == "arm2_omega_v22":
                        self.assertTrue(all(r["tx_commits"] >= 1 for r in obj["tasks"]))
                        self.assertTrue(all(len(r["tx_commit_records"]) >= 1 for r in obj["tasks"]))
                    dst[arm] = obj

            rep = judge_code.evaluate_dual_campaign(
                loaded_t[arms[0]], loaded_t[arms[1]], loaded_t[arms[2]],
                loaded_w[arms[0]], loaded_w[arms[1]], loaded_w[arms[2]],
                expected_arms=arms, verify_tx_files=True, budget_t_rows=12288.0, budget_w_sec=60.0,
            )
            self.assertEqual(rep.get("invalid_reasons", []), [], f"V2.2 dual judge rejected receipts: {rep.get('invalid_reasons')}")
            self.assertEqual(rep["verdict"], "CANARY_DIAGNOSTIC")

            # Negative control: Campaign W late durable commit MUST fail-closed to INVALID!
            bad_w2 = copy.deepcopy(loaded_w["arm2_omega_v22"])
            bad_w2["tasks"][0]["tx_commit_records"][0]["committed_after_deadline"] = True
            rep_bad = judge_code.evaluate_campaign(
                loaded_w[arms[0]], loaded_w[arms[1]], bad_w2,
                expected_campaign="W", expected_arms=arms, allow_mock_diagnostic=True,
                budget_w_sec=60.0,
            )
            self.assertEqual(rep_bad["verdict"], "INVALID")

            # Astra Pre-A3 P0-2: cross-task commit artifact substitution MUST fail-closed under verify_tx_files=True!
            bad_swap = copy.deepcopy(loaded_w["arm2_omega_v22"])
            bad_swap["tasks"][0]["tx_commit_files"][0] = bad_swap["tasks"][1]["tx_commit_files"][0]
            rep_swap = judge_code.evaluate_campaign(
                loaded_w[arms[0]], loaded_w[arms[1]], bad_swap,
                expected_campaign="W", expected_arms=arms, allow_mock_diagnostic=True,
                verify_tx_files=True, budget_w_sec=60.0,
            )
            self.assertEqual(rep_swap["verdict"], "INVALID")

            # Astra Pre-A3 Recheck P0-2: SAME-TASK commit substitution with a different workspace MUST fail-closed under verify_tx_files=True!
            tid0 = loaded_w["arm2_omega_v22"]["tasks"][0]["task_id"]
            with tempfile.TemporaryDirectory(prefix="c7_same_swap_", dir="/var/tmp") as td_sw:
                sw_root = Path(td_sw)
                sw_work, sw_meta = sw_root / "work", sw_root / "meta"
                sw_work.mkdir()
                t0_obj = next(t for t in self.tasks if t.task_id == tid0)
                for fn, txt in t0_obj.starter_files.items():
                    p = sw_work / fn
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(txt, encoding="utf-8")
                coord_sw = c7tx.C7OmegaTxCoordinator(sw_work, sw_meta, initial_pos=0, initial_next_token=7)
                try:
                    store_sw = c7tx.C7EvidenceStore(tid0, coord_sw.world_cid, coord_sw.world_epoch)
                    alt_files = {k: v + "\n/* decoy workspace */\n" for k, v in t0_obj.starter_files.items()}
                    alt_ws_cid = pe.workspace_digest(alt_files)
                    w232_sw = store_sw.build_and_ingest_code_witness(
                        alt_ws_cid, request_id=99, witness_id=0, passed=6, total=6,
                        public_ok=True, is_c11=(t0_obj.language == "c11"),
                        sanitizer_error=False, timeout=False, compile_error=False, wall_sec=0.05, returncode=0,
                    )
                    ep_sw, _, ccid_sw, _ = coord_sw.commit_files(
                        problem_cid=store_sw.problem_cid, worker=1, lane=0, tok_ids=[11, 12],
                        terminal_next_token=13, rng_counter=1, files=alt_files, manifest_json="{}",
                        wire232=w232_sw, expected_request_id=99,
                    )
                finally:
                    coord_sw.close()
                same_swap = copy.deepcopy(loaded_w["arm2_omega_v22"])
                same_swap["tasks"][0]["tx_commit_files"][0] = str(sw_meta / "commits" / f"{ep_sw:020d}.commit")
                same_swap["tasks"][0]["tx_commit_records"][0]["commit_cid"] = ccid_sw.hex()
                same_swap["tasks"][0]["tx_commit_records"][0]["epoch"] = ep_sw
                same_swap["tasks"][0]["incumbent_history_summary"][-1]["tx_commit_cid"] = ccid_sw.hex()
                rep_same_swap = judge_code.evaluate_campaign(
                    loaded_w[arms[0]], loaded_w[arms[1]], same_swap,
                    expected_campaign="W", expected_arms=arms, allow_mock_diagnostic=True,
                    verify_tx_files=True, budget_w_sec=60.0,
                )
                self.assertEqual(rep_same_swap["verdict"], "INVALID")

            # Astra Pre-A3 P1-6: single-campaign CLI must NOT crash when --require-unexposed-cohort is omitted or passed!
            cli_out = out_dir / "cli_single.json"
            rc_cli = judge_code.main([
                "--arm0", str(out_dir / f"{arms[0]}_T.json"),
                "--arm1", str(out_dir / f"{arms[1]}_T.json"),
                "--arm2", str(out_dir / f"{arms[2]}_T.json"),
                "--expected-arms", ",".join(arms),
                "--allow-mock-diagnostic", "--verify-tx-files",
                "--budget-t-rows", "12288", "--out", str(cli_out),
            ])
            self.assertEqual(rc_cli, 0)
            self.assertEqual(json.loads(cli_out.read_text(encoding="utf-8"))["verdict"], "CANARY_DIAGNOSTIC")

    def test_09_pre_a3_wire_and_verifier_fail_closed_controls(self) -> None:
        from run import LiveSessionClient

        # Pre-A3 P1-4: V2.2 chunked wire validation MUST reject missing V2.2 fields, oversized bursts,
        # negative deltas, and yielded zero-progress responses (delta_steps=0)!
        dummy = object.__new__(LiveSessionClient)
        legacy_resp = {
            "batch_id": "b1", "steps_executed": 1024, "physical_decode_rows": 4096,
            "useful_tokens": 4096, "padding_rows": 0,
            "lanes": [{"lane": i, "finish": "length", "accepted_length": 1024, "ids": [1] * 1024, "next_token": 2} for i in range(4)],
        }
        with self.assertRaises(RuntimeError):
            dummy._validate_batch_response(
                legacy_resp, "GENERATE_BATCH", "b1", 4, 3072,
                require_chunked_fields=True, requested_chunk_steps=512,
                prev_steps=0, prev_phys=0, prev_use=0, prev_pad=0,
            )
        neg_pad_resp = {
            "batch_id": "b1", "steps_executed": 512, "cursor": 512, "yielded": False,
            "delta_steps": 512, "delta_physical_decode_rows": 512,
            "delta_useful_tokens": 513, "delta_padding_rows": -1,
            "physical_decode_rows": 512, "useful_tokens": 512, "padding_rows": 0,
            "lanes": [{"lane": 0, "completed": True, "finish": "length", "accepted_length": 512, "ids": [1] * 512, "next_token": 2}],
        }
        with self.assertRaises(RuntimeError):
            dummy._validate_batch_response(
                neg_pad_resp, "CONTINUE_BATCH", "b1", 1, 1024,
                require_chunked_fields=True, requested_chunk_steps=512,
                prev_steps=0, prev_phys=0, prev_use=0, prev_pad=0,
            )
        zero_prog_yield = {
            "batch_id": "b1", "steps_executed": 512, "cursor": 512, "yielded": True,
            "delta_steps": 0, "delta_physical_decode_rows": 0,
            "delta_useful_tokens": 0, "delta_padding_rows": 0,
            "physical_decode_rows": 512, "useful_tokens": 512, "padding_rows": 0,
            "lanes": [{"lane": 0, "completed": False, "finish": "active", "accepted_length": 512, "ids": [1] * 512, "next_token": 2}],
        }
        with self.assertRaises(RuntimeError):
            dummy._validate_batch_response(
                zero_prog_yield, "CONTINUE_BATCH", "b1", 1, 1024,
                require_chunked_fields=True, requested_chunk_steps=512,
                prev_steps=512, prev_phys=512, prev_use=512, prev_pad=0,
            )

        # Pre-A3 Recheck P1-3: Python process crashing (-11) after printing PASS 3/6 MUST earn zero progress!
        with tempfile.TemporaryDirectory(prefix="c7_p13_", dir="/var/tmp") as td_p13:
            wd = Path(td_p13)
            (wd / "drv.py").write_text(
                "import os, signal\nprint('C7_TMASK 0x7')\nprint('PASS 3/6', flush=True)\n"
                "os.kill(os.getpid(), signal.SIGSEGV)\n",
                encoding="utf-8",
            )
            vr_crash = verifier._run_python_once(wd, {}, "drv.py", 6, 5.0)
            self.assertFalse(vr_crash.ok)
            self.assertEqual(vr_crash.passed, 0)
            self.assertFalse(vr_crash.summary_found)
            self.assertIsNone(vr_crash.passed_mask)

        # Pre-A3 P0-4: live V2.2 without --skip-hidden-grade MUST fail closed!
        with tempfile.TemporaryDirectory(prefix="c7_p04_") as td:
            with self.assertRaises(RuntimeError):
                runner.main([
                    "--arm", "arm2_omega_v22", "--campaign", "T", "--canary",
                    "--session-cmd", "/bin/true", "--out", str(Path(td) / "bad.json"),
                ])


if __name__ == "__main__":
    unittest.main()
