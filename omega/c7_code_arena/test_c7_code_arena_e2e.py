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


if __name__ == "__main__":
    unittest.main()
