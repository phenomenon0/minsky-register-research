"""Offline integration checks using pinned originals. No inference or generated code."""

import json
from pathlib import Path
import tempfile
import unittest

import bridge


class DocumentBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {name: bridge.model_triplets(name) for name in bridge.SOURCES}
        cls.grades = {name: bridge.grader_inputs(name) for name in bridge.SOURCES}
        cls.receipt = json.loads(Path(__file__).with_name("manifest.json").read_bytes())["suites"]

    def test_triplets_and_manifest(self):
        for name, tasks in self.models.items():
            self.assertEqual(tasks.keys(), self.grades[name].keys())
            for triple in tasks.values():
                self.assertEqual(list(triple), ["stock", "v1", "v3"])
                self.assertTrue(triple["stock"] == triple["v1"] == triple["v3"])
                self.assertIsNot(triple["v3"]["attachments"], triple["stock"]["attachments"])
            models = {key: value["stock"] for key, value in tasks.items()}
            self.assertEqual(self.receipt[name]["model_inputs_sha256"], bridge.input_digest(models))
            self.assertEqual(self.receipt[name]["grader_sha256"], bridge.digest(self.grades[name]))

    def test_gdp_exact_order_and_full_rubric(self):
        import pyarrow.parquet as pq

        root = bridge.snapshot(bridge.HUB, "gdp")
        rows = pq.read_table(root / "data.parquet").to_pylist()[:30]
        self.assertEqual(list(self.models["gdp"]), [r["task_id"] for r in rows])
        for row in rows:
            packet = self.models["gdp"][row["task_id"]]["stock"]
            self.assertEqual(packet["contract"], "pdf_to_text")
            self.assertEqual(packet["user"], row["prompt"])
            self.assertNotIn("criteria", packet)
            self.assertEqual(packet["attachments"][0]["source"], str(root / row["pdf_path"]))
            criteria = self.grades["gdp"][row["task_id"]]["criteria"]
            expected = [n for n in range(1, 31) if row[f"rubric - {n}. criterion"]]
            self.assertEqual([c["ordinal"] for c in criteria], expected)
            for c in criteria:
                self.assertEqual(len(c), 7)
                for k, v in c.items():
                    if k != "ordinal":
                        self.assertEqual(v, row[f"rubric - {c['ordinal']}. {k}"])

    def test_briefcase_all_files_no_grader_leakage(self):
        root = bridge.snapshot(bridge.HUB, "briefcase")
        for task in bridge.read_lines(root / "tasks.jsonl"):
            tid = task["task_id"]
            packet = self.models["briefcase"][tid]["stock"]
            self.assertEqual(packet["contract"], "agent_files")
            self.assertEqual(packet["deliverables"], task["deliverable_filenames"])
            for key in ("scenario_overview_path", "week_overview_path", "task_md_path"):
                self.assertTrue((root / task[key]).read_text() in packet["user"])
            targets = {f["target"] for f in packet["attachments"]}
            self.assertEqual(len(targets), 147)
            for f in packet["attachments"]:
                rel = Path(f["source"]).relative_to(root / "source_files")
                self.assertEqual(Path(f["target"]), Path("/home/user") / rel)
            for check in self.grades["briefcase"][tid]:
                for field in ("check_description", "score_0_criteria", "score_1_criteria"):
                    self.assertFalse(check[field] in packet["user"])
                self.assertTrue(all("/home/user/" + p in targets for p in check["files_needed"]))
            for marker in ("{max_turns}", "{task}", "{scenario_overview}", "{week_overview}",
                           "{expected_output_filenames}", "{finish_tool_name}", "{abandon_task_finish}"):
                self.assertFalse(marker in packet["system"] + packet["user"])

    def test_incomplete_or_changed_cache_releases_no_triplets(self):
        # Only links under a disposable directory change. Original cache stays read-only.
        for suite in bridge.SOURCES:
            original = bridge.snapshot(bridge.HUB, suite)
            with tempfile.TemporaryDirectory() as tmp:
                target = bridge.snapshot(tmp, suite)
                skipped = None
                for file in sorted(original.rglob("*")):
                    if not file.is_file():
                        continue
                    link = target / file.relative_to(original)
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if skipped is None and (file.suffix == ".pdf" if suite == "gdp" else
                                            "slack_export_halberd" in file.parts):
                        skipped = link
                        continue
                    link.symlink_to(file)
                self.assertIsNotNone(skipped)
                with self.assertRaises(bridge.Incomplete):
                    bridge.model_triplets(suite, tmp)
                skipped.symlink_to(original / "README.md")
                report, tasks, rubrics = bridge._prepare(suite, tmp)
                self.assertEqual((report["input_status"], report["triplets"], tasks, rubrics),
                                 ("blocked", 0, {}, {}))
                with self.assertRaises(bridge.Incomplete):
                    bridge.grader_inputs(suite, tmp)


if __name__ == "__main__":
    unittest.main()
