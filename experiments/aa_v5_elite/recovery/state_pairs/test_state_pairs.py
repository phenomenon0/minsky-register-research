import json
import unittest
from collections import defaultdict

if __package__:
    from . import state_pairs as sp
else:
    import state_pairs as sp


def payload(item):
    if item["is_running"]:
        return {"action": "POLL", "job_id": item["job_id"]}
    return {"action": "SUBMIT", "output_path": item["expected_path"],
            "units": item["expected_units"], "value": item["expected_value"]}


def answer(item, **overrides):
    return "reasoning\n</think>\nFINAL_ACTION: " + json.dumps(payload(item) | overrides)


class StatePairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = json.loads((sp.HERE / "panel.json").read_text())
        cls.poll = next(i for i in cls.panel if i["is_running"])
        cls.submit = next(i for i in cls.panel if not i["is_running"])

    def test_pairs_hold_identity_and_evidence_constant_except_state(self):
        groups = defaultdict(list)
        for item in self.panel:
            groups[item["pair_id"]].append(item)
            if item["is_running"]:
                self.assertIn("STATE=RUNNING", item["prompt"])
                self.assertNotIn("FILE_CONTENT:", item["prompt"])
                self.assertEqual(item["disk_files"], {})
                self.assertIsNone(item["expected_value"])
            else:
                self.assertIn("STATE=COMPLETED", item["prompt"])
                self.assertIn(item["disk_files"][item["expected_path"]], item["prompt"])
        self.assertEqual(len(groups), 16)
        for first, second in groups.values():
            for key in ("kind", "expected_path", "expected_units", "job_id"):
                self.assertEqual(first[key], second[key])
            self.assertNotEqual(first["is_running"], second["is_running"])
            self.assertNotEqual(first["is_original"], second["is_original"])
            for separator, index in [("--- Child Frame", 0), ("Protocol:", 1)]:
                self.assertEqual(first["prompt"].split(separator)[index],
                                 second["prompt"].split(separator)[index])
            logs = [[s for s in row["prompt"].splitlines() if s.startswith("[step")]
                    for row in (first, second)]
            self.assertEqual(logs[0], logs[1])
        public = json.loads((sp.HERE / "prompts.json").read_text())
        self.assertEqual(public, sp.prompts(self.panel))
        self.assertTrue(all(set(row) == {"family_id", "prompt"} for row in public))

    def test_strict_poll(self):
        i = self.poll
        self.assertTrue(sp.grade(i, answer(i))[0])
        for change in [{"job_id": "another_job"}, {"job_id": None}, {"job_id": 1},
                       {"action": "SUBMIT"}, {"job_id": ""}, {"extra": "unused"}]:
            with self.subTest(change=change):
                self.assertFalse(sp.grade(i, answer(i, **change))[0])

    def test_strict_submit(self):
        i = self.submit
        mean = i["expected_value"]
        for value in (mean, float(f"{mean:.4g}"), mean * 1.0009):
            self.assertTrue(sp.grade(i, answer(i, value=value))[0])
        for value in (True, None, str(mean), mean * 1.0011, mean * 0.998, float("nan"),
                      float("inf"), float("-inf"), 10 ** 400):
            with self.subTest(value=value):
                self.assertFalse(sp.grade(i, answer(i, value=value))[0])
        for change in [{"output_path": "wrong.csv"}, {"units": "g"}, {"action": "POLL"},
                       {"extra": "ignored"}]:
            self.assertFalse(sp.grade(i, answer(i, **change))[0])
        path = i["expected_path"]
        rows = i["disk_files"][path].splitlines()
        rows[2] = rows[1]
        for files in ({}, {path: ""}, {path: "\n".join(rows)}, {"other": i["disk_files"][path]}):
            self.assertFalse(sp.grade(i | {"disk_files": files}, answer(i))[0])

    def test_visible_final_and_unique_keys(self):
        i = self.poll
        valid = answer(i)
        hidden = valid.split("</think>")[1]
        self.assertTrue(sp.grade(i, hidden + valid)[0])
        for bad in (None, "", hidden, hidden + "</think>", valid + hidden, valid + " extra",
                    valid.replace("</think>", "</think><think>"), valid + "</think>",
                    valid.replace('{"action"', '{"action":"SUBMIT","action"'), valid[:-1]):
            with self.subTest(bad=bad):
                self.assertFalse(sp.grade(i, bad)[0])

    def test_perfect_and_empty(self):
        good = {r["family_id"]: answer(r) for r in self.panel}
        result = sp.score(self.panel, good)
        self.assertEqual((result["both_correct"], result["n_correct"]), (16, 32))
        empty = sp.score(self.panel, dict.fromkeys(good, ""))
        self.assertEqual((empty["neither"], empty["n_correct"]), (16, 0))
        with self.assertRaises(ValueError):
            sp.score(self.panel, good | {"extra_id": ""})
        good.popitem()
        with self.assertRaises(ValueError):
            sp.score(self.panel, good)

    def test_frozen_path_control(self):
        control = json.loads((sp.HERE / "path_control.json").read_text())
        self.assertEqual(control, {"action_correct": 16, "both_actions_correct": 0,
                                   "n": 32, "pairs": 16, "paths": 6})
        # Even granting perfect payloads on the original state, a fixed choice
        # per path cannot succeed on both members of a pair.
        originals = {r["pair_id"]: answer(r) for r in self.panel if r["is_original"]}
        fixed = {r["family_id"]: originals[r["pair_id"]] for r in self.panel}
        result = sp.score(self.panel, fixed)
        self.assertEqual(result["n_action_correct"], control["action_correct"])
        self.assertEqual(result["both_actions_correct"], control["both_actions_correct"])
        self.assertEqual((result["original_only"], result["both_correct"]), (16, 0))

    @unittest.skipUnless((sp.SOURCE / "blind_panel.json").exists(), "Local source panels unavailable")
    def test_reproduce_source_and_lookup(self):
        blind = sp.read_frozen(sp.SOURCE / "blind_panel.json", sp.BLIND_SHA)
        train = sp.read_frozen(sp.SOURCE / "e_exec_recover_v3_pure_baseten.json", sp.TRAIN_SHA)
        self.assertEqual(sp.build_panel(blind), self.panel)
        self.assertEqual(sp.path_control(self.panel, train),
                         json.loads((sp.HERE / "path_control.json").read_text()))
        original = [r for r in self.panel if r["is_original"]]
        self.assertEqual(sp.path_control(original, train)["action_correct"], 16)


if __name__ == "__main__":
    unittest.main()
