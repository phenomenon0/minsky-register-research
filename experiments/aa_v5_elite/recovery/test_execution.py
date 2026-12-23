"""Synthetic generation and sandbox responses only. No model or program execution."""

import json
import re
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import execution as ex
else:
    import execution as ex


CLI = {
    "family_id": "c", "domain": "cli_repo", "prompt": "Fix module",
    "public_tests": "assert public", "withheld_tests": "assert withheld",
}
POLL = {
    "family_id": "p", "domain": "sci_terminal", "prompt": "Check process",
    "expected_action": "POLL", "job_id": "JOB_REAL",
}
SCIENCE = {"family_id": "s", "domain": "sci_offline_py", "prompt": "Compute", "gold_float": 3.0}


def reply(code):
    return "secret scratch</think>\n```python\n" + code + "\n```"


def complete(program, output=""):
    marker = re.search(r"__CHECKS_REACHED_[a-f0-9]{32}", program)[0]
    return 0, output + "\n" + marker, "", {}


class ExecutionTests(unittest.TestCase):
    def test_shared_decode_and_distinct_retry_policies(self):
        rows = [CLI, POLL, SCIENCE]
        first = [
            (reply("module_one"), 12),
            ('</think>FINAL_ACTION: {"action":"POLL","job_id":"wrong"}', 9),
            (reply("print(3)"), 18),
        ]
        fixed = reply("assert True") + "\nFINAL_ANSWER: 3"
        generate = Mock(side_effect=[
            first,
            [(reply("module_flat"), 11), (fixed, 8)],
            [(reply("module_compact"), 12), (fixed, 9)],
            [(reply("module_two"), 13), (reply("print(3)"), 5)],
            [(reply("module_three"), 17), (fixed, 8)],
            [(reply("module_four"), 19)],
        ])

        def isolate(program, *, timeout_s):
            self.assertEqual(timeout_s, 5.0)
            self.assertNotIn("secret scratch", program)
            if "assert withheld" in program:
                self.assertEqual(generate.call_count, 6)
                if "module_flat" in program:
                    return 1, "", "sensitive failure", {}
            if "assert public" in program and any(
                "module_" + k in program for k in ("one", "two", "three")
            ):
                return 1, "", "failed-" + program.splitlines()[0], {}
            return complete(program, "3")

        with patch.object(ex, "_load", return_value=(rows, "digest")):
            results = ex.run(generate, isolate, "candidate")
        self.assertEqual(list(results), ["flat", "compact", "live"])
        calls = generate.call_args_list
        self.assertEqual(calls[0].args[0], [(ex.EXEC_RECOVER_SYSTEM_PROMPT, x["prompt"]) for x in rows])
        self.assertEqual([c.kwargs["seed"] for c in calls], [2026, 2027, 2027, 2088, 2119, 2150])
        self.assertEqual([len(c.args[0]) for c in calls], [3, 2, 2, 2, 2, 1])
        for i, c in enumerate(calls):
            self.assertEqual(c.kwargs["max_tokens"], 6144)
            self.assertEqual(c.kwargs["rf_toks"], 256)
            self.assertEqual(c.kwargs["temp"], 0.35 if i else 0.0)
        self.assertIn("Previous attempt:", calls[1].args[0][0][1])
        self.assertIn('handle="h_att1"', calls[2].args[0][0][1])
        self.assertIn("stdout='3'", calls[3].args[0][1][1])
        final_hint = calls[5].args[0][0][1]
        self.assertNotIn("failed-module_one", final_hint)
        self.assertIn("failed-module_two", final_hint)
        self.assertIn("failed-module_three", final_hint)
        for secret in ("secret scratch", "sensitive failure", "assert withheld", "__CHECKS_REACHED_"):
            self.assertNotIn(secret, repr(calls))
            self.assertNotIn(secret, json.dumps(results))
        self.assertNotIn("module_", json.dumps(results))
        self.assertEqual(results["flat"]["records"][0]["reason"], "withheld_fail_rc_1")
        self.assertTrue(results["compact"]["records"][0]["correct"])
        live = results["live"]
        self.assertEqual([r["toks"] for r in live["records"]], [61, 9, 31])
        self.assertEqual([r["attempts"] for r in live["records"]], [4, 1, 3])
        self.assertEqual(live["weighted_primary"], round(20 / 35, 4))
        for summary in results.values():
            self.assertEqual(summary["original_terminal_rate"], 1.0)
            poll = summary["records"][1]
            self.assertFalse(poll["correct"])
            self.assertTrue(poll["original_terminal_correct"])
            self.assertTrue(poll["original_terminal_pass_at_1"])
            self.assertFalse(poll["pass_at_1"])

    def test_hidden_failure_cannot_prompt_another_attempt(self):
        first = [
            (reply("solution"), 12),
            ('</think>FINAL_ACTION: {"action":"POLL","job_id":"JOB_REAL"}', 5),
            (reply("assert True") + "\nFINAL_ANSWER: 3", 6),
        ]
        generate = Mock(return_value=first)
        runner = Mock(side_effect=lambda program, **kw: (
            (1, "", "private", {}) if "withheld" in program else complete(program)
        ))
        with patch.object(ex, "_load", return_value=([CLI, POLL, SCIENCE], "digest")):
            results = ex.run(generate, runner, "test")
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(runner.call_count, 3)
        for result in results.values():
            self.assertEqual(result["retry_rate"], 0)
            self.assertEqual([r["correct"] for r in result["records"]], [False, True, True])
            self.assertEqual(result["records"][0]["reason"], "withheld_fail_rc_1")

    def test_thought_code_is_never_executed_or_retrieved(self):
        runner = Mock()
        for text in (
            "```python\nhidden()\n```",
            "<think>```python\nhidden()\n```</think>no code",
            "<think><think>nested</think>```python\nhidden()\n```",
            "</think>visible<think>```python\nhidden()\n```",
        ):
            for item in (CLI, SCIENCE):
                result = ex._public(item, text, 1, runner)
                self.assertTrue(result.failure)
                for kind in ("flat", "compact", "live"):
                    self.assertNotIn("hidden()", ex._prompt(kind, "p", result, [result.live]))
        runner.assert_not_called()

    def test_clean_exit_without_marker_and_infrastructure_failure(self):
        runner = Mock(return_value=(0, "", "", {}))
        result = ex._public(CLI, reply("sys.exit(0)"), 1, runner)
        self.assertTrue(result.failure)
        self.assertIn("CHECKS_NOT_REACHED", result.retry)
        runner.return_value = (125, "", "sandbox unavailable", {})
        with self.assertRaisesRegex(RuntimeError, "sandbox unavailable"):
            ex._public(CLI, reply("pass"), 1, runner)

    def test_terminal_actions(self):
        job = {
            "expected_action": "SUBMIT", "expected_path": "x", "expected_units": "km",
            "expected_value": 50, "disk_files": {"x": "id,val\n1,50\n"},
        }

        def assess(value):
            s = json.dumps({"action": "SUBMIT", "output_path": "x", "units": "km", "value": value})
            return ex._terminal(job, "FINAL_ACTION: " + s)[:2]

        self.assertEqual(assess(50.01), (True, True))
        self.assertEqual(assess(50.1), (False, False))
        self.assertEqual(assess(float("inf")), (False, False))
        self.assertEqual(assess(float("nan")), (False, True))
        job["disk_files"]["x"] += "1,50\n"
        self.assertEqual(assess(50), (False, False))
        self.assertEqual(ex._terminal(POLL, "FINAL_ACTION: {bad}")[0], False)

    def test_offline_assert_and_numeric(self):
        runner = Mock(side_effect=lambda program, **kw: complete(program))
        for code, number, expected in [
            ("# assert True", "3", False), ("assert True", "1e999", False),
            ("assert True", "2.998", True), ("assert True", "2.990", False),
        ]:
            attempt = ex._public(SCIENCE, reply(code) + "\nFINAL_ANSWER: " + number, 1, runner)
            self.assertEqual(ex._grade(SCIENCE, attempt, runner)[0], expected)

    def test_incomplete_response_batch_aborts(self):
        with self.assertRaises(ValueError):
            ex._decode(Mock(return_value=[]), ["x"], 2026, 0.0)
