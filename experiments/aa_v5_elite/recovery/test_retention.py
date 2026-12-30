"""Exercise the Step 3 follow-up with synthetic prompts and mock callbacks only."""

import ast
import json
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import retention
else:
    import retention


def fixture(kind, visible, hidden):
    def cases(pairs):
        return json.dumps([{"input": i, "output": o, "testtype": kind} for i, o in pairs])

    return {
        "id": kind, "testtype": kind, "prompt": kind + " task",
        "metadata": '{"func_name":"solve"}',
        "public_test_cases": cases(visible), "private_test_cases": cases(hidden),
    }


def completion(text):
    return "discarded reasoning</think>\n```python\n" + text + "\n```", 19


class RetentionTests(unittest.TestCase):
    def test_visible_grading(self):
        for text, expected in (
            ("FINAL_ANSWER: D", None),
            ("<think>FINAL_ANSWER: A</think>FINAL_ANSWER: (B)", "B"),
            ("</think>Answer is C", "C"),
            (r"</think>\boxed{J}", "J"),
            ("</think>FINAL_ANSWER: A\nFINAL_ANSWER: d<|im_end|>", "D"),
            ("</think>FINAL_ANSWER: E<think>unfinished", None),
        ):
            with self.subTest(text=text):
                self.assertEqual(retention._letter(retention._visible(text)), expected)

    def test_public_only_retry_and_hidden_failure(self):
        stem = [{"id": "mc", "prompt": "MC", "gold": "C"}]
        code = [
            fixture("stdin", [("demo", "yes")], [("hidden input", "hidden output")]),
            fixture("functional", [("1\n[2,3]", "6")], [("987654", "123456")]),
        ]
        generate = Mock(side_effect=[
            [("scratch</think>FINAL_ANSWER: C", 10)],
            [completion("bad"), completion("func")],
            [completion("fixed")],
        ])
        # The harness never executes these decoded strings, even in a subprocess.
        def isolated(script, *, files, timeout_s):
            ast.parse(script)
            self.assertNotIn("hidden output", script + repr(files))
            self.assertNotIn("123456", script + repr(files))
            if "stdin.txt" in files:
                self.assertEqual(timeout_s, 2.5)
                if files["stdin.txt"] == "hidden input":
                    self.assertEqual(generate.call_count, 3)
                    return 0, "hidden output", "", {}
                return 0, ("no" if "\nbad" in script else "yes"), "", {}
            name, args = json.loads(files["arguments.json"])
            self.assertEqual(name, "solve")
            self.assertEqual(timeout_s, 6.0)
            if args == [[987654]]:
                self.assertEqual(generate.call_count, 3)
            else:
                self.assertEqual(args, [[1, [2, 3]]])
            return 0, "__LCB_RESULT__6", "", {}

        with patch.object(retention, "_load", side_effect=[stem, code]) as load:
            result = retention.run(generate, isolated, "test")
        self.assertEqual([c.args[-1] for c in load.call_args_list], [60, 40])
        self.assertEqual(
            [c.kwargs for c in generate.call_args_list],
            [
                dict(max_tokens=8192, rf_toks=256, temp=0.0, seed=2026),
                dict(max_tokens=8192, rf_toks=0, temp=0.0, seed=2123),
                dict(max_tokens=8192, rf_toks=0, temp=0.6, seed=2220),
            ],
        )
        retry, = generate.call_args.args[0]
        self.assertIn("WRONG_ANSWER on test 1", retry[1])
        self.assertIn("bad", retry[1])
        self.assertNotIn("discarded reasoning", retry[1])
        self.assertNotIn("hidden", repr(generate.call_args_list))
        self.assertNotIn("987654", json.dumps(result))
        self.assertEqual(result["mmlu60"]["pass_at_1"], 1.0)
        lcb = result["lcb40"]
        self.assertEqual((lcb["pass_at_1"], lcb["final_hidden_acc"], lcb["public_only_rate"]), (0, .5, 1))
        self.assertEqual([row["attempts"] for row in lcb["records"]], [2, 1])
        self.assertEqual([row["diag"] for row in lcb["records"]], ["PASS_ALL", "PRIV_FAIL"])

    def test_first_attempt_pass_never_retries(self):
        item = fixture("stdin", [("a", "ok")], [("b", "ok")])
        generate = Mock(return_value=[completion("valid")])
        runner = Mock(return_value=(0, "ok\n", "", {}))
        tests = [(retention._cases(item, "public_test_cases", 12),
                  retention._cases(item, "private_test_cases", 24))]
        result = retention._lcb(generate, runner, [item], tests)
        self.assertEqual(result["pass_at_1"], 1)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(runner.call_count, 2)

    def test_no_visible_code_means_no_execution(self):
        runner = Mock()
        generate = Mock(return_value=[("```python\nnope\n```", 7)])
        result = retention._lcb(generate, runner, [{"id": "x", "prompt": "x"}], [([], [])])
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(result["records"][0]["diag"], "PUB_FAIL")
        runner.assert_not_called()

    def test_incomplete_function_output_never_passes(self):
        tests = [{"input": "0", "output": "true"}, {"input": "1", "output": "false"}]
        runner = Mock(return_value=(0, "__LCB_RESULT__true", "", {}))
        diag = retention._functional(runner, "unused", tests, {"func_name": "solve"})
        self.assertEqual(diag, "MISSING_OR_EXTRA_RESULTS")
        runner.return_value = (0, "__LCB_RESULT__true\n__LCB_RESULT__false", "", {})
        self.assertIsNone(retention._functional(runner, "unused", tests, {"func_name": "solve"}))

    def test_failed_infrastructure_or_missing_data_stops_evaluation(self):
        with self.assertRaises(ValueError):
            retention._cases(fixture("stdin", [("x", "y")], []), "private_test_cases", 24)
        with self.assertRaises(ValueError):
            retention._generate(Mock(return_value=[]), [("system", "task")], rf_toks=0, temp=0, seed=1)
        runner = Mock(return_value=(125, "", "sandbox unavailable", {}))
        with self.assertRaisesRegex(RuntimeError, "sandbox unavailable"):
            retention._execute(runner, "unused", {}, 2.5)
        runner.return_value = (124, "", "", {})
        self.assertEqual(retention._execute(runner, "unused", {}, 2.5), (None, "TIMEOUT"))
