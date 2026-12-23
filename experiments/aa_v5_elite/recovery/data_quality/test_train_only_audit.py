"""Synthetic static checks only. No benchmark or training data is loaded."""

import unittest

from train_only_audit import assertion_flags, duplicate_summary, numeric_flags, observe, parse


class StaticAudit(unittest.TestCase):
    def test_assert_statement_not_comment_or_string(self):
        for source in ("# assert expected", "text = 'assert x'"):
            self.assertFalse(assertion_flags(parse(source))["has_assert_statement"])
        self.assertIsNone(parse("assert ("))
        self.assertFalse(assertion_flags(parse("def f():\n    assert y"))["has_direct_module_assert"])

    def test_vacuity_is_a_narrow_syntactic_check(self):
        for source in ("assert True", "assert (x, y)", "assert 'text'"):
            self.assertTrue(assertion_flags(parse(source))["only_literal_truthy_asserts"])
        flags = assertion_flags(parse("assert abs(x-y) < 1e-6"))
        self.assertTrue(flags["assert_test_loads_name"])
        self.assertFalse(flags["contains_self_subtraction_or_close"])
        self.assertFalse(flags["only_literal_truthy_asserts"])
        self.assertTrue(assertion_flags(parse("assert x == x"))["contains_self_equality"])
        for source in ("assert abs(y - y) < 1e-6", "assert math.isclose(x, x)"):
            self.assertTrue(assertion_flags(parse(source))["contains_self_subtraction_or_close"])

    def test_never_invokes_script(self):
        row = {
            "bucket": "cli_withheld_v3", "prompt": "",
            "response": '<minsky_ret handle="h_diag">note</minsky_ret>\n</think>\n'
                        "```python\nraise RuntimeError()\n```",
        }
        _, counts, _ = observe(row, {"regular_boundary": True, "synthetic_review": False})
        self.assertTrue(counts["last_code_ast_parses"])
        self.assertTrue(counts["literal_return_hidden"])
        self.assertFalse(counts["visible_requested_return"])
        self.assertFalse(counts["withheld_fixture_stored"])

    def test_visible_final_number_and_unknowns(self):
        row = {"gold_float": 2., "prompt": ""}
        flags = numeric_flags(row, "```python\n# FINAL_ANSWER: 3\n```\nFINAL_ANSWER: 2.0001")
        self.assertFalse(flags["one_final_marker"])
        self.assertTrue(flags["one_final_marker_outside_code"])
        self.assertFalse(flags["number_conflicts_with_stored_reference"])
        self.assertTrue(numeric_flags(row, "FINAL_ANSWER: 3")["number_conflicts_with_stored_reference"])
        self.assertTrue(numeric_flags(row, "FINAL_ANSWER: 1e999")["numeric_comparison_unknown"])
        self.assertTrue(numeric_flags({"prompt": ""}, "FINAL_ANSWER: 1")["numeric_comparison_unknown"])

    def test_single_scalar_observation_and_echo(self):
        obs = "rc=0 stdout='4.0' stderr=''"
        row = {"prompt": '<minsky_ret handle="h_repl_1">' + obs + '</minsky_ret>',
               "response": obs, "gold_float": 4.}
        flags = numeric_flags(row, "FINAL_ANSWER: 4")
        self.assertTrue(flags["prompt_repl_full_observation_in_response"])
        self.assertTrue(flags["prompt_repl_scalar_agrees_with_stored_reference"])
        row["prompt"] = row["prompt"].replace("rc=0", "rc=1")
        self.assertFalse(numeric_flags(row, "")["prompt_repl_success_scalar"])

    def test_duplicate_conflicts_counted_without_examples(self):
        base = {"partition": "train", "rendered_input": "a", "response": "b", "code_ast": "", "reference": 5}
        out = duplicate_summary([base, dict(base, reference=7, partition="validation", response="c")])
        self.assertEqual(out["rendered_input"]["different_numeric_reference_groups"], 1)
        self.assertEqual(out["rendered_input"]["train_validation_shared_groups"], 1)
        self.assertEqual(out["response"]["repeated_groups"], 0)
        self.assertEqual(out["code_ast"]["observations"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
