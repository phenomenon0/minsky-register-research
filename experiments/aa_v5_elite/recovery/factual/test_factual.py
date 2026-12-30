"""Pure CPU tests. No model, generated code, server or network calls."""

import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

if __package__:
    from . import run
else:
    import run


def item(i, answer="Paris"):
    return {"question_id": i, "question": f"city {i}?", "domain": "second" if i > 3 else "first",
            "answer": answer}


def reply(answer, confidence="95"):
    return f"private</think>\nCONFIDENCE: {confidence}\nFINAL_ANSWER: {answer}<|im_end|>", 15


class Factual(unittest.TestCase):
    def test_historical_prompt_parameters(self):
        path = run.HERE.parents[1] / "modal_official_aa_public_showdown.py"
        tree = ast.parse(path.read_bytes())
        function = next(f for f in tree.body if getattr(f, "name", "") == "_eval_aa_omniscience_public")
        assignment = next(n for n in function.body if isinstance(n, ast.Assign) and n.targets[0].id == "sys_p")
        self.assertEqual(ast.literal_eval(assignment.value), run.SYSTEM)
        call = next(n for n in ast.walk(function) if isinstance(n, ast.Call)
                    and getattr(n.func, "id", "") == "_generate_with_rf")
        self.assertEqual({kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}, run.SAMPLING | {"n": 1})
        self.assertEqual(run.sha(run.SYSTEM.encode()), "0198340ecd8a5c7ed7c8e4dc1ead7af321d6fca970c7f9fdf14efda118be7f21")

    def test_cached_data_and_rejection(self):
        rows = run.load_data()
        self.assertEqual(len(rows), 300)
        self.assertEqual(sorted(run.provenance(rows)["domains"].values()), [45, 45, 45, 45, 60, 60])
        with tempfile.TemporaryDirectory() as tmp:
            wrong = Path(tmp) / "wrong.arrow"
            wrong.write_bytes(b"not the frozen file")
            with self.assertRaises(ValueError):
                run.load_data(wrong)

    def test_all_300_same_completions_tau_threshold(self):
        rows = run.load_data()
        outputs = [reply(r["answer"], str(94 + (i % 2))) for i, r in enumerate(rows)]
        mock = Mock(return_value=outputs)
        result = run.evaluate(rows, mock)
        mock.assert_called_once_with([(run.SYSTEM, r["question"].strip()) for r in rows],
                                     max_tokens=2048, rf_toks=128, temp=0.0, seed=2026)
        self.assertEqual(result["scores"]["strict"]["0"]["correct"], 300)
        self.assertEqual(result["scores"]["strict"]["0"]["proxy_points_of_15"], 15)
        self.assertEqual(result["scores"]["strict"]["95"]["filtered"], 150)
        self.assertEqual(result["scores"]["strict"]["95"]["correct"], 150)
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn(rows[0]["question"], json.dumps(result))
        self.assertNotIn("answer", result["records"][0])

    def test_parse_failures_are_separate(self):
        outputs = [
            ("CONFIDENCE: 100\nFINAL_ANSWER: Paris", 9), ("scratch</think>missing", 10),
            ("scratch</think>FINAL_ANSWER: Paris<think>hidden", 11), reply("ABSTAIN", "0"),
            reply("Paris", "50"), reply("Paris"), reply("London"), reply("Paris", "102"),
            ("scratch</think>FINAL_ANSWER: Paris", 13),
            ("scratch</think>CONFIDENCE: 100\nFINAL_ANSWER: no\nFINAL_ANSWER: Paris", 16),
        ]
        stats = run.evaluate([item(i + 1) for i in range(len(outputs))], Mock(return_value=outputs))["scores"]
        strict = stats["strict"]["95"]
        self.assertEqual((strict["correct"], strict["errors"], strict["abstained"]), (1, 7, 2))
        self.assertEqual((strict["missing"], strict["filtered"], strict["explicit_abstain"]), (4, 1, 1))
        self.assertEqual(strict["invalid_confidence_errors"], 2)
        self.assertEqual(stats["strict"]["0"]["correct"], 4)
        self.assertEqual(stats["historical_diagnostic"]["95"]["abstained"], 6)

    def test_normalized_exact(self):
        for gold, pred, status in [
            ("Paris", "  PARIS ", "correct"), ("café", "Cafe\u0301", "correct"),
            ("1999", "199", "wrong"), ("80%", "80", "wrong"), ("−2", "2", "wrong"),
            ("x²", "x2", "wrong"), ("Paris", "Paris\nextra words", "wrong"),
            ("Paris", "ABSTAIN because", "wrong"),
        ]:
            with self.subTest(gold=gold, pred=pred):
                self.assertEqual(run.record(item(1, gold), reply(pred))["strict"]["0"], status)
        self.assertEqual(run.record(item(1, "80%"), reply("80"))["historical_diagnostic"]["0"], "correct")

    def test_accuracy_and_points_are_different(self):
        score = run.summary(["correct"] * 20 + ["wrong"] * 40 + ["explicit_abstain"] * 40, "strict")
        self.assertEqual((score["accuracy"], score["coverage"], score["proxy_points_of_15"]), (0.2, 0.6, 4.5))
        self.assertIsNone(run.summary(["missing"], "strict")["answered_accuracy"])
        self.assertEqual(run.summary(["missing"], "strict")["proxy_points_of_15"], 0)
        self.assertEqual(run.summary(["missing"], "historical_diagnostic")["proxy_points_of_15"], 5)

    def test_pairing_is_by_question_id_and_domain(self):
        a = [run.record(item(i), reply("Paris" if i == 1 else "London")) for i in range(1, 5)]
        b = [run.record(item(i), reply("Paris" if i in (2, 4) else "London")) for i in range(4, 0, -1)]
        pair = run.paired(a, b, "strict", 0)
        self.assertEqual(pair["accuracy_delta_pp"], 25)
        self.assertEqual(pair["proxy_delta_points"], 2.5)
        self.assertEqual(pair["newly_correct_question_ids"], [2, 4])
        self.assertEqual(pair["lost_correct_question_ids"], [1])
        self.assertEqual(pair, run.paired(a, b[::-1], "strict", 0))
        self.assertEqual(run.paired(a, a, "strict", 95)["accuracy_ci90_pp"], [0, 0])
        for mismatched in (b[:-1], b + b[:1], [b[0] | {"domain": "wrong"}] + b[1:]):
            with self.assertRaises(ValueError):
                run.paired(a, mismatched, "strict", 0)

    def test_incomplete_backend_is_an_error(self):
        for output in ([], [("x", 0)], [("x", 2049)], [("x", 1)] * 2):
            with self.assertRaises(ValueError):
                run.evaluate([item(1)], Mock(return_value=output))


if __name__ == "__main__":
    unittest.main()
