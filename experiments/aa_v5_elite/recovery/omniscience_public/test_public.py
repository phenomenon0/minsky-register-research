"""Offline checks against the pinned inputs and a fake completion server."""

from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import generate as gen, review
else:
    import generate as gen
    import review


def fake_response(text):
    return {"content": text, "tokens_predicted": 5, "stop": True, "stop_type": "eos", "truncated": False}


def sample():
    rows = [{"question_id": i, "question": f"Question {i}", "domain": f"D{i%2}", "answer": "Exact"}
            for i in range(1, 6)]
    arms = {
        k: {"records": [{"question_id": i+1, "answer": s} for i, s in enumerate(values)]}
        for k, values in {
            "stock": ["Exact", "", "same", "stock-only", "exact"],
            "v3": ["Exact", "same", "same", "candidate-only", "exact"],
        }.items()
    }
    return rows, arms


class Public(unittest.TestCase):
    def test_release_hashes_and_prompts(self):
        spec, rows, system, rubric = gen.inputs()
        self.assertEqual(spec["n"], 300)
        self.assertEqual(spec["rows_sha256"], "a0cb443f341fe1739e3dd3b931c1dd6e1a69f1d88cbe61043901076e8f2b084d")
        self.assertEqual(spec["system_sha256"], "19f387d956cc12d103d52c5f18c71ded5c438338a6e46fae0a6a7369b8e4cb93")
        self.assertEqual(spec["rubric_sha256"], "7d2f6d60367d8f3ca7c92b115c65fa536e321e27ce93e0779d77d5c3700901c9")
        for letter, label in review.GRADES.items():
            self.assertIn(f"{letter}: {label}", rubric)
        for row in rows:
            message = system.format(domain=row["domain"], subtopic=row["subtopic"])
            self.assertIn(row["domain"], message)
            self.assertIn(row["subtopic"], message)
            self.assertNotIn("CONFIDENCE:", message)
        self.assertTrue(review.review_stamp())

    def test_private_visible_cache_and_reserve(self):
        spec, rows, template, _ = gen.inputs()
        with tempfile.TemporaryDirectory() as tmp, patch.object(gen.local_q8, "_http") as request:
            backend = SimpleNamespace(directory=Path(tmp), identity="test-only", sock="unused")
            request.side_effect = [fake_response("SECRET"), fake_response("Paris"),
                                   fake_response("SECRET</think>\n Rome <|im_end|>")]
            a, b = [gen.answer(backend, spec, template, item) for item in rows[:2]]
            self.assertEqual((a["answer"], a["tokens"], a["forced"]), ("Paris", 10, True))
            self.assertEqual((b["answer"], b["tokens"], b["forced"]), ("Rome", 5, False))
            self.assertEqual(gen.answer(backend, spec, template, rows[0]), a)
            bodies = [c.args[2] for c in request.call_args_list]
            self.assertEqual([r["n_predict"] for r in bodies], [1920, 128, 1920])
            self.assertTrue(all(r["seed"] == 2026 and r["temperature"] == 0.0 for r in bodies))
            self.assertEqual(bodies[0]["prompt"], gen.local_q8._prompt(
                template.format(domain=rows[0]["domain"], subtopic=rows[0]["subtopic"]), rows[0]["question"]))
            self.assertTrue(bodies[1]["prompt"].endswith("SECRET\n</think>\n"))
            for f in Path(tmp).rglob("*.json"):
                self.assertNotIn("SECRET", f.read_text())
                self.assertEqual(f.stat().st_mode & 0o077, 0)

    def test_missing_or_reopened_thinking_fails_closed(self):
        for bad in ("unclosed", "secret</think>one</think>two", "secret</think>one<think>two",
                    "<think>nested</think>secret"):
            self.assertEqual(gen.visible(bad), ("", "invalid_boundary"))
        self.assertEqual(gen.visible("secret</think>   "), ("", "empty"))
        with patch.object(gen.local_q8, "_http", return_value=fake_response("x") | {"truncated": True}):
            with self.assertRaises(RuntimeError):
                gen.completion(SimpleNamespace(sock="unused"), "text", 100)

    def test_blind_dedup_and_shuffle(self):
        rows, arms = sample()
        packets, lookup = review.prepare(rows, arms)
        self.assertEqual(sum(map(len, packets.values())), 5)
        self.assertEqual(lookup["stock"][3], lookup["v3"][3])
        self.assertNotEqual(lookup["stock"][3], lookup["v3"][2])
        self.assertEqual(lookup["stock"][1], ("exact", "A"))
        self.assertEqual(lookup["stock"][2], ("empty", "D"))
        self.assertEqual(lookup["stock"][5][0], "review")
        swapped = {"stock": arms["v3"], "v3": arms["stock"]}
        self.assertEqual(review.prepare(rows, swapped)[0], packets)
        for group in packets.values():
            for case in group:
                self.assertEqual(set(case), {"id", "question", "target", "predicted_answer"})
                self.assertEqual(len(case["id"]), 64)

    def test_bad_submissions_and_tampering(self):
        rows, arms = sample()
        cases, lookup = review.prepare(rows, arms)
        with tempfile.TemporaryDirectory() as tmp, patch.object(review, "PACKETS", Path(tmp)), \
                patch.object(review, "sealed", return_value=({}, rows, "rubric", arms, cases, lookup)), \
                contextlib.redirect_stdout(io.StringIO()):
            review.split()
            review.split()
            for args in ((1, 1, 2, "A"), (1, 1, 2, "AE"), (2, 2, 2, "B")):
                with self.assertRaises(ValueError):
                    review.submit(*args)
            review.submit(1, 1, 2, "AB")
            with self.assertRaises(ValueError):
                review.submit(1, 1, 2, "BA")
            with self.assertRaises(ValueError):
                review.decisions(cases, "rubric")
            review.submit(2, 1, 2, "C D")
            review.submit(3, 1, 1, "A")
            self.assertEqual(len(review.decisions(cases, "rubric")), 5)
            (Path(tmp)/"packet-1.jsonl").write_bytes(b"\n")
            with self.assertRaises(ValueError):
                review.decisions(cases, "rubric")
            with self.assertRaises(ValueError):
                json.loads('{"x":"A","x":"A"}', object_pairs_hook=review.unique_fields)

    def test_index_and_local_proxy(self):
        result = review.metrics(Counter(A=20, B=40, C=15, D=25))
        self.assertEqual(result["omniscience_index"], -20)
        self.assertEqual(result["accuracy_pct"], 20)
        self.assertEqual(result["incorrect_pct"], 40)
        self.assertEqual(result["local_hallucination_pct"], 50)
        self.assertEqual(result["local_proxy_of_15"], 4.5)
        perfect = review.metrics({"A": 300})
        self.assertEqual(perfect["local_hallucination_pct"], 0)
        self.assertEqual(perfect["omniscience_index"], 100)
        self.assertEqual(perfect["local_proxy_of_15"], 15)
        self.assertEqual(review.metrics({"B": 300})["omniscience_index"], -100)
        self.assertEqual(review.metrics({"C": 200, "D": 100})["omniscience_index"], 0)

    def test_paired_domain_intervals(self):
        records = [{"question_id": i, "domain": str(i%2), "stock": "B", "v3": "A" if i%2 else "D"}
                   for i in range(300)]
        p = review.paired(records)
        self.assertEqual(p["metrics"]["omniscience_index"]["ci90"], [150, 150])
        self.assertEqual(p["metrics"]["accuracy_pct"]["delta"], 50)
        self.assertEqual(len(p["newly_correct_question_ids"]), 150)
        self.assertEqual(p, review.paired(list(reversed(records))))
        with self.assertRaises(ValueError):
            review.paired(records + [records[0]])

    def test_full_mocked_blind_roundtrip(self):
        spec, rows, _, _ = gen.inputs()
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            for module, key, value in ((gen, "PRIVATE", root), (review, "PACKETS", root/"review"),
                                       (review, "RESULTS", root/"out")):
                stack.enter_context(patch.object(module, key, value))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            (root/"sealed").mkdir()
            for arm in gen.ARMS:
                blob = {
                    "arm": arm, "model_sha256": gen.local_q8.Q8_SHA, "protocol": spec, "backend_identity": "test",
                    "adapter_sha256": gen.local_q8.ADAPTER_SHA.get(arm),
                    "records": [{"question_id": row["question_id"], "boundary": "visible", "forced": False,
                                 "tokens": 10, "answer": row["answer"] if arm == "v3" else "stub answer"}
                                for row in rows],
                }
                gen.save(root/"sealed"/f"{arm}.json", gen.canonical(blob | {"sha256": gen.digest(blob)}))
            review.split()
            with self.assertRaises(ValueError):
                review.score()
            for n in review.REVIEWERS:
                review.submit(n, 1, 100, "B"*100)
            review.score()
            result = review.read(root/"out"/"summary.json")
            self.assertEqual(result["v3_minus_stock"]["metrics"]["omniscience_index"]["delta"], 200)
            self.assertNotIn("stub answer", str(result))
            self.assertNotIn(rows[0]["question"], str(result))
            self.assertEqual(result["review"]["unique_reviewed"], 300)


if __name__ == "__main__":
    unittest.main()
