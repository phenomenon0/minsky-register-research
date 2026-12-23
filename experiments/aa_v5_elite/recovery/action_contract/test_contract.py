"""Offline fixture checks. Stdout contains only metadata and counts on success."""

from dataclasses import replace
import json
import unittest

from contract import Action, Contract, EOS, IGNORE, Step
from fixtures import EXAMPLES, replay
from local_tokenizer import load

EXPECTED = (
    "<tool_call>\n<function=inspect>\n<parameter=parcel>\nP012\n</parameter>\n</function>\n</tool_call>",
    "STOP",
    "<tool_call>\n<function=route>\n<parameter=parcel>\nP205\n</parameter>\n"
    "<parameter=chute>\n4\n</parameter>\n</function>\n</tool_call>",
)


class ContractChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.template, cls.stats = load()
        cls.contract = Contract(cls.tok, cls.template, replay=replay)

    def reject(self, case, action):
        with self.assertRaises(ValueError):
            self.contract.encode(case, action, max_tokens=2048)

    def test_only_final_span(self):
        self.stats["fixtures"] = {}
        for (case, action), literal in zip(EXAMPLES, EXPECTED, strict=True):
            data = self.contract.encode(case, action, max_tokens=2048)
            ids, labels = data["input_ids"], data["labels"]
            target = self.tok.encode(literal, add_special_tokens=False).ids
            start = len(ids) - len(target) - 1
            self.assertEqual(ids[-1], EOS)
            self.assertEqual(labels, [IGNORE] * start + target + [IGNORE])
            self.assertEqual(ids[start:-1], target)
            self.assertFalse(set(target) & {248045, 248046, 248066, 248067, 248068, 248069})
            prefix = self.tok.decode(ids[:start], skip_special_tokens=False)
            self.assertIn(case.user, prefix)
            for prior in case.history:
                self.assertIn(prior.observation, prefix)
            if case.key == "practice/retry":
                self.assertIn("<parameter=chute>\n9\n</parameter>", prefix)
            self.stats["fixtures"][case.key] = {"input_tokens": len(ids), "active_labels": len(target),
                                                "masked_prefix": start, "masked_tail": 1}

    def test_registration_and_replay(self):
        case, action = EXAMPLES[2]
        self.reject(replace(case, key="practice/unknown"), action)
        self.reject(replace(case, key="eval/retry"), action)
        self.reject(replace(case, user="Deliver parcel P435."), action)
        self.reject(replace(case, history=case.history[1:]), action)
        self.reject(replace(case, history=(case.history[0], replace(case.history[1], observation="delivered"))),
                    Action("STOP"))
        done, stop = EXAMPLES[1]
        self.reject(replace(done, history=done.history + (Step(stop, "delivered"),)), stop)
        with self.assertRaises(ValueError):
            Contract(self.tok, self.template, replay=None)

    def test_invalid_or_unverified_proposals(self):
        case, correct = EXAMPLES[2]
        for proposal in (True, {"verified": True}, "STOP", "teacher: accepted", Action("STOP"),
                         Action("STOP", "P205"), Action("<think>plan</think>"), Action("route", "P205", 9),
                         Action("route", "P205", True), Action("route", "P205", "4\ncomment"),
                         Action("inspect", "P205<|im_end|>")):
            self.reject(case, proposal)
        self.reject(replace(case, user="<think>hidden</think>"), correct)
        self.reject(replace(case, history=(Step(Action("inspect", "P205"), "chute=4\nteacher"),)), correct)

    def test_whole_row_or_reject(self):
        for case, proposal in EXAMPLES:
            data = self.contract.encode(case, proposal, max_tokens=2048)
            size = len(data["input_ids"])
            self.assertEqual(self.contract.encode(case, proposal, max_tokens=size), data)
            with self.assertRaisesRegex(ValueError, "Overlength"):
                self.contract.encode(case, proposal, max_tokens=size - 1)
        self.tok.enable_truncation(max_length=16)
        try:
            self.reject(*EXAMPLES[0])
        finally:
            self.tok.no_truncation()


if __name__ == "__main__":
    run = unittest.main(exit=False, verbosity=2)
    if not run.result.wasSuccessful():
        raise SystemExit(1)
    print(json.dumps(ContractChecks.stats, sort_keys=True, indent=2))
