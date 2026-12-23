"""Exercise failure handling against disposable in-memory examples only."""

from contextlib import redirect_stderr
from copy import deepcopy
import io
import unittest

import inventory
from prompt_overlap import measure


class IntegrityTest(unittest.TestCase):
    def test_inventory_changes(self):
        original = {"named_sha256": {"input": "a"}, "snapshot_inventories": {"suite": "b"},
                    "base_header_only": {"sha256": "c"}}
        inventory.verify(original, deepcopy(original))
        for key in original:
            for update in ({}, {"new": "d"}, {next(iter(original[key])): "e"}):
                with self.subTest(key=key, change=update):
                    candidate = {**original, key: update}
                    with redirect_stderr(io.StringIO()), self.assertRaises(ValueError):
                        inventory.verify(original, candidate)

    def test_prompt_checks(self):
        text = "one two three four five six seven eight nine ten eleven twelve thirteen"
        sources = {"source": [text + " extra", "One   short phrase"]}
        targets = {"long": [text], "short": ["ONE short PHRASE"], "unrelated": ["absent"]}
        result = measure(sources, targets)
        self.assertEqual(result["nonzero"]["source"], {"long": [0, 1, 1.0, 1, 1], "short": [1, 0, 0, 0, 1]})
        targets["long"].append(text + " more")
        self.assertEqual(measure(sources, targets)["nonzero"]["source"]["long"][3], 0)


if __name__ == "__main__":
    unittest.main()
