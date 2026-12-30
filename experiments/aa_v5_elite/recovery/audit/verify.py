"""Recompute the local audit and compare all available sections to the frozen receipts."""

import json

from audit_inputs import HERE, parser
from check_artifacts import check as artifacts
from check_text import check as text_overlap
from replay_aa import replay


def main():
    args = parser(__doc__).parse_args()
    for name, build in (("replay_aa", replay), ("check_artifacts", artifacts), ("check_text", text_overlap)):
        expected = json.loads((HERE / (name + ".json")).read_text())
        if name == "check_artifacts" and args.hle_dir is None:
            expected.pop("later_cached_hle_gdp")
            expected["source_sha256"] = {
                k: v for k, v in expected["source_sha256"].items() if not k.startswith("hle/")
            }
            print("Skipped raw HLE/GDP metadata. Provide --hle-dir to verify that section.")
        actual = build(args)
        if actual != expected:
            keys = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
            raise SystemExit(f"{name} differs in {keys}. The evidence on disk was left untouched.")
        print(f"{name} matches the archived evidence.")


if __name__ == "__main__":
    main()
