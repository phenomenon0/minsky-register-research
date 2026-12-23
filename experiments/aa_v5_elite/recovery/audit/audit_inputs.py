"""Resolve local evidence by logical name. No downloads or model imports."""

import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--receipts", type=Path, default=HERE.parents[1] / "receipts")
    p.add_argument("--scratch", type=Path, default=Path("/mnt/storage/scratch-minsky-v2"))
    p.add_argument(
        "--cache", type=Path,
        default=Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")),
    )
    p.add_argument("--hle-dir", type=Path, help="Optional directory with the two raw hle_*.json inputs")
    return p


class Inputs:
    """Use relocatable names for hashes, keeping the original files read-only."""

    def __init__(self, args):
        self.paths = {
            "receipts": args.receipts, "scratch": args.scratch,
            "cache": args.cache, "hle": args.hle_dir,
        }
        self.hashes = {}

    def path(self, label):
        base, name = label.split("/", 1)
        return self.paths[base] / name

    def data(self, label):
        raw = self.path(label).read_bytes()
        self.hashes[label] = hashlib.sha256(raw).hexdigest()
        return raw

    def read(self, label):
        return json.loads(self.data(label))

    def receipt(self, name):
        return self.read("receipts/" + name + ".json")

    def aa(self, name):
        return self.read("scratch/aa_v5_exec_recover/" + name + ".json")

    def arrow(self, name):
        """Choose a single local split and reject ambiguous cache revisions."""
        candidates = sorted((self.paths["cache"] / "datasets").rglob(name + ".arrow"))
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one cached {name}.arrow, found {len(candidates)}")
        return "cache/" + candidates[0].relative_to(self.paths["cache"]).as_posix()
