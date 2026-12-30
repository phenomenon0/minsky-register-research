"""Read-only lineage check. No downloads, model calls, private records or writes."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
AA = HERE.parents[1]
SCRATCH = Path("/mnt/storage/scratch-minsky-v2")
CACHE = Path.home() / ".cache/huggingface"
DERIVED = Path.home() / ".cache/omm-aa-dec18"
TOKENIZER = Path("/mnt/storage/models/qwen35-9b-base")
RUN = "scratch/aa_v5_exec_recover/"
WAVE = "scratch/aa_v5_wave3_real/"
LIMIT = 4_000_000_000
ROOTS = {"aa": AA, "scratch": SCRATCH, "cache": CACHE, "derived": DERIVED,
         "tokenizer": TOKENIZER, "hle": Path("/tmp")}
PUBLIC = {
    "ArtificialAnalysis--AA-Briefcase-Lite": "4dec557b47d43867a1648c0974db1d8208c8b677",
    "ArtificialAnalysis--AA-Omniscience-Public-v1.1": "1f9cbcec472000b28f9782205f1ef9498b45bd21",
    "Oitaaa--GDP.pdf": "7f7657830967e418091b010bc4ba0550a87d5e09",
    "cais--hle": "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29",
    "cais--hle-diamond": "04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23",
    "fingertap--GPQA-Diamond": "68be7564497676e07a77a042fdb587deb88c51c3",
    "harborframework--terminal-bench-3.0": "2ee5a897d6be85513b41f44b945c4ff4d3e04a1d",
    "harborframework--terminal-bench-science": "3fa37d3e709a156f5e61e0c6f03d110362172a12",
    "osunlp--ScienceAgentBench": "9c6e96c9e74572e979b0930ee735041cef528cb7",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def path(label):
    area, rel = label.split("/", 1)
    require(not Path(rel).is_absolute() and ".." not in Path(rel).parts, "Invalid inventory path")
    return ROOTS[area] / rel


def named_inputs():
    """Bind local names to earlier hashes wherever independently recorded."""
    names = {}

    def add(name, expected=None):
        old = names.get(name)
        if expected:
            require(old is None or old == expected, f"Conflicting prior receipts for {name}")
        names[name] = old or expected

    for manifest in ("aa/recovery/PREREG.sha256", "aa/recovery/WORKERS.sha256",
                     "aa/recovery/state_pairs/PREREG.sha256", "aa/recovery/factual/PREREG.sha256",
                     "aa/recovery/documents/SHA256SUMS", "aa/recovery/training/SHA256SUMS",
                     "aa/recovery/audit/SHA256SUMS", "derived/gguf/SHA256SUMS"):
        add(manifest)
        file = path(manifest)
        base = manifest.split("/")[0]
        for line in file.read_text().splitlines():
            checksum, name = line.split(maxsplit=1)
            rel = (file.parent / name).resolve().relative_to(ROOTS[base].resolve())
            add(f"{base}/{rel}", checksum)

    for receipt in ("replay_aa", "check_artifacts", "check_text"):
        data = json.loads(path(f"aa/recovery/audit/{receipt}.json").read_bytes())
        for label, checksum in data["source_sha256"].items():
            add("aa/" + label if label.startswith("receipts/") else label, checksum)
        for suite in data.get("corpus", {}).values():
            if suite["source"].endswith(".arrow"):
                add(suite["source"])

    training = json.loads(path("aa/recovery/training/training.json").read_bytes())
    for name, checksum in training["data_sha256"].items():
        add((WAVE if name == "wave3_real_minsky_sft.json" else RUN) + name, checksum)
    for name, checksum in training["sources_sha256"].items():
        add("aa/" + name, checksum)
    for arm in ("v1", "v2", "v3"):
        archive = training["runs"][arm]["archive"]
        add(RUN + archive["name"], archive["archive_sha256"])
    for name, checksum in training["tokenizer"]["input_sha256"].items():
        add("tokenizer/" + name, checksum)
    for name in ("build_receipt_eval_panels.json", "e_exec_recover_train.json",
                 "blind_panel.json", "dev_panel.json", "factual_cal_panel.json"):
        add(RUN + name)
    for name in ("wave3_grab_receipt.json", "wave3_spreadsheet_prompts.json"):
        add(WAVE + name)
    for f in (AA / "receipts").iterdir():
        if f.is_file() and f.suffix in (".md", ".json"):
            add("aa/receipts/" + f.name)
    for name in ("modal_aa_public_part_a.py", "modal_official_aa_public_showdown.py",
                 "modal_official_hle_gdp_vs_27b.py", "modal_official_qwen4_35b_peer.py",
                 "isolated_sandbox_and_graders.py", "verify_all_aa_decontam.py"):
        add("aa/" + name)
    add("aa/recovery/factual/inputs.json")
    factual = json.loads(path("aa/recovery/factual/inputs.json").read_bytes())
    arrow, = (name for name in names if name.endswith("aa-omniscience-public-v1.1-test.arrow"))
    add(arrow, factual["arrow_sha256"])
    return names, training["tokenizer"]


def capture():
    total = Counter()

    def measure(file, prefix=None):
        before = file.stat()
        n = before.st_size if prefix is None else prefix
        require(file.is_file() and before.st_size >= n > 0, f"Missing or empty file {file.name}")
        total["bytes"] += n
        require(total["bytes"] <= LIMIT, "Unexpected scope growth, stopping before 4 GB")
        total["files"] += 1
        with file.open("rb") as stream:
            if prefix is None:
                value = hashlib.file_digest(stream, "sha256").hexdigest()
            else:
                value = hashlib.sha256(stream.read(prefix)).hexdigest()
        after = file.stat()
        require((before.st_ino, before.st_size, before.st_mtime_ns) ==
                (after.st_ino, after.st_size, after.st_mtime_ns), f"Concurrent change to {file.name}")
        return value

    names, tok = named_inputs()
    files = {}
    for name, old in sorted(names.items()):
        actual = measure(path(name))
        require(old is None or old == actual, f"Prior digest mismatch for {name}")
        files[name] = actual
    header = measure(DERIVED / tok["gguf"], tok["gguf_header_bytes"])
    require(header == tok["gguf_header_sha256"], "Q8 metadata header mismatch")
    documents = json.loads(path("aa/recovery/documents/manifest.json").read_bytes())["suites"]
    snapshots = {}
    for repo, revision in PUBLIC.items():
        root = CACHE / "hub" / ("datasets--" + repo) / "snapshots" / revision
        hashes = {}
        for f in sorted(root.rglob("*")):
            if f.is_file() or f.is_symlink():
                hashes[f.relative_to(root).as_posix()] = measure(f)
        require(hashes, "Missing cache snapshot for " + repo)
        result = digest(hashes)
        for entry in documents.values():
            if entry["repo"].replace("/", "--") == repo:
                require(entry["revision"] == revision and entry["inventory_sha256"] == result,
                        "Document snapshot mismatch for " + repo)
        snapshots[repo] = {"revision": revision, "files": len(hashes), "inventory_sha256": result}
    return {
        "format": 1, "hashed": dict(total), "named_sha256": files,
        "named_with_prior_hash": sum(bool(v) for v in names.values()),
        "snapshot_inventories": snapshots,
        "base_header_only": {"filename": tok["gguf"], "bytes": tok["gguf_header_bytes"], "sha256": header},
    }


def verify(expected, actual):
    if expected == actual:
        return
    for category in ("named_sha256", "snapshot_inventories"):
        a, b = expected[category], actual[category]
        for name in sorted(a.keys() | b.keys()):
            if a.get(name) != b.get(name):
                print("Changed, missing or added", name, file=sys.stderr)
    raise ValueError("Inventory differs from baseline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="Print baseline JSON to stdout only")
    args = parser.parse_args()
    actual = capture()
    if args.capture:
        print(json.dumps(actual, sort_keys=True, indent=2))
        return
    verify(json.loads((HERE / "manifest.json").read_bytes()), actual)
    print("OK", actual["hashed"]["files"], "streams,", actual["hashed"]["bytes"], "bytes,",
          actual["named_with_prior_hash"], "prior named digests,", len(PUBLIC), "snapshot inventories")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError) as exc:
        sys.exit(f"BLOCKED {exc}")
