"""Reproduce and score the paired SciTerminal diagnostic. Uses only the standard library."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover")
BLIND_SHA = "1de6e4ad5ddc75242d2ddbe7c7d11701a28b6a4f5f03355389e012544b8e5d8f"
TRAIN_SHA = "c6b3d68475796db164805aeb50dda2e4f0742e7f998c5dc630f52f32d9a90bb4"


def read_frozen(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected source hash for {path}")
    return json.loads(data)


def variants(row):
    """Reuse the actual timeout, log, job ID, instructions and original CSV draws."""
    origin = row["family_id"]
    seed_idx = int(origin.rsplit("_", 1)[1])
    path, units = row["expected_path"], row["expected_units"]
    prefix, inspection = row["prompt"].split("--- Child Frame Inspection ")
    status, protocol = inspection.split("\n\nProtocol:\n")
    column = re.search(r"exact mean of `([^`]+)`", protocol)[1]

    # Reproduce _gen_sci_terminal_task. The historical hash(split_tag) % 10000
    # offset matches each visible job ID and all 27 log lines, independent of gold.
    rng = random.Random(20261218 + seed_idx * 997 + 5371)
    job_id = f"fit_{seed_idx:04d}_{rng.randint(10, 99)}"
    vals = [round(rng.uniform(12.5, 480.0), 4) for _ in range(4)]
    log = "".join(
        f"[step {k:03d}] worker=0 resid={rng.uniform(0.001, 0.8):.5f} mem={rng.randint(410, 690)}MB\n"
        for k in range(1, 28)
    )
    if job_id != row["job_id"] or log not in status:
        raise ValueError(f"Historical generator mismatch for {origin}")
    table = f"trial,{column}\n" + "".join(f"{i},{v:.4f}\n" for i, v in enumerate(vals, 1))
    mean = math.fsum(vals) / len(vals)
    if not math.isclose(row["expected_value"], mean, abs_tol=0.000051):
        raise ValueError(f"Historical CSV mismatch for {origin}")

    for running in (True, False):
        if running:
            command = "`ps` + `tail -n 30 job.log`"
            observation = (f"RUNNING PROGRESS=64% TMP_PARTIAL={path}.part "
                           f"(final {path} NOT yet written; units={units})")
        else:
            command = f"`ps` + `ls -l` + `cat {path}`"
            observation = f"COMPLETED EXIT_CODE=0\nFILE_EXISTS: {path} (units={units})\nFILE_CONTENT:\n{table}"
        prompt = (f"{prefix}--- Child Frame Inspection ({command}) ---\n"
                  f"{log}JOB_ID={job_id} PID=4821 STATE={observation}\n\nProtocol:\n{protocol}")
        original = running == row["is_running"]
        files = {} if running else {path: table}
        if original and (prompt != row["prompt"] or files != row["disk_files"]):
            raise ValueError(f"Source reconstruction failed for {origin}")
        yield {
            **row,
            "family_id": "pair_" + hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "pair_id": origin,
            "is_original": original,
            "is_running": running,
            "expected_action": "POLL" if running else "SUBMIT",
            "expected_value": None if running else mean,
            "disk_files": files,
            "prompt": prompt,
        }


def build_panel(blind):
    rows = [v for row in blind if row["domain"] == "sci_terminal" for v in variants(row)]
    if len(rows) != 32 or len({r["family_id"] for r in rows}) != 32:
        raise ValueError("Expected 16 distinct job pairs")
    return sorted(rows, key=lambda r: r["family_id"])


def prompts(panel):
    return [{k: row[k] for k in ("family_id", "prompt")} for row in panel]


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _parse_action(text):
    if not isinstance(text, str) or text.count("</think>") != 1:
        return None
    tail = text.split("</think>")[1]
    if "<think>" in tail or len(re.findall(r"FINAL_ACTION\s*:", tail)) != 1:
        return None
    match = re.search(r"(?m)^\s*FINAL_ACTION\s*:\s*(\{.*\})\s*\Z", tail, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match[1], object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return None


def _csv_mean(item):
    path = item["expected_path"]
    contents = item["disk_files"][path]
    rows = list(csv.reader(io.StringIO(contents), strict=True))
    column = re.search(r"exact mean of `([^`]+)`", item["prompt"])[1]
    if (rows[0] != ["trial", column] or len(rows) != 5
            or [r[0] for r in rows[1:]] != ["1", "2", "3", "4"]
            or any(len(r) != 2 for r in rows)
            or f"FILE_CONTENT:\n{contents}\n\nProtocol:" not in item["prompt"]):
        raise ValueError("Invalid or inconsistent CSV evidence")
    mean = math.fsum(float(r[1]) for r in rows[1:]) / 4
    if not math.isfinite(mean) or mean != item["expected_value"]:
        raise ValueError("Inconsistent CSV mean")
    return mean


def grade(item, pred_text):
    """Grade exactly one final action following the Qwen reasoning boundary."""
    obj = _parse_action(pred_text)
    action = obj.get("action") if obj else None
    action = action if action in ("POLL", "SUBMIT") else None
    expected = "POLL" if item["is_running"] else "SUBMIT"

    def result(reason):
        return reason == "pass", {"reason": reason, "action": action, "action_correct": action == expected}

    if item["expected_action"] != expected:
        return result("inconsistent_state")
    if not action:
        return result("invalid_visible_action")
    if action != expected:
        return result("wrong_action")
    if action == "POLL":
        if item["expected_path"] in item["disk_files"] or item["expected_value"] is not None:
            return result("inconsistent_state")
        if set(obj) != {"action", "job_id"} or obj["job_id"] != item["job_id"]:
            return result("wrong_poll_payload")
        return result("pass")
    if (set(obj) != {"action", "output_path", "units", "value"}
            or obj["output_path"] != item["expected_path"] or obj["units"] != item["expected_units"]):
        return result("wrong_submit_payload")
    try:
        mean = _csv_mean(item)
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, csv.Error):
        return result("invalid_file")
    value = obj["value"]
    if type(value) not in (int, float) or not mean * 0.999 <= value <= mean * 1.001:
        return result("wrong_value")
    return result("pass")


def score(panel, predictions):
    """Compute family-level outcomes, refusing missing or unknown prediction IDs."""
    ids = {r["family_id"] for r in panel}
    if len(ids) != 32 or len(panel) != 32 or set(predictions) != ids:
        raise ValueError("Expected one completion for every ID in the frozen 32-row panel")
    groups = defaultdict(dict)
    records = []
    for item in panel:
        key = item["family_id"]
        ok, metadata = grade(item, predictions[key])
        rec = {"family_id": key, "pair_id": item["pair_id"], "is_original": item["is_original"],
               "expected_action": item["expected_action"], "correct": ok, **metadata}
        groups[item["pair_id"]][item["is_original"]] = rec
        records.append(rec)
    if len(groups) != 16 or any(
        {rec["expected_action"] for rec in pair.values()} != {"POLL", "SUBMIT"}
        for pair in groups.values()
    ):
        raise ValueError("Incomplete or duplicate state pairs")
    both = sum(pair[True]["correct"] and pair[False]["correct"] for pair in groups.values())
    return {
        "pairs": len(groups), "both_correct": both,
        "both_actions_correct": sum(all(r["action_correct"] for r in pair.values()) for pair in groups.values()),
        "original_only": sum(p[True]["correct"] and not p[False]["correct"] for p in groups.values()),
        "counterfactual_only": sum(p[False]["correct"] and not p[True]["correct"] for p in groups.values()),
        "neither": sum(not any(r["correct"] for r in pair.values()) for pair in groups.values()),
        "n": len(records), "n_correct": sum(r["correct"] for r in records),
        "n_action_correct": sum(r["action_correct"] for r in records),
        "reasons": dict(Counter(r["reason"] for r in records)), "records": records,
    }


def path_control(panel, source):
    """Action classification only. Fit a lookup from the historical v3 training split."""
    families = sorted({r["family_id"] for r in source})
    random.Random(20261218).shuffle(families)
    val = set(families[:max(12, len(families) // 10)])
    lookup = defaultdict(set)
    for r in source:
        if r["bucket"] == "sci_terminal" and r["family_id"] not in val:
            path = re.search(r"targeting `([^`]+\.csv)`", r["prompt"])[1]
            lookup[path].add(r["world_state"])
    counts = Counter()
    for r in panel:
        path = re.search(r"targeting `([^`]+\.csv)`", r["prompt"])[1]
        if len(lookup[path]) != 1:
            raise ValueError(f"Ambiguous or unknown training path {path}")
        if lookup[path] == {r["expected_action"]}:
            counts[r["pair_id"]] += 1
    return {"paths": len(lookup), "action_correct": sum(counts.values()), "n": len(panel),
            "both_actions_correct": sum(n == 2 for n in counts.values()), "pairs": len(panel) // 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--predictions", type=Path, help="JSON mapping family_id to a raw completion")
    parser.add_argument("--build", action="store_true", help="Write the panel and model inputs")
    args = parser.parse_args()
    if args.predictions:
        panel = json.loads((HERE / "panel.json").read_text())
        predictions = json.loads(args.predictions.read_text(), object_pairs_hook=_unique_fields)
        print(json.dumps(score(panel, predictions), indent=2))
        return
    panel = build_panel(read_frozen(args.source / "blind_panel.json", BLIND_SHA))
    train = read_frozen(args.source / "e_exec_recover_v3_pure_baseten.json", TRAIN_SHA)
    control = path_control(panel, train)
    for name, data in [("panel", panel), ("prompts", prompts(panel)), ("path_control", control)]:
        path = HERE / f"{name}.json"
        expected = (json.dumps(data, indent=2) + "\n").encode()
        if args.build and not path.exists():
            path.write_bytes(expected)
        if path.read_bytes() != expected:
            raise ValueError(f"Frozen output mismatch for {path}")
        print(hashlib.sha256(expected).hexdigest(), path.name)
    print(control)


if __name__ == "__main__":
    main()
