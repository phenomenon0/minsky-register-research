"""Offline B.3 inputs. Only aggregate metadata may be written to the repository."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

HUB = Path.home() / ".cache/huggingface/hub"
ARMS = ("stock", "v1", "v3")
# Revision and SHA-256 over the selected relative filenames and their content digests.
SOURCES = {
    "gdp": ("Oitaaa/GDP.pdf", "7f7657830967e418091b010bc4ba0550a87d5e09",
            "11904ab5b4413ca33fa946b6c0c9b4c395d6cf8595ebf949482e38d81c5955ed"),
    "briefcase": ("ArtificialAnalysis/AA-Briefcase-Lite", "4dec557b47d43867a1648c0974db1d8208c8b677",
                  "f4ca48943537f16633e1a02508c6237f77f4d5936526676077ff7449ddfb81e4"),
}
GDP_IDS = "020e59e82283f2712f9b04f5b51d8b8dc5e9d3ddaa43d0dd36c610b567457ab5"
GDP_SYSTEM = ("You are an expert analyst. Read every instruction carefully, satisfy every requirement "
              "thoroughly and accurately with clear structure, and output your complete response after </think>.")


class Incomplete(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Incomplete(message)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def snapshot(hub, suite):
    repo, revision, _ = SOURCES[suite]
    return Path(hub) / ("datasets--" + repo.replace("/", "--")) / "snapshots" / revision


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def inventory(root, suite, report):
    """Verify all bytes before passing a file to any document parser."""
    names = {"README.md"}
    if suite == "gdp":
        import pyarrow.parquet as pq

        index = root / "data.parquet"
        require(index.is_file() and sha256(index.read_bytes()).hexdigest() ==
                "2ba18b4facc482a3520a6a6763f0294b0f8f3369f9cf4375b17af8fc0e025704",
                "GDP index missing or changed")
        rows = pq.read_table(index).slice(0, 30).to_pylist()
        require(digest([row["task_id"] for row in rows]) == GDP_IDS, "GDP order differs from Part A")
        names.add("data.parquet")
        names.update(row["pdf_path"] for row in rows)
        report["pdfs_present"] = sum((root / row["pdf_path"]).is_file() for row in rows)
        report["missing_pdf_positions"] = [
            i for i, row in enumerate(rows, 1) if not (root / row["pdf_path"]).is_file()
        ]
    else:
        names.update(("tasks.jsonl", "checks.jsonl"))
        for directory in ("tasks", "summary_docs", "source_files", "prompts", "grader"):
            names.update(str(p.relative_to(root)) for p in (root / directory).rglob("*") if p.is_file())
        report["source_files_present"] = sum(name.startswith("source_files/") for name in names)
        rows = None

    hashes = {}
    for name in sorted(names):
        path = root / name
        if path.is_file():
            with path.open("rb") as stream:
                hashes[name] = sha256(stream.read()).hexdigest()
    report.update(files_present=len(hashes), inventory_sha256=digest(hashes))
    require(report["inventory_sha256"] == SOURCES[suite][2], "Incomplete or changed snapshot")
    return hashes, rows


def pdf_metadata(path):
    # Metadata only. Preserve every original page, including scanned and encrypted documents.
    output = subprocess.run(["pdfinfo", "-f", "1", "-l", "10000", "-box", str(path)],
                            capture_output=True, check=True, timeout=30, env={"LC_ALL": "C"}).stdout
    count = re.search(rb"^Pages:\s+(\d+)", output, re.M)
    pages = [int(n) for n in re.findall(rb"^Page\s+(\d+) size:", output, re.M)]
    require(count and pages and pages == list(range(1, int(count[1]) + 1)), "Incomplete PDF page metadata")
    return {"pages": len(pages), "copy_restricted": bool(re.search(rb"^Encrypted:.*copy:no", output, re.M))}


def criteria(row):
    fields = ("criterion", "criterion_type", "criterion_severity", "criterion_implicitness",
              "criterion_subjectiveness", "criterion_failure_mode")
    result = []
    for ordinal in range(1, 31):
        values = {k: row[f"rubric - {ordinal}. {k}"] for k in fields}
        if any(values.values()):
            require(ordinal == len(result) + 1 and (values["criterion"] or "").strip(), "Missing GDP criterion")
            result.append({"ordinal": ordinal, **values})
    require(result, "Empty GDP rubric")
    return result


def attachment(root, hashes, name, destination):
    return {"source": str(root / name), "target": destination, "sha256": hashes[name]}


def prepare_gdp(root, hashes, rows, report):
    models, graders = {}, {}
    positions = defaultdict(list)
    for i, row in enumerate(rows, 1):
        key = row["task_id"]
        name = row["pdf_path"]
        positions[hashes[name]].append(i)
        document = {**attachment(root, hashes, name, name), **pdf_metadata(root / name)}
        require(row["prompt"].strip(), "Empty GDP instruction")
        models[key] = {"system": GDP_SYSTEM, "user": row["prompt"], "contract": "pdf_to_text",
                       "attachments": [document], "tools": False}
        graders[key] = {"prompt": row["prompt"], "criteria": criteria(row)}
    pdfs = [m["attachments"][0] for m in models.values()]
    full = [g["criteria"] for g in graders.values()]
    report.update(unique_pdf_contents=len(positions),
                  repeated_pdf_positions=[v for v in positions.values() if len(v) > 1],
                  pages_by_position=[p["pages"] for p in pdfs],
                  page_total=sum(p["pages"] for p in pdfs),
                  copy_restricted_positions=[i for i, p in enumerate(pdfs, 1) if p["copy_restricted"]],
                  criteria_by_position=list(map(len, full)), criteria_total=sum(map(len, full)))
    return models, graders


def task_files(row, hashes):
    """Expand only directories explicitly declared in the pinned task catalogue."""
    files = []
    for group in ("shared", "week"):
        for path in row[group + "_files"]:
            require(path.startswith(f"source_files/{group}/"), "Wrong source group")
            entries = sorted(k for k in hashes if k.startswith(path)) if path.endswith("/") else [path]
            require(entries and all(f in hashes for f in entries), "Unresolved Briefcase source")
            files.extend(entries)
    require(len(set(files)) == len(files) == 147, "Incomplete or duplicated Briefcase mounts")
    return files


def by_check(rows):
    result = {r["check_id"]: r for r in rows}
    require(len(result) == len(rows) == 63, "Briefcase check coverage changed")
    return result


def briefcase_grading(root, tasks, files, report):
    checks = by_check(read_lines(root / "checks.jsonl"))
    rubric = by_check(json.loads((root / "grader/grading_rubric_w1.json").read_bytes())["checks"])
    trace = by_check(json.loads((root / "grader/traceability_w1.json").read_bytes())["entries"])
    edges = json.loads((root / "grader/source_graph_w1.json").read_bytes())["edges"]
    require(checks.keys() == rubric.keys() == trace.keys(), "Grading IDs differ")
    graph = set()
    for edge in edges:
        cid = edge["check_id"]
        hits = [p for p in checks[cid]["files_needed"] if p.split("/", 1)[1] == edge["source_file"]]
        require(len(hits) == 1 and edge["task_ref"] == checks[cid]["task_id"], "Ambiguous graph reference")
        graph.add((cid, hits[0]))
    grouped = {tid: [] for tid in tasks}
    gaps = {}
    for cid, check in checks.items():
        tid = check["task_id"]
        original = rubric[cid]
        targets = (original["taskdoer_output_files"] if "taskdoer_output_files" in original
                   else [original["taskdoer_output_file"]])
        require(all(check[k] == original[k] for k in check.keys() & original.keys())
                and original["task_ref"] == tid
                and "tasks/" + original["input_task_file"] == tasks[tid]["task_md_path"]
                and targets == check["taskdoer_output_file"].split(", ")
                and set(targets) <= set(tasks[tid]["deliverable_filenames"]),
                "Checks and original rubric disagree")
        refs = set(check["files_needed"])
        require(all("source_files/" + f in files[tid] and (cid, f) in graph for f in refs),
                "Grading evidence absent from task mount or source graph")
        traced = {s["source_file"] for s in trace[cid]["sources"]}
        require(traced <= refs, "Traceability names undeclared evidence")
        if refs - traced:
            gaps[cid] = len(refs - traced)
        grouped[tid].append(check)
    report.update(checks_by_task={k: len(v) for k, v in grouped.items()},
                  checks_by_scoring=dict(Counter(row["scoring_type"] for row in checks.values())),
                  source_graph_edges=len(edges), check_file_references=len(graph),
                  traceability_omissions=gaps)
    return grouped


def prepare_briefcase(root, hashes, report):
    tasks = {r["task_id"]: r for r in read_lines(root / "tasks.jsonl")}
    require(len(tasks) == 4, "Unexpected task count")
    files = {tid: task_files(row, hashes) for tid, row in tasks.items()}
    graders = briefcase_grading(root, tasks, files, report)
    models = {}
    tools = {"finish_tool_name": "finish", "abandon_task_finish": "abandon_task_finish"}
    system = (root / "prompts/eval_system.txt").read_text().format(max_turns=500, **tools)
    template = (root / "prompts/eval_submission.txt").read_text()
    for tid, row in tasks.items():
        deliverables = row["deliverable_filenames"]
        user = template.format(**tools, scenario_overview=(root / row["scenario_overview_path"]).read_text(),
                               week_overview=(root / row["week_overview_path"]).read_text(),
                               task=(root / row["task_md_path"]).read_text(),
                               expected_output_filenames="\n".join("- " + f for f in deliverables))
        mounts = [attachment(root, hashes, f, "/home/user/" + f.removeprefix("source_files/"))
                  for f in files[tid]]
        models[tid] = {"system": system, "user": user, "contract": "agent_files", "attachments": mounts,
                       "deliverables": deliverables, "max_turns": 500}
    report.update(source_entries_by_task={k: len(v["shared_files"]) + len(v["week_files"])
                                          for k, v in tasks.items()},
                  mounts_by_task={k: len(v) for k, v in files.items()},
                  required_outputs={tid: t["deliverable_filenames"] for tid, t in tasks.items()})
    return models, graders


def input_digest(models):
    # Content and logical mount points are stable when the HF cache moves.
    portable = deepcopy(models)
    for packet in portable.values():
        for item in packet["attachments"]:
            del item["source"]
    return digest(portable)


def _prepare(suite, hub=HUB):
    repo, revision, expected = SOURCES[suite]
    root = snapshot(hub, suite).absolute()
    report = {"repo": repo, "revision": revision, "expected_inventory_sha256": expected,
              "input_status": "blocked", "triplets": 0}
    try:
        hashes, rows = inventory(root, suite, report)
        if suite == "gdp":
            models, graders = prepare_gdp(root, hashes, rows, report)
        else:
            models, graders = prepare_briefcase(root, hashes, report)
        require(models.keys() == graders.keys(), "Grading keys differ from model inputs")
        report.update(input_status="ready", triplets=len(models), grader_sha256=digest(graders),
                      model_inputs_sha256=input_digest(models))
    except (OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as exc:
        report["issue"] = str(exc) if isinstance(exc, Incomplete) else type(exc).__name__
        return report, {}, {}
    return report, models, graders


def model_triplets(suite, hub=HUB):
    report, models, _ = _prepare(suite, hub)
    require(report["input_status"] == "ready", report.get("issue"))
    return {key: {arm: deepcopy(packet) for arm in ARMS} for key, packet in models.items()}


def grader_inputs(suite, hub=HUB):
    report, _, graders = _prepare(suite, hub)
    require(report["input_status"] == "ready", report.get("issue"))
    return graders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub", type=Path, default=HUB)
    args = parser.parse_args()
    reports = {name: _prepare(name, args.hub)[0] for name in SOURCES}
    print(json.dumps({"arms": ARMS, "stage": "input preparation only", "suites": reports},
                     sort_keys=True, indent=2))
    return 0 if all(r["input_status"] == "ready" for r in reports.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
