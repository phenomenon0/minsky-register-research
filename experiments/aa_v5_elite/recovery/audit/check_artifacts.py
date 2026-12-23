"""Read the saved router as data and compare public evaluation coverage to the cached splits."""

import collections
import io
import json
import pickletools
import zipfile

import pyarrow as pa

from audit_inputs import Inputs, parser


def saved_block(raw):
    # Inspect scalar metadata without loading model tensors or executing pickle instructions.
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        name, = [x for x in archive.namelist() if x.endswith("/data.pkl")]
        ops = list(pickletools.genops(archive.read(name)))
    i, = [i for i, (_, arg, _) in enumerate(ops) if arg == "block_idx_0based"]
    for op, value, _ in ops[i + 1:i + 5]:
        if op.name in ("BININT1", "BININT2", "BININT"):
            return value
    raise ValueError("Missing block index in router metadata")


def summary(block):
    scores = {}
    for method in ("cosine_subprototypes", "ridge_probe"):
        matrix = block[method]["confusion"]
        n = sum(sum(row.values()) for row in matrix.values())
        correct = sum(row[cls] for cls, row in matrix.items())
        if round(correct / n, 4) != block[method]["overall_acc"]:
            raise ValueError("Receipt score and confusion matrix disagree")
        execution = matrix["E_exec_recover"]
        scores[method] = {
            "n": n, "correct": correct,
            "execution_route_count": execution["E_exec_recover"],
            "execution_route_total": sum(execution.values()),
        }
    return scores


def router_audit(src):
    index = saved_block(src.data("scratch/aa_v5_exec_recover/frozen_directional_router_9b.pt"))
    receipt = src.receipt("modal_frozen_router_receipt")
    scores = {k: summary(block) for k, block in receipt["blocks"].items()}
    recorded = f"block_{index + 1}"
    if recorded not in scores:
        raise ValueError("Router block absent from historical receipt")
    return {
        "saved_block_zero_based": index,
        "saved_block": recorded,
        "best_cosine_in_historical_rows": max(scores, key=lambda k: scores[k]["cosine_subprototypes"]["correct"]),
        "best_ridge_in_historical_rows": max(scores, key=lambda k: scores[k]["ridge_probe"]["correct"]),
        "receipt_counts": scores,
        "scope": (
            "Historical evaluation data also informed block selection. These are routing labels "
            "and reveal no answer accuracy. The permutation probe used ridge only."
        ),
    }


def arrow(src, name):
    raw = src.data(src.arrow(name))
    return pa.ipc.open_stream(pa.BufferReader(raw)).read_all().to_pylist()


def part_a_audit(src):
    briefcase = arrow(src, "aa-briefcase-lite-train")
    gdp = arrow(src, "gdp.pdf-test")[:30]
    part_a = src.receipt("modal_aa_part_a_v1_raw")
    if [t["task_id"] for t in gdp] != [t["id"] for t in part_a["gdp_items"]]:
        raise ValueError("GDP ID mismatch")
    criteria = [
        sum(bool(v) for k, v in row.items() if k.startswith("rubric -") and k.endswith(". criterion"))
        for row in gdp
    ]
    return {
        "briefcase_tasks": len(part_a["briefcase_tasks"]),
        "briefcase_archived_checks": sum(len(x["checks"]) for x in part_a["briefcase_tasks"]),
        "briefcase_cache_checks": len(briefcase),
        "briefcase_all_by_task": collections.Counter(x["task_id"] for x in briefcase),
        "gdp_tasks": len(gdp),
        "gdp_original_prompt_matches": sum(
            t["prompt"].strip() == q["prompt"].strip() for t, q in zip(gdp, part_a["gdp_items"])
        ),
        "gdp_cache_pdf_paths": sum(bool(x["pdf_path"]) for x in gdp),
        "gdp_all_criteria": sum(criteria),
        "gdp_criteria_archived": sum(len(x["rubric_criteria"]) for x in part_a["gdp_items"]),
        "gdp_tasks_over_8_criteria": sum(n > 8 for n in criteria),
    }


def later_coverage(src):
    # Only aggregate metadata and source hashes leave the raw input directory.
    out = {}
    for role in ("stock_9b", "minsky_9b"):
        d = src.read(f"hle/hle_{role}.json")
        if d["role"] != role:
            raise ValueError(f"Wrong arm in hle_{role}.json")
        gm, hle = d["gdp_meta"], d["hle_outputs"]
        out[role] = {
            "hle_tasks": len(hle),
            "hle_image": sum(x["has_image"] for x in hle),
            "hle_final_tag": sum("FINAL_ANSWER:" in x["response"] for x in hle),
            "gdp_n": len(gm),
            "gdp_judge_prompt_chars": 2200,
            "gdp_judge_task_instructions_header": sum(
                "Task Instructions:" in x["prompt"][:2200] for x in gm
            ),
            "gdp_header_attached": sum("Attached Source Document" in x["prompt"] for x in gm),
            "gdp_criteria_archived": sum(len(x["rubric_criteria"]) for x in gm),
        }
    return out


def check(args):
    src = Inputs(args)
    router = router_audit(src)
    part_a = part_a_audit(src)
    out = {
        "source_sha256": src.hashes,
        "method": (
            "Inspect static metadata and count the original confusion matrix diagonals. "
            "Compare GDP IDs, prompts and available criteria to the historical Part A inputs. "
            "When supplied, inspect raw HLE/GDP metadata with the historical judge character limit."
        ),
        "router": router,
        "original_part_a": part_a,
    }
    if args.hle_dir is not None:
        out["later_cached_hle_gdp"] = later_coverage(src)
    return out


if __name__ == "__main__":
    print(json.dumps(check(parser(__doc__).parse_args()), indent=2))
