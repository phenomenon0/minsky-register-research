"""Read one pinned Qwen v3 training source. Emit only aggregate static observations."""

import ast
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import warnings

HERE = Path(__file__).resolve().parent
AA = HERE.parents[1]
DATA = Path("/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover/e_exec_recover_v3_pure_baseten.json")
DATA_SHA = "c6b3d68475796db164805aeb50dda2e4f0742e7f998c5dc630f52f32d9a90bb4"
HELPER = HERE.parent / "training/audit_training.py"
HELPER_SHA = "ec148b847ef6407d8fdc6f1dcb124e0c2051c69f143c1365a510701d5272d25c"
BASE = Path("/mnt/storage/models/qwen35-9b-base")
GGUF = Path.home() / ".cache/omm-aa-dec18/Qwen3.5-9B-Q8_0.gguf"
BUILDERS = (
    "build_e_exec_recover_minsky.py", "build_wave2_aa_expansion.py",
    "build_wave3_pure_baseten_kimi.py", "isolated_sandbox_and_graders.py",
    "modal_e_exec_recover_train_and_gate.py", "../layer2c_crown_thinking/minsky_crown_engine.py",
    "../layer2b_nvme_experts/train_layer2b_specialist.py",
)
CLI = {"cli_repo": "h_diag", "cli_withheld_v3": "h_diag", "multifile_repo": "h_root"}
NUMERIC = {"sci_offline_py", "critpt_hard_sci", "critpt_live_repl"}
DISK = "bash_sci_kimi"
PYTHON = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
NUMBER = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
CONTROL = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>|</?tool_(?:call|response)>|<eos>|</s>")
RET = re.compile(r'<minsky_ret\s+handle="([^"]+)">(.*?)</minsky_ret>', re.S)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def parse(source):
    # Keep diagnostic text local even for invalid Python escape sequences.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return ast.parse(source, mode="exec")
        except (SyntaxError, ValueError, RecursionError):
            return None


def literal_truth(test):
    """Return True/False for obvious constants, None where evaluation is needed."""
    if isinstance(test, ast.Constant):
        return bool(test.value)
    if isinstance(test, (ast.Tuple, ast.List, ast.Set)):
        if not test.elts:
            return False
        if any(not isinstance(e, ast.Starred) for e in test.elts):
            return True
    if isinstance(test, ast.Dict):
        if not test.keys:
            return False
        if any(k is not None for k in test.keys):
            return True
    return None


def assertion_flags(tree):
    checks = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    tests = [a.test for a in checks]
    literal = [literal_truth(t) for t in tests]
    # Do not classify self-comparisons as constants. IEEE NaNs are a counterexample.
    same = any(isinstance(t, ast.Compare) and len(t.ops) == 1
               and isinstance(t.ops[0], (ast.Eq, ast.Is))
               and ast.dump(t.left) == ast.dump(t.comparators[0]) for t in tests)
    self_check = any(
        (isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub)
         and ast.dump(n.left) == ast.dump(n.right)) or
        (isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[-1] in ("isclose", "allclose")
         and len(n.args) >= 2 and ast.dump(n.args[0]) == ast.dump(n.args[1]))
        for t in tests for n in ast.walk(t))
    has_name = any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                   for t in tests for n in ast.walk(t))
    return {
        "has_assert_statement": bool(checks),
        "has_direct_module_assert": any(isinstance(n, ast.Assert) for n in tree.body),
        "only_literal_truthy_asserts": bool(tests) and all(x is True for x in literal),
        "contains_literal_false_assert": any(x is False for x in literal),
        "contains_literal_true_assert": any(x is True for x in literal),
        "contains_self_equality": same,
        "contains_self_subtraction_or_close": self_check,
        "all_assert_tests_without_name_load": bool(tests) and not has_name,
        "assert_test_loads_name": has_name,
        "has_nonliteral_assert_test": any(x is None for x in literal),
    }


def numeric_flags(row, tail):
    gold = row.get("gold_float")
    valid = type(gold) in (int, float) and math.isfinite(gold)
    # Match the builder's historical scalar extraction and distinguish unadorned finals.
    tags = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", tail)
    first = re.search(NUMBER, tags[-1].replace(",", "")) if tags else None
    scalar = float(first[0]) if first else None
    finite = scalar is not None and math.isfinite(scalar)
    plain = re.search(r"(?m)^\s*FINAL_ANSWER:\s*(" + NUMBER + r")\s*\Z", tail)
    evidence = re.search(r'<minsky_ret handle="h_repl_1">(.+?)</minsky_ret>', row["prompt"], re.S)
    obs = re.match(r"""rc=0 stdout=['"]\s*(""" + NUMBER + r""")\s*['"] stderr=""",
                   evidence[1] if evidence else "")
    has_obs = obs is not None and math.isfinite(float(obs[1]))
    equal_obs = has_obs and valid and abs(float(obs[1]) - gold) <= max(1e-6, 0.001 * abs(gold))
    return {
        "finite_reference": valid,
        "reference_program_stored": any(row.get(k) for k in ("verify_code", "reference_code", "solver")),
        "one_final_marker": tail.count("FINAL_ANSWER:") == 1,
        "one_final_marker_outside_code": PYTHON.sub("", tail).count("FINAL_ANSWER:") == 1,
        "plain_terminal_number": plain is not None and math.isfinite(float(plain[1])),
        "legacy_finite_number": finite,
        "number_conflicts_with_stored_reference": bool(
            valid and finite and abs(scalar - gold) > max(1e-6, 0.001 * abs(gold))),
        "numeric_comparison_unknown": not (valid and finite),
        "absolute_floor_dominates": valid and 1e-6 > 0.001 * abs(gold),
        "prompt_repl_observation": '<minsky_ret handle="h_repl_1">' in row["prompt"],
        "prompt_repl_full_observation_in_response": bool(evidence and evidence[1] in row.get("response", "")),
        "prompt_repl_success_scalar": has_obs,
        "prompt_repl_scalar_agrees_with_stored_reference": equal_obs,
    }


def cli_flags(row, tail, handle):
    # These are synthetic training prompts only. No held-out suites are opened.
    prompt = row["prompt"]
    codes = re.findall(r"```python\s*\n(.*?)```", prompt, re.S)
    checks = parse(codes[1]) if len(codes) >= 2 else None
    expected = [(h, v) for h, v in RET.findall(tail) if h == handle and v.strip()]
    return {
        "source_withheld_boolean": row.get("verified_withheld_tests") is True,
        "withheld_fixture_stored": bool(row.get("withheld_tests")),
        "structured_public_tests_stored": bool(row.get("public_tests")),
        "visible_requested_return": bool(expected),
        "visible_one_return_before_code": len(expected) == 1 and tail.count("<minsky_ret") == 1
        and tail.index("</minsky_ret>") < tail.find("```"),
        "prompt_two_python_blocks": len(codes) == 2,
        "prompt_second_block_parses": checks is not None,
        "prompt_second_block_has_assert": bool(checks and assertion_flags(checks)["has_assert_statement"]),
        "same_as_prompt_first_block": bool(codes and PYTHON.findall(tail)
                                           and codes[0].strip() == PYTHON.findall(tail)[-1].strip()),
        "failure_rc_in_prompt": bool(re.search(r"\(rc=-?[1-9]\d*\)", prompt)),
    }


def observe(row, info):
    response, b = row["response"], row["bucket"]
    raw_tail = response.rsplit("</think>", 1)[-1].strip() if "</think>" in response else ""
    tail = raw_tail
    for marker in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<eos>", "</s>"):
        tail = tail.replace(marker, "")
    tail = tail.strip()
    flags = {
        "regular_boundary": info["regular_boundary"],
        "empty_visible_tail": not tail,
        "literal_return_anywhere": "<minsky_ret" in response,
        "literal_return_visible": "<minsky_ret" in tail,
        "literal_return_hidden": "<minsky_ret" in response.partition("</think>")[0],
        "response_chat_or_tool_marker": bool(CONTROL.search(response)),
        "response_code_fences_unbalanced": tail.count("```") % 2 != 0,
        "response_synthetic_review_prefix": info["synthetic_review"],
        "response_raw_execution_marker": bool(re.search(
            r"Traceback \(most recent call last\):|\brc=-?\d+ stdout=|\[step \d+\] worker=", response)),
        "response_has_control_push_or_pop": bool(re.search(r"<minsky_(?:push|pop)\b", response)),
        "source_has_segment_masks": bool(row.get("segments") or row.get("loss_mask")),
        "prompt_chat_or_tool_marker": bool(CONTROL.search(row["prompt"])),
    }
    if b in NUMERIC:
        group = "numerical"
        flags.update(numeric_flags(row, tail))
    elif b in CLI or b == DISK:
        group = "disk_fix" if b == DISK else "cli"
        flags.update(cli_flags(row, tail, CLI.get(b, "h_term")))
    else:
        return "other", flags, ""
    blocks = PYTHON.findall(tail)
    code = blocks[-1].strip() if blocks else ""
    tree = parse(code) if code else None
    flags.update({
        "visible_code": bool(code),
        "multiple_visible_code_blocks": len(blocks) > 1,
        "last_code_ast_parses": tree is not None,
        "last_code_unparseable": bool(code) and tree is None,
        "last_code_contains_assert_substring": "assert" in code,
    })
    fingerprint = ""
    if tree is not None:
        fingerprint = sha(ast.dump(tree).encode())
        flags.update(assertion_flags(tree))
        exits = [n.value for n in tree.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                 and ast.unparse(n.value.func) in ("exit", "quit", "sys.exit", "os._exit")]
        flags["last_code_module_exit_syntax"] = bool(exits)
        flags["last_code_module_success_exit_syntax"] = any(
            not e.keywords and (not e.args or (len(e.args) == 1 and isinstance(e.args[0], ast.Constant)
                                              and e.args[0].value in (0, None))) for e in exits)
        flags["last_code_has_ellipsis_or_notimplemented"] = any(
            (isinstance(n, ast.Constant) and n.value is Ellipsis)
            or (isinstance(n, ast.Name) and n.id == "NotImplementedError") for n in ast.walk(tree))
    return group, flags, fingerprint


def duplicate_summary(items):
    """Measure exact string collisions and code tree matches without listing affected rows."""
    out = {}
    for name in ("rendered_input", "response", "code_ast"):
        groups = collections.defaultdict(list)
        for it in items:
            if it[name]:
                groups[it[name]].append(it)
        repeats = [g for g in groups.values() if len(g) > 1]
        out[name] = {
            "observations": sum(map(len, groups.values())),
            "repeated_groups": len(repeats),
            "rows_in_repeated_groups": sum(map(len, repeats)),
            "train_validation_shared_groups": sum(
                {"train", "validation"} <= {it["partition"] for it in g} for g in repeats),
        }
        if name == "rendered_input":
            out[name].update(
                different_response_groups=sum(len({it["response"] for it in g}) > 1 for g in repeats),
                different_numeric_reference_groups=sum(
                    len({it["reference"] for it in g if it["reference"] is not None}) > 1
                    for g in repeats),
            )
    return out


def run():
    raw = DATA.read_bytes()
    if sha(raw) != DATA_SHA or sha(HELPER.read_bytes()) != HELPER_SHA:
        raise ValueError("Unexpected training file or tokenizer utility")
    sys.path.insert(0, str(HELPER.parent))
    # Only these tokenizer routines are used. Do not invoke the historical
    # experiment audit, which has a broader input set.
    from audit_training import CAP, SEED, lengths, tokenizer

    tok, templates, meta = tokenizer(BASE, GGUF)
    rows = json.loads(raw)
    families = sorted({r["family_id"] for r in rows})
    random.Random(SEED).shuffle(families)
    val = set(families[:max(12, len(families) // 10)])
    stats = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    teachers = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    buckets = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    identities = collections.defaultdict(list)
    items = []
    for r in rows:
        info = lengths(r, tok, templates)
        split = "validation" if r["family_id"] in val else "train"
        partition = split if info["kept"] else split + "_over_cap"
        identities[partition].append(r["family_id"])
        group, flags, code_hash = observe(r, info)
        counts = dict(rows=1, masked_prompt_tokens=info["tokens"] - info["target_tokens"],
                      response_tokens_including_eos=info["target_tokens"],
                      tokens_before_close_regular=info["before_close_tokens_if_regular"],
                      **{key: int(value) for key, value in flags.items()})
        for target in ("source", partition):
            for category in ("all", group):
                acc = stats[category][target]
                acc.update(counts if category != "all" else {
                    k: counts[k] for k in (
                        "rows", "masked_prompt_tokens", "response_tokens_including_eos",
                        "tokens_before_close_regular", "regular_boundary", "empty_visible_tail",
                        "literal_return_anywhere", "literal_return_visible", "literal_return_hidden",
                        "response_chat_or_tool_marker", "prompt_chat_or_tool_marker",
                        "response_code_fences_unbalanced", "response_raw_execution_marker",
                        "response_synthetic_review_prefix", "response_has_control_push_or_pop",
                        "source_has_segment_masks")})
                teachers[category][target][r["teacher"]] += 1
            buckets[r["bucket"]][target].update(counts)
        prefix = [r["system"].strip(), r["prompt"].strip()]
        items.append({"rendered_input": sha(json.dumps(prefix).encode()), "partition": partition,
                      "response": sha(r["response"].encode()), "code_ast": code_hash,
                      "reference": r.get("gold_float")})
    return {
        "method": "Training-only static inspection. No model, teacher or solver calls. No row selection.",
        "python": sys.version.split()[0], "seed": SEED, "historical_cap": CAP,
        "audit_sha256": sha(Path(__file__).read_bytes()),
        "training_source_sha256": DATA_SHA, "tokenizer_helper_sha256": HELPER_SHA, "tokenizer": meta,
        "source_code_sha256": {f: sha((AA / f).read_bytes()) for f in BUILDERS},
        "unique_families": len(families),
        "partition_families_sha256": {p: sha(json.dumps(sorted(ids), separators=(",", ":")).encode())
                                      for p, ids in identities.items()},
        "duplicates": duplicate_summary(items),
        "counts": stats, "teachers": teachers, "by_bucket": buckets,
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
