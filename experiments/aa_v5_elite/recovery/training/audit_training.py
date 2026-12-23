"""Reconstruct the three supervised execution runs without loading a model.

CPU only. No network, inference or candidate execution. Uses training data,
logs, SFT fields from existing receipts and archive metadata and hashes.
Raw model replies and prompt text are never written to the receipt.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import tarfile

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
import tokenizers


HERE = Path(__file__).resolve().parent
SOURCES = HERE.parents[1]
SEED, CAP = 20261218, 4608
EOS = 248046


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def json_hash(obj):
    return sha(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode())


def instruct_metadata(path, tok, merges_path):
    """Read only GGUF v3 key/value metadata. Compare token IDs and merge order."""
    with path.open("rb") as f:
        def number(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def string():
            return f.read(number("Q")).decode()

        numeric = "BbHhIif?XXQqd"
        check(f.read(4) == b"GGUF" and number("I") == 3, "Expected GGUF v3")
        number("Q")  # number of weight tensors, never accessed
        meta = {}
        for _ in range(number("Q")):
            key, kind = string(), number("I")
            if kind != 9:
                meta[key] = string() if kind == 8 else number(numeric[kind])
                continue
            elem, n = number("I"), number("Q")
            if elem != 8:
                f.seek(n * struct.calcsize("<" + numeric[elem]), 1)
            elif key == "tokenizer.ggml.tokens":
                vocab_size = tok.get_vocab_size()
                for i in range(n):
                    expected = tok.id_to_token(i) if i < vocab_size else f"[PAD{i}]"
                    check(string() == expected, f"Token mismatch at ID {i}")
                meta["n_vocab"] = n
            elif key == "tokenizer.ggml.merges":
                with merges_path.open(encoding="utf-8") as merges:
                    for i in range(n):
                        check(string() == merges.readline().rstrip("\n"), f"Wrong merge {i}")
                    check(not merges.read(1), "Trailing merges")
                meta["n_merges"] = n
            else:
                for _ in range(n):
                    string()
        size = f.tell()
        f.seek(0)
        meta["gguf_header_bytes"] = size
        meta["gguf_header_sha256"] = sha(f.read(size))
    return meta


def tokenizer(base, gguf):
    config = json.loads((base / "tokenizer_config.json").read_bytes())
    tok = tokenizers.Tokenizer.from_file(str(base / "tokenizer.json"))
    start = tok.get_vocab_size()
    for sid, spec in sorted(config["added_tokens_decoder"].items(), key=lambda kv: int(kv[0])):
        if tok.token_to_id(spec["content"]) is None:
            new = tokenizers.AddedToken(**spec)
            (tok.add_special_tokens if spec["special"] else tok.add_tokens)([new])
        check(tok.token_to_id(spec["content"]) == int(sid), "Inconsistent configured added token")
    # The historical tokenizer.json uses one string per merge. Compare it
    # against merges.txt line by line without building another vocabulary.
    with (base / "tokenizer.json").open(encoding="utf-8") as src, \
            (base / "merges.txt").open(encoding="utf-8") as merges:
        for line in src:
            if line.strip() == '"merges": [':
                break
        for i, rule in enumerate(merges):
            check(json.loads(next(src).strip().removesuffix(",")) == rule.rstrip("\n"), f"BPE rule {i}")
        check(next(src).strip() == "]", "Unexpected extra BPE rules")
    meta = instruct_metadata(gguf, tok, base / "merges.txt")
    ids = {s: tok.token_to_id(s) for s in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")}
    check(meta["tokenizer.ggml.pre"] == "qwen35", "Wrong pretokenizer")
    check(ids["<|im_end|>"] == meta["tokenizer.ggml.eos_token_id"] == EOS, "Wrong instruct EOS")
    check(ids["</think>"] == 248069, "Wrong think tag")
    templates = [meta["tokenizer.chat_template"], config["chat_template"]]
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    receipt = {
        "tokenizers": tokenizers.__version__, "jinja2": jinja2.__version__,
        "base_eos_not_used": config["eos_token"], "instruct_eos": EOS,
        "base_vocab_before_config": start, "matched_vocabulary": tok.get_vocab_size(),
        "matched_padding_ids": meta["n_vocab"] - tok.get_vocab_size(),
        "matched_bpe_merges": meta["n_merges"], "control_ids": ids,
        "gguf": gguf.name, "gguf_header_bytes": meta["gguf_header_bytes"],
        "gguf_header_sha256": meta["gguf_header_sha256"],
        "instruct_template_sha256": sha(templates[0].encode()),
        "base_template_sha256": sha(templates[1].encode()),
        "input_sha256": {p: file_sha(base / p) for p in ("tokenizer.json", "tokenizer_config.json", "merges.txt")},
    }
    return tok, [env.from_string(t) for t in templates], receipt


def lengths(row, tok, templates):
    system, user, answer = (row[k] for k in ("system", "prompt", "response"))
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    expected = (f"<|im_start|>system\n{system.strip()}<|im_end|>\n"
                f"<|im_start|>user\n{user.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n")
    for tpl in templates:
        text = tpl.render(messages=messages, add_generation_prompt=True, enable_thinking=True)
        check(text == expected, f"Chat template difference on {row['family_id']}")
    prompt_n = len(tok.encode(expected, add_special_tokens=False).ids)
    targets = tok.encode(answer, add_special_tokens=False).ids
    if not targets or targets[-1] != EOS:
        targets.append(EOS)
    regular = (answer.count("</think>") == 1 and "<think>" not in answer
               and bool(answer.split("</think>")[1].strip()))
    return {
        "tokens": prompt_n + len(targets), "target_tokens": len(targets),
        "kept": prompt_n + len(targets) <= CAP, "regular_boundary": regular,
        "before_close_tokens_if_regular": targets.index(248069) if regular else 0,
        "synthetic_review": answer.startswith("Reviewing retained evidence and prior execution outputs"),
        "literal_return_in_response": "<minsky_ret" in answer,
    }


def archive(path):
    """Stream hashes and inspect the safetensors JSON header only."""
    with tarfile.open(path, "r|gz") as tar:
        for entry in tar:
            if entry.name == "adapter_E_exec_recover/adapter_config.json":
                raw = tar.extractfile(entry).read()
                cfg = json.loads(raw)
            if entry.name != "adapter_E_exec_recover/adapter_model.safetensors":
                continue
            src = tar.extractfile(entry)
            size = src.read(8)
            header = src.read(struct.unpack("<Q", size)[0])
            h = hashlib.sha256(size + header)
            for block in iter(lambda: src.read(2**20), b""):
                h.update(block)
            specs = json.loads(header)
            specs.pop("__metadata__", None)
    check(cfg["base_model_name_or_path"] == "Qwen/Qwen3.5-9B", "Wrong model")
    check((cfg["r"], cfg["lora_alpha"], cfg["lora_dropout"]) == (64, 128, 0.05), "Wrong LoRA config")
    rows = Counter()
    for key, tensor in specs.items():
        module, part, _ = key.rsplit(".", 2)
        check(part in ("lora_A", "lora_B") and tensor["dtype"] == "F32", "Unexpected tensor")
        check(tensor["shape"][0 if part == "lora_A" else 1] == cfg["r"], "Rank mismatch")
        if part == "lora_A":
            check(f"{module}.lora_B.weight" in specs, "Missing B matrix")
            rows[module.rsplit(".", 1)[-1]] += 1
    check(set(rows) == set(cfg["target_modules"]) and sum(rows.values()) * 2 == len(specs), "Module mismatch")
    return {
        "name": path.name, "archive_sha256": file_sha(path), "config_sha256": sha(raw),
        "safetensors_sha256": h.hexdigest(), "f32_matrices": len(specs), "modules": rows,
        "parameters": sum(math.prod(v["shape"]) for v in specs.values()),
        **{k: cfg[k] for k in ("r", "lora_alpha", "lora_dropout", "peft_version", "base_model_name_or_path")},
    }


def training_log(path, run):
    records = []
    with path.open(encoding="utf-8") as src:
        for lineno, line in enumerate(src, 1):
            if line.startswith("[SFT SPLIT]"):
                records.append({"file": path.name, "lines": [lineno], "epochs": []})
            elif line.startswith("[SFT ENCODED]"):
                train, train_n, val, val_n = map(int, re.search(r"train=(\d+)/(\d+), val=(\d+)/(\d+)", line).groups())
                records[-1].update(train_kept=train, train_before=train_n, val_kept=val, val_before=val_n)
                records[-1]["lines"].append(lineno)
            elif line.startswith("[SFT E_exec_recover]"):
                ep, tl, vl = re.search(r"epoch=(\d+)/2 train_loss=([\d.]+) val_loss=([\d.]+)", line).groups()
                records[-1]["epochs"].append({"epoch": int(ep), "train_loss": float(tl), "val_loss": float(vl)})
                records[-1]["lines"].append(lineno)
    result = records[run]
    check(len(result["epochs"]) == 2, "Incomplete SFT history")
    result["min_val_epoch"] = min(result["epochs"], key=lambda x: x["val_loss"])["epoch"]
    return result


def load_sources(aa, real):
    def read(filename):
        return json.loads((aa / filename).read_bytes())

    w1 = read("e_exec_recover_train.json")
    w2 = read("e_exec_recover_wave2_delta.json")
    w3 = read("e_exec_recover_w3_pure_baseten_delta.json")
    quota = {"real_nemotron_terminal": 250, "real_swe_smith": 200, "real_hermes_tool": 150}
    extras = []
    seen = {r["family_id"] for r in w1 + w2}
    for r in json.loads(real.read_bytes()):
        b = r["bucket"]
        if quota.get(b, 0) and r["family_id"] not in seen:
            extras.append(r)
            seen.add(r["family_id"])
            quota[b] -= 1
    check(not any(quota.values()), "Insufficient HF trajectory rows")
    datasets = {"v1": w1, "v2": w1 + w2 + extras, "v3": w1 + w2 + w3}
    inputs = {
        "v1": ("e_exec_recover_train.json", read("build_receipt_train_distill.json")["train_distill"]["sha256"]),
        "v2": ("e_exec_recover_v2_train.json", read("build_receipt_wave2.json")["merged_sha256"]),
        "v3": ("e_exec_recover_v3_pure_baseten.json", read("build_receipt_w3_pure_baseten.json")["v3_sha256"]),
    }
    for version, rows in datasets.items():
        filename, expected = inputs[version]
        check(len(rows) == len({r["family_id"] for r in rows}), "Duplicate family IDs")
        check(file_sha(aa / filename) == expected == sha(json.dumps(rows, indent=2).encode()),
              f"{version} merged rows or builder hash differ")
    waves = {"wave1": w1, "wave2": w2, "wave3_real_subset": extras, "wave3_generated": w3}
    source_of = {r["family_id"]: w for w, group in waves.items() for r in group}
    return datasets, source_of


def world_state(rows):
    """Training-source precision check on terminal rows. No model or eval input."""
    paths = defaultdict(Counter)
    parity, labels = Counter(), Counter()
    valid = 0
    for r in rows:
        if r["bucket"] != "sci_terminal":
            continue
        p = r["prompt"]
        index = int(re.search(r"variant #(\d+)", p)[1])
        path, units = re.search(r"targeting `([^`]+)` in units `([^`]+)`", p).groups()
        job = re.search(r"JOB_ID=(\S+)", p)[1]
        action = r["world_state"]
        paths[path][action] += 1
        parity[("odd_" if index % 2 else "even_") + action] += 1
        labels[action] += 1
        tail = r["response"].rsplit("</think>", 1)[1]
        payload = json.loads(re.search(r"FINAL_ACTION:\s*(\{[^{}]*\})", tail)[1])
        if action == "POLL":
            valid += int(payload.get("job_id") == job and payload["action"] == action and "STATE=RUNNING" in p)
        else:
            values = [float(q) for q in re.findall(r"^[1-4],([\d.]+)$", p, re.M)]
            check(len(values) == 4, "Expected four CSV trials")
            valid += int(payload["action"] == action and payload["output_path"] == path
                         and payload["units"] == units and "STATE=COMPLETED" in p
                         and abs(payload["value"] - sum(values)/4) <= max(.001 * abs(sum(values)/4), 1e-6))
    return {
        "by_path": paths, "by_variant_parity": parity, "labels": labels, "matching_payloads": valid,
        "paths_with_both_actions": sum(len(v) > 1 for v in paths.values()),
    }


def tally(rows, tags):
    result = {"train": Counter(), "val": Counter()}
    for r in rows:
        sid = r["family_id"]
        split, info = tags[sid]
        counts = result[split]
        counts["before"] += 1
        counts["kept"] += int(info["kept"])
        counts["dropped"] += int(not info["kept"])
        if info["kept"]:
            counts["target_tokens"] += info["target_tokens"]
            counts["before_close_tokens_if_regular"] += info["before_close_tokens_if_regular"]
            counts["irregular_boundary"] += int(not info["regular_boundary"])
            for k in ("synthetic_review", "literal_return_in_response"):
                counts[k] += int(info[k])
    return result


def formats(rows):
    """Count visible markers, without compiling or running any candidate."""
    result = defaultdict(Counter)
    for r in rows:
        b = r["bucket"]
        tail = r["response"].rsplit("</think>", 1)[-1]
        result[b]["rows"] += 1
        for label, marker in (
            ("code_fence", "```python"), ("return_tag", "<minsky_ret"),
            ("final_answer", "FINAL_ANSWER:"), ("final_action", "FINAL_ACTION:"),
            ("final_api_action", "FINAL_API_ACTION:"), ("final_json", "FINAL_JSON:"),
        ):
            if marker in tail:
                result[b][label] += 1
        if b == "critpt_live_repl":
            code = re.search(r'h_repl_1">rc=(-?\d+)', r["prompt"])[1]
            result[b]["first_script_rc_" + code] += 1
    return result


def analyze(version, rows, wave, details, log):
    families = sorted(r["family_id"] for r in rows)
    random.Random(SEED).shuffle(families)
    held = set(families[:max(12, len(families) // 10)])
    tags = {fid: ("val" if fid in held else "train", details[fid]) for fid in families}
    summary = tally(rows, tags)
    groups = {}
    for name in ("bucket", "teacher", "wave", "bucket_teacher"):
        members = defaultdict(list)
        for r in rows:
            if name == "wave":
                key = wave[r["family_id"]]
            elif name == "bucket_teacher":
                key = r["bucket"] + " | " + r["teacher"]
            else:
                key = r[name]
            members[key].append(r)
        groups[name] = {key: {s: {k: v[k] for k in ("before", "kept", "dropped")}
                              for s, v in tally(group, tags).items()} for key, group in members.items()}
    by_split = {}
    for split in ("train", "val"):
        check(all(summary[split][k] == log[f"{split}_{k}"] for k in ("before", "kept")),
              f"Reconstructed {version} {split} counts differ from training log: {summary[split]}")
        split_rows = [r for r in rows if tags[r["family_id"]][0] == split]
        kept = [r for r in split_rows if details[r["family_id"]]["kept"]]
        by_split[split] = {
            "kept_families_sha256": json_hash(sorted(r["family_id"] for r in kept)),
            "dropped_families_sha256": json_hash(sorted(
                r["family_id"] for r in split_rows if not details[r["family_id"]]["kept"]
            )),
            "worldstate_after_cap": world_state(kept),
            "visible_markers_after_cap": formats(kept),
        }
    summary["train"]["updates_per_epoch"] = math.ceil(summary["train"]["kept"] / 8)
    summary["train"]["last_batch_rows"] = summary["train"]["kept"] % 8 or 8
    return {"rows": len(rows), "counts": summary, "by": groups, "split": by_split, "log": log}


def audit(args):
    aa = args.scratch / "aa_v5_exec_recover"
    real = args.scratch / "aa_v5_wave3_real/wave3_real_minsky_sft.json"
    datasets, wave = load_sources(aa, real)
    tok, templates, meta = tokenizer(args.tokenizer, args.gguf)
    all_rows = {r["family_id"]: r for rows in datasets.values() for r in rows}
    details = {fid: lengths(r, tok, templates) for fid, r in all_rows.items()}
    meta["families_rendered_by_both_templates"] = len(all_rows)
    meta["token_lengths_sha256"] = json_hash(sorted((k, v["tokens"], v["target_tokens"]) for k, v in details.items()))
    del tok
    runs = {}
    for version, rows in datasets.items():
        logfile = "part_a_then_b.log" if version == "v3" else "wave2_showdown.log"
        log = training_log(aa / logfile, int(version == "v2"))
        if version in ("v1", "v2"):
            filename = f"modal_step3_{version}_train_and_gate_receipt.json"
            history = json.loads((args.sources / "receipts" / filename).read_bytes())
            sft = history["sft_config"]
            check((sft["train_n"], sft["val_n"]) == (log["train_kept"], log["val_kept"]), "SFT counts")
            check(log["epochs"] == history["sft_history"], "SFT losses")
            log["also_matches"] = filename
            del history
        runs[version] = analyze(version, rows, wave, details, log)
        runs[version]["archive"] = archive(aa / f"adapter_E_exec_recover_{version}.tar.gz")
    v3 = datasets["v3"]
    selected = ("cli_repo", "sci_offline_py", "sci_terminal")
    v4 = {
        "file_present": (aa / "e_exec_recover_v4_onpolicy_score.json").exists(),
        "original_domain_filter": sum(r.get("domain") in selected and bool(r["prompt"]) for r in v3),
        "bucket_if_renamed": {b: sum(r["bucket"] == b for r in v3) for b in selected},
        "fields_present": Counter(k for r in v3 for k in r),
    }
    artifacts = [
        "e_exec_recover_train.json", "e_exec_recover_wave2_delta.json", "e_exec_recover_v2_train.json",
        "e_exec_recover_w3_pure_baseten_delta.json", "e_exec_recover_v3_pure_baseten.json",
        "build_receipt_train_distill.json", "build_receipt_wave2.json", "build_receipt_w3_pure_baseten.json",
        "wave2_showdown.log", "part_a_then_b.log",
    ]
    code = [
        "build_e_exec_recover_minsky.py", "build_wave2_aa_expansion.py", "build_wave3_pure_baseten_kimi.py",
        "grab_wave3_real_corpora.py", "modal_e_exec_recover_train_and_gate.py", "modal_onpolicy_9b_score_repair.py",
        "run_wave2_and_showdown.py", "run_part_a_then_b.py",
        "receipts/modal_step3_v1_train_and_gate_receipt.json", "receipts/modal_step3_v2_train_and_gate_receipt.json",
    ]
    return {
        "seed": SEED, "max_seq": CAP, "runs": runs, "tokenizer": meta, "v4": v4,
        "worldstate_before_split_and_cap": world_state(v3),
        "data_sha256": {p: file_sha(aa / p) for p in artifacts} | {real.name: file_sha(real)},
        "sources_sha256": {p: file_sha(args.sources / p) for p in code},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path("/mnt/storage/scratch-minsky-v2"))
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--tokenizer", type=Path, default=Path("/mnt/storage/models/qwen35-9b-base"))
    parser.add_argument("--gguf", type=Path, default=Path.home() / ".cache/omm-aa-dec18/Qwen3.5-9B-Q8_0.gguf")
    print(json.dumps(audit(parser.parse_args()), sort_keys=True, indent=2, allow_nan=False))
