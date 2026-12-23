"""Public-prompt Q8 replay. Keep only visible model replies in private storage."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import local_q8

STORE = Path.home() / ".cache/omm-aa-dec18"
PRIVATE = STORE / "omniscience_public"
REV = "1f9cbcec472000b28f9782205f1ef9498b45bd21"
SOURCE = Path.home() / ".cache/huggingface/hub/datasets--ArtificialAnalysis--AA-Omniscience-Public-v1.1/snapshots" / REV
README_SHA = "9590db711d360aa49c1aa86a71d234a7ae1715441eca5a1c3ad594e0522d954b"
CSV_SHA = "f4fbdd1ddf906d16b39899f7aaf1c96375135ac8f12ab83dd1dd41997b5cc0d7"
ARMS = ("stock", "v3")
POLICY = {"max_tokens": 2048, "rf_toks": 128, "temp": 0.0, "seed": 2026}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(data):
    return sha(canonical(data))


def verify(name, files):
    raw = (HERE / name).read_bytes()
    entries = {p: h for h, p in (s.split() for s in raw.decode().splitlines())}
    if entries.keys() != set(files):
        raise ValueError(f"Incomplete manifest {name}")
    for path, expected in entries.items():
        if sha((HERE / path).read_bytes()) != expected:
            raise ValueError(f"Frozen file changed {path}")
    return sha(raw)


def inputs(source=SOURCE):
    protocol = verify("PREREG.sha256", ("PREREG.md", "generate.py", "../local_q8.py"))
    readme = (source / "README.md").read_bytes()
    data = (source / "AA-Omniscience_dataset_public.csv").read_bytes()
    if sha(readme) != README_SHA or sha(data) != CSV_SHA:
        raise ValueError("Unexpected AA-Omniscience README or dataset")
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    for r in rows:
        r["question_id"] = int(r["question_id"])
    if [r["question_id"] for r in rows] != list(range(1, 301)) or any(not r["answer"].strip() for r in rows):
        raise ValueError("Incomplete or unordered public split")

    def template(key):
        # Read the triple-quoted literal without executing any dataset code.
        return re.search(key + r' = """(.*?)"""', readme.decode(), re.S)[1].strip()

    system = template("OMNISCIENCE_ANSWER_PROMPT")
    rubric = template("OMNISCIENCE_GRADER_TEMPLATE")
    spec = {
        "dataset": "ArtificialAnalysis/AA-Omniscience-Public-v1.1", "revision": REV,
        "readme_sha256": README_SHA, "csv_sha256": CSV_SHA, "rows_sha256": digest(rows),
        "system_sha256": sha(system.encode()), "rubric_sha256": sha(rubric.encode()),
        "n": len(rows), "domains": Counter(r["domain"] for r in rows),
        "generation": POLICY, "prereg_sha256": protocol,
    }
    return spec, rows, system, rubric


def private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise PermissionError(f"Expected a private directory at {path}")
    return path


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def completion(backend, prompt, cap):
    # Use the same socket, payload and validation as local_q8. Avoid that
    # helper's raw-response cache, since only visible answers may persist here.
    payload = {
        "prompt": prompt, "n_predict": cap, "temperature": POLICY["temp"], "seed": POLICY["seed"],
        "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0,
        "stop": ["<|im_end|>", "<|endoftext|>"], "cache_prompt": False, "stream": False,
    }
    result = local_q8._http(backend.sock, "/completion", payload)
    raw, count = result["content"], result["tokens_predicted"]
    if (result["truncated"] or not result["stop"] or result["stop_type"] not in ("eos", "word", "limit")
            or not isinstance(raw, str) or type(count) is not int or not 0 < count <= cap):
        raise RuntimeError("Incomplete public-prompt generation")
    return raw, count


def visible(raw):
    # The chat template already opened the thinking block. Fail closed for
    # missing, nested and ambiguous boundaries.
    if raw.count("</think>") != 1 or "<think>" in raw:
        return "", "invalid_boundary"
    answer = raw.split("</think>", 1)[1].strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()
    return answer, ("visible" if answer else "empty")


def answer(backend, spec, system, item):
    prompt = local_q8._prompt(system.format(domain=item["domain"], subtopic=item["subtopic"]), item["question"])
    key = digest([backend.identity, spec, item["question_id"], prompt])
    dst = private_dir(backend.directory / "omniscience_public") / f"{key}.json"
    if dst.exists():
        cached = json.loads(dst.read_bytes())
        result = cached["result"]
        if cached["sha256"] != digest([key, result]) or result["question_id"] != item["question_id"]:
            raise ValueError("Bad cached visible response")
        return result
    reserve = POLICY["rf_toks"]
    raw, n = completion(backend, prompt, POLICY["max_tokens"] - reserve)
    forced = "</think>" not in raw
    if forced:
        prefix = raw.removesuffix("<|im_end|>").removesuffix("<|endoftext|>") + "\n</think>\n"
        ending, extra = completion(backend, prompt + prefix, reserve)
        raw = prefix + ending
        n += extra
    text, state = visible(raw)
    result = {"question_id": item["question_id"], "answer": text, "boundary": state, "forced": forced, "tokens": n}
    save(dst, canonical({"result": result, "sha256": digest([key, result])}))
    return result


def load_arm(path, arm, spec, rows):
    obj = json.loads(path.read_bytes())
    if obj.pop("sha256") != digest(obj) or obj["protocol"] != spec or obj["arm"] != arm:
        raise ValueError(f"Stale arm record {path}")
    if obj["model_sha256"] != local_q8.Q8_SHA or obj["adapter_sha256"] != local_q8.ADAPTER_SHA.get(arm):
        raise ValueError("Unexpected model identity")
    for item, r in zip(rows, obj["records"], strict=True):
        if item["question_id"] != r["question_id"] or "<think>" in r["answer"] or "</think>" in r["answer"]:
            raise ValueError("Unexpected visible response")
    return obj


def collect(arm, spec, rows, template):
    dst = private_dir(private_dir(PRIVATE) / "sealed") / f"{arm}.json"
    if not dst.exists():
        with local_q8.backend(arm, STORE / "q8") as backend:
            with ThreadPoolExecutor(max_workers=local_q8.SLOTS) as pool:
                records = []
                for i, result in enumerate(pool.map(lambda r: answer(backend, spec, template, r), rows), 1):
                    records.append(result)
                    if i % 25 == 0:
                        print(f"{arm} {i}/{len(rows)}", flush=True)
            obj = {"protocol": spec, "arm": arm, "backend_identity": backend.identity, "records": records,
                   "model_sha256": backend.config["model_sha256"], "adapter_sha256": backend.config["adapter_sha256"]}
        save(dst, canonical(obj | {"sha256": digest(obj)}))
    stored = load_arm(dst, arm, spec, rows)
    print(arm, len(stored["records"]), "answers sealed", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--check-inputs", action="store_true", help="Check provenance only, no model load")
    args = p.parse_args()
    os.umask(0o077)
    spec, rows, system, _ = inputs()
    print(json.dumps(spec, indent=2), flush=True)
    if not args.check_inputs:
        for arm in args.arms:
            collect(arm, spec, rows, system)


if __name__ == "__main__":
    main()
