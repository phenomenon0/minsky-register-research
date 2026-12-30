"""Check all v3 source fields against the local evaluation corpus. Never scrub or train."""

import collections
import hashlib
import json
import re

import pyarrow as pa

from audit_inputs import Inputs, parser


ARROW_FIELDS = {
    "gpqa-diamond-test": "question",
    "aa-omniscience-public-v1.1-test": "question",
    "gdp.pdf-test": "prompt",
    "hle-diamond-test": "question",
    "hle-test": "question",
    "aa-briefcase-lite-train": "check_description",
}


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def markers(text):
    clean = normalize(text)
    if len(clean) >= 32:
        yield "prefix", clean[:120]
    words = clean.split()
    for i in range(len(words) - 12):
        yield "ngram", " ".join(words[i:i + 13])


def sources(src):
    for name in ("E_code", "E_stem", "E_math", "E_tools"):
        label = f"scratch/layer2b/{name}_bundle.json"
        for domain, items in src.read(label)["eval_suites"].items():
            yield "local:" + domain, label, [r.get("raw_question") or r.get("prompt") or "" for r in items]

    for name, col in ARROW_FIELDS.items():
        label = src.arrow(name)
        with pa.memory_map(str(src.path(label)), "r") as stream:
            yield name, label, [
                text for batch in pa.ipc.open_stream(stream) for text in batch.column(col).to_pylist()
            ]

    for repo in ("terminal-bench-science", "terminal-bench-3.0"):
        root = src.path(f"cache/hub/datasets--harborframework--{repo}/snapshots")
        snapshot, = root.iterdir()
        files = sorted(list(snapshot.rglob("instruction.md")) + list(snapshot.rglob("task.yaml")))
        label = "cache/" + snapshot.relative_to(src.paths["cache"]).as_posix()
        yield repo, label, [f.read_text(encoding="utf-8").strip() for f in files]


def synthetic_overlap(src, training):
    prompts = [normalize(r["prompt"]) for r in training]
    responses = [normalize(r["response"]) for r in training]
    ids = {r["family_id"] for r in training}
    panels = {}
    for name in ("dev_panel", "blind_panel", "factual_cal_panel"):
        data = src.aa(name)
        counts = {"n": len(data), "same_id": 0, "full_eval_in_training_prompt": 0,
                  "full_eval_in_training_response": 0}
        for item in data:
            text = normalize(item.get("prompt") or item.get("question") or "")
            if not text:
                raise ValueError(f"Empty evaluation text in {name}")
            counts["same_id"] += int((item.get("family_id") or item["id"]) in ids)
            counts["full_eval_in_training_prompt"] += int(any(text in s for s in prompts))
            counts["full_eval_in_training_response"] += int(any(text in s for s in responses))
        panels[name] = counts
    return panels


def check(args):
    src = Inputs(args)
    index = collections.defaultdict(set)
    corpus = {}
    for name, label, texts in sources(src):
        vals = [s for s in texts if s.strip()]
        if not vals or name in corpus:
            raise ValueError(f"Empty or duplicate suite {name}")
        data = json.dumps(vals, ensure_ascii=False).encode()
        corpus[name] = {
            "n": len(vals), "source": label, "text_sha256": hashlib.sha256(data).hexdigest()
        }
        for text in vals:
            for key in markers(text):
                index[key].add(name)

    training = src.aa("e_exec_recover_v3_pure_baseten")
    checked = collections.Counter()
    hits = {}
    for row in training:
        for field in ("system", "prompt", "response"):
            checked[field] += 1
            overlap = collections.Counter(
                name for key in set(markers(row[field])) for name in index.get(key, ())
            )
            if overlap:
                hits.setdefault(row["family_id"], {})[field] = dict(sorted(overlap.items()))

    panels = synthetic_overlap(src, training)
    return {
        "method": (
            "Check normalized prefixes (first 120 characters, minimum 32) or any stride-1 "
            "13-word run independently for system, prompt and response. For generated panels "
            "check IDs and full normalized prompt containment in training prompts or responses. "
            "This cannot exclude paraphrases, shared templates, private tests or topic overlap."
        ),
        "source_sha256": src.hashes,
        "corpus": corpus,
        "n_prompts": sum(d["n"] for d in corpus.values()),
        "ngram_count": sum(k[0] == "ngram" for k in index),
        "checked": checked,
        "v3_rows": len(training),
        "public_or_local_hits": hits,
        "synthetic": panels,
    }


if __name__ == "__main__":
    print(json.dumps(check(parser(__doc__).parse_args()), indent=2))
