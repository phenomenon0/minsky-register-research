"""Descriptive input overlap only. No answer fields, grading, filtering or model calls."""

from collections import Counter, defaultdict
import hashlib
import json
import re
import unicodedata

from inventory import HERE, RUN, path, require


def words(text):
    return re.findall("[a-z0-9]+", text.lower())


def windows(tokens):
    return {" ".join(tokens[i:i + 13]) for i in range(len(tokens) - 12)}


def canonical(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def measure(sources, targets):
    # Index only the requested prompts. A coverage maximum comes from one source at a time.
    queries, index = [], defaultdict(list)
    for group, texts in targets.items():
        for text in texts:
            grams = windows(words(text))
            for marker in grams:
                index[marker].append(len(queries))
            queries.append((group, canonical(text), len(grams)))
    summary = {}
    unique_targets = {s: [i for i in ids if sum(queries[i][0] == queries[j][0] for j in ids) == 1]
                      for s, ids in index.items()}
    for source, texts in sources.items():
        exact = set()
        strongest = Counter()
        occurrences = Counter()
        for text in texts:
            exact.add(canonical(text))
            shared = windows(words(text)) & index.keys()
            occurrences.update(shared)
            hits = Counter(i for marker in shared for i in index[marker])
            for i, n in hits.items():
                strongest[i] = max(strongest[i], n)
        specific = {i for s, n in occurrences.items() if n == 1 for i in unique_targets[s]}
        corpus = "\0".join(exact)
        stats = {}
        for i, (group, text, count) in enumerate(queries):
            agg = stats.setdefault(group, [0, 0, 0.0, 0, 0])
            agg[0] += int(text in exact)
            agg[1] += int(strongest[i] > 0)
            if count:
                agg[2] = max(agg[2], round(strongest[i] / count, 4))
            agg[3] += int(i in specific)
            agg[4] += int(text in corpus)
        summary[source] = {key: value for key, value in stats.items() if any(value)}
    return {
        "source_counts": {k: len(v) for k, v in sources.items()},
        "target_counts": {k: len(v) for k, v in targets.items()},
        "targets_shorter_than_13_words": dict(Counter(k for k, _, n in queries if not n)),
        "nonzero": summary,
    }


def main():
    import pyarrow as pa

    hashes = json.loads((HERE / "manifest.json").read_bytes())["named_sha256"]

    def read(name):
        raw = path(name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == hashes[name], "Input differs from inventory")
        return raw

    def prompts(items, field="prompt"):
        out = [r[field] for r in items]
        require(out and all(s.strip() for s in out), "Missing prompt")
        return out

    def dataset(name):
        return json.loads(read(RUN + name + ".json"))

    train = {name: prompts(dataset(file)) for name, file in (
        ("v1", "e_exec_recover_train"), ("v2", "e_exec_recover_v2_train"),
        ("v3", "e_exec_recover_v3_pure_baseten"))}
    blind = dataset("blind_panel")
    dev = dataset("dev_panel")
    factual = prompts(dataset("factual_cal_panel"))
    pairs = json.loads(read("aa/recovery/state_pairs/panel.json"))
    controls = {
        "original": prompts([r for r in pairs if r["is_original"]]),
        "changed": prompts([r for r in pairs if not r["is_original"]]),
    }
    panel = {d: prompts([r for r in blind if r["domain"] == d]) for d in sorted({r["domain"] for r in blind})}
    cli = [r for r in blind if r["domain"] == "cli_repo"]
    problems = [s.rpartition("\n\nDerive carefully,")[0] for s in panel["sci_offline_py"]]
    require(all(problems), "Unknown science task template")
    cores = {"issue": prompts(cli, "issue"), "broken_module": prompts(cli, "buggy_code"),
             "science_without_instructions": problems}
    retention = {}
    earlier = {}
    for expert, suite, n in (("E_stem", "mmlu_pro_stem_eval", 60),
                             ("E_code", "livecodebench_lite_eval", 40)):
        bundle = json.loads(read("scratch/layer2b/" + expert + "_bundle.json"))
        items = bundle["eval_suites"][suite][:n]
        retention[expert + "_raw"] = prompts(items, "raw_question")
        retention[expert + "_rendered"] = prompts(items)
        earlier[expert + "_source_pool"] = prompts(bundle["sft_train"] + bundle["rlvr_train"])
    arrow, = (k for k in hashes if k.endswith("aa-omniscience-public-v1.1-test.arrow"))
    public = [q for b in pa.ipc.open_stream(pa.BufferReader(read(arrow))) for q in b.column("question").to_pylist()]
    report = {
        "method": ["target count with canonical whole-text equality",
                   "target count with one or more shared 13-word windows",
                   "maximum fraction of a target's distinct windows shared with one source",
                   "targets sharing a window found in just one source and one target in its group",
                   "targets found as entire canonical substrings of source prompts"],
        "zero_policy": "Missing target keys represent zero hits. A short target has no 13-word windows.",
        "training_to_evaluation": measure(train, {**panel, **controls, **retention, "public_factual": public,
                                                   "dev": prompts(dev), "factual_calibration": factual}),
        "visible_task_fragments": measure({**train, "dev": prompts(dev)}, cores),
        "related_pools_to_retention": measure(earlier, retention),
        "previous_panels_to_evaluation": measure(
            {"dev": prompts(dev), "factual_calibration": factual}, {**panel, **retention, "public_factual": public}),
        "original_blind_to_controls_and_retention": measure({"blind": prompts(blind)}, {**controls, **retention}),
    }
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
