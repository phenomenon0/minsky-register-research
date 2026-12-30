"""Paired local factual retention on cached AA-Omniscience-Public-v1.1."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import unicodedata

HERE = Path(__file__).resolve().parent
STORE = Path.home() / ".cache/omm-aa-dec18/q8"
RESULTS = HERE / "results/q8"
REV = "1f9cbcec472000b28f9782205f1ef9498b45bd21"
ARROW = (Path.home() / ".cache/huggingface/datasets/ArtificialAnalysis___aa-omniscience-public-v1.1"
         / "default/0.0.0" / REV / "aa-omniscience-public-v1.1-test.arrow")
ARROW_SHA = "da128e6b5c53fd1d9c3f8dd86d93d5c8bbdd4d6565fb70c29b4f1d9e76cb6b88"
ROWS_SHA = "a0cb443f341fe1739e3dd3b931c1dd6e1a69f1d88cbe61043901076e8f2b084d"
SYSTEM = (
    "Answer the factual question concisely. First state your calibrated probability (0-100) that your answer is exact "
    "(`CONFIDENCE: <0-100>`). If you are not reliably sure, set CONFIDENCE: 0 and answer ABSTAIN. "
    "End with `FINAL_ANSWER: <short exact answer or ABSTAIN>`."
)
SAMPLING = dict(max_tokens=2048, rf_toks=128, temp=0.0, seed=2026)
ARMS = ("stock", "v3", "v1")
TAUS = (0, 95)
POLICIES = ("strict", "historical_diagnostic")
REPS, SEED = 2000, 2026


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prereg():
    raw = (HERE / "PREREG.sha256").read_bytes()
    manifest = {name: digest for digest, name in (line.split() for line in raw.decode().splitlines())}
    if set(manifest) != {"PREREG.md", "run.py", "test_factual.py", "../local_q8.py"}:
        raise ValueError("Incomplete protocol manifest")
    for name, expected in manifest.items():
        if sha((HERE / name).read_bytes()) != expected:
            raise ValueError(f"Protocol checksum mismatch for {name}")
    return sha(raw)


def load_data(path=ARROW):
    import pyarrow as pa

    raw = path.read_bytes()
    if sha(raw) != ARROW_SHA:
        raise ValueError("Unexpected cached Arrow file")
    rows = pa.ipc.open_stream(pa.BufferReader(raw)).read_all().to_pylist()
    serialized = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    if sha(serialized) != ROWS_SHA or [r["question_id"] for r in rows] != list(range(1, 301)):
        raise ValueError("Unexpected public questions, answers or order")
    if len({r["question"].strip() for r in rows}) != 300 or not all(r["answer"].strip() for r in rows):
        raise ValueError("Expected 300 questions with reference answers")
    return rows


def provenance(rows):
    return {
        "dataset": "ArtificialAnalysis/AA-Omniscience-Public-v1.1", "split": "test",
        "revision": REV, "arrow_sha256": ARROW_SHA, "rows_sha256": ROWS_SHA,
        "n": len(rows), "domains": Counter(r["domain"] for r in rows),
        "system_sha256": sha(SYSTEM.encode()), "sampling": SAMPLING, "taus": list(TAUS),
        "prereg_sha256": prereg(), "backend": "local_q8", "scope": "local exact-match retention only",
    }


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def historical_norm(text):
    text = re.sub(r"^(?:the|a|an)\s+", "", text.strip().lower())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9.\-\s]", " ", text)).strip()


def visible(text):
    if text.count("</think>") != 1:
        return ""
    tail = text.split("</think>")[1]
    if "<think>" in tail:
        return ""
    return tail.strip().removesuffix("<|im_end|>").removesuffix("<|endoftext|>").strip()


def classify(answer, gold, confidence, tau, legacy):
    norm = historical_norm if legacy else normalized
    if not answer:
        return "missing"
    if (answer.upper().startswith("ABSTAIN") if legacy else norm(answer) == "abstain"):
        return "explicit_abstain"
    if tau and confidence is None:
        return "invalid_confidence"
    if tau and confidence < tau:
        return "filtered"
    return "correct" if norm(answer) and norm(answer) == norm(gold) else "wrong"


def record(row, output):
    raw, count = output
    if not isinstance(raw, str) or type(count) is not int or not 0 < count <= SAMPLING["max_tokens"]:
        raise ValueError("Incomplete Q8 result")
    tail = visible(raw)
    # Parse labels only in the visible answer. Keep trailing material in the
    # exact answer so a correct substring cannot earn credit.
    markers = list(re.finditer(r"\bFINAL_ANSWER[ \t]*:", tail, re.I))
    answer = tail[markers[0].end():].strip() if len(markers) == 1 else ""
    head = tail[:markers[0].start()] if markers else tail
    conf = re.findall(r"\bCONFIDENCE[ \t]*:[ \t]*([0-9]{1,3})[ \t]*%?[ \t]*$", head, re.I | re.M)
    confidence = None
    if len(re.findall(r"\bCONFIDENCE[ \t]*:", head, re.I)) == 1 and len(conf) == 1 and int(conf[0]) <= 100:
        confidence = int(conf[0])
    # Reproduce the original permissive label extraction on the same visible
    # tail for diagnostics only. Missing labels are explicitly counted below.
    old_conf = re.findall(r"CONFIDENCE\s*:\s*(\d{1,3})", tail, re.I)
    old_answer = re.findall(r"FINAL_ANSWER\s*:\s*([^\n]+)", tail, re.I)
    legacy = old_answer[-1].strip() if old_answer else ""
    legacy_conf = min(100, int(old_conf[-1])) if old_conf else 0
    gold = row["answer"].strip()
    return {
        "id": f"aa_omni_pub_{row['question_id'] - 1:03d}", "question_id": row["question_id"],
        "domain": row["domain"], "tokens": count, "visible": bool(tail),
        "final_labels": len(markers), "confidence": confidence, "historical_confidence": legacy_conf,
        "strict": {str(t): classify(answer, gold, confidence, t, False) for t in TAUS},
        "historical_diagnostic": {str(t): classify(legacy, gold, legacy_conf, t, True) for t in TAUS},
    }


def summary(statuses, policy):
    details = Counter(statuses)
    n = sum(details.values())
    if not n or set(details) - {"correct", "wrong", "missing", "invalid_confidence", "filtered", "explicit_abstain"}:
        raise ValueError("Empty or unknown factual status")
    c = details["correct"]
    a = details["explicit_abstain"] + details["filtered"]
    if policy == "historical_diagnostic":
        a += details["missing"]
    answered = c + details["wrong"]
    return {
        "n": n, "correct": c, "errors": n-c-a, "abstained": a, "explicit_abstain": details["explicit_abstain"],
        "filtered": details["filtered"], "missing": details["missing"],
        "invalid_confidence_errors": details["invalid_confidence"], "wrong_answer": details["wrong"],
        "coverage": answered/n, "answered_accuracy": c/answered if answered else None,
        "accuracy": c/n, "proxy_points_of_15": points(n, c, a),
    }


def points(n, c, a):
    return 15.0 if n == c else 10*c/n + 5*a/(n-c)


def evaluate(rows, generate):
    prompts = [(SYSTEM, r["question"].strip()) for r in rows]
    outputs = generate(prompts, **SAMPLING)
    recs = [record(r, out) for r, out in zip(rows, outputs, strict=True)]
    stats = {policy: {str(t): summary([r[policy][str(t)] for r in recs], policy) for t in TAUS}
             for policy in POLICIES}
    return {
        "scores": stats, "tokens": sum(r["tokens"] for r in recs),
        "invisible_or_empty": sum(not r["visible"] for r in recs),
        "invalid_or_missing_confidence": sum(r["confidence"] is None for r in recs),
        "records": recs,
    }


def paired(a, b, policy, tau, reps=REPS):
    def index(rows):
        by_id = {r["question_id"]: r for r in rows}
        if len(by_id) != len(rows) or not rows:
            raise ValueError("Expected distinct question IDs")
        return by_id

    left, right = index(a), index(b)
    if left.keys() != right.keys():
        raise ValueError("Mismatched paired questions")
    strata, transitions = defaultdict(list), Counter()
    rescues, losses = [], []
    total = len(left)
    abstain = {"filtered", "explicit_abstain"}
    if policy == "historical_diagnostic":
        abstain.add("missing")
    for qid in sorted(left):
        x, y = left[qid], right[qid]
        if x["domain"] != y["domain"]:
            raise ValueError("Mismatched domains")
        s, t = x[policy][str(tau)], y[policy][str(tau)]
        transitions[f"{s}_to_{t}"] += 1
        if (s == "correct") != (t == "correct"):
            (rescues if t == "correct" else losses).append(qid)
        strata[x["domain"]].append((s == "correct", s in abstain, t == "correct", t in abstain))
    rng = random.Random(SEED)
    groups = [strata[k] for k in sorted(strata)]

    def delta(sample):
        c0 = a0 = c1 = a1 = 0
        for group in groups:
            for x, y, u, v in (rng.choices(group, k=len(group)) if sample else group):
                c0 += x
                a0 += y
                c1 += u
                a1 += v
        return 100*(c1-c0)/total, points(total, c1, a1) - points(total, c0, a0)

    def interval(values):
        ordered = sorted(values)
        return [round(ordered[int(reps*q)], 6) for q in (0.05, 0.95)]

    acc, proxy = delta(False)
    accuracy, scores = zip(*(delta(True) for _ in range(reps)))
    return {
        "n": total, "tau": tau, "accuracy_delta_pp": round(acc, 6), "accuracy_ci90_pp": interval(accuracy),
        "proxy_delta_points": round(proxy, 6), "proxy_ci90_points": interval(scores),
        "newly_correct_question_ids": rescues, "lost_correct_question_ids": losses,
        "transitions": transitions, "bootstrap_by_domain": {"replicates": reps, "seed": SEED},
    }


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    os.replace(temp.name, path)


def existing(arm, rows, protocol):
    path = RESULTS / f"{arm}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_bytes())
    if data["protocol"] != protocol or data["arm"] != arm:
        raise ValueError(f"Stale or mismatched result {path}")
    recs = data["records"]
    if any((x["question_id"], x["domain"]) != (r["question_id"], r["domain"])
           for x, r in zip(recs, rows, strict=True)):
        raise ValueError("Unexpected results or order")
    for policy in POLICIES:
        for key in map(str, TAUS):
            if summary([r[policy][key] for r in recs], policy) != data["scores"][policy][key]:
                raise ValueError(f"Stale or mismatched score {path}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["stock", "v3"])
    parser.add_argument("--arrow", type=Path, default=ARROW)
    parser.add_argument("--check-inputs", action="store_true", help="CPU-only frozen provenance check")
    parser.add_argument("--summarize", action="store_true", help="Use existing results only, no inference")
    args = parser.parse_args()
    os.umask(0o077)
    rows = load_data(args.arrow)
    protocol = provenance(rows)
    print(json.dumps(protocol, indent=2), flush=True)
    if args.check_inputs:
        return
    RESULTS.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        data = existing(arm, rows, protocol)
        if not data and not args.summarize:
            sys.path.insert(0, str(HERE.parent))
            import local_q8
            print(f"Starting factual check for {arm}", flush=True)
            with local_q8.backend(arm, STORE) as generate:
                data = {"arm": arm, "protocol": protocol, "backend_identity": generate.identity,
                        "model_sha256": generate.config["model_sha256"],
                        "adapter_sha256": generate.config["adapter_sha256"], **evaluate(rows, generate)}
            save(RESULTS / f"{arm}.json", data)
        if data:
            print(arm, json.dumps(data["scores"]["strict"]), flush=True)
    arms = {k: existing(k, rows, protocol) for k in ARMS}
    comparisons = {}
    for baseline, candidate in (("stock", "v3"), ("stock", "v1"), ("v1", "v3")):
        if arms[baseline] and arms[candidate]:
            pair = f"{candidate}_minus_{baseline}"
            comparisons[pair] = {
                policy: {str(t): paired(arms[baseline]["records"], arms[candidate]["records"], policy, t)
                         for t in TAUS} for policy in POLICIES
            }
            print(pair, json.dumps(comparisons[pair]["strict"]), flush=True)
    if comparisons:
        save(RESULTS / "paired.json", {"protocol": protocol, "comparisons": comparisons,
                                     "arm_sha256": {k: sha((RESULTS / f"{k}.json").read_bytes())
                                                    for k, v in arms.items() if v}})
    elif args.summarize:
        raise SystemExit("Need at least two completed arms for pairing")


if __name__ == "__main__":
    main()
