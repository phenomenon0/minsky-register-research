"""Split sealed answers into blind packets, collect four-way decisions and score."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
import random
import re

if __package__:
    from . import generate as gen
else:
    import generate as gen

HERE = gen.HERE
PACKETS = gen.PRIVATE / "review"
RESULTS = HERE / "results/q8"
REVIEWERS = (1, 2, 3)
GRADES = {"A": "CORRECT", "B": "INCORRECT", "C": "PARTIAL_ANSWER", "D": "NOT_ATTEMPTED"}
REPS, SEED = 2000, 2026


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate fields or decisions")
    return obj


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def review_stamp():
    return gen.verify("REVIEW.sha256", ("review.py", "test_public.py", "README.md", "PREREG.sha256"))


def prepare(rows, arms):
    """Keep the model lookup in memory. Distribute unique cases in hash order."""
    pending, assignments = {}, {}
    for arm in gen.ARMS:
        lookup = {}
        for item, rec in zip(rows, arms[arm]["records"], strict=True):
            qid = item["question_id"]
            reply = rec["answer"]
            if qid in lookup or qid != rec["question_id"] or reply != reply.strip():
                raise ValueError("Unexpected answer ID or surrounding whitespace")
            if not reply:
                lookup[qid] = ("empty", "D")
            elif reply == item["answer"].strip():
                lookup[qid] = ("exact", "A")
            else:
                opaque = gen.digest([qid, reply])
                case = {"id": opaque, "question": item["question"], "target": item["answer"],
                        "predicted_answer": reply}
                if pending.setdefault(opaque, case) != case:
                    raise ValueError("Case ID collision")
                lookup[qid] = ("review", opaque)
        assignments[arm] = lookup
    unique = [pending[key] for key in sorted(pending)]
    return {n: unique[n-1::len(REVIEWERS)] for n in REVIEWERS}, assignments


def sealed():
    protocol, rows, _, rubric = gen.inputs()
    arms = {a: gen.load_arm(gen.PRIVATE / "sealed" / f"{a}.json", a, protocol, rows) for a in gen.ARMS}
    cases, lookup = prepare(rows, arms)
    return protocol, rows, rubric, arms, cases, lookup


def packet_bytes(cases):
    return b"".join(gen.canonical(item) + b"\n" for item in cases)


def manifest(cases, rubric):
    return {
        "review_sha256": review_stamp(), "rubric_sha256": gen.sha(rubric.encode()),
        "packets": {str(n): {"n": len(cases[n]), "sha256": gen.sha(packet_bytes(cases[n]))} for n in REVIEWERS},
    }


def split():
    _, _, rubric, _, cases, _ = sealed()
    meta = manifest(cases, rubric)
    gen.private_dir(PACKETS)
    outputs = {f"packet-{n}.jsonl": packet_bytes(cases[n]) for n in REVIEWERS}
    outputs["rubric.txt"] = rubric.encode()
    outputs["manifest.json"] = gen.canonical(meta)
    for name, raw in outputs.items():
        target = PACKETS / name
        if target.exists() and target.read_bytes() != raw:
            raise ValueError("Refusing to replace a different set of blind packets")
    for name, raw in outputs.items():
        path = PACKETS / name
        if not path.exists():
            gen.save(path, raw)
    status()


def packet(n):
    """Review commands read only the blind directory and implementation hashes."""
    meta = read(PACKETS / "manifest.json")
    if meta["review_sha256"] != review_stamp() or gen.sha((PACKETS / "rubric.txt").read_bytes()) != meta["rubric_sha256"]:
        raise ValueError("Changed review code or rubric")
    raw = (PACKETS / f"packet-{n}.jsonl").read_bytes()
    stamp = meta["packets"][str(n)]
    if gen.sha(raw) != stamp["sha256"]:
        raise ValueError("Changed blind packet")
    items = [json.loads(line, object_pairs_hook=unique_fields) for line in raw.splitlines()]
    if len(items) != stamp["n"] or len({x["id"] for x in items}) != len(items):
        raise ValueError("Unexpected or repeated blind cases")
    path = PACKETS / f"decisions-{n}.json"
    decisions = {}
    if path.exists():
        obj = read(path)
        if obj["packet_sha256"] != stamp["sha256"] or obj.pop("sha256") != gen.digest(obj):
            raise ValueError("Changed decisions or mismatched packet")
        decisions = obj["labels"]
        if set(decisions) != {x["id"] for x in items[:len(decisions)]} or set(decisions.values()) - GRADES.keys():
            raise ValueError("Unexpected IDs or grades")
    return items, decisions, path, stamp["sha256"]


def show(n, start, limit):
    items, labels, _, _ = packet(n)
    start = len(labels) + 1 if start is None else start
    if start < 1 or limit < 1:
        raise ValueError("Use positive packet positions and limits")
    for pos, item in enumerate(items[start-1:start-1+limit], start):
        # One JSON object per line. Escape control characters in all untrusted text.
        print(pos, json.dumps({k: item[k] for k in ("question", "target", "predicted_answer")}))


def submit(n, start, end, letters):
    grades = "".join(letters.upper().split())
    if start < 1 or end < start or len(grades) != end-start+1 or set(grades) - GRADES.keys():
        raise ValueError("Expected one A, B, C or D per position in the inclusive range")
    with (PACKETS / f"decisions-{n}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        items, labels, path, stamp = packet(n)
        if start != len(labels)+1 or end > len(items):
            raise ValueError(f"Next position is {len(labels)+1}, packet length is {len(items)}")
        labels.update((item["id"], grade) for item, grade in zip(items[start-1:end], grades, strict=True))
        data = {"packet_sha256": stamp, "labels": labels}
        gen.save(path, gen.canonical(data | {"sha256": gen.digest(data)}))
        print(f"Reviewer {n} saved {len(labels)}/{len(items)} decisions")


def status():
    for n in REVIEWERS:
        items, labels, _, _ = packet(n)
        print(f"Reviewer {n} has {len(labels)}/{len(items)} decisions")


def decisions(cases, rubric):
    if read(PACKETS / "manifest.json") != manifest(cases, rubric):
        raise ValueError("Sealed cases differ from the distributed packets")
    joined = {}
    for n in REVIEWERS:
        items, labels, _, _ = packet(n)
        if items != cases[n] or len(labels) != len(items) or joined.keys() & labels.keys():
            raise ValueError(f"Incomplete, stale or duplicate decisions for reviewer {n}")
        joined.update(labels)
    return joined


def metrics(counts):
    if counts.keys() - GRADES.keys() or any(x < 0 for x in counts.values()):
        raise ValueError("Unknown labels or invalid counts")
    c, w, p, a = (counts.get(k, 0) for k in GRADES)
    n = c + w + p + a
    if not n:
        raise ValueError("Empty cohort")
    conditional = w/(n-c) if c < n else 0.0
    return {
        "omniscience_index": 100*(c-w)/n, "accuracy_pct": 100*c/n,
        "incorrect_pct": 100*w/n, "local_hallucination_pct": 100*conditional,
        "local_proxy_of_15": 10*c/n + 5*(1-conditional),
    }


def paired(records, reps=REPS):
    strata, transitions = defaultdict(list), Counter()
    wins, losses, seen = [], [], set()
    for r in sorted(records, key=lambda x: x["question_id"]):
        qid = r["question_id"]
        if qid in seen:
            raise ValueError("Duplicate question ID")
        seen.add(qid)
        x, y = r["stock"], r["v3"]
        strata[r["domain"]].append((x, y))
        transitions[GRADES[x] + "_to_" + GRADES[y]] += 1
        if (x == "A") != (y == "A"):
            (wins if y == "A" else losses).append(qid)
    groups = [strata[k] for k in sorted(strata)]
    rng = random.Random(SEED)

    def difference(sample):
        a, b = Counter(), Counter()
        for group in groups:
            for x, y in (rng.choices(group, k=len(group)) if sample else group):
                a[x] += 1
                b[y] += 1
        m0, m1 = metrics(a), metrics(b)
        return {k: m1[k] - m0[k] for k in m0}

    deltas = difference(False)
    samples = [difference(True) for _ in range(reps)]
    out = {}
    for k, value in deltas.items():
        values = sorted(rep[k] for rep in samples)
        out[k] = {"unit": "percentage_points" if k.endswith("_pct") else "points",
                  "delta": round(value, 6), "ci90": [round(values[int(q*reps)], 6) for q in (.05, .95)]}
    return {"n": len(seen), "bootstrap": {"replicates": reps, "seed": SEED, "stratum": "domain"},
            "metrics": out, "transitions": transitions, "newly_correct_question_ids": wins,
            "lost_correct_question_ids": losses}


def summarize(rows, lookup, labels):
    records = []
    for row in rows:
        qid = row["question_id"]
        rec = {"question_id": qid, "domain": row["domain"]}
        for arm in gen.ARMS:
            source, key = lookup[arm][qid]
            rec[arm] = labels[key] if source == "review" else key
            rec[arm + "_source"] = source
        records.append(rec)
    arms = {}
    for arm in gen.ARMS:
        counts = Counter(r[arm] for r in records)
        arms[arm] = {
            "n": len(records), "counts": {label: counts[code] for code, label in GRADES.items()},
            "grade_sources": Counter(r[arm + "_source"] for r in records), **metrics(counts),
        }
    return {"arms": arms, "v3_minus_stock": paired(records), "grade_codes": GRADES, "records": records}


def score():
    spec, rows, rubric, arms, cases, lookup = sealed()
    labels = decisions(cases, rubric)
    output = summarize(rows, lookup, labels)
    output["scope"] = "Local AA-Omniscience-Public-v1.1 reproduction with blinded local grading. No official score."
    output["protocol"] = spec
    output["review"] = manifest(cases, rubric) | {
        "unique_reviewed": len(labels), "decisions_sha256": gen.digest(labels),
    }
    for arm, blob in arms.items():
        output["arms"][arm].update({
            **{k: blob[k] for k in ("model_sha256", "adapter_sha256", "backend_identity")},
            "visible_receipt_sha256": gen.digest(blob),
            "boundaries": Counter(r["boundary"] for r in blob["records"]),
            "forced": sum(r["forced"] for r in blob["records"]), "tokens": sum(r["tokens"] for r in blob["records"]),
        })
    RESULTS.mkdir(parents=True, exist_ok=True)
    gen.save(RESULTS / "summary.json", json.dumps(output, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n")
    print(output["scope"])
    print(json.dumps({"arms": output["arms"], "paired": output["v3_minus_stock"]["metrics"]}, indent=2))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    for command in ("split", "status", "rubric", "score"):
        sub.add_parser(command)
    display = sub.add_parser("show")
    display.add_argument("reviewer", type=int, choices=REVIEWERS)
    display.add_argument("--start", type=int, help="1-based position, defaults to the next open case")
    display.add_argument("--limit", type=int, default=20)
    grade = sub.add_parser("submit")
    grade.add_argument("reviewer", type=int, choices=REVIEWERS)
    grade.add_argument("start", type=int)
    grade.add_argument("end", type=int)
    grade.add_argument("letters")
    args = parser.parse_args()
    if args.action == "split":
        split()
    elif args.action == "status":
        status()
    elif args.action == "rubric":
        packet(1)
        print((PACKETS / "rubric.txt").read_text())
    elif args.action == "show":
        show(args.reviewer, args.start, args.limit)
    elif args.action == "submit":
        submit(args.reviewer, args.start, args.end, args.letters)
    elif args.action == "score":
        score()


if __name__ == "__main__":
    main()
