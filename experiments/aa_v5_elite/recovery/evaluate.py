"""Re-run the interrupted Qwen experiment without any training or teacher calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import execution
import isolation
import retention
from state_pairs import state_pairs
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "audit"))
from replay_aa import paired

CACHE = Path.home() / ".cache/omm-aa-dec18"

def save(path, obj):
    txt = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(txt)
    tmp.replace(path)

def run(args):
    os.umask(0o077)
    for d in (HERE, HERE / "state_pairs"):
        subprocess.run(["sha256sum", "--check", "PREREG.sha256"], cwd=d, check=True)
    store = CACHE / args.backend
    store.mkdir(parents=True, exist_ok=True)
    result = HERE / "results" / args.backend
    result.mkdir(parents=True, exist_ok=True)
    if args.backend == "q8":
        import local_q8 as module
    else:
        import colab_backend as module
    if "execution" in args.tests or "retention" in args.tests:
        rc, out, err, files = isolation.run_isolated_python("print(6*7)")
        if (rc, out) != (0, "42"):
            raise RuntimeError(f"Grade isolation unavailable {rc} {err}")
    for arm in args.arms:
        tests = [t for t in args.tests if not (result / f"{arm}_{t}.json").exists()]
        if not tests:
            continue
        with module.backend(arm, store) as generate:
            for test in tests:
                print(time.ctime(), arm, test, "running", flush=True)
                if test == "pairs":
                    requests = json.loads((HERE/"state_pairs/prompts.json").read_bytes())
                    outputs = generate([(execution.EXEC_RECOVER_SYSTEM_PROMPT, it["prompt"]) for it in requests],
                                       max_tokens=6144, rf_toks=256, seed=2026, temp=0.0)
                    completions = {r["family_id"]: txt.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
                                   for r, (txt, nt) in zip(requests, outputs, strict=True)}
                    scored = state_pairs.score(json.loads((HERE/"state_pairs/panel.json").read_bytes()), completions)
                    scored["toks"] = sum(n for _,n in outputs)
                    summary = {k:v for k,v in scored.items() if k != "records"}
                elif test == "execution":
                    scored = execution.run(generate, isolation.run_isolated_python, arm)
                    summary = {k: v["weighted_primary"] for k,v in scored.items()}
                else:
                    scored = retention.run(generate, isolation.run_isolated_python, arm)
                    scored["protocol"] = args.backend + ", visible finals, public-only retry, hidden tests after commit"
                    summary = [scored["mmlu60"]["pass_at_1"], scored["lcb40"]["final_hidden_acc"]]
                save(result / f"{arm}_{test}.json", {
                    "backend":args.backend,"arm":arm,"test":test, "prereg":hashlib.sha256((HERE/"PREREG.sha256").read_bytes()).hexdigest(),
                    "score":scored})
                print(time.ctime(), arm, test, summary, flush=True)
                compare(result)

def compare(directory):
    def read(name):
        return json.loads(name.read_bytes())["score"]
    arms = {p.name.split("_")[0]:read(p) for p in directory.glob("*_execution.json")}
    families = {it["family_id"]:it["domain"] for it in execution._load()[0]}
    comparisons = {}
    for a,b in (("stock","v3"),("stock","v1"),("v1","v3")):
        if a not in arms or b not in arms:
            continue
        for kind in ("flat","compact","live"):
            comparisons[f"{b}_minus_{a}_{kind}"] = paired(arms[a][kind],arms[b][kind],families)
    for a,values in arms.items():
        for kind in ("compact","live"):
            comparisons[f"{a}_{kind}_minus_flat"] = paired(values["flat"],values[kind],families)
    if comparisons:
        save(directory / "paired.json", comparisons)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("q8","bf16"),required=True)
    p.add_argument("--arms",nargs="+",choices=("stock","v1","v3"),default=["v3","stock","v1"])
    p.add_argument("--tests",nargs="+",choices=("pairs","execution","retention"),default=["pairs","execution"])
    run(p.parse_args())
