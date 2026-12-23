"""Recompute completed Q8 or BF16 policies offline using isolated grading."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import json
import os
import subprocess
import sys
import execution as ex
from evaluate import HERE, CACHE, save, paired
from isolation import run_isolated_python
import local_q8 as q8

class Pending(Exception):
    pass

def offline(*args,**kwargs):
    raise Pending("Cache miss")

def q8_generator(arm):
    configs=list((CACHE/"q8"/arm).glob("*/config.json"))
    if not configs: return None, None
    if len(configs)!=1: raise ValueError("Ambiguous backend")
    d=configs[0].parent
    config=json.loads(configs[0].read_bytes())
    if q8._digest(config)!=d.name or config["worker_sha256"]!=q8._sha(HERE/"local_q8.py"):
        raise ValueError("Stale Q8 cache")
    q8._http=offline
    return q8._Generate(None,config,d,None),d.name

def bf16_generator(arm):
    import colab_backend as cb
    from summarize import check_identity
    meta=check_identity(arm,"bf16")
    if meta["revision"]!=cb.REVISION or meta["arm"]!=arm:
        raise ValueError("Unexpected BF16 configuration")
    worker=meta["worker_sha256"]
    directory=CACHE/"bf16"/arm

    def fetch(queries,**settings):
        req=dict(queries=queries,arm=arm,revision=cb.REVISION,worker=worker,**settings)
        raw=json.dumps(req,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
        digest=hashlib.sha256(raw).hexdigest()
        path=directory/f"response_{digest}.json"
        if not path.exists():
            raise Pending(digest)
        result=json.loads(path.read_bytes())
        if result["request_sha256"]!=digest or result["arm"]!=arm or len(result["outputs"])!=len(queries):
            raise ValueError("Unexpected BF16 batch")
        return [(text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>"),n)
                for text,n in result["outputs"]]

    return cb.cached_generate(directory,arm,cb.REVISION,worker,fetch),meta

def progress(arm,backend,dest):
    gen,config=(bf16_generator if backend=="bf16" else q8_generator)(arm)
    if gen is None: return
    rows,digest=ex._load()
    try:
        outputs=ex._decode(gen,[r["prompt"].strip() for r in rows],2026,0.0)
    except Pending:
        print(arm,"first pass incomplete")
        return
    first=[ex._public(r,text,nt,run_isolated_python) for r,(text,nt) in zip(rows,outputs,strict=True)]
    first_scores=[ex._grade(r,x,run_isolated_python) for r,x in zip(rows,first)]
    data={}
    for kind in ("first","flat","compact","live"):
        try:
            outcome=(first,[x.tokens for x in first],[1]*len(rows)) if kind=="first" else ex._followup(kind,rows,first,gen,run_isolated_python)
        except Pending:
            print(arm,kind,"incomplete")
            continue
        obj=ex._summary(kind,arm,rows,digest,outcome,first_scores,first,run_isolated_python)
        data[kind]=obj
        counts={k:round(v*16) for k,v in obj['domain_rates'].items()}
        print(arm,kind,obj['weighted_primary'],counts,dict(Counter(r["reason"] for r in obj["records"] if not r["correct"])),flush=True)
    dest.mkdir(parents=True,exist_ok=True)
    final=HERE/"results"/backend/f"{arm}_execution.json"
    if final.is_file():
        original=json.loads(final.read_bytes())["score"]
        for kind in ("flat","compact","live"):
            if original[kind]!=data[kind]:
                raise ValueError("Disagreement with original "+arm+" "+kind)
        print(arm,"all replayed grades verified")
    save(dest/f"{arm}.json",{"arm":arm,"configuration":config,"prereg":q8._sha(HERE/"PREREG.sha256"),"policies":data})
    return config,data

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--bf16",action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    subprocess.run(["sha256sum","-c","--quiet","WORKERS.sha256"],cwd=HERE,check=True)
    for folder in (HERE,HERE/"state_pairs"):
        subprocess.run(["sha256sum","-c","--quiet","PREREG.sha256"],cwd=folder,check=True)
    if run_isolated_python("print(40+2)")[:2]!=(0,"42"):
        raise RuntimeError("Isolation unavailable")
    if args.bf16:
        dest=HERE/"results"/"progress_bf16"
        x,stock=progress("stock","bf16",dest)
        y,v3=progress("v3","bf16",dest)
        for key in x.keys()|y.keys():
            if key not in ("arm","merged","adapter_sha256") and x.get(key)!=y.get(key):
                raise ValueError("BF16 mismatch "+key)
        ids={r["family_id"]:r["domain"] for r in ex._load()[0]}
        comparisons={k:paired(stock[k],v3[k],ids) for k in stock if k in v3}
        save(dest/"paired.json",comparisons)
        for k,val in comparisons.items():
            print(k,val["delta_pp"],val["ci90_pp"])
    else:
        for arm in ("v3","stock","v1"):
            progress(arm,"q8",HERE/"results"/"progress")
