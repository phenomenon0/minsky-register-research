"""Check provenance and paired results before publishing an internal score table."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

from evaluate import HERE, CACHE, save
import execution
import local_q8
import retention
import remote_worker
from state_pairs import state_pairs
from replay_aa import paired

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def check_identity(arm, backend):
    if backend=="q8":
        dirs=list((CACHE/backend/arm).glob("*/config.json"))
        require(len(dirs)==1,f"Expected a single unambiguous Q8 configuration for {arm}")
        d=dirs[0].parent
        c=json.loads(dirs[0].read_bytes())
        require(local_q8._digest(c)==d.name and c["arm"]==arm, "Configuration identity changed")
        require(c["worker_sha256"]==sha(HERE/"local_q8.py"),"Q8 worker changed")
        require(c["model_sha256"]==local_q8.Q8_SHA and c["adapter_sha256"]==local_q8.ADAPTER_SHA.get(arm), "Mismatched arm")
        if arm!="stock":
            v=CACHE/"gguf"/f"{arm}.verification.json"
            require(sha(v)==c["verification_sha256"] and json.loads(v.read_bytes())["source_archive_sha256"]==remote_worker.ADAPTER_SHA256[arm],"Source adapter identity")
        files=[p for p in d.glob("*.json") if p.stem!="config"]
        byphase=Counter()
        for path in files:
            row=json.loads(path.read_bytes())
            require(row["key"]==path.stem and row["sha256"]==local_q8._digest([path.stem,row["result"]]),"Invalid cache row")
            byphase[row["phase"]]+=1
        return dict(config=d.name,worker=c["worker_sha256"],model=c["model_sha256"],adapter=c["adapter_sha256"],binary=c["binary_sha256"],commands=c["command"],cached_queries=byphase)
    metas=[]
    for path in (CACHE/backend/arm).glob('response_*.json'):
        response=json.loads(path.read_bytes())
        meta=response['metadata']
        request=path.with_name(path.name.replace("response_", "request_",1))
        require(response["request_sha256"]==sha(request) and response["arm"]==arm, "BF16 response mismatch")
        require(meta['adapter_sha256']==remote_worker.ADAPTER_SHA256.get(arm) and meta['worker_sha256']==sha(HERE/'remote_worker.py'),"BF16 config drift")
        metas.append({k:v for k,v in meta.items() if k!="forced_indices"} | {"revision":json.loads(request.read_bytes())["revision"]})
    require(metas and all(m==metas[0] for m in metas),"BF16 metadata mismatch")
    return metas[0]

def check_rows(arm, path, ids):
    doc=json.loads(path.read_bytes())
    test=doc['test']
    require(doc['arm']==arm and doc['backend']==path.parent.name and path.name==f"{arm}_{test}.json", "Unexpected receipt name")
    require(doc['prereg']==sha(HERE/"PREREG.sha256"),"Preregistration changed")
    items=doc['score']
    if test=="execution":
        for policy in ["flat","compact","live"]:
            obj=items[policy]
            require(obj['panel_sha256']==state_pairs.BLIND_SHA and obj["arm"]==arm and obj["policy"]==policy,"Wrong task set or arm")
            paired(obj,obj,ids)
    elif test=="pairs":
        panel=json.loads((HERE/"state_pairs/panel.json").read_bytes())
        require(len(items["records"])==32 and {r['family_id'] for r in items['records']}=={r['family_id'] for r in panel},"Wrong terminal pairs")
        require(items["both_correct"]+items["neither"]+items["original_only"]+items["counterfactual_only"]==16,"Incomplete terminal pairs")
        require(sum(r['correct'] for r in items['records'])==items['n_correct'],"Terminal score drift")
    elif test=="retention":
        for suite,model,split,n in (("mmlu60","E_stem","mmlu_pro_stem_eval",60),("lcb40","E_code","livecodebench_lite_eval",40)):
            rows=retention._load(model,split,n)
            require(items[suite]["items_sha256"]==retention._digest(rows),"Retention input mismatch")
            actual=items[suite]["records"]
            require(len(actual)==n and {x["id"] for x in rows}=={x["id"] for x in actual},"Retention row mismatch")
    else:
        raise ValueError(test)
    return items

def retention_delta(base,new):
    require(base['items_sha256']==new['items_sha256'], 'Retention item hashes differ')
    left={r['id']:r['correct'] for r in base['records']}
    right={r['id']:r['correct'] for r in new['records']}
    require(left.keys()==right.keys(), "Unmatched retention ids")
    delta=[int(right[k])-int(left[k]) for k in sorted(left)]
    rng=random.Random(2026)
    n=len(delta)
    boot=sorted(100*sum(rng.choice(delta) for _ in range(n))/n for _ in range(2000))
    return dict(n=n, stock=sum(left.values()),v3=sum(right.values()),
                delta_pp=round(sum(delta)*100/n,4),ci90_pp=[round(boot[i],4) for i in (100,1900)],
                wins=[k for k in left if right[k] and not left[k]], losses=[k for k in left if left[k] and not right[k]])

def summarize(backend):
    for directory in [HERE,HERE/'state_pairs']:
        subprocess.run(['sha256sum','-c','--quiet','PREREG.sha256'],check=True,cwd=directory)
    results=HERE/'results'/backend
    rows,digest=execution._load()
    require(digest==state_pairs.BLIND_SHA,"Unknown source panel")
    families={row['family_id']:row['domain'] for row in rows}
    by_arm={}
    summary={"method":"Qwen3.5-9B. Paired within one backend. Scores normalized by 10/15/10 for CLI/terminal/offline. Execution intervals resample IDs within domain, retention intervals resample IDs. Central 90%, 2000 replicates, seed 2026. Controls are diagnostic, not official AA results.",
             "backend":backend,"inputs":{},"arms":{},"provenance":{},"paired":{},"retention":{}}
    for arm in ["v3","stock","v1"]:
        data={}
        for path in sorted(results.glob(arm+"_*.json")):
            data[path.stem.split("_",1)[1]]=check_rows(arm,path,families)
            summary['inputs'][path.name]=sha(path)
        if not data:
            continue
        by_arm[arm]=data
        summary["provenance"][arm]=check_identity(arm,backend)
        row=summary["arms"][arm]={}
        if "pairs" in data:
            row['pairs']={k:v for k,v in data['pairs'].items() if k!='records'}
        for kind, obj in data.get("execution",{}).items():
            row[kind]={k:v for k,v in obj.items() if k not in ('records','panel_sha256','arm','policy')}
    require(by_arm,"No results")
    for a,b in (("stock","v3"),("stock","v1"),("v1","v3")):
        if not all('execution' in by_arm.get(arm,{}) for arm in (a,b)):
            continue
        x,y=(summary['provenance'][arm] for arm in (a,b))
        for key in ["worker","model","binary","revision","gpu","vllm","torch","transformers","model_config_sha256"]:
            require(x.get(key)==y.get(key),"Backend mismatch: "+key)
        for kind in ["flat","compact","live"]:
            entry=paired(by_arm[a]["execution"][kind],by_arm[b]["execution"][kind],families)
            summary["paired"][f"{b}_minus_{a}_{kind}"]=entry
    if all("retention" in by_arm.get(arm,{}) for arm in ("stock","v3")):
        for suite in ["mmlu60","lcb40"]:
            summary["retention"][suite]=retention_delta(*(by_arm[a]["retention"][suite] for a in ("stock","v3")))
    summary["pending"]=[f"{a}_{t}" for a in ("v3","stock","v1") for t in ("pairs","execution","retention") if (a!="v1" or t!="retention") and t not in by_arm.get(a,{})]
    save(results/"summary.json",summary)
    print(json.dumps({"arms":summary['arms'],"retention":summary["retention"],"pending":summary["pending"]},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("backend",choices=["q8","bf16"])
    summarize(parser.parse_args().backend)
