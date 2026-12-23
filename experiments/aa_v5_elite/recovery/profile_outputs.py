"""Descriptive format and token checks on the fixed Q8 first pass. Never regrade."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from evaluate import CACHE, HERE, save
import execution
import local_q8
from state_pairs import state_pairs

class Unavailable(Exception):
    pass

def offline(*args, **kwargs):
    raise Unavailable

def profile(arm):
    path,=(CACHE/'q8'/arm).glob('*/config.json')
    meta=json.loads(path.read_bytes())
    if local_q8._digest(meta)!=path.parent.name or meta['worker_sha256']!=local_q8._sha(HERE/'local_q8.py'):
        raise ValueError('Cache identity mismatch')
    gen=local_q8._Generate(None,meta,path.parent,None)
    local_q8._http=offline
    domains={}
    for row in execution._load()[0]:
        metrics=domains.setdefault(row["domain"],Counter())
        policy=dict(max_tokens=6144,rf_toks=256,temp=0.0,seed=2026)
        prompt=local_q8._prompt(execution.EXEC_RECOVER_SYSTEM_PROMPT,row['prompt'])
        text,n=gen._complete(prompt,5888,0.,2026,policy,'first')
        final,nt=gen([(execution.EXEC_RECOVER_SYSTEM_PROMPT,row['prompt'])],**policy)[0]
        vis=execution._visible(final)
        metrics.update(dict(items=1,reserve_used=int('</think>' not in text),budget_hit=int(nt==6144),
            visible=int(bool(vis)),python_fence=int(bool(re.findall(r"```(?:python|py)?\s*\n(.*?)```",vis,re.S))),
            final_marker=int("FINAL_ANSWER:" in vis),action_marker=int("FINAL_ACTION:" in vis),tokens=nt))
    return dict(config=path.parent.name,domains=domains)

def paired_format(backend,arm):
    path=HERE/'results'/backend/f'{arm}_pairs.json'
    if not path.exists():
        return None
    panel=json.loads((HERE/'state_pairs/prompts.json').read_bytes())
    if backend=='bf16':
        outputs={}
        for req in (CACHE/backend/arm).glob('request_*.json'):
            data=json.loads(req.read_bytes())
            response=req.with_name(req.name.replace('request_','response_'))
            if data['seed']!=2026 or data['max_tokens']!=6144 or data['temp']!=0 or not response.exists():
                continue
            payload=json.loads(response.read_bytes())
            if payload['request_sha256']!=local_q8._sha(req): raise ValueError('Bad request identity')
            for (system,prompt),(txt,nt) in zip(data['queries'],payload['outputs'],strict=True):
                if system==execution.EXEC_RECOVER_SYSTEM_PROMPT: outputs[prompt]=txt
        texts=[outputs[r['prompt']] for r in panel]
    else:
        cfg,=(CACHE/backend/arm).glob('*/config.json')
        gen=local_q8._Generate(None,json.loads(cfg.read_bytes()),cfg.parent,None)
        local_q8._http=offline
        texts=[t for t,n in execution._decode(gen,[r['prompt'] for r in panel],2026,0.0)]
    texts=[t.removesuffix('<|im_end|>').removesuffix('<|endoftext|>') for t in texts]
    rows=json.loads((HERE/'state_pairs/panel.json').read_bytes())
    replay=state_pairs.score(rows,{r['family_id']:txt for r,txt in zip(panel,texts,strict=True)})
    if replay['records']!=json.loads(path.read_bytes())['score']['records']:
        raise ValueError('Pair outcomes differ from frozen grader')
    totals=Counter()
    for txt in texts:
        tail=txt.rsplit('</think>',1)[-1]
        if state_pairs._parse_action(txt) is not None:
            category='parsed'
        elif txt.count('</think>')!=1:
            category='thinking_boundary'
        elif '```' in tail:
            category='unparsed_with_fence'
        elif 'FINAL_ACTION:' not in tail:
            category='missing_literal_marker'
        else:
            category='other_unparsed'
        totals[category]+=1
    return totals

def main():
    summary={"method":"Descriptive review only after first results. Counts on the identical original greedy generations. No score or gate changes. For state pairs, classify unparsed outputs by thinking boundary, presence of fence, missing label or remaining syntax, in that order.",
             "first_pass_q8":{},"state_pair_format":{}}
    for arm in ('stock','v3','v1'):
        if (CACHE/'q8'/arm).is_dir():
            try: summary['first_pass_q8'][arm]=profile(arm)
            except Unavailable: pass
        for backend in ('q8','bf16'):
            info=paired_format(backend,arm)
            if info:summary['state_pair_format'][f'{arm}_{backend}']=info
    save(HERE/'results'/'format.json',summary)
    print(json.dumps(summary))
if __name__=='__main__':
    main()
