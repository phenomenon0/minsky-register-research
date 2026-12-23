"""Reconstruct length effects on v3 using only the original training source."""
import json
from pathlib import Path
import random
from training import audit_training as a
root=Path('/mnt/storage/scratch-minsky-v2/aa_v5_exec_recover')
path=root/'e_exec_recover_v3_pure_baseten.json'
assert a.file_sha(path)=='c6b3d68475796db164805aeb50dda2e4f0742e7f998c5dc630f52f32d9a90bb4'
rows=json.loads(path.read_bytes())
wave=json.loads((root/'e_exec_recover_w3_pure_baseten_delta.json').read_bytes())
assert rows[-277:]==wave
new={x['family_id'] for x in wave}
fam=sorted(r['family_id'] for r in rows)
assert len(fam)==len(set(fam))==694
random.Random(a.SEED).shuffle(fam)
valid=set(fam[:69])
tok,templates,meta=a.tokenizer(Path('/mnt/storage/models/qwen35-9b-base'),Path.home()/'.cache/omm-aa-dec18/Qwen3.5-9B-Q8_0.gguf')
data=[]
for r in rows:
    d=a.lengths(r,tok,templates)
    assert d['regular_boundary']
    data.append((r['family_id'],r['bucket'],d['tokens'],d['before_close_tokens_if_regular']))
def sweep(name,which):
    items=[(n,t) for f,b,n,t in data if which(f,b)]
    def tally(k):
        kept=[i for i in items if i[0]<=k]
        return dict(rows=len(kept),input_plus_target_tokens=sum(n for n,t in kept),
                    before_close_tokens=sum(t for n,t in kept))
    return dict(count=len(items),peak=max(n for n,t in items),caps={str(k):tally(k) for k in (2048,4096,4608,6144,8192,12288,16384,32768)})
receipts={k:sweep(k,which) for k,which in {
    'train':lambda f,b:f not in valid,'validation':lambda f,b:f in valid,
    'new_train':lambda f,b:f not in valid and f in new,
    'new_cli_train':lambda f,b:f not in valid and b=='cli_withheld_v3',
    'new_repl_train':lambda f,b:f not in valid and b=='critpt_live_repl',
    'new_bash_train':lambda f,b:f not in valid and b=='bash_sci_kimi'}.items()}
assert receipts['train']['caps']['4608']['rows']==386 and receipts['validation']['caps']['4608']['rows']==41
print(json.dumps(dict(method='CPU What-if only. Original v3 20261218 family split. Keep complete ChatML prompt plus teacher answer and instruct EOS if needed. Counts and tokens per epoch. No truncation, grading, training, dataset edits or inference. A higher count is not proof of quality or feasibility.',source_sha256=a.file_sha(path),script_sha256=a.file_sha(Path(__file__)),lengths_sha256=a.file_sha(Path(a.__file__)),tokenizer=meta,results=receipts),indent=2))
