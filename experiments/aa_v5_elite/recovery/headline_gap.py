"""Map AA's rounded profiles to point contributions without filling missing scores."""
from pathlib import Path
import json,hashlib
src=Path(__file__).with_name('peer_profiles.json')
data=json.loads(src.read_bytes())
w={'AA-Briefcase v1.1':15,'AutomationBench-AA':5,'GDP.pdf v1.1':5,'FrontierCode-AA 2.0':15,'Terminal-Bench 4.1':10,'Terminal-Bench-Science 0.1':15,'FrontierPhysics':10,'AA-Omniscience v1.1 Accuracy':10,'AA-Omniscience v1.1 Non-Hallucination Rate':5,'HLE-Diamond':10}
assert sum(w.values())==100
def contribution(key,v):
    q=min(1,max(0,(v-500)/2000)) if key=='AA-Briefcase v1.1' else v/100
    return round(w[key]*q,6)
for model,o in data['profiles'].items():
    points={k:contribution(k,v) for k,v in o['components'].items()}
    o['points']=points
    o['modeled_total']=round(sum(points.values()),6) if points.keys()==w.keys() else None
    o['missing']=sorted(set(w)-set(points))
top=data['profiles']['kimi-k3-1-pro']
deltas={}
for model,o in data['profiles'].items():
    if o==top:continue
    diff={k:round(top['points'][k]-o['points'][k],6) for k in w if k in o['points']}
    gap=round(sum(diff.values()),6) if len(diff)==len(w) else None
    terms=round(sum(diff[k] for k in w if k.startswith('Terminal-Bench')),6) if all(k in diff for k in w if k.startswith('Terminal-Bench')) else None
    three=round(terms+diff['FrontierPhysics'],6) if terms is not None and 'FrontierPhysics' in diff else None
    deltas[model]=dict(kimi_minus_peer=diff,modeled_gap=gap,both_terminals=terms,execution_three=three,
      share_pct=round(100*three/gap,3) if gap else None,still_missing_after_three=round(gap-three,5) if gap else None)
data.update(profile_file_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),weights=w,peer_gaps=deltas)
print(json.dumps(data,indent=2))
