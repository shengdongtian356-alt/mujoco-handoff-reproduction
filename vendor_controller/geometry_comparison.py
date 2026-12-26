"""New holdout: independent root, generic norm-SIVIA, directional position cover.

48 seeded geometries are separate from prior 34001 validation and development.
Worst-case real SDP feasibility is not inferred from random samples.
"""
import hashlib,json,time
import numpy as np
from core import ROOT,OFFSETS,graph,support,save
from certified_admission import admit
from generic_interval import verify as generic

def case(seed):
    rng=np.random.default_rng(seed);family=(seed-38001)%3
    x=np.zeros((12,2));x[:6]=OFFSETS+rng.uniform(-.5,.5,(6,2))
    x[6]=[-18+rng.uniform(-4,4),rng.uniform(4,13)]
    plan=dict(candidate=6,anchors=[1,2,4],slot=[-16,3]);ends=[float(rng.choice([0.,.25,.5,.75])),1.]
    nominal=min(support(x,graph(plan,a)[0],plan) for a in ends)
    r=np.zeros(12);r[6]=rng.uniform(.25,2.) if family!=2 else rng.uniform(.7,4.)
    if family==1:r[4]=rng.uniform(.03,.12)
    if family==2:r[4]=rng.uniform(.05,.4)
    floor=nominal*rng.uniform(.45,.9) if family!=2 else nominal*rng.uniform(.8,1.04)
    return dict(id=f'geometry_{seed}',seed=seed,family=['one_uncertain','two_uncertain','boundary'][family],
        x=x.tolist(),radii=r.tolist(),plan=plan,ends=ends,floor=float(floor))

def main():
    base=ROOT/'geometry_holdout';base.mkdir(exist_ok=True)
    if (base/'protocol.json').exists():raise RuntimeError('Frozen holdout exists')
    cases=[case(s) for s in range(38001,38049)]
    files=['core.py','support_certificate.py','coupled_certificate.py','exact_audit.py','certified_admission.py','generic_interval.py','geometry_comparison.py']
    save(base/'cases.json',cases)
    save(base/'protocol.json',dict(cases_sha256=hashlib.sha256((base/'cases.json').read_bytes()).hexdigest(),
        sources={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},max_cells=2047,soft_search_budget_s=2.,
        comparison='Same position domains, alpha intervals, floor, geometry, split heuristic. Generic baseline uses P >= P_nom - beta I. Not a complete published method.',
        provenance='Generator follows prior three families without retuning. Seeds38001-38048 unseen before source/input freeze.'))
    rows=[]
    for c in cases:
        # Alternate order to reduce timing-order bias; exact audit on every PASS.
        order=['generic','directional'] if c['seed']%2 else ['directional','generic']
        results={}
        for method in order:
            q=(generic(c) if method=='generic' else admit(c));save(base/'certificates'/f"{c['id']}_{method}.json",dict(case=c,result=q))
            results[method]={k:v for k,v in q.items() if k not in ['splits','leaves','discarded']}
        rows.append(dict(id=c['id'],family=c['family'],results=results));save(base/'results.json',dict(complete=False,rows=rows))
        print(c['id'],*(f"{m}:{results[m]['status']}/{results[m]['cells']}" for m in ['generic','directional']),flush=True)
    summary={}
    for method in ['generic','directional']:
        q=[r['results'][method] for r in rows]
        summary[method]=dict(n=len(q),PASS=sum(z['certified'] for z in q),FAIL=sum(z['status']=='FAIL' for z in q),
            UNKNOWN=sum(z['status']=='UNKNOWN' for z in q),root_PASS=sum(z['root']['passes'] for z in q),
            median_search_s=float(np.median([z['wall_s'] for z in q])),median_including_exact_s=float(np.median([z['total_with_exact_check_s'] for z in q])),
            median_cells=float(np.median([z['cells'] for z in q])),max_total_s=max(z['total_with_exact_check_s'] for z in q))
    summary['paired']=dict(directional_only=sum(r['results']['directional']['certified'] and not r['results']['generic']['certified'] for r in rows),
        generic_only=sum(r['results']['generic']['certified'] and not r['results']['directional']['certified'] for r in rows))
    save(base/'results.json',dict(complete=True,rows=rows,summary=summary));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
