import json,numpy as np
from core import graph,support,save,ROOT,OFFSETS
from coupled_certificate import verify

def case(seed):
    rng=np.random.default_rng(seed);x=np.zeros((12,2));x[:6]=OFFSETS
    x[:6]+=rng.uniform(-.5,.5,(6,2));x[6]=[-18+rng.uniform(-4,4),rng.uniform(4,13)]
    plan=dict(candidate=6,anchors=[1,2,4],slot=[-16,3])
    ends=(float(rng.choice([0.,.25,.5,.75])),1.)
    nominal=min(support(x,graph(plan,a)[0],plan) for a in ends)
    r=np.zeros(12);r[6]=rng.uniform(.25,2.)
    if seed%2==0:r[4]=rng.uniform(.03,.12)
    floor=nominal*rng.uniform(.45,.9)
    return dict(seed=seed,x=x.tolist(),radii=r.tolist(),plan=plan,ends=ends,floor=floor)

def main():
    rows=[]
    for s in range(33001,33013):
        c=case(s);q=verify(np.array(c['x']),c['radii'],c['plan'],c['ends'],c['floor'],max_cells=2047,time_budget=3.)
        rows.append(dict(case=c,result=q));print(s,q['root']['passes'],q['status'],q['cells'],round(q['wall_s'],3),flush=True)
    save(ROOT/'development.json',rows)
if __name__=='__main__':main()
