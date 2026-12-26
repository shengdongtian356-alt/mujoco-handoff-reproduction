"""Posthoc fixed sampling: why a shared affine proof still cannot be found.

Negative rational quadratic of A0 obstructs THIS affine lower pencil even
with all vertices; it does not prove the actual nonlinear geometry unsafe.
"""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from taylor_certificate import atoms
from exact_audit import ff,matrix

def negative_quadratic(M):
    _,V=np.linalg.eigh(np.asarray(M,float));v=list(map(ff,V[:,0]));Q=sum(v[i]*M[i][j]*v[j] for i in range(len(v)) for j in range(len(v)))
    return dict(exact_negative=Q<0,exact_quadratic=str(Q),float_quadratic=float(Q),vector=list(map(float,v)))

def main():
    base=ROOT/'fresh_validation';a=json.loads((base/'aggregate.json').read_text('utf8'));assert a['complete'];rows=[]
    for r in a['results']:
        if r['mode']!='portfolio' or r['success']:continue
        f=base/str(r['seed'])/r['mode'];qs=json.loads((f/'gate_queries.json').read_text('utf8'))
        unknown=[q for q in qs if not q['search_certified'] and q['time']<=r['deadline']]
        ids=np.unique(np.linspace(0,len(unknown)-1,min(8,len(unknown)),dtype=int)) if unknown else []
        for j in ids:
            q=unknown[int(j)];c=q['case'];ends=[]
            for alpha in c['ends']:
                A,D,_=atoms(c,alpha,True);z=negative_quadratic(A)
                nominal=matrix(c,c['x'],[0.]*len(c['x']),alpha,.5);n=negative_quadratic(nominal)
                ends.append(dict(alpha=alpha,affine_center=z,declared_domain_center=n))
            rows.append(dict(seed=r['seed'],query_index=int(j),time=q['time'],alpha=q['alpha'],endpoints=ends))
    out=dict(complete=True,rows=rows,samples=len(rows),
        samples_with_affine_center_obstruction=sum(any(z['affine_center']['exact_negative'] for z in q['endpoints']) for q in rows),
        samples_with_declared_center_counterexample=sum(any(z['declared_domain_center']['exact_negative'] for z in q['endpoints']) for q in rows),
        scope='Posthoc <=8 evenly spaced unknown queries before deadline per failed portfolio world. Exact fixed-vector negativity; NOT full statistical classification of all queries. A0 obstruction is to same global Taylor lower pencil, not physical infeasibility. Nominal center counterexample is within declared POSITION box, not proof this position is dynamically reachable.')
    save(ROOT/'unknown_diagnosis.json',out);print('Unknown samples',len(rows),'affine center blocked',out['samples_with_affine_center_obstruction'],'declared geometry center fails',out['samples_with_declared_center_counterexample'],flush=True)

if __name__=='__main__':main()
