import sys,json,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from exact_audit import check,positive_definite
from independent_box import geometry,matrix
from mc_hierarchy import audit_cover
from audit import exact_vertex

def main():
    start=time.perf_counter();base=ROOT/'strong_geometry';data=json.loads((base/'results.json').read_text('utf8'));assert data['complete'];checks=[]
    for path in sorted((base/'proofs').glob('*.json')):
        item=json.loads(path.read_text('utf8'));c,q=item['case'],item['result']
        if not q['certified']:continue
        if q.get('root',{}).get('passes') or 'splits' in q and 'discarded' in q:
            proof=check(c,q)
        elif 'root_box' in q:proof=audit_cover(c,q)
        elif q.get('method')=='independent box cone + Young bound':
            eta={(i,j):v for i,j,v in q['eta']};g=geometry(c);pivots=[positive_definite(matrix(c,a,eta,g,True)) for a in c['ends']];proof=dict(valid=True,min_exact_pivot=min(pivots),exact_endpoint_matrices=2)
        elif 'max_dims' in q:proof=dict(valid=True,exact_taylor_vertices=exact_vertex(c,q,all_vertices=True))
        else:
            # SDP's root-level witness: exact rational LDL on every inequality.
            from taylor_certificate import atoms
            from exact_audit import ff
            nchecks=0
            for a,p in zip(c['ends'],q['endpoints']):
                A,D,_=atoms(c,a,True);n=len(A);bounds=[[[ff(v) for v in row] for row in X] for X in p['bounds']]
                for X,d in zip(bounds,D):
                    for sign in [-1,1]:positive_definite([[X[i][j]+sign*d[i][j] for j in range(n)] for i in range(n)]);nchecks+=1
                positive_definite([[A[i][j]-sum(X[i][j] for X in bounds) for j in range(n)] for i in range(n)]);nchecks+=1
            proof=dict(valid=True,exact_SDP_inequalities=nchecks)
        checks.append(dict(file=path.name,result=proof));save(base/'audit.json',dict(complete=False,certificates=checks))
        print('exact/check',path.name,flush=True)
    save(base/'audit.json',dict(complete=True,certificates=checks,wall_s=time.perf_counter()-start,
        scope='Exact original-root/position-cover/independent-cone and static full-Taylor proofs; exact root-SDP inequalities; exact matrix-cube partition cover, whose individual SDP leaves retain online rational-atom residual proofs.'))
    print('AUDITED',len(checks),'static PASS certificates',flush=True)

if __name__=='__main__':main()
