import sys,time,json,hashlib,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from geometry_comparison import case
from coupled_certificate import bound_check
from exact_audit import check,matrix as exact_matrix,ff
from independent_box import verify as box
from matrix_cube import verify as sdp,warmup
from benefit_pilots import adaptive_taylor
from certified_admission import admit
from mc_hierarchy import verify as hierarchy

def root(c):
    # Give ALL methods the same cheap realizable counterexample screen.
    # Nominal positions belong to every disk, and a rational negative quadratic
    # of the exact full pencil proves failure without treating an SDP refusal
    # as an infeasibility proof.
    for a in c['ends']:
        M=exact_matrix(c,c['x'],[0.]*len(c['x']),a,.5);e,V=np.linalg.eigh(np.asarray(M,float))
        if e[0]<-1e-9:
            v=list(map(ff,V[:,0]));value=sum(v[i]*M[i][j]*v[j] for i in range(len(v)) for j in range(len(v)))
            if value<0:return dict(certified=False,status='FAIL',counterexample=dict(position=c['x'],alpha=a,negative_exact_quadratic=str(value)),reason='exact_realizable_nominal_witness')
    ok,m,eta,v=bound_check(np.array(c['x']),np.array(c['radii']),c['plan'],c['ends'],c['floor'],optimized=True)
    q=dict(certified=ok,status='PASS' if ok else 'UNKNOWN',root={'passes':ok},margin=m,root_eta=[[int(i),int(j),float(a)] for (i,j),a in eta.items()] if isinstance(eta,dict) else float(eta))
    if ok:
        try:q['exact_audit']=check(c,q)
        except AssertionError:q.update(certified=False,status='UNKNOWN',reason='exact_root_not_valid')
    return q

def full(c,common):
    if common['certified']:return copy.deepcopy(common)
    start=time.perf_counter();q=adaptive_taylor(c)
    if q['certified']:return q
    return admit(c,max_cells=2047,time_budget=max(.001,2.-(time.perf_counter()-start)))

def main():
    base=ROOT/'strong_geometry';assert not (base/'protocol.json').exists(),'Frozen static phase exists'
    cs=[case(s) for s in range(44001,44049)]
    for c in cs:c.update(halfwidths=np.asarray(c['radii'])[:,None].repeat(2,axis=1).tolist(),domain='original position disks')
    names=['root','independent','matrix_cube','matrix_cube_partition','shared_full']
    save(base/'cases.json',cs);save(base/'protocol.json',dict(methods=names,cases_sha256=hashlib.sha256((base/'cases.json').read_bytes()).hexdigest(),
        scripts={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list(ROOT.glob('*.py'))+list((ROOT/'analysis_tools').glob('*.py'))},
        budget_s=2.,scope='Standalone geometry; same original position disks and their affine outer boxes. Matrix-cube and partial vertices use same nonlinear remainder. Partition baseline adds identical weak-mode variable priority and an exact dyadic cover. These48 cases do not count as vehicle tasks. All returned complete proofs and hard budget acceptance are separately reported.'))
    warmup();rows=[]
    for c in cs:
        before=time.perf_counter();common=root(c);commonwall=time.perf_counter()-before;qs={}
        order=names if c['seed']%2 else list(reversed(names))
        for name in order:
            before=time.perf_counter()
            if name=='root':q=copy.deepcopy(common);wall=commonwall
            else:
                if common['status']=='FAIL':q=copy.deepcopy(common)
                elif name=='independent':q=copy.deepcopy(common) if common['certified'] else box(c,True)
                elif name=='matrix_cube':q=copy.deepcopy(common) if common['certified'] else sdp(c,2.)
                elif name=='matrix_cube_partition':q=copy.deepcopy(common) if common['certified'] else hierarchy(c,2.)
                else:q=full(c,common)
                wall=time.perf_counter()-before+commonwall
            q.update(total_wall_s=wall,budget_accepted=bool(q['certified'] and wall<=2.));save(base/'proofs'/f"{c['id']}_{name}.json",dict(case=c,result=q))
            qs[name]={k:v for k,v in q.items() if k not in ['leaves','splits','pruned','discarded','endpoints']}
        rows.append(dict(id=c['id'],family=c['family'],results=qs));save(base/'results.json',dict(complete=False,rows=rows))
        print(c['id'],{m:qs[m]['status'] for m in names},flush=True)
    stats={m:dict(certified=sum(r['results'][m]['certified'] for r in rows),within_budget=sum(r['results'][m]['budget_accepted'] for r in rows),
            median_s=float(np.median([r['results'][m]['total_wall_s'] for r in rows]))) for m in names}
    save(base/'results.json',dict(complete=True,rows=rows,summary=stats));print(stats,flush=True)

if __name__=='__main__':main()
