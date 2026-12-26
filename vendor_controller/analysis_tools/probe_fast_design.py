"""Post-timed-study prototype checks. Static replay, not closed-loop evidence."""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import ROOT,save
from role_portfolio import proof_case
from interval_atoms_design import atoms as enclosed
from minorant_certificate import atoms as directional
from taylor_certificate import atoms as taylor
from exact_audit import ff
from fast_shared_design import verify
from residual_recheck import recheck

def read(p):return json.loads(p.read_text('utf8'))
def containment(case,a,model):
    AA,DD,dims=enclosed(case,a,model);EA,ED,exactdims=(directional if model=='directional_minorant' else taylor)(case,a,True);assert dims==exactdims
    total=0
    for (center,error,lo,hi),M in zip([AA]+DD,[EA]+ED):
        for i,row in enumerate(M):
            for j,z in enumerate(row):assert ff(lo[i,j])<=z<=ff(hi[i,j]),(model,a,i,j,float(z),lo[i,j],hi[i,j]);total+=1
    return total

def main():
    # Do not interfere with the actual100ms timed experiment.
    for phase in ['loaded_validation','mixed_validation']:
        path=ROOT/phase/'aggregate.json'
        if path.exists():assert read(path)['complete'] or (ROOT/phase/'aborted.json').exists()
        else:assert read(ROOT/'loaded_validation/aborted.json')['mixed_registration_cancelled_before_execution']
    cases=[];seen=set()
    for phase in ['development_role','loaded_validation','mixed_validation']:
        folders=sorted((ROOT/phase).glob('*/role_minorant'))
        for folder in folders:
            if not (folder/'gate_queries.json').exists() or not (folder/'summary.json').exists():continue
            queries=read(folder/'gate_queries.json')
            selected=[]
            for success in [False,True]:
                q=next((q for q in queries if q['certified']==success),None)
                if q:selected.append(q)
            for q in selected:
                mask=np.asarray(q['case']['plan']['edge_mask'],int)
                for graph in ['old','new','full']:
                    m=mask.copy()
                    if graph=='old':m[q['candidate'],:]=0;m[:,q['candidate']]=0
                    elif graph=='new':m[5,:]=0;m[:,5]=0
                    case=proof_case(q['case'],m);key=hashlib.sha256(json.dumps(case,sort_keys=True).encode()).hexdigest()
                    if key not in seen:seen.add(key);cases.append((phase,int(folder.parent.name),graph,case))
    rows=[];coefficients=0;checked=0
    for phase,seed,graph,case in cases:
        for model in ['taylor','directional_minorant']:
            try:
                coefficients+=sum(containment(case,a,model) for a in case['ends'])
                for dims in [6,9]:
                    start=time.perf_counter();q=verify(case,model,dims);wall=time.perf_counter()-start
                    checks=recheck(case,q) if q['certified'] else [];checked+=sum(r['matrices'] for r in checks)
                    rows.append(dict(phase=phase,seed=seed,graph=graph,model=model,dims=dims,certified=q['certified'],kernel_wall_s=wall,reason=q.get('reason'),current_proof_checks=checks))
            except ValueError as e:rows.append(dict(phase=phase,seed=seed,graph=graph,model=model,rejected_domain=str(e)))
        if len(rows)%40<4:print('PROTOTYPE_CASE',phase,seed,graph,len(rows),'PASS_CONTAINMENT',flush=True)
    out=dict(complete=True,valid=True,cases=len(cases),exact_coefficients_checked=coefficients,proof_matrices_rechecked=checked,rows=rows,
        scope='UNADOPTED static kernel prototype: exact Fraction containment for all tested coefficient entries, every candidate PASS independently rechecked. Does not certify physical boxes or count as vehicle completion. Old development cases are not pooled with fresh task statistics.')
    save(ROOT/'fast_prototype_checks.json',out);print('PROTOTYPE CHECK COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
