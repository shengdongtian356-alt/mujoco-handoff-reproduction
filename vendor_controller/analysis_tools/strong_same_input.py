"""Posthoc strong same-input replay, separate from frozen task statistics.

A negative exact center Rayleigh quotient rules out ANY robust PSD verifier
using that affine lower model, not the original physical geometry.
Partitioned recentering can still succeed and is allowed a much larger budget.
"""
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import ROOT,save
from exact_audit import ff
from taylor_certificate import atoms
from residual_recheck import recheck
from online_mc_hierarchy import verify as cover,audit_cover
import matrix_cube

def center_obstruction(case):
    rows=[]
    for alpha in case['ends']:
        A,D,dims=atoms(case,alpha,True);v=np.linalg.eigh(np.asarray(A,float))[1][:,0];z=list(map(ff,v))
        quotient=sum(z[i]*A[i][j]*z[j] for i in range(len(z)) for j in range(len(z)))
        rows.append(dict(alpha=alpha,vector=v.tolist(),exact_quadratic=str(quotient),float_quadratic=float(quotient),negative=quotient<0))
    return dict(any_negative=any(r['negative'] for r in rows),endpoints=rows,
        scope='Any robust PSD certificate for this SAME Taylor affine lower model is impossible if its center is indefinite. This is not physical infeasibility or impossibility for recentered subdivisions or other nonlinear bounds.')

def independently_check_cube(case,q):
    converted=dict(q,atom_model='taylor',endpoints=[dict(z,selected_dims=[],other_bounds={str(i):x for i,x in enumerate(z['bounds'])}) for z in q['endpoints']])
    return recheck(case,converted)

def main():
    for phase in ['loaded_validation','mixed_validation']:assert json.loads((ROOT/phase/'aggregate.json').read_text('utf8'))['complete']
    w=json.loads((ROOT/'mechanism_witnesses.json').read_text('utf8'));rows=[];matrix_cube.warmup()
    fingerprint=hashlib.sha256(json.dumps([r['certificate_subgraph_case'] for r in w['rows']],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    for item in w['rows']:
        c=item['certificate_subgraph_case'];o=center_obstruction(c);q=matrix_cube.verify(c,time_limit=2.)
        q['within_total_2s']=bool(q['certified'] and q['wall_s']<=2.)
        checks=independently_check_cube(c,q) if q['certified'] else []
        # Partition is a stronger nonlinear adaptation, not excluded by the
        # center witness. Scope deliberately differs from the online100ms arm.
        part=cover(c,budget=2.);part['within_total_2s']=bool(part['certified'] and part['wall_s']<=2.)
        audit=audit_cover(c,part) if part['certified'] else None
        if part['certified']:
            for leaf in part['leaves']:
                if leaf['result'].get('method','').startswith('Ben-Tal'):independently_check_cube(leaf['case'],leaf['result'])
        rows.append(dict(seed=item['seed'],time=item['time'],proof_graph=item['proof_graph'],taylor_center=o,matrix_cube=q,checks=checks,partition=part,partition_audit=audit))
        save(ROOT/'strong_same_input.json',dict(complete=False,rows=rows))
    save(ROOT/'strong_same_input.json',dict(complete=True,rows=rows,case_sha256=fingerprint,scope='Posthoc SAME certified subgraph/position domain on first actual shared advancement in at most12 winning worlds. Geometric solver and witness-check budget2s; within_total_2s also requires actual measured total at most2s. Compilation and construction of the supplied physical box are excluded, strengthening this offline comparator relative to online100ms including the box. Independent secondary audit is outside the solver timing. Not additional randomized worlds and not a complete controller comparison. Unknown is not a mathematical impossibility.'))
    print('STRONG SAME INPUT',len(rows),'COMPLETE',flush=True)
if __name__=='__main__':main()
