"""Independent recorded-task and accepted-hold audit; no control rerun."""
import sys,json,time,math,itertools,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save,Settings,reference
from audit_closed_loop import audit,independent_support
from exact_audit import ff,positive_definite
from taylor_certificate import atoms
from residual_recheck import symmetric_exact

def exact_vertex(case,result,all_vertices=False):
    """Exact rational test of selected affine vertices and absolute witnesses.

    Full enumeration on ONE representative certificate; worst floating vertex
    exact check on other Taylor endpoint proofs. That difference is reported.
    """
    out=[]
    for a,q in zip(case['ends'],result['endpoints']):
        A,D,dims=atoms(case,a,True);n=len(A);chosen=q['selected_dims'];bounds={int(i):symmetric_exact(X) for i,X in q['other_bounds'].items()}
        base=[[A[i][j]-sum(X[i][j] for X in bounds.values()) for j in range(n)] for i in range(n)]
        witness_checks=[]
        for key,X in bounds.items():
            for sign in [-1,1]:witness_checks.append(positive_definite([[X[i][j]+sign*D[key][i][j] for j in range(n)] for i in range(n)]))
        signs=list(itertools.product([-1,1],repeat=len(chosen)))
        if not all_vertices:
            B=np.asarray(base,float);DD=np.asarray([D[i] for i in chosen],float)
            matrices=B[None]+np.einsum('vi,ijk->vjk',np.asarray(signs),DD) if chosen else B[None]
            signs=[signs[int(np.argmin(np.linalg.eigvalsh(matrices)[:,0]))]]
        pivots=[]
        for sign in signs:
            M=[[base[i][j]+sum(s*D[k][i][j] for s,k in zip(sign,chosen)) for j in range(n)] for i in range(n)]
            pivots.append(positive_definite(M))
        out.append(dict(alpha=a,exact_vertices=len(signs),full_enumeration=all_vertices,min_exact_pivot=min(pivots),absolute_witness_checks=len(witness_checks)))
    return out

def holds(folder,sc):
    filters=json.loads((folder/'transfer_filter.json').read_text('utf8'))
    entries=[q for q in filters if q.get('type')=='commit_revalidation' and q.get('certified') and q.get('applied',0)>q['case']['ends'][0]+1e-9]
    with np.load(folder/'physics_trace.npz') as z:ts=z['time'];states=z['state'];weights=z['weights']
    cfg=Settings(**sc['settings']);viol=[];max_excess=-1e9;floor_fail=[];future=[];mask_fail=[]
    with np.load(folder/'trajectory.npz') as z:
        realized_rate=float(np.max(np.diff(z['alpha'])/cfg.control_dt,initial=0.))
    assert realized_rate<=sc['transfer_max_rate']+1e-8,'Delayed commits exceed total topology rate limit'
    for q in entries:
        t=q['time'];case=q['case'];nodes=q['certificate_nodes'];half=np.asarray(case['halfwidths'])[nodes];center=np.asarray(case['x'])[nodes]
        # Check both endpoints of the actual 100ms hold; old/new alpha differ
        # from a proposal, so independently check the committed range.
        if not case['ends'][0]-1e-9<=q['applied']<=case['ends'][1]+1e-9:viol.append(dict(time=t,reason='applied_outside_certificate'))
        ids=np.flatnonzero((ts>=t-1e-8)&(ts<=t+cfg.control_dt+1e-8));feed=reference(sc,t)[1]
        excess=abs(states[ids][:,nodes,:2]-(ts[ids]-t)[:,None,None]*feed-center[None])-half
        v=float(np.max(excess));max_excess=max(max_excess,v)
        if v>1e-8:viol.append(dict(time=t,reason='physical_box_escape',excess=v))
        if any(p['time']>t+1e-9 for p in q['packets'].values()):future.append(t)
        inside=ids[ts[ids]<t+cfg.control_dt-1e-8]
        if any(independent_support(states[i,:,:2],weights[i],case['plan']['candidate'])<case['floor']-1e-8 for i in inside):floor_fail.append(t)
        from exact_audit import edges
        for i,j,w in edges(case,q['applied']):
            if np.any(weights[inside,i,j]<float(w)-1e-9):mask_fail.append(dict(time=t,edge=[i,j]))
        for j in nodes:
            assert ff(case['radii'][j])**2>=sum(ff(v)**2 for v in case['halfwidths'][j]),'Physical sphere fails to contain coordinate box'
    return dict(advancing_commit_holds=len(entries),max_realized_topology_rate=realized_rate,position_box_failures=viol,max_coordinate_box_excess=max_excess if entries else None,
                future_packet_failures=future,actual_support_floor_failures=floor_fail,leased_weight_failures=mask_fail,
                scope='All saved50ms samples in actually advancing certified100ms holds. No future packets. Not a validated continuous ODE proof.')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',default='validation_v2');args=parser.parse_args();base=ROOT/args.phase
    start=time.perf_counter();data=json.loads((base/'aggregate.json').read_text('utf8'));assert data['complete'];rows=[];exact=[];full_done=False
    for row in data['results']:
        folder=base/str(row['seed'])/row['mode'];sc=json.loads((folder/'scenario.json').read_text('utf8'))
        q=audit(row,base);q['box_holds']=holds(folder,sc)
        assert q['monitor_counts_match'] and q['task_contract']['all_match']
        for key in ['position_box_failures','future_packet_failures','actual_support_floor_failures','leased_weight_failures']:assert not q['box_holds'][key],(row['seed'],row['mode'],key)
        rows.append(q);save(ROOT/'audit.json',dict(complete=False,rows=rows))
        print('physical',row['seed'],row['mode'],'PASS',flush=True)
        # Audit all root records were exact-checked ONLINE; representative
        # additional Taylor certificates are exact checked independently here.
        if row['mode']=='hybrid':
            queries=json.loads((folder/'gate_queries.json').read_text('utf8'))
            proofs=[q for q in queries if q['certified'] and q['recovered_root']]
            if proofs:
                item=proofs[0];p=json.loads((folder/item['box_proof']).read_text('utf8'))
                e=exact_vertex(p['case'],p['result'],all_vertices=not full_done);full_done=True
                exact.append(dict(seed=row['seed'],proof=item['box_proof'],checks=e));save(ROOT/'exact_taylor_audit.json',dict(complete=False,rows=exact))
    save(ROOT/'audit.json',dict(complete=True,rows=rows,wall_s=time.perf_counter()-start))
    save(ROOT/'exact_taylor_audit.json',dict(complete=True,rows=exact,scope='One full rational vertex proof, then one worst floating vertex and all absolute-bound witnesses per endpoint in first recovered proof of each world; online all proofs use rational-atom residual checks. Not all certificates fully exact audited.'))
    print('ALL',len(rows),'physical task audits PASS',flush=True)

if __name__=='__main__':main()
