"""Posthoc check of full terminal six-role geometry, distinct from retained margin.

No added task success and no changed frozen control. A positive retained
Schur margin alone is not mislabeled as a full active-network rank theorem.
"""
import sys,json,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from exact_audit import ff,edges

def triangle(case,nodes):
    # Signed area is multi-affine in six coordinate variables. Its exact
    # extrema on the shared rectangle occur at these64 corners.
    x=case['x'];h=case['halfwidths'];lo=None;hi=None
    for signs in itertools.product([-1,1],repeat=6):
        p=[[ff(x[j][a])+signs[2*i+a]*ff(h[j][a]) for a in range(2)] for i,j in enumerate(nodes)]
        d=(p[1][0]-p[0][0])*(p[2][1]-p[0][1])-(p[1][1]-p[0][1])*(p[2][0]-p[0][0])
        lo=d if lo is None else min(lo,d);hi=d if hi is None else max(hi,d)
    return dict(nodes=list(nodes),lower=str(lo),upper=str(hi),robust_noncollinear=lo>0 or hi<0)

def local_rank(case):
    k=case['plan']['candidate'];anchors=[j if i==k else i for i,j,w in edges(case,1.) if k in [i,j] and w>0]
    # Three noncollinear anchors enforce rank2 at any distinct candidate;
    # otherwise look for a robust candidate/anchor triangle directly.
    tests=[triangle(case,z) for z in itertools.combinations(anchors,3)]
    tests += [triangle(case,[k,*z]) for z in itertools.combinations(anchors,2)]
    separated=True
    for j in anchors:
        separated &= any(abs(ff(case['x'][k][a])-ff(case['x'][j][a]))>ff(case['halfwidths'][k][a])+ff(case['halfwidths'][j][a]) for a in range(2))
    return dict(anchors=anchors,noncoincident=bool(separated),rank2_on_supplied_box=bool(separated and any(z['robust_noncollinear'] for z in tests)),triangles=tests)

def grounded(x,w,k):
    nodes=[2,3,4,k];M=np.zeros((8,8));ix={j:i for i,j in enumerate(nodes)};allowed={0,1,*nodes}
    for i,j in np.argwhere(np.triu(w,1)>1e-12):
        if i not in allowed or j not in allowed:continue
        d=x[j]-x[i];s=float(d@d)
        if s<=1e-16:return -1.
        P=w[i,j]*(np.eye(2)-np.outer(d,d)/s)
        for v,sv in [(i,1),(j,-1)]:
            for u,su in [(i,1),(j,-1)]:
                if v in ix and u in ix:M[2*ix[v]:2*ix[v]+2,2*ix[u]:2*ix[u]+2]+=sv*su*P
    return float(np.linalg.eigvalsh((M+M.T)/2)[0])

def grounded_batch(x,w,k):
    """Same independent incidence assembly, ALL samples, batched eigenvalues."""
    nodes=[2,3,4,k];allowed=[0,1,*nodes];index={j:i for i,j in enumerate(nodes)}
    pairs=list(itertools.combinations(allowed,2));left=[i for i,j in pairs];right=[j for i,j in pairs]
    incidence=np.zeros((len(pairs),2,8))
    for edge,(i,j) in enumerate(pairs):
        for node,sign in [(i,1),(j,-1)]:
            if node in index:incidence[edge,:,2*index[node]:2*index[node]+2]=sign*np.eye(2)
    d=x[:,right,:]-x[:,left,:];s=np.sum(d*d,axis=-1)
    weights=w[:,left,right];weights=np.where(weights>1e-12,weights,0.)
    invalid=np.any((s<=1e-16)&(weights>0),axis=1)
    safe=np.where(s>1e-16,s,1.)
    projectors=weights[:,:,None,None]*(np.eye(2)-d[:,:,:,None]*d[:,:,None,:]/safe[:,:,None,None])
    matrix=np.einsum('eai,teab,ebj->tij',incidence,projectors,incidence,optimize=True)
    result=np.linalg.eigvalsh((matrix+np.swapaxes(matrix,-1,-2))/2)[:,0]
    return np.where(invalid,-1.,result)

def main():
    rows=[]
    for phase in ['loaded_validation','mixed_validation']:
        base=ROOT/phase;aggregate=json.loads((base/'aggregate.json').read_text('utf8'));assert aggregate['complete']
        for r in aggregate['results']:
            f=base/str(r['seed'])/r['mode'];terminal=[];minimum=None;samples=0
            for q in json.loads((f/'transfer_filter.json').read_text('utf8')):
                if q.get('type')=='commit_revalidation' and q.get('certified') and q['applied']>=1-1e-9 and q['case']['ends'][0]<1-1e-9:
                    terminal.append(dict(time=q['time'],local_rank=local_rank(q['case']),proof=q['box_proof']))
            if r['release_time'] is not None:
                with np.load(f/'physics_trace.npz') as z:
                    ids=np.flatnonzero(z['time']>=r['release_time']);values=grounded_batch(z['state'][ids,:,:2],z['weights'][ids],r['candidate'])
                minimum=float(np.min(values));samples=len(values)
            item=dict(phase=phase,seed=r['seed'],mode=r['mode'],reported_complete=r['success'],terminal=terminal,
                samples_after_release=samples,minimum_actual_grounded_full_role_eigenvalue=minimum,
                actual_final_rank_pass=minimum is None or minimum>1e-10,
                supplied_terminal_box_rank_pass=all(t['local_rank']['rank2_on_supplied_box'] for t in terminal))
            rows.append(item);save(ROOT/'final_rigidity_audit.json',dict(complete=False,rows=rows))
    save(ROOT/'final_rigidity_audit.json',dict(complete=True,rows=rows,actual_rank_failures=sum(not r['actual_final_rank_pass'] for r in rows),
        terminal_box_rank_failures=sum(not r['supplied_terminal_box_rank_pass'] for r in rows),
        scope='Posthoc structural audit. All50ms post-release physical samples of the FULL six-role grounded graph, excluding departed member. Exact corner proofs of local candidate rank on accepted final-commit boxes; together with the already checked retained Schur margin this establishes terminal full grounded rank when the local proof passes. This does not strengthen intermediate certificates to all temporary seven-role rank, nor establish continuous-time invariance or task completion guarantees. Missing terminal proof is reported separately by an empty terminal list, never invented.'))
    print('FULL TERMINAL STRUCTURE AUDIT COMPLETE',flush=True)
if __name__=='__main__':main()
