"""Strong published matrix-cube core with exact shared-position subdivision.

This is OUR nonlinear task adapter, not a claimed reproduction of an existing
complete formation controller. Exact dyadic cover, outward cell enclosures,
root sufficient proofs or independently checked SDP witness at every leaf.
"""
import sys,time,heapq,math,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exact_audit import ff,check
from coupled_certificate import bound_check
from matrix_cube import verify as sdp
from core import graph

def verify(case,budget=2.):
    start=time.perf_counter();x=[[ff(v) for v in row] for row in case['x']];r=list(map(ff,case['radii']));n=len(x)
    widths0=[[ff(v) for v in row] for row in case['halfwidths']];lo=[[x[i][a]-widths0[i][a] for a in range(2)] for i in range(n)];hi=[[x[i][a]+widths0[i][a] for a in range(2)] for i in range(n)]
    todo=[(0.,0,lo,hi)];serial=0;leaves=[];splits=[];pruned=[];calls=0
    def encode(z):return [[str(v) for v in row] for row in z]
    while todo and time.perf_counter()-start<budget:
        _,key,l,h=heapq.heappop(todo)
        closest=[[min(max(x[i][a],l[i][a]),h[i][a]) for a in range(2)] for i in range(n)]
        if any(sum((closest[i][a]-x[i][a])**2 for a in range(2))>r[i]**2 for i in range(n)):
            pruned.append(dict(id=key));continue
        center=np.array([[float((l[i][a]+h[i][a])/2) for a in range(2)] for i in range(n)])
        widths=np.array([[math.nextafter(float(max(abs(l[i][a]-ff(center[i,a])),abs(h[i][a]-ff(center[i,a])))),math.inf) if h[i][a]>l[i][a] else 0. for a in range(2)] for i in range(n)])
        radii=np.linalg.norm(widths,axis=1)
        for i in range(n):
            needed=sum(max(abs(l[i][a]-ff(center[i,a])),abs(h[i][a]-ff(center[i,a])))**2 for a in range(2))
            while ff(radii[i])**2<needed:radii[i]=math.nextafter(radii[i],math.inf)
        local=dict(case,x=center.tolist(),radii=radii.tolist(),halfwidths=widths.tolist())
        ok,margin,eta,v=bound_check(center,radii,case['plan'],case['ends'],case['floor'],optimized=False);calls+=1
        if ok:
            eta=[[int(i),int(j),float(a)] for (i,j),a in eta.items()] if isinstance(eta,dict) else float(eta)
            q=dict(status='PASS',certified=True,root={'passes':True},root_eta=eta)
            try:q['exact_audit']=check(local,q)
            except AssertionError:q=sdp(local,time_limit=max(.01,budget-(time.perf_counter()-start)))
        else:q=sdp(local,time_limit=max(.01,budget-(time.perf_counter()-start)))
        if q['certified']:
            leaves.append(dict(id=key,case=local,result=q));continue
        # Same incidence/weak-mode split priority as directional branch method.
        w,_=graph(case['plan'],.5);vectors=np.zeros((n,2))
        for slot,j in enumerate([2,3,4,5,case['plan']['candidate']]):vectors[j]=v[2*slot:2*slot+2]
        impact=np.zeros(n)
        for i,j in np.argwhere(np.triu(w,1)>0):
            score=w[i,j]*np.linalg.norm(vectors[i]-vectors[j])**2/max(np.linalg.norm(center[i]-center[j]),1e-6);impact[i]+=score;impact[j]+=score
        size=np.array([[float(h[i][a]-l[i][a]) for a in range(2)] for i in range(n)])
        i,a=np.unravel_index(np.argmax(size*(impact[:,None]+1e-4)),size.shape)
        if size[i,a]<=1e-9:return dict(status='UNKNOWN',certified=False,reason='resolution',calls=calls,wall_s=time.perf_counter()-start)
        mid=(l[i][a]+h[i][a])/2;children=[]
        for side in [0,1]:
            ll=[row[:] for row in l];hh=[row[:] for row in h]
            if side==0:hh[i][a]=mid
            else:ll[i][a]=mid
            serial+=1;children.append(serial);heapq.heappush(todo,(margin,serial,ll,hh))
        splits.append(dict(id=key,vehicle=int(i),axis=int(a),mid=str(mid),children=children))
    elapsed=time.perf_counter()-start;passed=not todo
    return dict(status='PASS' if passed else 'UNKNOWN',certified=passed,calls=calls,wall_s=elapsed,
                budget_accepted=passed and elapsed<=budget,remaining=len(todo),leaves=leaves,splits=splits,pruned=pruned,
                root_box=dict(lo=encode(lo),hi=encode(hi)),method='Matrix-cube Eq7 + exact shared-position subdivision task adapter')

def audit_cover(case,q):
    from fractions import Fraction as F
    assert q['certified'];x=[[ff(v) for v in row] for row in case['x']];r=list(map(ff,case['radii']));n=len(x)
    widths0=[[ff(v) for v in row] for row in case['halfwidths']];lo=[[x[i][a]-widths0[i][a] for a in range(2)] for i in range(n)];hi=[[x[i][a]+widths0[i][a] for a in range(2)] for i in range(n)]
    leaves={c['id']:c for c in q['leaves']};splits={c['id']:c for c in q['splits']};pruned={c['id'] for c in q['pruned']};todo=[(0,lo,hi)];visited=set()
    while todo:
        key,l,h=todo.pop();assert key not in visited;visited.add(key)
        if key in splits:
            cut=splits[key];i,a,mid=cut['vehicle'],cut['axis'],F(cut['mid']);assert l[i][a]<mid<h[i][a]
            for side,child in enumerate(cut['children']):
                ll=[row[:] for row in l];hh=[row[:] for row in h]
                if side==0:hh[i][a]=mid
                else:ll[i][a]=mid
                todo.append((child,ll,hh))
        elif key in pruned:
            assert any(sum((min(max(x[i][a],l[i][a]),h[i][a])-x[i][a])**2 for a in range(2))>r[i]**2 for i in range(len(x)))
        else:
            leaf=leaves[key];c=leaf['case'];assert leaf['result']['certified']
            for i in range(len(x)):
                needed=sum(max(abs(l[i][a]-ff(c['x'][i][a])),abs(h[i][a]-ff(c['x'][i][a])))**2 for a in range(2));assert ff(c['radii'][i])**2>=needed
                for a in range(2):assert ff(c['halfwidths'][i][a])>=max(abs(l[i][a]-ff(c['x'][i][a])),abs(h[i][a]-ff(c['x'][i][a])))
    assert visited==set(splits)|set(leaves)|pruned
    return dict(valid=True,exact_cover_nodes=len(visited),leaves=len(leaves),proof_scope='Exact cover and leaf enclosure; leaves have original rational root checks or rational-atom SDP residual certificates')

