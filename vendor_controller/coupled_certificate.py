"""Anytime retained-support verification over shared vehicle position disks.

PASS covers the whole input uncertainty set and weight interval. FAIL carries
a realizable counterexample in that set. UNKNOWN is neither failure nor safety.
Real-arithmetic soundness is separate from floating point implementation.
"""
import heapq,time
import numpy as np
from core import graph,support
from support_certificate import pencil,optimized_step

def active_indices(plan,alpha):
    w,_=graph(plan,alpha);idx=list(range(6))
    for no,j in enumerate([5,plan['candidate']]):
        if w[j].sum()>1e-12:idx.extend([6+2*no,7+2*no])
    return np.array(idx)

def bound_check(x,r,plan,ends,floor,optimized=False):
    mask=np.ones((len(x),len(x)))
    # Every successful candidate is a real sufficient bound. The radius-driven
    # choices tend to zero with cell size; fixed eta alone would not suffice
    # for the finite-resolution argument.
    w,_=graph(plan,.5);edges=list(zip(*np.where(np.triu(w,1)>0)))
    eta={e:float(np.clip((r[e[0]]+r[e[1]])/max(np.linalg.norm(x[e[0]]-x[e[1]]),1e-12),1e-10,.95)) for e in edges}
    best=-np.inf;best_eta=None;worst_vector=None
    for k in [eta,.15,.25,.35,.5,.65]:
        current=[]
        for a in ends:
            M=pencil(x,plan,a,r,mask,floor,k);ix=active_indices(plan,a)
            eig,V=np.linalg.eigh(M[np.ix_(ix,ix)]);v=np.zeros(10);v[ix]=V[:,0]
            current.append((float(eig[0]),v))
        score,v=min(current,key=lambda z:z[0])
        if score>best:best=score;best_eta=k;worst_vector=v
        if score>=1e-10:return True,score,k,v
    if optimized:
        q=optimized_step(x,plan,ends[0],r,mask,floor,step=ends[1]-ends[0])
        if q['feasible']:
            k={(i,j):v for i,j,v in q['edge_kappas']}
            margins=[float(np.linalg.eigvalsh(pencil(x,plan,a,r,mask,floor,k)[np.ix_(active_indices(plan,a),active_indices(plan,a))])[0]) for a in ends]
            if min(margins)>=1e-10:return True,min(margins),k,worst_vector
    return False,float(best),best_eta,worst_vector

def projected_center(lo,hi,origin,radii):
    center=(lo+hi)/2
    for j in np.flatnonzero(radii>0):
        d=center[j]-origin[j];norm=np.linalg.norm(d)
        if norm>radii[j]:center[j]=origin[j]+d*radii[j]/norm
    # Projection need not remain inside the cell; it is still a legal global
    # witness. The enclosing radius is recomputed about the chosen point.
    radius=np.linalg.norm(np.maximum(abs(lo-center),abs(hi-center)),axis=1)
    return center,radius

def intersects(lo,hi,origin,radii):
    closest=np.maximum(lo,np.minimum(hi,origin))
    return bool(np.all(np.linalg.norm(closest-origin,axis=1)<=radii+1e-12))

def witness(x,plan,ends,floor,origin,radii):
    if np.any(np.linalg.norm(x-origin,axis=1)>radii+1e-8):raise RuntimeError('Illegal witness')
    values=[support(x,graph(plan,a)[0],plan) for a in ends]
    i=int(np.argmin(values))
    if values[i]<floor-1e-8:return dict(position=x.tolist(),alpha=float(ends[i]),support=float(values[i]),floor=float(floor))
    return None

def verify(x,radii,plan,ends=(.5,1.),floor=.012,max_cells=2047,time_budget=2.,root_optimized=True,keep_leaves=False):
    start=time.perf_counter();x=np.asarray(x,float).copy();radii=np.broadcast_to(radii,(len(x),)).copy()
    if np.any(radii<0) or not 0<=ends[0]<=ends[1]<=1:raise ValueError('Invalid verification domain')
    if plan['candidate'] in range(6):raise ValueError('Candidate must be an optional external node')
    union=np.maximum(graph(plan,ends[0])[0],graph(plan,ends[1])[0])
    for i,j in zip(*np.where(np.triu(union,1)>0)):
        d=float(np.linalg.norm(x[i]-x[j]))
        if d<=radii[i]+radii[j]+1e-12:
            point=x[i] if d<1e-12 else x[i]+(x[j]-x[i])*min(radii[i],d)/d
            xx=x.copy();xx[i]=xx[j]=point
            return dict(status='FAIL',reason='undefined_bearing',cells=0,wall_s=time.perf_counter()-start,
                counterexample=dict(position=xx.tolist(),edge=[int(i),int(j)],support=None),
                root=dict(passes=False,margin=None),max_cells=max_cells,time_budget=time_budget)
    ok,margin,k,v=bound_check(x,radii,plan,ends,floor,optimized=root_optimized)
    root=dict(passes=bool(ok),margin=margin)
    encode=lambda eta: [[int(i),int(j),float(v)] for (i,j),v in eta.items()] if isinstance(eta,dict) else float(eta)
    common=dict(root=root,root_wall_s=time.perf_counter()-start,max_cells=max_cells,time_budget=time_budget)
    if ok:return dict(status='PASS',cells=1,certified_leaves=1,root_eta=encode(k),wall_s=time.perf_counter()-start,**common)
    q=witness(x,plan,ends,floor,x,radii)
    if q:return dict(status='FAIL',cells=1,counterexample=q,wall_s=time.perf_counter()-start,**common)
    lo=x-radii[:,None];hi=x+radii[:,None];counter=0
    # Cells use boxes intersected with original disks. Children cover parents;
    # no geometry is sampled away or deleted because it is inconvenient.
    todo=[(margin,counter,lo,hi)];checked=1;certified=0;leaves=[];splits=[];discarded=[]
    reason=None
    while todo:
        if checked>=max_cells:reason='cell_budget';break
        if time.perf_counter()-start>=time_budget:reason='time_budget';break
        _,cell_id,a,b=heapq.heappop(todo)
        center,r=projected_center(a,b,x,radii)
        q=witness(center,plan,ends,floor,x,radii)
        if q:return dict(status='FAIL',cells=checked,counterexample=q,certified_leaves=certified,wall_s=time.perf_counter()-start,**common)
        ok,m,k,v=bound_check(center,r,plan,ends,floor)
        checked+=1
        if ok:
            certified+=1
            if keep_leaves:leaves.append(dict(id=cell_id,lo=a.tolist(),hi=b.tolist(),center=center.tolist(),radii=r.tolist(),margin=m,eta=encode(k)))
            continue
        # Split a VEHICLE coordinate, so all its incident bearings change
        # coherently. Impact prioritization is a heuristic, not a new spectral
        # theorem; zero-impact nodes fall back to longest-side subdivision.
        w,_=graph(plan,.5);nodes=[2,3,4,5,plan['candidate']];V=np.zeros((len(x),2))
        for n,j in enumerate(nodes):V[j]=v[2*n:2*n+2]
        impact=np.zeros(len(x))
        for i,j in zip(*np.where(np.triu(w,1)>0)):
            gain=w[i,j]*np.linalg.norm(V[i]-V[j])**2/max(np.linalg.norm(center[i]-center[j]),1e-6)
            impact[i]+=gain;impact[j]+=gain
        widths=b-a;score=widths*(impact[:,None]+1e-4)
        j,axis=np.unravel_index(np.argmax(score),score.shape)
        if widths[j,axis]<=1e-9:reason='resolution';break
        mid=(a[j,axis]+b[j,axis])/2
        children=[]
        for side in [0,1]:
            aa=a.copy();bb=b.copy()
            if side==0:bb[j,axis]=mid
            else:aa[j,axis]=mid
            counter+=1;children.append(counter)
            if intersects(aa,bb,x,radii):
                heapq.heappush(todo,(m,counter,aa,bb))
            elif keep_leaves:discarded.append(dict(id=counter,lo=aa.tolist(),hi=bb.tolist()))
        if keep_leaves:splits.append(dict(id=cell_id,vehicle=int(j),axis=int(axis),mid=float(mid),children=children))
    return dict(status='UNKNOWN' if todo or reason else 'PASS',cells=checked,certified_leaves=certified,
                remaining_cells=len(todo),reason=reason,wall_s=time.perf_counter()-start,
                leaves=leaves if keep_leaves else [],splits=splits,discarded=discarded,**common)
