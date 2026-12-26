"""Cover ALL shared-position cells, with independently checkable Taylor leaves.

Adaptive subdivision is a standard verification tool, not claimed invented.
The stored normalized split tree is a complete cover; no sample-only PASS.
"""
import copy,time,heapq,math
from fractions import Fraction as F
import numpy as np
from exact_audit import ff,edges
from taylor_certificate import verify,atoms

def cell_case(case,lo,hi):
    xx=np.asarray(case['x']);hw=np.asarray(case['halfwidths']);center=xx+hw*(lo+hi)/2;half=np.zeros_like(hw)
    for j in range(len(xx)):
        for a in range(2):
            low=ff(xx[j,a])+ff(hw[j,a])*ff(lo[j,a]);high=ff(xx[j,a])+ff(hw[j,a])*ff(hi[j,a]);need=max(abs(ff(center[j,a])-low),abs(high-ff(center[j,a])))
            value=float(need)
            while ff(value)<need:value=np.nextafter(value,np.inf)
            half[j,a]=value
    r=np.linalg.norm(half,axis=1)
    for j in range(len(r)):
        while ff(r[j])**2<sum(ff(z)**2 for z in half[j]):r[j]=np.nextafter(r[j],np.inf)
    c=copy.deepcopy(case);c.update(x=center.tolist(),halfwidths=half.tolist(),radii=r.tolist());return c

def split_choice(case,lo,hi):
    c=cell_case(case,lo,hi);A,D,dims=atoms(c,c['ends'][0]);A=np.asarray(A);val,V=np.linalg.eigh(A);v=V[:,0]
    # Affine variation plus a small longest-width term. Selection changes cost,
    # never the covered set or mathematical acceptance condition.
    score=np.zeros_like(lo)
    for (j,a),d in zip(dims,D):score[j,a]=abs(v@np.asarray(d)@v)+np.linalg.norm(d,'fro')*.02+1e-8*(hi[j,a]-lo[j,a])*c['halfwidths'][j][a]
    j,a=np.unravel_index(np.argmax(score),score.shape)
    if hi[j,a]-lo[j,a]<1e-12:raise ValueError('No splittable coordinate')
    return int(j),int(a)

def certify(case,time_limit=1.,max_cells=255,max_dims=6,template=None):
    start=time.perf_counter();shape=np.asarray(case['x']).shape;leaves=[];splits=[];todo=[(0,np.full(shape,-1.),np.full(shape,1.))];counter=0;checked=0
    while todo:
        if checked>=max_cells or time.perf_counter()-start>=time_limit:return dict(certified=False,status='UNKNOWN',method='shared position cover',cells=checked,wall_s=time.perf_counter()-start,reason='budget')
        no,lo,hi=todo.pop();c=cell_case(case,lo,hi);q=verify(c,max_dims=max_dims);checked+=1
        if q['certified']:leaves.append(dict(id=no,lo=lo.tolist(),hi=hi.tolist(),result=q));continue
        if template is not None and str(no) in template:j,a=template[str(no)]
        else:j,a=split_choice(case,lo,hi)
        mid=(lo[j,a]+hi[j,a])/2;children=[]
        for side in [0,1]:
            ll=lo.copy();hh=hi.copy()
            if side==0:hh[j,a]=mid
            else:ll[j,a]=mid
            counter+=1;children.append(counter);todo.append((counter,ll,hh))
        splits.append(dict(id=no,node=j,axis=a,mid=mid,children=children))
    return dict(certified=True,status='PASS',method='shared position cover',cells=checked,leaves=leaves,splits=splits,max_dims=max_dims,wall_s=time.perf_counter()-start)
