"""Task adapter of generic position subdivision + projector norm perturbation.

Shares domains and splitting with the task-specific verifier. This is NOT
a reproduction of Jaulin's localization application or any complete paper.
"""
import math,time
import numpy as np
from fractions import Fraction as F
import coupled_certificate as shared
import exact_audit as exact
from core import graph

def bound_check(x,r,plan,ends,floor,optimized=False):
    margins=[]
    for a in ends:
        w,_=graph(plan,a);B=np.zeros((10,10));nodes=[2,3,4,5,plan['candidate']]
        for i,j in np.argwhere(np.triu(w,1)>0):
            d=x[j]-x[i];length=np.linalg.norm(d);g=d/length;P=np.eye(2)-np.outer(g,g)
            beta=(r[i]+r[j])/length
            D=np.zeros((2,2)) if beta>=1 else P-beta*np.eye(2)
            H=np.zeros((2,10))
            for n,sign in [(i,1),(j,-1)]:
                if n in nodes:H[:,2*nodes.index(n):2*nodes.index(n)+2]=sign*np.eye(2)
            B+=w[i,j]*H.T@D@H
        B[:6,:6]-=floor*np.eye(6);ix=shared.active_indices(plan,a)
        e,V=np.linalg.eigh(B[np.ix_(ix,ix)]);v=np.zeros(10);v[ix]=V[:,0]
        margins.append((float(e[0]),v))
    m,v=min(margins,key=lambda z:z[0]);return m>=1e-10,m,.5,v

def matrix(case,center,radius,alpha,eta):
    x=exact.positions(center);r=list(map(exact.ff,radius));edges=exact.edges(case,alpha)
    nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [a,b] for a,b,w in edges)]
    index={j:k for k,j in enumerate(nodes)};n=2*len(nodes);M=[[F(0) for _ in range(n)] for _ in range(n)]
    for i,j,w in edges:
        d=[x[j][a]-x[i][a] for a in range(2)];length2=sum(v*v for v in d);assert length2>0
        b2=(r[i]+r[j])**2/length2
        if b2>=1:D=[[F(0),F(0)],[F(0),F(0)]]
        else:
            value=math.sqrt(float(b2))
            while exact.ff(value)**2<b2:value=math.nextafter(value,math.inf)
            beta=exact.ff(value)
            D=[[F(a==b)*(1-beta)-d[a]*d[b]/length2 for b in range(2)] for a in range(2)]
        for v,sg in [(i,1),(j,-1)]:
            for z,tg in [(i,1),(j,-1)]:
                if v not in index or z not in index:continue
                for a in range(2):
                    for b in range(2):M[2*index[v]+a][2*index[z]+b]+=w*sg*tg*D[a][b]
    for a in range(6):M[a][a]-=exact.ff(case['floor'])
    return M

def verify(case,max_cells=2047,time_budget=2.):
    start=time.perf_counter();original_bound=shared.bound_check;original_matrix=exact.matrix
    shared.bound_check=bound_check;exact.matrix=matrix
    try:
        q=shared.verify(case['x'],case['radii'],case['plan'],case['ends'],case['floor'],max_cells,time_budget,root_optimized=False,keep_leaves=True)
        if q['status']=='PASS':
            try:q['exact_audit']=exact.check(case,q);q['certified']=True
            except (AssertionError,ValueError,ZeroDivisionError) as e:
                q.update(status='UNKNOWN',reason='exact_verification_failed',error=str(e),certified=False)
        else:q['certified']=False
    finally:shared.bound_check=original_bound;exact.matrix=original_matrix
    q['total_with_exact_check_s']=time.perf_counter()-start
    return q
