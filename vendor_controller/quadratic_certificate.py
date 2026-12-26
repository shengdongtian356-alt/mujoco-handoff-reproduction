"""Dependency-preserving quadratic projector minorant on shared positions.

Selected-variable envelope is matrix concave. ALL selected vertices and
absolute bounds on unselected affine terms are verified, not sampled.
"""
import itertools,time,math
import numpy as np
from fractions import Fraction as F
from exact_audit import ff,positions,edges
from minorant_certificate import local_atom,atom_error,verified_pd,verified_batch

def kernel(case,alpha):
    x=positions(case['x']);ref=positions(case.get('expansion',case['x']));h=positions(case['halfwidths']);ed=edges(case,alpha)
    nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [a,b] for a,b,w in ed)]
    active=sorted({j for a,b,w in ed for j in [a,b] if any(z>0 for z in h[j])})
    dims=[(j,a) for j in active for a in range(2)];ix={j:k for k,j in enumerate(nodes)};n=2*len(nodes);zero=F(0)
    A=[[zero for _ in range(n)] for _ in range(n)];D=[[[zero for _ in range(n)] for _ in range(n)] for _ in dims];K=[];pairs=[];lengths=[]
    for i,j,w in ed:
        d=[ref[j][a]-ref[i][a] for a in range(2)];length=sum(z*z for z in d)
        if not length:raise ValueError('Coincident expansion endpoints')
        actual=[x[j][a]-x[i][a] for a in range(2)];constant=[actual[a]-d[a] for a in range(2)]
        closest=sum(max(abs(actual[a])-h[i][a]-h[j][a],zero)**2 for a in range(2))
        if not closest:raise ValueError('Position box permits coincident endpoints')
        P,J=local_atom(d,length,zero,True);C=[[zero for _ in range(n)] for _ in range(n)]
        intercept=[[P[a][b]+sum(constant[k]*J[k][a][b] for k in range(2)) for b in range(2)] for a in range(2)]
        targets=[(A,intercept),(C,P)]
        for k,(node,a) in enumerate(dims):
            if node in [i,j]:targets.append((D[k],[[(-1 if node==i else 1)*h[node][a]*z for z in row] for row in J[a]]))
        for target,Q in targets:
            for v,sv in [(i,1),(j,-1)]:
                for u,su in [(i,1),(j,-1)]:
                    if v in ix and u in ix:
                        for a in range(2):
                            for b in range(2):target[2*ix[v]+a][2*ix[u]+b]+=w*sv*su*Q[a][b]
        K.append(C);pairs.append((i,j));lengths.append(length)
    for a in range(6):A[a][a]-=ff(case['floor'])
    return A,D,K,dims,pairs,lengths

def coefficients(case,dims,selected,signs,pairs,lengths):
    h=np.asarray(case['halfwidths']);chosen=np.zeros_like(h,bool);xx=positions(case['x']);ref=positions(case.get('expansion',case['x']))
    shift=np.zeros((len(signs),)+h.shape)
    for k,sign in zip(selected,np.asarray(signs).T):
        j,a=dims[k];chosen[j,a]=True;shift[:,j,a]=sign*h[j,a]
    rest=np.where(chosen,0.,h);betas=[]
    for (i,j),length in zip(pairs,lengths):
        displacement=shift[:,j]-shift[:,i]
        offset=[xx[j][a]-xx[i][a]-ref[j][a]+ref[i][a] for a in range(2)]
        lower=np.array([float(z) for z in offset]);upper=lower.copy()
        for a,z in enumerate(offset):
            while ff(lower[a])>z:lower[a]=np.nextafter(lower[a],-np.inf)
            while ff(upper[a])<z:upper[a]=np.nextafter(upper[a],np.inf)
        low=np.nextafter(np.nextafter(displacement,-np.inf)+lower,-np.inf)
        high=np.nextafter(np.nextafter(displacement,np.inf)+upper,np.inf)
        absolute=np.maximum(abs(low),abs(high))
        remaining=np.nextafter(rest[i]+rest[j],np.inf)
        bound=np.nextafter(absolute+remaining,np.inf)
        square=np.nextafter(bound*bound,np.inf)
        numerator=np.nextafter(square[:,0]+square[:,1],np.inf)
        denominator=float(length)
        while ff(denominator)>length:denominator=np.nextafter(denominator,-np.inf)
        betas.append(np.nextafter(numerator/denominator,np.inf))
    return np.stack(betas,axis=1)

def endpoint(case,alpha,max_dims):
    EA,ED,EK,dims,pairs,lengths=kernel(case,alpha);A=np.asarray(EA,float);D=np.asarray(ED,float);K=np.asarray(EK,float);n=len(A)
    if not len(D):D=np.zeros((0,n,n))
    try:C=np.linalg.cholesky(A);U=np.linalg.inv(C);DD=U@D@U.T
    except np.linalg.LinAlgError:return dict(certified=False,reason='nominal_center_not_positive')
    selected=list(map(int,np.argsort([-np.linalg.norm(z,2) for z in DD])[:max_dims]));other=[i for i in range(len(D)) if i not in selected];Xs={}
    for i in other:
        val,V=np.linalg.eigh(DD[i]);Y=(V*abs(val))@V.T+1e-9*np.eye(n);X=C@Y@C.T+1e-9*np.eye(n);Xs[i]=(X+X.T)/2
    signs=np.asarray(list(itertools.product([-1.,1.],repeat=len(selected))))
    beta=coefficients(case,dims,selected,signs,pairs,lengths)
    base=A-sum(Xs.values(),np.zeros_like(A));mats=base[None]+np.einsum('vi,ijk->vjk',signs,D[selected])-np.einsum('ve,eij->vij',beta,K) if selected else base[None]-np.einsum('ve,eij->vij',beta,K)
    margin=float(np.linalg.eigvalsh(mats).min())
    if margin<=1e-8:
        worst=int(np.argmin(np.linalg.eigvalsh(mats)[:,0]));suggested=np.zeros_like(np.asarray(case['halfwidths']))
        for k,s in zip(selected,signs[worst]):j,a=dims[k];suggested[j,a]=s
        _,V=np.linalg.eigh(mats[worst]);v=V[:,0]
        for k in other:j,a=dims[k];suggested[j,a]=-np.sign(v@D[k]@v)
        return dict(certified=False,reason='vertex_minorant',margin=margin,suggested_anchor=suggested.tolist())
    E=atom_error(EA,A)+sum((atom_error(e,d) for e,d in zip(ED,D)),np.zeros_like(A))
    E+=sum((beta[:,i].max()*atom_error(e,k) for i,(e,k) in enumerate(zip(EK,K))),np.zeros_like(A))
    scale=abs(A)+np.sum(abs(D),axis=0)+sum((abs(X) for X in Xs.values()),np.zeros_like(A))+np.einsum('e,eij->ij',beta.max(axis=0),abs(K))
    error=1024*(len(D)+len(K)+len(Xs)+1)*np.finfo(float).eps*scale
    checks=[]
    for i,X in Xs.items():
        for sign in [-1,1]:
            valid,q=verified_pd(X+sign*D[i],atom_error(ED[i],D[i])+error)
            if not valid:return dict(certified=False,reason='absolute_witness')
            checks.append(q)
    valid,q=verified_batch(mats,E+error)
    if not valid:return dict(certified=False,reason='verified_batch')
    checks.append(q)
    return dict(certified=True,margin=margin,selected_dims=selected,other_bounds={str(i):X.tolist() for i,X in Xs.items()},checks=checks,vertices=len(signs))

def verify(case,max_dims=9):
    start=time.perf_counter();qs=[]
    try:
        for a in case['ends']:
            q=endpoint(case,a,max_dims);qs.append(q)
            if not q['certified']:break
    except (ValueError,ZeroDivisionError) as e:return dict(certified=False,status='UNKNOWN',reason=str(e),wall_s=time.perf_counter()-start)
    ok=len(qs)==2 and all(q['certified'] for q in qs)
    return dict(certified=ok,status='PASS' if ok else 'UNKNOWN',endpoints=qs,max_dims=max_dims,expansion=case.get('expansion'),atom_model='quadratic_projector',method='shared quadratic projector minorant',wall_s=time.perf_counter()-start)
