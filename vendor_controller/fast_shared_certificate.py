"""Directed-rounding shared proof; both models use identical preconditioning.
Validated against exact rational atoms and independently replayed witnesses.
"""
import itertools,time
import numpy as np
from interval_geometry import atoms
from minorant_certificate import verified_pd,verified_batch

SIGNS={}
def symmetric(center,error):
    value=(center+center.T)/2
    return value,np.nextafter(error+abs(center-value),np.inf)

def prepare(case,alpha,model):
    (A,EA,lo,hi),ds,dims=atoms(case,alpha,model);A,EA=symmetric(A,EA);n=len(A)
    DD=[];errors=[]
    for center,error,lower,upper in ds:
        c,e=symmetric(center,error);DD.append(c);errors.append(e)
    D=np.asarray(DD) if DD else np.zeros((0,n,n));ED=np.asarray(errors) if errors else np.zeros_like(D)
    try:C=np.linalg.cholesky(A);U=np.linalg.inv(C);normalized=U@D@U.T
    except np.linalg.LinAlgError:return None
    return A,EA,D,ED,C,normalized,dims

def endpoint(case,alpha,model,max_dims,cache=None):
    key=(id(case),alpha,model)
    if cache is not None and key in cache:prepared=cache[key]
    else:
        prepared=prepare(case,alpha,model)
        if cache is not None:cache[key]=prepared
    if prepared is None:return dict(certified=False,status='UNKNOWN',reason='affine_center_not_positive')
    A,EA,D,ED,C,normalized,dims=prepared;n=len(A)
    chosen=list(map(int,np.argsort([-np.linalg.norm(z,2) for z in normalized])[:max_dims]));other=[i for i in range(len(D)) if i not in chosen];bounds={}
    for i in other:
        v,V=np.linalg.eigh(normalized[i]);X=C@((V*abs(v))@V.T+1e-9*np.eye(n))@C.T+1e-9*np.eye(n);bounds[i]=(X+X.T)/2
    if len(chosen) not in SIGNS:SIGNS[len(chosen)]=np.asarray(list(itertools.product([-1.,1.],repeat=len(chosen))))
    signs=SIGNS[len(chosen)]
    base=A-sum(bounds.values(),np.zeros_like(A));matrices=base[None]+np.einsum('vi,ijk->vjk',signs,D[chosen]) if chosen else base[None]
    margin=float(np.linalg.eigvalsh(matrices).min())
    if margin<=1e-8:return dict(certified=False,status='UNKNOWN',margin=margin,vertices=len(signs))
    scale=abs(A)+np.sum(abs(D),axis=0)+sum((abs(z) for z in bounds.values()),np.zeros_like(A));arithmetic=512*(len(D)+len(bounds)+1)*np.finfo(float).eps*scale
    total_error=np.nextafter(EA+np.sum(ED,axis=0)+arithmetic,np.inf);checks=[]
    for i,X in bounds.items():
        for sign in [-1,1]:
            valid,q=verified_pd(X+sign*D[i],np.nextafter(ED[i]+arithmetic,np.inf))
            if not valid:return dict(certified=False,status='UNKNOWN',reason='absolute_witness_residual')
            checks.append(q)
    valid,q=verified_batch(matrices,total_error)
    if not valid:return dict(certified=False,status='UNKNOWN',reason='vertex_residual')
    checks.append(q)
    return dict(certified=True,status='PASS',margin=margin,vertices=len(signs),dims=len(dims),selected_dims=chosen,
        other_bounds={str(i):X.tolist() for i,X in bounds.items()},checks=checks,atom_arithmetic='directed_rounding')

def verify(case,model='directional_minorant',max_dims=9,cache=None):
    begin=time.perf_counter();qs=[]
    try:
        for alpha in case['ends']:
            q=endpoint(case,alpha,model,max_dims,cache);qs.append(q)
            if not q['certified']:break
    except (ValueError,ZeroDivisionError,OverflowError) as e:return dict(certified=False,status='UNKNOWN',reason=str(e),wall_s=time.perf_counter()-begin)
    valid=len(qs)==2 and all(q['certified'] for q in qs)
    return dict(certified=valid,status='PASS' if valid else 'UNKNOWN',endpoints=qs,max_dims=max_dims,
        reason=qs[-1].get('reason') if qs else None,atom_model=model if model=='directional_minorant' else 'taylor',method='preconditioned shared '+model,wall_s=time.perf_counter()-begin)
