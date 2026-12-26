"""Shared-position affine minorant using a one-sided projector identity.

Known Taylor and matrix-box tools, adapted to retained-role handoff. Float
search is independently checked against rational atoms and validated Cholesky.
"""
import itertools,math,time
from fractions import Fraction as F
import numpy as np
from core import graph
from exact_audit import ff,positions,edges

_ATOM_CACHE={}
def local_atom(d,s,rem,exact):
    key=(tuple(d),s,rem,exact)
    if key in _ATOM_CACHE:return _ATOM_CACHE[key]
    one=F(1) if exact else 1.
    P=[[(one-rem)*(one*(a==b)-d[a]*d[b]/s) for b in range(2)] for a in range(2)]
    J=[[[-((one*(a==axis))*d[b]+d[a]*(one*(b==axis)))/s+2*d[a]*d[b]*d[axis]/s**2 for b in range(2)] for a in range(2)] for axis in range(2)]
    if len(_ATOM_CACHE)>1024:_ATOM_CACHE.clear()
    _ATOM_CACHE[key]=(P,J);return P,J

def atoms(case,alpha,exact=False):
    xx=positions(case['x']) if exact else np.array(case['x']);rr=list(map(ff,case['radii'])) if exact else np.array(case['radii'])
    ed=edges(case,alpha) if exact else [(int(i),int(j),float(w)) for i,j,w in edges(case,alpha)]
    nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [a,b] for a,b,w in ed)]
    active=sorted({j for a,b,w in ed for j in [a,b] if rr[j]>0})
    dims=[(j,axis) for j in active for axis in range(2)];index={j:k for k,j in enumerate(nodes)};n=2*len(nodes)
    half=case.get('halfwidths');half=positions(half) if exact and half is not None else np.asarray(half) if half is not None else None
    zero=F(0) if exact else 0.;one=F(1) if exact else 1.
    A=[[zero for _ in range(n)] for _ in range(n)];D=[[[zero for _ in range(n)] for _ in range(n)] for _ in dims]
    for i,j,w in ed:
        d=[xx[j][a]-xx[i][a] for a in range(2)];s=sum(v*v for v in d);radius=rr[i]+rr[j]
        if exact:
            ell=math.sqrt(float(s))
            while ff(ell)**2>s:ell=math.nextafter(ell,-math.inf)
            ell=ff(ell)
        else:ell=math.sqrt(s)
        lower=ell-radius
        if half is not None:
            closest=sum(max(abs(d[a])-half[i][a]-half[j][a],zero)**2 for a in range(2))
            distance=math.sqrt(float(closest))
            if exact:
                while ff(distance)**2>closest:distance=math.nextafter(distance,-math.inf)
                distance=ff(distance)
            lower=max(lower,distance)
        if lower<=0:raise ValueError('Position domain reaches coincident active endpoints')
        # Global one-sided identity: P(d+e) >= P(d)+DP(d)[e]
        # - (||e||^2/||d||^2) P(d), provided d+e is nonzero.
        rem=(sum((half[i][a]+half[j][a])**2 for a in range(2)) if half is not None else radius**2)/s
        P,Jaxes=local_atom(d,s,rem,exact)
        contributions=[(A,P)]
        for l,(vehicle,axis) in enumerate(dims):
            if vehicle not in [i,j]:continue
            sign=one if vehicle==j else -one
            J=Jaxes[axis]
            width=rr[vehicle] if half is None else half[vehicle][axis]
            contributions.append((D[l],[[sign*width*v for v in row] for row in J]))
        for target,C in contributions:
            for v,sv in [(i,1),(j,-1)]:
                for z,sz in [(i,1),(j,-1)]:
                    if v not in index or z not in index:continue
                    for a in range(2):
                        for b in range(2):target[2*index[v]+a][2*index[z]+b]+=w*sv*sz*C[a][b]
    for a in range(6):A[a][a]-=ff(case['floor']) if exact else case['floor']
    return A,D,dims

def atom_error(exact,approx):
    n=len(exact);err=np.zeros((n,n))
    for i in range(n):
        for j in range(n):err[i,j]=math.nextafter(float(abs(exact[i][j]-ff(approx[i,j]))),math.inf)
    return err

def verified_pd(A,error=None):
    """Residual/inverse sufficient test with conservative binary64 bounds.

    Input entrywise enclosure error is included; no eigensolver success alone
    certifies. Normal finite IEEE binary64 operations and no overflow assumed.
    """
    A=np.asarray(A,float);n=len(A);eps=np.finfo(float).eps
    if not np.isfinite(A).all():return False,None
    try:L=np.linalg.cholesky(A);V=np.linalg.inv(L)
    except np.linalg.LinAlgError:return False,None
    error=np.zeros_like(A) if error is None else np.asarray(error)
    # Upper bounds include dot/subtract rounding plus conservative slack.
    R=abs(np.eye(n)-L@V)+32*n*eps*(abs(L)@abs(V)+np.eye(n))
    inverse_residual=float(np.sqrt(np.max(R.sum(axis=0))*np.max(R.sum(axis=1))))
    if inverse_residual>=1:return False,None
    inverse_frob2=float(np.sum(V*V))*(1+32*n*n*eps)
    lower=(1-inverse_residual)**2/inverse_frob2
    C=abs(A-L@L.T)+error+32*n*eps*(abs(L)@abs(L.T)+abs(A))
    residual=float(np.max(C.sum(axis=1)))*(1+32*n*eps)
    valid=residual<lower
    return valid,dict(positive_margin_bound=lower-residual,inverse_residual=inverse_residual,residual_upper=residual,
        arithmetic='rational atom enclosure + conservative binary64 Cholesky residual test',input_size=n)

def verified_batch(mats,error):
    n=mats.shape[-1];eps=np.finfo(float).eps
    try:L=np.linalg.cholesky(mats);V=np.linalg.inv(L)
    except np.linalg.LinAlgError:return False,None
    R=abs(np.eye(n)-L@V)+32*n*eps*(abs(L)@abs(V)+np.eye(n))
    residual=np.sqrt(np.max(R.sum(axis=-2),axis=-1)*np.max(R.sum(axis=-1),axis=-1))
    lower=(1-residual)**2/(np.sum(V*V,axis=(-2,-1))*(1+32*n*n*eps))
    C=abs(mats-L@np.swapaxes(L,-2,-1))+error+32*n*eps*(abs(L)@abs(np.swapaxes(L,-2,-1))+abs(mats))
    upper=np.max(C.sum(axis=-1),axis=-1)*(1+32*n*eps)
    return bool(np.all(residual<1) and np.all(upper<lower)),dict(matrices=len(mats),minimum_positive_margin_bound=float(np.min(lower-upper)),
        arithmetic='batched binary64 residual verification against rational atoms')

def checked_vertex(case,alpha,max_dims=4,keep=True):
    A,D,dims=atoms(case,alpha);A=np.asarray(A);D=np.asarray(D)
    if len(D)==0:D=np.zeros((0,len(A),len(A)))
    try:
        C=np.linalg.cholesky(A);U=np.linalg.inv(C);DD=U@D@U.T
    except np.linalg.LinAlgError:return dict(certified=False,status='UNKNOWN',reason='minorant_center_not_positive')
    ranks=np.argsort([-np.linalg.norm(q,2) for q in DD]);selected=list(map(int,ranks[:max_dims]));other=[i for i in range(len(D)) if i not in selected]
    bounds={}
    for i in other:
        val,V=np.linalg.eigh(DD[i]);Y=(V*abs(val))@V.T+1e-9*np.eye(len(A));X=C@Y@C.T+1e-9*np.eye(len(A));bounds[i]=(X+X.T)/2
    base=A-sum(bounds.values(),np.zeros_like(A));signs=list(itertools.product([-1.,1.],repeat=len(selected)))
    mats=base[None]+np.einsum('vi,ijk->vjk',np.asarray(signs),D[selected]) if selected else base[None]
    margin=float(np.linalg.eigvalsh(mats).min())
    if margin<=1e-8:return dict(certified=False,status='UNKNOWN',margin=margin,vertices=len(signs),dims=len(dims))
    ea,ed,_=atoms(case,alpha,exact=True);E=atom_error(ea,A)
    for ex,fl in zip(ed,D):E+=atom_error(ex,fl)
    round_error=128*(len(D)+len(bounds)+1)*np.finfo(float).eps*(abs(A)+np.sum(abs(D),axis=0)+sum((abs(z) for z in bounds.values()),np.zeros_like(A)))
    tests=[]
    for i,X in bounds.items():
        for sign in [-1,1]:
            valid,c=verified_pd(X+sign*D[i],atom_error(ed[i],D[i])+round_error)
            if not valid:return dict(certified=False,status='UNKNOWN',reason='absolute_bound_check')
            tests.append(c)
    valid,c=verified_batch(mats,E+round_error)
    if not valid:return dict(certified=False,status='UNKNOWN',reason='vertex_check')
    tests.append(c)
    q=dict(certified=True,status='PASS',margin=margin,vertices=len(signs),dims=len(dims),checks=tests)
    if keep:q.update(selected_dims=selected,other_bounds={str(i):X.tolist() for i,X in bounds.items()})
    return q

def verify(case,max_dims=12):
    _ATOM_CACHE.clear()  # Reuse current coefficients across endpoints, not old proofs.
    start=time.perf_counter();results=[]
    try:
        for alpha in case['ends']:
            q=checked_vertex(case,alpha,max_dims);results.append(q)
            if not q['certified']:break
    except (ValueError,ZeroDivisionError) as e:return dict(status='UNKNOWN',certified=False,reason=str(e),wall_s=time.perf_counter()-start)
    certified=len(results)==2 and all(q['certified'] for q in results)
    return dict(status='PASS' if certified else 'UNKNOWN',certified=certified,endpoints=results,wall_s=time.perf_counter()-start,
        method='shared-position directional projector minorant + partial vertices',atom_model='directional_minorant',max_dims=max_dims)
