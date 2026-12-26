"""Strong independent-edge comparator, SAME anisotropic position boxes.

Exact corner bearing-angle envelope, independent Young projector bounds,
eta search, and exact rational LDL acceptance. No shared-vertex optimization.
"""
import itertools,time
import numpy as np
from scipy.optimize import minimize
from exact_audit import ff,positions,edges,positive_definite

def geometry(case):
    x=positions(case['x']);h=positions(case['halfwidths']);data={}
    for i,j,w in edges(case,.5):
        d=[x[j][a]-x[i][a] for a in range(2)];s=sum(z*z for z in d)
        widths=[h[i][a]+h[j][a] for a in range(2)]
        beta=ff(0)
        for signs in itertools.product([-1,1],repeat=2):
            z=[d[a]+signs[a]*widths[a] for a in range(2)]
            if sum(d[a]*z[a] for a in range(2))<=0:beta=ff(1);break
            beta=max(beta,(d[0]*z[1]-d[1]*z[0])**2/(s*sum(v*v for v in z)))
        # Intersect both valid enclosures: the relative rectangle and the
        # relative ball. This also supports the standalone disk-domain study.
        ball=(ff(case['radii'][i])+ff(case['radii'][j]))**2/s
        beta=min(beta,ball,ff(1))
        data[(i,j)]=(d,s,beta)
    return data

def matrix(case,a,eta,data,exact=False):
    ed=edges(case,a);nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [i,k] for i,k,w in ed)]
    index={j:k for k,j in enumerate(nodes)};n=2*len(nodes)
    M=[[ff(0) for _ in range(n)] for _ in range(n)]
    for i,j,w in ed:
        d,s,beta=data[(i,j)];k=ff(eta[(i,j)])
        if beta>=1:C=[[ff(0) for _ in range(2)] for _ in range(2)]
        else:
            C=[[ (1-k)*(1-beta)*(ff(u==v)-d[u]*d[v]/s)-(1/k-1)*beta*d[u]*d[v]/s
                 if beta else ff(u==v)-d[u]*d[v]/s for v in range(2)] for u in range(2)]
        for node,sgn in [(i,1),(j,-1)]:
            for peer,sign in [(i,1),(j,-1)]:
                if node not in index or peer not in index:continue
                for u in range(2):
                    for v in range(2):M[2*index[node]+u][2*index[peer]+v]+=w*sgn*sign*C[u][v]
    for u in range(6):M[u][u]-=ff(case['floor'])
    return M if exact else np.asarray(M,dtype=float)

def verify(case,optimize=False,initial_eta=None):
    start=time.perf_counter();data=geometry(case);keys=list(data)
    # Float search uses exactly reconstructed geometric angle enclosures.
    ds={k:(np.asarray(d,float),float(s),float(b)) for k,(d,s,b) in data.items()}
    def fast(a,eta,gradient=False):
        ed=edges(case,a);nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [i,k] for i,k,w in ed)]
        ix={j:k for k,j in enumerate(nodes)};M=np.zeros((2*len(nodes),2*len(nodes)))
        derivative={key:np.zeros_like(M) for key in keys} if gradient else None
        for i,j,w in ed:
            d,s,b=ds[(i,j)];k=eta[(i,j)];G=np.outer(d,d)/s
            C=np.zeros((2,2)) if b>=1 else np.eye(2)-G if b==0 else (1-k)*(1-b)*(np.eye(2)-G)-(1/k-1)*b*G
            for v,sv in [(i,1),(j,-1)]:
                for z,sz in [(i,1),(j,-1)]:
                    if v in ix and z in ix:
                        M[2*ix[v]:2*ix[v]+2,2*ix[z]:2*ix[z]+2]+=float(w)*sv*sz*C
                        if gradient and 0<b<1:
                            derivative[(i,j)][2*ix[v]:2*ix[v]+2,2*ix[z]:2*ix[z]+2]+=float(w)*sv*sz*(-(1-b)*(np.eye(2)-G)+b/k**2*G)
        M[:6,:6]-=case['floor']*np.eye(6)
        if gradient:
            lam,V=np.linalg.eigh(M);v=V[:,0]
            return lam[0],np.array([v@derivative[key]@v for key in keys])
        return np.linalg.eigvalsh(M)[0]
    def score(eta):return min(fast(a,eta) for a in case['ends'])
    # Reuse only search parameters. Geometry and BOTH current endpoint
    # matrices are always rebuilt, and every positive result is reverified.
    warm=None
    if initial_eta is not None:
        previous={tuple(map(int,row[:2])):float(row[2]) for row in initial_eta}
        if all(k in previous and np.isfinite(previous[k]) and 0<previous[k]<1 for k in keys):
            warm={k:previous[k] for k in keys}
    warm_margin=score(warm) if warm is not None else None
    if warm is not None and warm_margin>1e-9:
        eta=warm;margin=warm_margin
    else:
        trials=[{k:float(np.clip(np.sqrt(ds[k][2]),1e-10,.95)) for k in keys}]+[{k:v for k in keys} for v in [.15,.25,.35,.5,.65]]
        if warm is not None:trials.append(warm)
        eta=max(trials,key=score);margin=score(eta)
    if margin<=1e-9 and optimize:
        def objective(v):
            value,gradient=min((fast(a,dict(zip(keys,v)),True) for a in case['ends']),key=lambda q:q[0])
            return -value,-gradient
        result=minimize(objective,[eta[k] for k in keys],jac=True,method='L-BFGS-B',bounds=[(1e-6,.99)]*len(keys),options={'maxiter':30,'maxfun':100})
        alternate=dict(zip(keys,result.x))
        if score(alternate)>margin:eta=alternate;margin=score(eta)
    passed=bool(margin>1e-9);pivots=[]
    if passed:
        from taylor_certificate import atom_error,verified_pd
        for a in case['ends']:
            exact=matrix(case,a,eta,data,True);approx=np.asarray(exact,float)
            ok,check=verified_pd(approx,atom_error(exact,approx));pivots.append(check)
            if not ok:passed=False;break
    return dict(certified=passed,status='PASS' if passed else 'UNKNOWN',wall_s=time.perf_counter()-start,margin=float(margin),
                eta=[[int(i),int(j),float(v)] for (i,j),v in eta.items()],checks=pivots,method='independent box cone + Young bound',optimized=optimize,
                warm_available=warm is not None,warm_current_margin=warm_margin,
                warm_passed_current=bool(warm_margin is not None and warm_margin>1e-9))
