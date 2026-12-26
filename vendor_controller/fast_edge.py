"""Same exact independent-edge proof, vectorized search shared by every arm."""
import time
import numpy as np
from scipy.optimize import minimize
from exact_audit import edges
from independent_box import geometry,matrix
from taylor_certificate import atom_error,verified_pd

def verify(case,optimize=False,initial_eta=None,data=None):
    start=time.perf_counter();data=geometry(case) if data is None else data
    keys=list({(i,j):None for a in case['ends'] for i,j,w in edges(case,a)})
    beta=np.asarray([float(data[k][2]) for k in keys]);Ps=[];Gs=[]
    for a in case['ends']:
        ed=edges(case,a);nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [i,k] for i,k,w in ed)]
        ix={j:k for k,j in enumerate(nodes)};n=2*len(nodes);PP=np.zeros((len(keys),n,n));GG=PP.copy()
        for i,j,w in ed:
            z=keys.index((i,j));d,s,b=data[i,j];g=np.outer(np.asarray(d,float),np.asarray(d,float))/float(s);p=np.eye(2)-g
            for v,sv in [(i,1),(j,-1)]:
                for u,su in [(i,1),(j,-1)]:
                    if v in ix and u in ix:
                        PP[z,2*ix[v]:2*ix[v]+2,2*ix[u]:2*ix[u]+2]+=float(w)*sv*su*p
                        GG[z,2*ix[v]:2*ix[v]+2,2*ix[u]:2*ix[u]+2]+=float(w)*sv*su*g
        Ps.append(PP);Gs.append(GG)
    active=(beta>0)&(beta<1)
    def fast(v,gradient=False):
        cp=np.where(beta==0,1.,np.where(beta>=1,0.,(1-v)*(1-beta)))
        cg=np.where(active,-(1/v-1)*beta,0.);out=[]
        for PP,GG in zip(Ps,Gs):
            M=np.einsum('i,ijk->jk',cp,PP)+np.einsum('i,ijk->jk',cg,GG);M[:6,:6]-=case['floor']*np.eye(6)
            if gradient:
                lam,V=np.linalg.eigh(M);z=V[:,0]
                grad=np.where(active,-(1-beta)*np.einsum('j,ijk,k->i',z,PP,z)+beta/v**2*np.einsum('j,ijk,k->i',z,GG,z),0.)
                out.append((float(lam[0]),grad))
            else:out.append(float(np.linalg.eigvalsh(M)[0]))
        return min(out,key=lambda z:z[0]) if gradient else min(out)
    trials=[np.clip(np.sqrt(beta),1e-6,.95)]
    # Include the ball-radius trial as well as the original scalar root trials.
    ball=np.asarray([min(1.,(case['radii'][i]+case['radii'][j])/np.sqrt(float(data[i,j][1]))) for i,j in keys])
    trials.append(np.clip(ball,1e-6,.95));trials += [np.full(len(keys),v) for v in [.1,.15,.25,.35,.5,.65]]
    previous={tuple(map(int,r[:2])):r[2] for r in initial_eta or []}
    warm=np.asarray([previous[k] for k in keys]) if all(k in previous and 0<previous[k]<1 for k in keys) else None
    wm=fast(warm) if warm is not None else None
    if warm is not None:trials.append(warm)
    values=[fast(v) for v in trials];idx=int(np.argmax(values));v=trials[idx];margin=values[idx]
    if margin<=1e-9 and optimize:
        def objective(z):
            a,b=fast(z,True);return -a,-b
        q=minimize(objective,v,jac=True,method='L-BFGS-B',bounds=[(1e-6,.99)]*len(keys),options={'maxiter':45,'maxfun':150})
        m=fast(q.x)
        if m>margin:v=q.x;margin=m
    eta=dict(zip(keys,v));passed=margin>1e-9;checks=[]
    if passed:
        for a in case['ends']:
            exact=matrix(case,a,eta,data,True);approx=np.asarray(exact,float);ok,q=verified_pd(approx,atom_error(exact,approx));checks.append(q)
            if not ok:passed=False;break
    return dict(certified=bool(passed),status='PASS' if passed else 'UNKNOWN',wall_s=time.perf_counter()-start,margin=float(margin),
        eta=[[i,j,float(z)] for (i,j),z in eta.items()],checks=checks,method='independent box cone + Young bound',optimized=optimize,
        warm_available=warm is not None,warm_current_margin=wm,warm_passed_current=bool(wm is not None and wm>1e-9))
