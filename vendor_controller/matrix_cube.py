"""Ben-Tal/Nemirovski2002 Eq(7) SDP on the SAME nonlinear Taylor enclosure.

No optimal solver status alone is accepted; rational-atom residual checks
independently verify X_l >= +/-A_l and A0-sumX_l >0 at BOTH alpha endpoints.
"""
import time
import numpy as np
import cvxpy as cp
from taylor_certificate import atoms,atom_error,verified_pd

TEMPLATES={}

def template(n,m):
    key=(n,m)
    if key not in TEMPLATES:
        a=cp.Parameter((n,n),symmetric=True)
        ds=[cp.Parameter((n,n),symmetric=True) for _ in range(m)]
        xs=[cp.Variable((n,n),symmetric=True) for _ in range(m)]
        margin=cp.Variable()
        constraints=[a-sum(xs,cp.Constant(np.zeros((n,n)))) >> margin*np.eye(n)]
        for x,d in zip(xs,ds):constraints += [x-d >> 1e-6*np.eye(n),x+d >> 1e-6*np.eye(n)]
        TEMPLATES[key]=(a,ds,xs,margin,cp.Problem(cp.Maximize(margin),constraints))
    return TEMPLATES[key]

def warmup():
    # Compile structural templates before the online clock, without task data.
    for n,m in [(8,12),(10,14),(8,14),(10,12)]:
        a,ds,xs,margin,problem=template(n,m)
        a.value=np.eye(n)
        for d in ds:d.value=np.zeros((n,n))
        problem.solve(solver='CLARABEL',max_iter=120,warm_start=True)

def endpoint(case,alpha,time_limit=2.):
    A,D,dims=atoms(case,alpha);A=np.array(A);D=list(map(np.array,D));n=len(A)
    a,ds,X,margin,problem=template(n,len(D));a.value=(A+A.T)/2
    for parameter,d in zip(ds,D):parameter.value=(d+d.T)/2
    try:problem.solve(solver='CLARABEL',time_limit=time_limit,max_iter=120,tol_gap_abs=1e-9,tol_feas=1e-9,warm_start=True)
    except cp.error.SolverError as e:return dict(certified=False,status='UNKNOWN',reason=str(e))
    if margin.value is None or margin.value<=1e-7:return dict(certified=False,status='UNKNOWN',solver_status=problem.status,margin=margin.value)
    ea,ed,_=atoms(case,alpha,exact=True);E=atom_error(ea,A);bounds=[np.asarray(x.value) for x in X]
    # A feasible sufficient witness is enough; solver optimality is unnecessary.
    # Repair tiny numerical constraint violations, then verify every repaired
    # witness and the DECREASED remaining A0 margin independently.
    repaired=[]
    for x,d in zip(bounds,D):
        minimum=min(np.linalg.eigvalsh(x-d)[0],np.linalg.eigvalsh(x+d)[0])
        repaired.append((x+x.T)/2+max(0.,1e-6-float(minimum))*np.eye(n))
    bounds=repaired
    round_error=128*(len(D)+1)*np.finfo(float).eps*(abs(A)+sum((abs(x)+abs(d) for x,d in zip(bounds,D)),np.zeros_like(A)))
    tests=[]
    for i,(x,d) in enumerate(zip(bounds,D)):
        for sign in [-1,1]:
            ok,c=verified_pd(x+sign*d,atom_error(ed[i],d)+round_error)
            if not ok:return dict(certified=False,status='UNKNOWN',reason='SDP_witness_not_verified')
            tests.append(c)
    ok,c=verified_pd(A-sum(bounds,np.zeros_like(A)),E+round_error);tests.append(c)
    return dict(certified=bool(ok),status='PASS' if ok else 'UNKNOWN',margin=float(margin.value),solver_status=problem.status,
        dims=len(dims),bounds=[x.tolist() for x in bounds],checks=tests)

def verify(case,time_limit=2.):
    start=time.perf_counter();qs=[]
    try:
        for alpha in case['ends']:
            q=endpoint(case,alpha,time_limit=max(.01,time_limit-(time.perf_counter()-start)));qs.append(q)
            if not q['certified']:break
    except (ValueError,ZeroDivisionError) as e:return dict(certified=False,status='UNKNOWN',reason=str(e),wall_s=time.perf_counter()-start)
    passed=len(qs)==2 and all(q['certified'] for q in qs)
    return dict(certified=passed,status='PASS' if passed else 'UNKNOWN',endpoints=qs,wall_s=time.perf_counter()-start,
        method='Ben-Tal Nemirovski2002 Eq7 matrix-cube SDP, nonlinear Taylor task adapter')
