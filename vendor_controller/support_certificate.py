"""Conditional robust retained-role support certificate, in the planar model.

This does not prove nonlinear motion feasibility or delivery deadlines.
Euclidean position-ball bounds and a guaranteed active-edge set are inputs.
The certificate avoids differentiating a singular Schur complement at join/
leave endpoints.  It is valid even when an optional node is isolated.
"""
import numpy as np
from core import graph, bearing_matrix, support


def pencil(x, plan, alpha, radii=0., edge_mask=None, floor=.012,kappa=.15):
    """M(alpha)=grounded nominal Laplacian - edge uncertainty - role floor.

    For an edge of nominal length d and relative-error radius r<d,
    sin(angle)<=r/d. Young's inequality then yields the directional
    lower bound assembled below. For r>=d, the safe lower bound is zero.
    Edges of zero length cannot be certified.
    """
    x=np.asarray(x,float)
    eps=np.broadcast_to(np.asarray(radii,float),(len(x),))
    if np.any(eps<0):raise ValueError('Position radii must be nonnegative')
    weights,_=graph(plan,float(alpha))
    if edge_mask is not None:weights*=edge_mask
    B=np.zeros((2*len(x),2*len(x)))
    for i,j in zip(*np.where(np.triu(weights,1)>1e-12)):
        d=np.linalg.norm(x[j]-x[i])
        if d<1e-9:raise ValueError('Coincident active vertices')
        beta=min(1.,(eps[i]+eps[j])/d)
        g=(x[j]-x[i])/d;P=np.eye(2)-np.outer(g,g)
        # Young's inequality bounds a rotated projection quadratically in its
        # parallel component. This is sharper than isotropic subtraction.
        eta=float(kappa.get((i,j),.15) if isinstance(kappa,dict) else kappa)
        D=weights[i,j]*((1-eta)*(1-beta*beta)*P-(1/eta-1)*beta*beta*np.outer(g,g)) if beta>0 else weights[i,j]*P
        if beta>=1:D=np.zeros((2,2))
        a=slice(2*i,2*i+2);b=slice(2*j,2*j+2)
        B[a,a]+=D;B[b,b]+=D;B[a,b]-=D;B[b,a]-=D
    nodes=[2,3,4,5,plan['candidate']]
    indices=np.array([2*j+axis for j in nodes for axis in range(2)])
    M=B[np.ix_(indices,indices)]
    M[:6,:6]-=float(floor)*np.eye(6)
    return (M+M.T)/2


def margin(x,plan,alpha,radii=0.,edge_mask=None,floor=.012,kappa=.15):
    return float(np.linalg.eigvalsh(pencil(x,plan,alpha,radii,edge_mask,floor,kappa))[0])


def admissible_interval(x,plan,current=0.,radii=0.,edge_mask=None,floor=.012,tol=1e-10,kappa=.15):
    """Right portion of the convex feasible interval containing current.

    Affinity of the full pencil makes its PSD superlevel set an interval.
    Bisection therefore finds its right boundary without alpha-grid sampling.
    A singular inactive branch at alpha=0 or 1 gives a zero margin.
    """
    lo=float(current);hi=1.
    if not 0<=lo<=1:raise ValueError('Invalid current weight')
    if margin(x,plan,lo,radii,edge_mask,floor,kappa)<-tol:
        return dict(feasible=False,lower=lo,upper=lo,reason='current_not_certifiable')
    if margin(x,plan,hi,radii,edge_mask,floor,kappa)>=-tol:
        return dict(feasible=True,lower=lo,upper=hi)
    for _ in range(35):
        mid=(lo+hi)/2
        if margin(x,plan,mid,radii,edge_mask,floor,kappa)>=-tol:lo=mid
        else:hi=mid
    return dict(feasible=True,lower=float(current),upper=lo)

def tuned_interval(x,plan,current,radii,edge_mask,floor):
    """Select a valid Young parameter, never replace a failed test by nominal.

    Each individual parameter gives a convex weight interval. Selection is
    over whole valid intervals containing CURRENT, so no disconnected union
    is mistakenly traversed by the applied command.
    """
    results=[]
    for kappa in [.15,.25,.35,.5,.65]:
        q=admissible_interval(x,plan,current,radii,edge_mask,floor,kappa=kappa)
        q['kappa']=kappa;results.append(q)
        if q['feasible'] and q['upper']>=1-1e-9:return q
    valid=[q for q in results if q['feasible']]
    if valid:return max(valid,key=lambda q:q['upper'])
    return optimized_step(x,plan,current,radii,edge_mask,floor)

def optimized_step(x,plan,current,radii,edge_mask,floor,step=.025):
    """Optimize independent Young parameters for TWO weight endpoints.

    Each matrix is concave in kappa_e: linear terms minus PSD / kappa_e.
    Maximizing their minimum eigenvalue is a convex optimization problem.
    The numerical solution is accepted only after the original matrices pass
    the PSD check. Solver success alone is never a certificate.
    """
    from scipy.optimize import minimize
    x=np.asarray(x,float);eps=np.broadcast_to(radii,(len(x),));nodes=[2,3,4,5,plan['candidate']]
    union,_=graph(plan,.5);union*=edge_mask
    edges=list(zip(*np.where(np.triu(union,1)>1e-12)))
    if not edges:return dict(feasible=False,lower=current,upper=current,reason='no_leased_edges')
    CP=[];CG=[]
    for i,j in edges:
        delta=x[j]-x[i];d=np.linalg.norm(delta);g=delta/max(d,1e-12);b=min(1.,(eps[i]+eps[j])/max(d,1e-12))
        selector=np.zeros((2,10))
        if i in nodes:selector[:,2*nodes.index(i):2*nodes.index(i)+2]+=np.eye(2)
        if j in nodes:selector[:,2*nodes.index(j):2*nodes.index(j)+2]-=np.eye(2)
        CP.append(selector.T@((1-b*b)*(np.eye(2)-np.outer(g,g)))@selector)
        CG.append(selector.T@(b*b*np.outer(g,g))@selector)
    CP=np.asarray(CP);CG=np.asarray(CG);penalty=np.diag([floor]*6+[0.]*4)
    target=min(1.,current+step)
    weights=[];indices=[]
    for a in [current,target]:
        w,_=graph(plan,a);w*=edge_mask;weights.append(np.array([w[e] for e in edges]))
        keep=list(range(6))
        for no,j in enumerate(nodes[3:]):
            if w[j].sum()>1e-10:keep.extend([6+2*no,7+2*no])
        indices.append(np.array(keep))
    def objective(k):
        terms=(1-k[:,None,None])*CP+(1-1/k[:,None,None])*CG
        derivative=-CP+CG/k[:,None,None]**2
        candidates=[]
        for weight,index in zip(weights,indices):
            M=np.einsum('e,eij->ij',weight,terms)-penalty
            eig,vectors=np.linalg.eigh(M[np.ix_(index,index)]);v=np.zeros(10);v[index]=vectors[:,0]
            grad=-weight*np.einsum('i,eij,j->e',v,derivative,v)
            candidates.append((-float(eig[0]),grad))
        return max(candidates,key=lambda q:q[0])
    best=None
    for initial in [.25,.5]:
        sol=minimize(objective,np.full(len(edges),initial),jac=True,method='L-BFGS-B',bounds=[(.015,.985)]*len(edges),
            options={'maxiter':45,'ftol':1e-11,'gtol':1e-8})
        if best is None or sol.fun<best.fun:best=sol
        if sol.fun<-1e-8:break
    kappas={edge:float(k) for edge,k in zip(edges,best.x)}
    m0=margin(x,plan,current,radii,edge_mask,floor,kappas)
    m1=margin(x,plan,target,radii,edge_mask,floor,kappas)
    feasible=min(m0,m1)>=-1e-9
    return dict(feasible=bool(feasible),lower=current,upper=target if feasible else current,
        reason='optimized_edge_certificate',margins=[m0,m1],solver_success=bool(best.success),
        edge_kappas=[[int(i),int(j),k] for (i,j),k in kappas.items()])


def conditional_progress_window(alpha,deadline,t,commit_bound,control_dt,upper,max_rate):
    """Compatibility of topology support and a declared remaining time budget.

    This is only a necessary rate lower bound. Readiness, exit safety and
    future feasibility are separate obligations; no on-time guarantee follows
    merely from this instantaneous interval being nonempty.
    """
    remaining=deadline-t-commit_bound
    required=(1-alpha)/remaining if remaining>0 else None
    allowed=min(max_rate,max(0.,upper-alpha)/control_dt)
    return dict(required_rate=required,allowed_rate=allowed,
                locally_compatible=bool(required is not None and required<=allowed+1e-12))
