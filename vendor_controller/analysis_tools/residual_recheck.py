"""Independent recheck of EVERY accepted online Taylor witness.

Frozen controller is not changed. Explicitly interpret stored absolute witnesses
as Sym(X), enclose rational-to-float conversion, and use both row and column
norms in the residual bound. This also checks all selected vertices, not just
the eigensolver's worst one. Normal finite binary64 arithmetic is assumed.
"""
import itertools, math, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import ROOT, save
from exact_audit import ff
from taylor_certificate import atoms, atom_error

def symmetric_exact(X):
    n=len(X)
    return [[(ff(X[i][j])+ff(X[j][i]))/2 for j in range(n)] for i in range(n)]

def check_matrices(M, E):
    M=np.asarray(M,float);n=M.shape[-1];eps=np.finfo(float).eps
    if M.ndim==2:M=M[None]
    assert np.isfinite(M).all() and np.isfinite(E).all()
    L=np.linalg.cholesky(M);V=np.linalg.inv(L)
    R=abs(np.eye(n)-L@V)+128*n*eps*(abs(L)@abs(V)+np.eye(n))
    rho=np.sqrt(np.max(R.sum(axis=-2),axis=-1)*np.max(R.sum(axis=-1),axis=-1))*(1+128*n*eps)
    low=(1-rho)**2/(np.sum(V*V,axis=(-2,-1))*(1+128*n*n*eps))*(1-128*n*eps)
    C=abs(M-L@np.swapaxes(L,-1,-2))+E+128*n*eps*(abs(L)@abs(np.swapaxes(L,-1,-2))+abs(M))
    upper=np.sqrt(np.max(C.sum(axis=-2),axis=-1)*np.max(C.sum(axis=-1),axis=-1))*(1+128*n*eps)
    assert np.all(rho<1) and np.all(low>upper), (float(np.min(low-upper)),float(np.max(rho)))
    return dict(matrices=len(M),min_margin=float(np.min(low-upper)))

def recheck(case,result):
    if result.get('proof_mask') is not None:
        from role_portfolio import proof_case
        case=proof_case(case,result['proof_mask'])
    checks=[]
    if result.get('atom_model')=='directional_minorant':
        from minorant_certificate import atoms as selected_atoms
    else:selected_atoms=atoms
    for a,q in zip(case['ends'],result['endpoints']):
        EA,ED,_=selected_atoms(case,a,True);A=np.asarray(EA,float);D=np.asarray(ED,float);n=len(A)
        if len(D)==0:D=np.zeros((0,n,n))
        selected=q['selected_dims'];Xs={int(i):symmetric_exact(x) for i,x in q['other_bounds'].items()}
        XX={i:np.asarray(x,float) for i,x in Xs.items()}
        # Each symmetric witness is a valid freely chosen proof variable. Its
        # original last-bit asymmetry is not silently treated as symmetry.
        E=atom_error(EA,A)+sum((atom_error(e,d) for e,d in zip(ED,D)),np.zeros_like(A))
        E+=sum((atom_error(Xs[i],x) for i,x in XX.items()),np.zeros_like(A))
        scale=abs(A)+np.sum(abs(D),axis=0)+sum((abs(x) for x in XX.values()),np.zeros_like(A))
        round_error=256*(len(D)+len(XX)+1)*np.finfo(float).eps*scale
        E=(E+round_error)*(1+128*n*np.finfo(float).eps)
        base=A-sum(XX.values(),np.zeros_like(A));sgn=np.asarray(list(itertools.product([-1.,1.],repeat=len(selected))))
        mats=base[None]+np.einsum('vi,ijk->vjk',sgn,D[selected]) if selected else base[None]
        checks.append(check_matrices(mats,E))
        for i,X in XX.items():
            error=atom_error(Xs[i],X)+atom_error(ED[i],D[i])+round_error
            checks.append(check_matrices(np.asarray([X-D[i],X+D[i]]),error))
    return checks

def main():
    start=time.perf_counter();base=ROOT/'validation_v2';rows=[];count=0;matrices=0;minimum=math.inf
    for folder in sorted(base.glob('*/hybrid')):
        qs=json.loads((folder/'gate_queries.json').read_text('utf8'))
        accepted=[q for q in qs if q['certified'] and q.get('recovered_root')]
        for q in accepted:
            p=json.loads((folder/q['box_proof']).read_text('utf8'))
            assert p['result'].get('max_dims') is not None
            c=recheck(p['case'],p['result']);count+=1;matrices+=sum(x['matrices'] for x in c);minimum=min(minimum,min(x['min_margin'] for x in c))
        rows.append(dict(seed=int(folder.parent.name),accepted_taylor_proofs=len(accepted)))
        print('all Taylor checks',folder.parent.name,len(accepted),flush=True)
    out=dict(complete=True,accepted_proofs=count,residual_checked_matrices=matrices,minimum_margin=minimum,rows=rows,wall_s=time.perf_counter()-start,
        scope='ALL accepted Taylor proofs, ALL selected vertices and absolute-witness inequalities. Symmetric rational witnesses, rational atoms, row/column residual bounds. Normal finite binary64 arithmetic; not full exact LDL for every vertex nor validated ODE integration. Frozen online implementation unchanged.')
    save(ROOT/'all_taylor_recheck.json',out);print(out,flush=True)

if __name__=='__main__':main()
