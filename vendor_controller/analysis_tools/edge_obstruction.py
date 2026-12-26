"""Exact all-eta upper bound at one fixed retained/nuisance vector.

For each edge, sup_{0<eta<1}[(1-eta)*a-(1/eta-1)*b]
is zero if b>=a, otherwise a+b-2sqrt(ab). Rational sqrt LOWER bounds
make the recorded sum a rigorous UPPER bound, sufficient to prove impossibility.
"""
import sys,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from exact_audit import ff,edges
from independent_box import geometry,matrix,verify

def obstruction(case):
    q=verify(case,True);data=geometry(case);eta={(i,j):v for i,j,v in q['eta']};out=[]
    for alpha in case['ends']:
        M=matrix(case,alpha,eta,data);_,V=np.linalg.eigh(M);vector=V[:,0];v=list(map(ff,vector));ed=edges(case,alpha)
        nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [i,k] for i,k,w in ed)];ix={j:k for k,j in enumerate(nodes)};upper=-ff(case['floor'])*sum(z*z for z in v[:6]);terms=[]
        for i,j,w in ed:
            vi=[v[2*ix[i]+a] if i in ix else ff(0) for a in range(2)];vj=[v[2*ix[j]+a] if j in ix else ff(0) for a in range(2)];z=[vi[a]-vj[a] for a in range(2)];d,s,beta=data[(i,j)]
            G=sum(z[a]*d[a] for a in range(2))**2/s;P=sum(a*a for a in z)-G
            if beta>=1:bound=ff(0)
            else:
                a=(1-beta)*P;b=beta*G
                if b>=a:bound=ff(0)
                else:
                    low=math.sqrt(float(a*b))
                    while ff(low)**2>a*b:low=math.nextafter(low,-math.inf)
                    bound=a+b-2*ff(low)
            upper+=w*bound;terms.append(dict(edge=[i,j],upper=str(bound)))
        out.append(dict(alpha=alpha,vector=vector.tolist(),upper_quadratic=str(upper),float_upper=float(upper),all_eta_impossible=upper<0,edge_terms=terms))
    return dict(optimizer_pass=q['certified'],endpoints=out,all_eta_impossible=any(r['all_eta_impossible'] for r in out))
