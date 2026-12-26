"""Exact dual obstruction for ALL independent Young parameters.

A negative bound proves inability of this sufficient criterion, not physical
infeasibility. No optimizer convergence or UNKNOWN status is used as proof.
"""
import json,math,time
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from core import ROOT,save
from exact_audit import ff,edges
from independent_box import geometry,matrix
from taylor_certificate import verify
from analysis_tools.residual_recheck import recheck

DONOR=ROOT.parent/'handoff_benefit_lab'

def components(c,a,v,data,exact=False):
    ed=edges(c,a);nodes=[2,3,4]+[j for j in [5,c['plan']['candidate']] if any(j in [i,k] for i,k,w in ed)]
    ix={j:k for k,j in enumerate(nodes)};zero=ff(0) if exact else 0.
    terms=[]
    for i,j,w in ed:
        d,s,b=data[(i,j)]
        if not exact:d=np.asarray(d,float);s=float(s);b=float(b);w=float(w)
        z=[(v[2*ix[i]+q] if i in ix else zero)-(v[2*ix[j]+q] if j in ix else zero) for q in range(2)]
        longitudinal=sum(d[q]*z[q] for q in range(2))**2/s
        transverse=sum(q*q for q in z)-longitudinal
        A=(1-b)*transverse;B=b*longitudinal
        terms.append((w,A,B))
    return terms

def upper_float(c,a,v,data):
    total=-c['floor']*sum(v[:6]**2)
    for w,A,B in components(c,a,v,data):
        total+=w*(max(0.,math.sqrt(max(0.,A))-math.sqrt(max(0.,B)))**2)
    return total/max(1e-30,float(v@v))

def sqrt_lower_rational(q):
    # First get a binary64 lower bound, then prove it by exact squaring.
    if q==0:return F(0)
    z=math.sqrt(float(q))
    while ff(z)**2>q:z=math.nextafter(z,-math.inf)
    return ff(z)

def exact_obstruction(c,a,v,data):
    rv=list(map(ff,v));total=-ff(c['floor'])*sum(q*q for q in rv[:6]);parts=[]
    for w,A,B in components(c,a,rv,data,True):
        assert A>=0 and B>=0
        # sup over 0<eta<1: 0 if B>=A; otherwise A+B-2sqrt(A B).
        U=F(0) if B>=A else A+B-2*sqrt_lower_rational(A*B)
        total+=w*U;parts.append(dict(weight=str(w),A=str(A),B=str(B),upper=str(U)))
    return dict(proved=total<0,alpha=a,vector=list(map(float,v)),exact_upper=str(total),float_upper=float(total),edge_terms=parts,
        statement='For EVERY vector of Young parameters in (0,1), v^T M_independent v <= exact_upper <0. This obstructs this independent-edge sufficient criterion; it is NOT a true-state failure.')

def find(c):
    data=geometry(c);best=None
    for a in c['ends']:
        eta={k:.25 for k in data};M=matrix(c,a,eta,data);_,V=np.linalg.eigh(M)
        # Fixed deterministic seeds; no random-search outcome is called proof.
        for v0 in [V[:,0],V[:,1]]:
            r=minimize(lambda v:upper_float(c,a,v,data),v0,method='BFGS',options={'maxiter':100,'gtol':1e-8})
            z=exact_obstruction(c,a,r.x/np.linalg.norm(r.x),data)
            if best is None or z['float_upper']<best['float_upper']:best=z
            if z['proved']:return z
    return best

def main():
    source=json.loads((DONOR/'strong_geometry/results.json').read_text('utf8'))
    ids=[r['id'] for r in source['rows'] if r['results']['shared_full']['certified'] and not r['results']['independent']['certified']]
    cases={c['id']:c for c in json.loads((DONOR/'strong_geometry/cases.json').read_text('utf8'))}
    base=ROOT/'structural_proof';assert not (base/'results.json').exists()
    save(base/'protocol.json',dict(selection=ids,posthoc=True,purpose='Construct exact independent-criterion impossibility witnesses; illustrative theorem evidence, not fresh statistical validation.'))
    rows=[]
    for id in ids:
        c=cases[id];start=time.perf_counter();ob=find(c);shared=verify(c,max_dims=12)
        if shared['certified']:checks=recheck(c,shared)
        else:checks=[]
        proof=dict(case=c,obstruction=ob,shared=shared,independent_recheck=checks,wall_s=time.perf_counter()-start)
        save(base/f'{id}.json',proof)
        rows.append(dict(id=id,independent_impossible=ob['proved'],upper=ob['float_upper'],shared_direct_certified=shared['certified']))
        print(id,rows[-1],flush=True)
    save(base/'results.json',dict(complete=True,rows=rows))

if __name__=='__main__':main()
