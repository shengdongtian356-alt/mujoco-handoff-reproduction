"""Posthoc mechanism ablation: same affine remainder, split shared positions.

This is deliberately a relaxation ablation, NEVER presented as a published
method. All repeated copies may disagree, so it can only be more conservative.
"""
import sys,json,copy,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
import taylor_certificate as tc
from exact_audit import ff,positions,edges
BASE_ATOMS=tc.atoms

def independent_atoms(case,alpha,exact=False):
    A,shared,dims=BASE_ATOMS(case,alpha,exact)
    x=positions(case['x']) if exact else np.asarray(case['x']);r=list(map(ff,case['radii'])) if exact else np.asarray(case['radii']);h=case.get('halfwidths');h=positions(h) if exact and h is not None else np.asarray(h) if h is not None else None
    ed=edges(case,alpha);nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [i,k] for i,k,w in ed)];index={j:k for k,j in enumerate(nodes)};n=len(A);zero=ff(0) if exact else 0.;D=[];newdims=[]
    for i,j,w in ed:
        if not exact:w=float(w)
        d=[x[j][a]-x[i][a] for a in range(2)];s=sum(v*v for v in d)
        for vehicle in [i,j]:
            if r[vehicle]<=0:continue
            for axis in range(2):
                sign=1 if vehicle==j else -1;width=r[vehicle] if h is None else h[vehicle][axis]
                J=[[-((a==axis)*d[b]+d[a]*(b==axis))/s+2*d[a]*d[b]*d[axis]/s**2 for b in range(2)] for a in range(2)]
                B=[[zero for _ in range(n)] for _ in range(n)]
                for node,sn in [(i,1),(j,-1)]:
                    for peer,sp in [(i,1),(j,-1)]:
                        if node not in index or peer not in index:continue
                        for a in range(2):
                            for b in range(2):B[2*index[node]+a][2*index[peer]+b]+=w*sn*sp*sign*width*J[a][b]
                D.append(B);newdims.append((i,j,vehicle,axis))
    # Verify identity of the two affine maps when repeated copies agree.
    if not exact:
        for l,(vehicle,axis) in enumerate(dims):
            combined=sum((np.asarray(B) for B,key in zip(D,newdims) if key[2:]==(vehicle,axis)),np.zeros((n,n)))
            assert np.max(abs(combined-np.asarray(shared[l])))<1e-12
    return A,D,newdims

def relaxed_affine_witness(case):
    """Exact negative quadratic in the RELAXED affine lower pencil only.

    This is not a physically realizable vehicle failure. Inconsistent copies
    explicitly demonstrate why that larger independent uncertainty domain
    can lose a certificate already valid on the shared-coordinate domain.
    """
    for alpha in case['ends']:
        A,D,dims=independent_atoms(case,alpha);A=np.asarray(A);D=np.asarray(D)
        _,V=np.linalg.eigh(A);v=V[:,0]
        for iteration in range(12):
            q=np.einsum('i,kij,j->k',v,D,v);sign=np.where(q>0,-1.,1.)
            M=A+np.einsum('k,kij->ij',sign,D);eig,V=np.linalg.eigh(M);v=V[:,0]
        if eig[0]>=-1e-9:continue
        EA,ED,_=independent_atoms(case,alpha,True);rv=list(map(ff,v));n=len(EA)
        em=[[EA[i][j]+sum(int(z)*d[i][j] for z,d in zip(sign,ED)) for j in range(n)] for i in range(n)]
        value=sum(rv[i]*em[i][j]*rv[j] for i in range(n) for j in range(n))
        values={}
        for d,z in zip(dims,sign):values.setdefault(str(d[2:]),set()).add(int(z))
        inconsistent={key:sorted(z) for key,z in values.items() if len(z)>1}
        if value<0 and inconsistent:return dict(found=True,alpha=alpha,exact_quadratic=str(value),float_quadratic=float(value),
            vertex=list(map(int,sign)),coordinate_copies=dims,inconsistent_shared_coordinates=inconsistent,
            scope='Exact negative quadratic of edge-independent AFFINE LOWER pencil; inconsistent copies make this a fictitious geometry, not a true physical unsafe state.')
    return dict(found=False,scope='No negative relaxed affine vertex found by the declared deterministic search.')

def main():
    import experiment,benefit_pilots
    from benefit_pilots import BoxGate
    a=json.loads((ROOT/'validation_v2/aggregate.json').read_text('utf8'));assert a['complete'];by={(r['seed'],r['mode']):r for r in a['results']}
    seeds=sorted({r['seed'] for r in a['results']})
    seed=next((s for s in seeds if by[s,'hybrid']['success'] and not by[s,'box']['success'] and not by[s,'root']['success']),next(s for s in seeds if by[s,'hybrid']['success'] and not by[s,'root']['success']))
    donor=ROOT/'validation_v2'/str(seed)/'root';sc=json.loads((donor/'scenario.json').read_text('utf8'));decisions=json.loads((donor/'decisions.json').read_text('utf8'))
    folder=ROOT/'mechanism_ablation'/str(seed);assert not (folder/'summary.json').exists();folder.mkdir(parents=True,exist_ok=True)
    save(folder/'protocol.json',dict(seed=seed,selection='Posthoc first sorted validation world with shared completion/root+box failure, else shared completion/root failure. This ONE case is illustrative, not new holdout.',
        change='Keep identical positions/radii/anisotropic boxes/nonlinear remainder/budget/cache/candidate/controller. Give each edge its OWN copy of the same uncertain vehicle coordinate.',published_baseline=False))
    first=next(d['time'] for d in decisions if d['chosen'] is not None and d['cpu']<=sc['planning_budget'])
    def replay(sc,t,belief,known,p,road,only=None):
        d=next((d for d in decisions if d['time']<=first and abs(d['time']-t)<1e-8),None)
        if d is None:return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None)
        chosen=d['chosen'];proposal=None
        if chosen is not None:
            proposal=chosen if 'path' in chosen else next(r for r in d['records'] if r.get('candidate')==chosen['candidate'] and r.get('anchors')==chosen['anchors'] and r.get('slot')==chosen['slot'] and abs(r.get('cost',1e10)-chosen['cost'])<1e-7)
        return copy.deepcopy(proposal),copy.deepcopy(d)
    original=benefit_pilots.adaptive_taylor
    def unshared(case):
        tc.atoms=independent_atoms
        try:q=original(case);q['method']='Edge-independent affine relaxation ablation';return q
        finally:tc.atoms=BASE_ATOMS
    gate=BoxGate(folder,'hybrid');choose=experiment.choose;rate=experiment.transfer_rate
    experiment.choose=replay;experiment.transfer_rate=gate;benefit_pilots.adaptive_taylor=unshared
    try:row=experiment.run(sc,folder,mode='guarded')
    finally:experiment.choose=choose;experiment.transfer_rate=rate;benefit_pilots.adaptive_taylor=original;tc.atoms=BASE_ATOMS
    row.update(mode='unshared_affine',group='posthoc_mechanism_ablation',queries=len(gate.logs),certified_queries=sum(q['certified'] for q in gate.logs));save(folder/'gate_queries.json',gate.logs);save(folder/'summary.json',row)
    queries=json.loads((ROOT/'validation_v2'/str(seed)/'hybrid/gate_queries.json').read_text('utf8'))
    firstproof=next(q for q in queries if q['certified'] and q.get('recovered_root'));case=json.loads((ROOT/'validation_v2'/str(seed)/'hybrid'/firstproof['box_proof']).read_text('utf8'))['case']
    witness=relaxed_affine_witness(case)
    save(ROOT/'mechanism_ablation/results.json',dict(shared=by[seed,'hybrid'],independent_affine=row,relaxed_affine_witness=witness,posthoc=True,scope='ONE matched mechanistic illustration, no general success-rate claim'))
    print('mechanism ablation',seed,'shared',by[seed,'hybrid']['success'],'unshared',row['success'],flush=True)

if __name__=='__main__':main()
