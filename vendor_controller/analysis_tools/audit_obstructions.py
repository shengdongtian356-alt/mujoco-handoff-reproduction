"""Reconstruct exact obstructions independently of the search optimizer."""
import sys,json,math
from pathlib import Path
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from exact_audit import ff,edges,check,positions

def audit(c,q):
    a=ff(q['alpha']);v=list(map(ff,q['vector']));x=positions(c['x']);h=positions(c['halfwidths']);rr=list(map(ff,c['radii']));ed=edges(c,a)
    nodes=[2,3,4]+[j for j in [5,c['plan']['candidate']] if any(j in [i,k] for i,k,w in ed)];ix={j:k for k,j in enumerate(nodes)}
    total=-ff(c['floor'])*sum(z*z for z in v[:6]);parts=[]
    for i,j,w in ed:
        d=[x[j][z]-x[i][z] for z in range(2)];s=sum(z*z for z in d);width=[h[i][z]+h[j][z] for z in range(2)];beta=F(0)
        for sx in [-1,1]:
            for sy in [-1,1]:
                z=[d[0]+sx*width[0],d[1]+sy*width[1]]
                if sum(d[k]*z[k] for k in range(2))<=0:beta=F(1)
                elif beta<1:beta=max(beta,(d[0]*z[1]-d[1]*z[0])**2/(s*sum(t*t for t in z)))
        beta=min(beta,(rr[i]+rr[j])**2/s,F(1))
        u=[(v[2*ix[i]+z] if i in ix else F(0))-(v[2*ix[j]+z] if j in ix else F(0)) for z in range(2)]
        long=sum(d[z]*u[z] for z in range(2))**2/s;A=(1-beta)*(sum(z*z for z in u)-long);B=beta*long
        # Validate the STORED rational upper without trusting the search.
        part=q['edge_terms'][len(parts)];assert F(part['weight'])==w and F(part['A'])==A and F(part['B'])==B
        U=F(part['upper'])
        if B>=A:assert U==0
        else:
            lower=(A+B-U)/2;assert lower>=0 and lower**2<=A*B
        total+=w*U;parts.append(U)
    assert total==F(q['exact_upper']) and total<0
    return dict(valid=True,exact_upper=str(total),float_upper=float(total),edge_terms=len(parts))

def main():
    rows=[]
    donor=ROOT.parent/'handoff_benefit_lab'
    for p in sorted((ROOT/'structural_proof').glob('geometry_*.json')):
        item=json.loads(p.read_text('utf8'));c,q=item['case'],item['obstruction'];ob=audit(c,q)
        shared=json.loads((donor/'strong_geometry/proofs'/f"{c['id']}_shared_full.json").read_text('utf8'))
        assert shared['case']==c and shared['result']['certified'];proof=check(c,shared['result']) if shared['result'].get('max_dims') is None else None
        # Direct Taylor proof is also independently rechecked in its own file;
        # the original shared_full branch proofs cover the other old examples.
        if proof is None:
            from analysis_tools.audit import exact_vertex
            proof=exact_vertex(c,shared['result'],True)
        rows.append(dict(id=c['id'],obstruction=ob,shared_full_audit=proof,posthoc=True))
    for p in sorted((ROOT/'fresh_geometry/obstructions').glob('*.json')):
        item=json.loads(p.read_text('utf8'))
        if item['result']['proved']:rows.append(dict(id=item['case']['id'],obstruction=audit(item['case'],item['result']),posthoc=False))
    save(ROOT/'structural_proof/obstruction_audit.json',dict(complete=True,rows=rows,scope='Reconstruct angle envelopes and exact fixed-vector upper for every claimed ALL-eta obstruction. Old posthoc examples separately recheck original shared_full certificates; fresh shared_full certificates checked in fresh_geometry/audit.json.'))
    print('Exact all-parameter obstruction audits',len(rows),'PASS',flush=True)

if __name__=='__main__':main()
