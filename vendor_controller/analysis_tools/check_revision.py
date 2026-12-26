"""Development checks only; no held-out completion inference."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import ROOT,save
from role_portfolio import proof_case
from fast_edge import verify as edge
from fast_shared_certificate import verify as shared
from independent_box import geometry,matrix
from exact_audit import positive_definite
from residual_recheck import recheck
from probe_fast_design import containment

def main():
    data=json.loads((ROOT/'portable_tests/development_cases.json').read_text('utf8'));checked=0;proofs=0
    cases=[proof_case(c,c['plan']['edge_mask']) for c in data['cases']];assert cases
    for c in cases:
        for a in c['ends']:
            for model in ['taylor','directional_minorant']:checked+=containment(c,a,model)
        for optimize in [False,True]:
            q=edge(c,optimize)
            if q['certified']:
                eta={(i,j):v for i,j,v in q['eta']};g=geometry(c)
                for a in c['ends']:positive_definite(matrix(c,a,eta,g,True));proofs+=1
        for model in ['taylor','directional_minorant']:
            q=shared(c,model,6)
            if q['certified']:proofs+=sum(z['matrices'] for z in recheck(c,q))
    save(ROOT/'revision_checks.json',dict(valid=True,development_inputs=len(cases),exact_coefficient_containment=checked,independent_proof_matrices=proofs))
    print('REVISION CHECKS PASS',checked,proofs,flush=True)
if __name__=='__main__':main()
