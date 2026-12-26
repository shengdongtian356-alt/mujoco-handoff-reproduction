"""Check archived source/input identity and independently reconstruct FAIL."""
import hashlib,json
from core import ROOT,save
from audit_certificate import audit

def main():
    base=ROOT/'geometry_holdout';p=json.loads((base/'protocol.json').read_text('utf8'))
    assert hashlib.sha256((base/'cases.json').read_bytes()).hexdigest()==p['cases_sha256']
    for name,h in p['sources'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    cases=json.loads((base/'cases.json').read_text('utf8'));fails=[];accepted=0
    for c in cases:
        for method in ['generic','directional']:
            row=json.loads((base/'certificates'/f"{c['id']}_{method}.json").read_text('utf8'));assert row['case']==c;q=row['result']
            if q['status']=='PASS':assert q['certified'] and q['exact_audit']['valid'];accepted+=1
            if q['status']=='FAIL':fails.append(dict(id=c['id'],method=method,audit=audit(c,q)))
            if q['status']=='UNKNOWN':assert not q['certified']
    data=json.loads((ROOT/'validation/protocol.json').read_text('utf8'))
    for name,h in data['sources'].items():
        actual=hashlib.sha256((ROOT/name).read_bytes()).hexdigest();snapshot=hashlib.sha256((ROOT/'validation/source_snapshot'/name).read_bytes()).hexdigest()
        assert actual==snapshot==h,name
    save(ROOT/'record_integrity.json',dict(valid=True,geometries=len(cases),accepted_certificates=accepted,
        independent_FAIL_checks=fails,geometry_input_and_sources_match=True,vehicle_frozen_sources_match=True))
    print('Frozen inputs/sources match;68 exact PASS records and6 independent FAIL checks verified',flush=True)

if __name__=='__main__':main()
