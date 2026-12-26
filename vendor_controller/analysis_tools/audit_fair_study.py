"""Independently audit new physical trajectories and every accepted proof."""
import sys,json,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import ROOT,save,reference,OFFSETS
from audit_closed_loop import audit
from audit import holds,exact_vertex
from residual_recheck import recheck
from independent_box import geometry,matrix
from exact_audit import positive_definite,check

def departure(folder,row,sc):
    with np.load(folder/'physics_trace.npz') as z:ts=z['time'];s=z['state'];w=z['weights']
    ref=np.asarray([reference(sc,t)[0] for t in ts]);dep=None;hold=0.
    if row['release_time'] is not None:
        ids=np.flatnonzero((ts>=row['release_time'])&(abs(s[:,5,1]-ref[:,1])>14)&(w[:,5].sum(axis=-1)<1e-10))
        if len(ids):
            first=int(ids[0]);dep=float(ts[first]);plan=json.loads((folder/'plan.json').read_text('utf8'))['plan'];ids=np.arange(first,len(ts))
            error=np.maximum(np.linalg.norm(s[ids][:,[2,3,4],:2]-ref[ids,None,:]-OFFSETS[[2,3,4]],axis=-1).max(axis=1),np.linalg.norm(s[ids,row['candidate'],:2]-ref[ids]-plan['slot'],axis=-1))
            for okay in error<=sc['position_tolerance']:hold=hold+sc['settings']['dt'] if okay else 0.
    assert not row['success'] or dep is not None and hold>=sc['post_hold']
    return dict(physical_departure_s=dep,settled_after_departure_s=hold)

def audit_phase(phase):
    base=ROOT/phase;data=json.loads((base/'aggregate.json').read_text('utf8'));assert data['complete'];rows=[];proofs=0;mats=0
    plans={}
    for row in data['results']:
        f=base/str(row['seed'])/row['mode'];sc=json.loads((f/'scenario.json').read_text('utf8'))
        q=audit(row,base);assert q['monitor_counts_match'] and q['task_contract']['all_match']
        h=holds(f,sc)
        for key in ['position_box_failures','future_packet_failures','actual_support_floor_failures','leased_weight_failures']:assert not h[key]
        qs=json.loads((f/'gate_queries.json').read_text('utf8'))
        for query in qs:
            assert query['certified']==bool(query['search_certified'] and query['wall_s']<=query['budget_s'])
            if not query['certified']:continue
            p=json.loads((f/query['box_proof']).read_text('utf8'));c,r=p['case'],p['result'];proofs+=1
            if r.get('proof_mask') is not None:
                from role_portfolio import proof_case
                c=proof_case(c,r['proof_mask'])
            if r.get('max_dims') is not None:mats+=sum(z['matrices'] for z in recheck(c,r))
            elif r.get('method')=='independent box cone + Young bound':
                eta={(i,j):v for i,j,v in r['eta']};g=geometry(c)
                for a in c['ends']:positive_definite(matrix(c,a,eta,g,True));mats+=1
            else:mats+=check(c,dict(status='PASS',root={'passes':True},root_eta=r['eta']))['exact_endpoint_matrices']
        if (f/'plan.json').exists():
            plan=json.loads((f/'plan.json').read_text('utf8'))['plan']
            if row['seed'] in plans:assert plan==plans[row['seed']],('Different common plan',row['seed'])
            else:plans[row['seed']]=plan
        rows.append(dict(seed=row['seed'],mode=row['mode'],physical=q,holds=h,departure=departure(f,row,sc)))
        save(base/'audit.json',dict(complete=False,rows=rows));print('AUDIT',phase,row['seed'],row['mode'],'PASS',flush=True)
    out=dict(complete=True,rows=rows,accepted_proofs=proofs,independently_checked_matrices=mats,
        scope='All accepted root/edge/Taylor/directional proofs checked. All saved50ms physical states and advancing100ms holds; not continuous ODE safety. All reported success has8s settling AFTER physical departure. Common plans exactly equal.')
    save(base/'audit.json',out)

def main():
    for phase in ['warm_diagnostic','fresh_validation']:audit_phase(phase)
    p=json.loads((ROOT/'structural_proof/geometry_44046.json').read_text('utf8'))
    exact=exact_vertex(p['case'],p['shared'],True);save(ROOT/'structural_proof/full_rational_vertices.json',dict(valid=True,case='geometry_44046',checks=exact))
    print('FULL RATIONAL strict separation example PASS',flush=True)

if __name__=='__main__':main()
