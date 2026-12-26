"""Which proof actually authorized advancement? All completed raw runs, no selection."""
from pathlib import Path
import json,collections
ROOT=Path(__file__).resolve().parents[1]
METHODS=['role_edge','role_taylor','role_minorant']

def read(p):return json.loads(p.read_text('utf8'))
def model(q):
    stages=[s for s in q.get('role_trace') or [] if s.get('certified')]
    assert len(stages)==1,(q['time'],stages)
    return stages[0].get('model','independent_edge')

def main():
    rows=[];cohorts={}
    for phase in ['loaded_validation','mixed_validation']:
        base=ROOT/phase;data=read(base/'aggregate.json');assert data['complete']
        totals={m:collections.Counter() for m in METHODS}
        by={(r['seed'],r['mode']):r for r in data['results']}
        for r in data['results']:
            folder=base/str(r['seed'])/r['mode'];accepted=collections.Counter();actual=collections.Counter()
            for q in read(folder/'gate_queries.json'):
                if q['certified']:accepted[model(q)]+=1
            for q in read(folder/'transfer_filter.json'):
                if q.get('type')!='commit_revalidation' or not q.get('certified') or q['applied']<=q['case']['ends'][0]+1e-10:continue
                kind=model(q);proof=read(folder/q['box_proof'])
                assert proof['result'].get('atom_model','independent_edge')==kind
                actual[kind]+=1;totals[r['mode']][kind]+=1
            if r['mode']!='role_minorant':assert not actual['directional_minorant']
            wins=[m for m in METHODS[:2] if r['mode']=='role_minorant' and r['success'] and not by[r['seed'],m]['success']]
            rows.append(dict(phase=phase,seed=r['seed'],mode=r['mode'],complete_task=r['success'],wins_over=wins,
                accepted_proof_models=dict(accepted),actual_advancing_proof_models=dict(actual)))
        cohorts[phase]={m:dict(z) for m,z in totals.items()}
    winning=[r for r in rows if r['phase']=='loaded_validation' and r['mode']=='role_minorant' and r['wins_over']]
    result=dict(complete=True,rows=rows,actual_advancement_totals=cohorts,
        winning_primary_worlds=len(winning),winning_primary_worlds_using_directional=sum(r['actual_advancing_proof_models'].get('directional_minorant',0)>0 for r in winning),
        winning_primary_worlds_without_directional=[r['seed'] for r in winning if not r['actual_advancing_proof_models'].get('directional_minorant',0)],
        scope='All324 completed raw executions. Count only actually applied increasing commits, not a found late proof, proposal, no-op, or requested weight. Stage label independently matches saved proof atom_model. Model use alone is not a causal theorem; pairwise completed-task comparison and same-input obstructions are separate evidence.')
    (ROOT/'model_use_audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','scope']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
