"""Illustrative geometry API windows; NOT additional physical trials."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from independent_box import verify
from budget_scheduler import BudgetScheduler
from residual_recheck import recheck

def main():
    donor=ROOT.parent/'why_better_lab'
    cases={'strict_shared':json.loads((donor/'structural_proof/geometry_44046.json').read_text('utf8'))['case'],
        'cheap_pass':json.loads((donor/'fresh_geometry/proofs/geometry_48001_independent_warm.json').read_text('utf8'))['case']}
    rows=[]
    for name,c in cases.items():
        scheduler=BudgetScheduler();eta=None
        for number in range(5):
            start=time.perf_counter();base=verify(c,True,eta);eta=base['eta'];basewall=time.perf_counter()-start
            q=scheduler.finish(c,base,start,.1);wall=time.perf_counter()-start;accepted=bool(q['certified'] and wall<=.1)
            if accepted and q.get('max_dims') is not None:recheck(c,q)
            row=dict(fixture=name,repetition=number,base_certified=base['certified'],base_wall_s=basewall,total_wall_s=wall,accepted=accepted,route=q['scheduler']['route'],stages=q['scheduler']['stages'])
            rows.append(row);save(ROOT/'geometry_windows'/f'{name}_{number}.json',dict(case=c,result=q,measurement=row));print(row,flush=True)
    save(ROOT/'geometry_windows/results.json',dict(complete=True,rows=rows,
        scope='Two already known illustrative geometry fixtures,5 repetitions each, not new random problems or vehicle trials. Total includes independent geometry+shared search/check; excludes physical enclosure, common-root pathway and vehicle simulation. Costs are measured geometry-API windows only.'))

if __name__=='__main__':main()
