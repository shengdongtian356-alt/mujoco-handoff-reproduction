import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from minorant_certificate import verify

def main():
    donor=ROOT.parent/'certificate_scheduler_lab';diag=json.loads((donor/'unknown_diagnosis.json').read_text('utf8'));rows=[];cache={}
    for r in diag['rows']:
        seed=r['seed']
        if seed not in cache:cache[seed]=json.loads((donor/'fresh_validation'/str(seed)/'portfolio/gate_queries.json').read_text('utf8'))
        old=next(q['case'] for q in cache[seed] if q['time']==r['time']);new=json.loads((ROOT/'exploration'/f'{seed}_{round(r["time"]*10)}.json').read_text('utf8'))['case'];row=dict(seed=seed,time=r['time'])
        for name,c in [('old_box',old),('new_box',new)]:
            q=verify(c,6)
            if not q['certified']:q=verify(c,9)
            row[name]=dict(certified=q['certified'],wall_s=q['wall_s']);save(ROOT/'minorant_exploration'/f'{seed}_{round(r["time"]*10)}_{name}.json',dict(case=c,result=q))
        rows.append(row);print(row,flush=True)
    save(ROOT/'minorant_exploration/summary.json',dict(complete=True,rows=rows,scope='Posthoc48 old unknown queries; not new worlds.'))

if __name__=='__main__':main()
