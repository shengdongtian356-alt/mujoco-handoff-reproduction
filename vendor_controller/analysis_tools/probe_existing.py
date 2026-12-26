"""Posthoc exploration on old saved queries; never pooled as new validation."""
import sys,json,time,copy
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,Vehicle,Road,reference,save
from reachable_enclosure import cached_halfwidth
from independent_box import verify as edge
from taylor_certificate import verify as shared
from exact_audit import ff

def main():
    donor=ROOT.parent/'certificate_scheduler_lab';diag=json.loads((donor/'unknown_diagnosis.json').read_text('utf8'));rows=[];cache={}
    for row in diag['rows']:
        seed=row['seed'];base=donor/'fresh_validation'/str(seed)/'portfolio'
        if seed not in cache:cache[seed]=(json.loads((base/'scenario.json').read_text('utf8')),json.loads((base/'gate_queries.json').read_text('utf8')))
        sc,qs=cache[seed];q=next(z for z in qs if z['time']==row['time']);p=Vehicle(**sc['vehicle']);road=Road(sc['terrain']);_,feed=reference(sc,q['time']);case=copy.deepcopy(q['case']);half=np.zeros_like(case['halfwidths']);begin=time.perf_counter()
        for j,packet in q['packets'].items():half[int(j)]=cached_halfwidth(packet,q['time'],sc['settings']['control_dt'],p,road,feed)
        boxwall=time.perf_counter()-begin;radius=np.linalg.norm(half,axis=1)
        for j in range(len(radius)):
            while ff(radius[j])**2<sum(ff(z)**2 for z in half[j]):radius[j]=np.nextafter(radius[j],np.inf)
        case.update(halfwidths=half.tolist(),radii=radius.tolist());e=edge(case,True);s=shared(case,max_dims=6)
        out=dict(seed=seed,time=q['time'],alpha=q['alpha'],box_wall_s=boxwall,old_halfwidths=q['halfwidths'],new_halfwidths=half.tolist(),edge=e['certified'],shared=s['certified'],edge_wall_s=e['wall_s'],shared_wall_s=s['wall_s'])
        rows.append(out);save(ROOT/'exploration'/f'{seed}_{round(q["time"]*10)}.json',dict(case=case,edge=e,shared=s,measurement=out));print(seed,q['time'],'edge',out['edge'],'shared',out['shared'],'box_ms',round(boxwall*1000,1),flush=True)
    save(ROOT/'exploration/summary.json',dict(complete=True,rows=rows,edge_pass=sum(r['edge'] for r in rows),shared_pass=sum(r['shared'] for r in rows),scope='Posthoc old queries. No new task or unbiased success-rate estimate.'))

if __name__=='__main__':main()
