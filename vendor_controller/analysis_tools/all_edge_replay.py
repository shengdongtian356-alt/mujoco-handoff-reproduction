"""Posthoc coverage on ALL actually accepted shared proofs, no selection."""
import sys,json,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from independent_box import verify

def main():
    rows=[];out=ROOT/'all_edge_replay'
    for f in sorted((ROOT/'validation_v2').glob('*/hybrid')):
        qs=json.loads((f/'gate_queries.json').read_text('utf8'));count=0;passes=0
        for q in qs:
            if not(q['certified'] and q.get('recovered_root')):continue
            c=json.loads((f/q['box_proof']).read_text('utf8'))['case'];b=verify(c,True)
            rows.append(dict(seed=int(f.parent.name),time=q['time'],proof=q['box_proof'],shared_total_online_wall_s=q['wall_s'],edge_result=b));count+=1;passes+=b['certified']
        print(f.parent.name,'offline optimized edge',passes,'/',count,flush=True)
    save(out/'results.json',dict(complete=True,rows=rows,certificates=len(rows),edge_pass=sum(r['edge_result']['certified'] for r in rows),edge_unknown=sum(not r['edge_result']['certified'] for r in rows),
        median_edge_geometry_s=float(np.median([r['edge_result']['wall_s'] for r in rows])),
        scope='ALL379 accepted recovered certificates on the SHARED policy trajectories. Same positions/boxes/weight interval/floor, optimized independent angles/Young proof. Posthoc geometry coverage; trajectories differ from the edge policy after divergence. UNKNOWN does NOT prove physical infeasibility; this is NOT additional closed-loop trials or matched population evidence. Edge geometry time excludes physical-box construction, unlike shared logged total.'))

if __name__=='__main__':main()
