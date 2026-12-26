"""Posthoc offline check; DOES NOT contribute to closed-loop completion counts."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from matrix_cube import verify,warmup
from independent_box import verify as box

def main():
    out=ROOT/'accepted_offline_replay';rows=[];warmup()
    for folder in sorted((ROOT/'validation_v2').glob('*/hybrid')):
        qs=json.loads((folder/'gate_queries.json').read_text('utf8'));items=[q for q in qs if q['certified'] and q.get('recovered_root')]
        if not items:continue
        # Rule written before this analysis: first accepted recovered proof in
        # EACH world, including failed physical worlds. Never select by SDP result.
        item=items[0];c=json.loads((folder/item['box_proof']).read_text('utf8'))['case'];s=verify(c,2.);b=box(c,True)
        seed=int(folder.parent.name);save(out/f'{seed}_sdp.json',dict(case=c,result=s));save(out/f'{seed}_edge.json',dict(case=c,result=b))
        rows.append(dict(seed=seed,time=item['time'],online_shared_wall_s=item['wall_s'],matrix_cube_certified=s['certified'],matrix_cube_wall_s=s['wall_s'],matrix_cube_reason=s.get('reason'),edge_certified=b['certified'],edge_wall_s=b['wall_s']))
    save(out/'results.json',dict(complete=True,rows=rows,scope='First accepted recovered proof per world, all worlds with such a proof retained. Posthoc offline2s SDP budget; not extra physical tasks or a statistical population comparison.'))
    print(rows,flush=True)

if __name__=='__main__':main()
