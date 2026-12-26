"""Fresh static cases; same domains and complete checked proof costs."""
import sys,json,time,copy,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from geometry_comparison import case
from analysis_tools.geometry import root,full
from independent_box import verify as edge
from matrix_cube import verify as mc,warmup,template
from analysis_tools.mc_hierarchy import verify as partition
from mechanism_proof import find

def main():
    base=ROOT/'fresh_geometry';assert not (base/'protocol.json').exists()
    cs=[case(s) for s in range(48001,48049)]
    for c in cs:c.update(halfwidths=np.asarray(c['radii'])[:,None].repeat(2,axis=1).tolist(),domain='original position disks, same valid outer boxes')
    names=['root','independent_warm','matrix_cube','matrix_cube_partition','shared_full'];budgets=[.025,.05,.1,.25,.5,1.,2.]
    save(base/'cases.json',cs);save(base/'protocol.json',dict(seeds=[48001,48048],cases_sha256=hashlib.sha256((base/'cases.json').read_bytes()).hexdigest(),
        methods=names,budgets=budgets,search_budget_s=2.,warmup='SDP task-free structural warmup; independent method carries only validly indexed prior eta, rechecks current geometry.',
        order='Rotate method order by case index; same common root proof cost included for every method.',
        curve='Fixed2s search policy; each threshold counts a complete verified proof returned within that elapsed time. NOT a reoptimized policy for each budget.',
        role='Fresh static validation; shared_full includes position partition and differs from the online9/10-variable governor. Not vehicle success evidence.'))
    # Static tasks have fewer uncertain coordinates than online tasks. Warm
    # every structural dimension WITHOUT assigning their task matrix values;
    # otherwise the first static SDP call unfairly includes graph compilation.
    from taylor_certificate import atoms
    dimensions=sorted({(len(A),len(D)) for c in cs for a in c['ends'] for A,D,_ in [atoms(c,a)]})
    before=time.perf_counter();warmup()
    for n,m in dimensions:
        a,ds,xs,margin,problem=template(n,m);a.value=np.eye(n)
        for d in ds:d.value=np.zeros((n,n))
        problem.solve(solver='CLARABEL',max_iter=120,warm_start=True)
    save(base/'solver_setup.json',dict(task_data_used=False,structural_dimensions=dimensions,wall_s=time.perf_counter()-before))
    rows=[];eta=None
    for number,c in enumerate(cs):
        start=time.perf_counter();common=root(c);commonwall=time.perf_counter()-start;qs={}
        order=names[number%5:]+names[:number%5]
        for name in order:
            start=time.perf_counter()
            if name=='root':q=copy.deepcopy(common);wall=commonwall
            else:
                if common['status']=='FAIL' or common['certified']:q=copy.deepcopy(common)
                elif name=='independent_warm':
                    q=edge(c,True,eta);eta=q['eta']
                elif name=='matrix_cube':q=mc(c,2.)
                elif name=='matrix_cube_partition':q=partition(c,2.)
                else:q=full(c,common)
                wall=time.perf_counter()-start+commonwall
            q.update(total_wall_s=wall,budget_accepted=bool(q['certified'] and wall<=2.))
            save(base/'proofs'/f"{c['id']}_{name}.json",dict(case=c,result=q))
            qs[name]={k:v for k,v in q.items() if k not in ['leaves','splits','pruned','discarded','endpoints']}
        row=dict(id=c['id'],family=c['family'],results=qs)
        if qs['shared_full']['certified'] and not qs['independent_warm']['certified']:
            row['all_eta_obstruction']=find(c);save(base/'obstructions'/f"{c['id']}.json",dict(case=c,result=row['all_eta_obstruction']))
        rows.append(row);save(base/'results.json',dict(complete=False,rows=rows));print(c['id'],{k:qs[k]['status'] for k in names},flush=True)
    summary={name:dict(certified=sum(r['results'][name]['certified'] for r in rows),
        median_s=float(np.median([r['results'][name]['total_wall_s'] for r in rows])),
        accepted_by_budget={str(b):sum(r['results'][name]['certified'] and r['results'][name]['total_wall_s']<=b for r in rows) for b in budgets}) for name in names}
    save(base/'results.json',dict(complete=True,rows=rows,summary=summary));print(summary,flush=True)

if __name__=='__main__':main()
