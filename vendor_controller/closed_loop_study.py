"""Same-proposal paired execution; coupled search has an explicit update budget.

Only the execution-time certificate differs. The common selector forecasts
with the original root certificate. No oracle proposal or uncertainty shrinkage.
"""
import argparse,copy,json,time,hashlib
from pathlib import Path
import numpy as np
import experiment,algorithm
from core import ROOT,save
from task_factory import task,FAMILIES
from run_pilots import configure
from certified_admission import admit

ORIGINAL_RATE=algorithm.transfer_rate

class Recovery:
    def __init__(self,folder):self.folder=folder;self.logs=[]
    def __call__(self,sc,t,alpha,plan,belief,fresh,p,road,known):
        start=time.perf_counter();rate,log=ORIGINAL_RATE(sc,t,alpha,plan,belief,fresh,p,road,known)
        dt=sc['settings']['control_dt'];target=min(1.,alpha+dt*sc['transfer_max_rate'])
        if not log.get('readiness',False):target=min(target,.95)
        if target<=alpha+rate*dt+1e-9 or 'centers' not in log:return rate,log
        centers=np.zeros((len(fresh),2));nodes=log['certificate_nodes'];centers[nodes]=log['centers']
        case=dict(x=centers.tolist(),radii=log['radii'],plan=dict(plan,edge_mask=np.asarray(fresh,int).tolist()),
                  ends=[float(alpha),float(target)],floor=sc['support_floor']+.002)
        remaining=max(.001,dt-(time.perf_counter()-start)-.008)
        q=admit(case,max_cells=127,time_budget=remaining)
        wall=time.perf_counter()-start;accepted=q['certified'] and wall<=dt
        index=len(self.logs);item=dict(time=float(t),alpha=float(alpha),target=float(target),root_rate=float(rate),
            recovered=bool(accepted),status=q['status'],cells=q.get('cells',0),wall_s=wall,
            update_budget_s=dt,overrun=bool(wall>dt),reason=q.get('reason'))
        self.logs.append(item)
        if accepted:
            name=f'proofs/{index:05d}.json';save(self.folder/name,dict(case=case,result=q))
            log['coupled_proof']=name;log['coupled_interval']=[alpha,target]
            rate=(target-alpha)/dt
        log['coupled_attempt']=item
        return rate,log

def pair(sc,base):
    original_choose=experiment.choose;done=False
    def donor_choose(sc,t,belief,known,p,road,only=None):
        nonlocal done
        if done:return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None,shared_proposal=True)
        q,d=original_choose(sc,t,belief,known,p,road,only=only)
        if q is not None and d['cpu']<=sc['planning_budget']:done=True
        return q,d
    seed=sc['seed'];folder=base/str(seed)/'root';folder.mkdir(parents=True,exist_ok=True)
    conf=configure(copy.deepcopy(sc),'local_planned');conf['reference_adapter']='readiness_geometry'
    experiment.choose=donor_choose
    try:root=experiment.run(conf,folder,mode='guarded')
    finally:experiment.choose=original_choose
    root.update(mode='root',group=base.name);save(folder/'summary.json',root)
    decisions=json.loads((folder/'decisions.json').read_text('utf8'))
    first=next((d['time'] for d in decisions if d['chosen'] is not None and d['cpu']<=sc['planning_budget']),float('inf'))
    def replay(sc,t,belief,known,p,road,only=None):
        d=next((d for d in decisions if d['time']<=first and abs(d['time']-t)<1e-7),None)
        if d is None:return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None,shared_proposal=True)
        c=d['chosen'];q=None
        if c is not None:
            q=c if 'path' in c else next(r for r in d['records'] if r.get('candidate')==c['candidate'] and r.get('anchors')==c['anchors'] and r.get('slot')==c['slot'] and abs(r.get('cost',1e10)-c['cost'])<1e-7)
        return copy.deepcopy(q),dict(copy.deepcopy(d),shared_proposal=True)
    folder=base/str(seed)/'coupled';folder.mkdir(parents=True,exist_ok=True);recovery=Recovery(folder)
    conf=configure(copy.deepcopy(sc),'local_planned');conf['reference_adapter']='readiness_geometry'
    experiment.choose=replay;experiment.transfer_rate=recovery
    try:coupled=experiment.run(conf,folder,mode='guarded')
    finally:experiment.choose=original_choose;experiment.transfer_rate=ORIGINAL_RATE
    coupled.update(mode='coupled',group=base.name,coupled_queries=len(recovery.logs),
                   recovered_queries=sum(q['recovered'] for q in recovery.logs),
                   certificate_overruns=sum(q['overrun'] for q in recovery.logs))
    save(folder/'recovery_queries.json',recovery.logs);save(folder/'summary.json',coupled)
    print(json.dumps(dict(seed=seed,family=sc['family'],root=root['success'],coupled=coupled['success'],
        root_release=root['release_time'],coupled_release=coupled['release_time'],queries=len(recovery.logs),
        recovered=coupled['recovered_queries'],overruns=coupled['certificate_overruns']),ensure_ascii=False),flush=True)
    return [root,coupled]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--development',action='store_true');ap.add_argument('--count',type=int,default=12);args=ap.parse_args()
    base=ROOT/('development' if args.development else 'validation');base.mkdir(exist_ok=True)
    scenarios=[]
    for i in range(args.count):
        sc=task((35001 if args.development else 37001)+i,FAMILIES[i%6])
        if args.development and i>=2:
            sc['settings']['packet_delay']=.4 if i%2==0 else .6
            sc['settings']['packet_ttl']=2.
        scenarios.append(sc)
    source={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.rglob('*.py') if 'source_snapshot' not in p.parts}
    protocol=dict(cases=scenarios,sources=source,mode='development' if args.development else 'fresh_holdout',
        mainline='Shared-position retained-role support certification for physically constrained topology handoff.',
        comparison='Same causal root-selected proposal and decisions, same readiness reference, same plant/packets/navigation. Only executed certificate differs.',
        computing='Extra recovery accepted only if total root+search+exact time <= control_dt=.1s. Time budget is soft; overruns reject extra progress, root fallback remains. Root baseline CPU is reported separately, not certified hard real time.',
        scope='2D bearing geometry on non-flat terrain, conditional known-height enclosure, sampled physical audit. Neither 3D rigidity nor full closed-loop theorem.')
    if (base/'protocol.json').exists():raise RuntimeError('Do not overwrite frozen execution; select a new phase')
    save(base/'protocol.json',protocol)
    for name in source:
        dest=base/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    rows=[]
    for sc in scenarios:
        rows+=pair(sc,base);save(base/'aggregate.json',dict(complete=False,results=rows))
    save(base/'aggregate.json',dict(complete=True,results=rows))

if __name__=='__main__':main()
