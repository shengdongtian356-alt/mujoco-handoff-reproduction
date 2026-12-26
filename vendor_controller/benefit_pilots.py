"""Development only. Shared nominal proposal, same boxes and physical plant."""
import argparse,copy,json,time
import numpy as np
import experiment,algorithm
from core import ROOT,save,reference,graph
from run_pilots import configure
from task_factory import task
from physical_box import cached_halfwidth
from taylor_certificate import verify as taylor
from matrix_cube import verify as sdp

ORIGINAL=algorithm.transfer_rate

def adaptive_taylor(case):
    q=taylor(case,max_dims=9)
    if not q['certified']:
        q=taylor(case,max_dims=10);q['dimension_schedule']=[9,10]
    else:q['dimension_schedule']=[9]
    return q

class BoxGate:
    def __init__(self,folder,method):
        self.folder=folder;self.method=method;self.logs=[];self.last_eta=None;self.last_box_eta=None
        from budget_scheduler import BudgetScheduler
        from minorant_certificate import verify as minorant
        from quadratic_certificate import verify as quadratic
        self.scheduler=BudgetScheduler(shared=quadratic) if method=='reach_quad' else BudgetScheduler(shared=minorant) if method in ['minorant','reach_minorant','reach_priority','priority'] else BudgetScheduler() if method in ['portfolio','reach_taylor','reach_taylor_priority'] else None
    def __call__(self,sc,t,alpha,plan,belief,fresh,p,road,known):
        start=time.perf_counter();ref,feed=reference(sc,t);s,ids=algorithm.observed_state(belief,t)
        nodes=sorted({0,1,2,3,4,5,plan['candidate']})
        if any(j not in ids for j in plan['anchors']):return 0.,dict(reason='missing_anchor_state')
        half=np.zeros((len(fresh),2))
        for j in nodes:
            if j in belief:
                if self.method.startswith('reach_'):
                    from reachable_enclosure import cached_halfwidth as selected_halfwidth
                else:selected_halfwidth=cached_halfwidth
                half[j]=selected_halfwidth(belief[j],t,sc['settings']['control_dt'],p,road,feed)
        norm=np.linalg.norm(half,axis=1);radii=np.where(norm>0,np.nextafter(norm,np.inf),0.);k=plan['candidate'];error=np.linalg.norm(s[k,:2]-(ref+plan['slot']))
        from exact_audit import ff
        for j in nodes:
            while ff(radii[j])**2<sum(ff(value)**2 for value in half[j]):radii[j]=np.nextafter(radii[j],np.inf)
        ready=bool(error<=sc['position_tolerance'] and np.linalg.norm(s[k,3]*np.array([np.cos(s[k,2]),np.sin(s[k,2])])-feed)<=sc['velocity_tolerance'])
        dt=sc['settings']['control_dt'];target=min(1.,alpha+dt*sc['transfer_max_rate'],1. if ready else .95)
        case=dict(x=s[:,:2].tolist(),radii=radii.tolist(),halfwidths=half.tolist(),plan=dict(plan,edge_mask=np.asarray(fresh,int).tolist()),ends=[alpha,target],floor=sc['support_floor']+.002)
        if target<=alpha+1e-9:return 0.,dict(reason='progress_cap',readiness=ready)
        from coupled_certificate import bound_check,active_indices
        from support_certificate import pencil
        cached_ok=False;cached_margin=None
        if self.last_eta is not None:
            margins=[float(np.linalg.eigvalsh(pencil(s[:,:2],case['plan'],a,radii,np.ones_like(fresh),case['floor'],self.last_eta)[np.ix_(active_indices(case['plan'],a),active_indices(case['plan'],a))])[0]) for a in case['ends']]
            cached_ok=min(margins)>1e-9;cached_margin=min(margins)
        ok,m,eta,v=(True,cached_margin,self.last_eta,None) if cached_ok else bound_check(s[:,:2],radii,case['plan'],case['ends'],case['floor'],optimized=False)
        rootq=dict(certified=bool(ok),status='PASS' if ok else 'UNKNOWN',margin=m,eta=[[int(i),int(j),float(value)] for (i,j),value in eta.items()] if isinstance(eta,dict) else float(eta),kind='root')
        if not ok and self.method=='root':
            ok,m,eta,v=bound_check(s[:,:2],radii,case['plan'],case['ends'],case['floor'],optimized=True)
            rootq.update(certified=bool(ok),status='PASS' if ok else 'UNKNOWN',margin=m,eta=[[int(i),int(j),float(value)] for (i,j),value in eta.items()] if isinstance(eta,dict) else float(eta))
        if rootq['certified']:
            from exact_audit import check
            try:rootq['exact_audit']=check(case,dict(status='PASS',root={'passes':True},root_eta=rootq['eta']));self.last_eta=eta
            except AssertionError:rootq.update(certified=False,status='UNKNOWN',reason='root_exact_check')
        if rootq['certified']:q=rootq
        elif self.method in ['box','box_warm','portfolio','minorant','reach_box','reach_taylor','reach_minorant','reach_priority','priority','reach_quad','reach_taylor_priority']:
            from independent_box import verify
            q=verify(case,optimize=True,initial_eta=self.last_box_eta if self.method!='box' else None)
            if self.method!='box':self.last_box_eta=q['eta']
        elif self.method=='taylor':q=adaptive_taylor(case)
        elif self.method=='sdp':q=sdp(case,time_limit=dt)
        elif self.method=='root':q=rootq
        elif self.method in ['hybrid','sdp_hybrid']:
            q=adaptive_taylor(case) if self.method=='hybrid' else sdp(case,time_limit=max(.01,dt-(time.perf_counter()-start)))
            q['recovered_root']=q['certified']
        else:raise ValueError(self.method)
        budget=min(dt,float(sc.get('certificate_budget_s',dt)))
        early=self.method in ['reach_priority','priority','reach_quad','reach_taylor_priority']
        if early:q=self.scheduler.finish(case,q,start,budget)
        if not q['certified'] and self.method!='root':
            # Expensive scalar optimization LAST. A parameter found after the
            # budget is reusable, but its stale proof is NEVER reusable: the
            # next call reconstructs and checks the CURRENT matrix again.
            ok,m,eta,v=bound_check(s[:,:2],radii,case['plan'],case['ends'],case['floor'],optimized=True)
            if ok:
                rootq=dict(certified=True,status='PASS',margin=m,eta=[[int(i),int(j),float(value)] for (i,j),value in eta.items()] if isinstance(eta,dict) else float(eta),kind='root')
                from exact_audit import check
                try:rootq['exact_audit']=check(case,dict(status='PASS',root={'passes':True},root_eta=rootq['eta']));self.last_eta=eta;q=rootq
                except AssertionError:pass
        if self.scheduler is not None and not early:q=self.scheduler.finish(case,q,start,budget)
        elif early and q.get('scheduler') is None:q['scheduler']=dict(route='base_after_shared',stages=[])
        wall=time.perf_counter()-start;allowed=bool(q['certified'] and wall<=budget);index=len(self.logs)
        log=dict(time=t,alpha=alpha,target=target,status=q['status'],certified=allowed,search_certified=q['certified'],wall_s=wall,overrun=wall>budget,budget_s=budget,
            warm_available=q.get('warm_available',False),warm_passed_current=q.get('warm_passed_current',False),scheduler=q.get('scheduler'),
            candidate=k,halfwidths=half.tolist(),radii=radii.tolist(),certificate_nodes=nodes,centers=s[nodes,:2].tolist(),leased_edges=np.argwhere(np.triu(fresh,1)).tolist(),readiness=ready,recovered_root=q.get('recovered_root',False),
            case=case,packets={str(j):{key:np.asarray(value).tolist() for key,value in belief[j].items()} for j in nodes if j in belief},
            interval=dict(feasible=allowed,lower=alpha,upper=target if allowed else alpha))
        self.logs.append(log)
        if allowed:
            path=f'proofs/{index:05d}.json';save(self.folder/path,dict(case=case,result=q));log['box_proof']=path
        return (target-alpha)/dt if allowed else 0.,{k:v for k,v in log.items() if k not in ['time','alpha']}

def pair(sc,base,methods=['root','taylor']):
    originalchoose=experiment.choose;originalrate=experiment.transfer_rate;cache={};done=False;rows=[]
    def common(sc,t,belief,known,p,road,only=None):
        nonlocal done
        key=round(t,8)
        if key not in cache:
            if done:return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None)
            q,d=algorithm.choose_nominal(sc,t,belief,known,p,road,only=only)
            cache[key]=(copy.deepcopy(q),copy.deepcopy(d))
            if q is not None and d['cpu']<=sc['planning_budget']:done=True
        return copy.deepcopy(cache[key])
    for method in methods:
        folder=base/str(sc['seed'])/method;folder.mkdir(parents=True,exist_ok=True)
        if method.startswith('role_'):
            from role_gate import RoleGate
            gate=RoleGate(folder,method.removeprefix('role_'))
        else:gate=BoxGate(folder,method)
        conf=configure(copy.deepcopy(sc),'local_planned');conf['reference_adapter']='readiness_geometry'
        experiment.choose=common;experiment.transfer_rate=gate
        try:row=experiment.run(conf,folder,mode='guarded')
        finally:experiment.choose=originalchoose;experiment.transfer_rate=originalrate
        row.update(mode=method,group=base.name,queries=len(gate.logs),certified_queries=sum(q['certified'] for q in gate.logs),
            budget_overruns=sum(q['overrun'] for q in gate.logs));save(folder/'gate_queries.json',gate.logs);save(folder/'summary.json',row)
        rows.append(row);print(json.dumps(dict(seed=sc['seed'],method=method,success=row['success'],release=row['release_time'],deadline=row['deadline'],violations=row['violations'],queries=row['queries'],certified=row['certified_queries'],overruns=row['budget_overruns']),ensure_ascii=False),flush=True)
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--count',type=int,default=6);ap.add_argument('--start',type=int,default=41001);ap.add_argument('--sdp',action='store_true');args=ap.parse_args()
    base=ROOT/f'development_{args.start}';base.mkdir(exist_ok=True);rows=[]
    for i in range(args.count):
        sc=task(args.start+i,'nominal');sc['settings']['packet_delay']=[.4,.6,.8][i%3];sc['settings']['packet_ttl']=3.
        sc['support_floor']=[.025,.04][i//3%2];sc['settings']['radio_range']=50.;sc['release_deadline']=28.
        rows+=pair(sc,base,['root','hybrid','sdp'] if args.sdp else ['root','hybrid'])
        save(base/'aggregate.json',dict(complete=False,results=rows))
    save(base/'aggregate.json',dict(complete=True,results=rows))

if __name__=='__main__':main()
